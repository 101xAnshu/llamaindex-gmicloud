import { wrapEventCaller } from "@llamaindex/core/decorator";
import { Settings, withEventCaller, type JSONObject, type JSONValue } from "@llamaindex/core/global";
import {
  ToolCallLLM,
  type BaseTool,
  type ChatMessage,
  type ChatResponse,
  type ChatResponseChunk,
  type LLMChatParamsNonStreaming,
  type LLMChatParamsStreaming,
  type LLMMetadata,
  type PartialToolCall,
  type ToolCall,
} from "@llamaindex/core/llms";
import { assertIsJSONValue, prettifyError, stringifyJSONToMessageContent } from "@llamaindex/core/utils";
import type { ZodInfer, ZodSchema } from "@llamaindex/core/zod";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionCreateParamsBase,
  ChatCompletionStream,
  GmiClient,
  RequestOptions,
} from "gmicloud-sdk";
import { lazyClient, type GMICloudClientOptions } from "./client.js";
import {
  fromGMICloudCompletion,
  parseToolArguments,
  primaryChoice,
  toGMICloudMessages,
  toGMICloudTool,
  ToolCallAccumulator,
  type GMICloudMessageOptions,
  type ToolCallDiagnostic,
} from "./messages.js";
import { DEFAULT_GMICLOUD_MODEL, getModelInfo, listModels, type GMICloudModel } from "./models.js";
import { connectionSecrets, sanitizeError, sanitizeText, secretHeaderValues } from "./sanitize.js";
import { isZodSchema, toGMICloudResponseFormat, zodSchemaToJsonSchema } from "./schema.js";

/**
 * Extra request fields for a chat call. Snake_case keys are sent to GMI Cloud as-is
 * (for example `top_k`, `seed`, `stop`, `tool_choice`, `chat_template_kwargs`).
 * `signal`, `headers`, and `timeoutMs` control the HTTP request and are never sent in the body.
 */
export interface GMICloudChatOptions {
  /** Cancels the request (and an in-flight stream). */
  signal?: AbortSignal;
  /** Extra HTTP headers for this request. */
  headers?: Record<string, string>;
  /** Per-attempt HTTP timeout for this request, in milliseconds. */
  timeoutMs?: number;
  /** Number of completions. Only `1` is supported. */
  n?: 1;
  top_k?: number;
  min_p?: number;
  seed?: number;
  stop?: string | string[];
  presence_penalty?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  tool_choice?: ChatCompletionCreateParamsBase["tool_choice"];
  parallel_tool_calls?: boolean;
  max_completion_tokens?: number;
  context_length_exceeded_behavior?: "truncate" | "error";
  [key: string]: unknown;
}

export interface GMICloudLLMInit extends GMICloudClientOptions {
  /** GMI Cloud model ID. Defaults to `DEFAULT_GMICLOUD_MODEL`. */
  model?: string;
  /** Sampling temperature. Defaults to `0.1`. */
  temperature?: number;
  /** Nucleus sampling. Defaults to `1`. */
  topP?: number;
  /** Maximum number of tokens to generate. */
  maxTokens?: number;
  /** Override the context window reported in `metadata`. */
  contextWindow?: number;
  /** Override tool calling support. When `false`, passing `tools` is rejected. */
  supportToolCall?: boolean;
  /** Override structured output support. When `false`, passing `responseFormat` is rejected. */
  structuredOutput?: boolean;
  /** Tokenizer reported in `metadata`. Defaults to `undefined` (LlamaIndex falls back to its global tokenizer). */
  tokenizer?: LLMMetadata["tokenizer"];
  /** Ask the server for token usage on streamed responses. Defaults to `true`. */
  streamUsage?: boolean;
  /** Extra request fields merged into every chat call. Per-call `additionalChatOptions` win. */
  additionalChatOptions?: GMICloudChatOptions;
}

/** A tool call that `exec()` refused to run, and why. The tool was not called. */
export interface GMICloudInvalidToolCall {
  /** Empty when the model sent no id. */
  id: string;
  /** Empty when the model sent no name. */
  name: string;
  /** Raw arguments as sent by the model. */
  arguments: string;
  reason: string;
}

export interface GMICloudExecResponse<O = JSONObject> {
  /** The assistant message, then one tool result message per tool call (valid or not). */
  newMessages: ChatMessage<GMICloudMessageOptions>[];
  /** Tool calls that passed validation and were executed. */
  toolCalls: ToolCall[];
  /** Tool calls that were not executed. Each one still gets an error tool result in `newMessages` when it has a name. */
  invalidToolCalls: GMICloudInvalidToolCall[];
  /** Parsed `format_output` result when `responseFormat` is a Zod schema and the output matched it. */
  object?: O | undefined;
}

export interface GMICloudExecStreamResponse<O = JSONObject> {
  stream: AsyncIterable<ChatResponseChunk<GMICloudMessageOptions>>;
  newMessages(): ChatMessage<GMICloudMessageOptions>[];
  toolCalls: ToolCall[];
  invalidToolCalls: GMICloudInvalidToolCall[];
  object?: O | undefined;
}

type ChatParams =
  | LLMChatParamsStreaming<GMICloudChatOptions, GMICloudMessageOptions>
  | LLMChatParamsNonStreaming<GMICloudChatOptions, GMICloudMessageOptions>;

type ChatResult =
  | ChatResponse<GMICloudMessageOptions>
  | AsyncIterable<ChatResponseChunk<GMICloudMessageOptions>>;

type ExecParams = ChatParams & { logger?: { log: (...args: unknown[]) => void; error: (...args: unknown[]) => void } };

const STRUCTURED_OUTPUT_TOOL_NAME = "format_output";

/** Finish reasons after which tool calls are complete and safe to execute. */
const SAFE_FINISH_REASONS = new Set(["tool_calls", "stop"]);

function dropUndefined<T extends Record<string, unknown>>(record: T): T {
  for (const key of Object.keys(record)) {
    if (record[key] === undefined) delete record[key];
  }
  return record;
}

function newEventId(): string {
  const crypto = globalThis.crypto;
  if (crypto && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `${Date.now().toString(16)}-${Math.random().toString(16).slice(2)}`;
}

/**
 * Runs `create` and makes every `next()` of the iterable it returns execute in the async
 * context of this call, so `llm-stream` / `llm-end` events keep the caller's event context
 * and scoped callback manager. Closing the result closes the source too.
 */
function inCallerContext<T>(create: () => AsyncGenerator<T>): AsyncGenerator<T> {
  let source: AsyncGenerator<T> | undefined;
  const run = wrapEventCaller(
    function (this: unknown) {
      source = create();
      return source;
    } as never,
    { name: "stream", addInitializer() {} } as never,
  ) as unknown as () => AsyncIterable<T>;
  const wrapped = run();
  return (async function* () {
    try {
      yield* wrapped;
    } finally {
      await source?.return(undefined);
    }
  })();
}

/**
 * LlamaIndex.TS LLM for GMI Cloud's OpenAI-compatible inference API, with streaming,
 * tool calling, structured output, multimodal input, and reasoning content.
 *
 * @example
 * ```ts
 * import { Settings } from "llamaindex";
 * import { gmicloud } from "llamaindex-gmicloud";
 *
 * Settings.llm = gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash" });
 * ```
 */
export class GMICloudLLM extends ToolCallLLM<GMICloudChatOptions, GMICloudMessageOptions> {
  model: string;
  temperature: number;
  topP: number;
  maxTokens: number | undefined;
  contextWindow: number | undefined;
  tokenizer: LLMMetadata["tokenizer"];
  streamUsage: boolean;

  // Private so credential headers never show up in `JSON.stringify(llm)` or `Object.keys(llm)`.
  #additionalChatOptions: GMICloudChatOptions | undefined;
  readonly #getClient: () => GmiClient;
  readonly #supportToolCall: boolean | undefined;
  readonly #structuredOutput: boolean | undefined;
  readonly #secrets: string[];

  constructor(init: GMICloudLLMInit = {}) {
    super();
    this.model = init.model ?? DEFAULT_GMICLOUD_MODEL;
    this.temperature = init.temperature ?? 0.1;
    this.topP = init.topP ?? 1;
    this.maxTokens = init.maxTokens;
    this.contextWindow = init.contextWindow;
    this.tokenizer = init.tokenizer;
    this.streamUsage = init.streamUsage ?? true;
    this.#additionalChatOptions = init.additionalChatOptions;
    this.#supportToolCall = init.supportToolCall;
    this.#structuredOutput = init.structuredOutput;
    this.#secrets = connectionSecrets(init);
    this.#getClient = lazyClient(init);
  }

  /** Extra request fields merged into every chat call. Not included in `JSON.stringify(llm)`. */
  get additionalChatOptions(): GMICloudChatOptions | undefined {
    return this.#additionalChatOptions;
  }

  set additionalChatOptions(value: GMICloudChatOptions | undefined) {
    this.#additionalChatOptions = value;
  }

  /** The underlying `gmicloud-sdk` client, created on first use. */
  get client(): GmiClient {
    return this.#getClient();
  }

  get supportToolCall(): boolean {
    return this.#supportToolCall ?? getModelInfo(this.model).toolCall;
  }

  get metadata(): LLMMetadata {
    const info = getModelInfo(this.model);
    return {
      model: this.model,
      temperature: this.temperature,
      topP: this.topP,
      maxTokens: this.maxTokens,
      contextWindow: this.contextWindow ?? info.contextWindow,
      tokenizer: this.tokenizer,
      structuredOutput: this.#structuredOutput ?? info.structuredOutput,
    };
  }

  /** Safe serialization: model settings only, never keys, headers, or the client. */
  toJSON(): Record<string, unknown> {
    return {
      model: this.model,
      temperature: this.temperature,
      topP: this.topP,
      maxTokens: this.maxTokens,
      contextWindow: this.contextWindow,
      streamUsage: this.streamUsage,
      supportToolCall: this.supportToolCall,
      structuredOutput: this.metadata.structuredOutput,
    };
  }

  /** Lists the chat models available to this API key. */
  async listModels(options: { signal?: AbortSignal } = {}): Promise<GMICloudModel[]> {
    try {
      return await listModels({ client: this.client, ...options });
    } catch (error) {
      throw sanitizeError(error, this.#secretsFor());
    }
  }

  #secretsFor(params?: { additionalChatOptions?: GMICloudChatOptions | undefined }): string[] {
    return [
      ...this.#secrets,
      ...secretHeaderValues(this.#additionalChatOptions?.headers),
      ...secretHeaderValues(params?.additionalChatOptions?.headers),
    ];
  }

  chat(
    params: LLMChatParamsStreaming<GMICloudChatOptions, GMICloudMessageOptions>,
  ): Promise<AsyncIterable<ChatResponseChunk<GMICloudMessageOptions>>>;
  chat(
    params: LLMChatParamsNonStreaming<GMICloudChatOptions, GMICloudMessageOptions>,
  ): Promise<ChatResponse<GMICloudMessageOptions>>;
  chat(params: ChatParams): Promise<ChatResult> {
    return withEventCaller(this, () => this.#chat(params));
  }

  async #chat(params: ChatParams): Promise<ChatResult> {
    const { body, requestOptions } = buildChatRequest(this, params);
    const secrets = this.#secretsFor(params);
    const id = newEventId();
    Settings.callbackManager.dispatchEvent("llm-start", { id: id as never, messages: params.messages });
    if (!params.stream) {
      let completion: ChatCompletion;
      try {
        completion = await this.client.chat.completions.create({ ...body, stream: false }, requestOptions);
      } catch (error) {
        throw sanitizeError(error, secrets);
      }
      const response: ChatResponse<GMICloudMessageOptions> = { raw: completion, message: fromGMICloudCompletion(completion) };
      Settings.callbackManager.dispatchEvent("llm-end", { id: id as never, response });
      return response;
    }
    let stream: ChatCompletionStream;
    try {
      stream = await this.client.chat.completions.stream(
        {
          ...body,
          stream: true,
          ...(this.streamUsage ? { stream_options: { include_usage: true } } : {}),
        },
        requestOptions,
      );
    } catch (error) {
      throw sanitizeError(error, secrets);
    }
    return inCallerContext(() => withStreamEvents(streamChunks(stream, Boolean(body.tools), secrets), id));
  }

  /**
   * Calls the model and runs the tools it asks for. Unlike the inherited implementation, this:
   *
   * - never mutates `params` or `params.tools`,
   * - only runs a tool call when the response finished cleanly (`finish_reason` is `tool_calls`
   *   or `stop`) and its arguments are a complete JSON object; other calls get an error tool
   *   result and are listed in `invalidToolCalls`,
   * - validates the `format_output` result against the Zod schema before returning it as `object`,
   * - with `stream: true` and tools, reads the whole response first (tool calls can follow
   *   introductory text), then replays its chunks through `stream`.
   */
  override exec<Z extends ZodSchema>(
    params: LLMChatParamsStreaming<GMICloudChatOptions, GMICloudMessageOptions, Z>,
  ): Promise<GMICloudExecStreamResponse<ZodInfer<Z>>>;
  override exec<Z extends ZodSchema>(
    params: LLMChatParamsNonStreaming<GMICloudChatOptions, GMICloudMessageOptions, Z>,
  ): Promise<GMICloudExecResponse<ZodInfer<Z>>>;
  override async exec(params: ExecParams): Promise<GMICloudExecResponse<unknown> | GMICloudExecStreamResponse<unknown>> {
    const prepared = this.#prepareExec(params);
    if (params.stream) return this.#streamExec(params, prepared);
    const response = await this.chat({ ...prepared.chatParams, stream: false });
    const finishReason = primaryChoice((response.raw as ChatCompletion | null)?.choices)?.finish_reason ?? null;
    const outcome = await this.#runTools(response.message, finishReason, prepared, params.logger);
    return {
      newMessages: outcome.messages,
      toolCalls: outcome.toolCalls,
      invalidToolCalls: outcome.invalidToolCalls,
      object: outcome.object,
    };
  }

  override streamExec<Z extends ZodSchema>(
    params: LLMChatParamsStreaming<GMICloudChatOptions, GMICloudMessageOptions, Z>,
  ): Promise<GMICloudExecStreamResponse<ZodInfer<Z>>> {
    return this.exec({ ...params, stream: true });
  }

  #prepareExec(params: ExecParams): PreparedExec {
    if (!params || typeof params !== "object") throw new Error("`exec()` expects a params object.");
    const tools: BaseTool[] = Array.isArray(params.tools) ? [...params.tools] : [];
    let responseFormat = params.responseFormat;
    let schema: { safeParse: (value: unknown) => { success: boolean; data?: unknown; error?: unknown } } | undefined;
    if (responseFormat !== undefined && responseFormat !== null && isZodSchema(responseFormat)) {
      if (this.metadata.structuredOutput === false) {
        throw new Error(
          `responseFormat is not supported because structuredOutput is false for ${this.model}. ` +
            "Remove responseFormat or set structuredOutput: true.",
        );
      }
      const jsonSchema = zodSchemaToJsonSchema(responseFormat);
      if (tools.some((tool) => tool?.metadata?.name === STRUCTURED_OUTPUT_TOOL_NAME)) {
        throw new Error(`A tool named "${STRUCTURED_OUTPUT_TOOL_NAME}" conflicts with the structured output tool.`);
      }
      schema = responseFormat as never;
      tools.push({
        metadata: {
          name: STRUCTURED_OUTPUT_TOOL_NAME,
          description: "Respond with a JSON object",
          parameters: jsonSchema as never,
        },
      });
      responseFormat = undefined;
    }
    const chatParams = {
      messages: params.messages,
      ...(tools.length > 0 ? { tools } : {}),
      ...(responseFormat !== undefined ? { responseFormat } : {}),
      ...(params.additionalChatOptions !== undefined ? { additionalChatOptions: params.additionalChatOptions } : {}),
    };
    return { tools, schema, chatParams, secrets: this.#secretsFor(params) };
  }

  async #streamExec(params: ExecParams, prepared: PreparedExec): Promise<GMICloudExecStreamResponse<unknown>> {
    const stream = await this.chat({ ...prepared.chatParams, stream: true });
    const iterator = stream[Symbol.asyncIterator]();
    const lastMessage = params.messages.at(-1) as ChatMessage<GMICloudMessageOptions> | undefined;
    const previousResult = lastMessage?.options?.toolResult;
    const previousObject =
      previousResult?.name === STRUCTURED_OUTPUT_TOOL_NAME && !previousResult.isError ? previousResult.result : undefined;

    if (prepared.tools.length === 0) {
      // No tools: stream text live. Closing `stream` early aborts the HTTP request.
      let content = "";
      let reasoning = "";
      let finished = false;
      return {
        stream: (async function* () {
          try {
            while (true) {
              const next = await iterator.next();
              if (next.done) break;
              content += next.value.delta;
              reasoning += next.value.options?.reasoningContent ?? "";
              yield next.value;
            }
            finished = true;
          } finally {
            if (!finished) await iterator.return?.(undefined);
          }
        })(),
        toolCalls: [],
        invalidToolCalls: [],
        newMessages() {
          if (!finished) throw new Error("New messages are not ready yet. Call newMessages() after the stream is done.");
          return content || reasoning ? [assistantMessage(content, undefined, reasoning)] : [];
        },
        object: previousObject,
      };
    }

    // With tools, a call can start after introductory text, so read the whole response first.
    const chunks: ChatResponseChunk<GMICloudMessageOptions>[] = [];
    let content = "";
    let reasoning = "";
    let toolCall: (ToolCall | PartialToolCall)[] | undefined;
    let invalidToolCalls: ToolCallDiagnostic[] | undefined;
    let finishReason: string | null = null;
    let done = false;
    try {
      while (true) {
        const next = await iterator.next();
        if (next.done) break;
        const chunk = next.value;
        chunks.push(chunk);
        content += chunk.delta;
        reasoning += chunk.options?.reasoningContent ?? "";
        if (chunk.options?.toolCall) toolCall = chunk.options.toolCall;
        if (chunk.options?.invalidToolCalls) invalidToolCalls = chunk.options.invalidToolCalls;
        const rawChoice = primaryChoice((chunk.raw as ChatCompletionChunk | null)?.choices);
        const hasToolActivity =
          (Array.isArray(rawChoice?.delta?.tool_calls) && rawChoice.delta.tool_calls.length > 0) ||
          Boolean(chunk.options?.toolCall) ||
          Boolean(chunk.options?.invalidToolCalls);
        const reason = rawChoice?.finish_reason;
        if (reason) finishReason = reason;
        else if (hasToolActivity) finishReason = null;
      }
      done = true;
    } finally {
      if (!done) await iterator.return?.(undefined);
    }
    const message = assistantMessage(content, toolCall, reasoning);
    if (invalidToolCalls) message.options = { ...message.options, invalidToolCalls };
    const replay = (async function* () {
      yield* chunks;
    })();
    const outcome = await this.#runTools(message, finishReason, prepared, params.logger);
    const hasToolCalls = Boolean(toolCall && toolCall.length > 0);
    return {
      stream: replay,
      toolCalls: outcome.toolCalls,
      invalidToolCalls: outcome.invalidToolCalls,
      newMessages: () => (hasToolCalls || content || reasoning ? outcome.messages : []),
      object: hasToolCalls ? outcome.object : previousObject,
    };
  }

  async #runTools(
    message: ChatMessage<GMICloudMessageOptions>,
    finishReason: string | null | undefined,
    prepared: PreparedExec,
    logger: ExecParams["logger"],
  ): Promise<ToolRunOutcome> {
    const rawCalls = message.options?.toolCall ?? [];
    const invalidToolCalls: GMICloudInvalidToolCall[] = [
      ...(message.options?.invalidToolCalls ?? []).map(invalidFromDiagnostic),
    ];
    if (rawCalls.length === 0) {
      const { invalidToolCalls: _diagnostics, ...options } = message.options ?? {};
      return { messages: [{ ...message, options }], toolCalls: [], invalidToolCalls, object: undefined };
    }
    const safe = typeof finishReason === "string" && SAFE_FINISH_REASONS.has(finishReason);
    const unsafeReason = finishReason
      ? `the response ended with finish_reason "${finishReason}", so the tool call may be incomplete`
      : "the response ended without a finish_reason, so the tool call may be incomplete";

    const historyCalls: (ToolCall | PartialToolCall)[] = [];
    const plan: { call: ToolCall | PartialToolCall; input?: JSONObject; reason?: string }[] = [];
    for (const call of rawCalls) {
      const rawArgs = typeof call.input === "string" ? call.input : safeStringify(call.input);
      if (!call.name) {
        invalidToolCalls.push({ id: call.id ?? "", name: "", arguments: rawArgs, reason: "the tool call has no name" });
        continue;
      }
      historyCalls.push(call);
      if (!safe) {
        plan.push({ call, reason: unsafeReason });
        continue;
      }
      const parsed = parseToolArguments(call.input);
      plan.push(parsed.ok ? { call, input: parsed.input } : { call, reason: parsed.reason });
    }

    const options: GMICloudMessageOptions = { ...message.options };
    delete options.invalidToolCalls;
    if (historyCalls.length > 0) options.toolCall = historyCalls;
    else delete options.toolCall;
    const messages: ChatMessage<GMICloudMessageOptions>[] = [{ ...message, options }];
    const toolCalls: ToolCall[] = [];
    let object: unknown;

    for (const { call, input, reason } of plan) {
      if (input === undefined) {
        const rawArgs = typeof call.input === "string" ? call.input : safeStringify(call.input);
        invalidToolCalls.push({ id: call.id, name: call.name, arguments: rawArgs, reason: reason ?? "invalid arguments" });
        const output = `Tool ${call.name} was not called: ${reason}.`;
        logger?.error(output);
        messages.push(toolResultMessage(call.id, call.name, output, true));
        continue;
      }
      const validCall: ToolCall = { id: call.id, name: call.name, input };
      toolCalls.push(validCall);
      if (call.name === STRUCTURED_OUTPUT_TOOL_NAME && prepared.schema) {
        const result = prepared.schema.safeParse(input);
        if (result.success) {
          object = result.data;
          messages.push(toolResultMessage(call.id, call.name, result.data as JSONValue, false));
        } else {
          const output = `The output does not match the schema: ${sanitizeText(prettifyError(result.error), prepared.secrets)}`;
          messages.push(toolResultMessage(call.id, call.name, output, true));
        }
        continue;
      }
      const { output, isError } = await callTool(prepared.tools, validCall, logger, prepared.secrets);
      messages.push(toolResultMessage(call.id, call.name, output, isError));
    }
    return { messages, toolCalls, invalidToolCalls, object };
  }
}

interface PreparedExec {
  tools: BaseTool[];
  schema: { safeParse: (value: unknown) => { success: boolean; data?: unknown; error?: unknown } } | undefined;
  chatParams: {
    messages: ChatMessage<GMICloudMessageOptions>[];
    tools?: BaseTool[];
    responseFormat?: object;
    additionalChatOptions?: GMICloudChatOptions;
  };
  secrets: string[];
}

interface ToolRunOutcome {
  messages: ChatMessage<GMICloudMessageOptions>[];
  toolCalls: ToolCall[];
  invalidToolCalls: GMICloudInvalidToolCall[];
  object: unknown;
}

function invalidFromDiagnostic(call: ToolCallDiagnostic): GMICloudInvalidToolCall {
  return {
    id: call.id,
    name: call.name,
    arguments: call.arguments,
    reason: call.reason ?? "the tool call has no name",
  };
}

function safeStringify(value: unknown): string {
  try {
    return JSON.stringify(value ?? {}) ?? "";
  } catch {
    return "";
  }
}

function assistantMessage(
  content: string,
  toolCall: (ToolCall | PartialToolCall)[] | undefined,
  reasoning: string,
): ChatMessage<GMICloudMessageOptions> {
  const options: GMICloudMessageOptions = {};
  if (toolCall && toolCall.length > 0) options.toolCall = toolCall;
  if (reasoning) options.reasoningContent = reasoning;
  return { role: "assistant", content, options };
}

function toolResultMessage(id: string, name: string, output: JSONValue, isError: boolean): ChatMessage<GMICloudMessageOptions> {
  return {
    role: "user",
    content: stringifyJSONToMessageContent(output),
    options: { toolResult: { id, name, result: output, isError } },
  };
}

async function callTool(
  tools: BaseTool[],
  toolCall: ToolCall,
  logger: ExecParams["logger"],
  secrets: string[],
): Promise<{ output: JSONValue; isError: boolean }> {
  const tool = tools.find((candidate) => candidate?.metadata?.name === toolCall.name);
  if (!tool) {
    const output = `Tool ${toolCall.name} does not exist.`;
    logger?.error(output);
    return { output, isError: true };
  }
  if (typeof tool.call !== "function") {
    const output = `Tool ${toolCall.name} does not have an implementation.`;
    logger?.error(output);
    return { output, isError: true };
  }
  Settings.callbackManager.dispatchEvent("llm-tool-call", { toolCall });
  try {
    const output = (await tool.call(toolCall.input)) as JSONValue;
    assertIsJSONValue(output);
    Settings.callbackManager.dispatchEvent("llm-tool-result", {
      toolCall,
      toolResult: { tool, input: toolCall.input, output, isError: false },
    });
    logger?.log(`Tool ${toolCall.name} succeeded.`);
    return { output, isError: false };
  } catch (error) {
    const output = sanitizeText(prettifyError(error), secrets);
    logger?.error(`Tool ${toolCall.name} failed: ${output}`);
    return { output, isError: true };
  }
}

function buildChatRequest(
  llm: GMICloudLLM,
  params: ChatParams,
): { body: ChatCompletionCreateParamsBase; requestOptions: RequestOptions } {
  if (!params || typeof params !== "object") throw new Error("`chat()` expects a params object.");
  const merged: GMICloudChatOptions = { ...llm.additionalChatOptions, ...params.additionalChatOptions };
  // `model`, `messages`, and `stream` are owned by the LLM instance and the call, not by extra options.
  const {
    signal,
    headers,
    timeoutMs,
    model: _model,
    messages: _messages,
    stream: _stream,
    stream_options: _streamOptions,
    ...extra
  } = merged;
  if (extra.n !== undefined && extra.n !== null && extra.n !== 1) {
    throw new Error(`additionalChatOptions.n must be 1 (received ${String(extra.n)}); multiple choices are not supported.`);
  }
  const hasTools = Array.isArray(params.tools) && params.tools.length > 0;
  if (hasTools && !llm.supportToolCall) {
    throw new Error(
      `Tools were passed, but tool calling is disabled for ${llm.model} (supportToolCall: false). ` +
        "Remove the tools or set supportToolCall: true.",
    );
  }
  const tools = hasTools ? params.tools!.map(toGMICloudTool) : undefined;
  let responseFormat: ChatCompletionCreateParamsBase["response_format"];
  if (params.responseFormat !== undefined && params.responseFormat !== null) {
    if (llm.metadata.structuredOutput === false) {
      throw new Error(
        `responseFormat is not supported because structuredOutput is false for ${llm.model}. ` +
          "Remove responseFormat or set structuredOutput: true.",
      );
    }
    responseFormat = toGMICloudResponseFormat(params.responseFormat);
  }
  const body = dropUndefined({
    model: llm.model,
    temperature: llm.temperature,
    top_p: llm.topP,
    max_tokens: llm.maxTokens,
    ...extra,
    messages: toGMICloudMessages(params.messages),
    tools,
    response_format: responseFormat,
  } as ChatCompletionCreateParamsBase);
  if (!tools) {
    delete body.tool_choice;
    delete body.parallel_tool_calls;
  }
  const requestOptions: RequestOptions = {};
  if (signal) requestOptions.signal = signal;
  if (headers) requestOptions.headers = headers;
  if (timeoutMs !== undefined) requestOptions.timeoutMs = timeoutMs;
  return { body, requestOptions };
}

/**
 * Dispatches `llm-stream` for every chunk and one `llm-end` with the accumulated response
 * (full text, full reasoning, and the final tool calls).
 */
async function* withStreamEvents(
  chunks: AsyncGenerator<ChatResponseChunk<GMICloudMessageOptions>>,
  id: string,
): AsyncGenerator<ChatResponseChunk<GMICloudMessageOptions>> {
  let content = "";
  let reasoning = "";
  const options: GMICloudMessageOptions = {};
  const raw: ChatResponseChunk<GMICloudMessageOptions>[] = [];
  for await (const chunk of chunks) {
    content += chunk.delta;
    if (chunk.options?.reasoningContent) reasoning += chunk.options.reasoningContent;
    if (chunk.options?.toolCall) options.toolCall = chunk.options.toolCall;
    if (chunk.options?.invalidToolCalls) options.invalidToolCalls = chunk.options.invalidToolCalls;
    Settings.callbackManager.dispatchEvent("llm-stream", { id: id as never, chunk });
    raw.push(chunk);
    yield chunk;
  }
  if (reasoning) options.reasoningContent = reasoning;
  Settings.callbackManager.dispatchEvent("llm-end", {
    id: id as never,
    response: { raw, message: { role: "assistant", content, options } },
  });
}

/**
 * Converts GMI Cloud stream chunks into LlamaIndex chunks.
 *
 * - Only the first choice (`index === 0`) is read.
 * - Text arrives in `delta` as soon as the server sends it.
 * - Tool calls appear in `options.toolCall` once their id and name are known: partial argument
 *   strings while streaming, then parsed `input` objects on the chunk that carries `finish_reason`.
 *   Calls without a name are reported in `options.invalidToolCalls` instead.
 * - Reasoning text appears in `options.reasoningContent`. When tools are passed, reasoning is
 *   attached to the next text or tool call chunk instead of being sent alone.
 */
async function* streamChunks(
  stream: ChatCompletionStream,
  hasTools: boolean,
  secrets: string[],
): AsyncGenerator<ChatResponseChunk<GMICloudMessageOptions>> {
  const toolCalls = new ToolCallAccumulator();
  let pendingReasoning = "";
  let finalized = false;
  let last: ChatCompletionChunk | undefined;
  const finalOptions = (): GMICloudMessageOptions => {
    const options: GMICloudMessageOptions = {};
    const diags = toolCalls.diagnostics();
    const finalCalls = toolCalls.final();
    const valid = finalCalls.filter((_, i) => !diags[i]?.reason);
    const invalid = diags.filter((call) => Boolean(call.reason));
    if (valid.length > 0) options.toolCall = valid;
    if (invalid.length > 0) options.invalidToolCalls = invalid;
    return options;
  };
  try {
    for await (const chunk of stream) {
      last = chunk;
      const choice = primaryChoice(chunk.choices);
      if (!choice && !chunk.usage) continue;
      const delta = choice?.delta;
      const text = typeof delta?.content === "string" ? delta.content : "";
      const reasoning = typeof delta?.reasoning_content === "string" ? delta.reasoning_content : "";
      const hasRawToolDeltas = Array.isArray(delta?.tool_calls) && delta.tool_calls.length > 0;
      const toolsChanged = toolCalls.add(chunk);
      const finished = Boolean(choice?.finish_reason);
      if (hasRawToolDeltas && !finished) finalized = false;
      pendingReasoning += reasoning;

      let options: GMICloudMessageOptions = {};
      if (finished && toolCalls.size > 0) {
        options = finalOptions();
        finalized = true;
      } else if (toolsChanged) {
        const partial = toolCalls.partial();
        if (partial.length > 0) options.toolCall = partial;
      }
      const reasoningOnly = reasoning !== "" && !hasTools;
      if (!text && !options.toolCall && !options.invalidToolCalls && !finished && !chunk.usage && !reasoningOnly) continue;
      if (pendingReasoning) {
        options.reasoningContent = pendingReasoning;
        pendingReasoning = "";
      }
      yield { raw: chunk, delta: text, options };
    }
    if ((toolCalls.size > 0 && !finalized) || pendingReasoning) {
      const options = toolCalls.size > 0 && !finalized ? finalOptions() : {};
      if (pendingReasoning) options.reasoningContent = pendingReasoning;
      yield { raw: last ?? null, delta: "", options };
    }
  } catch (error) {
    throw sanitizeError(error, secrets);
  } finally {
    if (!stream.completed) stream.abort();
  }
}

/**
 * Creates a GMI Cloud LLM, the same way `openai()` or `deepseek()` create theirs.
 *
 * @example
 * ```ts
 * Settings.llm = gmicloud({ model: "Qwen/Qwen3.8-Flash", temperature: 0 });
 * ```
 */
export function gmicloud(init?: GMICloudLLMInit): GMICloudLLM {
  return new GMICloudLLM(init);
}
