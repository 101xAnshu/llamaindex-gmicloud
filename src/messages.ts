import type {
  BaseTool,
  ChatMessage,
  MessageContent,
  MessageContentDetail,
  PartialToolCall,
  ToolCall,
} from "@llamaindex/core/llms";
import type { JSONObject } from "@llamaindex/core/global";
import { GmiStreamError } from "gmicloud-sdk";
import type {
  ChatCompletion,
  ChatCompletionChunk,
  ChatCompletionContentPart,
  ChatCompletionContentPartText,
  ChatCompletionMessageParam,
  ChatCompletionMessageToolCall,
  ChatCompletionTool,
} from "gmicloud-sdk";

/** Message options this integration reads and writes, on top of LlamaIndex's tool call options. */
export interface GMICloudMessageOptions {
  /** Tool calls requested by the assistant. */
  toolCall?: (ToolCall | PartialToolCall)[];
  /** Result of a tool call, sent back to the model as a `tool` message. */
  toolResult?: { id: string; result: unknown; isError: boolean; name?: string };
  /** Chain-of-thought text from reasoning models (DeepSeek, Qwen, GLM, MiniMax, and others). */
  reasoningContent?: string;
  /** Tool calls the model sent without a name. They are diagnostic only and are never sent back or executed. */
  invalidToolCalls?: ToolCallDiagnostic[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function dataUrl(mimeType: string, data: string): string {
  return data.startsWith("data:") ? data : `data:${mimeType};base64,${data}`;
}

function audioFormat(mimeType: string): string {
  const subtype = mimeType.split("/")[1]?.split(";")[0]?.toLowerCase() ?? "wav";
  if (subtype === "mpeg" || subtype === "mp3") return "mp3";
  if (subtype === "x-wav" || subtype === "wave") return "wav";
  return subtype;
}

/** Concatenates the text parts of message content, ignoring images and other media. */
export function contentToText(content: MessageContent | null | undefined): string {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return String(content);
  return content
    .filter((part): part is { type: "text"; text: string } => part?.type === "text" && typeof part.text === "string")
    .map((part) => part.text)
    .join("");
}

/** Converts one LlamaIndex content part into a GMI Cloud (OpenAI-compatible) content part. */
export function toGMICloudContentPart(part: MessageContentDetail): ChatCompletionContentPart {
  if (!isRecord(part)) throw new Error("Invalid message content part: expected an object.");
  switch (part.type) {
    case "text":
      if (typeof part.text !== "string") throw new Error('Invalid "text" content part: `text` must be a string.');
      return { type: "text", text: part.text };
    case "image_url": {
      const url = isRecord(part.image_url) ? part.image_url.url : undefined;
      if (typeof url !== "string" || !url) throw new Error('Invalid "image_url" content part: expected `image_url.url`.');
      const nested = isRecord(part.image_url) ? (part.image_url as { detail?: unknown }).detail : undefined;
      const detail = part.detail ?? nested;
      return {
        type: "image_url",
        image_url: detail === "auto" || detail === "low" || detail === "high" ? { url, detail } : { url },
      };
    }
    case "image":
      if (typeof part.data !== "string" || !part.data) throw new Error('Invalid "image" content part: `data` is empty.');
      return { type: "image_url", image_url: { url: dataUrl(part.mimeType || "image/png", part.data) } };
    case "audio":
      if (typeof part.data !== "string" || !part.data) throw new Error('Invalid "audio" content part: `data` is empty.');
      return { type: "input_audio", input_audio: { data: part.data, format: audioFormat(part.mimeType || "audio/wav") } };
    case "video":
      if (typeof part.data !== "string" || !part.data) throw new Error('Invalid "video" content part: `data` is empty.');
      return {
        type: "video_url",
        video_url: { url: /^https?:\/\//i.test(part.data) ? part.data : dataUrl(part.mimeType || "video/mp4", part.data) },
      };
    case "file":
      throw new Error(
        `GMI Cloud chat models do not accept "file" content parts (received ${part.mimeType || "unknown type"}). ` +
          "Extract the text first, for example with a LlamaIndex reader.",
      );
    default:
      throw new Error(`Unsupported message content part type: "${String((part as { type?: unknown }).type)}".`);
  }
}

function toUserContent(content: MessageContent): string | ChatCompletionContentPart[] {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) throw new Error("Invalid message content: expected a string or an array of parts.");
  return content.map(toGMICloudContentPart);
}

function toTextOnlyContent(content: MessageContent, role: string): string | ChatCompletionContentPartText[] {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) throw new Error("Invalid message content: expected a string or an array of parts.");
  const parts = content.map(toGMICloudContentPart);
  for (const part of parts) {
    if (part.type !== "text") throw new Error(`GMI Cloud ${role} messages only accept text, received "${part.type}".`);
  }
  const textParts = parts as ChatCompletionContentPartText[];
  return textParts.length === 1 && textParts[0] ? textParts[0].text : textParts;
}

function isContentParts(value: unknown): value is MessageContentDetail[] {
  return Array.isArray(value) && value.length > 0 && value.every((part) => isRecord(part) && typeof part.type === "string");
}

function isEmpty(value: unknown): boolean {
  return value === undefined || value === null || value === "" || (Array.isArray(value) && value.length === 0);
}

/**
 * Tool output can arrive as message text (`exec()`), as a raw JSON value in `content`
 * (`@llamaindex/workflow` agents), or only in `toolResult.result`.
 */
function stringifyToolResult(content: unknown, result: unknown): string {
  // Structured results keep their exact JSON. LlamaIndex's message content for them is a
  // display string (top-level quotes stripped), which is not valid JSON for the model.
  if (typeof result === "object" && result !== null) {
    try {
      const json = JSON.stringify(result);
      if (typeof json === "string") return json;
    } catch {
      // Cyclic or otherwise unserializable: fall back to the message content.
    }
  }
  if (isContentParts(content)) {
    const text = contentToText(content);
    if (text) return text;
  }
  const value = isEmpty(content) || isContentParts(content) ? result : content;
  if (typeof value === "string") return value;
  if (value === undefined || value === null) return "";
  return JSON.stringify(value);
}

function toGMICloudToolCall(call: ToolCall | PartialToolCall, index: number): ChatCompletionMessageToolCall {
  if (!call || typeof call.name !== "string" || !call.name) {
    throw new Error(`Invalid tool call at index ${index}: \`name\` is required.`);
  }
  return {
    id: call.id || `call_${index}`,
    type: "function",
    function: {
      name: call.name,
      arguments: typeof call.input === "string" ? call.input : JSON.stringify(call.input ?? {}),
    },
  };
}

/** Converts one LlamaIndex chat message into a GMI Cloud chat completion message. */
export function toGMICloudMessage(message: ChatMessage<object>): ChatCompletionMessageParam {
  if (!isRecord(message)) throw new Error("Invalid chat message: expected an object.");
  const options = (isRecord(message.options) ? message.options : {}) as GMICloudMessageOptions;
  const content = message.content ?? "";

  if (isRecord(options.toolResult)) {
    const { id, result } = options.toolResult;
    if (typeof id !== "string" || !id) throw new Error("Invalid tool result: `toolResult.id` is required.");
    return { role: "tool", tool_call_id: id, content: stringifyToolResult(content, result) };
  }

  if (Array.isArray(options.toolCall) && options.toolCall.length > 0) {
    const text = contentToText(content);
    return {
      role: "assistant",
      content: text || null,
      tool_calls: options.toolCall.map(toGMICloudToolCall),
      ...(options.reasoningContent ? { reasoning_content: options.reasoningContent } : {}),
    };
  }

  switch (message.role) {
    case "system":
      return { role: "system", content: toTextOnlyContent(content, "system") };
    case "developer":
      return { role: "developer", content: toTextOnlyContent(content, "developer") };
    case "assistant":
      return {
        role: "assistant",
        content: contentToText(content),
        ...(options.reasoningContent ? { reasoning_content: options.reasoningContent } : {}),
      };
    case "user":
    case "memory":
      return { role: "user", content: toUserContent(content) };
    default:
      throw new Error(`Unsupported chat message role: "${String(message.role)}".`);
  }
}

/** Converts LlamaIndex chat messages into GMI Cloud chat completion messages. */
export function toGMICloudMessages(messages: ChatMessage<object>[]): ChatCompletionMessageParam[] {
  if (!Array.isArray(messages)) throw new Error("`messages` must be an array.");
  return messages.map(toGMICloudMessage);
}

/** Converts a LlamaIndex tool into a GMI Cloud (OpenAI-compatible) function tool. */
export function toGMICloudTool(tool: BaseTool): ChatCompletionTool {
  const metadata = tool?.metadata;
  if (!metadata || typeof metadata.name !== "string" || !metadata.name) {
    throw new Error("Invalid tool: `metadata.name` is required.");
  }
  const parameters = isRecord(metadata.parameters)
    ? (metadata.parameters as Record<string, unknown>)
    : { type: "object", properties: {} };
  return {
    type: "function",
    function: {
      name: metadata.name,
      ...(metadata.description ? { description: metadata.description } : {}),
      parameters,
    },
  };
}

/** Result of strictly parsing tool call arguments for execution. */
export type ToolArgumentsResult =
  | { ok: true; input: JSONObject }
  | { ok: false; reason: string };

/**
 * Strictly parses tool call arguments for execution. Only a complete JSON object is accepted;
 * an empty string means a zero-argument call (`{}`). Truncated JSON, arrays, primitives, and
 * `null` are rejected with a reason instead of throwing.
 */
export function parseToolArguments(args: unknown): ToolArgumentsResult {
  if (isRecord(args)) return { ok: true, input: args as JSONObject };
  if (typeof args !== "string") return { ok: false, reason: "arguments are not a JSON object" };
  const trimmed = args.trim();
  if (trimmed === "") return { ok: true, input: {} };
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { ok: false, reason: "arguments are not valid JSON (the output may have been cut off)" };
  }
  if (!isRecord(parsed)) {
    const kind = Array.isArray(parsed) ? "an array" : parsed === null ? "null" : `a ${typeof parsed}`;
    return { ok: false, reason: `arguments must be a JSON object, received ${kind}` };
  }
  return { ok: true, input: parsed as JSONObject };
}

/**
 * Parses a tool call's JSON arguments. Valid JSON objects become a `ToolCall`; anything
 * else stays a `PartialToolCall` with the raw string so the caller can see what the model sent.
 */
export function parseToolCall(id: string, name: string, args: string): ToolCall | PartialToolCall {
  const parsed = parseToolArguments(args);
  return parsed.ok ? { id, name, input: parsed.input } : { id, name, input: args };
}

type AnyChoice = { index?: number | null | undefined };

/**
 * Returns the first choice (`index === 0`). Choices that carry another index belong to other
 * completions (`n > 1`) and are ignored so they can never mix into the first one.
 */
export function primaryChoice<C extends AnyChoice>(choices: readonly C[] | null | undefined): C | undefined {
  if (!Array.isArray(choices) || choices.length === 0) return undefined;
  const indexed = choices.find((choice) => typeof choice?.index === "number" && choice.index === 0);
  if (indexed) return indexed;
  const first = choices[0];
  return first && (typeof first.index !== "number" || first.index === 0) ? first : undefined;
}

/** Extracts the assistant message from a non-streaming completion. */
function serializeNonStringArgs(value: unknown): string {
  try {
    return JSON.stringify(value) ?? String(value);
  } catch {
    return String(value);
  }
}

export function fromGMICloudCompletion(completion: ChatCompletion): ChatMessage<GMICloudMessageOptions> {
  const choice = primaryChoice(completion?.choices);
  if (!choice) throw new Error("GMI Cloud returned a completion without choices.");
  const message = choice.message ?? { role: "assistant", content: null };
  const options: GMICloudMessageOptions = {};
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    const named: (ToolCall | PartialToolCall)[] = [];
    const invalid: ToolCallDiagnostic[] = [];
    message.tool_calls.forEach((call, index) => {
      const id = typeof call?.id === "string" && call.id ? call.id : `call_${index}`;
      const name = typeof call?.function?.name === "string" ? call.function.name : "";
      const rawArgs = call?.function?.arguments;
      const nonStringArgs = rawArgs !== undefined && typeof rawArgs !== "string";
      const args = typeof rawArgs === "string" ? rawArgs : nonStringArgs ? serializeNonStringArgs(rawArgs) : "";
      if (!name) {
        invalid.push({
          index,
          id: typeof call?.id === "string" ? call.id : "",
          name: "",
          arguments: args,
          reason: "the tool call has no name",
        });
      } else if (nonStringArgs) {
        invalid.push({
          index,
          id,
          name,
          arguments: args,
          reason: "tool call arguments must be a JSON string",
        });
      } else {
        named.push(parseToolCall(id, name, args));
      }
    });
    if (named.length > 0) options.toolCall = named;
    if (invalid.length > 0) options.invalidToolCalls = invalid;
  }
  if (typeof message.reasoning_content === "string" && message.reasoning_content) {
    options.reasoningContent = message.reasoning_content;
  }
  return { role: "assistant", content: message.content ?? "", options };
}

interface ToolCallState {
  id: string;
  name: string;
  args: string;
  nonStringArgs: boolean;
}

/** Raw state of one streamed tool call, for diagnostics. Never execute these directly. */
export interface ToolCallDiagnostic {
  index: number;
  /** Empty when the server has not sent an id. */
  id: string;
  /** Empty when the server has not sent a name. */
  name: string;
  /** Raw argument text received so far. */
  arguments: string;
  /** Present when the raw tool call failed structural checks before JSON parsing. */
  reason?: string;
}

/**
 * Accumulates streamed tool call deltas. GMI Cloud (like OpenAI) sends the call id and
 * name once, then argument fragments keyed by `index`; several calls can interleave.
 *
 * A call is only reported once its identity (`id` and `name`) is known, so its id never
 * changes during a stream. Argument fragments that arrive earlier are buffered. If a server
 * never sends an id, `final()` assigns one stable fallback id (`call_<index>`) at the end.
 * A different non-empty id or name on the same index throws `GmiStreamError`.
 */
export class ToolCallAccumulator {
  readonly #calls = new Map<number, ToolCallState>();

  /** Number of tool call indices seen so far, including calls whose identity is still unknown. */
  get size(): number {
    return this.#calls.size;
  }

  /** Number of calls whose id and name are both known. */
  get readySize(): number {
    let count = 0;
    for (const call of this.#calls.values()) if (call.id && call.name) count += 1;
    return count;
  }

  /**
   * Applies the tool call deltas from the first choice of one chunk. Returns `true` when a
   * call whose identity is known changed (or became known).
   */
  add(chunk: ChatCompletionChunk): boolean {
    const deltas = primaryChoice(chunk?.choices)?.delta?.tool_calls;
    if (!Array.isArray(deltas) || deltas.length === 0) return false;
    let changed = false;
    for (const [position, delta] of deltas.entries()) {
      if (!delta || typeof delta !== "object") continue;
      const index = typeof delta.index === "number" ? delta.index : position;
      let state = this.#calls.get(index);
      if (!state) {
        state = { id: "", name: "", args: "", nonStringArgs: false };
        this.#calls.set(index, state);
      }
      const wasReady = Boolean(state.id && state.name && !state.nonStringArgs);
      const id = typeof delta.id === "string" ? delta.id : "";
      const name = typeof delta.function?.name === "string" ? delta.function.name : "";
      const rawArgs = delta.function?.arguments;
      const nonStringArgs = rawArgs !== undefined && typeof rawArgs !== "string";
      const args = typeof rawArgs === "string" ? rawArgs : "";
      if (id) {
        if (state.id && state.id !== id) {
          throw new GmiStreamError(
            `Tool call at index ${index} changed its id from "${state.id}" to "${id}" within one response.`,
          );
        }
        state.id = id;
      }
      if (name) {
        if (state.name && state.name !== name) {
          throw new GmiStreamError(
            `Tool call at index ${index} changed its name from "${state.name}" to "${name}" within one response.`,
          );
        }
        state.name = name;
      }
      if (nonStringArgs) {
        state.nonStringArgs = true;
        state.args += serializeNonStringArgs(rawArgs);
      } else {
        state.args += args;
      }
      const isReady = Boolean(state.id && state.name && !state.nonStringArgs);
      if (isReady && (!wasReady || args)) changed = true;
    }
    return changed;
  }

  /** Calls whose id and name are known and arguments are strings, for in-progress chunks. */
  partial(): PartialToolCall[] {
    return this.#sorted()
      .filter(([, call]) => call.id && call.name && !call.nonStringArgs)
      .map(([, call]) => ({ id: call.id, name: call.name, input: call.args }));
  }

  /**
   * Every call with parsed arguments (malformed arguments stay raw strings). Calls without an
   * id get the stable fallback `call_<index>`; calls without a name keep an empty name.
   */
  final(): (ToolCall | PartialToolCall)[] {
    return this.#sorted().map(([index, call]) => parseToolCall(call.id || `call_${index}`, call.name, call.args));
  }

  /** Raw per-index state, for diagnostics. */
  diagnostics(): ToolCallDiagnostic[] {
    return this.#sorted().map(([index, call]) => ({
      index,
      id: call.id,
      name: call.name,
      arguments: call.args,
      ...(!call.name
        ? { reason: "the tool call has no name" }
        : call.nonStringArgs
          ? { reason: "tool call arguments must be a JSON string" }
          : {}),
    }));
  }

  #sorted(): [number, ToolCallState][] {
    return [...this.#calls.entries()].sort(([a], [b]) => a - b);
  }
}
