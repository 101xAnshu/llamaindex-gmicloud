import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import type { ChatResponseChunk } from "@llamaindex/core/llms";
import { FunctionTool } from "@llamaindex/core/tools";
import { GmiAbortError, GmiAuthError, GmiConfigError } from "gmicloud-sdk";
import { agent } from "@llamaindex/workflow";
import { Settings } from "llamaindex";
import { z } from "zod";
import * as z3 from "zod/v3";
import {
  DEFAULT_GMICLOUD_CONTEXT_WINDOW,
  DEFAULT_GMICLOUD_MODEL,
  GMICLOUD_MODELS,
  GMICloudLLM,
  getModelInfo,
  gmicloud,
  listModels,
  type GMICloudMessageOptions,
} from "../src/index.js";
import {
  chunk,
  collect,
  completion,
  createLLM,
  jsonResponse,
  mockFetch,
  sseResponse,
  stallingSseResponse,
  usageChunk,
} from "./helpers.js";

const weatherTool = FunctionTool.from(({ city }: { city: string }) => `Sunny and 21C in ${city}.`, {
  name: "get_weather",
  description: "Get the current weather for a city.",
  parameters: z.object({ city: z.string() }),
});

describe("construction and request body", () => {
  test("gmicloud() returns a GMICloudLLM with LlamaIndex defaults", () => {
    const llm = gmicloud({ apiKey: "k" });
    expect(llm).toBeInstanceOf(GMICloudLLM);
    expect(llm.model).toBe(DEFAULT_GMICLOUD_MODEL);
    expect(llm.temperature).toBe(0.1);
    expect(llm.topP).toBe(1);
    expect(llm.supportToolCall).toBe(true);
  });

  test("does not expose the API key as an enumerable property", () => {
    const llm = gmicloud({ apiKey: "super-secret-key-123" });
    expect(JSON.stringify(llm)).not.toContain("super-secret-key-123");
    expect(Object.keys(llm)).not.toContain("apiKey");
    expect(Object.keys(llm)).not.toContain("additionalChatOptions");
  });

  test("sends model, sampling params, auth, and merged additional options", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()), {
      model: "Qwen/Qwen3.8-Flash",
      temperature: 0.4,
      topP: 0.9,
      maxTokens: 64,
      additionalChatOptions: { top_k: 20, seed: 7 },
    });
    await llm.chat({
      messages: [{ role: "user", content: "Hi" }],
      additionalChatOptions: { seed: 9, headers: { "X-Trace": "abc" }, chat_template_kwargs: { enable_thinking: false } },
    });
    const [request] = requests;
    expect(request?.url).toBe("https://api.gmi-serving.com/v1/chat/completions");
    expect(request?.headers.authorization).toBe("Bearer test-key");
    expect(request?.headers["x-trace"]).toBe("abc");
    expect(request?.body).toEqual({
      model: "Qwen/Qwen3.8-Flash",
      temperature: 0.4,
      top_p: 0.9,
      max_tokens: 64,
      top_k: 20,
      seed: 9,
      chat_template_kwargs: { enable_thinking: false },
      messages: [{ role: "user", content: "Hi" }],
      stream: false,
    });
  });

  test("never lets extra options override model, messages, or stream", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()));
    await llm.chat({
      messages: [{ role: "user", content: "Hi" }],
      additionalChatOptions: { model: "evil", messages: [], stream: true, stream_options: {} },
    });
    expect(requests[0]?.body.model).toBe(DEFAULT_GMICLOUD_MODEL);
    expect(requests[0]?.body.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(requests[0]?.body.stream).toBe(false);
    expect(requests[0]?.body.stream_options).toBeUndefined();
  });

  test("uses a custom baseURL and organization header", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()), {
      baseURL: "https://proxy.example.com/v1/",
      organizationId: "org-1",
    });
    await llm.chat({ messages: [{ role: "user", content: "Hi" }] });
    expect(requests[0]?.url).toBe("https://proxy.example.com/v1/chat/completions");
    expect(requests[0]?.headers["x-organization-id"]).toBe("org-1");
  });

  test("accepts a preconfigured client", async () => {
    const { llm: source, requests } = createLLM(() => jsonResponse(completion()));
    const llm = gmicloud({ client: source.client, model: "zai-org/GLM-5.3-Flash" });
    expect(llm.client).toBe(source.client);
    await llm.chat({ messages: [{ role: "user", content: "Hi" }] });
    expect(requests[0]?.body.model).toBe("zai-org/GLM-5.3-Flash");
  });
});

describe("API key resolution", () => {
  const saved = { GMI_API_KEY: process.env.GMI_API_KEY, GMICLOUD_API_KEY: process.env.GMICLOUD_API_KEY };
  beforeEach(() => {
    delete process.env.GMI_API_KEY;
    delete process.env.GMICLOUD_API_KEY;
  });
  afterEach(() => {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });

  test("creating the LLM without a key is fine; the first call fails with GmiConfigError", async () => {
    const llm = gmicloud();
    await expect(llm.chat({ messages: [{ role: "user", content: "Hi" }] })).rejects.toBeInstanceOf(GmiConfigError);
  });

  test("reads GMI_API_KEY from the environment", async () => {
    process.env.GMI_API_KEY = "env-key";
    const { fetch, requests } = mockFetch(() => jsonResponse(completion()));
    await gmicloud({ fetch, maxRetries: 0 }).chat({ messages: [{ role: "user", content: "Hi" }] });
    expect(requests[0]?.headers.authorization).toBe("Bearer env-key");
  });
});

describe("chat (non-streaming)", () => {
  test("returns the assistant message and the raw completion", async () => {
    const { llm } = createLLM(() => jsonResponse(completion({ content: "Bonjour" })));
    const response = await llm.chat({ messages: [{ role: "user", content: "Say hi in French" }] });
    expect(response.message).toEqual({ role: "assistant", content: "Bonjour", options: {} });
    expect((response.raw as { id: string }).id).toBe("chatcmpl-123");
  });

  test("keeps reasoning content out of the text and in options", async () => {
    const { llm } = createLLM(() => jsonResponse(completion({ content: "4", reasoning_content: "2+2=4" })));
    const response = await llm.chat({ messages: [{ role: "user", content: "2+2?" }] });
    expect(response.message.content).toBe("4");
    expect(response.message.options?.reasoningContent).toBe("2+2=4");
  });

  test("surfaces API errors as typed SDK errors", async () => {
    const { llm } = createLLM(() => jsonResponse({ error: { message: "Invalid API key" } }, 401));
    const promise = llm.chat({ messages: [{ role: "user", content: "Hi" }] });
    await expect(promise).rejects.toBeInstanceOf(GmiAuthError);
    await expect(promise).rejects.toThrow("Invalid API key");
  });

  test("rejects invalid messages before any request is sent", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()));
    await expect(llm.chat({ messages: [{ role: "user", content: [{ type: "file", data: "x", mimeType: "application/pdf" }] }] })).rejects.toThrow(
      "file",
    );
    expect(requests).toHaveLength(0);
  });

  test("complete() works on top of chat()", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion({ content: "Done." })));
    const result = await llm.complete({ prompt: "Finish this" });
    expect(result.text).toBe("Done.");
    expect(requests[0]?.body.messages).toEqual([{ role: "user", content: "Finish this" }]);
  });
});

describe("tool calling", () => {
  test("sends tools and parses tool calls from the response", async () => {
    const { llm, requests } = createLLM(() =>
      jsonResponse(completion({ content: null, tool_calls: [{ id: "call_1", name: "get_weather", arguments: '{"city":"Berlin"}' }] })),
    );
    const response = await llm.chat({
      messages: [{ role: "user", content: "Weather in Berlin?" }],
      tools: [weatherTool],
      additionalChatOptions: { tool_choice: "auto" },
    });
    expect(requests[0]?.body.tools).toEqual([
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Get the current weather for a city.",
          parameters: expect.objectContaining({ type: "object", properties: { city: { type: "string" } } }),
        },
      },
    ]);
    expect(requests[0]?.body.tool_choice).toBe("auto");
    expect(response.message.options?.toolCall).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Berlin" } }]);
  });

  test("drops an empty tools array and tool-only options", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()));
    await llm.chat({
      messages: [{ role: "user", content: "Hi" }],
      tools: [],
      additionalChatOptions: { tool_choice: "required", parallel_tool_calls: true },
    });
    expect(requests[0]?.body.tools).toBeUndefined();
    expect(requests[0]?.body.tool_choice).toBeUndefined();
    expect(requests[0]?.body.parallel_tool_calls).toBeUndefined();
  });

  test("exec() runs the tool and the follow-up chat sends the result as a tool message", async () => {
    const { llm, requests } = createLLM((_request, index) =>
      index === 0
        ? jsonResponse(completion({ content: "", tool_calls: [{ id: "call_1", name: "get_weather", arguments: '{"city":"Berlin"}' }] }))
        : jsonResponse(completion({ content: "It is sunny in Berlin." })),
    );
    const messages = [{ role: "user" as const, content: "Weather in Berlin?" }];
    const first = await llm.exec({ messages, tools: [weatherTool] });
    expect(first.toolCalls).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Berlin" } }]);
    expect(first.newMessages).toHaveLength(2);
    expect(first.newMessages[1]?.content).toBe("Sunny and 21C in Berlin.");

    const second = await llm.exec({ messages: [...messages, ...first.newMessages], tools: [weatherTool] });
    expect(second.toolCalls).toEqual([]);
    expect(second.newMessages[0]?.content).toBe("It is sunny in Berlin.");
    expect(requests[1]?.body.messages).toEqual([
      { role: "user", content: "Weather in Berlin?" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Berlin"}' } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "Sunny and 21C in Berlin." },
    ]);
  });
});

describe("streaming", () => {
  test("streams text deltas and requests usage", async () => {
    const { llm, requests } = createLLM(() =>
      sseResponse([
        chunk({ role: "assistant", content: "" }),
        chunk({ content: "Hel" }),
        chunk({ content: "lo" }),
        chunk({}, "stop"),
        usageChunk(5, 2),
      ]),
    );
    const stream = await llm.chat({ messages: [{ role: "user", content: "Hi" }], stream: true });
    const chunks = await collect(stream);
    expect(requests[0]?.body.stream).toBe(true);
    expect(requests[0]?.body.stream_options).toEqual({ include_usage: true });
    expect(chunks.map((c) => c.delta)).toEqual(["Hel", "lo", "", ""]);
    expect((chunks[2]?.raw as { choices: { finish_reason: string }[] }).choices[0]?.finish_reason).toBe("stop");
    expect((chunks[3]?.raw as { usage: { total_tokens: number } }).usage.total_tokens).toBe(7);
  });

  test("streamUsage: false omits stream_options", async () => {
    const { llm, requests } = createLLM(() => sseResponse([chunk({ content: "x" }, "stop")]), { streamUsage: false });
    await collect(await llm.chat({ messages: [{ role: "user", content: "Hi" }], stream: true }));
    expect(requests[0]?.body.stream_options).toBeUndefined();
  });

  test("merges argument chunks for several tool calls and emits parsed calls on finish", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        chunk({ role: "assistant", content: null }),
        chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: "" } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }),
        chunk({ tool_calls: [{ index: 1, id: "call_b", type: "function", function: { name: "get_weather", arguments: '{"city"' } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }] }),
        chunk({ tool_calls: [{ index: 1, function: { arguments: ':"Rome"}' } }] }),
        chunk({}, "tool_calls"),
      ]),
    );
    const chunks = await collect(await llm.chat({ messages: [{ role: "user", content: "Weather?" }], tools: [weatherTool], stream: true }));
    expect(chunks[0]?.options?.toolCall).toEqual([{ id: "call_a", name: "get_weather", input: "" }]);
    expect(chunks.at(-2)?.options?.toolCall).toEqual([
      { id: "call_a", name: "get_weather", input: '{"city":"Paris"}' },
      { id: "call_b", name: "get_weather", input: '{"city":"Rome"}' },
    ]);
    expect(chunks.at(-1)?.options?.toolCall).toEqual([
      { id: "call_a", name: "get_weather", input: { city: "Paris" } },
      { id: "call_b", name: "get_weather", input: { city: "Rome" } },
    ]);
  });

  test("keeps truncated tool arguments as a raw string", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: '{"city":"Ber' } }] }),
        chunk({}, "length"),
      ]),
    );
    const chunks = await collect(await llm.chat({ messages: [{ role: "user", content: "x" }], tools: [weatherTool], stream: true }));
    expect(chunks.at(-1)?.options?.toolCall).toEqual([{ id: "call_a", name: "get_weather", input: '{"city":"Ber' }]);
  });

  test("emits the final tool calls even when the stream ends without finish_reason", async () => {
    const { llm } = createLLM(() =>
      sseResponse([chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: '{"city":"Oslo"}' } }] })]),
    );
    const chunks = await collect(await llm.chat({ messages: [{ role: "user", content: "x" }], tools: [weatherTool], stream: true }));
    expect(chunks.at(-1)?.options?.toolCall).toEqual([{ id: "call_a", name: "get_weather", input: { city: "Oslo" } }]);
  });

  test("streams reasoning chunks on their own when no tools are passed", async () => {
    const { llm } = createLLM(() =>
      sseResponse([chunk({ reasoning_content: "Think" }), chunk({ reasoning_content: "ing." }), chunk({ content: "Answer" }, "stop")]),
    );
    const chunks = await collect(await llm.chat({ messages: [{ role: "user", content: "x" }], stream: true }));
    expect(chunks.map((c) => [c.delta, c.options?.reasoningContent])).toEqual([
      ["", "Think"],
      ["", "ing."],
      ["Answer", undefined],
    ]);
  });

  test("attaches reasoning to the first tool call chunk when tools are passed", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        chunk({ reasoning_content: "I should call the tool." }),
        chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: '{"city":"Oslo"}' } }] }),
        chunk({}, "tool_calls"),
      ]),
    );
    const chunks = await collect(await llm.chat({ messages: [{ role: "user", content: "x" }], tools: [weatherTool], stream: true }));
    expect(chunks[0]?.options?.toolCall).toBeDefined();
    expect(chunks[0]?.options?.reasoningContent).toBe("I should call the tool.");
  });

  test("exec({ stream: true }) detects streamed tool calls and runs the tool", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        chunk({ role: "assistant" }),
        chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: '{"city":' } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: '"Lima"}' } }] }),
        chunk({}, "tool_calls"),
      ]),
    );
    const result = await llm.exec({ messages: [{ role: "user", content: "Weather in Lima?" }], tools: [weatherTool], stream: true });
    expect(result.toolCalls).toEqual([{ id: "call_a", name: "get_weather", input: { city: "Lima" } }]);
    expect(result.newMessages().at(-1)?.content).toBe("Sunny and 21C in Lima.");
  });

  test("HTTP errors are thrown by chat() before iteration starts", async () => {
    const { llm } = createLLM(() => jsonResponse({ error: "bad key" }, 401));
    await expect(llm.chat({ messages: [{ role: "user", content: "x" }], stream: true })).rejects.toBeInstanceOf(GmiAuthError);
  });

  test("an AbortSignal cancels an in-flight stream", async () => {
    const controller = new AbortController();
    const { llm } = createLLM((request) => stallingSseResponse(chunk({ content: "first" }), request.signal));
    const stream = await llm.chat({
      messages: [{ role: "user", content: "x" }],
      stream: true,
      additionalChatOptions: { signal: controller.signal },
    });
    const seen: string[] = [];
    const consume = (async () => {
      for await (const part of stream) {
        seen.push(part.delta);
        controller.abort();
      }
    })();
    await expect(consume).rejects.toBeInstanceOf(GmiAbortError);
    expect(seen).toEqual(["first"]);
  });

  test("breaking out of the loop aborts the HTTP request", async () => {
    let signal: AbortSignal | null | undefined;
    const { llm } = createLLM((request) => {
      signal = request.signal;
      return stallingSseResponse(chunk({ content: "first" }), request.signal);
    });
    const stream = await llm.chat({ messages: [{ role: "user", content: "x" }], stream: true });
    for await (const _part of stream) break;
    expect(signal?.aborted).toBe(true);
  });

  test("complete({ stream: true }) yields text", async () => {
    const { llm } = createLLM(() => sseResponse([chunk({ content: "A" }), chunk({ content: "B" }, "stop")]));
    const parts = await collect(await llm.complete({ prompt: "x", stream: true }));
    expect(parts.map((p) => p.text).join("")).toBe("AB");
  });
});

describe("structured output", () => {
  const City = z.object({ city: z.string(), population: z.number() });

  test("a Zod schema becomes a json_schema response format", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion({ content: '{"city":"Tokyo","population":14}' })));
    const response = await llm.chat({ messages: [{ role: "user", content: "Tokyo" }], responseFormat: City });
    expect(requests[0]?.body.response_format).toEqual({
      type: "json_schema",
      json_schema: {
        name: "response_format",
        schema: {
          type: "object",
          properties: { city: { type: "string" }, population: { type: "number" } },
          required: ["city", "population"],
        },
      },
    });
    expect(City.parse(JSON.parse(response.message.content as string))).toEqual({ city: "Tokyo", population: 14 });
  });

  test("a JSON Schema object is wrapped and named from its title", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion({ content: "{}" })));
    const schema = { title: "City Info", type: "object", properties: { city: { type: "string" } } };
    await llm.chat({ messages: [{ role: "user", content: "x" }], responseFormat: schema });
    expect(requests[0]?.body.response_format).toEqual({ type: "json_schema", json_schema: { name: "City_Info", schema } });
  });

  test("OpenAI-style response formats pass through", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion({ content: "{}" })));
    await llm.chat({ messages: [{ role: "user", content: "x" }], responseFormat: { type: "json_object" } });
    expect(requests[0]?.body.response_format).toEqual({ type: "json_object" });
    await expect(
      llm.chat({ messages: [{ role: "user", content: "x" }], responseFormat: { type: "json_schema" } }),
    ).rejects.toThrow("needs a `json_schema` object");
  });

  test("complete() forwards responseFormat", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion({ content: '{"city":"Oslo","population":1}' })));
    await llm.complete({ prompt: "Oslo", responseFormat: City });
    expect(requests[0]?.body.response_format?.type).toBe("json_schema");
  });

  test("Zod 3 schemas get a clear error", async () => {
    const { llm } = createLLM(() => jsonResponse(completion()));
    await expect(
      llm.chat({ messages: [{ role: "user", content: "x" }], responseFormat: z3.object({ a: z3.string() }) }),
    ).rejects.toThrow("Zod 3 schemas are not supported");
  });

  test("responseFormat is rejected when structuredOutput is disabled", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()), { structuredOutput: false });
    await expect(llm.chat({ messages: [{ role: "user", content: "x" }], responseFormat: City })).rejects.toThrow(
      "structuredOutput is false",
    );
    expect(requests).toHaveLength(0);
  });

  test("exec() with a Zod responseFormat returns a parsed object via the format_output tool", async () => {
    const { llm, requests } = createLLM(() =>
      jsonResponse(
        completion({ content: "", tool_calls: [{ id: "call_1", name: "format_output", arguments: '{"city":"Tokyo","population":14}' }] }),
      ),
    );
    const result = await llm.exec({ messages: [{ role: "user", content: "Tokyo" }], responseFormat: City });
    expect(result.object).toEqual({ city: "Tokyo", population: 14 });
    expect(requests[0]?.body.tools[0].function.name).toBe("format_output");
    expect(requests[0]?.body.response_format).toBeUndefined();
  });
});

describe("metadata", () => {
  test("uses curated metadata for known models", () => {
    const llm = gmicloud({ apiKey: "k", model: "deepseek-ai/DeepSeek-V3-0324", maxTokens: 512 });
    expect(llm.metadata).toEqual({
      model: "deepseek-ai/DeepSeek-V3-0324",
      temperature: 0.1,
      topP: 1,
      maxTokens: 512,
      contextWindow: 128_000,
      tokenizer: undefined,
      structuredOutput: true,
    });
  });

  test("lookup is case-insensitive", () => {
    expect(getModelInfo("QWEN/qwen3.8-max")).toMatchObject({ contextWindow: 262_144, known: true });
  });

  test("unknown models get a safe fallback", () => {
    const llm = gmicloud({ apiKey: "k", model: "acme/brand-new-model" });
    expect(llm.metadata.contextWindow).toBe(DEFAULT_GMICLOUD_CONTEXT_WINDOW);
    expect(llm.supportToolCall).toBe(true);
    expect(getModelInfo("acme/brand-new-model").known).toBe(false);
  });

  test("init overrides win", () => {
    const llm = gmicloud({ apiKey: "k", contextWindow: 8192, supportToolCall: false, structuredOutput: false });
    expect(llm.metadata.contextWindow).toBe(8192);
    expect(llm.metadata.structuredOutput).toBe(false);
    expect(llm.supportToolCall).toBe(false);
  });

  test("the default model is in the curated table", () => {
    expect(DEFAULT_GMICLOUD_MODEL in GMICLOUD_MODELS).toBe(true);
  });
});

describe("listModels", () => {
  test("maps the live catalog", async () => {
    const { fetch, requests } = mockFetch(() =>
      jsonResponse({
        object: "list",
        data: [
          { id: "deepseek-ai/DeepSeek-V4-Flash", object: "model", name: "DeepSeek V4 Flash", context_length: 1048575, owned_by: "gmi" },
          { id: "acme/new", object: "model" },
        ],
      }),
    );
    const models = await listModels({ apiKey: "k", fetch, maxRetries: 0 });
    expect(requests[0]?.url).toBe("https://api.gmi-serving.com/v1/models");
    expect(models.map(({ raw: _raw, ...rest }) => rest)).toEqual([
      { id: "deepseek-ai/DeepSeek-V4-Flash", name: "DeepSeek V4 Flash", contextLength: 1048575, ownedBy: "gmi" },
      { id: "acme/new" },
    ]);
  });

  test("llm.listModels() reuses the LLM's client", async () => {
    const { llm, requests } = createLLM(() => jsonResponse({ object: "list", data: [{ id: "a", object: "model" }] }));
    expect((await llm.listModels()).map((m) => m.id)).toEqual(["a"]);
    expect(requests[0]?.headers.authorization).toBe("Bearer test-key");
  });
});

describe("LlamaIndex compatibility", () => {
  test("works as Settings.llm", async () => {
    expect(() => Settings.llm).toThrow("Cannot find LLM");
    const { llm } = createLLM(() => jsonResponse(completion({ content: "From settings" })));
    Settings.llm = llm;
    expect(Settings.llm).toBe(llm);
    const response = await Settings.llm.chat({ messages: [{ role: "user", content: "Hi" }] });
    expect(response.message.content).toBe("From settings");
  });

  test("drives a @llamaindex/workflow agent through a streamed tool call", async () => {
    const { llm, requests } = createLLM((_request, index) =>
      index === 0
        ? sseResponse([
            chunk({ role: "assistant" }),
            chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":' } }] }),
            chunk({ tool_calls: [{ index: 0, function: { arguments: '"Berlin"}' } }] }),
            chunk({}, "tool_calls"),
          ])
        : sseResponse([chunk({ content: "Sunny in " }), chunk({ content: "Berlin." }, "stop")]),
    );
    const weatherAgent = agent({ llm, tools: [weatherTool] });
    const result = await weatherAgent.run("Weather in Berlin?");
    expect(result.data.result).toBe("Sunny in Berlin.");
    expect(requests).toHaveLength(2);
    expect(requests[1]?.body.messages.slice(-2)).toEqual([
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Berlin"}' } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "Sunny and 21C in Berlin." },
    ]);
  });

  test("Settings.withLLM scopes the LLM", async () => {
    const { llm } = createLLM(() => jsonResponse(completion()));
    expect(Settings.withLLM(llm, () => Settings.llm)).toBe(llm);
  });

  test("dispatches llm-start, llm-stream, and llm-end events", async () => {
    const events: string[] = [];
    let endContent: unknown;
    let endToolCall: unknown;
    const onStart = () => events.push("llm-start");
    const onStream = () => events.push("llm-stream");
    const onEnd = (event: { detail: { response: { message: { content: unknown; options?: unknown } } } }) => {
      events.push("llm-end");
      endContent = event.detail.response.message.content;
      endToolCall = (event.detail.response.message.options as GMICloudMessageOptions | undefined)?.toolCall;
    };
    Settings.callbackManager.on("llm-start", onStart);
    Settings.callbackManager.on("llm-stream", onStream);
    Settings.callbackManager.on("llm-end", onEnd);
    try {
      const { llm } = createLLM(() =>
        sseResponse([
          chunk({ content: "Hi" }),
          chunk({ tool_calls: [{ index: 0, id: "c", type: "function", function: { name: "get_weather", arguments: '{"city":"X"}' } }] }),
          chunk({}, "tool_calls"),
        ]),
      );
      const stream = await llm.chat({ messages: [{ role: "user", content: "x" }], tools: [weatherTool], stream: true });
      const chunks: ChatResponseChunk<GMICloudMessageOptions>[] = await collect(stream);
      expect(chunks.length).toBe(3);
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(events[0]).toBe("llm-start");
      expect(events.filter((e) => e === "llm-stream")).toHaveLength(3);
      expect(events.at(-1)).toBe("llm-end");
      expect(endContent).toBe("Hi");
      expect(endToolCall).toEqual([{ id: "c", name: "get_weather", input: { city: "X" } }]);
    } finally {
      Settings.callbackManager.off("llm-start", onStart);
      Settings.callbackManager.off("llm-stream", onStream);
      Settings.callbackManager.off("llm-end", onEnd as never);
    }
  });
});
