import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { withEventCaller } from "@llamaindex/core/global";
import { FunctionTool } from "@llamaindex/core/tools";
import { agent } from "@llamaindex/workflow";
import { Settings } from "llamaindex";
import { GmiApiError, GmiAuthError, GmiClient, GmiError, GmiRateLimitError, GmiStreamError } from "gmicloud-sdk";
import { z } from "zod";
import * as z3 from "zod/v3";
import {
  GMICloudToolError,
  ToolCallAccumulator,
  createGMICloudImageTool,
  createGMICloudTtsTool,
  createGMICloudVideoTool,
  isPublicHttpUrl,
  listModels,
  sanitizeError,
  sanitizeText,
  toGMICloudMessage,
} from "../src/index.js";
import {
  choicesChunk,
  chunk,
  collect,
  completion,
  createLLM,
  jsonResponse,
  mockFetch,
  sseResponse,
  stallingSseResponse,
} from "./helpers.js";

const ROOT = new URL("..", import.meta.url).pathname;

function countingWeather() {
  const calls: { city: string }[] = [];
  const tool = FunctionTool.from(
    (input: { city: string }) => {
      calls.push(input);
      return `Sunny in ${input.city}.`;
    },
    { name: "get_weather", description: "Get the weather for a city.", parameters: z.object({ city: z.string() }) },
  );
  return { tool, calls };
}

function countingPing() {
  const calls: unknown[] = [];
  const tool = FunctionTool.from(
    (input: Record<string, never>) => {
      calls.push(input);
      return "pong";
    },
    { name: "ping", description: "Ping the server.", parameters: z.object({}) },
  );
  return { tool, calls };
}

/** One streamed tool call delta. Only the fields passed are sent. */
function tc(index: number, fields: { id?: string; name?: string; args?: string }) {
  return chunk({
    tool_calls: [
      {
        index,
        ...(fields.id !== undefined ? { id: fields.id, type: "function" as const } : {}),
        function: {
          ...(fields.name !== undefined ? { name: fields.name } : {}),
          ...(fields.args !== undefined ? { arguments: fields.args } : {}),
        },
      },
    ],
  });
}

const USER = [{ role: "user" as const, content: "Weather?" }];

describe("H1/M2: supported @llamaindex/core range", () => {
  test("peer dependency requires @llamaindex/core ^0.6.22", () => {
    const pkg = JSON.parse(readFileSync(`${ROOT}package.json`, "utf8"));
    expect(pkg.peerDependencies["@llamaindex/core"]).toBe("^0.6.22");
  });

  test("the tested llamaindex and @llamaindex/workflow share one @llamaindex/core copy", () => {
    const core = JSON.parse(readFileSync(`${ROOT}node_modules/@llamaindex/core/package.json`, "utf8"));
    const workflow = JSON.parse(readFileSync(`${ROOT}node_modules/@llamaindex/workflow/package.json`, "utf8"));
    const llamaindex = JSON.parse(readFileSync(`${ROOT}node_modules/llamaindex/package.json`, "utf8"));
    expect(core.version).toBe("0.6.22");
    expect(workflow.version).toBe("1.1.24");
    expect(llamaindex.version).toBe("0.12.1");
    expect(existsSync(`${ROOT}node_modules/llamaindex/node_modules/@llamaindex/core`)).toBe(false);
    expect(existsSync(`${ROOT}node_modules/@llamaindex/workflow/node_modules/@llamaindex/core`)).toBe(false);
  });
});

describe("H2: stable streamed tool call identity", () => {
  test("buffers deltas until id and name are known and never reports a synthetic id", () => {
    const acc = new ToolCallAccumulator();
    expect(acc.add(tc(0, { name: "get_weather", args: '{"ci' }))).toBe(false);
    expect(acc.partial()).toEqual([]);
    expect(acc.add(tc(0, { id: "call_real", args: 'ty":"Oslo"}' }))).toBe(true);
    expect(acc.partial()).toEqual([{ id: "call_real", name: "get_weather", input: '{"city":"Oslo"}' }]);
    expect(acc.final()).toEqual([{ id: "call_real", name: "get_weather", input: { city: "Oslo" } }]);
  });

  test("assigns one fallback id only at flush when the server never sends an id", () => {
    const acc = new ToolCallAccumulator();
    acc.add(tc(3, { name: "get_weather", args: '{"city":"Oslo"}' }));
    expect(acc.partial()).toEqual([]);
    expect(acc.final()).toEqual([{ id: "call_3", name: "get_weather", input: { city: "Oslo" } }]);
  });

  test("rejects a different id or name on the same index", () => {
    const ids = new ToolCallAccumulator();
    ids.add(tc(0, { id: "call_a", name: "get_weather" }));
    expect(() => ids.add(tc(0, { id: "call_b" }))).toThrow(GmiStreamError);
    const names = new ToolCallAccumulator();
    names.add(tc(0, { id: "call_a", name: "get_weather" }));
    expect(() => names.add(tc(0, { name: "get_time" }))).toThrow('changed its name from "get_weather" to "get_time"');
    // Repeating the same id and name is fine.
    names.add(tc(0, { id: "call_a", name: "get_weather", args: "{}" }));
  });

  test("chat stream with a delayed id only ever exposes the real id", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        tc(0, { name: "get_weather", args: '{"city":' }),
        tc(0, { id: "call_real", args: '"Oslo"}' }),
        chunk({}, "tool_calls"),
      ]),
    );
    const { tool } = countingWeather();
    const chunks = await collect(await llm.chat({ messages: USER, tools: [tool], stream: true }));
    const ids = chunks.flatMap((c) => c.options?.toolCall?.map((call) => call.id) ?? []);
    expect(ids.length).toBeGreaterThan(0);
    expect(new Set(ids)).toEqual(new Set(["call_real"]));
  });

  test("exec({ stream: true }) runs a call with a delayed id exactly once", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        tc(0, { name: "get_weather", args: '{"city":' }),
        tc(0, { id: "call_real", args: '"Oslo"}' }),
        chunk({}, "tool_calls"),
      ]),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([{ city: "Oslo" }]);
    expect(result.toolCalls).toEqual([{ id: "call_real", name: "get_weather", input: { city: "Oslo" } }]);
  });

  test("exec() rejects conflicting ids on one index without running tools", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        tc(0, { id: "call_a", name: "get_weather", args: '{"city":"Oslo"}' }),
        tc(0, { id: "call_b", args: "" }),
        chunk({}, "tool_calls"),
      ]),
    );
    const { tool, calls } = countingWeather();
    await expect(llm.exec({ messages: USER, tools: [tool], stream: true })).rejects.toBeInstanceOf(GmiStreamError);
    expect(calls).toEqual([]);
  });

  test("exec() reports tool calls without a name and does not run anything", async () => {
    const { llm, requests } = createLLM((_request, index) =>
      index === 0
        ? sseResponse([chunk({ content: "Hmm." }), tc(0, { id: "call_x", args: '{"city":"Oslo"}' }), chunk({}, "tool_calls")])
        : jsonResponse(completion()),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([]);
    expect(result.toolCalls).toEqual([]);
    expect(result.invalidToolCalls).toEqual([
      { id: "call_x", name: "", arguments: '{"city":"Oslo"}', reason: "the tool call has no name" },
    ]);
    const messages = result.newMessages();
    expect(messages).toHaveLength(1);
    expect(messages[0]?.content).toBe("Hmm.");
    // The follow-up request is still valid (no nameless tool_calls are sent back).
    await llm.chat({ messages: [...USER, ...messages] });
    expect(requests[1]?.body.messages.at(-1)).toEqual({ role: "assistant", content: "Hmm." });
  });

  test("non-streaming exec() runs interleaved parallel calls once each", async () => {
    const { llm } = createLLM(() =>
      jsonResponse(
        completion({
          content: "",
          tool_calls: [
            { id: "call_a", name: "get_weather", arguments: '{"city":"Paris"}' },
            { id: "call_b", name: "get_weather", arguments: '{"city":"Rome"}' },
          ],
        }),
      ),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool] });
    expect(calls).toEqual([{ city: "Paris" }, { city: "Rome" }]);
    expect(result.newMessages.slice(1).map((m) => m.options?.toolResult?.id)).toEqual(["call_a", "call_b"]);
  });

  test("workflow agent runs interleaved parallel calls with delayed ids exactly once each", async () => {
    const { llm, requests } = createLLM((_request, index) =>
      index === 0
        ? sseResponse([
            tc(0, { name: "get_weather", args: '{"city":' }),
            tc(1, { id: "call_b", name: "get_weather", args: '{"city":"Rome"}' }),
            tc(0, { id: "call_a", args: '"Paris"}' }),
            chunk({}, "tool_calls"),
          ])
        : sseResponse([chunk({ content: "Sunny in both." }, "stop")]),
    );
    const { tool, calls } = countingWeather();
    const result = await agent({ llm, tools: [tool] }).run("Weather in Paris and Rome?");
    expect(result.data.result).toBe("Sunny in both.");
    expect(calls.map((c) => c.city).sort()).toEqual(["Paris", "Rome"]);
    const sent = requests[1]?.body.messages as { role: string; tool_calls?: { id: string }[]; tool_call_id?: string }[];
    const assistant = sent.find((m) => m.role === "assistant");
    expect(assistant?.tool_calls?.map((c) => c.id).sort()).toEqual(["call_a", "call_b"]);
    expect(sent.filter((m) => m.role === "tool").map((m) => m.tool_call_id).sort()).toEqual(["call_a", "call_b"]);
  });

  test("workflow agent ignores a tool call without a name", async () => {
    const { llm, requests } = createLLM(() =>
      sseResponse([chunk({ content: "No tool needed." }), tc(0, { id: "call_x", args: "{}" }), chunk({}, "tool_calls")]),
    );
    const { tool, calls } = countingWeather();
    const result = await agent({ llm, tools: [tool] }).run("Hi");
    expect(result.data.result).toBe("No tool needed.");
    expect(calls).toEqual([]);
    expect(requests).toHaveLength(1);
  });
});

describe("H3/M3/M5: exec() override", () => {
  test("streamed exec handles a text prefix before a tool call and keeps text and reasoning", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        chunk({ reasoning_content: "Need the " }),
        chunk({ reasoning_content: "weather." }),
        chunk({ content: "Let me check. " }),
        chunk({ content: "One moment." }),
        tc(0, { id: "call_1", name: "get_weather", args: '{"city":"Lima"}' }),
        chunk({}, "tool_calls"),
      ]),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([{ city: "Lima" }]);
    expect(result.toolCalls).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Lima" } }]);
    const [assistant, toolResult] = result.newMessages();
    expect(assistant?.content).toBe("Let me check. One moment.");
    expect(assistant?.options?.reasoningContent).toBe("Need the weather.");
    expect(assistant?.options?.toolCall).toEqual([{ id: "call_1", name: "get_weather", input: { city: "Lima" } }]);
    expect(toolResult?.options?.toolResult?.result).toBe("Sunny in Lima.");
    const replayed = (await collect(result.stream)).map((c) => c.delta).join("");
    expect(replayed).toBe("Let me check. One moment.");
    expect(toGMICloudMessage(assistant!)).toMatchObject({ content: "Let me check. One moment.", reasoning_content: "Need the weather." });
  });

  test("breaking out of an exec stream aborts the underlying request", async () => {
    let signal: AbortSignal | null | undefined;
    const { llm } = createLLM((request) => {
      signal = request.signal;
      return stallingSseResponse(chunk({ content: "first" }), request.signal);
    });
    const result = await llm.exec({ messages: USER, stream: true });
    for await (const part of result.stream) {
      expect(part.delta).toBe("first");
      break;
    }
    expect(signal?.aborted).toBe(true);
  });

  test("an exec stream without tools records text and reasoning in newMessages()", async () => {
    const { llm } = createLLM(() =>
      sseResponse([chunk({ reasoning_content: "R1" }), chunk({ reasoning_content: "R2" }), chunk({ content: "Hi" }, "stop")]),
    );
    const result = await llm.exec({ messages: USER, stream: true });
    expect(() => result.newMessages()).toThrow("not ready");
    await collect(result.stream);
    expect(result.newMessages()).toEqual([{ role: "assistant", content: "Hi", options: { reasoningContent: "R1R2" } }]);
  });

  test("exec() never mutates params or the tools array", async () => {
    const City = z.object({ city: z.string() });
    const { llm, requests } = createLLM(() =>
      jsonResponse(completion({ content: "", tool_calls: [{ id: "c1", name: "format_output", arguments: '{"city":"Oslo"}' }] })),
    );
    const { tool } = countingWeather();
    const tools = Object.freeze([tool]);
    const params = Object.freeze({ messages: USER, tools: tools as never, responseFormat: City });
    const result = await llm.exec(params);
    expect(result.object).toEqual({ city: "Oslo" });
    expect(tools).toHaveLength(1);
    expect(params.responseFormat).toBe(City);
    expect(requests[0]?.body.tools.map((t: { function: { name: string } }) => t.function.name)).toEqual(["get_weather", "format_output"]);
    // A second call with the same params still sends exactly one format_output tool.
    await llm.exec(params);
    expect(requests[1]?.body.tools).toHaveLength(2);
  });

  test("structuredOutput: false rejects responseFormat in exec() before any request", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()), { structuredOutput: false });
    await expect(llm.exec({ messages: USER, responseFormat: z.object({ a: z.string() }) })).rejects.toThrow("structuredOutput is false");
    await expect(llm.exec({ messages: USER, responseFormat: { type: "json_object" } })).rejects.toThrow("structuredOutput is false");
    expect(requests).toHaveLength(0);
  });

  test("Zod 3 schemas are rejected by exec() the same way as chat()", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()));
    const schema = z3.object({ a: z3.string() });
    await expect(llm.exec({ messages: USER, responseFormat: schema as never })).rejects.toThrow("Zod 3 schemas are not supported");
    await expect(llm.exec({ messages: USER, responseFormat: schema as never, stream: true })).rejects.toThrow(
      "Zod 3 schemas are not supported",
    );
    expect(requests).toHaveLength(0);
  });

  test("supportToolCall: false rejects tools in chat() and exec(), but plain chat still works", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()), { supportToolCall: false });
    const { tool } = countingWeather();
    await expect(llm.chat({ messages: USER, tools: [tool] })).rejects.toThrow("supportToolCall: false");
    await expect(llm.exec({ messages: USER, tools: [tool] })).rejects.toThrow("supportToolCall: false");
    await expect(llm.exec({ messages: USER, responseFormat: z.object({ a: z.string() }) })).rejects.toThrow("supportToolCall: false");
    expect(requests).toHaveLength(0);
    await llm.chat({ messages: USER, tools: [] });
    expect(requests).toHaveLength(1);
  });

  test("a format_output result that fails the schema is an error, not the returned object", async () => {
    const City = z.object({ city: z.string(), population: z.number() });
    const { llm } = createLLM(() =>
      jsonResponse(completion({ content: "", tool_calls: [{ id: "c1", name: "format_output", arguments: '{"city":"Oslo","population":"many"}' }] })),
    );
    const result = await llm.exec({ messages: USER, responseFormat: City });
    expect(result.object).toBeUndefined();
    const toolResult = result.newMessages[1]?.options?.toolResult;
    expect(toolResult?.isError).toBe(true);
    expect(String(toolResult?.result)).toContain("does not match the schema");
  });

  test("llm-end carries the full reasoning, and llm-stream keeps the caller's event context", async () => {
    const ends: { message: { content: unknown; options?: { reasoningContent?: string } } }[] = [];
    const streamCallers: unknown[][] = [];
    const onEnd = (event: { detail: { response: (typeof ends)[number] } }) => ends.push(event.detail.response);
    const onStream = (event: { reason: { computedCallers: unknown[] } | null }) => streamCallers.push(event.reason?.computedCallers ?? []);
    Settings.callbackManager.on("llm-end", onEnd as never);
    Settings.callbackManager.on("llm-stream", onStream as never);
    try {
      const { llm } = createLLM(() =>
        sseResponse([chunk({ reasoning_content: "Step 1. " }), chunk({ reasoning_content: "Step 2." }), chunk({ content: "Done" }, "stop")]),
      );
      const outer = { name: "outer" };
      const stream = await withEventCaller(outer, () => llm.chat({ messages: USER, stream: true }));
      await collect(stream);
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(ends.at(-1)?.message.content).toBe("Done");
      expect(ends.at(-1)?.message.options?.reasoningContent).toBe("Step 1. Step 2.");
      expect(streamCallers.length).toBe(3);
      for (const callers of streamCallers) expect(callers).toEqual([llm, outer]);
    } finally {
      Settings.callbackManager.off("llm-end", onEnd as never);
      Settings.callbackManager.off("llm-stream", onStream as never);
    }
  });
});

describe("H4: tool calls run only when complete and valid", () => {
  async function execWith(toolCall: { name: string; arguments: string }, finish_reason: string) {
    const { llm } = createLLM(() =>
      jsonResponse(completion({ content: "", tool_calls: [{ id: "call_1", ...toolCall }], finish_reason })),
    );
    const weather = countingWeather();
    const ping = countingPing();
    const result = await llm.exec({ messages: USER, tools: [weather.tool, ping.tool] });
    return { result, weatherCalls: weather.calls, pingCalls: ping.calls };
  }

  test("truncated JSON is not executed and returns an error tool result", async () => {
    const { result, weatherCalls } = await execWith({ name: "get_weather", arguments: '{"city":"Ber' }, "tool_calls");
    expect(weatherCalls).toEqual([]);
    expect(result.toolCalls).toEqual([]);
    expect(result.invalidToolCalls[0]?.reason).toContain("not valid JSON");
    expect(result.newMessages[1]?.options?.toolResult).toMatchObject({ id: "call_1", isError: true });
    expect(String(result.newMessages[1]?.options?.toolResult?.result)).toContain("Tool get_weather was not called");
    // The assistant message keeps the raw arguments so the conversation can continue.
    expect(toGMICloudMessage(result.newMessages[0]!)).toMatchObject({
      tool_calls: [{ id: "call_1", function: { name: "get_weather", arguments: '{"city":"Ber' } }],
    });
  });

  test("JSON arrays and primitives are rejected as arguments", async () => {
    const array = await execWith({ name: "get_weather", arguments: "[1,2]" }, "tool_calls");
    expect(array.weatherCalls).toEqual([]);
    expect(array.result.invalidToolCalls[0]?.reason).toBe("arguments must be a JSON object, received an array");
    const primitive = await execWith({ name: "get_weather", arguments: "42" }, "tool_calls");
    expect(primitive.result.invalidToolCalls[0]?.reason).toBe("arguments must be a JSON object, received a number");
    const nil = await execWith({ name: "get_weather", arguments: "null" }, "tool_calls");
    expect(nil.result.invalidToolCalls[0]?.reason).toBe("arguments must be a JSON object, received null");
  });

  test('empty arguments with finish_reason "length" are not executed', async () => {
    const { result, pingCalls } = await execWith({ name: "ping", arguments: "" }, "length");
    expect(pingCalls).toEqual([]);
    expect(result.invalidToolCalls[0]?.reason).toContain('finish_reason "length"');
  });

  test('finish_reason "content_filter" is not executed', async () => {
    const { result, weatherCalls } = await execWith({ name: "get_weather", arguments: '{"city":"Oslo"}' }, "content_filter");
    expect(weatherCalls).toEqual([]);
    expect(result.invalidToolCalls[0]?.reason).toContain("content_filter");
  });

  test("genuine zero-argument calls run with {}", async () => {
    for (const args of ["", "{}", "  "]) {
      const { result, pingCalls } = await execWith({ name: "ping", arguments: args }, "tool_calls");
      expect(pingCalls).toEqual([{}]);
      expect(result.toolCalls).toEqual([{ id: "call_1", name: "ping", input: {} }]);
      expect(result.newMessages[1]?.options?.toolResult).toMatchObject({ result: "pong", isError: false });
    }
    const stop = await execWith({ name: "ping", arguments: "" }, "stop");
    expect(stop.pingCalls).toEqual([{}]);
  });

  test("a stream that ends without finish_reason does not execute tools", async () => {
    const { llm } = createLLM(() => sseResponse([tc(0, { id: "call_1", name: "get_weather", args: '{"city":"Oslo"}' })], { done: false }));
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([]);
    expect(result.toolCalls).toEqual([]);
    expect(result.invalidToolCalls[0]?.reason).toContain("without a finish_reason");
    expect(result.newMessages()[1]?.options?.toolResult?.isError).toBe(true);
  });

  test('a streamed call cut off by finish_reason "length" is not executed', async () => {
    const { llm } = createLLM(() =>
      sseResponse([tc(0, { id: "call_1", name: "get_weather", args: '{"city":"Os' }), chunk({}, "length")]),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([]);
    expect(result.invalidToolCalls).toHaveLength(1);
  });

  test("a missing finish_reason in a non-streaming response does not execute tools", async () => {
    const body = completion({ content: "", tool_calls: [{ id: "call_1", name: "get_weather", arguments: '{"city":"Oslo"}' }] });
    (body.choices[0] as { finish_reason: unknown }).finish_reason = null;
    const { llm } = createLLM(() => jsonResponse(body));
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool] });
    expect(calls).toEqual([]);
    expect(result.invalidToolCalls[0]?.reason).toContain("without a finish_reason");
  });
});

describe("H5/M4: secret hygiene", () => {
  test("sanitizeText removes configured keys of any length >= 4, trimmed", () => {
    expect(sanitizeText("key ab12 leaked", ["  ab12\n"])).toBe("key [redacted] leaked");
    expect(sanitizeText("abc stays", ["abc"])).toBe("abc stays");
  });

  test("sanitizeText removes common secret formats and signed URL parameters", () => {
    const input = [
      "Authorization: Bearer abc.def.ghi",
      "Bearer xyz123",
      "sk-live-0123456789",
      "gmi_ABCDEFGH1234",
      "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl",
      "api_key=supersecret",
      '"token": "tok-123"',
      "https://storage.example.com/a.mp4?X-Goog-Signature=deadbeef&X-Goog-Credential=me",
      "https://cdn.example.com/b.png?Signature=abc&Expires=1",
      "https://cdn.example.com/c.png?token=abc",
      "X-Amz-Signature=cafe",
    ].join("\n");
    const output = sanitizeText(input);
    for (const secret of ["abc.def.ghi", "xyz123", "sk-live", "gmi_ABCDEFGH", "eyJhbGci", "supersecret", "tok-123", "deadbeef", "Signature=abc", "token=abc", "cafe"]) {
      expect(output).not.toContain(secret);
    }
    expect(output).toContain("https://storage.example.com/a.mp4");
    expect(output).toContain("https://cdn.example.com/b.png");
  });

  test("sanitizeError keeps SDK error classes and fields and leaves the original untouched", () => {
    const original = new GmiRateLimitError({ status: 429, body: { error: "key k-9999 Bearer abc" }, retryAfterMs: 1500, requestId: "req-1" });
    const clean = sanitizeError(original, ["k-9999"]);
    expect(clean).not.toBe(original);
    expect(clean).toBeInstanceOf(GmiRateLimitError);
    expect(clean).toBeInstanceOf(GmiApiError);
    expect(clean).toBeInstanceOf(GmiError);
    expect(clean).toBeInstanceOf(Error);
    expect(clean.status).toBe(429);
    expect(clean.retryAfterMs).toBe(1500);
    expect(clean.requestId).toBe("req-1");
    expect(clean.message).not.toContain("k-9999");
    expect(clean.message).not.toContain("abc");
    expect(JSON.stringify(clean.body)).not.toContain("k-9999");
    expect(String(clean.stack)).not.toContain("k-9999");
    expect(original.message).toContain("k-9999");
  });

  test("chat() errors redact short keys, bearer tokens, and signed URLs but stay typed", async () => {
    const { llm } = createLLM(
      () => jsonResponse({ error: { message: "bad key ab12 (Bearer zz-top-secret) see https://x.example.com/f?X-Goog-Signature=abc" } }, 401),
      { apiKey: "ab12" },
    );
    const error = (await llm.chat({ messages: USER }).catch((e: unknown) => e)) as GmiAuthError;
    expect(error).toBeInstanceOf(GmiAuthError);
    expect(error.status).toBe(401);
    expect(error.message).not.toContain("ab12");
    expect(error.message).not.toContain("zz-top-secret");
    expect(error.message).not.toContain("X-Goog-Signature");
    expect(JSON.stringify(error.body)).not.toContain("ab12");
  });

  test("streaming errors are redacted too, including per-call header secrets", async () => {
    const { llm } = createLLM(() => jsonResponse({ error: "rejected header hdr-secret-77 and key test-key" }, 403));
    const error = (await llm
      .chat({ messages: USER, stream: true, additionalChatOptions: { headers: { "X-Custom-Token": "hdr-secret-77" } } })
      .catch((e: unknown) => e)) as Error;
    expect(error).toBeInstanceOf(GmiAuthError);
    expect(error.message).not.toContain("hdr-secret-77");
    expect(error.message).not.toContain("test-key");
  });

  test("listModels() errors are redacted and typed", async () => {
    const { fetch } = mockFetch(() => jsonResponse({ error: "key list-key-1 is revoked" }, 401));
    const error = (await listModels({ apiKey: "list-key-1", fetch, maxRetries: 0 }).catch((e: unknown) => e)) as Error;
    expect(error).toBeInstanceOf(GmiAuthError);
    expect(error.message).not.toContain("list-key-1");
    const { llm } = createLLM(() => jsonResponse({ error: "key test-key is revoked" }, 401));
    const fromLLM = (await llm.listModels().catch((e: unknown) => e)) as Error;
    expect(fromLLM).toBeInstanceOf(GmiAuthError);
    expect(fromLLM.message).not.toContain("test-key");
  });

  test("JSON.stringify(llm) never includes keys or credential headers", () => {
    const { llm } = createLLM(() => jsonResponse(completion()), {
      apiKey: "init-key-1234",
      defaultHeaders: { Authorization: "Bearer default-hdr" },
      additionalChatOptions: { headers: { Authorization: "Bearer per-llm-hdr", "X-Custom-Secret": "s3cr3t-value" }, top_k: 5 },
    });
    const json = JSON.stringify(llm);
    for (const secret of ["init-key-1234", "default-hdr", "per-llm-hdr", "s3cr3t-value", "Authorization"]) {
      expect(json).not.toContain(secret);
    }
    expect(JSON.parse(json)).toMatchObject({ model: llm.model, temperature: 0.1 });
    expect(Object.keys(llm)).not.toContain("additionalChatOptions");
    expect(llm.additionalChatOptions?.top_k).toBe(5);
    llm.additionalChatOptions = { seed: 1 };
    expect(llm.additionalChatOptions).toEqual({ seed: 1 });
  });

  test("media tools with a preconfigured client never forward upstream error text", async () => {
    const echoedKey = "preconfigured-key-555";
    const { fetch } = mockFetch(
      () =>
        new Response(
          JSON.stringify({
            error: { message: `key ${echoedKey} rejected; Bearer abc.def; see https://b.example.com/x?X-Amz-Signature=1`, code: "invalid_key" },
          }),
          { status: 400, headers: { "content-type": "application/json", "x-request-id": "req-abc-1" } },
        ),
    );
    const client = new GmiClient({ apiKey: echoedKey, fetch, maxRetries: 0 });
    const tool = createGMICloudTtsTool({ client });
    const error = (await tool.call({ text: "Hi" }).catch((e: unknown) => e)) as GMICloudToolError;
    expect(error).toBeInstanceOf(GMICloudToolError);
    expect(error.message).toBe("gmicloud_text_to_speech failed: GMI API error (HTTP 400), code invalid_key, request req-abc-1.");
    expect(error).toMatchObject({ tool: "gmicloud_text_to_speech", category: "api_error", status: 400, code: "invalid_key", requestId: "req-abc-1" });
    expect(error.message).not.toContain(echoedKey);
    expect(error.message).not.toContain("rejected");
  });

  test("media tools with a preconfigured client report job failures without upstream text", async () => {
    const { fetch } = mockFetch(() =>
      jsonResponse({ request_id: "req-9", model: "m", status: "failed", error: { message: "secret internal path /srv/x" } }),
    );
    const tool = createGMICloudVideoTool({ client: new GmiClient({ apiKey: "k-1234", fetch }) });
    const error = (await tool.call({ prompt: "x" }).catch((e: unknown) => e)) as GMICloudToolError;
    expect(error.message).toBe('gmicloud_generate_video failed: job ended with status "failed", request req-9.');
    expect(error.category).toBe("job_failed");
  });
});

describe("M1: public URL validation", () => {
  test.each([
    "https://localhost./a.png",
    "https://foo.local./a.png",
    "https://intranet/a.png",
    "https://svc.internal./a",
    "https://0.1.2.3/a",
    "https://100.64.1.1/a",
    "https://192.0.0.8/a",
    "https://192.0.2.1/a",
    "https://192.88.99.1/a",
    "https://198.18.0.1/a",
    "https://198.19.255.255/a",
    "https://198.51.100.7/a",
    "https://203.0.113.5/a",
    "https://224.0.0.1/a",
    "https://240.0.0.1/a",
    "https://255.255.255.255/a",
    "https://127.1/a",
    "https://[::]/a",
    "https://[::1]/a",
    "https://[fc00::1]/a",
    "https://[fe80::1]/a",
    "https://[ff02::1]/a",
    "https://[2001:db8::1]/a",
    "https://[64:ff9b::808:808]/a",
    "https://[::ffff:8.8.8.8]/a",
    "https://[::ffff:7f00:1]/a",
    "https://[2002:c0a8:101::1]/a",
    "https://[2001::1]/a",
  ])("rejects %s", (url) => {
    expect(isPublicHttpUrl(url)).toBe(false);
  });

  test.each(["https://example.com./a.png", "http://8.8.8.8/a", "https://[2606:4700::1111]/a", "https://cdn.example.co.uk/a"])(
    "accepts %s",
    (url) => {
      expect(isPublicHttpUrl(url)).toBe(true);
    },
  );

  test("allowedHosts restricts hosts exactly or by wildcard subdomain", () => {
    expect(isPublicHttpUrl("https://cdn.example.com/a", { allowedHosts: ["cdn.example.com"] })).toBe(true);
    expect(isPublicHttpUrl("https://cdn.example.com./a", { allowedHosts: ["CDN.example.com"] })).toBe(true);
    expect(isPublicHttpUrl("https://other.example.com/a", { allowedHosts: ["cdn.example.com"] })).toBe(false);
    expect(isPublicHttpUrl("https://a.example.com/a", { allowedHosts: ["*.example.com"] })).toBe(true);
    expect(isPublicHttpUrl("https://example.com/a", { allowedHosts: ["*.example.com"] })).toBe(false);
    expect(isPublicHttpUrl("https://10.0.0.1/a", { allowedHosts: ["10.0.0.1"] })).toBe(false);
  });

  test("media tools enforce allowedHosts before any request", async () => {
    const { fetch, requests } = mockFetch(() => jsonResponse({ request_id: "r", model: "m", status: "success", outcome: { image_url: "https://cdn.example.com/o.png" } }));
    const tool = createGMICloudImageTool({ apiKey: "k", fetch, allowedHosts: ["images.example.com"] });
    await expect(tool.call({ prompt: "x", image: ["https://evil.example.net/a.png"] })).rejects.toThrow("allowed hosts");
    expect(requests).toHaveLength(0);
    await tool.call({ prompt: "x", image: ["https://images.example.com/a.png"] });
    expect(requests).toHaveLength(1);
  });
});

describe("M6: options and merged payload are validated before submitting", () => {
  test.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY])("rejects pollIntervalMs/pollTimeoutMs = %p", (value) => {
    expect(() => createGMICloudVideoTool({ apiKey: "k", pollIntervalMs: value })).toThrow(GMICloudToolError);
    expect(() => createGMICloudVideoTool({ apiKey: "k", pollTimeoutMs: value })).toThrow("finite number greater than 0");
  });

  test("invalid known fields in defaultPayload are rejected without a request; unknown fields pass through", async () => {
    const { fetch, requests } = mockFetch(() =>
      jsonResponse({ request_id: "r", model: "m", status: "success", outcome: { image_url: "https://cdn.example.com/o.png" } }),
    );
    const badUrl = createGMICloudImageTool({ apiKey: "k", fetch, defaultPayload: { image: ["http://10.0.0.1/x.png"] } });
    await expect(badUrl.call({ prompt: "x" })).rejects.toThrow("Must be a public http(s) URL");
    const badRatio = createGMICloudImageTool({ apiKey: "k", fetch, defaultPayload: { aspect_ratio: "wide" } });
    await expect(badRatio.call({ prompt: "x" })).rejects.toThrow("Invalid input");
    const badVideo = createGMICloudVideoTool({ apiKey: "k", fetch, defaultPayload: { duration: 999 } });
    await expect(badVideo.call({ prompt: "x" })).rejects.toThrow("Invalid input");
    const badVoice = createGMICloudTtsTool({ apiKey: "k", fetch, voice: "" });
    await expect(badVoice.call({ text: "x" })).rejects.toThrow("Invalid input");
    expect(requests).toHaveLength(0);

    const ok = createGMICloudImageTool({ apiKey: "k", fetch, defaultPayload: { seed: 42, provider_flag: { a: 1 } } });
    await ok.call({ prompt: "  A fox  " });
    expect(requests[0]?.body.payload).toEqual({ seed: 42, provider_flag: { a: 1 }, prompt: "A fox" });
  });
});

describe("M7: only the first choice is used", () => {
  test("n other than 1 is rejected before any request", async () => {
    const { llm, requests } = createLLM(() => jsonResponse(completion()));
    await expect(llm.chat({ messages: USER, additionalChatOptions: { n: 2 as never } })).rejects.toThrow("n must be 1");
    const viaInit = createLLM(() => jsonResponse(completion()), { additionalChatOptions: { n: 3 as never } });
    await expect(viaInit.llm.chat({ messages: USER, stream: true })).rejects.toThrow("n must be 1");
    expect(requests).toHaveLength(0);
    await llm.chat({ messages: USER, additionalChatOptions: { n: 1 } });
    expect(requests[0]?.body.n).toBe(1);
  });

  test("stream chunks for other choices never mix into text or tool calls", async () => {
    const { llm } = createLLM(() =>
      sseResponse([
        choicesChunk([{ index: 1, delta: { content: "WRONG" } }, { index: 0, delta: { content: "Right " } }]),
        choicesChunk([{ index: 1, delta: { tool_calls: [{ index: 0, id: "evil", type: "function", function: { name: "get_weather", arguments: '{"city":"X"}' } }] } }]),
        choicesChunk([{ index: 0, delta: { tool_calls: [{ index: 0, id: "good", type: "function", function: { name: "get_weather", arguments: '{"city":"Oslo"}' } }] } }]),
        choicesChunk([{ index: 1, delta: {}, finish_reason: "stop" }]),
        choicesChunk([{ index: 0, delta: {}, finish_reason: "tool_calls" }]),
      ]),
    );
    const { tool, calls } = countingWeather();
    const result = await llm.exec({ messages: USER, tools: [tool], stream: true });
    expect(calls).toEqual([{ city: "Oslo" }]);
    expect(result.toolCalls.map((c) => c.id)).toEqual(["good"]);
    expect(result.newMessages()[0]?.content).toBe("Right ");
  });
});

describe("L4: structured tool results round-trip as JSON", () => {
  test("a media tool object result is sent back as exact JSON", async () => {
    const media = mockFetch(() =>
      jsonResponse({ request_id: "req-1", model: "m", status: "success", outcome: { audio_url: 'https://cdn.example.com/a "b".mp3' } }),
    );
    const tts = createGMICloudTtsTool({ apiKey: "k", fetch: media.fetch });
    const { llm, requests } = createLLM((_request, index) =>
      index === 0
        ? jsonResponse(completion({ content: "", tool_calls: [{ id: "call_1", name: "gmicloud_text_to_speech", arguments: '{"text":"Hi"}' }] }))
        : jsonResponse(completion({ content: "Here you go." })),
    );
    const first = await llm.exec({ messages: USER, tools: [tts] });
    await llm.exec({ messages: [...USER, ...first.newMessages], tools: [tts] });
    const toolMessage = (requests[1]?.body.messages as { role: string; content: string }[]).find((m) => m.role === "tool");
    expect(JSON.parse(toolMessage!.content)).toEqual(first.newMessages[1]?.options?.toolResult?.result as object);
    expect(JSON.parse(toolMessage!.content)).toMatchObject({ requestId: "req-1", url: 'https://cdn.example.com/a "b".mp3' });
  });

  test("plain string results are kept as-is", () => {
    expect(
      toGMICloudMessage({ role: "user", content: "Sunny", options: { toolResult: { id: "c", result: "Sunny", isError: false } } }),
    ).toEqual({ role: "tool", tool_call_id: "c", content: "Sunny" });
  });
});

describe("re-check blockers: non-string arguments, post-stop tool calls, credential-shaped error codes", () => {
  test("non-string arguments (including null) do not execute as {} in non-streaming or streaming exec", async () => {
    let executed = 0;
    const ping = FunctionTool.from(() => {
      executed += 1;
      return "ok";
    }, { name: "ping", description: "ping", parameters: { type: "object", properties: {} } });

    const { llm: nonStreamLlm } = createLLM(() =>
      jsonResponse({
        id: "cmpl-null",
        object: "chat.completion",
        created: 1,
        model: "m",
        choices: [
          {
            index: 0,
            finish_reason: "tool_calls",
            message: {
              role: "assistant",
              content: null,
              tool_calls: [
                { id: "c1", type: "function", function: { name: "ping", arguments: null } },
                { id: "c2", type: "function", function: { name: "ping", arguments: 123 } },
              ],
            },
          },
        ],
      }),
    );
    const r1 = await nonStreamLlm.exec({ messages: USER, tools: [ping] });
    expect(executed).toBe(0);
    expect(r1.toolCalls).toEqual([]);
    expect(r1.invalidToolCalls).toHaveLength(2);
    expect(r1.invalidToolCalls[0]?.reason).toContain("JSON string");

    const { llm: streamLlm } = createLLM(() =>
      sseResponse([
        {
          id: "c",
          object: "chat.completion.chunk",
          created: 1,
          model: "m",
          choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "c1", type: "function", function: { name: "ping", arguments: null } }] }, finish_reason: null }],
        },
        {
          id: "c",
          object: "chat.completion.chunk",
          created: 1,
          model: "m",
          choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }],
        },
      ]),
    );
    const r2 = await streamLlm.exec({ messages: USER, tools: [ping], stream: true });
    for await (const _chunk of r2.stream) {
      // drain
    }
    expect(executed).toBe(0);
    expect(r2.toolCalls).toEqual([]);
    expect(r2.invalidToolCalls).toHaveLength(1);
    expect(r2.invalidToolCalls[0]?.reason).toContain("JSON string");
  });

  test("streamed tool call arriving after finish_reason stop without its own completion marker does not execute", async () => {
    let executed = 0;
    const ping = FunctionTool.from(() => {
      executed += 1;
      return "ok";
    }, { name: "ping", description: "ping", parameters: { type: "object", properties: {} } });

    const { llm } = createLLM(() =>
      sseResponse([
        {
          id: "c",
          object: "chat.completion.chunk",
          created: 1,
          model: "m",
          choices: [{ index: 0, delta: { content: "Done." }, finish_reason: "stop" }],
        },
        {
          id: "c",
          object: "chat.completion.chunk",
          created: 1,
          model: "m",
          choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: "late_1", type: "function", function: { name: "ping", arguments: "{}" } }] }, finish_reason: null }],
        },
      ]),
    );
    const res = await llm.exec({ messages: USER, tools: [ping], stream: true });
    for await (const _chunk of res.stream) {
      // drain
    }
    expect(executed).toBe(0);
    expect(res.toolCalls).toEqual([]);
    expect(res.invalidToolCalls).toHaveLength(1);
    expect(res.invalidToolCalls[0]?.reason).toContain("finish_reason");
  });

  test("credential-shaped upstream error codes never appear in GMICloudToolError", async () => {
    for (const badCode of ["sk-proj-secret123456", "gmi_live_secret_999", "preconfigured-key-555", "eyJhbGciOiJIUzI1NiJ9.payload.sig"]) {
      const { fetch } = mockFetch(
        () =>
          new Response(JSON.stringify({ error: { message: "bad", code: badCode } }), {
            status: 401,
            headers: { "content-type": "application/json", "x-request-id": "sk-secret-reqid-123" },
          }),
      );
      const client = new GmiClient({ apiKey: badCode, fetch, maxRetries: 0 });
      const tool = createGMICloudTtsTool({ client });
      const err = (await tool.call({ text: "Hi" }).catch((e: unknown) => e)) as GMICloudToolError;
      expect(err).toBeInstanceOf(GMICloudToolError);
      expect(err.code).toBeUndefined();
      expect(err.requestId).toBeUndefined();
      expect(err.message).not.toContain(badCode);
      expect(err.message).not.toContain("sk-secret-reqid-123");
    }
  });
});
