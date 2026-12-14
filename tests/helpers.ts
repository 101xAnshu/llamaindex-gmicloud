import type { ChatCompletion, ChatCompletionChunk, FetchLike } from "gmicloud-sdk";
import { GMICloudLLM, type GMICloudLLMInit } from "../src/index.js";

export interface RecordedRequest {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: any;
  signal: AbortSignal | null | undefined;
}

export type MockHandler = (request: RecordedRequest, index: number) => Response | Promise<Response>;

export function mockFetch(handler: MockHandler): { fetch: FetchLike; requests: RecordedRequest[] } {
  const requests: RecordedRequest[] = [];
  const fetch: FetchLike = async (input, init) => {
    const headers: Record<string, string> = {};
    new Headers(init.headers).forEach((value, key) => {
      headers[key] = value;
    });
    const request: RecordedRequest = {
      url: String(input),
      method: init.method ?? "GET",
      headers,
      body: typeof init.body === "string" ? JSON.parse(init.body) : init.body,
      signal: init.signal,
    };
    requests.push(request);
    return handler(request, requests.length - 1);
  };
  return { fetch, requests };
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

export function sseResponse(chunks: unknown[], { done = true }: { done?: boolean } = {}): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`));
      if (done) controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

/** An SSE response that sends `first` and then stalls until the request is aborted. */
export function stallingSseResponse(first: unknown, signal: AbortSignal | null | undefined): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(`data: ${JSON.stringify(first)}\n\n`));
      signal?.addEventListener("abort", () => controller.error(signal.reason));
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

export function completion(
  overrides: {
    content?: string | null;
    reasoning_content?: string;
    tool_calls?: { id: string; name: string; arguments: string }[];
    finish_reason?: string;
    model?: string;
  } = {},
): ChatCompletion {
  return {
    id: "chatcmpl-123",
    object: "chat.completion",
    created: 1_700_000_000,
    model: overrides.model ?? "deepseek-ai/DeepSeek-V4-Flash",
    choices: [
      {
        index: 0,
        finish_reason: overrides.finish_reason ?? (overrides.tool_calls ? "tool_calls" : "stop"),
        message: {
          role: "assistant",
          content: overrides.content === undefined ? "Hello there!" : overrides.content,
          ...(overrides.reasoning_content ? { reasoning_content: overrides.reasoning_content } : {}),
          ...(overrides.tool_calls
            ? {
                tool_calls: overrides.tool_calls.map((call) => ({
                  id: call.id,
                  type: "function" as const,
                  function: { name: call.name, arguments: call.arguments },
                })),
              }
            : {}),
        },
      },
    ],
    usage: { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17 },
  };
}

export function chunk(
  delta: ChatCompletionChunk["choices"][number]["delta"],
  finish_reason: string | null = null,
): ChatCompletionChunk {
  return {
    id: "chatcmpl-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "deepseek-ai/DeepSeek-V4-Flash",
    choices: [{ index: 0, delta, finish_reason }],
  };
}

/** A chunk with explicit choices, for multi-choice (`n > 1`) streams. */
export function choicesChunk(
  choices: { index: number; delta: ChatCompletionChunk["choices"][number]["delta"]; finish_reason?: string | null }[],
): ChatCompletionChunk {
  return {
    id: "chatcmpl-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "deepseek-ai/DeepSeek-V4-Flash",
    choices: choices.map((choice) => ({ index: choice.index, delta: choice.delta, finish_reason: choice.finish_reason ?? null })),
  };
}

export function usageChunk(prompt: number, completionTokens: number): ChatCompletionChunk {
  return {
    id: "chatcmpl-stream",
    object: "chat.completion.chunk",
    created: 1_700_000_000,
    model: "deepseek-ai/DeepSeek-V4-Flash",
    choices: [],
    usage: { prompt_tokens: prompt, completion_tokens: completionTokens, total_tokens: prompt + completionTokens },
  };
}

export function createLLM(handler: MockHandler, init: GMICloudLLMInit = {}) {
  const { fetch, requests } = mockFetch(handler);
  const llm = new GMICloudLLM({ apiKey: "test-key", maxRetries: 0, fetch, ...init });
  return { llm, requests };
}

export async function collect<T>(iterable: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of iterable) items.push(item);
  return items;
}
