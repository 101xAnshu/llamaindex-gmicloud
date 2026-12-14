import { describe, expect, test } from "bun:test";
import type { ChatMessage } from "@llamaindex/core/llms";
import { FunctionTool } from "@llamaindex/core/tools";
import { z } from "zod";
import {
  ToolCallAccumulator,
  contentToText,
  fromGMICloudCompletion,
  parseToolCall,
  toGMICloudMessage,
  toGMICloudMessages,
  toGMICloudTool,
} from "../src/index.js";
import { chunk, completion } from "./helpers.js";

describe("toGMICloudMessages: roles", () => {
  test("maps user, system, developer, assistant, and memory roles", () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "Be brief." },
      { role: "developer", content: "Follow the style guide." },
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello!" },
      { role: "memory", content: "The user likes tea." },
    ];
    expect(toGMICloudMessages(messages)).toEqual([
      { role: "system", content: "Be brief." },
      { role: "developer", content: "Follow the style guide." },
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello!" },
      { role: "user", content: "The user likes tea." },
    ]);
  });

  test("collapses a single text part in system messages to a string", () => {
    expect(toGMICloudMessage({ role: "system", content: [{ type: "text", text: "Rules" }] })).toEqual({
      role: "system",
      content: "Rules",
    });
    expect(
      toGMICloudMessage({
        role: "system",
        content: [
          { type: "text", text: "A" },
          { type: "text", text: "B" },
        ],
      }),
    ).toEqual({
      role: "system",
      content: [
        { type: "text", text: "A" },
        { type: "text", text: "B" },
      ],
    });
  });

  test("assistant messages keep only text and preserve reasoning content", () => {
    expect(
      toGMICloudMessage({
        role: "assistant",
        content: [
          { type: "text", text: "Answer" },
          { type: "image_url", image_url: { url: "https://example.com/a.png" } },
        ],
        options: { reasoningContent: "Because." },
      }),
    ).toEqual({ role: "assistant", content: "Answer", reasoning_content: "Because." });
  });

  test("rejects unknown roles, non-object messages, and non-array input", () => {
    expect(() => toGMICloudMessage({ role: "robot" as never, content: "x" })).toThrow('Unsupported chat message role: "robot"');
    expect(() => toGMICloudMessage(null as never)).toThrow("expected an object");
    expect(() => toGMICloudMessages("hi" as never)).toThrow("`messages` must be an array");
  });

  test("handles empty content", () => {
    expect(toGMICloudMessages([])).toEqual([]);
    expect(toGMICloudMessage({ role: "user", content: [] })).toEqual({ role: "user", content: [] });
    expect(toGMICloudMessage({ role: "assistant", content: undefined as never })).toEqual({
      role: "assistant",
      content: "",
    });
  });
});

describe("toGMICloudMessages: multimodal content", () => {
  test("maps text, image URLs, base64 images, audio, and video", () => {
    const message = toGMICloudMessage({
      role: "user",
      content: [
        { type: "text", text: "Describe these." },
        { type: "image_url", image_url: { url: "https://example.com/cat.png" }, detail: "high" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        { type: "image", data: "BBBB", mimeType: "image/jpeg" },
        { type: "audio", data: "CCCC", mimeType: "audio/mpeg" },
        { type: "video", data: "https://example.com/clip.mp4", mimeType: "video/mp4" },
        { type: "video", data: "DDDD", mimeType: "video/webm" },
      ],
    });
    expect(message).toEqual({
      role: "user",
      content: [
        { type: "text", text: "Describe these." },
        { type: "image_url", image_url: { url: "https://example.com/cat.png", detail: "high" } },
        { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        { type: "image_url", image_url: { url: "data:image/jpeg;base64,BBBB" } },
        { type: "input_audio", input_audio: { data: "CCCC", format: "mp3" } },
        { type: "video_url", video_url: { url: "https://example.com/clip.mp4" } },
        { type: "video_url", video_url: { url: "data:video/webm;base64,DDDD" } },
      ],
    });
  });

  test("keeps an existing data URL for base64 images", () => {
    const message = toGMICloudMessage({
      role: "user",
      content: [{ type: "image", data: "data:image/webp;base64,EEEE", mimeType: "image/webp" }],
    });
    expect(message).toEqual({ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/webp;base64,EEEE" } }] });
  });

  test("rejects file parts, unknown parts, malformed parts, and media in system messages", () => {
    expect(() =>
      toGMICloudMessage({ role: "user", content: [{ type: "file", data: "x", mimeType: "application/pdf" }] }),
    ).toThrow('do not accept "file" content parts');
    expect(() => toGMICloudMessage({ role: "user", content: [{ type: "hologram" } as never] })).toThrow(
      'Unsupported message content part type: "hologram"',
    );
    expect(() => toGMICloudMessage({ role: "user", content: [{ type: "image_url", image_url: {} } as never] })).toThrow(
      "expected `image_url.url`",
    );
    expect(() => toGMICloudMessage({ role: "user", content: [{ type: "image", data: "", mimeType: "image/png" }] })).toThrow(
      "`data` is empty",
    );
    expect(() => toGMICloudMessage({ role: "user", content: [null as never] })).toThrow("expected an object");
    expect(() =>
      toGMICloudMessage({
        role: "system",
        content: [{ type: "image_url", image_url: { url: "https://example.com/a.png" } }],
      }),
    ).toThrow('system messages only accept text, received "image_url"');
  });

  test("contentToText joins text parts and ignores media", () => {
    expect(contentToText("plain")).toBe("plain");
    expect(
      contentToText([
        { type: "text", text: "a" },
        { type: "image_url", image_url: { url: "https://example.com/x.png" } },
        { type: "text", text: "b" },
      ]),
    ).toBe("ab");
    expect(contentToText(undefined)).toBe("");
  });
});

describe("toGMICloudMessages: tool calls and results", () => {
  test("assistant tool calls become tool_calls with JSON arguments", () => {
    const message = toGMICloudMessage({
      role: "assistant",
      content: "",
      options: {
        toolCall: [
          { id: "call_1", name: "get_weather", input: { city: "Berlin" } },
          { id: "call_2", name: "get_time", input: '{"tz":"UTC"}' },
        ],
        reasoningContent: "Need both.",
      },
    });
    expect(message).toEqual({
      role: "assistant",
      content: null,
      tool_calls: [
        { id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city":"Berlin"}' } },
        { id: "call_2", type: "function", function: { name: "get_time", arguments: '{"tz":"UTC"}' } },
      ],
      reasoning_content: "Need both.",
    });
  });

  test("keeps assistant text next to tool calls and fills missing ids", () => {
    const message = toGMICloudMessage({
      role: "assistant",
      content: "Checking.",
      options: { toolCall: [{ id: "", name: "lookup", input: {} }] },
    });
    expect(message).toEqual({
      role: "assistant",
      content: "Checking.",
      tool_calls: [{ id: "call_0", type: "function", function: { name: "lookup", arguments: "{}" } }],
    });
  });

  test("rejects tool calls without a name", () => {
    expect(() =>
      toGMICloudMessage({ role: "assistant", content: "", options: { toolCall: [{ id: "x", input: {} } as never] } }),
    ).toThrow("`name` is required");
  });

  test("tool results become tool messages (LlamaIndex sends them with role user)", () => {
    expect(
      toGMICloudMessage({
        role: "user",
        content: "Sunny, 21C",
        options: { toolResult: { id: "call_1", result: "Sunny, 21C", isError: false } },
      }),
    ).toEqual({ role: "tool", tool_call_id: "call_1", content: "Sunny, 21C" });
  });

  test("falls back to the serialized result when the content is empty", () => {
    expect(
      toGMICloudMessage({
        role: "user",
        content: "",
        options: { toolResult: { id: "call_9", result: { temp: 21 }, isError: false } },
      }),
    ).toEqual({ role: "tool", tool_call_id: "call_9", content: '{"temp":21}' });
    expect(
      toGMICloudMessage({ role: "user", content: "", options: { toolResult: { id: "c", result: null, isError: true } } }),
    ).toEqual({ role: "tool", tool_call_id: "c", content: "" });
  });

  test("serializes raw JSON tool output that agents put in content", () => {
    expect(
      toGMICloudMessage({
        role: "user",
        content: { url: "https://cdn.example.com/a.mp3" } as never,
        options: { toolResult: { id: "call_3", result: { url: "https://cdn.example.com/a.mp3" }, isError: false } },
      }),
    ).toEqual({ role: "tool", tool_call_id: "call_3", content: '{"url":"https://cdn.example.com/a.mp3"}' });
    expect(
      toGMICloudMessage({ role: "user", content: 42 as never, options: { toolResult: { id: "n", result: 42, isError: false } } }),
    ).toEqual({ role: "tool", tool_call_id: "n", content: "42" });
    expect(
      toGMICloudMessage({
        role: "user",
        content: [{ type: "text", text: "part" }],
        options: { toolResult: { id: "p", result: "ignored", isError: false } },
      }),
    ).toEqual({ role: "tool", tool_call_id: "p", content: "part" });
  });

  test("rejects tool results without an id", () => {
    expect(() =>
      toGMICloudMessage({ role: "user", content: "x", options: { toolResult: { result: "x", isError: false } as never } }),
    ).toThrow("`toolResult.id` is required");
  });
});

describe("toGMICloudTool", () => {
  test("converts a FunctionTool built from a Zod schema", () => {
    const weather = FunctionTool.from(({ city }: { city: string }) => `Sunny in ${city}`, {
      name: "get_weather",
      description: "Get the weather for a city.",
      parameters: z.object({ city: z.string().describe("City name") }),
    });
    const converted = toGMICloudTool(weather);
    expect(converted.type).toBe("function");
    expect(converted.function.name).toBe("get_weather");
    expect(converted.function.description).toBe("Get the weather for a city.");
    expect(converted.function.parameters).toMatchObject({
      type: "object",
      properties: { city: { type: "string", description: "City name" } },
      required: ["city"],
    });
  });

  test("defaults missing parameters to an empty object schema", () => {
    expect(toGMICloudTool({ metadata: { name: "ping", description: "" } })).toEqual({
      type: "function",
      function: { name: "ping", parameters: { type: "object", properties: {} } },
    });
  });

  test("rejects tools without a name", () => {
    expect(() => toGMICloudTool({ metadata: { description: "x" } } as never)).toThrow("`metadata.name` is required");
  });
});

describe("parseToolCall", () => {
  test("parses JSON objects, treats empty input as {}, and keeps malformed input as a string", () => {
    expect(parseToolCall("a", "f", '{"x":1}')).toEqual({ id: "a", name: "f", input: { x: 1 } });
    expect(parseToolCall("a", "f", "  ")).toEqual({ id: "a", name: "f", input: {} });
    expect(parseToolCall("a", "f", '{"x":')).toEqual({ id: "a", name: "f", input: '{"x":' });
    expect(parseToolCall("a", "f", "[1,2]")).toEqual({ id: "a", name: "f", input: "[1,2]" });
  });
});

describe("fromGMICloudCompletion", () => {
  test("returns text content and reasoning", () => {
    const message = fromGMICloudCompletion(completion({ content: "Paris", reasoning_content: "Capital of France." }));
    expect(message).toEqual({ role: "assistant", content: "Paris", options: { reasoningContent: "Capital of France." } });
  });

  test("maps null content to an empty string and parses tool calls", () => {
    const message = fromGMICloudCompletion(
      completion({
        content: null,
        tool_calls: [
          { id: "call_1", name: "get_weather", arguments: '{"city":"Berlin"}' },
          { id: "call_2", name: "broken", arguments: "{oops" },
        ],
      }),
    );
    expect(message.content).toBe("");
    expect(message.options?.toolCall).toEqual([
      { id: "call_1", name: "get_weather", input: { city: "Berlin" } },
      { id: "call_2", name: "broken", input: "{oops" },
    ]);
  });

  test("throws when the completion has no choices", () => {
    expect(() => fromGMICloudCompletion({ ...completion(), choices: [] })).toThrow("without choices");
  });
});

describe("ToolCallAccumulator", () => {
  test("merges interleaved argument fragments for several tool calls", () => {
    const acc = new ToolCallAccumulator();
    expect(acc.add(chunk({ content: "hi" }))).toBe(false);
    acc.add(chunk({ tool_calls: [{ index: 0, id: "call_a", type: "function", function: { name: "get_weather", arguments: "" } }] }));
    acc.add(chunk({ tool_calls: [{ index: 1, id: "call_b", type: "function", function: { name: "get_time", arguments: '{"tz"' } }] }));
    acc.add(chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }));
    acc.add(chunk({ tool_calls: [{ index: 1, function: { arguments: ':"UTC"}' } }] }));
    acc.add(chunk({ tool_calls: [{ index: 0, function: { arguments: '"Berlin"}' } }] }));
    expect(acc.size).toBe(2);
    expect(acc.partial()).toEqual([
      { id: "call_a", name: "get_weather", input: '{"city":"Berlin"}' },
      { id: "call_b", name: "get_time", input: '{"tz":"UTC"}' },
    ]);
    expect(acc.final()).toEqual([
      { id: "call_a", name: "get_weather", input: { city: "Berlin" } },
      { id: "call_b", name: "get_time", input: { tz: "UTC" } },
    ]);
  });

  test("generates ids when the server omits them and does not duplicate repeated names", () => {
    const acc = new ToolCallAccumulator();
    acc.add(chunk({ tool_calls: [{ index: 0, function: { name: "lookup", arguments: "{" } }] }));
    acc.add(chunk({ tool_calls: [{ index: 0, function: { name: "lookup", arguments: "}" } }] }));
    expect(acc.final()).toEqual([{ id: "call_0", name: "lookup", input: {} }]);
  });
});
