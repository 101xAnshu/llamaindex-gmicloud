import { describe, expect, test } from "bun:test";
import { FunctionTool } from "@llamaindex/core/tools";
import {
  DEFAULT_GMICLOUD_IMAGE_MODEL,
  DEFAULT_GMICLOUD_TTS_MODEL,
  DEFAULT_GMICLOUD_VIDEO_MODEL,
  GMICloudToolError,
  createGMICloudImageTool,
  createGMICloudMediaTools,
  createGMICloudTtsTool,
  createGMICloudVideoTool,
  isPublicHttpUrl,
} from "../src/index.js";
import { completion, createLLM, jsonResponse, mockFetch, type MockHandler } from "./helpers.js";

const MEDIA = "https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey";

function mediaFetch(handler: MockHandler) {
  return mockFetch(handler);
}

function success(requestId: string, model: string, outcome: Record<string, unknown>) {
  return jsonResponse({ request_id: requestId, model, status: "success", outcome });
}

describe("tool metadata", () => {
  test("each tool is a LlamaIndex FunctionTool with a JSON Schema", () => {
    const [image, video, tts] = createGMICloudMediaTools({ apiKey: "k" });
    for (const tool of [image, video, tts]) {
      expect(tool).toBeInstanceOf(FunctionTool);
      expect(typeof tool.call).toBe("function");
      expect(tool.metadata.parameters).toMatchObject({ type: "object" });
      expect(tool.metadata.parameters).not.toHaveProperty("$schema");
    }
    expect(image.metadata.name).toBe("gmicloud_generate_image");
    expect(video.metadata.name).toBe("gmicloud_generate_video");
    expect(tts.metadata.name).toBe("gmicloud_text_to_speech");
    expect(image.metadata.parameters?.required).toEqual(["prompt"]);
    expect(tts.metadata.parameters?.required).toEqual(["text"]);
    expect((image.metadata.parameters?.properties as Record<string, unknown>).prompt).toMatchObject({
      type: "string",
      description: expect.stringContaining("image"),
    });
  });

  test("name and description can be overridden", () => {
    const tool = createGMICloudTtsTool({ apiKey: "k", name: "speak", description: "Say it." });
    expect(tool.metadata.name).toBe("speak");
    expect(tool.metadata.description).toBe("Say it.");
  });

  test("creating tools without an API key does not throw", () => {
    const saved = process.env.GMI_API_KEY;
    delete process.env.GMI_API_KEY;
    try {
      expect(() => createGMICloudMediaTools()).not.toThrow();
    } finally {
      if (saved !== undefined) process.env.GMI_API_KEY = saved;
    }
  });
});

describe("image tool", () => {
  test("submits the payload and returns the image URLs", async () => {
    const { fetch, requests } = mediaFetch(() =>
      success("req-img", DEFAULT_GMICLOUD_IMAGE_MODEL, { media_urls: [{ url: "https://cdn.example.com/out.png" }] }),
    );
    const tool = createGMICloudImageTool({ apiKey: "k", fetch, defaultPayload: { image_output_format: "jpeg" } });
    const result = await tool.call({ prompt: "A red fox", aspect_ratio: "16:9", image_output_format: "png" });
    expect(requests[0]?.method).toBe("POST");
    expect(requests[0]?.url).toBe(`${MEDIA}/requests`);
    expect(requests[0]?.body).toEqual({
      model: DEFAULT_GMICLOUD_IMAGE_MODEL,
      payload: { prompt: "A red fox", aspect_ratio: "16:9", image_output_format: "png" },
    });
    expect(result).toEqual({
      model: DEFAULT_GMICLOUD_IMAGE_MODEL,
      requestId: "req-img",
      status: "success",
      url: "https://cdn.example.com/out.png",
      urls: ["https://cdn.example.com/out.png"],
    });
  });

  test("accepts public reference image URLs and a custom model", async () => {
    const { fetch, requests } = mediaFetch(() => success("r", "gemini-3-pro-image", { image_url: "https://cdn.example.com/x.png" }));
    const tool = createGMICloudImageTool({ apiKey: "k", fetch, model: "gemini-3-pro-image" });
    await tool.call({ prompt: "Make it blue", image: ["https://images.example.com/in.png"] });
    expect(requests[0]?.body.model).toBe("gemini-3-pro-image");
    expect(requests[0]?.body.payload.image).toEqual(["https://images.example.com/in.png"]);
  });

  test.each([
    ["http://169.254.169.254/latest/meta-data"],
    ["http://localhost:8080/x.png"],
    ["file:///etc/passwd"],
    ["http://10.0.0.5/x.png"],
    ["https://user:pass@example.com/x.png"],
    ["http://[::1]/x.png"],
  ])("rejects non-public reference URL %s without calling the API", async (url) => {
    const { fetch, requests } = mediaFetch(() => success("r", "m", {}));
    const tool = createGMICloudImageTool({ apiKey: "k", fetch });
    await expect(tool.call({ prompt: "x", image: [url] })).rejects.toThrow("Must be a public http(s) URL");
    expect(requests).toHaveLength(0);
  });

  test("rejects empty prompts and invalid enum values", async () => {
    const { fetch, requests } = mediaFetch(() => success("r", "m", {}));
    const tool = createGMICloudImageTool({ apiKey: "k", fetch });
    await expect(tool.call({ prompt: "   " })).rejects.toBeInstanceOf(GMICloudToolError);
    await expect(tool.call({ prompt: "x", image_size: "8K" as never })).rejects.toThrow("Invalid input for gmicloud_generate_image");
    await expect(tool.call({} as never)).rejects.toThrow("prompt");
    expect(requests).toHaveLength(0);
  });
});

describe("video tool", () => {
  test("polls the Request Queue until the job succeeds", async () => {
    const { fetch, requests } = mediaFetch((request) => {
      if (request.method === "POST") {
        return jsonResponse({ request_id: "req-vid", model: DEFAULT_GMICLOUD_VIDEO_MODEL, status: "queued" });
      }
      return requests.length < 3
        ? jsonResponse({ request_id: "req-vid", model: DEFAULT_GMICLOUD_VIDEO_MODEL, status: "processing" })
        : success("req-vid", DEFAULT_GMICLOUD_VIDEO_MODEL, { video_url: "https://cdn.example.com/clip.mp4" });
    });
    const tool = createGMICloudVideoTool({ apiKey: "k", fetch, pollIntervalMs: 1 });
    const result = await tool.call({ prompt: "Waves at sunset", duration: 5, ratio: "16:9", first_frame: "https://images.example.com/f.png" });
    expect(requests.map((r) => `${r.method} ${r.url.replace(MEDIA, "")}`)).toEqual([
      "POST /requests",
      "GET /requests/req-vid",
      "GET /requests/req-vid",
    ]);
    expect(requests[0]?.body.payload).toEqual({
      prompt: "Waves at sunset",
      duration: 5,
      ratio: "16:9",
      first_frame: "https://images.example.com/f.png",
    });
    expect(result.url).toBe("https://cdn.example.com/clip.mp4");
  });

  test("reports failed jobs as a GMICloudToolError", async () => {
    const { fetch } = mediaFetch(() =>
      jsonResponse({ request_id: "req-x", model: "m", status: "failed", error: { message: "content policy" } }),
    );
    const tool = createGMICloudVideoTool({ apiKey: "k", fetch });
    const promise = tool.call({ prompt: "x" });
    await expect(promise).rejects.toBeInstanceOf(GMICloudToolError);
    await expect(promise).rejects.toThrow("content policy");
  });

  test("validates duration and resolution", async () => {
    const tool = createGMICloudVideoTool({ apiKey: "k" });
    await expect(tool.call({ prompt: "x", duration: 0 })).rejects.toThrow("Invalid input");
    await expect(tool.call({ prompt: "x", duration: 2.5 })).rejects.toThrow("Invalid input");
    await expect(tool.call({ prompt: "x", resolution: "big" })).rejects.toThrow("720p");
  });

  test("times out with a clean error", async () => {
    const { fetch } = mediaFetch(() => jsonResponse({ request_id: "req-slow", model: "m", status: "processing" }));
    const tool = createGMICloudVideoTool({ apiKey: "k", fetch, pollIntervalMs: 5, pollTimeoutMs: 20 });
    await expect(tool.call({ prompt: "x" })).rejects.toThrow(/gmicloud_generate_video failed: timed out after 20 ms/);
  });
});

describe("text-to-speech tool", () => {
  test("uses the default model and voice", async () => {
    const { fetch, requests } = mediaFetch(() =>
      success("req-tts", DEFAULT_GMICLOUD_TTS_MODEL, { audio_url: "https://cdn.example.com/a.mp3" }),
    );
    const tool = createGMICloudTtsTool({ apiKey: "k", fetch });
    const result = await tool.call({ text: "Hello there" });
    expect(requests[0]?.body).toEqual({
      model: DEFAULT_GMICLOUD_TTS_MODEL,
      payload: { voice_id: "Dennis", text: "Hello there" },
    });
    expect(result.url).toBe("https://cdn.example.com/a.mp3");
  });

  test("a voice from the model overrides the configured default", async () => {
    const { fetch, requests } = mediaFetch(() => success("r", "m", { audio_url: "https://cdn.example.com/a.wav" }));
    const tool = createGMICloudTtsTool({ apiKey: "k", fetch, voice: "Ashley", model: "inworld-tts-1.5-max" });
    await tool.call({ text: "Hi", audio_encoding: "WAV" });
    await tool.call({ text: "Hi", voice_id: "Dennis", speaking_rate: 1.2 });
    expect(requests[0]?.body).toEqual({ model: "inworld-tts-1.5-max", payload: { voice_id: "Ashley", text: "Hi", audio_encoding: "WAV" } });
    expect(requests[1]?.body.payload).toEqual({ voice_id: "Dennis", text: "Hi", speaking_rate: 1.2 });
  });

  test("validates text length and speaking rate", async () => {
    const tool = createGMICloudTtsTool({ apiKey: "k" });
    await expect(tool.call({ text: "" })).rejects.toThrow("Invalid input for gmicloud_text_to_speech");
    await expect(tool.call({ text: "x".repeat(5001) })).rejects.toThrow("Invalid input");
    await expect(tool.call({ text: "x", speaking_rate: 9 })).rejects.toThrow("Invalid input");
  });
});

describe("error hygiene", () => {
  test("API keys and signed URL parameters never reach the error message", async () => {
    const apiKey = "sk-live-0123456789abcdef";
    const { fetch } = mediaFetch(() =>
      jsonResponse(
        { error: { message: `upstream rejected key ${apiKey} for https://bucket.example.com/a.mp3?X-Amz-Signature=deadbeef&token=abc` } },
        400,
      ),
    );
    const tool = createGMICloudTtsTool({ apiKey, fetch, maxRetries: 0 });
    let message = "";
    try {
      await tool.call({ text: "Hi" });
    } catch (error) {
      expect(error).toBeInstanceOf(GMICloudToolError);
      expect((error as Error & { cause?: unknown }).cause).toBeUndefined();
      message = (error as Error).message;
    }
    expect(message).toContain("gmicloud_text_to_speech failed: GMI API error (HTTP 400)");
    expect(message).not.toContain(apiKey);
    expect(message).not.toContain("X-Amz-Signature");
    expect(message).toContain("https://bucket.example.com/a.mp3");
  });

  test("redacts the GMI_API_KEY environment value too", async () => {
    const saved = process.env.GMI_API_KEY;
    process.env.GMI_API_KEY = "env-secret-value-42";
    try {
      const { fetch } = mediaFetch(() => jsonResponse({ error: "bad key env-secret-value-42 Bearer abc.def" }, 401));
      const tool = createGMICloudImageTool({ fetch });
      const error = await tool.call({ prompt: "x" }).catch((e: Error) => e);
      expect((error as Error).message).not.toContain("env-secret-value-42");
      expect((error as Error).message).not.toContain("abc.def");
    } finally {
      if (saved === undefined) delete process.env.GMI_API_KEY;
      else process.env.GMI_API_KEY = saved;
    }
  });
});

describe("createGMICloudMediaTools", () => {
  test("returns three tools that share one client and accept per-tool options", async () => {
    const { fetch, requests } = mediaFetch((request) =>
      success("r", request.body.model, { media_urls: [{ url: "https://cdn.example.com/f" }] }),
    );
    const tools = createGMICloudMediaTools({
      apiKey: "shared-key",
      fetch,
      image: { model: "gemini-3-pro-image" },
      tts: { voice: "Ashley" },
    });
    expect(tools).toHaveLength(3);
    const [image, video, tts] = tools;
    await image.call({ prompt: "x" });
    await video.call({ prompt: "x" });
    await tts.call({ text: "x" });
    expect(requests.map((r) => r.body.model)).toEqual(["gemini-3-pro-image", DEFAULT_GMICLOUD_VIDEO_MODEL, DEFAULT_GMICLOUD_TTS_MODEL]);
    expect(requests.every((r) => r.headers.authorization === "Bearer shared-key")).toBe(true);
    expect(requests[2]?.body.payload.voice_id).toBe("Ashley");
  });

  test("tools run inside llm.exec() and errors come back as tool output", async () => {
    const mediaMock = mediaFetch(() => success("r", "m", { audio_url: "https://cdn.example.com/a.mp3" }));
    const tts = createGMICloudTtsTool({ apiKey: "k", fetch: mediaMock.fetch });
    const { llm } = createLLM(() =>
      jsonResponse(
        completion({
          content: "",
          tool_calls: [
            { id: "call_1", name: "gmicloud_text_to_speech", arguments: '{"text":"Hello"}' },
            { id: "call_2", name: "gmicloud_text_to_speech", arguments: '{"text":""}' },
          ],
        }),
      ),
    );
    const result = await llm.exec({ messages: [{ role: "user", content: "Say hello" }], tools: [tts] });
    const [ok, bad] = result.newMessages.slice(1).map((m) => m.options as { toolResult: { result: unknown; isError: boolean } });
    expect(ok?.toolResult.isError).toBe(false);
    expect(ok?.toolResult.result).toMatchObject({ url: "https://cdn.example.com/a.mp3" });
    expect(bad?.toolResult.isError).toBe(true);
    expect(String(bad?.toolResult.result)).toContain("Invalid input for gmicloud_text_to_speech");
  });
});

describe("isPublicHttpUrl", () => {
  test.each([
    ["https://example.com/a.png", true],
    ["http://8.8.8.8/a.png", true],
    ["https://[2606:4700::1111]/a.png", true],
    ["ftp://example.com/a.png", false],
    ["https://127.0.0.1/a", false],
    ["https://172.20.1.1/a", false],
    ["https://192.168.1.1/a", false],
    ["https://100.64.0.1/a", false],
    ["https://2130706433/a", false],
    ["https://0x7f000001/a", false],
    ["https://metadata.google.internal/a", false],
    ["https://printer.local/a", false],
    ["https://[fe80::1]/a", false],
    ["https://[fd00::1]/a", false],
    ["https://[::ffff:127.0.0.1]/a", false],
    ["not a url", false],
  ])("%s -> %p", (url, expected) => {
    expect(isPublicHttpUrl(url)).toBe(expected);
  });
});
