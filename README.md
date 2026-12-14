# llamaindex-gmicloud

[GMI Cloud](https://www.gmicloud.ai) for [LlamaIndex.TS](https://ts.llamaindex.ai).

- `GMICloudLLM` / `gmicloud()`: a `ToolCallLLM` for GMI Cloud's OpenAI-compatible inference API, with streaming, tool calling, structured output, multimodal input, and reasoning content.
- `createGMICloudImageTool`, `createGMICloudVideoTool`, `createGMICloudTtsTool`: `FunctionTool`s for image, video, and speech generation through the GMI Cloud Request Queue. They work with agents and `llm.exec({ tools })`.
- `listModels()`: the live model catalog for your API key.

Built on [`gmicloud-sdk`](https://www.npmjs.com/package/gmicloud-sdk). Ships ESM and CommonJS builds with type definitions. Requires Node.js 20+ (Bun and Deno also work).

## Install

```bash
npm install llamaindex-gmicloud @llamaindex/core@0.6.22 llamaindex@0.12.1
# optional, for agent():
npm install @llamaindex/workflow@1.1.24
# optional, if your own code builds Zod schemas (tools, structured output):
npm install zod@4
```

`@llamaindex/core` is a peer dependency with the range `^0.6.22`. Tested combination:

| Package | Version |
| --- | --- |
| `@llamaindex/core` | `0.6.22` (also checked against `0.6.23`) |
| `llamaindex` | `0.12.1` |
| `@llamaindex/workflow` | `1.1.24` |

Why `0.6.22` or newer: `@llamaindex/core` switched its own schema handling to Zod 4 in `0.6.21`, and this package builds tool schemas and structured output with Zod 4. `llamaindex@0.12.1` and `@llamaindex/workflow@1.1.24` both pin `@llamaindex/core@0.6.22` exactly, so an older core would be installed as a second copy.

To use `@llamaindex/core@0.6.23` with `llamaindex@0.12.1`, override both `@llamaindex/core` and `@llamaindex/env` (`0.1.31`, which core `0.6.23` depends on). Otherwise two copies of `@llamaindex/env` load and LlamaIndex prints "llamaindex was already imported".

Make sure there is only one copy of `@llamaindex/core` in `node_modules` (`npm ls @llamaindex/core`). With two copies, `Settings.llm`, the callback manager, and `instanceof` checks are split between them, so events go missing and agents may not find your LLM. If `npm ls` shows a nested copy, align the versions above or add an `overrides` (npm) / `resolutions` (Yarn, Bun) entry for `@llamaindex/core`.

Get an API key from the [GMI Cloud console](https://console.gmicloud.ai) and export it:

```bash
export GMI_API_KEY="..."
```

## Quickstart

```ts
import { Settings } from "llamaindex";
import { gmicloud } from "llamaindex-gmicloud";

Settings.llm = gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash", temperature: 0 });

const response = await Settings.llm.chat({
  messages: [
    { role: "system", content: "You are a concise assistant." },
    { role: "user", content: "What is the capital of France?" },
  ],
});
console.log(response.message.content);
```

Everything in LlamaIndex that reads `Settings.llm` (query engines, chat engines, agents, response synthesizers) now uses GMI Cloud.

`complete()` works too:

```ts
const { text } = await Settings.llm.complete({ prompt: "Write a tagline for a GPU cloud." });
```

## Streaming

```ts
const stream = await Settings.llm.chat({
  messages: [{ role: "user", content: "Write a haiku about GPUs." }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.delta);
}
```

Each chunk is a LlamaIndex `ChatResponseChunk`: `delta` holds new text and `raw` holds the GMI Cloud stream chunk (including `finish_reason` and, on the last chunk, token `usage`). Breaking out of the loop cancels the HTTP request.

Only the first choice is read. `additionalChatOptions.n` must be `1` (or unset); other values are rejected before the request is sent.

## Tool calling

Any LlamaIndex tool works. `exec()` calls the model, runs the tools it asks for, and returns the new messages:

```ts
import type { ChatMessage } from "@llamaindex/core/llms";
import { tool } from "llamaindex";
import { gmicloud, type GMICloudMessageOptions } from "llamaindex-gmicloud";
import { z } from "zod";

const llm = gmicloud();

const getWeather = tool({
  name: "get_weather",
  description: "Get the current weather for a city.",
  parameters: z.object({ city: z.string() }),
  execute: ({ city }) => ({ city, forecast: "sunny", temperatureC: 21 }),
});

const messages: ChatMessage<GMICloudMessageOptions>[] = [
  { role: "user", content: "What's the weather in Berlin?" },
];

for (let turn = 0; turn < 5; turn++) {
  const { newMessages, toolCalls, invalidToolCalls } = await llm.exec({ messages, tools: [getWeather] });
  messages.push(...newMessages);
  if (toolCalls.length === 0 && invalidToolCalls.length === 0) break;
}
console.log(messages.at(-1)?.content);
```

`GMICloudLLM` implements `exec()` itself instead of using the inherited LlamaIndex version:

- It never changes `params`, `params.tools`, or `params.responseFormat`.
- A tool runs only when the response finished cleanly (`finish_reason` is `tool_calls` or `stop`) and its arguments are a complete JSON object. Empty arguments (`""` or `{}`) are a valid zero-argument call. Truncated JSON, arrays, primitives, calls cut off by `finish_reason: "length"` or `"content_filter"`, and streams that end without a `finish_reason` are never executed. Each such call is listed in `invalidToolCalls` (with a `reason`) and gets an error tool result in `newMessages`, so the model can retry on the next turn.
- `toolCalls` lists only the calls that were executed.
- With `stream: true` and tools, `exec()` reads the whole response before it returns, because a tool call can follow introductory text. The assistant message keeps that text and the full `reasoningContent`, and `stream` replays the chunks. Without tools, `stream` is live, and breaking out of it cancels the HTTP request.

With `@llamaindex/workflow`:

```ts
import { agent } from "@llamaindex/workflow";

const weatherAgent = agent({ llm: gmicloud(), tools: [getWeather] });
const result = await weatherAgent.run("What's the weather in Oslo?");
console.log(result.data.result);
```

If you call `chat()` directly, tool calls are in `message.options.toolCall`:

```ts
const response = await llm.chat({ messages, tools: [getWeather] });
for (const call of response.message.options?.toolCall ?? []) {
  console.log(call.id, call.name, call.input);
}
```

`input` is a parsed object. If the model sends arguments that are not a JSON object (for example, output cut off by `maxTokens`), `input` stays the raw string so you can see what happened. `chat()` does not execute anything, so check `raw.choices[0].finish_reason` yourself before running such calls, or use `exec()`.

When streaming with tools, a call appears in `options.toolCall` once both its `id` and `name` have arrived, and its `id` never changes afterwards (argument fragments that arrive earlier are buffered). Arguments are raw strings while they arrive. The chunk with `finish_reason` carries the final calls with parsed `input`. Parallel tool calls are merged by index. If a server never sends an `id`, the call gets one fallback id (`call_<index>`) on the final chunk. A different `id` or `name` on the same index within one response throws `GmiStreamError`. Calls that never get a name are left out of `options.toolCall` and reported in `options.invalidToolCalls`.

When `supportToolCall` is `false`, passing a non-empty `tools` array to `chat()` or `exec()` (or a Zod `responseFormat` to `exec()`, which needs a tool) is rejected with an error before any request is sent.

Tool results go back to the model as `tool` messages. LlamaIndex marks them with `options.toolResult`; you never build them by hand.

Pass GMI request fields such as `tool_choice` through `additionalChatOptions`:

```ts
await llm.chat({
  messages,
  tools: [getWeather],
  additionalChatOptions: { tool_choice: "required", parallel_tool_calls: false },
});
```

## Structured output

Pass a Zod 4 schema as `responseFormat`. It is sent as a JSON Schema `response_format`, and the reply is JSON text:

```ts
const City = z.object({ city: z.string(), country: z.string(), populationMillions: z.number() });

const response = await llm.chat({
  messages: [{ role: "user", content: "Give me facts about Tokyo." }],
  responseFormat: City,
});
const city = City.parse(JSON.parse(String(response.message.content)));
```

`exec()` turns the schema into a `format_output` tool and returns the parsed object. The model's output is validated against the schema; if it does not match, `object` is `undefined` and the tool result in `newMessages` is an error that describes the mismatch:

```ts
const { object } = await llm.exec({
  messages: [{ role: "user", content: "Give me facts about Lima." }],
  responseFormat: City,
});
```

`responseFormat` also accepts a plain JSON Schema object or an OpenAI-style format such as `{ type: "json_object" }` or `{ type: "json_schema", json_schema: { name, schema, strict } }`. Zod 3 schemas are rejected with a clear error by both `chat()` and `exec()`; use Zod 4 (`npm install zod@4`) or JSON Schema. When `structuredOutput: false` is set, any `responseFormat` is rejected by `chat()` and `exec()` instead of being dropped silently.

## Multimodal input

User messages accept LlamaIndex content parts. They map to GMI Cloud content parts like this:

| LlamaIndex part | Sent as |
| --- | --- |
| `{ type: "text", text }` | `text` |
| `{ type: "image_url", image_url: { url }, detail? }` | `image_url` (https or data URL) |
| `{ type: "image", data, mimeType }` | `image_url` with a base64 data URL |
| `{ type: "audio", data, mimeType }` | `input_audio` |
| `{ type: "video", data, mimeType }` | `video_url` (an http(s) URL in `data` is used as is) |
| `{ type: "file", ... }` | rejected (extract the text first) |

```ts
const response = await gmicloud({ model: "deepseek-ai/deepseek-v4-flash-vision-exp" }).chat({
  messages: [
    {
      role: "user",
      content: [
        { type: "text", text: "What is in this picture?" },
        { type: "image_url", image_url: { url: "https://example.com/cat.png" } },
      ],
    },
  ],
});
```

Only models with vision or audio support accept media parts. System and developer messages accept text only.

## Reasoning content

Reasoning models on GMI Cloud (DeepSeek, Qwen, GLM, MiniMax, and others) return their chain of thought separately. It never leaks into `message.content` or `delta`:

```ts
const response = await llm.chat({ messages: [{ role: "user", content: "Is 221 prime?" }] });
console.log(response.message.content); // the answer
console.log(response.message.options?.reasoningContent); // the reasoning
```

While streaming, reasoning text arrives in `chunk.options.reasoningContent`. When tools are passed, reasoning is attached to the next text or tool call chunk instead of being sent on its own chunk. The `llm-end` event and the assistant message built by `exec()` carry the full accumulated reasoning. Assistant messages that carry `options.reasoningContent` send it back as `reasoning_content`, which some models need for multi-turn tool use.

## Media tools

```ts
import { agent } from "@llamaindex/workflow";
import { createGMICloudMediaTools, createGMICloudTtsTool, gmicloud, sanitizeText } from "llamaindex-gmicloud";

const tts = createGMICloudTtsTool({ voice: "Dennis" });
const speech = await tts.call({ text: "Hello from GMI Cloud." });
// The URL may be pre-signed; do not log its query string.
console.log(sanitizeText(speech.url));

// All three, sharing one client:
const mediaTools = createGMICloudMediaTools({
  image: { model: "gemini-3-pro-image" },
  video: { pollTimeoutMs: 20 * 60_000 },
});
const mediaAgent = agent({ llm: gmicloud(), tools: mediaTools });
```

| Function | Tool name | Default model | Arguments |
| --- | --- | --- | --- |
| `createGMICloudImageTool` | `gmicloud_generate_image` | `gemini-3.1-flash-image` | `prompt`, `aspect_ratio?`, `image_size?` (`512`, `1K`, `2K`, `4K`), `image_output_format?` (`png`, `jpeg`), `image?` (reference image URLs) |
| `createGMICloudVideoTool` | `gmicloud_generate_video` | `seedance-2-0-260128` | `prompt`, `duration?` (1 to 60 s), `resolution?`, `ratio?`, `first_frame?` (image URL), `generate_audio?` |
| `createGMICloudTtsTool` | `gmicloud_text_to_speech` | `inworld-tts-2` | `text`, `voice_id?`, `audio_encoding?` (`MP3`, `WAV`, `OGG_OPUS`, `FLAC`), `speaking_rate?` (0.5 to 2) |

Every tool returns `{ model, requestId, status, url, urls }`. The video tool waits for the job (up to 15 minutes by default), polling the Request Queue.

Options (all optional): the connection options listed under [Configuration](#configuration), plus `model`, `name`, `description`, `pollTimeoutMs`, `pollIntervalMs`, `allowedHosts`, and `defaultPayload` (extra payload fields for every request; arguments from the model take precedence). `createGMICloudTtsTool` also takes `voice`. `createGMICloudMediaTools` takes the connection options, a shared `allowedHosts`, and per-tool `image`, `video`, and `tts` option objects.

Safety:

- Before any request is sent, the tool validates its options (`pollIntervalMs` and `pollTimeoutMs` must be finite numbers greater than 0; invalid values throw when the tool is created) and the effective payload: `defaultPayload` merged with the model's arguments. Known fields (prompt, URLs, aspect ratio, resolution, duration, voice, and so on) are checked against the same rules as the arguments; unknown provider-specific fields pass through unchanged. Invalid input throws a `GMICloudToolError` that describes the problem, so the model can correct itself.
- URL arguments (`image`, `first_frame`) are checked locally, before GMI Cloud is called. Only `http(s)` URLs without embedded credentials pass. Local and single-label host names (`localhost`, `*.local`, `*.internal`, trailing-dot variants), and every IANA special-purpose IPv4 and IPv6 range (private, loopback, link-local and cloud metadata, CGNAT, documentation, benchmarking, multicast, reserved, NAT64, IPv4-mapped, unique-local, and others) are rejected.
- These checks are syntactic. There is no DNS lookup, and GMI Cloud, not this package, fetches the URL. A public host name that resolves to a private address is not detected locally. To restrict fetches strictly, pass `allowedHosts` (`"cdn.example.com"` matches that host, `"*.example.com"` matches its subdomains); URLs on any other host are rejected.
- Error messages are built from an allowlist: tool name, a category (`auth`, `rate_limited`, `api_error`, `job_failed`, `timeout`, and so on), HTTP status, provider error code, and request id. These are also available as fields on `GMICloudToolError`. When the tool creates its own client, the sanitized upstream reason is appended. When you pass a preconfigured `client`, the tool cannot see that client's key, so upstream error text is never included.
- Error messages never contain your API key, bearer tokens, or query strings of signed URLs.
- Creating a tool never throws for a missing API key; the error appears when the tool runs.

## Model discovery

```ts
import { gmicloud, listModels } from "llamaindex-gmicloud";

const models = await listModels();
for (const model of models) console.log(model.id, model.contextLength);

// Or reuse an LLM's client:
const sameModels = await gmicloud().listModels();
```

Each entry has `id`, and `name`, `contextLength`, and `ownedBy` when the API provides them, plus the untouched entry in `raw`.

## Configuration

```ts
const llm = gmicloud({
  model: "Qwen/Qwen3.8-Flash",
  temperature: 0.2,
  topP: 0.95,
  maxTokens: 2048,
  additionalChatOptions: { top_k: 40, chat_template_kwargs: { enable_thinking: false } },
});
```

| Option | Default | Description |
| --- | --- | --- |
| `model` | `deepseek-ai/DeepSeek-V4-Flash` | Any chat model ID from `listModels()`. |
| `temperature` | `0.1` | Sampling temperature. |
| `topP` | `1` | Nucleus sampling. |
| `maxTokens` | unset | Maximum tokens to generate. |
| `contextWindow` | curated value | Overrides `metadata.contextWindow`. |
| `supportToolCall` | `true` | Overrides tool calling support. When `false`, passing tools is rejected. |
| `structuredOutput` | `true` | When `false`, passing `responseFormat` is rejected. |
| `tokenizer` | `undefined` | Reported in `metadata.tokenizer`. |
| `streamUsage` | `true` | Request token usage on streamed responses. |
| `additionalChatOptions` | unset | Extra request fields for every call. |
| `apiKey` | `GMI_API_KEY`, then `GMICLOUD_API_KEY` | API key. |
| `baseURL` | `https://api.gmi-serving.com/v1` | Inference API base URL. |
| `mediaBaseURL` | GMI Request Queue URL | Media API base URL (used by the tools). |
| `organizationId` | `GMI_ORG_ID` | Sent as `X-Organization-ID`. |
| `timeoutMs` | `60000` | Per-attempt HTTP timeout. See [Retries and timeouts](#retries-and-timeouts). |
| `maxRetries` | `2` | Retries for HTTP 408, 429, 500, 502, 503, 504, and transport errors. |
| `fetch` | `globalThis.fetch` | Custom fetch implementation. |
| `defaultHeaders` | unset | Headers for every request. |
| `client` | unset | A preconfigured `GmiClient`. Connection options are ignored when set. |

The client is created on first use, so `gmicloud()` never throws at import time.

`JSON.stringify(llm)` returns model settings only. The API key, `defaultHeaders`, the client, and `additionalChatOptions` (which can hold an `Authorization` header) are never serialized.

`additionalChatOptions` (on the constructor or per call) takes GMI Cloud request fields in snake_case, such as `top_k`, `min_p`, `seed`, `stop`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `tool_choice`, `parallel_tool_calls`, `max_completion_tokens`, `context_length_exceeded_behavior`, and model-specific fields like `chat_template_kwargs`. Three keys control the HTTP request instead of the body: `signal` (an `AbortSignal`), `headers`, and `timeoutMs`.

```ts
const controller = new AbortController();
setTimeout(() => controller.abort(), 5_000);
await llm.chat({ messages, additionalChatOptions: { signal: controller.signal } });
```

### Custom models and endpoints

Any model ID works, including ones released after this package. `metadata` comes from a curated table of current GMI Cloud models (`GMICLOUD_MODELS`); unknown IDs get a 131,072 token context window, tool calling, and structured output. Override them when you know better:

```ts
const llm = gmicloud({ model: "acme/new-model", contextWindow: 32_768 });
```

Point `baseURL` at a proxy or a dedicated endpoint that speaks the same API:

```ts
const llm = gmicloud({ baseURL: "https://my-gateway.example.com/v1", apiKey: process.env.MY_KEY });
```

Or share one `GmiClient`:

```ts
import { GmiClient, gmicloud, createGMICloudTtsTool } from "llamaindex-gmicloud";

const client = new GmiClient({ apiKey: process.env.GMI_API_KEY, maxRetries: 4 });
const llm = gmicloud({ client });
const tts = createGMICloudTtsTool({ client });
```

## Error handling

Errors come from `gmicloud-sdk` and are re-exported:

```ts
import { GmiApiError, GmiAuthError, GmiRateLimitError, GmiTimeoutError } from "llamaindex-gmicloud";

try {
  await llm.chat({ messages });
} catch (error) {
  if (error instanceof GmiAuthError) console.error("Check GMI_API_KEY.");
  else if (error instanceof GmiRateLimitError) {
    console.error(error.retryAfterMs !== undefined ? `Retry after ${error.retryAfterMs} ms.` : "Rate limited.");
  }
  else if (error instanceof GmiTimeoutError) console.error("Request timed out.");
  else if (error instanceof GmiApiError) console.error(error.status, error.message);
  else throw error;
}
```

| Error | When |
| --- | --- |
| `GmiConfigError` | Missing API key or invalid options. |
| `GmiAuthError` | HTTP 401 or 403. |
| `GmiRateLimitError` | HTTP 429 (`retryAfterMs` holds the server hint). |
| `GmiApiError` | Any other non-2xx response (`status`, `code`, `requestId`, `body`). |
| `GmiTimeoutError` | A request or media job exceeded its time budget. |
| `GmiAbortError` | Your `AbortSignal` fired. |
| `GmiConnectionError` | DNS, TCP, or TLS failure. |
| `GmiStreamError` | Malformed data or an error event inside a stream. |
| `GmiJobFailedError` | A media job ended as `failed` or `cancelled`. |
| `GMICloudToolError` | A media tool failed or got invalid input (secrets removed). |

With streaming, HTTP errors are thrown by `await llm.chat({ stream: true })` itself, before you start iterating.

Errors from `chat()`, streaming, and `listModels()` are sanitized copies of the SDK errors: configured keys, credential headers, bearer tokens, common key formats (`sk-...`, `gmi_...`, JWTs), `api_key=` / `token=` pairs, and signed URL query strings are removed from the message, stack, and body. The copies keep their class and fields, so `instanceof GmiAuthError`, `status`, `requestId`, and `retryAfterMs` work as usual. The same helpers are exported as `sanitizeText(text, secrets?)` and `sanitizeError(error, secrets?)` for your own logs.

### Retries and timeouts

These come from `gmicloud-sdk`:

- Retries: up to `maxRetries` (default `2`) with exponential backoff, for HTTP 408, 429, 500, 502, 503, 504, and transport errors (connection failures and per-attempt timeouts). A `Retry-After` header is honored when present. Other statuses, and aborts from your `AbortSignal`, are not retried.
- Media jobs: the `POST` that creates a job defaults to 0 retries, so a transient error never creates a duplicate paid job. Status polling uses the normal retry settings.
- `timeoutMs` (default `60000`) is a per-attempt timer. For a streaming chat it covers the time until the response headers arrive; once the stream starts, there is no timer on the body, so use an `AbortSignal` to bound a whole stream.
- Media tools wait for a job with a separate polling deadline, `pollTimeoutMs` (5 minutes for images, 15 for video, 2 for speech by default). The per-attempt `timeoutMs` still applies to each HTTP request made while polling.
- `retryAfterMs` on `GmiRateLimitError` is `undefined` when the server sent no hint, so check it before printing.

## API reference

### LLM

- `class GMICloudLLM extends ToolCallLLM<GMICloudChatOptions, GMICloudMessageOptions>`
  - `constructor(init?: GMICloudLLMInit)`
  - `chat(params)`: streaming and non-streaming, with `tools`, `responseFormat`, and `additionalChatOptions`.
  - `exec(params)`, `streamExec(params)`: implemented here (see [Tool calling](#tool-calling)); return `toolCalls`, `invalidToolCalls`, `newMessages`, and `object`.
  - `complete(params)`: inherited from LlamaIndex.
  - `metadata: LLMMetadata`, `supportToolCall: boolean`, `toJSON()` (no credentials)
  - `client: GmiClient` (created on first access)
  - `listModels(options?: { signal?: AbortSignal }): Promise<GMICloudModel[]>`
- `gmicloud(init?: GMICloudLLMInit): GMICloudLLM`
- Types: `GMICloudLLMInit`, `GMICloudChatOptions`, `GMICloudMessageOptions` (`toolCall`, `toolResult`, `reasoningContent`, `invalidToolCalls`), `GMICloudExecResponse`, `GMICloudExecStreamResponse`, `GMICloudInvalidToolCall`

### Models

- `listModels(options?: ListModelsOptions): Promise<GMICloudModel[]>`
- `getModelInfo(model: string)`: `{ contextWindow, toolCall, structuredOutput, known }`
- `GMICLOUD_MODELS`, `DEFAULT_GMICLOUD_MODEL`, `DEFAULT_GMICLOUD_CONTEXT_WINDOW`
- Types: `GMICloudModel`, `GMICloudModelInfo`, `GMICloudKnownModel`, `ListModelsOptions`

### Media tools

- `createGMICloudImageTool(options?)`, `createGMICloudVideoTool(options?)`, `createGMICloudTtsTool(options?)`, `createGMICloudMediaTools(options?)`
- `imageToolSchema`, `videoToolSchema`, `ttsToolSchema` (Zod schemas for the arguments)
- `isPublicHttpUrl(url: string, options?: { allowedHosts?: string[] }): boolean`
- `GMICloudToolError` (`tool`, `category`, `status`, `jobStatus`, `requestId`, `code`)
- `DEFAULT_GMICLOUD_IMAGE_MODEL`, `DEFAULT_GMICLOUD_VIDEO_MODEL`, `DEFAULT_GMICLOUD_TTS_MODEL`, `DEFAULT_GMICLOUD_VOICE`
- Types: `GMICloudMediaTool`, `GMICloudMediaToolOptions`, `GMICloudTtsToolOptions`, `GMICloudMediaToolsOptions`, `GMICloudMediaToolResult`, `GMICloudImageToolInput`, `GMICloudVideoToolInput`, `GMICloudTtsToolInput`, `GMICloudToolErrorCategory`, `GMICloudToolErrorDetails`, `PublicUrlOptions`

### Conversion helpers

For building on top of this package or testing:

- `toGMICloudMessages(messages)`, `toGMICloudMessage(message)`, `toGMICloudContentPart(part)`
- `toGMICloudTool(tool)`, `toGMICloudResponseFormat(responseFormat)`, `zodSchemaToJsonSchema(schema)`
- `fromGMICloudCompletion(completion)`, `parseToolCall(id, name, args)`, `parseToolArguments(args)`, `primaryChoice(choices)`, `ToolCallAccumulator`, `contentToText(content)`
- `sanitizeText(text, secrets?)`, `sanitizeError(error, secrets?)`
- `createGMICloudClient(options?)` and the `GMICloudClientOptions` type

Tool results go back to the model as JSON: a structured `toolResult.result` (such as a media tool's `{ model, requestId, status, url, urls }`) is sent as `JSON.stringify(result)`, and a plain string result is sent as is.

### Re-exports from `gmicloud-sdk`

`GmiClient`, `GmiError`, `GmiConfigError`, `GmiApiError`, `GmiAuthError`, `GmiRateLimitError`, `GmiTimeoutError`, `GmiAbortError`, `GmiConnectionError`, `GmiStreamError`, `GmiJobFailedError`, `isGmiError`.

## TypeScript

Use `"skipLibCheck": true` in your `tsconfig.json`. With `skipLibCheck: false`, the declaration files shipped by the tested LlamaIndex packages fail to type-check on their own: `@llamaindex/core` and `llamaindex` import types from `ajv` (not installed by default), `@llamaindex/core/tools` has Zod generic constraint errors, and `@llamaindex/node-parser` and `@llamaindex/workflow-core` report further errors. None of these come from this package's declarations.

## Development

```bash
bun install
bun run typecheck
bun test
bun run build
GMI_API_KEY=... bun run smoke    # live checks against GMI Cloud (add --no-media to skip TTS)
```

`bun run smoke` also reads the key from a file named in `GMI_API_KEY_FILE`.

## License

MIT
