/**
 * Live smoke test against GMI Cloud.
 *
 *   GMI_API_KEY=... bun run smoke
 *   GMI_API_KEY_FILE=/path/to/key bun run smoke
 *   GMI_SMOKE_MODEL=Qwen/Qwen3.8-Flash bun run smoke
 *   bun run smoke --no-media        # skip the text-to-speech step
 *
 * The API key is never printed. Every line of output goes through `sanitizeText`, which removes
 * the key, bearer tokens, and signed URL query strings.
 */
import { readFileSync } from "node:fs";
import type { ChatMessage } from "@llamaindex/core/llms";
import { FunctionTool } from "@llamaindex/core/tools";
import { agent } from "@llamaindex/workflow";
import { Settings } from "llamaindex";
import { z } from "zod";
import {
  DEFAULT_GMICLOUD_MODEL,
  createGMICloudTtsTool,
  gmicloud,
  listModels,
  sanitizeText,
  type GMICloudMessageOptions,
} from "../src/index.js";

function readApiKey(): string | undefined {
  const fromEnv = process.env.GMI_API_KEY?.trim();
  if (fromEnv) return fromEnv;
  const file = process.env.GMI_API_KEY_FILE?.trim();
  if (!file) return undefined;
  const fromFile = readFileSync(file, "utf8").trim();
  return fromFile || undefined;
}

const apiKey = readApiKey();
if (!apiKey) {
  console.log("Set GMI_API_KEY or GMI_API_KEY_FILE to run the live smoke test. Skipping.");
  process.exit(0);
}

const runMedia = !process.argv.includes("--no-media");
const modelId = process.env.GMI_SMOKE_MODEL?.trim() || DEFAULT_GMICLOUD_MODEL;

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`Assertion failed: ${message}`);
}

function scrub(text: string): string {
  return sanitizeText(text, [apiKey]);
}

let failures = 0;
async function step(name: string, fn: () => Promise<string | void>) {
  const started = Date.now();
  process.stdout.write(`- ${name} ... `);
  try {
    const detail = await fn();
    console.log(`ok (${Date.now() - started} ms)${detail ? `\n    ${scrub(detail)}` : ""}`);
  } catch (error) {
    failures += 1;
    console.log(`FAILED (${Date.now() - started} ms)`);
    console.log(`    ${scrub(error instanceof Error ? error.message : String(error))}`);
  }
}

const llm = gmicloud({ apiKey, model: modelId, temperature: 0, maxTokens: 1024 });
Settings.llm = llm;
console.log(`Model: ${modelId}`);

await step("JSON.stringify(llm) hides credentials", async () => {
  const json = JSON.stringify(gmicloud({ apiKey, additionalChatOptions: { headers: { Authorization: `Bearer ${apiKey}` } } }));
  assert(!json.includes(apiKey) && !/authorization/i.test(json), "serialized LLM contains a credential");
  return "no key or Authorization header in the JSON";
});

await step("listModels()", async () => {
  const models = await listModels({ apiKey });
  assert(models.length > 0, "catalog is empty");
  const match = models.find((m) => m.id === modelId);
  assert(match, `${modelId} is not in the live catalog`);
  return `${models.length} models; ${modelId} context window ${match.contextLength ?? "n/a"}`;
});

await step("chat()", async () => {
  const response = await Settings.llm.chat({
    messages: [
      { role: "system", content: "Answer with a single word." },
      { role: "user", content: "What is the capital of France?" },
    ],
  });
  const text = String(response.message.content);
  assert(/paris/i.test(text), `expected "Paris", got ${JSON.stringify(text)}`);
  return `reply: ${JSON.stringify(text.trim())}`;
});

await step("chat({ stream: true })", async () => {
  const stream = await llm.chat({
    messages: [{ role: "user", content: "Count from 1 to 5, separated by spaces. Output only the numbers." }],
    stream: true,
  });
  let text = "";
  let textChunks = 0;
  for await (const chunk of stream) {
    if (chunk.delta) textChunks += 1;
    text += chunk.delta;
  }
  assert(textChunks > 1, `expected several text chunks, got ${textChunks}`);
  assert(/1.*2.*3.*4.*5/s.test(text), `unexpected streamed text ${JSON.stringify(text)}`);
  return `${textChunks} text chunks: ${JSON.stringify(text.trim())}`;
});

const weatherTool = FunctionTool.from(
  ({ city }: { city: string }) => ({ city, forecast: "sunny", temperatureC: 21 }),
  {
    name: "get_weather",
    description: "Get the current weather for a city.",
    parameters: z.object({ city: z.string().describe("City name") }),
  },
);

await step("tool calling round trip (chat -> tool -> answer)", async () => {
  const messages: ChatMessage<GMICloudMessageOptions>[] = [
    { role: "user", content: "What's the weather in Berlin right now? Use the get_weather tool." },
  ];
  const first = await llm.exec({ messages, tools: [weatherTool] });
  const call = first.toolCalls[0];
  assert(call?.name === "get_weather", "expected a get_weather tool call");
  assert(/berlin/i.test(String(call.input.city)), `unexpected city argument ${JSON.stringify(call.input)}`);
  const final = await llm.chat({ messages: [...messages, ...first.newMessages], tools: [weatherTool] });
  const answer = String(final.message.content);
  assert(/21|sunny/i.test(answer), `final answer ignored the tool result: ${JSON.stringify(answer)}`);
  return `tool input ${JSON.stringify(call.input)}; answer: ${JSON.stringify(answer.trim().slice(0, 120))}`;
});

await step("streaming tool call (exec({ stream: true }))", async () => {
  const result = await llm.exec({
    messages: [{ role: "user", content: "Use the get_weather tool for Tokyo." }],
    tools: [weatherTool],
    stream: true,
  });
  for await (const _chunk of result.stream) {
    // Drain any text the model produced.
  }
  const call = result.toolCalls[0];
  assert(call?.name === "get_weather", "expected a streamed get_weather tool call");
  assert(/tokyo/i.test(String(call.input.city)), `unexpected city argument ${JSON.stringify(call.input)}`);
  return `tool input ${JSON.stringify(call.input)}`;
});

await step("@llamaindex/workflow agent with tools", async () => {
  const weatherAgent = agent({ llm, tools: [weatherTool] });
  const result = await weatherAgent.run("What's the weather in Oslo? Use the tool, then answer in one sentence.");
  const answer = String(result.data.result);
  assert(/21|sunny/i.test(answer), `agent answer ignored the tool result: ${JSON.stringify(answer)}`);
  return `answer: ${JSON.stringify(answer.trim().slice(0, 120))}`;
});

const City = z.object({
  city: z.string(),
  country: z.string(),
  populationMillions: z.number(),
});

await step("structured output (chat({ responseFormat }))", async () => {
  const response = await llm.chat({
    messages: [{ role: "user", content: "Give facts about Tokyo as JSON with city, country, and populationMillions." }],
    responseFormat: City,
  });
  const parsed = City.parse(JSON.parse(String(response.message.content)));
  assert(/tokyo/i.test(parsed.city), "unexpected city");
  return JSON.stringify(parsed);
});

await step("structured output (exec({ responseFormat }))", async () => {
  const result = await llm.exec({
    messages: [{ role: "user", content: "Give facts about Lima, Peru." }],
    responseFormat: City,
  });
  const parsed = City.parse(result.object);
  assert(/lima/i.test(parsed.city), "unexpected city");
  return JSON.stringify(parsed);
});

if (runMedia) {
  await step("createGMICloudTtsTool()", async () => {
    const tts = createGMICloudTtsTool({ apiKey });
    const result = await tts.call({ text: "Hello from LlamaIndex on GMI Cloud." });
    assert(result.url.startsWith("https://") || result.url.startsWith("http://"), "missing audio URL");
    return `requestId=${result.requestId} status=${result.status} audio=${scrub(result.url)}`;
  });
}

console.log(failures === 0 ? "All smoke checks passed." : `${failures} smoke check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
