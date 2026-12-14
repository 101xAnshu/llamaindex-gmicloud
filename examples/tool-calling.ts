/**
 * Tool calling with a LlamaIndex FunctionTool.
 *
 *   GMI_API_KEY=... bun run examples/tool-calling.ts
 *
 * Needs Zod 4 in your project (`npm install zod@4`).
 */
import type { ChatMessage } from "@llamaindex/core/llms";
import { tool } from "llamaindex";
import { gmicloud, type GMICloudMessageOptions } from "llamaindex-gmicloud";
import { z } from "zod";

const llm = gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash" });

const getWeather = tool({
  name: "get_weather",
  description: "Get the current weather for a city.",
  parameters: z.object({ city: z.string().describe("City name") }),
  execute: ({ city }) => ({ city, forecast: "sunny", temperatureC: 21 }),
});

const messages: ChatMessage<GMICloudMessageOptions>[] = [
  { role: "user", content: "What's the weather in Berlin?" },
];

// Keep calling the model until it stops asking for tools.
for (let turn = 0; turn < 5; turn++) {
  const { newMessages, toolCalls, invalidToolCalls } = await llm.exec({ messages, tools: [getWeather] });
  messages.push(...newMessages);
  for (const call of toolCalls) console.log(`called ${call.name}(${JSON.stringify(call.input)})`);
  // Invalid calls (cut-off or malformed arguments) were not run; the model sees an error result and can retry.
  for (const call of invalidToolCalls) console.log(`skipped ${call.name || "<unnamed>"}: ${call.reason}`);
  if (toolCalls.length === 0 && invalidToolCalls.length === 0) break;
}

console.log(messages.at(-1)?.content);
