/**
 * Image, video, and text-to-speech tools in a LlamaIndex agent.
 *
 *   GMI_API_KEY=... bun run examples/media-tools.ts
 *
 * Generated file URLs are often pre-signed. `sanitizeText` drops their query strings before
 * printing; keep the full URL only where you download the file.
 */
import { agent } from "@llamaindex/workflow";
import { createGMICloudMediaTools, createGMICloudTtsTool, gmicloud, sanitizeText } from "llamaindex-gmicloud";

// Call a tool directly.
const tts = createGMICloudTtsTool({ voice: "Dennis" });
const speech = await tts.call({ text: "Hello from GMI Cloud." });
console.log(sanitizeText(speech.url));

// Or hand all three tools to an agent.
const mediaAgent = agent({
  llm: gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash" }),
  tools: createGMICloudMediaTools(),
});
const result = await mediaAgent.run("Generate a 1:1 image of a lighthouse at dawn and give me the URL.");
console.log(sanitizeText(String(result.data.result)));
