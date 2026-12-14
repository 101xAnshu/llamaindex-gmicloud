/**
 * Chat and streaming with GMI Cloud.
 *
 *   GMI_API_KEY=... bun run examples/chat-and-stream.ts
 */
import { Settings } from "llamaindex";
import { gmicloud } from "llamaindex-gmicloud";

Settings.llm = gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash", temperature: 0 });

const response = await Settings.llm.chat({
  messages: [
    { role: "system", content: "You are a concise assistant." },
    { role: "user", content: "Explain retrieval-augmented generation in one sentence." },
  ],
});
console.log(response.message.content);

const stream = await Settings.llm.chat({
  messages: [{ role: "user", content: "Write a haiku about GPUs." }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.delta);
}
process.stdout.write("\n");
