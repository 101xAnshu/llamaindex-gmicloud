/**
 * Structured output with a Zod schema.
 *
 *   GMI_API_KEY=... bun run examples/structured-output.ts
 *
 * Needs Zod 4 in your project (`npm install zod@4`); Zod 3 schemas are rejected.
 */
import { gmicloud } from "llamaindex-gmicloud";
import { z } from "zod";

const llm = gmicloud({ model: "deepseek-ai/DeepSeek-V4-Flash", temperature: 0 });

const City = z.object({
  city: z.string(),
  country: z.string(),
  populationMillions: z.number(),
});

// 1. JSON schema response format: the reply text is JSON that matches the schema.
const response = await llm.chat({
  messages: [{ role: "user", content: "Give me facts about Tokyo." }],
  responseFormat: City,
});
console.log(City.parse(JSON.parse(String(response.message.content))));

// 2. exec(): LlamaIndex turns the schema into a tool and returns the parsed object.
const { object } = await llm.exec({
  messages: [{ role: "user", content: "Give me facts about Lima." }],
  responseFormat: City,
});
console.log(object);
