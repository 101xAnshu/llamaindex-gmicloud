import { describe, expect, test } from "bun:test";
import { z } from "zod";
import { toGMICloudResponseFormat, zodSchemaToJsonSchema } from "../src/index.js";

describe("toGMICloudResponseFormat", () => {
  test("returns undefined for null and undefined", () => {
    expect(toGMICloudResponseFormat(undefined)).toBeUndefined();
    expect(toGMICloudResponseFormat(null)).toBeUndefined();
  });

  test("names Zod schemas from their title metadata", () => {
    const schema = z.object({ answer: z.string() }).meta({ title: "final answer" });
    expect(toGMICloudResponseFormat(schema)).toMatchObject({
      type: "json_schema",
      json_schema: { name: "final_answer", schema: { title: "final answer", type: "object" } },
    });
  });

  test("passes through a complete json_schema format and text format", () => {
    const format = { type: "json_schema", json_schema: { name: "x", schema: { type: "object" }, strict: true } };
    expect(toGMICloudResponseFormat(format)).toBe(format as never);
    expect(toGMICloudResponseFormat({ type: "text" })).toEqual({ type: "text" });
  });

  test("rejects values that are not objects", () => {
    expect(() => toGMICloudResponseFormat("json")).toThrow("`responseFormat` must be");
    expect(() => toGMICloudResponseFormat([1, 2])).toThrow("`responseFormat` must be");
  });
});

describe("zodSchemaToJsonSchema", () => {
  test("keeps optional fields out of required and drops $schema", () => {
    const json = zodSchemaToJsonSchema(z.object({ a: z.string(), b: z.number().optional(), c: z.boolean().default(true) }));
    expect(json.$schema).toBeUndefined();
    expect(json.required).toEqual(["a"]);
  });

  test("rejects non-Zod values", () => {
    expect(() => zodSchemaToJsonSchema({ type: "object" })).toThrow("Expected a Zod schema");
  });
});
