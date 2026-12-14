import type { ResponseFormat } from "gmicloud-sdk";
import { z } from "zod";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Duck-typed check that matches Zod 3 and Zod 4 schemas from any package copy. */
export function isZodSchema(value: unknown): value is { parse: unknown; safeParse: unknown } {
  return (
    isRecord(value) &&
    typeof (value as { parse?: unknown }).parse === "function" &&
    typeof (value as { safeParse?: unknown }).safeParse === "function"
  );
}

function isZodV4Schema(value: unknown): value is z.core.$ZodType {
  return isZodSchema(value) && "_zod" in value;
}

/** Converts a Zod 4 schema into a plain JSON Schema object. */
export function zodSchemaToJsonSchema(schema: unknown): Record<string, unknown> {
  if (!isZodSchema(schema)) throw new Error("Expected a Zod schema.");
  if (!isZodV4Schema(schema)) {
    throw new Error(
      "Zod 3 schemas are not supported. Use Zod 4 (`import { z } from \"zod\"`) or pass a JSON Schema object.",
    );
  }
  const json: unknown = z.toJSONSchema(schema, { io: "input", unrepresentable: "any" });
  if (!isRecord(json)) throw new Error("Could not convert the Zod schema to JSON Schema.");
  const { $schema: _ignored, ...rest } = json;
  return rest;
}

const RESPONSE_FORMAT_TYPES = new Set(["text", "json_object", "json_schema"]);

function schemaName(schema: Record<string, unknown>, fallback: string): string {
  const raw = typeof schema.title === "string" ? schema.title : fallback;
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
  return cleaned || fallback;
}

/**
 * Maps the `responseFormat` accepted by LlamaIndex `chat()` / `complete()` onto GMI Cloud's
 * `response_format`:
 *
 * - a Zod 4 schema becomes a `json_schema` format,
 * - an OpenAI-style format (`{ type: "json_object" }`, `{ type: "json_schema", json_schema }`) passes through,
 * - any other object is treated as a JSON Schema.
 */
export function toGMICloudResponseFormat(responseFormat: unknown): ResponseFormat | undefined {
  if (responseFormat === undefined || responseFormat === null) return undefined;
  if (isZodSchema(responseFormat)) {
    const schema = zodSchemaToJsonSchema(responseFormat);
    return {
      type: "json_schema",
      json_schema: { name: schemaName(schema, "response_format"), schema },
    };
  }
  if (!isRecord(responseFormat)) {
    throw new Error("`responseFormat` must be a Zod schema, a JSON Schema object, or an OpenAI-style response format.");
  }
  // "text", "json_object", and "json_schema" are not JSON Schema types, so a match means
  // the caller passed an OpenAI-style response format rather than a schema.
  if (typeof responseFormat.type === "string" && RESPONSE_FORMAT_TYPES.has(responseFormat.type)) {
    if (responseFormat.type === "json_schema" && !isRecord(responseFormat.json_schema)) {
      throw new Error('A "json_schema" response format needs a `json_schema` object.');
    }
    return responseFormat as ResponseFormat;
  }
  return {
    type: "json_schema",
    json_schema: { name: schemaName(responseFormat, "response_format"), schema: responseFormat },
  };
}
