import type { RequestOptions } from "gmicloud-sdk";
import { createGMICloudClient, type GMICloudClientOptions } from "./client.js";
import { connectionSecrets, sanitizeError } from "./sanitize.js";

/** Default chat model: fast, inexpensive, and supports tool calling and JSON schema output. */
export const DEFAULT_GMICLOUD_MODEL = "deepseek-ai/DeepSeek-V4-Flash";

/** Context window used for model IDs that are not in `GMICLOUD_MODELS`. */
export const DEFAULT_GMICLOUD_CONTEXT_WINDOW = 131_072;

export interface GMICloudModelInfo {
  /** Maximum prompt plus completion tokens. */
  contextWindow: number;
  /** Whether the model accepts OpenAI-style `tools`. Defaults to `true`. */
  toolCall?: boolean;
  /** Whether the model honors `response_format`. Defaults to `true`. */
  structuredOutput?: boolean;
}

/**
 * Curated metadata for GMI Cloud chat models. Context windows come from the GMI Cloud
 * `/models` endpoint. Model IDs missing here still work; they get the fallback metadata.
 */
export const GMICLOUD_MODELS = {
  "deepseek-ai/DeepSeek-V4-Flash": { contextWindow: 1_048_575 },
  "deepseek-ai/DeepSeek-V4-Flash-0731": { contextWindow: 1_048_575 },
  "deepseek-ai/DeepSeek-V4.1-Flash": { contextWindow: 1_048_575 },
  "deepseek-ai/DeepSeek-V4-Pro": { contextWindow: 1_048_576 },
  "deepseek-ai/DeepSeek-V4-Pro-0813": { contextWindow: 1_048_575 },
  "deepseek-ai/DeepSeek-V3.2": { contextWindow: 163_840 },
  "deepseek-ai/DeepSeek-V3-0324": { contextWindow: 128_000 },
  "Qwen/Qwen4-Max": { contextWindow: 1_000_000 },
  "Qwen/Qwen3.8-Max": { contextWindow: 262_144 },
  "Qwen/Qwen3.8-Flash": { contextWindow: 1_048_575 },
  "Qwen/Qwen3.8-27B": { contextWindow: 1_000_000 },
  "Qwen/Qwen3.7-Max": { contextWindow: 262_144 },
  "Qwen/Qwen3.6-Plus": { contextWindow: 262_144 },
  "Qwen/Qwen3.6-35B-A3B": { contextWindow: 262_144 },
  "Qwen/Qwen3.5-397B-A17B": { contextWindow: 262_144 },
  "Qwen/Qwen3.5-122B-A10B": { contextWindow: 262_144 },
  "Qwen/Qwen3.5-35B-A3B": { contextWindow: 262_144 },
  "Qwen/Qwen3.5-27B": { contextWindow: 262_144 },
  "zai-org/GLM-5.4": { contextWindow: 1_048_576 },
  "zai-org/GLM-5.3": { contextWindow: 1_048_576 },
  "zai-org/GLM-5.3-Flash": { contextWindow: 1_048_576 },
  "zai-org/GLM-5.2-FP8": { contextWindow: 1_048_576 },
  "zai-org/GLM-5.1-FP8": { contextWindow: 202_752 },
  "zai-org/GLM-5-FP8": { contextWindow: 202_752 },
  "zai-org/GLM-4.7-FP8": { contextWindow: 202_752 },
  "MiniMaxAI/MiniMax-M4": { contextWindow: 1_048_576 },
  "MiniMaxAI/MiniMax-M3.1-Flash": { contextWindow: 1_048_576 },
  "MiniMaxAI/MiniMax-M3": { contextWindow: 1_048_576 },
  "MiniMaxAI/MiniMax-M2.7": { contextWindow: 196_608 },
  "MiniMaxAI/MiniMax-M2.5": { contextWindow: 196_608 },
  "moonshotai/kimi-k3": { contextWindow: 1_048_576 },
  "moonshotai/kimi-k3.1-pro": { contextWindow: 1_048_576 },
  "google/gemini-3.8-flash": { contextWindow: 1_048_576 },
  "google/gemini-3.7-flash": { contextWindow: 1_048_576 },
  "google/gemini-3.5-flash": { contextWindow: 1_048_576 },
  "google/gemini-3.5-flash-lite": { contextWindow: 1_048_576 },
  "google/gemini-3.1-pro-preview": { contextWindow: 1_048_576 },
  "google/gemma-4-26b-a4b-it": { contextWindow: 256_000 },
  "openai/gpt-5.5": { contextWindow: 1_050_000 },
  "openai/gpt-6-sol": { contextWindow: 1_050_000 },
  "xai/grok4.7": { contextWindow: 500_000 },
  "XiaomiMiMo/MiMo-V2.6-Pro": { contextWindow: 1_050_000 },
  "XiaomiMiMo/MiMo-V2.6-Flash": { contextWindow: 1_050_000 },
  "stepfun-ai/Step-3.7-Flash": { contextWindow: 256_000 },
  "tencent/hy4": { contextWindow: 1_000_000 },
  "tencent/Hy3": { contextWindow: 262_144 },
  "nvidia/nemotron-3-ultra-550b-a55b": { contextWindow: 262_144 },
} as const satisfies Record<string, GMICloudModelInfo>;

export type GMICloudKnownModel = keyof typeof GMICLOUD_MODELS;

const LOWERCASE_INDEX = new Map<string, GMICloudModelInfo>(
  Object.entries(GMICLOUD_MODELS).map(([id, info]) => [id.toLowerCase(), info]),
);

/** Returns curated metadata for a model ID (case-insensitive), or the fallback for unknown IDs. */
export function getModelInfo(model: string): Required<GMICloudModelInfo> & { known: boolean } {
  const info = LOWERCASE_INDEX.get(model.trim().toLowerCase());
  return {
    contextWindow: info?.contextWindow ?? DEFAULT_GMICLOUD_CONTEXT_WINDOW,
    toolCall: info?.toolCall ?? true,
    structuredOutput: info?.structuredOutput ?? true,
    known: info !== undefined,
  };
}

/** A chat model returned by the live GMI Cloud catalog. */
export interface GMICloudModel {
  id: string;
  /** Display name, when the API provides one. */
  name?: string;
  /** Context window in tokens, when the API provides one. */
  contextLength?: number;
  ownedBy?: string;
  /** The untouched catalog entry. */
  raw: Record<string, unknown>;
}

export interface ListModelsOptions extends GMICloudClientOptions {
  signal?: AbortSignal;
}

/** Lists the chat models available to your API key, straight from the GMI Cloud API. */
export async function listModels(options: ListModelsOptions = {}): Promise<GMICloudModel[]> {
  const { signal, ...clientOptions } = options;
  const client = createGMICloudClient(clientOptions);
  const requestOptions: RequestOptions | undefined = signal ? { signal } : undefined;
  let list: Awaited<ReturnType<typeof client.models.list>>;
  try {
    list = await client.models.list(requestOptions);
  } catch (error) {
    throw sanitizeError(error, connectionSecrets(clientOptions));
  }
  return list.data.map((entry) => {
    const model: GMICloudModel = { id: entry.id, raw: entry };
    if (typeof entry.name === "string") model.name = entry.name;
    if (typeof entry.context_length === "number") model.contextLength = entry.context_length;
    if (typeof entry.owned_by === "string") model.ownedBy = entry.owned_by;
    return model;
  });
}
