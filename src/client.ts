import { GmiClient, type FetchLike, type GmiClientOptions } from "gmicloud-sdk";

/** Connection settings shared by `GMICloudLLM`, `listModels()`, and the media tools. */
export interface GMICloudClientOptions {
  /** Defaults to the `GMI_API_KEY` environment variable (then `GMICLOUD_API_KEY`). */
  apiKey?: string;
  /** Inference API base URL. Defaults to `https://api.gmi-serving.com/v1`. */
  baseURL?: string;
  /** Request Queue (media) API base URL. */
  mediaBaseURL?: string;
  /** Sent as `X-Organization-ID`. Defaults to the `GMI_ORG_ID` environment variable. */
  organizationId?: string;
  /** Per-attempt HTTP timeout in milliseconds. */
  timeoutMs?: number;
  /** Retries for transient HTTP failures (408, 429, 5xx, network errors). */
  maxRetries?: number;
  /** Custom `fetch` implementation. */
  fetch?: FetchLike;
  /** Headers added to every GMI Cloud request. */
  defaultHeaders?: Record<string, string>;
  /** Preconfigured client. When set, the connection options above are ignored. */
  client?: GmiClient;
}

/** Builds a `GmiClient` from LlamaIndex-style options (`baseURL` instead of `baseUrl`). */
export function createGMICloudClient(options: GMICloudClientOptions = {}): GmiClient {
  if (options.client) return options.client;
  const clientOptions: GmiClientOptions = {};
  if (options.apiKey !== undefined) clientOptions.apiKey = options.apiKey;
  if (options.baseURL !== undefined) clientOptions.baseUrl = options.baseURL;
  if (options.mediaBaseURL !== undefined) clientOptions.mediaBaseUrl = options.mediaBaseURL;
  if (options.organizationId !== undefined) clientOptions.organizationId = options.organizationId;
  if (options.timeoutMs !== undefined) clientOptions.timeoutMs = options.timeoutMs;
  if (options.maxRetries !== undefined) clientOptions.maxRetries = options.maxRetries;
  if (options.fetch !== undefined) clientOptions.fetch = options.fetch;
  if (options.defaultHeaders !== undefined) clientOptions.defaultHeaders = options.defaultHeaders;
  return new GmiClient(clientOptions);
}

/** Returns a getter that creates the client on first use, so a missing key only fails when a request is made. */
export function lazyClient(options: GMICloudClientOptions): () => GmiClient {
  let client = options.client;
  return () => {
    client ??= createGMICloudClient(options);
    return client;
  };
}
