import type { JSONValue } from "@llamaindex/core/global";
import { FunctionTool } from "@llamaindex/core/tools";
import {
  GmiAbortError,
  GmiApiError,
  GmiAuthError,
  GmiConfigError,
  GmiConnectionError,
  GmiError,
  GmiJobFailedError,
  GmiRateLimitError,
  GmiStreamError,
  GmiTimeoutError,
  type GmiClient,
  type MediaGenerationResult,
  type WaitOptions,
} from "gmicloud-sdk";
import { z } from "zod";
import { lazyClient, type GMICloudClientOptions } from "./client.js";
import { connectionSecrets, sanitizeText } from "./sanitize.js";
import { zodSchemaToJsonSchema } from "./schema.js";

export const DEFAULT_GMICLOUD_IMAGE_MODEL = "gemini-3.1-flash-image";
export const DEFAULT_GMICLOUD_VIDEO_MODEL = "seedance-2-0-260128";
export const DEFAULT_GMICLOUD_TTS_MODEL = "inworld-tts-2";
export const DEFAULT_GMICLOUD_VOICE = "Dennis";

/** Options shared by every media tool creator. */
export interface GMICloudMediaToolOptions extends GMICloudClientOptions {
  /** Media model ID used for every call. */
  model?: string;
  /** Tool name shown to the model. */
  name?: string;
  /** Tool description shown to the model. */
  description?: string;
  /** Maximum time to wait for the job to finish, in milliseconds. Must be a finite number > 0. */
  pollTimeoutMs?: number;
  /** Delay before the first status check, in milliseconds. Must be a finite number > 0. */
  pollIntervalMs?: number;
  /**
   * Extra payload fields sent with every request. Arguments from the model take precedence.
   * Known fields are validated together with the model's arguments; unknown fields pass through.
   */
  defaultPayload?: Record<string, unknown>;
  /**
   * Restricts URL arguments (reference images, first frames) to these hosts. `"example.com"`
   * matches that host only; `"*.example.com"` matches its subdomains.
   */
  allowedHosts?: string[];
}

export interface GMICloudTtsToolOptions extends GMICloudMediaToolOptions {
  /** Voice used when the model does not pass `voice_id`. Defaults to `"Dennis"`. */
  voice?: string;
}

type PerToolOptions<T> = Omit<T, keyof GMICloudClientOptions>;

export interface GMICloudMediaToolsOptions extends GMICloudClientOptions {
  /** Applied to every tool unless a per-tool `allowedHosts` is set. */
  allowedHosts?: string[];
  image?: PerToolOptions<GMICloudMediaToolOptions>;
  video?: PerToolOptions<GMICloudMediaToolOptions>;
  tts?: PerToolOptions<GMICloudTtsToolOptions>;
}

/** JSON returned by every media tool. */
export interface GMICloudMediaToolResult {
  [key: string]: JSONValue;
  model: string;
  requestId: string;
  status: string;
  /** First generated file URL, or an empty string if the job returned none. */
  url: string;
  /** Every generated file URL. */
  urls: string[];
}

/** Coarse, model-safe reason a media tool failed. */
export type GMICloudToolErrorCategory =
  | "invalid_input"
  | "invalid_config"
  | "auth"
  | "rate_limited"
  | "api_error"
  | "job_failed"
  | "timeout"
  | "aborted"
  | "connection"
  | "invalid_response"
  | "unknown";

export interface GMICloudToolErrorDetails {
  category: GMICloudToolErrorCategory;
  /** HTTP status of a failed API call. */
  status?: number;
  /** Final status of a failed media job (`failed`, `cancelled`). */
  jobStatus?: string;
  /** GMI request or job id, when known. */
  requestId?: string;
  /** Provider error code, when it is a short identifier. */
  code?: string;
}

/**
 * Error thrown by the media tools. Its message is built from an allowlist (tool name, category,
 * HTTP status, request id, error code) plus, only when the tool created its own client, the
 * sanitized upstream reason. It never contains API keys, bearer tokens, or signed URL parameters.
 */
export class GMICloudToolError extends Error {
  override name = "GMICloudToolError";
  readonly tool: string;
  readonly category: GMICloudToolErrorCategory;
  readonly status: number | undefined;
  readonly jobStatus: string | undefined;
  readonly requestId: string | undefined;
  readonly code: string | undefined;

  constructor(tool: string, message: string, details: GMICloudToolErrorDetails = { category: "unknown" }) {
    super(message);
    this.tool = tool;
    this.category = details.category;
    this.status = details.status;
    this.jobStatus = details.jobStatus;
    this.requestId = details.requestId;
    this.code = details.code;
  }
}

// IANA IPv4 special-purpose and non-public ranges. 240.0.0.0/4 includes 255.255.255.255.
const BLOCKED_IPV4: [number, number][] = (
  [
    ["0.0.0.0", 8],
    ["10.0.0.0", 8],
    ["100.64.0.0", 10],
    ["127.0.0.0", 8],
    ["169.254.0.0", 16],
    ["172.16.0.0", 12],
    ["192.0.0.0", 24],
    ["192.0.2.0", 24],
    ["192.88.99.0", 24],
    ["192.168.0.0", 16],
    ["198.18.0.0", 15],
    ["198.51.100.0", 24],
    ["203.0.113.0", 24],
    ["224.0.0.0", 4],
    ["240.0.0.0", 4],
  ] as const
).map(([address, bits]) => [ipv4ToNumber(address)!, bits]);

function ipv4ToNumber(host: string): number | undefined {
  const parts = host.split(".");
  if (parts.length !== 4) return undefined;
  let value = 0;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return undefined;
    const octet = Number(part);
    if (octet > 255) return undefined;
    value = value * 256 + octet;
  }
  return value;
}

function inIPv4Range(address: number, [base, bits]: [number, number]): boolean {
  const size = 2 ** (32 - bits);
  return Math.floor(address / size) === Math.floor(base / size);
}

function isPublicIPv4(host: string): boolean | undefined {
  const address = ipv4ToNumber(host);
  if (address === undefined) return undefined;
  return !BLOCKED_IPV4.some((range) => inIPv4Range(address, range));
}

function ipv6ToBigInt(host: string): bigint | undefined {
  let text = host;
  // Embedded IPv4 in the last 32 bits (::ffff:1.2.3.4).
  const v4 = /(\d{1,3}(?:\.\d{1,3}){3})$/.exec(text)?.[1];
  if (v4) {
    const number = ipv4ToNumber(v4);
    if (number === undefined) return undefined;
    text = `${text.slice(0, -v4.length)}${(number >>> 16).toString(16)}:${(number & 0xffff).toString(16)}`;
  }
  const halves = text.split("::");
  if (halves.length > 2) return undefined;
  const head = halves[0] ? halves[0].split(":") : [];
  const tail = halves.length === 2 && halves[1] ? halves[1].split(":") : [];
  const missing = 8 - head.length - tail.length;
  if (halves.length === 1 ? missing !== 0 : missing < 1) return undefined;
  const groups = [...head, ...Array<string>(halves.length === 2 ? missing : 0).fill("0"), ...tail];
  let value = 0n;
  for (const group of groups) {
    if (!/^[0-9a-f]{1,4}$/i.test(group)) return undefined;
    value = (value << 16n) | BigInt(parseInt(group, 16));
  }
  return value;
}

function ipv6Range(prefix: string, bits: number): [bigint, number] {
  return [ipv6ToBigInt(prefix)!, bits];
}

// Non-public ranges inside 2000::/3 (the only block with global unicast addresses).
const BLOCKED_IPV6: [bigint, number][] = [
  ipv6Range("2001::", 23), // IETF protocol assignments, including Teredo (2001::/32)
  ipv6Range("2001:db8::", 32), // documentation
  ipv6Range("2002::", 16), // 6to4
  ipv6Range("3fff::", 20), // documentation
];

function inIPv6Range(address: bigint, [base, bits]: [bigint, number]): boolean {
  const shift = BigInt(128 - bits);
  return address >> shift === base >> shift;
}

function isPublicIPv6(host: string): boolean {
  const address = ipv6ToBigInt(host);
  if (address === undefined) return false;
  // Everything outside 2000::/3 is special-purpose: ::, ::1, ::ffff:0:0/96, 64:ff9b::/96,
  // 100::/64, fc00::/7, fe80::/10, ff00::/8, and the rest.
  if (!inIPv6Range(address, [0x2000n << 112n, 3])) return false;
  return !BLOCKED_IPV6.some((range) => inIPv6Range(address, range));
}

const BLOCKED_SUFFIXES = [".localhost", ".local", ".internal", ".localdomain", ".home.arpa", ".arpa", ".test", ".invalid"];

function normalizeHost(host: string): string {
  return host.toLowerCase().replace(/^\[|\]$/g, "").replace(/\.+$/, "");
}

function hostAllowed(host: string, allowedHosts: readonly string[]): boolean {
  return allowedHosts.some((entry) => {
    const rule = normalizeHost(entry.trim());
    if (!rule) return false;
    if (rule.startsWith("*.")) {
      const suffix = rule.slice(1);
      return host.endsWith(suffix) && host.length > suffix.length;
    }
    return host === rule;
  });
}

export interface PublicUrlOptions {
  /** When set, the URL host must also match one of these entries (`"example.com"` or `"*.example.com"`). */
  allowedHosts?: readonly string[] | undefined;
}

/**
 * Accepts only public `http(s)` URLs. Checks are syntactic (no DNS lookup): local hostnames,
 * single-label hosts, IANA special-purpose IPv4 / IPv6 ranges, and URLs with credentials are
 * rejected. Pass `allowedHosts` to also restrict the host.
 */
export function isPublicHttpUrl(value: string, options: PublicUrlOptions = {}): boolean {
  if (typeof value !== "string") return false;
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return false;
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return false;
  if (url.username || url.password) return false;
  const bracketed = url.hostname.startsWith("[");
  const host = normalizeHost(url.hostname);
  if (!host) return false;
  if (bracketed || host.includes(":")) {
    if (!isPublicIPv6(host)) return false;
  } else {
    const ipv4 = isPublicIPv4(host);
    if (ipv4 === false) return false;
    if (ipv4 === undefined) {
      if (/^[\d.]+$/.test(host) || /^0x[0-9a-f.x]+$/i.test(host)) return false;
      if (host === "localhost" || !host.includes(".")) return false;
      if (BLOCKED_SUFFIXES.some((suffix) => host.endsWith(suffix))) return false;
    }
  }
  if (options.allowedHosts && !hostAllowed(host, options.allowedHosts)) return false;
  return true;
}

const PUBLIC_URL_MESSAGE = "Must be a public http(s) URL.";

const publicUrl = z
  .string()
  .trim()
  .max(2048)
  .refine((value) => isPublicHttpUrl(value), { message: PUBLIC_URL_MESSAGE });

export const imageToolSchema = z.object({
  prompt: z.string().trim().min(1).max(4000).describe("Detailed description of the image to generate or the edit to apply."),
  aspect_ratio: z
    .string()
    .regex(/^\d{1,2}:\d{1,2}$/, 'Use a ratio such as "1:1" or "16:9".')
    .optional()
    .describe('Aspect ratio, for example "1:1", "16:9", "9:16", "4:3", or "3:2".'),
  image_size: z.enum(["512", "1K", "2K", "4K"]).optional().describe("Output resolution."),
  image_output_format: z.enum(["png", "jpeg"]).optional().describe("Output file format."),
  image: z.array(publicUrl).max(8).optional().describe("Optional public URLs of reference images to edit or combine."),
});

export const videoToolSchema = z.object({
  prompt: z.string().trim().min(1).max(4000).describe("Detailed description of the scene, motion, and style."),
  duration: z.number().int().min(1).max(60).optional().describe("Clip length in seconds."),
  resolution: z.string().regex(/^\d{3,4}p$/, 'Use a value such as "720p".').optional().describe('Resolution, for example "480p", "720p", or "1080p".'),
  ratio: z
    .string()
    .regex(/^\d{1,2}:\d{1,2}$/, 'Use a ratio such as "16:9".')
    .optional()
    .describe('Aspect ratio, for example "16:9", "9:16", or "1:1".'),
  first_frame: publicUrl.optional().describe("Optional public URL of an image to use as the first frame."),
  generate_audio: z.boolean().optional().describe("Whether to generate a soundtrack."),
});

export const ttsToolSchema = z.object({
  text: z.string().trim().min(1).max(5000).describe("The text to speak."),
  voice_id: z.string().trim().min(1).max(100).optional().describe('Voice name, for example "Dennis".'),
  audio_encoding: z.enum(["MP3", "WAV", "OGG_OPUS", "FLAC"]).optional().describe("Audio file encoding."),
  speaking_rate: z.number().min(0.5).max(2).optional().describe("Speaking speed, where 1 is normal."),
});

export type GMICloudImageToolInput = z.input<typeof imageToolSchema>;
export type GMICloudVideoToolInput = z.input<typeof videoToolSchema>;
export type GMICloudTtsToolInput = z.input<typeof ttsToolSchema>;

export type GMICloudMediaTool<Input> = FunctionTool<Input, Promise<GMICloudMediaToolResult>>;

function definedEntries(record: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(record).filter(([, value]) => value !== undefined));
}

function validatePositiveDuration(name: string, key: string, value: unknown): void {
  if (value === undefined) return;
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new GMICloudToolError(name, `Invalid ${name} configuration: \`${key}\` must be a finite number greater than 0.`, {
      category: "invalid_config",
    });
  }
}

function validateToolOptions(name: string, options: GMICloudMediaToolOptions): void {
  validatePositiveDuration(name, "pollTimeoutMs", options.pollTimeoutMs);
  validatePositiveDuration(name, "pollIntervalMs", options.pollIntervalMs);
  if (options.defaultPayload !== undefined && (typeof options.defaultPayload !== "object" || options.defaultPayload === null || Array.isArray(options.defaultPayload))) {
    throw new GMICloudToolError(name, `Invalid ${name} configuration: \`defaultPayload\` must be an object.`, {
      category: "invalid_config",
    });
  }
  if (options.allowedHosts !== undefined && (!Array.isArray(options.allowedHosts) || options.allowedHosts.some((host) => typeof host !== "string"))) {
    throw new GMICloudToolError(name, `Invalid ${name} configuration: \`allowedHosts\` must be an array of host names.`, {
      category: "invalid_config",
    });
  }
}

function waitOptions(options: GMICloudMediaToolOptions, defaultTimeoutMs: number): WaitOptions {
  const wait: WaitOptions = { timeoutMs: options.pollTimeoutMs ?? defaultTimeoutMs };
  if (options.pollIntervalMs !== undefined) wait.pollIntervalMs = options.pollIntervalMs;
  return wait;
}

function toResult(model: string, result: MediaGenerationResult): GMICloudMediaToolResult {
  return {
    model,
    requestId: String(result.requestId ?? ""),
    status: String(result.status ?? ""),
    url: result.url ?? "",
    urls: [...result.urls],
  };
}

const SAFE_ERROR_CODE = /^(?:\d{3,5}|[a-z]{2,20}(?:_[a-z]{1,20}){0,5}|[A-Z]{2,20}(?:_[A-Z]{1,20}){0,5})$/;
const SECRET_CODE_PREFIX = /^(?:sk|pk|fk|gmi|ghp|gho|ghu|ghs|ghr|xox[a-z]|akia|asia)_/i;
const SAFE_REQUEST_ID = /^(?:req[-_][A-Za-z0-9._-]{1,64}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{16,64})$/i;
const SAFE_JOB_STATUS = /^[a-z]{2,24}(?:_[a-z]{1,24}){0,3}$/;

function safeErrorCode(value: unknown, secrets: string[]): string | undefined {
  if (typeof value === "number" && Number.isFinite(value)) {
    const s = String(Math.trunc(value));
    return /^\d{3,5}$/.test(s) ? s : undefined;
  }
  if (typeof value !== "string") return undefined;
  if (!SAFE_ERROR_CODE.test(value) || SECRET_CODE_PREFIX.test(value)) return undefined;
  return sanitizeText(value, secrets) === value ? value : undefined;
}

function safeRequestId(value: unknown, secrets: string[]): string | undefined {
  if (typeof value !== "string" || !SAFE_REQUEST_ID.test(value)) return undefined;
  return sanitizeText(value, secrets) === value ? value : undefined;
}

function safeJobStatus(value: unknown, secrets: string[]): string | undefined {
  if (typeof value !== "string" || !SAFE_JOB_STATUS.test(value)) return undefined;
  return sanitizeText(value, secrets) === value ? value : undefined;
}

function upstreamDetail(error: Error, prefix: RegExp, secrets: string[]): string {
  const text = sanitizeText(error.message.replace(prefix, ""), secrets).trim();
  return text.length > 300 ? `${text.slice(0, 300)}...` : text;
}

/**
 * Maps any failure to an allowlisted message. Upstream reason text is only appended when
 * `includeUpstream` is true (the tool built its own client, so every configured key is known
 * to the sanitizer).
 */
function describeFailure(
  name: string,
  error: unknown,
  includeUpstream: boolean,
  secrets: string[],
): GMICloudToolError {
  const parts: string[] = [];
  let details: GMICloudToolErrorDetails = { category: "unknown" };
  let detail = "";
  if (error instanceof GmiJobFailedError) {
    const requestId = safeRequestId(error.requestId, secrets);
    const jobStatus = safeJobStatus(error.status, secrets);
    details = { category: "job_failed", ...(requestId ? { requestId } : {}), ...(jobStatus ? { jobStatus } : {}) };
    parts.push(`job ended with status "${jobStatus ?? "failed"}"`);
    if (includeUpstream) detail = upstreamDetail(error, /^Media request .*? ended with status "[^"]*":?\s*/s, secrets);
  } else if (error instanceof GmiApiError) {
    const status = typeof error.status === "number" ? error.status : undefined;
    const requestId = safeRequestId(error.requestId, secrets);
    const code = safeErrorCode(error.code, secrets);
    const category: GMICloudToolErrorCategory =
      error instanceof GmiAuthError ? "auth" : error instanceof GmiRateLimitError ? "rate_limited" : "api_error";
    details = { category, ...(status !== undefined ? { status } : {}), ...(requestId ? { requestId } : {}), ...(code ? { code } : {}) };
    const label = category === "auth" ? "authentication failed" : category === "rate_limited" ? "rate limited" : "GMI API error";
    parts.push(`${label} (HTTP ${status ?? "unknown"})`);
    if (code) parts.push(`code ${code}`);
    if (error instanceof GmiRateLimitError && typeof error.retryAfterMs === "number" && Number.isFinite(error.retryAfterMs)) {
      parts.push(`retry after ${Math.ceil(error.retryAfterMs)} ms`);
    }
    if (includeUpstream) detail = upstreamDetail(error, /^GMI API error \d+:?\s*/, secrets);
  } else if (error instanceof GmiTimeoutError) {
    details = { category: "timeout" };
    parts.push(typeof error.timeoutMs === "number" ? `timed out after ${error.timeoutMs} ms` : "timed out");
  } else if (error instanceof GmiAbortError) {
    details = { category: "aborted" };
    parts.push("aborted");
  } else if (error instanceof GmiConnectionError) {
    details = { category: "connection" };
    parts.push("could not connect to GMI Cloud");
  } else if (error instanceof GmiStreamError) {
    details = { category: "invalid_response" };
    parts.push("received an invalid response from GMI Cloud");
  } else if (error instanceof GmiConfigError) {
    // Raised locally by the SDK (missing key, bad option), never upstream text.
    details = { category: "invalid_config" };
    parts.push("configuration error");
    detail = upstreamDetail(error, /^/, secrets);
  } else if (error instanceof GmiError) {
    details = { category: "invalid_response" };
    parts.push("unexpected response from GMI Cloud");
  } else {
    parts.push("unexpected error");
    if (includeUpstream && error instanceof Error) detail = upstreamDetail(error, /^/, secrets);
  }
  if (details.requestId) parts.push(`request ${details.requestId}`);
  const message = `${name} failed: ${parts.join(", ")}${detail ? `. ${detail}` : "."}`;
  return new GMICloudToolError(name, message, details);
}

interface MediaToolSpec<Schema extends z.ZodObject> {
  name: string;
  description: string;
  schema: Schema;
  /** Keys of the schema that hold URLs (strings or string arrays) subject to `allowedHosts`. */
  urlKeys: string[];
  defaultTimeoutMs: number;
  run: (
    client: GmiClient,
    payload: Record<string, unknown>,
    wait: WaitOptions,
  ) => Promise<MediaGenerationResult>;
}

interface MediaToolContext {
  getClient: () => GmiClient;
  /** Known secrets for redaction. */
  secrets: string[];
  /** `true` when the caller passed a preconfigured client (its key is invisible to the sanitizer). */
  externalClient: boolean;
}

function buildMediaTool<Schema extends z.ZodObject>(
  context: MediaToolContext,
  options: GMICloudMediaToolOptions,
  model: string,
  spec: MediaToolSpec<Schema>,
  basePayload: Record<string, unknown> = {},
): GMICloudMediaTool<z.input<Schema>> {
  const name = options.name ?? spec.name;
  validateToolOptions(name, options);
  const allowedHosts = options.allowedHosts;
  // Known fields of the merged payload are re-validated; unknown provider fields pass through.
  const mergedSchema = spec.schema.loose();

  const invalid = (message: string) =>
    new GMICloudToolError(name, `Invalid input for ${name}: ${message}`, { category: "invalid_input" });

  const execute = async (input: z.input<Schema>): Promise<GMICloudMediaToolResult> => {
    validateToolOptions(name, options);
    const parsed = spec.schema.safeParse(input);
    if (!parsed.success) throw invalid(z.prettifyError(parsed.error));
    const merged = {
      ...basePayload,
      ...options.defaultPayload,
      ...definedEntries(parsed.data as Record<string, unknown>),
    };
    delete merged.model;
    const checked = mergedSchema.safeParse(merged);
    if (!checked.success) throw invalid(z.prettifyError(checked.error));
    const payload: Record<string, unknown> = { ...merged, ...definedEntries(checked.data as Record<string, unknown>), model };
    if (allowedHosts) {
      for (const key of spec.urlKeys) {
        const value = payload[key];
        const urls = Array.isArray(value) ? value : value === undefined ? [] : [value];
        for (const url of urls) {
          if (typeof url !== "string" || !isPublicHttpUrl(url, { allowedHosts })) {
            throw invalid(`\`${key}\` must use one of the allowed hosts.`);
          }
        }
      }
    }
    try {
      const result = await spec.run(context.getClient(), payload, waitOptions(options, spec.defaultTimeoutMs));
      return toResult(model, result);
    } catch (error) {
      throw describeFailure(name, error, !context.externalClient, context.secrets);
    }
  };
  return FunctionTool.from<z.input<Schema>>(execute, {
    name,
    description: options.description ?? spec.description,
    parameters: zodSchemaToJsonSchema(spec.schema) as never,
  }) as unknown as GMICloudMediaTool<z.input<Schema>>;
}

function imageTool(context: MediaToolContext, options: GMICloudMediaToolOptions) {
  return buildMediaTool(context, options, options.model ?? DEFAULT_GMICLOUD_IMAGE_MODEL, {
    name: "gmicloud_generate_image",
    description:
      "Generate or edit an image with GMI Cloud. Returns JSON with requestId, status, url, and urls of the image.",
    schema: imageToolSchema,
    urlKeys: ["image"],
    defaultTimeoutMs: 300_000,
    run: (client, payload, wait) => client.image.generate(payload as { model: string }, wait),
  });
}

function videoTool(context: MediaToolContext, options: GMICloudMediaToolOptions) {
  return buildMediaTool(context, options, options.model ?? DEFAULT_GMICLOUD_VIDEO_MODEL, {
    name: "gmicloud_generate_video",
    description:
      "Generate a short video with GMI Cloud. This can take several minutes. Returns JSON with requestId, status, url, and urls of the video.",
    schema: videoToolSchema,
    urlKeys: ["first_frame"],
    defaultTimeoutMs: 900_000,
    run: (client, payload, wait) => client.video.generate(payload as { model: string }, wait),
  });
}

function ttsTool(context: MediaToolContext, options: GMICloudTtsToolOptions) {
  return buildMediaTool(
    context,
    options,
    options.model ?? DEFAULT_GMICLOUD_TTS_MODEL,
    {
      name: "gmicloud_text_to_speech",
      description:
        "Convert text to natural speech with GMI Cloud. Returns JSON with requestId, status, url, and urls of the audio file.",
      schema: ttsToolSchema,
      urlKeys: [],
      defaultTimeoutMs: 120_000,
      run: (client, payload, wait) => client.audio.speak(payload as { model: string }, wait),
    },
    { voice_id: options.voice ?? DEFAULT_GMICLOUD_VOICE },
  );
}

function toolContext(options: GMICloudClientOptions): MediaToolContext {
  return {
    getClient: lazyClient(options),
    secrets: connectionSecrets(options),
    externalClient: options.client !== undefined,
  };
}

/** `gmicloud_generate_image`: text-to-image and image editing through the GMI Cloud Request Queue. */
export function createGMICloudImageTool(options: GMICloudMediaToolOptions = {}): GMICloudMediaTool<GMICloudImageToolInput> {
  return imageTool(toolContext(options), options);
}

/** `gmicloud_generate_video`: text-to-video and image-to-video through the GMI Cloud Request Queue. */
export function createGMICloudVideoTool(options: GMICloudMediaToolOptions = {}): GMICloudMediaTool<GMICloudVideoToolInput> {
  return videoTool(toolContext(options), options);
}

/** `gmicloud_text_to_speech`: text-to-speech through the GMI Cloud Request Queue. */
export function createGMICloudTtsTool(options: GMICloudTtsToolOptions = {}): GMICloudMediaTool<GMICloudTtsToolInput> {
  return ttsTool(toolContext(options), options);
}

/**
 * Returns `[imageTool, videoTool, ttsTool]` sharing one client. Pass the array to an
 * agent or to `llm.exec({ tools })`.
 */
export function createGMICloudMediaTools(
  options: GMICloudMediaToolsOptions = {},
): [
  GMICloudMediaTool<GMICloudImageToolInput>,
  GMICloudMediaTool<GMICloudVideoToolInput>,
  GMICloudMediaTool<GMICloudTtsToolInput>,
] {
  const { image, video, tts, allowedHosts, ...connection } = options;
  const context = toolContext(connection);
  const shared = allowedHosts ? { allowedHosts } : {};
  return [
    imageTool(context, { ...shared, ...image }),
    videoTool(context, { ...shared, ...video }),
    ttsTool(context, { ...shared, ...tts }),
  ];
}
