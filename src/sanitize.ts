/**
 * Central redaction for anything that can reach a model, a log, or an error message:
 * configured API keys, bearer tokens, common secret formats, and signed URL query strings.
 */

const SECRET_ENV_KEYS = ["GMI_API_KEY", "GMICLOUD_API_KEY"] as const;

/** Shortest configured secret that is redacted verbatim. Shorter values would match ordinary words. */
const MIN_SECRET_LENGTH = 4;

const REDACTED = "[redacted]";

function readEnv(name: string): string | undefined {
  const value = typeof process !== "undefined" ? process.env?.[name] : undefined;
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Header names whose values are treated as secrets. */
const SECRET_HEADER = /auth|key|token|secret|cookie|session|signature|password|credential/i;

/** Returns the values of credential-like headers (`Authorization`, `X-API-Key`, ...). */
export function secretHeaderValues(headers: Record<string, unknown> | undefined): string[] {
  if (!headers || typeof headers !== "object") return [];
  const values: string[] = [];
  for (const [name, value] of Object.entries(headers)) {
    if (typeof value !== "string" || !SECRET_HEADER.test(name)) continue;
    values.push(value);
    // "Bearer <token>" also leaks as the bare token.
    const token = /^\s*(?:bearer|basic|token)\s+(.+)$/i.exec(value)?.[1];
    if (token) values.push(token);
  }
  return values;
}

/** Normalizes candidate secrets: trims whitespace, drops short or empty values, longest first. */
function normalizeSecrets(secrets: Iterable<string | undefined | null>): string[] {
  const unique = new Set<string>();
  for (const secret of secrets) {
    if (typeof secret !== "string") continue;
    const trimmed = secret.trim();
    if (trimmed.length >= MIN_SECRET_LENGTH) unique.add(trimmed);
  }
  for (const name of SECRET_ENV_KEYS) {
    const value = readEnv(name);
    if (value && value.length >= MIN_SECRET_LENGTH) unique.add(value);
  }
  return [...unique].sort((a, b) => b.length - a.length);
}

const SECRET_PATTERNS: [RegExp, string][] = [
  // Authorization: Bearer abc / "authorization": "Basic xyz"
  [/(\bauthorization["']?\s*[:=]\s*["']?)(?:(?:bearer|basic|token)\s+)?[^\s"',;}]+/gi, `$1${REDACTED}`],
  [/(\b(?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]+/gi, `$1${REDACTED}`],
  // api_key=..., "token": "...", x-api-key: ...
  [
    /(\b(?:x-api-key|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|id[_-]?token|client[_-]?secret|secret|password|token)["']?\s*[:=]\s*["']?)[^\s"'&,;}]+/gi,
    `$1${REDACTED}`,
  ],
  // Signed URL parameters that appear outside a URL.
  [/(\b(?:X-(?:Goog|Amz)-[A-Za-z-]+|Signature|sig|Key-Pair-Id|Policy)=)[^\s"'&]+/g, `$1${REDACTED}`],
  // JWTs.
  [/\beyJ[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]+){0,2}/g, REDACTED],
  // Provider key formats.
  [/\bsk-[A-Za-z0-9_-]{6,}/g, REDACTED],
  [/\bgmi_[A-Za-z0-9_-]{6,}/gi, REDACTED],
];

/** Drops the query string and fragment of every http(s) URL (pre-signed URL signatures live there). */
function stripUrlQueries(text: string): string {
  return text.replace(/(https?:\/\/[^\s"'<>?#]+)[?#][^\s"'<>]*/gi, "$1");
}

/**
 * Removes secrets from text before it reaches a model, a log, or an error message.
 *
 * - `secrets` (plus `GMI_API_KEY` / `GMICLOUD_API_KEY` from the environment) are replaced verbatim,
 * - bearer tokens, `Authorization` values, `api_key=` / `token=` pairs, JWTs, and `sk-` / `gmi_` keys are masked,
 * - URL query strings and fragments are dropped.
 */
export function sanitizeText(text: string, secrets: Iterable<string | undefined | null> = []): string {
  let result = String(text);
  for (const secret of normalizeSecrets(secrets)) {
    result = result.replace(new RegExp(escapeRegExp(secret), "g"), REDACTED);
  }
  result = stripUrlQueries(result);
  for (const [pattern, replacement] of SECRET_PATTERNS) result = result.replace(pattern, replacement);
  return result;
}

/** Recursively sanitizes strings inside a JSON-like value (error bodies, for example). */
export function sanitizeValue(value: unknown, secrets: Iterable<string | undefined | null> = [], depth = 0): unknown {
  const list = [...secrets];
  if (typeof value === "string") return sanitizeText(value, list);
  if (depth > 8 || value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) return value.map((item) => sanitizeValue(item, list, depth + 1));
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) return value;
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>).map(([key, item]) => [
      key,
      SECRET_HEADER.test(key) && typeof item === "string" ? REDACTED : sanitizeValue(item, list, depth + 1),
    ]),
  );
}

/**
 * Returns a copy of `error` whose message, stack, body, URL, and cause are sanitized.
 * The copy keeps the original prototype and own properties, so `instanceof GmiAuthError`
 * (and every other SDK error class) still works. Non-error values are returned unchanged.
 */
export function sanitizeError<T>(error: T, secrets: Iterable<string | undefined | null> = [], depth = 0): T {
  if (!(error instanceof Error)) return error;
  const list = [...secrets];
  const copy = Object.create(Object.getPrototypeOf(error)) as Error & Record<PropertyKey, unknown>;
  for (const key of Reflect.ownKeys(error)) {
    const descriptor = Object.getOwnPropertyDescriptor(error, key);
    if (!descriptor) continue;
    if (key === "stack") {
      // V8 can expose `stack` as an accessor bound to the original error, so copy its text instead.
      Object.defineProperty(copy, key, {
        value: sanitizeText(String(error.stack ?? ""), list),
        writable: true,
        configurable: true,
        enumerable: false,
      });
      continue;
    }
    if ("value" in descriptor) {
      const value = descriptor.value as unknown;
      if (key === "headers") {
        descriptor.value = undefined;
      } else if (key === "cause") {
        descriptor.value = depth < 3 ? sanitizeError(value, list, depth + 1) : undefined;
        if (!(descriptor.value instanceof Error)) descriptor.value = sanitizeValue(value, list);
      } else if (typeof value === "string" || (typeof value === "object" && value !== null && !(value instanceof Error))) {
        descriptor.value = sanitizeValue(value, list);
      }
    }
    Object.defineProperty(copy, key, descriptor);
  }
  if (!Object.prototype.hasOwnProperty.call(copy, "message")) {
    Object.defineProperty(copy, "message", {
      value: sanitizeText(error.message, list),
      writable: true,
      configurable: true,
      enumerable: false,
    });
  }
  return copy as T;
}

/** Collects known secrets for a set of connection options. */
export function connectionSecrets(options: {
  apiKey?: string | undefined;
  defaultHeaders?: Record<string, string> | undefined;
}): string[] {
  return [options.apiKey, ...secretHeaderValues(options.defaultHeaders)].filter(
    (value): value is string => typeof value === "string",
  );
}
