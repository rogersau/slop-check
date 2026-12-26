import type { CheckResult, RunStatus } from "../shared/analysis";
import { MAX_BYTES, validateImageBytes } from "../shared/imageInfo";
import {
  REMOTE_CONSENT_POLICY_VERSION,
  remoteProvider,
  TURNSTILE_ACTION,
  TURNSTILE_TOKEN_HEADER,
  type RemoteEvent,
} from "../shared/remote";
import { checkIpRateLimit, extractClientIp, type IpRateLimitDecision } from "./controls/rateLimit";
import {
  isTurnstileRequired,
  verifyTurnstileToken,
  type TurnstileReplayClaim,
  type TurnstileVerification,
} from "./controls/turnstile";
import type { Env } from "./env";
import { errorEnvelope, SECURITY_HEADERS } from "./http";
import {
  anyRemoteProviderAvailable,
  assessProviderActivation,
  dailyQuotaForProvider,
  isSupportedRemoteProvider,
  resolveGoogleProjectId,
} from "./providers/activation";
import { runGoogleVerifyAICheck } from "./providers/google";
import { runOpenAICheck, type FetchLike, type OpenAIErrorCode } from "./providers/openai";

const SCAN_ID_PATTERN = /^[A-Za-z0-9-]{1,64}$/;
const SUPPORTED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const REPLAY_DO_NAME = "turnstile-replay";

export const OVERALL_CHECK_DEADLINE_MS = 45_000;
const MAX_NDJSON_LINE_BYTES = 256 * 1024;
const MAX_NDJSON_RESPONSE_BYTES = 1024 * 1024;

export type QuotaDecision =
  | { ok: true }
  | { ok: false; reason: "quota_unavailable" | "quota_exhausted"; retryAfterSeconds?: number };

export type CheckDependencies = {
  runProviderCheck: (options: {
    apiKey: string;
    bytes: Uint8Array;
    mediaType: string;
    signal: AbortSignal;
    fetchImpl?: FetchLike;
  }) => ReturnType<typeof runOpenAICheck>;
  runGoogleCheck: (options: {
    projectId: string;
    serviceAccountJson?: string;
    accessToken?: string;
    bytes: Uint8Array;
    mediaType: string;
    signal: AbortSignal;
    fetchImpl?: FetchLike;
  }) => ReturnType<typeof runGoogleVerifyAICheck>;
  reserveQuota: (env: Env, providerId: string) => Promise<QuotaDecision>;
  checkRateLimit: (request: Request, env: Env) => Promise<IpRateLimitDecision>;
  verifyTurnstile: (options: {
    request: Request;
    env: Env;
    token: string | null;
    expectedHostname: string;
    remoteIp: string | null;
  }) => Promise<TurnstileVerification>;
  now: () => number;
  overallDeadlineMs: number;
};

function parseAllowedOrigins(raw: string | undefined): Set<string> | null {
  if (typeof raw !== "string" || raw.trim().length === 0) return null;
  const origins = new Set<string>();
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (trimmed.length === 0) continue;
    try {
      const parsed = new URL(trimmed);
      if (parsed.origin === trimmed) origins.add(parsed.origin);
    } catch {
      // Ignore malformed entries; an empty resulting set fails closed.
    }
  }
  return origins;
}

function secondsUntilReset(resetAtIso: string, nowMs: number): number | undefined {
  const target = Date.parse(resetAtIso);
  if (!Number.isFinite(target)) return undefined;
  return Math.max(1, Math.ceil((target - nowMs) / 1000));
}

async function reserveProviderQuota(env: Env, providerId: string): Promise<QuotaDecision> {
  if (!env.QUOTA) return { ok: false, reason: "quota_unavailable" };
  const dailyQuota = dailyQuotaForProvider(env, providerId);
  if (dailyQuota === null) {
    return { ok: false, reason: "quota_unavailable" };
  }
  try {
    const stub = env.QUOTA.get(env.QUOTA.idFromName(providerId));
    const reservation = await stub.reserve(providerId, dailyQuota);
    return reservation.ok
      ? { ok: true }
      : {
          ok: false,
          reason: "quota_exhausted",
          retryAfterSeconds: secondsUntilReset(reservation.resetAt, Date.now()),
        };
  } catch {
    return { ok: false, reason: "quota_unavailable" };
  }
}

async function claimReplayInQuotaDo(
  env: Env,
  replayId: string,
  ttlMs: number,
): Promise<TurnstileReplayClaim> {
  if (!env.QUOTA) return { ok: false, reason: "unavailable" };
  try {
    const stub = env.QUOTA.get(env.QUOTA.idFromName(REPLAY_DO_NAME));
    const claim = await stub.claimReplayId(replayId, ttlMs);
    if (claim.ok) return { ok: true };
    return { ok: false, reason: claim.replayed ? "replayed" : "unavailable" };
  } catch {
    return { ok: false, reason: "unavailable" };
  }
}

async function defaultVerifyTurnstile(options: {
  request: Request;
  env: Env;
  token: string | null;
  expectedHostname: string;
  remoteIp: string | null;
}): Promise<TurnstileVerification> {
  return verifyTurnstileToken({
    token: options.token,
    secretKey: options.env.TURNSTILE_SECRET_KEY ?? "",
    expectedHostname: options.expectedHostname,
    expectedAction: TURNSTILE_ACTION,
    remoteIp: options.remoteIp,
    signal: options.request.signal,
    claimReplayId: (replayId, ttlMs) => claimReplayInQuotaDo(options.env, replayId, ttlMs),
  });
}

type BodyRead =
  | { ok: true; bytes: Uint8Array }
  | { ok: false; reason: "too_large" | "read_failed" };

async function readBoundedBody(request: Request, limit: number): Promise<BodyRead> {
  const declared = request.headers.get("content-length");
  if (declared !== null) {
    const length = Number(declared);
    if (!Number.isInteger(length) || length <= 0) return { ok: false, reason: "read_failed" };
    if (length > limit) return { ok: false, reason: "too_large" };
  }

  const body = request.body;
  if (!body) return { ok: false, reason: "read_failed" };

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > limit) {
        await reader.cancel();
        return { ok: false, reason: "too_large" };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  if (total === 0) return { ok: false, reason: "read_failed" };
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, bytes: merged };
}

function statusForError(code: OpenAIErrorCode): RunStatus {
  return code === "cancelled" ? "cancelled" : "error";
}

function ndjsonResponse(
  requestSignal: AbortSignal,
  overallDeadlineMs: number,
  run: (
    emit: (event: RemoteEvent) => void,
    nextSequence: () => number,
    signal: AbortSignal,
  ) => Promise<void>,
): Response {
  const cancellation = new AbortController();
  const boundedDeadline = Math.min(Math.max(overallDeadlineMs, 1), OVERALL_CHECK_DEADLINE_MS);
  const timeoutSignal = AbortSignal.timeout(boundedDeadline);
  const signal = AbortSignal.any([requestSignal, cancellation.signal, timeoutSignal]);
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      let sequence = 0;
      let totalBytes = 0;
      const nextSequence = () => ++sequence;
      const emit = (event: RemoteEvent): void => {
        const line = encoder.encode(`${JSON.stringify(event)}\n`);
        if (
          line.byteLength > MAX_NDJSON_LINE_BYTES ||
          totalBytes + line.byteLength > MAX_NDJSON_RESPONSE_BYTES
        ) {
          throw new Error("NDJSON response exceeded byte bounds");
        }
        totalBytes += line.byteLength;
        controller.enqueue(line);
      };
      try {
        await run(emit, nextSequence, signal);
      } catch {
        // A cancelled response, exceeded response bound, or unexpected failure
        // leaves the stream without a `complete` event; the client treats that
        // as an incomplete check.
      }
      try {
        controller.close();
      } catch {
        // Already cancelled by the client.
      }
    },
    cancel() {
      cancellation.abort();
    },
  });
  return new Response(stream, {
    headers: { "content-type": "application/x-ndjson; charset=utf-8", ...SECURITY_HEADERS },
  });
}

export async function handleCheck(
  request: Request,
  env: Env,
  overrides: Partial<CheckDependencies> = {},
): Promise<Response> {
  const deps: CheckDependencies = {
    runProviderCheck: runOpenAICheck,
    runGoogleCheck: runGoogleVerifyAICheck,
    reserveQuota: reserveProviderQuota,
    checkRateLimit: checkIpRateLimit,
    verifyTurnstile: defaultVerifyTurnstile,
    now: () => Date.now(),
    overallDeadlineMs: OVERALL_CHECK_DEADLINE_MS,
    ...overrides,
  };

  if (request.method !== "POST") {
    return errorEnvelope("method_not_allowed", "Only POST is supported.", 405);
  }

  const url = new URL(request.url);
  const origin = request.headers.get("Origin");
  const fetchSite = request.headers.get("Sec-Fetch-Site")?.trim().toLowerCase();
  if (origin !== url.origin || fetchSite === "cross-site") {
    return errorEnvelope("forbidden_origin", "Request origin is not allowed.", 403);
  }

  // Throttle repeated POST /api/check requests per IP even when remote checks
  // are disabled, whenever the rate-limit binding and client IP are available.
  const hasCustomRateLimit = overrides.checkRateLimit !== undefined;
  const clientIp = extractClientIp(request, env);
  let rateLimitResult: IpRateLimitDecision | null = null;
  if (hasCustomRateLimit || (env.IP_RATE_LIMITER && clientIp !== null)) {
    rateLimitResult = await deps.checkRateLimit(request, env);
    if (!rateLimitResult.ok && rateLimitResult.reason === "rate_limited") {
      const headers: Record<string, string> = rateLimitResult.retryAfterSeconds
        ? { "retry-after": String(rateLimitResult.retryAfterSeconds) }
        : {};
      return errorEnvelope(
        "rate_limited",
        "Too many requests from this network. Please wait and try again.",
        429,
        headers,
      );
    }
  }

  if (!anyRemoteProviderAvailable(env)) {
    return errorEnvelope(
      "remote_checks_disabled",
      "Remote provider checks are not enabled in this deployment.",
      503,
    );
  }

  if (env.ENVIRONMENT !== "development") {
    const allowedOrigins = parseAllowedOrigins(env.ALLOWED_ORIGINS);
    if (allowedOrigins !== null && !allowedOrigins.has(origin)) {
      return errorEnvelope("forbidden_origin", "Request origin is not allowed.", 403);
    }
  }

  // In production (or whenever an active rate limiter reported unavailability),
  // fail closed rather than silently bypassing per-IP rate limiting.
  if (env.ENVIRONMENT !== "development") {
    if (rateLimitResult === null) {
      rateLimitResult = await deps.checkRateLimit(request, env);
    }
    if (!rateLimitResult.ok) {
      if (rateLimitResult.reason === "rate_limited") {
        const headers: Record<string, string> = rateLimitResult.retryAfterSeconds
          ? { "retry-after": String(rateLimitResult.retryAfterSeconds) }
          : {};
        return errorEnvelope(
          "rate_limited",
          "Too many requests from this network. Please wait and try again.",
          429,
          headers,
        );
      }
      return errorEnvelope(
        "rate_limiter_unavailable",
        "Request rate limiting is currently unavailable.",
        503,
      );
    }
  } else if (rateLimitResult !== null && !rateLimitResult.ok) {
    return errorEnvelope(
      "rate_limiter_unavailable",
      "Request rate limiting is currently unavailable.",
      503,
    );
  }

  const providerId = request.headers.get("x-provider")?.trim() ?? "";
  const provider = remoteProvider(providerId);
  if (!provider || !isSupportedRemoteProvider(providerId)) {
    return errorEnvelope("invalid_provider", "The selected provider is not available.", 400);
  }
  if (!assessProviderActivation(env, providerId).available) {
    return errorEnvelope(
      "remote_checks_disabled",
      "The selected remote provider is not enabled in this deployment.",
      503,
    );
  }

  if (request.headers.get("x-consent-policy") !== REMOTE_CONSENT_POLICY_VERSION) {
    return errorEnvelope(
      "consent_required",
      "Consent for the current provider disclosure is required.",
      400,
    );
  }

  const scanId = request.headers.get("x-scan-id")?.trim() ?? "";
  if (!SCAN_ID_PATTERN.test(scanId)) {
    return errorEnvelope("invalid_scan_id", "The scan identifier is invalid.", 400);
  }

  const mediaType = request.headers.get("content-type")?.split(";")[0]?.trim().toLowerCase() ?? "";
  if (!SUPPORTED_TYPES.has(mediaType)) {
    return errorEnvelope(
      "unsupported_media_type",
      "Only PNG, JPEG and WebP images are supported.",
      415,
    );
  }

  const declaredLength = request.headers.get("content-length");
  if (declaredLength !== null) {
    const length = Number(declaredLength);
    if (!Number.isInteger(length) || length <= 0) {
      return errorEnvelope("invalid_body", "The image could not be read.", 400);
    }
    if (length > MAX_BYTES) {
      return errorEnvelope(
        "payload_too_large",
        "The image is larger than this service accepts.",
        413,
      );
    }
  }

  // Verify Turnstile BEFORE reading any image bytes.
  if (isTurnstileRequired(env)) {
    const turnstile = await deps.verifyTurnstile({
      request,
      env,
      token: request.headers.get(TURNSTILE_TOKEN_HEADER),
      expectedHostname: url.hostname,
      remoteIp: clientIp,
    });
    if (!turnstile.ok) {
      return errorEnvelope(turnstile.code, turnstile.message, turnstile.status);
    }
  }

  const body = await readBoundedBody(request, MAX_BYTES);
  if (!body.ok) {
    if (body.reason === "too_large") {
      return errorEnvelope(
        "payload_too_large",
        "The image is larger than this service accepts.",
        413,
      );
    }
    return errorEnvelope("invalid_body", "The image could not be read.", 400);
  }

  const validation = validateImageBytes(body.bytes.slice().buffer, mediaType);
  if (!validation.ok) {
    return errorEnvelope("invalid_image", "The image could not be validated.", 400);
  }

  const quota = await deps.reserveQuota(env, providerId);
  if (!quota.ok) {
    if (quota.reason === "quota_exhausted") {
      const headers: Record<string, string> = quota.retryAfterSeconds
        ? { "retry-after": String(quota.retryAfterSeconds) }
        : {};
      return errorEnvelope(
        "quota_exhausted",
        "The daily limit for this provider is used up.",
        429,
        headers,
      );
    }
    return errorEnvelope(
      "quota_unavailable",
      "The request limit for this provider is unavailable.",
      503,
    );
  }

  return ndjsonResponse(
    request.signal,
    deps.overallDeadlineMs,
    async (emit, nextSequence, signal) => {
      emit({ type: "started", version: 1, sequence: nextSequence(), scanId });

      const startedAt = deps.now();
      const outcome =
        providerId === "google-watermark-check"
          ? await deps.runGoogleCheck({
              projectId: resolveGoogleProjectId(env) ?? "",
              serviceAccountJson: env.GOOGLE_SERVICE_ACCOUNT_JSON,
              accessToken: env.ENVIRONMENT === "development" ? env.GOOGLE_ACCESS_TOKEN : undefined,
              bytes: body.bytes,
              mediaType,
              signal,
            })
          : await deps.runProviderCheck({
              apiKey: env.OPENAI_API_KEY ?? "",
              bytes: body.bytes,
              mediaType,
              signal,
            });
      const durationMs = Math.max(0, deps.now() - startedAt);

      const result: CheckResult = outcome.ok
        ? {
            scanId,
            checkerId: providerId,
            location: "provider",
            status: "completed",
            findings: outcome.findings,
            reasonCode: null,
            durationMs,
            limitations: outcome.limitations,
          }
        : {
            scanId,
            checkerId: providerId,
            location: "provider",
            status: statusForError(outcome.errorCode),
            findings: [],
            reasonCode: outcome.errorCode,
            durationMs,
            limitations: [outcome.message],
          };

      emit({ type: "check_result", version: 1, sequence: nextSequence(), scanId, result });
      emit({ type: "complete", version: 1, sequence: nextSequence(), scanId });
    },
  );
}
