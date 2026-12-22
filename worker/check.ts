import type { CheckResult, RunStatus } from "../shared/analysis";
import { MAX_BYTES, validateImageBytes } from "../shared/imageInfo";
import type { RemoteEvent } from "../shared/remote";
import { REMOTE_CONSENT_POLICY_VERSION, remoteProvider } from "../shared/remote";
import type { Env } from "./env";
import { errorEnvelope, SECURITY_HEADERS } from "./http";
import { assessOpenAIActivation } from "./providers/activation";
import { runOpenAICheck, type FetchLike, type OpenAIErrorCode } from "./providers/openai";

const SCAN_ID_PATTERN = /^[A-Za-z0-9-]{1,64}$/;
const SUPPORTED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

export type QuotaDecision = { ok: true } | { ok: false; reason: "quota_unavailable" | "quota_exhausted" };

export type CheckDependencies = {
  runProviderCheck: (options: {
    apiKey: string;
    bytes: Uint8Array;
    mediaType: string;
    signal: AbortSignal;
    fetchImpl?: FetchLike;
  }) => ReturnType<typeof runOpenAICheck>;
  reserveQuota: (env: Env, providerId: string) => Promise<QuotaDecision>;
  now: () => number;
};

async function reserveProviderQuota(env: Env, providerId: string): Promise<QuotaDecision> {
  if (!env.QUOTA) return { ok: false, reason: "quota_unavailable" };
  const dailyQuota = Number.parseInt(env.OPENAI_DAILY_QUOTA ?? "", 10);
  if (!Number.isInteger(dailyQuota) || dailyQuota <= 0) {
    return { ok: false, reason: "quota_unavailable" };
  }
  const stub = env.QUOTA.get(env.QUOTA.idFromName(providerId));
  const reservation = await stub.reserve(providerId, dailyQuota);
  return reservation.ok ? { ok: true } : { ok: false, reason: "quota_exhausted" };
}

type BodyRead = { ok: true; bytes: Uint8Array } | { ok: false; reason: "too_large" | "read_failed" };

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
  run: (
    emit: (event: RemoteEvent) => void,
    nextSequence: () => number,
    signal: AbortSignal,
  ) => Promise<void>,
): Response {
  const cancellation = new AbortController();
  const signal = AbortSignal.any([requestSignal, cancellation.signal]);
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      let sequence = 0;
      const nextSequence = () => ++sequence;
      const emit = (event: RemoteEvent): void => {
        controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
      };
      try {
        await run(emit, nextSequence, signal);
      } catch {
        // A cancelled response or unexpected failure leaves the stream without
        // a `complete` event; the client treats that as an incomplete check.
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
    reserveQuota: reserveProviderQuota,
    now: () => Date.now(),
    ...overrides,
  };

  if (request.method !== "POST") {
    return errorEnvelope("method_not_allowed", "Only POST is supported.", 405);
  }

  const url = new URL(request.url);
  const origin = request.headers.get("Origin");
  if (origin !== url.origin) {
    return errorEnvelope("forbidden_origin", "Request origin is not allowed.", 403);
  }

  const activation = assessOpenAIActivation(env);
  if (!activation.available) {
    return errorEnvelope(
      "remote_checks_disabled",
      "Remote provider checks are not enabled in this deployment.",
      503,
    );
  }

  const providerId = request.headers.get("x-provider")?.trim() ?? "";
  const provider = remoteProvider(providerId);
  if (!provider || providerId !== "openai-provenance") {
    return errorEnvelope("invalid_provider", "The selected provider is not available.", 400);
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
  if (declaredLength !== null && Number(declaredLength) > MAX_BYTES) {
    return errorEnvelope("payload_too_large", "The image is larger than this service accepts.", 413);
  }

  const body = await readBoundedBody(request, MAX_BYTES);
  if (!body.ok) {
    if (body.reason === "too_large") {
      return errorEnvelope("payload_too_large", "The image is larger than this service accepts.", 413);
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
      return errorEnvelope("quota_exhausted", "The daily limit for this provider is used up.", 429);
    }
    return errorEnvelope("quota_unavailable", "The request limit for this provider is unavailable.", 503);
  }

  return ndjsonResponse(request.signal, async (emit, nextSequence, signal) => {
    emit({ type: "started", version: 1, sequence: nextSequence(), scanId });

    const startedAt = deps.now();
    const outcome = await deps.runProviderCheck({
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
  });
}
