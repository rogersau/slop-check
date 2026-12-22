import { TURNSTILE_ACTION } from "../../shared/remote";
import type { Env } from "../env";
import type { FetchLike } from "../providers/openai";

export const TURNSTILE_SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify";
export const TURNSTILE_TIMEOUT_MS = 10_000;
export const TURNSTILE_REPLAY_TTL_MS = 300_000;

const MAX_TOKEN_LENGTH = 2048;
const TOKEN_PATTERN = /^[\x21-\x7e]{1,2048}$/;
const MAX_RESPONSE_BYTES = 16_384;

export type TurnstileConfigStatus = {
  configured: boolean;
  partial: boolean;
  siteKey: string | null;
};

export function assessTurnstileConfig(env: Env): TurnstileConfigStatus {
  const siteKey = typeof env.TURNSTILE_SITE_KEY === "string" ? env.TURNSTILE_SITE_KEY.trim() : "";
  const secretKey =
    typeof env.TURNSTILE_SECRET_KEY === "string" ? env.TURNSTILE_SECRET_KEY.trim() : "";
  const hasSiteKey = siteKey.length > 0;
  const hasSecretKey = secretKey.length > 0;
  const configured = hasSiteKey && hasSecretKey;
  return {
    configured,
    partial: hasSiteKey !== hasSecretKey,
    siteKey: configured ? siteKey : null,
  };
}

/**
 * Outside local development, Turnstile is always mandatory and cannot be
 * disabled. Inside local development it is enforced whenever Turnstile keys
 * are configured so developers can exercise the full flow locally.
 */
export function isTurnstileRequired(env: Env): boolean {
  if (env.ENVIRONMENT === "development") {
    const status = assessTurnstileConfig(env);
    return status.configured || status.partial;
  }
  return true;
}

export function validateTurnstileTokenFormat(token: string | null): string | null {
  if (typeof token !== "string") return null;
  const trimmed = token.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_TOKEN_LENGTH) return null;
  return TOKEN_PATTERN.test(trimmed) ? trimmed : null;
}

export async function hashTurnstileToken(token: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export type TurnstileReplayClaim =
  | { ok: true }
  | { ok: false; reason: "replayed" | "unavailable" };

export type TurnstileVerifyErrorCode =
  | "turnstile_not_configured"
  | "turnstile_required"
  | "turnstile_replayed"
  | "turnstile_failed"
  | "turnstile_unavailable"
  | "quota_unavailable";

export type TurnstileVerification =
  | { ok: true }
  | { ok: false; code: TurnstileVerifyErrorCode; status: 403 | 503; message: string };

export type VerifyTurnstileOptions = {
  token: string | null;
  secretKey: string;
  expectedHostname: string;
  expectedAction?: string;
  remoteIp?: string | null;
  signal?: AbortSignal;
  fetchImpl?: FetchLike;
  claimReplayId?: (replayId: string, ttlMs: number) => Promise<TurnstileReplayClaim>;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function readBoundedJson(response: Response, limit: number): Promise<unknown | null> {
  const body = response.body;
  if (!body) return null;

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
        return null;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  try {
    return JSON.parse(new TextDecoder().decode(merged)) as unknown;
  } catch {
    return null;
  }
}

/**
 * Verifies a Cloudflare Turnstile response token server-side with replay
 * protection, hostname binding, action binding, bounded reads, and strict
 * fail-closed error handling. Never leaks the secret key or raw upstream body.
 */
export async function verifyTurnstileToken(
  options: VerifyTurnstileOptions,
): Promise<TurnstileVerification> {
  const secretKey = options.secretKey.trim();
  if (secretKey.length === 0) {
    return {
      ok: false,
      code: "turnstile_not_configured",
      status: 503,
      message: "Verification is not configured for this deployment.",
    };
  }

  const token = validateTurnstileTokenFormat(options.token);
  if (!token) {
    return {
      ok: false,
      code: "turnstile_required",
      status: 403,
      message: "A fresh Turnstile verification token is required.",
    };
  }

  if (options.claimReplayId) {
    let claim: TurnstileReplayClaim;
    try {
      const replayId = await hashTurnstileToken(token);
      claim = await options.claimReplayId(replayId, TURNSTILE_REPLAY_TTL_MS);
    } catch {
      claim = { ok: false, reason: "unavailable" };
    }
    if (!claim.ok) {
      if (claim.reason === "replayed") {
        return {
          ok: false,
          code: "turnstile_replayed",
          status: 403,
          message: "This verification token has already been used.",
        };
      }
      return {
        ok: false,
        code: "quota_unavailable",
        status: 503,
        message: "The verification replay store is unavailable.",
      };
    }
  }

  const form = new URLSearchParams();
  form.set("secret", secretKey);
  form.set("response", token);
  form.set("idempotency_key", crypto.randomUUID());
  if (options.remoteIp) form.set("remoteip", options.remoteIp);

  const timeoutSignal = AbortSignal.timeout(TURNSTILE_TIMEOUT_MS);
  const signal = options.signal
    ? AbortSignal.any([options.signal, timeoutSignal])
    : timeoutSignal;
  const fetchImpl: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init));

  let response: Response;
  try {
    response = await fetchImpl(TURNSTILE_SITEVERIFY_URL, {
      method: "POST",
      headers: {
        "content-type": "application/x-www-form-urlencoded",
        accept: "application/json",
      },
      body: form.toString(),
      redirect: "manual",
      signal,
    });
  } catch {
    return {
      ok: false,
      code: "turnstile_unavailable",
      status: 503,
      message: "The verification service could not be reached.",
    };
  }

  if (response.status >= 300 && response.status < 400) {
    return {
      ok: false,
      code: "turnstile_unavailable",
      status: 503,
      message: "The verification service returned an unexpected redirect.",
    };
  }
  if (!response.ok) {
    return {
      ok: false,
      code: "turnstile_unavailable",
      status: 503,
      message: "The verification service is temporarily unavailable.",
    };
  }

  const payload = await readBoundedJson(response, MAX_RESPONSE_BYTES);
  if (!isRecord(payload) || typeof payload.success !== "boolean") {
    return {
      ok: false,
      code: "turnstile_unavailable",
      status: 503,
      message: "The verification service returned an unreadable response.",
    };
  }

  if (!payload.success) {
    const errorCodes = Array.isArray(payload["error-codes"])
      ? payload["error-codes"].filter((code): code is string => typeof code === "string")
      : [];
    if (errorCodes.includes("timeout-or-duplicate")) {
      return {
        ok: false,
        code: "turnstile_replayed",
        status: 403,
        message: "This verification token expired or was already used.",
      };
    }
    return {
      ok: false,
      code: "turnstile_failed",
      status: 403,
      message: "Human verification failed. Please try again.",
    };
  }

  const expectedHostname = options.expectedHostname.trim().toLowerCase();
  const actualHostname =
    typeof payload.hostname === "string" ? payload.hostname.trim().toLowerCase() : "";
  if (expectedHostname.length === 0 || actualHostname !== expectedHostname) {
    return {
      ok: false,
      code: "turnstile_failed",
      status: 403,
      message: "Verification token hostname did not match this site.",
    };
  }

  const expectedAction = options.expectedAction ?? TURNSTILE_ACTION;
  if (expectedAction.length > 0 && payload.action !== expectedAction) {
    return {
      ok: false,
      code: "turnstile_failed",
      status: 403,
      message: "Verification token action did not match this request.",
    };
  }

  return { ok: true };
}
