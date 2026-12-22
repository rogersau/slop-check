import type { Env } from "../env";

/**
 * Conservative per-IP short-window limiter backed by Cloudflare Workers'
 * native Rate Limiting binding (`IP_RATE_LIMITER`). This is an approximate
 * per-location abuse throttle, NOT a global spending cap — global daily spend
 * is enforced separately by the `ProviderQuota` Durable Object.
 */
export const RATE_LIMIT_RETRY_AFTER_SECONDS = 60;
const MAX_IP_LENGTH = 64;
const IP_PATTERN = /^[\x21-\x7e]{1,64}$/;

export type IpRateLimitDecision =
  | { ok: true }
  | {
      ok: false;
      reason: "rate_limited" | "rate_limiter_unavailable";
      retryAfterSeconds: number | null;
    };

/**
 * Extracts the client IP from Cloudflare's trusted `CF-Connecting-IP` header.
 * Never trusts spoofable headers such as `X-Forwarded-For`.
 */
export function extractClientIp(request: Request, env: Env): string | null {
  const raw = request.headers.get("CF-Connecting-IP")?.trim() ?? "";
  if (raw.length > 0 && raw.length <= MAX_IP_LENGTH && IP_PATTERN.test(raw)) {
    return raw;
  }
  if (env.ENVIRONMENT === "development") {
    return "dev-local";
  }
  return null;
}

/**
 * Hashes the IP before passing it to the limiter so raw client IP addresses
 * are never echoed or retained in rate-limit keys.
 */
export async function hashRateLimitKey(scope: string, ip: string): Promise<string> {
  const bytes = new TextEncoder().encode(`${scope}:${ip}`);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join(
    "",
  );
  return `${scope}:${hex.slice(0, 32)}`;
}

export async function checkIpRateLimit(
  request: Request,
  env: Env,
  scope = "api-check",
): Promise<IpRateLimitDecision> {
  if (!env.IP_RATE_LIMITER) {
    return { ok: false, reason: "rate_limiter_unavailable", retryAfterSeconds: null };
  }

  const ip = extractClientIp(request, env);
  if (!ip) {
    return { ok: false, reason: "rate_limiter_unavailable", retryAfterSeconds: null };
  }

  try {
    const key = await hashRateLimitKey(scope, ip);
    const outcome = await env.IP_RATE_LIMITER.limit({ key });
    if (typeof outcome?.success !== "boolean") {
      return { ok: false, reason: "rate_limiter_unavailable", retryAfterSeconds: null };
    }
    if (!outcome.success) {
      return {
        ok: false,
        reason: "rate_limited",
        retryAfterSeconds: RATE_LIMIT_RETRY_AFTER_SECONDS,
      };
    }
    return { ok: true };
  } catch {
    return { ok: false, reason: "rate_limiter_unavailable", retryAfterSeconds: null };
  }
}
