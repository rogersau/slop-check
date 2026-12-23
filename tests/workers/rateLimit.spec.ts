import { describe, expect, it } from "vite-plus/test";
import {
  checkIpRateLimit,
  extractClientIp,
  hashRateLimitKey,
  RATE_LIMIT_RETRY_AFTER_SECONDS,
} from "../../worker/controls/rateLimit";
import type { Env } from "../../worker/env";

function makeRequest(headers: Record<string, string> = {}): Request {
  return new Request("https://slop.maybalco.com/api/check", {
    method: "POST",
    headers,
  });
}

describe("extractClientIp", () => {
  it("reads CF-Connecting-IP and ignores spoofable X-Forwarded-For", () => {
    const req = makeRequest({
      "CF-Connecting-IP": "203.0.113.42",
      "X-Forwarded-For": "198.51.100.1",
    });
    expect(extractClientIp(req, { ENVIRONMENT: "production" })).toBe("203.0.113.42");

    const spoofedOnly = makeRequest({ "X-Forwarded-For": "198.51.100.1" });
    expect(extractClientIp(spoofedOnly, { ENVIRONMENT: "production" })).toBeNull();
    expect(extractClientIp(spoofedOnly, {})).toBeNull();
  });

  it("falls back to dev-local only in development and rejects malformed headers", () => {
    expect(extractClientIp(makeRequest(), { ENVIRONMENT: "development" })).toBe("dev-local");
    expect(
      extractClientIp(makeRequest({ "CF-Connecting-IP": "bad ip" }), { ENVIRONMENT: "production" }),
    ).toBeNull();
    expect(
      extractClientIp(makeRequest({ "CF-Connecting-IP": "a".repeat(65) }), {
        ENVIRONMENT: "production",
      }),
    ).toBeNull();
  });
});

describe("checkIpRateLimit", () => {
  it("fails closed when the rate limiter binding or production client IP is missing", async () => {
    const missingBinding = await checkIpRateLimit(
      makeRequest({ "CF-Connecting-IP": "203.0.113.42" }),
      { ENVIRONMENT: "production" },
    );
    expect(missingBinding).toEqual({
      ok: false,
      reason: "rate_limiter_unavailable",
      retryAfterSeconds: null,
    });

    const limiter: RateLimit = { limit: async () => ({ success: true }) };
    const missingIp = await checkIpRateLimit(makeRequest(), {
      ENVIRONMENT: "production",
      IP_RATE_LIMITER: limiter,
    });
    expect(missingIp).toEqual({
      ok: false,
      reason: "rate_limiter_unavailable",
      retryAfterSeconds: null,
    });
  });

  it("hashes the client IP before calling the binding and enforces per-IP limits", async () => {
    const seenKeys: string[] = [];
    let count = 0;
    const limiter: RateLimit = {
      limit: async ({ key }) => {
        seenKeys.push(key);
        count += 1;
        return { success: count <= 2 };
      },
    };
    const env: Env = { ENVIRONMENT: "production", IP_RATE_LIMITER: limiter };
    const req = makeRequest({ "CF-Connecting-IP": "203.0.113.42" });

    expect(await checkIpRateLimit(req, env)).toEqual({ ok: true });
    expect(await checkIpRateLimit(req, env)).toEqual({ ok: true });
    expect(await checkIpRateLimit(req, env)).toEqual({
      ok: false,
      reason: "rate_limited",
      retryAfterSeconds: RATE_LIMIT_RETRY_AFTER_SECONDS,
    });

    const expectedKey = await hashRateLimitKey("api-check", "203.0.113.42");
    expect(seenKeys).toEqual([expectedKey, expectedKey, expectedKey]);
    expect(expectedKey).not.toContain("203.0.113.42");
  });

  it("fails closed when the rate limiter throws", async () => {
    const broken: RateLimit = {
      limit: async () => {
        throw new Error("edge limiter failure");
      },
    };
    const decision = await checkIpRateLimit(makeRequest({ "CF-Connecting-IP": "203.0.113.42" }), {
      ENVIRONMENT: "production",
      IP_RATE_LIMITER: broken,
    });
    expect(decision).toEqual({
      ok: false,
      reason: "rate_limiter_unavailable",
      retryAfterSeconds: null,
    });
  });
});
