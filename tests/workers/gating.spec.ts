import { env as workerTestEnv } from "cloudflare:test";
import { describe, expect, it } from "vite-plus/test";
import type { Finding } from "../../shared/analysis";
import {
  REMOTE_CONSENT_POLICY_VERSION,
  TURNSTILE_ACTION,
  TURNSTILE_TOKEN_HEADER,
  type RemoteCapabilities,
  type RemoteEvent,
} from "../../shared/remote";
import { handleCheck, type CheckDependencies } from "../../worker/check";
import type { ProviderQuota } from "../../worker/controls/quota";
import { verifyTurnstileToken } from "../../worker/controls/turnstile";
import type { Env } from "../../worker/env";
import { handleRequest } from "../../worker/index";
import { assessOpenAIActivation } from "../../worker/providers/activation";
import type { OpenAICheckOutcome } from "../../worker/providers/openai";

const PROD_ORIGIN = "https://slop.maybalco.com";
const TEST_OPENAI_KEY = "test-openai-secret-never-leak";
const TEST_TURNSTILE_SITE_KEY = "0x4AAAAAAA_public_site_key_test";
const TEST_TURNSTILE_SECRET = "0x4AAAAAAA_turnstile_secret_never_leak";
const VALID_TOKEN = "0.fresh-turnstile-token-999999";

const PNG_BYTES = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 2,
  0, 0, 0, 3, 8, 6, 0, 0, 0, 0, 0, 0, 0,
]);

const FINDING: Finding = {
  kind: "watermark",
  technique: "synthid",
  detection: "not_detected",
  validation: "not_applicable",
  scope: "unknown",
  aiRelated: false,
  issuer: null,
  model: null,
  generatedAt: null,
  fieldPath: null,
  summary: "OpenAI did not detect its SynthID watermark.",
};

const SUCCESS_OUTCOME: OpenAICheckOutcome = {
  ok: true,
  httpStatus: 200,
  findings: [FINDING],
  limitations: ["A not-detected result does not prove the image is human-made or unmodified."],
};

function quotaNamespace(): DurableObjectNamespace<ProviderQuota> {
  return (workerTestEnv as unknown as { QUOTA: DurableObjectNamespace<ProviderQuota> }).QUOTA;
}

function allowAllRateLimiter(): RateLimit {
  return { limit: async () => ({ success: true }) };
}

function fullProductionEnv(overrides: Partial<Env> = {}): Env {
  return {
    ENVIRONMENT: "production",
    ALLOWED_ORIGINS: PROD_ORIGIN,
    OPENAI_PUBLIC_APPROVED: "true",
    OPENAI_API_KEY: TEST_OPENAI_KEY,
    OPENAI_FEATURE_FLAG: "true",
    OPENAI_DAILY_QUOTA: "25",
    TURNSTILE_SITE_KEY: TEST_TURNSTILE_SITE_KEY,
    TURNSTILE_SECRET_KEY: TEST_TURNSTILE_SECRET,
    QUOTA: quotaNamespace(),
    IP_RATE_LIMITER: allowAllRateLimiter(),
    ...overrides,
  };
}

function buildCheckRequest(
  options: {
    url?: string;
    origin?: string | null;
    secFetchSite?: string;
    ip?: string | null;
    token?: string | null;
    contentLength?: string;
    body?: Uint8Array | ReadableStream<Uint8Array>;
  } = {},
): Request {
  const headers = new Headers({
    "x-provider": "openai-provenance",
    "x-consent-policy": REMOTE_CONSENT_POLICY_VERSION,
    "x-scan-id": "scan-prod-1",
    "content-type": "image/png",
  });
  if (options.origin !== null) headers.set("Origin", options.origin ?? PROD_ORIGIN);
  if (options.secFetchSite) headers.set("Sec-Fetch-Site", options.secFetchSite);
  if (options.ip !== null) headers.set("CF-Connecting-IP", options.ip ?? "203.0.113.55");
  if (options.token !== null) headers.set(TURNSTILE_TOKEN_HEADER, options.token ?? VALID_TOKEN);
  if (options.contentLength) headers.set("content-length", options.contentLength);

  return new Request(options.url ?? `${PROD_ORIGIN}/api/check`, {
    method: "POST",
    headers,
    body: options.body ?? PNG_BYTES.slice().buffer,
  });
}

async function readEvents(response: Response): Promise<RemoteEvent[]> {
  const text = new TextDecoder().decode(await response.arrayBuffer());
  return text
    .trim()
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as RemoteEvent);
}

describe("Production fail-closed activation gating", () => {
  it("enables OpenAI in production only when every single gate is configured", () => {
    expect(assessOpenAIActivation(fullProductionEnv())).toEqual({
      available: true,
      reasonCode: null,
      missing: [],
    });

    const singleMissingCases: [string, Partial<Env>, string][] = [
      [
        "missing public approval",
        { OPENAI_PUBLIC_APPROVED: "false" },
        "public_activation_not_approved",
      ],
      ["missing Turnstile site key", { TURNSTILE_SITE_KEY: "" }, "turnstile_not_configured"],
      ["missing Turnstile secret", { TURNSTILE_SECRET_KEY: "" }, "turnstile_not_configured"],
      ["missing IP rate limiter", { IP_RATE_LIMITER: undefined }, "rate_limiter_unavailable"],
      ["missing DO quota binding", { QUOTA: undefined }, "quota_unavailable"],
      ["missing OpenAI API key", { OPENAI_API_KEY: "" }, "credential_missing"],
      ["feature flag disabled", { OPENAI_FEATURE_FLAG: "false" }, "feature_flag_disabled"],
      ["zero daily quota", { OPENAI_DAILY_QUOTA: "0" }, "quota_not_configured"],
      ["malformed quota string", { OPENAI_DAILY_QUOTA: "10abc" }, "quota_not_configured"],
      ["preview environment", { ENVIRONMENT: "preview" }, "public_activation_not_approved"],
      ["unset environment", { ENVIRONMENT: "" }, "public_activation_not_approved"],
    ];

    for (const [_label, override, expectedReason] of singleMissingCases) {
      const assessment = assessOpenAIActivation(fullProductionEnv(override));
      expect(assessment.available).toBe(false);
      expect(assessment.reasonCode).toBe(expectedReason);
    }
  });

  it("rejects partial Turnstile configuration even in local development", () => {
    const devBase: Env = {
      ENVIRONMENT: "development",
      OPENAI_API_KEY: TEST_OPENAI_KEY,
      OPENAI_FEATURE_FLAG: "true",
      OPENAI_DAILY_QUOTA: "10",
    };
    expect(assessOpenAIActivation(devBase).available).toBe(true);
    expect(
      assessOpenAIActivation({ ...devBase, TURNSTILE_SITE_KEY: TEST_TURNSTILE_SITE_KEY }),
    ).toMatchObject({
      available: false,
      reasonCode: "turnstile_not_configured",
    });
    expect(
      assessOpenAIActivation({ ...devBase, TURNSTILE_SECRET_KEY: TEST_TURNSTILE_SECRET }),
    ).toMatchObject({
      available: false,
      reasonCode: "turnstile_not_configured",
    });
  });
});

describe("GET /api/capabilities Turnstile & header hardening", () => {
  it("exposes Turnstile site key only when remote checks are active and never leaks secrets", async () => {
    const disabledResponse = await handleRequest(
      new Request(`${PROD_ORIGIN}/api/capabilities`),
      fullProductionEnv({ OPENAI_PUBLIC_APPROVED: "false" }),
    );
    expect(disabledResponse.status).toBe(200);
    expect(disabledResponse.headers.get("x-frame-options")).toBe("DENY");
    expect(disabledResponse.headers.get("strict-transport-security")).toContain("max-age=");
    expect(disabledResponse.headers.get("cross-origin-resource-policy")).toBe("same-origin");
    const disabledBody = (await disabledResponse.json()) as RemoteCapabilities;
    expect(disabledBody.turnstile).toEqual({ required: true, siteKey: null });

    const activeResponse = await handleRequest(
      new Request(`${PROD_ORIGIN}/api/capabilities`),
      fullProductionEnv(),
    );
    expect(activeResponse.status).toBe(200);
    const activeText = await activeResponse.text();
    expect(activeText).not.toContain(TEST_OPENAI_KEY);
    expect(activeText).not.toContain(TEST_TURNSTILE_SECRET);
    const activeBody = JSON.parse(activeText) as RemoteCapabilities;
    expect(activeBody.turnstile).toEqual({ required: true, siteKey: TEST_TURNSTILE_SITE_KEY });
    expect(
      activeBody.checkers.find((checker) => checker.id === "openai-provenance")?.available,
    ).toBe(true);
  });
});

describe("POST /api/check public hardening, Turnstile and rate limiting", () => {
  it("enforces per-IP rate limiting with Retry-After before Turnstile, body read, or quota", async () => {
    let calls = 0;
    let turnstileCalled = false;
    let quotaCalled = false;
    const limiter: RateLimit = {
      limit: async () => {
        calls += 1;
        return { success: calls <= 2 };
      },
    };
    const env = fullProductionEnv({ IP_RATE_LIMITER: limiter });
    const deps: Partial<CheckDependencies> = {
      verifyTurnstile: async () => {
        turnstileCalled = true;
        return { ok: true };
      },
      reserveQuota: async () => {
        quotaCalled = true;
        return { ok: true };
      },
      runProviderCheck: async () => SUCCESS_OUTCOME,
    };

    const first = await handleCheck(buildCheckRequest(), env, deps);
    expect(first.status).toBe(200);
    const second = await handleCheck(buildCheckRequest(), env, deps);
    expect(second.status).toBe(200);

    turnstileCalled = false;
    quotaCalled = false;
    const third = await handleCheck(buildCheckRequest(), env, deps);
    expect(third.status).toBe(429);
    expect(third.headers.get("retry-after")).toBe("60");
    expect(((await third.json()) as { error: string }).error).toBe("rate_limited");
    expect(turnstileCalled).toBe(false);
    expect(quotaCalled).toBe(false);
  });

  it("throttles repeated requests per IP even when remote checks are disabled", async () => {
    const env = fullProductionEnv({
      OPENAI_PUBLIC_APPROVED: "false",
      IP_RATE_LIMITER: { limit: async () => ({ success: false }) },
    });
    const response = await handleCheck(buildCheckRequest(), env);
    expect(response.status).toBe(429);
    expect(response.headers.get("retry-after")).toBe("60");
    expect(((await response.json()) as { error: string }).error).toBe("rate_limited");
  });

  it("fails closed in production when CF-Connecting-IP is absent or the limiter throws", async () => {
    const missingIp = await handleCheck(buildCheckRequest({ ip: null }), fullProductionEnv());
    expect(missingIp.status).toBe(503);
    expect(((await missingIp.json()) as { error: string }).error).toBe("rate_limiter_unavailable");

    const brokenLimiter = await handleCheck(
      buildCheckRequest(),
      fullProductionEnv({
        IP_RATE_LIMITER: {
          limit: async () => {
            throw new Error("limiter failed");
          },
        },
      }),
    );
    expect(brokenLimiter.status).toBe(503);
    expect(((await brokenLimiter.json()) as { error: string }).error).toBe(
      "rate_limiter_unavailable",
    );
  });

  it("rejects cross-site Sec-Fetch-Site and origins outside ALLOWED_ORIGINS before Turnstile or quota", async () => {
    let turnstileCalled = false;
    const deps: Partial<CheckDependencies> = {
      verifyTurnstile: async () => {
        turnstileCalled = true;
        return { ok: true };
      },
    };

    const crossSite = await handleCheck(
      buildCheckRequest({ secFetchSite: "cross-site" }),
      fullProductionEnv(),
      deps,
    );
    expect(crossSite.status).toBe(403);
    expect(((await crossSite.json()) as { error: string }).error).toBe("forbidden_origin");

    const previewHost = await handleCheck(
      buildCheckRequest({
        url: "https://preview.workers.dev/api/check",
        origin: "https://preview.workers.dev",
      }),
      fullProductionEnv(),
      deps,
    );
    expect(previewHost.status).toBe(403);
    expect(((await previewHost.json()) as { error: string }).error).toBe("forbidden_origin");
    expect(turnstileCalled).toBe(false);
  });

  it("verifies Turnstile and blocks replayed tokens atomically in ProviderQuota DO before reading body or consuming daily quota", async () => {
    const env = fullProductionEnv();
    let siteverifyCalls = 0;
    let quotaCalls = 0;

    const deps: Partial<CheckDependencies> = {
      verifyTurnstile: async ({ env: currentEnv, token, expectedHostname, remoteIp }) =>
        verifyTurnstileToken({
          token,
          secretKey: currentEnv.TURNSTILE_SECRET_KEY ?? "",
          expectedHostname,
          expectedAction: TURNSTILE_ACTION,
          remoteIp,
          fetchImpl: async () => {
            siteverifyCalls += 1;
            return new Response(
              JSON.stringify({
                success: true,
                hostname: expectedHostname,
                action: TURNSTILE_ACTION,
              }),
              { status: 200, headers: { "content-type": "application/json" } },
            );
          },
          claimReplayId: async (replayId, ttlMs) => {
            const stub = currentEnv.QUOTA!.get(
              currentEnv.QUOTA!.idFromName("turnstile-replay-test"),
            );
            const claim = await stub.claimReplayId(replayId, ttlMs);
            return claim.ok
              ? { ok: true }
              : { ok: false, reason: claim.replayed ? "replayed" : "unavailable" };
          },
        }),
      reserveQuota: async () => {
        quotaCalls += 1;
        return { ok: true };
      },
      runProviderCheck: async () => SUCCESS_OUTCOME,
    };

    // Missing token rejected before quota or siteverify
    const missingToken = await handleCheck(buildCheckRequest({ token: null }), env, deps);
    expect(missingToken.status).toBe(403);
    expect(((await missingToken.json()) as { error: string }).error).toBe("turnstile_required");
    expect(siteverifyCalls).toBe(0);
    expect(quotaCalls).toBe(0);

    // First use of fresh token succeeds
    const uniqueToken = `0.unique-prod-token-${crypto.randomUUID()}`;
    const first = await handleCheck(buildCheckRequest({ token: uniqueToken }), env, deps);
    expect(first.status).toBe(200);
    const events = await readEvents(first);
    expect(events.map((event) => event.type)).toEqual(["started", "check_result", "complete"]);
    expect(siteverifyCalls).toBe(1);
    expect(quotaCalls).toBe(1);

    // Replaying the exact same token fails closed before siteverify and daily quota
    const replay = await handleCheck(buildCheckRequest({ token: uniqueToken }), env, deps);
    expect(replay.status).toBe(403);
    expect(((await replay.json()) as { error: string }).error).toBe("turnstile_replayed");
    expect(siteverifyCalls).toBe(1);
    expect(quotaCalls).toBe(1);
  });

  it("enforces bounded streaming even with a lying Content-Length header before reserving quota", async () => {
    let quotaCalls = 0;
    const hugeChunk = new Uint8Array(6 * 1024 * 1024);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(hugeChunk);
        controller.enqueue(hugeChunk);
        controller.close();
      },
    });

    const response = await handleCheck(
      buildCheckRequest({ contentLength: "33", body: stream }),
      fullProductionEnv(),
      {
        verifyTurnstile: async () => ({ ok: true }),
        reserveQuota: async () => {
          quotaCalls += 1;
          return { ok: true };
        },
        runProviderCheck: async () => SUCCESS_OUTCOME,
      },
    );

    expect(response.status).toBe(413);
    expect(((await response.json()) as { error: string }).error).toBe("payload_too_large");
    expect(quotaCalls).toBe(0);
  });

  it("returns Retry-After when the daily quota is exhausted", async () => {
    const response = await handleCheck(buildCheckRequest(), fullProductionEnv(), {
      verifyTurnstile: async () => ({ ok: true }),
      reserveQuota: async () => ({
        ok: false,
        reason: "quota_exhausted",
        retryAfterSeconds: 3600,
      }),
      runProviderCheck: async () => SUCCESS_OUTCOME,
    });
    expect(response.status).toBe(429);
    expect(response.headers.get("retry-after")).toBe("3600");
    expect(((await response.json()) as { error: string }).error).toBe("quota_exhausted");
  });
});
