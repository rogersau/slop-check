import { describe, expect, it } from "vite-plus/test";
import { TURNSTILE_ACTION } from "../../shared/remote";
import {
  assessTurnstileConfig,
  hashTurnstileToken,
  isTurnstileRequired,
  TURNSTILE_SITEVERIFY_URL,
  validateTurnstileTokenFormat,
  verifyTurnstileToken,
} from "../../worker/controls/turnstile";
import type { FetchLike } from "../../worker/providers/openai";

const SECRET = "turnstile-secret-never-leak";
const VALID_TOKEN = "0.valid-turnstile-token-payload-123456";
const HOSTNAME = "slop.maybalco.com";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

describe("Turnstile configuration helpers", () => {
  it("recognises missing, partial and full Turnstile configuration", () => {
    expect(assessTurnstileConfig({})).toEqual({ configured: false, partial: false, siteKey: null });
    expect(assessTurnstileConfig({ TURNSTILE_SITE_KEY: "site-only" })).toEqual({
      configured: false,
      partial: true,
      siteKey: null,
    });
    expect(assessTurnstileConfig({ TURNSTILE_SECRET_KEY: "secret-only" })).toEqual({
      configured: false,
      partial: true,
      siteKey: null,
    });
    expect(
      assessTurnstileConfig({
        TURNSTILE_SITE_KEY: " site-123 ",
        TURNSTILE_SECRET_KEY: " secret-123 ",
      }),
    ).toEqual({
      configured: true,
      partial: false,
      siteKey: "site-123",
    });
  });

  it("always requires Turnstile outside local development and when keys are set in dev", () => {
    expect(isTurnstileRequired({})).toBe(true);
    expect(isTurnstileRequired({ ENVIRONMENT: "production" })).toBe(true);
    expect(isTurnstileRequired({ ENVIRONMENT: "preview" })).toBe(true);
    expect(isTurnstileRequired({ ENVIRONMENT: "development" })).toBe(false);
    expect(
      isTurnstileRequired({ ENVIRONMENT: "development", TURNSTILE_SITE_KEY: "site-only" }),
    ).toBe(true);
    expect(
      isTurnstileRequired({
        ENVIRONMENT: "development",
        TURNSTILE_SITE_KEY: "site",
        TURNSTILE_SECRET_KEY: "secret",
      }),
    ).toBe(true);
  });

  it("validates token length and character set", () => {
    expect(validateTurnstileTokenFormat(null)).toBeNull();
    expect(validateTurnstileTokenFormat("   ")).toBeNull();
    expect(validateTurnstileTokenFormat("has space")).toBeNull();
    expect(validateTurnstileTokenFormat("has\nnewline")).toBeNull();
    expect(validateTurnstileTokenFormat("a".repeat(2049))).toBeNull();
    expect(validateTurnstileTokenFormat(` ${VALID_TOKEN} `)).toBe(VALID_TOKEN);
  });
});

describe("verifyTurnstileToken", () => {
  it("fails closed when the secret key is missing without calling siteverify", async () => {
    let called = false;
    const result = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: "   ",
      expectedHostname: HOSTNAME,
      fetchImpl: async () => {
        called = true;
        return jsonResponse({ success: true });
      },
    });
    expect(result).toMatchObject({ ok: false, code: "turnstile_not_configured", status: 503 });
    expect(called).toBe(false);
  });

  it("rejects missing or malformed tokens before calling siteverify or replay storage", async () => {
    let fetchCalled = false;
    let replayCalled = false;
    const result = await verifyTurnstileToken({
      token: "bad token with spaces",
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl: async () => {
        fetchCalled = true;
        return jsonResponse({ success: true });
      },
      claimReplayId: async () => {
        replayCalled = true;
        return { ok: true };
      },
    });
    expect(result).toMatchObject({ ok: false, code: "turnstile_required", status: 403 });
    expect(fetchCalled).toBe(false);
    expect(replayCalled).toBe(false);
  });

  it("verifies valid tokens with hostname and action binding and sends expected form parameters", async () => {
    const captured: { url: string; init: RequestInit }[] = [];
    const fetchImpl: FetchLike = async (url, init) => {
      captured.push({ url, init });
      return jsonResponse({
        success: true,
        hostname: HOSTNAME,
        action: TURNSTILE_ACTION,
        "error-codes": [],
      });
    };

    const claimedIds: string[] = [];
    const result = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      remoteIp: "203.0.113.10",
      fetchImpl,
      claimReplayId: async (replayId) => {
        claimedIds.push(replayId);
        return { ok: true };
      },
    });

    expect(result).toEqual({ ok: true });
    expect(claimedIds).toEqual([await hashTurnstileToken(VALID_TOKEN)]);
    expect(captured).toHaveLength(1);
    const req = captured[0];
    expect(req?.url).toBe(TURNSTILE_SITEVERIFY_URL);
    expect(req?.init.method).toBe("POST");
    expect(req?.init.redirect).toBe("manual");

    const body = req?.init.body;
    expect(typeof body).toBe("string");
    const params = new URLSearchParams(typeof body === "string" ? body : "");
    expect(params.get("secret")).toBe(SECRET);
    expect(params.get("response")).toBe(VALID_TOKEN);
    expect(params.get("remoteip")).toBe("203.0.113.10");
    expect(params.get("idempotency_key")).toMatch(/^[0-9a-f-]{36}$/i);
  });

  it("blocks replayed tokens via replay store before contacting siteverify", async () => {
    let siteverifyCalls = 0;
    const seen = new Set<string>();
    const claimReplayId = async (replayId: string) => {
      if (seen.has(replayId)) return { ok: false as const, reason: "replayed" as const };
      seen.add(replayId);
      return { ok: true as const };
    };
    const fetchImpl: FetchLike = async () => {
      siteverifyCalls += 1;
      return jsonResponse({ success: true, hostname: HOSTNAME, action: TURNSTILE_ACTION });
    };

    const first = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl,
      claimReplayId,
    });
    expect(first).toEqual({ ok: true });
    expect(siteverifyCalls).toBe(1);

    const replay = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl,
      claimReplayId,
    });
    expect(replay).toMatchObject({ ok: false, code: "turnstile_replayed", status: 403 });
    expect(siteverifyCalls).toBe(1);
  });

  it("fails closed when the replay store is unavailable or throws", async () => {
    const unavailable = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      claimReplayId: async () => ({ ok: false, reason: "unavailable" }),
    });
    expect(unavailable).toMatchObject({ ok: false, code: "quota_unavailable", status: 503 });

    const threw = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      claimReplayId: async () => {
        throw new Error("DO crashed");
      },
    });
    expect(threw).toMatchObject({ ok: false, code: "quota_unavailable", status: 503 });
  });

  it("rejects failed verification, hostname mismatches, action mismatches, and duplicate upstream codes", async () => {
    const failed = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl: async () =>
        jsonResponse({ success: false, "error-codes": ["invalid-input-response"] }),
    });
    expect(failed).toMatchObject({ ok: false, code: "turnstile_failed", status: 403 });
    expect(JSON.stringify(failed)).not.toContain(SECRET);
    expect(JSON.stringify(failed)).not.toContain(VALID_TOKEN);

    const duplicate = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl: async () =>
        jsonResponse({ success: false, "error-codes": ["timeout-or-duplicate"] }),
    });
    expect(duplicate).toMatchObject({ ok: false, code: "turnstile_replayed", status: 403 });

    const wrongHost = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl: async () =>
        jsonResponse({ success: true, hostname: "evil.example", action: TURNSTILE_ACTION }),
    });
    expect(wrongHost).toMatchObject({ ok: false, code: "turnstile_failed", status: 403 });

    const wrongAction = await verifyTurnstileToken({
      token: VALID_TOKEN,
      secretKey: SECRET,
      expectedHostname: HOSTNAME,
      fetchImpl: async () =>
        jsonResponse({ success: true, hostname: HOSTNAME, action: "other-form" }),
    });
    expect(wrongAction).toMatchObject({ ok: false, code: "turnstile_failed", status: 403 });
  });

  it("fails closed on redirects, upstream 5xx, network errors, invalid JSON, and oversized bodies", async () => {
    const cases: FetchLike[] = [
      async () =>
        new Response(null, { status: 302, headers: { location: "https://evil.example" } }),
      async () => jsonResponse({ error: "internal" }, 502),
      async () => Promise.reject(new TypeError("network down")),
      async () => jsonResponse("<html>not json</html>", 200),
      async () => jsonResponse("x".repeat(20_000), 200),
    ];

    for (const fetchImpl of cases) {
      const outcome = await verifyTurnstileToken({
        token: VALID_TOKEN,
        secretKey: SECRET,
        expectedHostname: HOSTNAME,
        fetchImpl,
      });
      expect(outcome).toMatchObject({ ok: false, code: "turnstile_unavailable", status: 503 });
      expect(JSON.stringify(outcome)).not.toContain(SECRET);
    }
  });
});
