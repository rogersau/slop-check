import { env as workerTestEnv } from "cloudflare:test";
import { beforeEach, describe, expect, it } from "vite-plus/test";
import {
  REMOTE_CONSENT_POLICY_VERSION,
  TURNSTILE_TOKEN_HEADER,
  type RemoteCapabilities,
  type RemoteEvent,
} from "../../shared/remote";
import { handleCheck } from "../../worker/check";
import type { ProviderQuota } from "../../worker/controls/quota";
import type { Env } from "../../worker/env";
import { handleRequest } from "../../worker/index";
import { assessGoogleActivation } from "../../worker/providers/activation";
import {
  buildGoogleVerifyAIRequestBody,
  buildGoogleVerifyAIUrl,
  encodeBytesBase64,
  GOOGLE_VERIFY_AI_TECHNIQUE,
  isValidGcpProjectId,
  mapGoogleVerifyAIResponse,
  runGoogleVerifyAICheck,
} from "../../worker/providers/google";
import {
  clearGoogleTokenCache,
  createGoogleServiceAccountJwt,
  getGoogleAccessToken,
  GOOGLE_CLOUD_PLATFORM_SCOPE,
  GOOGLE_OAUTH_TOKEN_URL,
  parseGoogleServiceAccountJson,
} from "../../worker/providers/googleAuth";

const PROD_ORIGIN = "https://slop.maybalco.com";
const TEST_PROJECT_ID = "slop-verify-test-01";
const TEST_TURNSTILE_SITE_KEY = "0x4AAAAAAA_google_test_site_key";
const TEST_TURNSTILE_SECRET = "0x4AAAAAAA_google_test_secret_never_leak";

const PNG_BYTES = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 2,
  0, 0, 0, 3, 8, 6, 0, 0, 0, 0, 0, 0, 0,
]);

function quotaNamespace(): DurableObjectNamespace<ProviderQuota> {
  return (workerTestEnv as unknown as { QUOTA: DurableObjectNamespace<ProviderQuota> }).QUOTA;
}

function allowAllRateLimiter(): RateLimit {
  return { limit: async () => ({ success: true }) };
}

async function generateTestServiceAccount(overrides: Record<string, unknown> = {}): Promise<{
  json: string;
  publicKey: CryptoKey;
  privateKeyMarker: string;
}> {
  const keyPair = (await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"],
  )) as CryptoKeyPair;

  const pkcs8 = new Uint8Array(
    (await crypto.subtle.exportKey("pkcs8", keyPair.privateKey)) as ArrayBuffer,
  );
  const b64 = encodeBytesBase64(pkcs8);
  const lines = b64.match(/.{1,64}/g)?.join("\n") ?? b64;
  const pem = `-----BEGIN PRIVATE KEY-----\n${lines}\n-----END PRIVATE KEY-----\n`;

  const payload = {
    type: "service_account",
    project_id: TEST_PROJECT_ID,
    client_email: `verify-ai@${TEST_PROJECT_ID}.iam.gserviceaccount.com`,
    private_key: pem,
    token_uri: GOOGLE_OAUTH_TOKEN_URL,
    ...overrides,
  };
  return {
    json: JSON.stringify(payload),
    publicKey: keyPair.publicKey,
    privateKeyMarker: b64.slice(12, 44),
  };
}

function decodeBase64UrlToBytes(segment: string): Uint8Array {
  const padded =
    segment.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((segment.length + 3) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
  return out;
}

async function readEvents(response: Response): Promise<RemoteEvent[]> {
  const text = new TextDecoder().decode(await response.arrayBuffer());
  return text
    .trim()
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as RemoteEvent);
}

beforeEach(() => {
  clearGoogleTokenCache();
});

describe("Google Cloud Service Account Web Crypto OAuth 2.0 auth", () => {
  it("parses valid service account JSON and signs a cryptographically verifiable RS256 JWT", async () => {
    const { json, publicKey } = await generateTestServiceAccount();
    const parsed = parseGoogleServiceAccountJson(json);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const nowMs = Date.UTC(2026, 11, 26, 12, 0, 0);
    const jwt = await createGoogleServiceAccountJwt(parsed.account, nowMs);
    const parts = jwt.split(".");
    expect(parts).toHaveLength(3);

    const header = JSON.parse(new TextDecoder().decode(decodeBase64UrlToBytes(parts[0]!))) as {
      alg: string;
      typ: string;
    };
    const claims = JSON.parse(new TextDecoder().decode(decodeBase64UrlToBytes(parts[1]!))) as {
      iss: string;
      scope: string;
      aud: string;
      iat: number;
      exp: number;
    };
    expect(header).toEqual({ alg: "RS256", typ: "JWT" });
    expect(claims).toEqual({
      iss: `verify-ai@${TEST_PROJECT_ID}.iam.gserviceaccount.com`,
      scope: GOOGLE_CLOUD_PLATFORM_SCOPE,
      aud: GOOGLE_OAUTH_TOKEN_URL,
      iat: Math.floor(nowMs / 1000),
      exp: Math.floor(nowMs / 1000) + 3600,
    });

    const verified = await crypto.subtle.verify(
      "RSASSA-PKCS1-v1_5",
      publicKey,
      decodeBase64UrlToBytes(parts[2]!).slice().buffer,
      new TextEncoder().encode(`${parts[0]}.${parts[1]}`),
    );
    expect(verified).toBe(true);
  });

  it("rejects non-Google token_uri values, malformed PEMs, and non-service-account JSON", async () => {
    const { json: evilUri } = await generateTestServiceAccount({
      token_uri: "https://evil.example/oauth/token",
    });
    expect(parseGoogleServiceAccountJson(evilUri)).toEqual({
      ok: false,
      reason: "invalid_token_uri",
    });

    expect(
      parseGoogleServiceAccountJson(
        JSON.stringify({ type: "authorized_user", client_email: "a@b.com", private_key: "x" }),
      ),
    ).toEqual({ ok: false, reason: "invalid_type" });

    expect(
      parseGoogleServiceAccountJson(
        JSON.stringify({
          type: "service_account",
          client_email: "a@b.iam.gserviceaccount.com",
          private_key: "not-a-pem",
        }),
      ),
    ).toEqual({ ok: false, reason: "invalid_private_key" });
  });

  it("exchanges JWT for an access token, caches it until expiry margin, and refuses redirects", async () => {
    const { json } = await generateTestServiceAccount();
    let calls = 0;
    let nowMs = 1_700_000_000_000;
    const fetchImpl = async (url: string, init: RequestInit) => {
      calls += 1;
      expect(url).toBe(GOOGLE_OAUTH_TOKEN_URL);
      expect(init.redirect).toBe("manual");
      expect(typeof init.body === "string" ? init.body : "").toContain(
        "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer",
      );
      return new Response(
        JSON.stringify({ access_token: `ya29.token-${calls}`, expires_in: 3600 }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    };

    const first = await getGoogleAccessToken({
      serviceAccountJson: json,
      fetchImpl,
      now: () => nowMs,
    });
    expect(first).toMatchObject({ ok: true, accessToken: "ya29.token-1", cached: false });

    // Within lifetime minus 5-min margin -> cache hit
    nowMs += 30 * 60 * 1000;
    const second = await getGoogleAccessToken({
      serviceAccountJson: json,
      fetchImpl,
      now: () => nowMs,
    });
    expect(second).toMatchObject({ ok: true, accessToken: "ya29.token-1", cached: true });
    expect(calls).toBe(1);

    // Past 5-min expiry margin -> refreshes token
    nowMs += 26 * 60 * 1000;
    const third = await getGoogleAccessToken({
      serviceAccountJson: json,
      fetchImpl,
      now: () => nowMs,
    });
    expect(third).toMatchObject({ ok: true, accessToken: "ya29.token-2", cached: false });
    expect(calls).toBe(2);

    // Redirect on OAuth endpoint is rejected
    clearGoogleTokenCache();
    const redirected = await getGoogleAccessToken({
      serviceAccountJson: json,
      fetchImpl: async () =>
        new Response(null, { status: 302, headers: { location: "https://evil.example" } }),
      now: () => nowMs,
    });
    expect(redirected).toMatchObject({ ok: false, errorCode: "access_denied" });
  });
});

describe("Google Cloud Verify AI REST adapter & response mapping", () => {
  it("validates GCP project IDs strictly and builds the pinned global Verify AI URL", () => {
    expect(isValidGcpProjectId("slop-verify-test-01")).toBe(true);
    expect(isValidGcpProjectId("ab")).toBe(false);
    expect(isValidGcpProjectId("UpperCaseProject")).toBe(false);
    expect(isValidGcpProjectId("proj/../evil")).toBe(false);
    expect(buildGoogleVerifyAIUrl("proj/../evil")).toBeNull();
    expect(buildGoogleVerifyAIUrl("slop-verify-test-01")).toBe(
      "https://aiplatform.googleapis.com/v1/projects/slop-verify-test-01/locations/global/publishers/google/models/ai-content-detection:detectContent",
    );
  });

  it("chunk-encodes exact binary bytes to base64 across multi-chunk boundaries without corruption", () => {
    for (const length of [0, 1, 2, 3, 33, 30_719, 30_720, 30_721, 70_005]) {
      const sample = new Uint8Array(length);
      for (let i = 0; i < length; i += 1) sample[i] = (i * 37 + 13) & 0xff;
      const encoded = encodeBytesBase64(sample);
      const decodedBin = atob(encoded);
      expect(decodedBin.length).toBe(length);
      if (length > 0) {
        expect(decodedBin.charCodeAt(0)).toBe(sample[0]);
        expect(decodedBin.charCodeAt(length - 1)).toBe(sample[length - 1]);
      }
    }
    const body = buildGoogleVerifyAIRequestBody(PNG_BYTES, "image/png");
    expect(body?.content.parts[0].inlineData.mimeType).toBe("image/png");
    expect(body?.content.parts[0].inlineData.data).toBe(encodeBytesBase64(PNG_BYTES));
    expect(buildGoogleVerifyAIRequestBody(PNG_BYTES, "image/avif")).toBeNull();
  });

  it("maps documented Verify AI likelihood levels and C2PA manifests conservatively", () => {
    const mapped = mapGoogleVerifyAIResponse({
      aiGeneratedLikelihood: "VERY_HIGH",
      c2pa: [
        {
          outcome: "VALID_MANIFEST",
          manifest: {
            creationTypes: ["FULLY_GENAI_CREATION"],
            actions: ["CROPPED_USING_NON_GENAI_TOOLS"],
            signerOrganization: "Google LLC",
            signerCommonName: "Google AI Signer",
            claimGenerator: "Imagen/3.0",
            signTime: "2026-08-20T14:22:18Z",
          },
        },
      ],
      responseId: "resp-123",
      modelVersion: "ai-content-detection@001",
    });

    expect(mapped.ok).toBe(true);
    if (!mapped.ok) return;
    expect(mapped.findings).toHaveLength(2);

    // Statistical likelihood MUST NOT map as kind:"watermark" or validation:"trusted"
    expect(mapped.findings[0]).toMatchObject({
      kind: "unknown",
      technique: GOOGLE_VERIFY_AI_TECHNIQUE,
      detection: "detected",
      validation: "not_applicable",
      scope: "generation",
      aiRelated: true,
      model: "ai-content-detection@001",
      fieldPath: "aiGeneratedLikelihood:VERY_HIGH",
    });

    // VALID_MANIFEST stays valid_untrusted because issuing CA is not exposed by Verify AI
    expect(mapped.findings[1]).toMatchObject({
      kind: "c2pa",
      technique: "c2pa",
      detection: "detected",
      validation: "valid_untrusted",
      scope: "generation",
      aiRelated: true,
      issuer: "Google LLC (Google AI Signer)",
      model: "Imagen/3.0",
      generatedAt: "2026-08-20T14:22:18Z",
    });
  });

  it("maps LOW/VERY_LOW as not_detected without claiming human proof, real-life C2PA as capture, and never uses claimGenerator as issuer", () => {
    const mapped = mapGoogleVerifyAIResponse({
      aiGeneratedLikelihood: "VERY_LOW",
      c2pa: [
        {
          outcome: "VALID_MANIFEST",
          manifest: {
            creationTypes: ["REAL_LIFE_CAPTURE"],
            actions: ["CHANGED_ORIENTATION"],
            claimGenerator: "CameraFirmware/2.1",
          },
        },
        { outcome: "INVALID_MANIFEST" },
        { outcome: "NOT_DETECTED" },
      ],
      modelVersion: "ai-content-detection@001",
    });

    expect(mapped.ok).toBe(true);
    if (!mapped.ok) return;
    expect(mapped.findings[0]).toMatchObject({
      detection: "not_detected",
      aiRelated: false,
      fieldPath: "aiGeneratedLikelihood:VERY_LOW",
    });
    expect(mapped.findings[1]).toMatchObject({
      kind: "c2pa",
      validation: "valid_untrusted",
      scope: "capture",
      aiRelated: false,
      issuer: null,
      model: "CameraFirmware/2.1",
    });
    expect(mapped.findings[2]).toMatchObject({
      kind: "c2pa",
      detection: "detected",
      validation: "invalid",
      aiRelated: false,
    });
    expect(mapped.findings[3]).toMatchObject({
      kind: "c2pa",
      detection: "not_detected",
      validation: "not_present",
      aiRelated: false,
    });
  });

  it("handles MEDIUM, UNSPECIFIED, unknown enums, and malformed payloads safely", () => {
    const medium = mapGoogleVerifyAIResponse({ aiGeneratedLikelihood: "MEDIUM" });
    expect(medium.ok).toBe(true);
    if (medium.ok) {
      expect(medium.findings[0]).toMatchObject({
        detection: "detected",
        scope: "unknown",
        aiRelated: true,
        fieldPath: "aiGeneratedLikelihood:MEDIUM",
      });
    }

    const unspecified = mapGoogleVerifyAIResponse({
      aiGeneratedLikelihood: "AI_GENERATED_LIKELIHOOD_UNSPECIFIED",
      c2pa: [{ outcome: "FUTURE_OUTCOME" }],
    });
    expect(unspecified.ok).toBe(true);
    if (unspecified.ok) {
      expect(unspecified.findings[0]).toMatchObject({
        detection: "inconclusive",
        aiRelated: false,
      });
      expect(unspecified.findings[1]).toMatchObject({
        kind: "c2pa",
        detection: "inconclusive",
        validation: "incomplete",
      });
    }

    expect(mapGoogleVerifyAIResponse({})).toMatchObject({
      ok: false,
      errorCode: "malformed_response",
    });
    expect(mapGoogleVerifyAIResponse("not-json-object")).toMatchObject({
      ok: false,
      errorCode: "malformed_response",
    });
  });

  it("maps HTTP 400/403/404/429/503/504/3xx errors without leaking upstream bodies or tokens", async () => {
    const secretToken = "ya29.super-secret-bearer-token-never-leak";
    const statusExpectations: [number, string][] = [
      [400, "invalid_input"],
      [401, "access_denied"],
      [403, "access_denied"],
      [404, "access_denied"],
      [429, "rate_limited"],
      [503, "provider_error"],
      [504, "timeout"],
      [302, "provider_error"],
    ];

    for (const [status, expectedCode] of statusExpectations) {
      const outcome = await runGoogleVerifyAICheck({
        projectId: TEST_PROJECT_ID,
        accessToken: secretToken,
        bytes: PNG_BYTES,
        mediaType: "image/png",
        fetchImpl: async (url, init) => {
          expect(url).toContain(TEST_PROJECT_ID);
          expect((init.headers as Record<string, string>)["x-goog-user-project"]).toBe(
            TEST_PROJECT_ID,
          );
          return new Response(
            JSON.stringify({ error: { message: `INTERNAL_RAW_${secretToken}` } }),
            {
              status,
              headers: status === 429 ? { "retry-after": "15" } : undefined,
            },
          );
        },
      });
      expect(outcome.ok).toBe(false);
      if (!outcome.ok) {
        expect(outcome.errorCode).toBe(expectedCode);
        expect(outcome.message).not.toContain(secretToken);
        expect(outcome.message).not.toContain("INTERNAL_RAW");
        if (status === 429) expect(outcome.retryAfterMs).toBe(15_000);
      }
    }
  });
});

describe("Google Verify AI activation gating, /api/capabilities, and /api/check routing", () => {
  it("keeps Google Verify AI fail-closed until every production gate passes and never exposes secrets", async () => {
    const { json: saJson, privateKeyMarker } = await generateTestServiceAccount();
    const fullProdEnv: Env = {
      ENVIRONMENT: "production",
      ALLOWED_ORIGINS: PROD_ORIGIN,
      GOOGLE_PUBLIC_APPROVED: "true",
      GOOGLE_PROJECT_ID: TEST_PROJECT_ID,
      GOOGLE_SERVICE_ACCOUNT_JSON: saJson,
      GOOGLE_FEATURE_FLAG: "true",
      GOOGLE_DAILY_QUOTA: "25",
      TURNSTILE_SITE_KEY: TEST_TURNSTILE_SITE_KEY,
      TURNSTILE_SECRET_KEY: TEST_TURNSTILE_SECRET,
      QUOTA: quotaNamespace(),
      IP_RATE_LIMITER: allowAllRateLimiter(),
    };

    expect(assessGoogleActivation(fullProdEnv)).toEqual({
      available: true,
      reasonCode: null,
      missing: [],
    });

    // Bearer access token alone is NEVER accepted in production
    expect(
      assessGoogleActivation({
        ...fullProdEnv,
        GOOGLE_SERVICE_ACCOUNT_JSON: "",
        GOOGLE_ACCESS_TOKEN: "ya29.dev-only-token",
      }),
    ).toMatchObject({ available: false, reasonCode: "credential_missing" });

    // Local dev accepts GOOGLE_ACCESS_TOKEN cleanly
    expect(
      assessGoogleActivation({
        ENVIRONMENT: "development",
        GOOGLE_PROJECT_ID: TEST_PROJECT_ID,
        GOOGLE_ACCESS_TOKEN: "ya29.dev-only-token",
        GOOGLE_FEATURE_FLAG: "true",
        GOOGLE_DAILY_QUOTA: "10",
      }),
    ).toEqual({ available: true, reasonCode: null, missing: [] });

    // Capabilities advertises Google Verify AI when active without leaking keys or project IDs
    const capResp = await handleRequest(
      new Request(`${PROD_ORIGIN}/api/capabilities`),
      fullProdEnv,
    );
    expect(capResp.status).toBe(200);
    const capText = await capResp.text();
    expect(capText).not.toContain(privateKeyMarker);
    expect(capText).not.toContain(TEST_PROJECT_ID);
    expect(capText).not.toContain(TEST_TURNSTILE_SECRET);

    const cap = JSON.parse(capText) as RemoteCapabilities;
    expect(cap.checkers.find((c) => c.id === "google-watermark-check")).toMatchObject({
      available: true,
      techniques: ["ai-detection", "c2pa"],
    });
    expect(cap.turnstile).toEqual({ required: true, siteKey: TEST_TURNSTILE_SITE_KEY });
  });

  it("streams NDJSON results for POST /api/check with x-provider: google-watermark-check and enforces per-provider quota", async () => {
    const { json: saJson } = await generateTestServiceAccount();
    const env: Env = {
      ENVIRONMENT: "production",
      ALLOWED_ORIGINS: PROD_ORIGIN,
      GOOGLE_PUBLIC_APPROVED: "true",
      GOOGLE_PROJECT_ID: TEST_PROJECT_ID,
      GOOGLE_SERVICE_ACCOUNT_JSON: saJson,
      GOOGLE_FEATURE_FLAG: "true",
      GOOGLE_DAILY_QUOTA: "25",
      TURNSTILE_SITE_KEY: TEST_TURNSTILE_SITE_KEY,
      TURNSTILE_SECRET_KEY: TEST_TURNSTILE_SECRET,
      QUOTA: quotaNamespace(),
      IP_RATE_LIMITER: allowAllRateLimiter(),
    };

    let seenProviderId: string | null = null;
    let seenBytes: Uint8Array | null = null;

    const request = new Request(`${PROD_ORIGIN}/api/check`, {
      method: "POST",
      headers: {
        Origin: PROD_ORIGIN,
        "CF-Connecting-IP": "203.0.113.88",
        "x-provider": "google-watermark-check",
        "x-consent-policy": REMOTE_CONSENT_POLICY_VERSION,
        "x-scan-id": "scan-google-1",
        "content-type": "image/png",
        [TURNSTILE_TOKEN_HEADER]: "0.fresh-google-token",
      },
      body: PNG_BYTES.slice().buffer,
    });

    const response = await handleCheck(request, env, {
      verifyTurnstile: async () => ({ ok: true }),
      reserveQuota: async (_env, providerId) => {
        seenProviderId = providerId;
        return { ok: true };
      },
      runGoogleCheck: async (options) => {
        seenBytes = options.bytes;
        expect(options.projectId).toBe(TEST_PROJECT_ID);
        expect(options.accessToken).toBeUndefined(); // Never forwards dev bearer token in prod
        return mapGoogleVerifyAIResponse({
          aiGeneratedLikelihood: "HIGH",
          c2pa: [{ outcome: "NOT_DETECTED" }],
          modelVersion: "ai-content-detection@001",
        });
      },
    });

    expect(response.status).toBe(200);
    expect(seenProviderId).toBe("google-watermark-check");
    expect(seenBytes).toEqual(PNG_BYTES);

    const events = await readEvents(response);
    expect(events.map((e) => e.type)).toEqual(["started", "check_result", "complete"]);
    const checkResult = events[1];
    expect(checkResult?.type).toBe("check_result");
    if (checkResult?.type === "check_result") {
      expect(checkResult.result.checkerId).toBe("google-watermark-check");
      expect(checkResult.result.status).toBe("completed");
      expect(checkResult.result.findings[0]).toMatchObject({
        technique: GOOGLE_VERIFY_AI_TECHNIQUE,
        detection: "detected",
        aiRelated: true,
        fieldPath: "aiGeneratedLikelihood:HIGH",
      });
    }

    // Requesting an unactivated provider (OpenAI when only Google is enabled) fails closed with 503
    const openaiReq = new Request(`${PROD_ORIGIN}/api/check`, {
      method: "POST",
      headers: {
        Origin: PROD_ORIGIN,
        "CF-Connecting-IP": "203.0.113.88",
        "x-provider": "openai-provenance",
        "x-consent-policy": REMOTE_CONSENT_POLICY_VERSION,
        "x-scan-id": "scan-openai-disabled",
        "content-type": "image/png",
        [TURNSTILE_TOKEN_HEADER]: "0.fresh-token-2",
      },
      body: PNG_BYTES.slice().buffer,
    });
    const openaiResp = await handleCheck(openaiReq, env, {
      verifyTurnstile: async () => ({ ok: true }),
    });
    expect(openaiResp.status).toBe(503);
    expect(((await openaiResp.json()) as { error: string }).error).toBe("remote_checks_disabled");
  });
});
