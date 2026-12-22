import { describe, expect, it } from "vite-plus/test";
import type { Finding } from "../../shared/analysis";
import { REMOTE_CONSENT_POLICY_VERSION, type RemoteEvent } from "../../shared/remote";
import type { CheckDependencies } from "../../worker/check";
import { handleCheck } from "../../worker/check";
import type { Env } from "../../worker/env";
import type { OpenAICheckOutcome } from "../../worker/providers/openai";

const ORIGIN = "https://image-provenance.example";
const TEST_KEY = "test-key-not-real";

const DEV_ENV: Env = {
  ENVIRONMENT: "development",
  OPENAI_API_KEY: TEST_KEY,
  OPENAI_FEATURE_FLAG: "true",
  OPENAI_DAILY_QUOTA: "20",
};

// 33-byte PNG header: signature, IHDR chunk with 2x3 dimensions. Enough for
// the shared container validation used server-side.
const PNG_BYTES = new Uint8Array([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 0,
  2, 0, 0, 0, 3, 8, 6, 0, 0, 0, 0, 0, 0, 0,
]);

const FINDING: Finding = {
  kind: "c2pa",
  technique: "c2pa",
  detection: "detected",
  validation: "trusted",
  scope: "generation",
  aiRelated: true,
  issuer: "OpenAI OpCo, LLC",
  model: null,
  generatedAt: null,
  fieldPath: null,
  summary: "OpenAI reports AI-generation Content Credentials (trusted).",
};

type RequestOptions = {
  env?: Env;
  method?: string;
  origin?: string | null;
  provider?: string | null;
  consent?: string | null;
  scanId?: string | null;
  contentType?: string | null;
  body?: Uint8Array | null;
  deps?: Partial<CheckDependencies>;
};

async function post(options: RequestOptions = {}): Promise<Response> {
  const headers = new Headers();
  if (options.origin !== null) headers.set("Origin", options.origin ?? ORIGIN);
  if (options.provider !== null) headers.set("x-provider", options.provider ?? "openai-provenance");
  if (options.consent !== null) {
    headers.set("x-consent-policy", options.consent ?? REMOTE_CONSENT_POLICY_VERSION);
  }
  if (options.scanId !== null) headers.set("x-scan-id", options.scanId ?? "scan-1");
  if (options.contentType !== null) headers.set("content-type", options.contentType ?? "image/png");

  const request = new Request(`${ORIGIN}/api/check`, {
    method: options.method ?? "POST",
    headers,
    body:
      options.method === "GET" || options.body === null
        ? undefined
        : (options.body ?? PNG_BYTES).slice().buffer,
  });

  const deps: Partial<CheckDependencies> = {
    reserveQuota: async () => ({ ok: true }),
    ...options.deps,
  };
  return handleCheck(request, options.env ?? DEV_ENV, deps);
}

async function readEvents(response: Response): Promise<RemoteEvent[]> {
  const text = new TextDecoder().decode(await response.arrayBuffer());
  return text
    .trim()
    .split("\n")
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as RemoteEvent);
}

const SUCCESS: OpenAICheckOutcome = {
  ok: true,
  httpStatus: 200,
  findings: [FINDING],
  limitations: ["A not-detected result does not prove the image is human-made or unmodified."],
};

describe("POST /api/check", () => {
  it("fails closed outside local development without reading the image", async () => {
    let called = false;
    const response = await post({
      env: { OPENAI_API_KEY: TEST_KEY, OPENAI_FEATURE_FLAG: "true", OPENAI_DAILY_QUOTA: "20" },
      deps: {
        runProviderCheck: async () => {
          called = true;
          return SUCCESS;
        },
      },
    });
    expect(response.status).toBe(503);
    const body = (await response.json()) as { error: string };
    expect(body.error).toBe("remote_checks_disabled");
    expect(called).toBe(false);
  });

  it("rejects a forged origin, wrong method and unknown provider", async () => {
    const forged = await post({ origin: "https://evil.example" });
    expect(forged.status).toBe(403);

    const wrongMethod = await post({ method: "GET" });
    expect(wrongMethod.status).toBe(405);

    const unknownProvider = await post({ provider: "microsoft-provenance" });
    expect(unknownProvider.status).toBe(400);
    const body = (await unknownProvider.json()) as { error: string };
    expect(body.error).toBe("invalid_provider");
  });

  it("requires the current consent policy, a valid scan id and a supported type", async () => {
    const staleConsent = await post({ consent: "2026-01-01" });
    expect(staleConsent.status).toBe(400);
    expect(((await staleConsent.json()) as { error: string }).error).toBe("consent_required");

    const badScanId = await post({ scanId: "contains spaces!" });
    expect(badScanId.status).toBe(400);
    expect(((await badScanId.json()) as { error: string }).error).toBe("invalid_scan_id");

    const badType = await post({ contentType: "image/gif" });
    expect(badType.status).toBe(415);
    expect(((await badType.json()) as { error: string }).error).toBe("unsupported_media_type");
  });

  it("rejects malformed images and oversized bodies before reserving quota", async () => {
    let quotaCalls = 0;
    const malformed = await post({
      body: new Uint8Array([1, 2, 3, 4]),
      deps: {
        reserveQuota: async () => {
          quotaCalls += 1;
          return { ok: true };
        },
      },
    });
    expect(malformed.status).toBe(400);
    expect(((await malformed.json()) as { error: string }).error).toBe("invalid_image");
    expect(quotaCalls).toBe(0);

    const oversized = await post({ body: new Uint8Array(10 * 1024 * 1024 + 1) });
    expect(oversized.status).toBe(413);
  });

  it("fails before contacting the provider when the quota is exhausted or unavailable", async () => {
    let called = false;
    const runProviderCheck: CheckDependencies["runProviderCheck"] = async () => {
      called = true;
      return SUCCESS;
    };

    const exhausted = await post({
      deps: { runProviderCheck, reserveQuota: async () => ({ ok: false, reason: "quota_exhausted" }) },
    });
    expect(exhausted.status).toBe(429);
    expect(((await exhausted.json()) as { error: string }).error).toBe("quota_exhausted");

    const unavailable = await post({
      deps: { runProviderCheck, reserveQuota: async () => ({ ok: false, reason: "quota_unavailable" }) },
    });
    expect(unavailable.status).toBe(503);
    expect(((await unavailable.json()) as { error: string }).error).toBe("quota_unavailable");
    expect(called).toBe(false);
  });

  it("streams started, result and complete with the original bytes", async () => {
    let capturedBytes: Uint8Array | null = null;
    const response = await post({
      deps: {
        runProviderCheck: async (options) => {
          capturedBytes = options.bytes;
          return SUCCESS;
        },
      },
    });

    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("application/x-ndjson");
    expect(response.headers.get("cache-control")).toBe("no-store");

    const events = await readEvents(response);
    expect(events.map((event) => event.type)).toEqual(["started", "check_result", "complete"]);
    expect(events.map((event) => event.sequence)).toEqual([1, 2, 3]);
    expect(events.every((event) => event.scanId === "scan-1")).toBe(true);

    const result = events[1];
    if (result?.type !== "check_result") throw new Error("expected a check_result event");
    expect(result.result).toMatchObject({
      checkerId: "openai-provenance",
      location: "provider",
      status: "completed",
      reasonCode: null,
    });
    expect(result.result.findings).toEqual([FINDING]);
    expect(capturedBytes).toEqual(PNG_BYTES);
  });

  it("reports provider failures as errors, never as negative findings", async () => {
    const response = await post({
      deps: {
        runProviderCheck: async () => ({
          ok: false,
          httpStatus: 429,
          errorCode: "rate_limited",
          message: "The provider rate limit was reached; retry later with fresh consent and quota.",
          retryAfterMs: 2000,
        }),
      },
    });

    const events = await readEvents(response);
    const result = events[1];
    if (result?.type !== "check_result") throw new Error("expected a check_result event");
    expect(result.result.status).toBe("error");
    expect(result.result.reasonCode).toBe("rate_limited");
    expect(result.result.findings).toEqual([]);
    expect(events[2]?.type).toBe("complete");
  });

  it("aborts the provider when the response reader is cancelled", async () => {
    const signals: AbortSignal[] = [];
    let finish: (outcome: OpenAICheckOutcome) => void = () => {};
    const pending = new Promise<OpenAICheckOutcome>((resolve) => {
      finish = resolve;
    });
    const response = await post({
      deps: {
        runProviderCheck: async ({ signal }) => {
          signals.push(signal);
          return pending;
        },
      },
    });
    const reader = response.body!.getReader();
    try {
      await reader.read();
      expect(signals).toHaveLength(1);
      expect(signals[0]?.aborted).toBe(false);
      await reader.cancel();
      expect(signals[0]?.aborted).toBe(true);
    } finally {
      finish(SUCCESS);
      reader.releaseLock();
    }
  });

  it("reports cancellation distinctly", async () => {
    const response = await post({
      deps: {
        runProviderCheck: async () => ({
          ok: false,
          httpStatus: null,
          errorCode: "cancelled",
          message: "The check was cancelled.",
          retryAfterMs: null,
        }),
      },
    });
    const events = await readEvents(response);
    const result = events[1];
    if (result?.type !== "check_result") throw new Error("expected a check_result event");
    expect(result.result.status).toBe("cancelled");
    expect(result.result.findings).toEqual([]);
  });

  it("never reflects the credential or raw upstream text to the client", async () => {
    const response = await post({
      deps: {
        runProviderCheck: async () => ({
          ok: false,
          httpStatus: 400,
          errorCode: "invalid_input",
          message: "The provider rejected the file as malformed or unsupported.",
          retryAfterMs: null,
        }),
      },
    });
    const text = new TextDecoder().decode(await response.arrayBuffer());
    expect(text).not.toContain(TEST_KEY);
    expect(text).not.toContain("upstream detail");
  });
});
