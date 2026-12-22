import { describe, expect, it } from "vite-plus/test";
import {
  assessOpenAIActivation,
  OPENAI_ACTIVATION,
  OPENAI_ACTIVATION_RECORD_PATH,
} from "../../worker/providers/activation";
import type { FetchLike, OpenAICheckOutcome, ProviderFinding } from "../../worker/providers/openai";
import {
  buildOpenAIFormData,
  mapOpenAIProvenanceResponse,
  OPENAI_PROVENANCE_URL,
  runOpenAICheck,
} from "../../worker/providers/openai";

const TEST_KEY = "test-key-not-a-real-credential";

const IMAGE_RESULTS = {
  object: "content_provenance_check",
  created_at: 1778000000,
  results: [
    {
      type: "c2pa",
      outcome: "detected",
      validation_state: "trusted",
      issuer: "OpenAI OpCo, LLC",
      model: "gpt-image",
      generated_at: "2026-07-27T18:34:12Z",
    },
    { type: "synthid", outcome: "not_detected", model: null, generated_at: null },
  ],
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function firstFinding(outcome: OpenAICheckOutcome): ProviderFinding {
  if (!outcome.ok) throw new Error(`expected a completed mapping, got ${outcome.errorCode}`);
  const [first] = outcome.findings;
  if (!first) throw new Error("expected at least one finding");
  return first;
}

function capture(response: Response): { fetchImpl: FetchLike; requests: { input: string; init: RequestInit }[] } {
  const requests: { input: string; init: RequestInit }[] = [];
  const fetchImpl: FetchLike = async (input, init) => {
    requests.push({ input, init });
    return response;
  };
  return { fetchImpl, requests };
}

describe("mapOpenAIProvenanceResponse", () => {
  it("maps separate C2PA and SynthID entries independently", () => {
    const outcome = mapOpenAIProvenanceResponse(IMAGE_RESULTS);
    if (!outcome.ok) throw new Error("expected a completed mapping");
    expect(outcome.findings).toHaveLength(2);

    const [c2pa, synthid] = outcome.findings;
    expect(c2pa).toMatchObject({
      kind: "c2pa",
      technique: "c2pa",
      detection: "detected",
      validation: "trusted",
      scope: "generation",
      aiRelated: true,
      issuer: "OpenAI OpCo, LLC",
      model: "gpt-image",
      generatedAt: "2026-07-27T18:34:12Z",
    });
    expect(synthid).toMatchObject({
      kind: "watermark",
      technique: "synthid",
      detection: "not_detected",
      validation: "not_applicable",
      aiRelated: false,
      model: null,
      generatedAt: null,
    });
  });

  it("keeps an omitted technique absent instead of reporting a negative", () => {
    const outcome = mapOpenAIProvenanceResponse({
      object: "content_provenance_check",
      created_at: 1,
      results: [{ type: "c2pa", outcome: "not_detected", validation_state: "not_present" }],
    });
    if (!outcome.ok) throw new Error("expected a completed mapping");
    expect(outcome.findings).toHaveLength(1);
    expect(firstFinding(outcome).technique).toBe("c2pa");
  });

  it("maps each C2PA validation state and treats a missing state as incomplete", () => {
    const states = [
      ["valid", "valid_untrusted"],
      ["invalid", "invalid"],
      ["not_present", "not_present"],
    ] as const;
    for (const [state, expected] of states) {
      const outcome = mapOpenAIProvenanceResponse({
        object: "content_provenance_check",
        created_at: 1,
        results: [{ type: "c2pa", outcome: "not_detected", validation_state: state }],
      });
      expect(firstFinding(outcome).validation).toBe(expected);
    }

    const incomplete = mapOpenAIProvenanceResponse({
      object: "content_provenance_check",
      created_at: 1,
      results: [{ type: "c2pa", outcome: "not_detected" }],
    });
    expect(firstFinding(incomplete).validation).toBe("incomplete");
    expect(firstFinding(incomplete).detection).toBe("not_detected");
  });

  it("turns an unrecognised outcome into an inconclusive finding, never a negative", () => {
    const outcome = mapOpenAIProvenanceResponse({
      object: "content_provenance_check",
      created_at: 1,
      results: [{ type: "synthid", outcome: "maybe", model: null, generated_at: null }],
    });
    if (!outcome.ok) throw new Error("expected a completed mapping");
    expect(firstFinding(outcome).detection).toBe("inconclusive");
    expect(firstFinding(outcome).aiRelated).toBe(false);
    expect(outcome.limitations.join(" ")).toContain("unrecognised result outcome");
  });

  it("turns an unrecognised result type into an inconclusive finding", () => {
    const outcome = mapOpenAIProvenanceResponse({
      object: "content_provenance_check",
      created_at: 1,
      results: [{ type: "future-mark", outcome: "detected" }],
    });
    if (!outcome.ok) throw new Error("expected a completed mapping");
    expect(firstFinding(outcome)).toMatchObject({
      kind: "unknown",
      technique: "future-mark",
      detection: "detected",
      aiRelated: false,
      validation: "incomplete",
    });
  });

  it("rejects malformed envelopes as adapter errors", () => {
    const invalid: unknown[] = [
      null,
      [],
      {},
      { object: "other", created_at: 1, results: [] },
      { object: "content_provenance_check", created_at: "soon", results: [] },
      { object: "content_provenance_check", created_at: 1, results: "none" },
      { object: "content_provenance_check", created_at: 1, results: [{ type: 42 }] },
      { object: "content_provenance_check", created_at: 1, results: [{ type: "c2pa", outcome: "detected", model: 42 }] },
      {
        object: "content_provenance_check",
        created_at: 1,
        results: Array.from({ length: 17 }, () => ({ type: "c2pa", outcome: "not_detected" })),
      },
    ];
    for (const payload of invalid) {
      const outcome = mapOpenAIProvenanceResponse(payload);
      expect(outcome.ok).toBe(false);
      if (!outcome.ok) expect(outcome.errorCode).toBe("malformed_response");
    }
  });
});

describe("buildOpenAIFormData", () => {
  it("preserves the exact received bytes with the verified media type", async () => {
    const bytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3]);
    const form = buildOpenAIFormData(bytes, "image/png");
    expect(form).not.toBeNull();

    const file = form?.get("file");
    expect(file).toBeInstanceOf(File);
    const part = file as File;
    expect(part.type).toBe("image/png");
    expect(new Uint8Array(await part.arrayBuffer())).toEqual(bytes);
  });

  it("rejects media types the provider does not document", () => {
    expect(buildOpenAIFormData(new Uint8Array([1]), "image/gif")).toBeNull();
    expect(buildOpenAIFormData(new Uint8Array([1]), "application/octet-stream")).toBeNull();
  });
});

describe("runOpenAICheck", () => {
  it("refuses to send without a credential", async () => {
    const fetchImpl: FetchLike = () => {
      throw new Error("fetch must not run without a credential");
    };
    const outcome = await runOpenAICheck({
      apiKey: "  ",
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      fetchImpl,
    });
    expect(outcome.ok).toBe(false);
    if (!outcome.ok) expect(outcome.errorCode).toBe("activation_missing");
  });

  it("refuses unsupported media types before contacting the provider", async () => {
    const fetchImpl: FetchLike = () => {
      throw new Error("fetch must not run for unsupported media");
    };
    const outcome = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/gif",
      fetchImpl,
    });
    expect(outcome.ok).toBe(false);
    if (!outcome.ok) expect(outcome.errorCode).toBe("invalid_input");
  });

  it("posts the original bytes to the fixed endpoint with the binding credential", async () => {
    const bytes = new Uint8Array([1, 2, 3, 4, 5]);
    const original = bytes.slice();
    const captured = capture(jsonResponse(IMAGE_RESULTS));
    const outcome = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes,
      mediaType: "image/webp",
      fetchImpl: captured.fetchImpl,
    });

    expect(outcome.ok).toBe(true);
    expect(captured.requests).toHaveLength(1);
    const request = captured.requests[0];
    if (!request) throw new Error("expected a captured request");
    expect(request.input).toBe(OPENAI_PROVENANCE_URL);
    expect(request.input).toBe("https://api.openai.com/v1/content_provenance_checks");
    expect(request.init.method).toBe("POST");
    expect(request.init.redirect).toBe("manual");

    const headers = request.init.headers as Record<string, string>;
    expect(headers.authorization).toBe(`Bearer ${TEST_KEY}`);
    expect(headers.accept).toBe("application/json");

    const form = request.init.body as FormData;
    expect(form).toBeInstanceOf(FormData);
    const part = form.get("file") as File;
    expect(part.type).toBe("image/webp");
    expect(new Uint8Array(await part.arrayBuffer())).toEqual(original);
    expect(bytes).toEqual(original);
  });

  it("maps documented HTTP failures without leaking upstream bodies", async () => {
    const cases = [
      [400, "invalid_input"],
      [401, "access_denied"],
      [403, "access_denied"],
      [404, "access_denied"],
      [429, "rate_limited"],
      [302, "provider_error"],
      [500, "provider_error"],
      [503, "provider_error"],
    ] as const;

    for (const [status, expected] of cases) {
      const captured = capture(jsonResponse({ error: { message: "upstream detail" } }, status));
      const outcome = await runOpenAICheck({
        apiKey: TEST_KEY,
        bytes: new Uint8Array([1]),
        mediaType: "image/png",
        fetchImpl: captured.fetchImpl,
      });
      expect(outcome.ok).toBe(false);
      if (!outcome.ok) {
        expect(outcome.errorCode).toBe(expected);
        expect(outcome.httpStatus).toBe(status);
        expect(outcome.message).not.toContain("upstream detail");
      }
      expect(JSON.stringify(outcome)).not.toContain(TEST_KEY);
    }
  });

  it("reads a bounded Retry-After on rate limiting", async () => {
    const captured = capture(
      new Response(JSON.stringify({}), {
        status: 429,
        headers: { "content-type": "application/json", "retry-after": "2" },
      }),
    );
    const outcome = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      fetchImpl: captured.fetchImpl,
    });
    expect(outcome.ok).toBe(false);
    if (!outcome.ok) expect(outcome.retryAfterMs).toBe(2000);
  });

  it("treats unreadable and oversized responses as adapter errors", async () => {
    const unreadable = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      fetchImpl: capture(jsonResponse("<html>not json</html>")).fetchImpl,
    });
    expect(unreadable.ok).toBe(false);
    if (!unreadable.ok) expect(unreadable.errorCode).toBe("malformed_response");

    const oversized = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      fetchImpl: capture(jsonResponse("x".repeat(70_000))).fetchImpl,
    });
    expect(oversized.ok).toBe(false);
    if (!oversized.ok) expect(oversized.errorCode).toBe("malformed_response");
  });

  it("distinguishes its own deadline timeout from caller cancellation", async () => {
    const hangingFetch: FetchLike = (_input, init) =>
      new Promise((_resolve, reject) => {
        const signal = init.signal;
        if (!signal) return;
        if (signal.aborted) {
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), {
          once: true,
        });
      });

    const timedOut = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      deadlineMs: 5,
      fetchImpl: hangingFetch,
    });
    expect(timedOut.ok).toBe(false);
    if (!timedOut.ok) expect(timedOut.errorCode).toBe("timeout");

    const controller = new AbortController();
    const pending = runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      deadlineMs: 10_000,
      signal: controller.signal,
      fetchImpl: hangingFetch,
    });
    controller.abort();
    const cancelled = await pending;
    expect(cancelled.ok).toBe(false);
    if (!cancelled.ok) expect(cancelled.errorCode).toBe("cancelled");
  });

  it("reports an unreachable provider as a network error", async () => {
    const outcome = await runOpenAICheck({
      apiKey: TEST_KEY,
      bytes: new Uint8Array([1]),
      mediaType: "image/png",
      fetchImpl: () => Promise.reject(new TypeError("connection refused")),
    });
    expect(outcome.ok).toBe(false);
    if (!outcome.ok) expect(outcome.errorCode).toBe("network_error");
  });
});

describe("assessOpenAIActivation", () => {
  it("stays closed outside local development even with every binding present", () => {
    const assessment = assessOpenAIActivation({
      OPENAI_API_KEY: TEST_KEY,
      OPENAI_FEATURE_FLAG: "true",
      OPENAI_DAILY_QUOTA: "50",
    });
    expect(OPENAI_ACTIVATION.approved).toBe(true);
    expect(OPENAI_ACTIVATION.scope).toBe("local-development");
    expect(OPENAI_ACTIVATION_RECORD_PATH).toBe("docs/provider-validation/openai.md");
    expect(assessment.available).toBe(false);
    expect(assessment.reasonCode).toBe("public_activation_not_approved");
    expect(assessment.missing).toEqual(["public_activation_not_approved"]);
  });

  it("requires credential, flag and positive quota in development", () => {
    const env = {
      ENVIRONMENT: "development",
      OPENAI_API_KEY: TEST_KEY,
      OPENAI_FEATURE_FLAG: "true",
      OPENAI_DAILY_QUOTA: "50",
    };
    expect(assessOpenAIActivation(env)).toEqual({ available: true, reasonCode: null, missing: [] });

    expect(assessOpenAIActivation({ ...env, OPENAI_API_KEY: "" }).reasonCode).toBe(
      "credential_missing",
    );
    expect(assessOpenAIActivation({ ...env, OPENAI_FEATURE_FLAG: "false" }).reasonCode).toBe(
      "feature_flag_disabled",
    );
    expect(assessOpenAIActivation({ ...env, OPENAI_DAILY_QUOTA: "0" }).reasonCode).toBe(
      "quota_not_configured",
    );
    expect(assessOpenAIActivation({ ...env, OPENAI_DAILY_QUOTA: "many" }).reasonCode).toBe(
      "quota_not_configured",
    );
  });
});
