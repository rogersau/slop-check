import { describe, expect, it } from "vite-plus/test";
import type { Finding, RunStatus } from "./analysis";
import { deriveHeadline, summarizeCoverage, type CheckOutcome } from "./headline";

function finding(overrides: Partial<Finding>): Finding {
  return {
    kind: "c2pa",
    technique: "c2pa",
    detection: "detected",
    validation: "not_applicable",
    scope: "unknown",
    aiRelated: false,
    issuer: null,
    model: null,
    generatedAt: null,
    fieldPath: null,
    summary: "test finding",
    ...overrides,
  };
}

function outcome(
  checkerId: string,
  status: RunStatus,
  findings: Finding[] = [],
  reasonCode: string | null = null,
): CheckOutcome {
  return { checkerId, label: checkerId, status, reasonCode, findings };
}

const aiMetadata = finding({
  kind: "metadata",
  technique: "png-text",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  fieldPath: "png-text:Software",
});

const trustedAiClaim = finding({
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "generation",
  aiRelated: true,
});

const trustedAiEdit = finding({
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "edit",
  aiRelated: true,
});

const trustedAiIngredient = finding({
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "ingredient",
  aiRelated: true,
});

const untrustedAiClaim = finding({
  technique: "c2pa.actions",
  validation: "valid_untrusted",
  scope: "generation",
  aiRelated: true,
});

const trustedCapture = finding({
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "capture",
});

describe("deriveHeadline", () => {
  it("does not present a pending or failed credentials check as a clean negative", () => {
    for (const status of ["running", "error", "cancelled"] as const) {
      expect(
        deriveHeadline([outcome("local-c2pa", status), outcome("local-metadata", "completed", [])])
          .kind,
      ).toBe("incomplete");
    }
    expect(
      deriveHeadline([outcome("local-c2pa", "running"), outcome("local-metadata", "error")]).title,
    ).toBe("Checks still running");
  });

  it("keeps an unfamiliar inconclusive result separate from no signals", () => {
    expect(
      deriveHeadline([
        outcome("provider", "completed", [finding({ kind: "unknown", detection: "inconclusive" })]),
      ]).kind,
    ).toBe("incomplete");
  });
  it("reports AI provenance only for trusted AI evidence", () => {
    expect(deriveHeadline([outcome("local-c2pa", "completed", [trustedAiClaim])]).kind).toBe(
      "ai-provenance",
    );
  });

  it("treats a provider-reported watermark as AI provenance", () => {
    expect(
      deriveHeadline([
        outcome("openai-provenance", "completed", [
          finding({
            kind: "watermark",
            technique: "synthid",
            validation: "not_applicable",
            aiRelated: true,
          }),
        ]),
      ]).kind,
    ).toBe("ai-provenance");
  });

  it("does not call a trusted AI edit or ingredient a capture contradiction", () => {
    const edit = deriveHeadline([
      outcome("local-c2pa", "completed", [trustedAiEdit, trustedCapture]),
    ]);
    const ingredient = deriveHeadline([
      outcome("local-c2pa", "completed", [trustedAiIngredient, trustedCapture]),
    ]);
    expect(edit.kind).toBe("ai-provenance");
    expect(edit.title).toBe("AI editing found");
    expect(edit.detail).toMatch(/changed part/i);
    expect(ingredient.kind).toBe("ai-provenance");
    expect(ingredient.title).toBe("AI in source material");
    expect(ingredient.detail).toMatch(/source material/i);
  });

  it("does not call an unknown-scope provider signal a capture contradiction", () => {
    const headline = deriveHeadline([
      outcome("openai-provenance", "completed", [
        finding({
          kind: "watermark",
          technique: "synthid",
          validation: "not_applicable",
          aiRelated: true,
          scope: "unknown",
        }),
        trustedCapture,
      ]),
    ]);
    expect(headline.kind).toBe("ai-provenance");
    expect(headline.title).toBe("AI provenance found");
    expect(headline.detail).toMatch(/AI watermark/i);
    expect(headline.detail).toMatch(/entire image/i);
  });

  it("reports AI-related information for untrusted or unsigned AI evidence", () => {
    expect(deriveHeadline([outcome("local-c2pa", "completed", [untrustedAiClaim])]).kind).toBe(
      "ai-related",
    );
    expect(deriveHeadline([outcome("local-metadata", "completed", [aiMetadata])]).kind).toBe(
      "ai-related",
    );
  });

  it("reports Content Credentials for validated non-AI credentials", () => {
    expect(deriveHeadline([outcome("local-c2pa", "completed", [trustedCapture])]).kind).toBe(
      "credentials",
    );
    expect(
      deriveHeadline([
        outcome("local-c2pa", "completed", [
          finding({ technique: "c2pa", validation: "valid_untrusted" }),
          trustedCapture,
        ]),
      ]).kind,
    ).toBe("credentials");

    const untrustedOnly = deriveHeadline([
      outcome("local-c2pa", "completed", [
        finding({ technique: "c2pa", validation: "valid_untrusted" }),
      ]),
    ]);
    expect(untrustedOnly.detail).toMatch(/signer is not confirmed/i);
    expect(untrustedOnly.detail).not.toMatch(/record checks out/i);
  });

  it("reports unverified credentials for invalid or incomplete manifests", () => {
    expect(
      deriveHeadline([
        outcome("local-c2pa", "completed", [finding({ technique: "c2pa", validation: "invalid" })]),
      ]).kind,
    ).toBe("unverified-credentials");
    expect(
      deriveHeadline([
        outcome("local-c2pa", "completed", [
          finding({ technique: "c2pa", detection: "inconclusive", validation: "incomplete" }),
        ]),
      ]).kind,
    ).toBe("unverified-credentials");
  });

  it("does not promote AI assertions from an invalid signature", () => {
    expect(
      deriveHeadline([
        outcome("local-c2pa", "completed", [
          finding({
            technique: "c2pa.actions",
            validation: "invalid",
            scope: "generation",
            aiRelated: true,
          }),
        ]),
      ]).kind,
    ).toBe("unverified-credentials");
  });

  it("reports no supported signals when completed checks found none", () => {
    expect(
      deriveHeadline([
        outcome("local-c2pa", "completed", [
          finding({ technique: "c2pa", detection: "not_detected", validation: "not_present" }),
        ]),
        outcome("local-metadata", "completed", []),
      ]).kind,
    ).toBe("no-signals");
  });

  it("reports incomplete when no meaningful check completed", () => {
    expect(
      deriveHeadline([
        outcome("local-c2pa", "error", [], "c2pa_check_failed"),
        outcome("remote-providers", "unavailable", [], "none enabled"),
      ]).kind,
    ).toBe("incomplete");
  });

  it("flags contradictory trusted claims for review", () => {
    expect(
      deriveHeadline([outcome("local-c2pa", "completed", [trustedAiClaim, trustedCapture])]).kind,
    ).toBe("review");
  });

  it("keeps negatives from failed checkers out of the headline", () => {
    expect(
      deriveHeadline([
        outcome("local-c2pa", "error", [], "worker_terminated"),
        outcome("local-metadata", "completed", [aiMetadata]),
      ]).kind,
    ).toBe("ai-related");
  });

  it("does not let a remote error replace local results", () => {
    expect(
      deriveHeadline([
        outcome("local-metadata", "completed", [aiMetadata]),
        outcome("openai-provenance", "error", [], "The provider failed."),
      ]).kind,
    ).toBe("ai-related");
  });
});

describe("summarizeCoverage", () => {
  it("separates completed, failed, unavailable and not-run checks", () => {
    const coverage = summarizeCoverage([
      outcome("local-c2pa", "completed"),
      outcome("local-metadata", "error", [], "parse_failed"),
      outcome("remote-providers", "unavailable", [], "none enabled"),
      outcome("extra", "skipped"),
    ]);
    expect(coverage.completed).toEqual(["local-c2pa"]);
    expect(coverage.failed).toEqual([{ label: "local-metadata", reason: "parse_failed" }]);
    expect(coverage.unavailable).toEqual([{ label: "remote-providers", reason: "none enabled" }]);
    expect(coverage.notRun).toEqual(["extra"]);
  });
});
