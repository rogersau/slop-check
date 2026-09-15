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
  it("reports AI provenance only for trusted AI evidence", () => {
    expect(deriveHeadline([outcome("local-c2pa", "completed", [trustedAiClaim])]).kind).toBe(
      "ai-provenance",
    );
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
