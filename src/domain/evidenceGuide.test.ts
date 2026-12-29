import { describe, expect, it } from "vite-plus/test";
import type { Finding, RunStatus } from "./analysis";
import { deriveEvidenceGuide, getEvidenceVerdictTone } from "./evidenceGuide";
import type { CheckOutcome } from "./headline";

function finding(overrides: Partial<Finding> = {}): Finding {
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
    summary: "Test finding.",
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

describe("deriveEvidenceGuide", () => {
  it("labels trusted AI provenance as strong evidence", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [
        finding({
          technique: "c2pa.actions",
          validation: "trusted",
          aiRelated: true,
          scope: "generation",
        }),
      ]),
    ]);

    expect(result).toMatchObject({ kind: "trusted-ai", strength: "strong" });
    expect(result.label).toBe("Trusted AI provenance");
    expect(result.explanation).toMatch(/generate this image/i);
    expect(`${result.explanation} ${result.nextStep}`).not.toMatch(/%/);
  });

  it("keeps AI ingredient scope from implying the whole image was generated", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [
        finding({
          technique: "c2pa.actions",
          validation: "trusted",
          aiRelated: true,
          scope: "ingredient",
        }),
      ]),
    ]);

    expect(result.kind).toBe("trusted-ai");
    expect(result.explanation).toMatch(/source ingredient/i);
    expect(result.explanation).toMatch(/whole final image was AI-generated/i);
  });

  it("labels unsigned or untrusted AI details as a limited clue", () => {
    const result = deriveEvidenceGuide([
      outcome("local-metadata", "completed", [
        finding({ kind: "metadata", technique: "png-text", aiRelated: true, scope: "edit" }),
      ]),
    ]);

    expect(result).toMatchObject({ kind: "unverified-ai", strength: "limited" });
    expect(result.explanation).toMatch(/changed|copied/i);
  });

  it("labels a provider-only watermark separately from a trusted signed claim", () => {
    const result = deriveEvidenceGuide([
      outcome("openai-provenance", "completed", [
        finding({
          kind: "watermark",
          technique: "synthid",
          validation: "not_applicable",
          aiRelated: true,
        }),
      ]),
    ]);

    expect(result).toMatchObject({ kind: "provider-ai", strength: "strong" });
    expect(result.label).toBe("Provider AI signal");
    expect(result.explanation).toMatch(/provider check/i);
    expect(result.explanation).not.toMatch(/trusted signed record/i);
  });

  it("keeps an unknown-scope provider signal separate from a camera capture", () => {
    const result = deriveEvidenceGuide([
      outcome("openai-provenance", "completed", [
        finding({
          kind: "watermark",
          technique: "synthid",
          validation: "not_applicable",
          aiRelated: true,
          scope: "unknown",
        }),
        finding({ validation: "trusted", scope: "capture" }),
      ]),
    ]);

    expect(result.kind).toBe("provider-ai");
    expect(result.explanation).toMatch(/does not identify which part/i);
  });

  it("distinguishes a trusted non-AI credential", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [finding({ validation: "trusted", scope: "capture" })]),
    ]);

    expect(result).toMatchObject({
      kind: "trusted-credentials",
      strength: "supporting",
      isUntrustedSigner: false,
      verdictTone: "verified",
    });
    expect(getEvidenceVerdictTone(result)).toBe("verified");
    expect(result.explanation).toMatch(/camera capture/i);
    expect(result.explanation).toMatch(/does not establish AI/i);
  });

  it("distinguishes a valid record whose signer is not trusted", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [
        finding({ validation: "valid_untrusted", scope: "capture" }),
      ]),
    ]);

    expect(result).toMatchObject({
      kind: "untrusted-credentials",
      strength: "limited",
      isUntrustedSigner: true,
      verdictTone: "caution",
    });
    expect(getEvidenceVerdictTone(result)).toBe("caution");
    expect(result.label).toMatch(/signer/i);
    expect(result.explanation).toMatch(/outside the current trust policy/i);
  });

  it("labels invalid or incomplete credentials as unable to verify", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [finding({ validation: "invalid" })]),
    ]);

    expect(result).toMatchObject({ kind: "invalid-or-incomplete", strength: "incomplete" });
    expect(result.explanation).toMatch(/does not establish tampering/i);
  });

  it("keeps no signals separate from an incomplete scan", () => {
    const noSignals = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [
        finding({ detection: "not_detected", validation: "not_present" }),
      ]),
    ]);
    const incomplete = deriveEvidenceGuide([
      outcome("local-c2pa", "error", [], "worker_error"),
      outcome("local-metadata", "unavailable", [], "not available"),
    ]);

    expect(noSignals).toMatchObject({ kind: "no-signals", strength: "none" });
    expect(incomplete).toMatchObject({ kind: "incomplete", strength: "incomplete" });
    expect(incomplete.explanation).toMatch(/did not finish/i);
    expect(noSignals.nextStep).toMatch(/not proof/i);
  });

  it("labels the existing review headline as conflicting", () => {
    const trustedAi = finding({
      technique: "c2pa.actions",
      validation: "trusted",
      aiRelated: true,
      scope: "generation",
    });
    const trustedCapture = finding({
      technique: "c2pa.actions",
      validation: "trusted",
      scope: "capture",
    });
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "completed", [trustedAi, trustedCapture]),
    ]);

    expect(result).toMatchObject({ kind: "conflicting", strength: "conflicting" });
    expect(result.nextStep).toMatch(/review/i);
  });

  it("does not call a partial scan a clean negative result", () => {
    const result = deriveEvidenceGuide([
      outcome("local-c2pa", "error", [], "worker_error"),
      outcome("local-metadata", "unavailable", [], "not available"),
    ]);

    expect(result).toMatchObject({ kind: "incomplete", strength: "incomplete" });
    expect(result.label).toBe("Checks incomplete");
    expect(result.explanation).toMatch(/did not finish/i);
  });
});
