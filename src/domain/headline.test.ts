import { describe, expect, it } from "vite-plus/test";
import type { Finding, RunStatus } from "./analysis";
import {
  deriveHeadline,
  getHeadlineVerdictTone,
  summarizeCoverage,
  type CheckOutcome,
  type HeadlineKind,
} from "./headline";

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

const editMetadata = finding({
  kind: "metadata",
  technique: "png-text",
  validation: "not_applicable",
  scope: "edit",
  aiRelated: false,
  fieldPath: "png-text:Software",
});

const incompleteMetadata = finding({
  kind: "metadata",
  technique: "metadata-coverage",
  detection: "inconclusive",
  validation: "incomplete",
  scope: "unknown",
  aiRelated: false,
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

const trustedNonAiEdit = finding({
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "edit",
  aiRelated: false,
});

const untrustedNonAiClaim = finding({
  technique: "c2pa",
  validation: "valid_untrusted",
  scope: "unknown",
  aiRelated: false,
});

const invalidC2pa = finding({
  technique: "c2pa",
  detection: "detected",
  validation: "invalid",
  scope: "generation",
  aiRelated: true,
});

const incompleteC2pa = finding({
  technique: "c2pa",
  detection: "inconclusive",
  validation: "incomplete",
  scope: "unknown",
  aiRelated: false,
});

const absentC2pa = finding({
  technique: "c2pa",
  detection: "not_detected",
  validation: "not_present",
  scope: "unknown",
  aiRelated: false,
});

const remoteTrustedC2pa = finding({
  kind: "c2pa",
  technique: "c2pa",
  detection: "detected",
  validation: "trusted",
  scope: "generation",
  aiRelated: true,
  issuer: "OpenAI",
  summary: "OpenAI reports AI-generation Content Credentials (trusted).",
});

const remoteNotDetectedC2pa = finding({
  kind: "c2pa",
  technique: "c2pa",
  detection: "not_detected",
  validation: "not_present",
  scope: "unknown",
  aiRelated: false,
  summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
});

const remoteSynthidGeneration = finding({
  kind: "watermark",
  technique: "synthid",
  detection: "detected",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  summary: "OpenAI's SynthID watermark was detected.",
});

const remoteSynthidUnknown = finding({
  kind: "watermark",
  technique: "synthid",
  detection: "detected",
  validation: "not_applicable",
  scope: "unknown",
  aiRelated: true,
  summary: "OpenAI's SynthID watermark was detected.",
});

const remoteNotDetectedSynthid = finding({
  kind: "watermark",
  technique: "synthid",
  detection: "not_detected",
  validation: "not_applicable",
  scope: "unknown",
  aiRelated: false,
  summary: "OpenAI did not detect its SynthID watermark.",
});

const remoteInconclusiveSynthid = finding({
  kind: "watermark",
  technique: "synthid",
  detection: "inconclusive",
  validation: "not_applicable",
  scope: "unknown",
  aiRelated: false,
  summary: "OpenAI returned a SynthID result this app does not recognise.",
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

  it("flags a generation-scoped provider watermark contradicting a trusted capture claim for review", () => {
    const headline = deriveHeadline([
      outcome("local-c2pa", "completed", [trustedCapture]),
      outcome("local-metadata", "completed", []),
      outcome("openai-provenance", "completed", [remoteNotDetectedC2pa, remoteSynthidGeneration]),
    ]);
    expect(headline.kind).toBe("review");
    expect(headline.title).toBe("Conflicting information found");
  });

  it("reconciles local and remote provenance without downgrading trusted local credentials", () => {
    const localTrustedAiWithRemoteNegative = deriveHeadline([
      outcome("local-c2pa", "completed", [trustedAiClaim]),
      outcome("local-metadata", "completed", []),
      outcome("openai-provenance", "completed", [remoteNotDetectedC2pa, remoteNotDetectedSynthid]),
    ]);
    expect(localTrustedAiWithRemoteNegative.kind).toBe("ai-provenance");
    expect(localTrustedAiWithRemoteNegative.title).toBe("Made with AI");

    const localTrustedCaptureWithRemoteNegative = deriveHeadline([
      outcome("local-c2pa", "completed", [trustedCapture]),
      outcome("local-metadata", "completed", []),
      outcome("openai-provenance", "completed", [remoteNotDetectedC2pa, remoteNotDetectedSynthid]),
    ]);
    expect(localTrustedCaptureWithRemoteNegative.kind).toBe("credentials");
    expect(localTrustedCaptureWithRemoteNegative.title).toBe("Image history found");

    const localInvalidWithRemoteSynthid = deriveHeadline([
      outcome("local-c2pa", "completed", [invalidC2pa]),
      outcome("local-metadata", "completed", []),
      outcome("openai-provenance", "completed", [remoteNotDetectedC2pa, remoteSynthidGeneration]),
    ]);
    expect(localInvalidWithRemoteSynthid.kind).toBe("ai-provenance");
    expect(localInvalidWithRemoteSynthid.title).toBe("AI provenance found");

    const strippedWithRemoteSynthid = deriveHeadline([
      outcome("local-c2pa", "completed", [absentC2pa]),
      outcome("local-metadata", "completed", []),
      outcome("openai-provenance", "completed", [remoteNotDetectedC2pa, remoteSynthidGeneration]),
    ]);
    expect(strippedWithRemoteSynthid.kind).toBe("ai-provenance");
    expect(strippedWithRemoteSynthid.title).toBe("AI provenance found");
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
    expect(untrustedOnly.isUntrustedSigner).toBe(true);
    expect(untrustedOnly.verdictTone).toBe("caution");
    expect(getHeadlineVerdictTone(untrustedOnly)).toBe("caution");

    const trustedOnly = deriveHeadline([outcome("local-c2pa", "completed", [trustedCapture])]);
    expect(trustedOnly.isUntrustedSigner).toBe(false);
    expect(trustedOnly.verdictTone).toBe("verified");
    expect(getHeadlineVerdictTone(trustedOnly)).toBe("verified");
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

type LocalC2paKey =
  | "trusted-ai-generation"
  | "trusted-ai-edit"
  | "trusted-ai-ingredient"
  | "trusted-capture"
  | "trusted-non-ai-edit"
  | "valid-untrusted-ai"
  | "valid-untrusted-non-ai"
  | "invalid"
  | "incomplete"
  | "not-present"
  | "error";

type LocalMetadataKey = "none" | "ai-hint" | "edit-tool" | "incomplete" | "error";

type RemoteProviderKey =
  | "c2pa-trusted"
  | "synthid-detected"
  | "synthid-detected-unknown"
  | "not_detected"
  | "inconclusive"
  | "error"
  | "unavailable"
  | "cancelled"
  | "skipped";

const LOCAL_C2PA_CASES: Record<LocalC2paKey, CheckOutcome> = {
  "trusted-ai-generation": outcome("local-c2pa", "completed", [trustedAiClaim]),
  "trusted-ai-edit": outcome("local-c2pa", "completed", [trustedAiEdit]),
  "trusted-ai-ingredient": outcome("local-c2pa", "completed", [trustedAiIngredient]),
  "trusted-capture": outcome("local-c2pa", "completed", [trustedCapture]),
  "trusted-non-ai-edit": outcome("local-c2pa", "completed", [trustedNonAiEdit]),
  "valid-untrusted-ai": outcome("local-c2pa", "completed", [untrustedAiClaim]),
  "valid-untrusted-non-ai": outcome("local-c2pa", "completed", [untrustedNonAiClaim]),
  invalid: outcome("local-c2pa", "completed", [invalidC2pa]),
  incomplete: outcome("local-c2pa", "completed", [incompleteC2pa]),
  "not-present": outcome("local-c2pa", "completed", [absentC2pa]),
  error: outcome("local-c2pa", "error", [], "c2pa_check_failed"),
};

const LOCAL_METADATA_CASES: Record<LocalMetadataKey, CheckOutcome> = {
  none: outcome("local-metadata", "completed", []),
  "ai-hint": outcome("local-metadata", "completed", [aiMetadata]),
  "edit-tool": outcome("local-metadata", "completed", [editMetadata]),
  incomplete: outcome("local-metadata", "completed", [incompleteMetadata]),
  error: outcome("local-metadata", "error", [], "metadata_failed"),
};

const REMOTE_PROVIDER_CASES: Record<RemoteProviderKey, CheckOutcome> = {
  "c2pa-trusted": outcome("openai-provenance", "completed", [
    remoteTrustedC2pa,
    remoteNotDetectedSynthid,
  ]),
  "synthid-detected": outcome("openai-provenance", "completed", [
    remoteNotDetectedC2pa,
    remoteSynthidGeneration,
  ]),
  "synthid-detected-unknown": outcome("openai-provenance", "completed", [
    remoteNotDetectedC2pa,
    remoteSynthidUnknown,
  ]),
  not_detected: outcome("openai-provenance", "completed", [
    remoteNotDetectedC2pa,
    remoteNotDetectedSynthid,
  ]),
  inconclusive: outcome("openai-provenance", "completed", [
    remoteNotDetectedC2pa,
    remoteInconclusiveSynthid,
  ]),
  error: outcome("openai-provenance", "error", [], "provider_error"),
  unavailable: outcome("remote-providers", "unavailable", [], "not_included"),
  cancelled: outcome("openai-provenance", "cancelled", [], "cancelled"),
  skipped: outcome("openai-provenance", "skipped", [], null),
};

/**
 * Independent reconciliation specification for the exhaustive cross-checker
 * truth table. Precedence matches MVP.md and headline.ts:
 *   0. No completed checker -> "incomplete"
 *   1. Trusted capture + generation provenance (trusted C2PA generation OR
 *      generation-scoped provider watermark) -> "review"
 *   2. Trusted AI provenance OR any detected provider watermark -> "ai-provenance"
 *   3. Untrusted AI C2PA OR unsigned AI metadata -> "ai-related"
 *   4. Invalid or incomplete C2PA -> "unverified-credentials"
 *   5. Trusted or valid-untrusted non-AI C2PA -> "credentials"
 *   6. Any error/cancelled checker or inconclusive finding -> "incomplete"
 *   7. Otherwise -> "no-signals"
 */
function expectedTruthTableHeadline(
  c2pa: LocalC2paKey,
  meta: LocalMetadataKey,
  remote: RemoteProviderKey,
): HeadlineKind {
  const anyCompleted =
    c2pa !== "error" ||
    meta !== "error" ||
    remote === "c2pa-trusted" ||
    remote === "synthid-detected" ||
    remote === "synthid-detected-unknown" ||
    remote === "not_detected" ||
    remote === "inconclusive";
  if (!anyCompleted) return "incomplete";

  const hasTrustedCapture = c2pa === "trusted-capture";
  const hasGenerationProvenance =
    c2pa === "trusted-ai-generation" || remote === "c2pa-trusted" || remote === "synthid-detected";

  if (hasTrustedCapture && hasGenerationProvenance) return "review";

  const hasProvenanceAi =
    c2pa === "trusted-ai-generation" ||
    c2pa === "trusted-ai-edit" ||
    c2pa === "trusted-ai-ingredient" ||
    remote === "c2pa-trusted" ||
    remote === "synthid-detected" ||
    remote === "synthid-detected-unknown";
  if (hasProvenanceAi) return "ai-provenance";

  if (c2pa === "valid-untrusted-ai" || meta === "ai-hint") return "ai-related";

  if (c2pa === "invalid" || c2pa === "incomplete") return "unverified-credentials";

  if (
    c2pa === "trusted-capture" ||
    c2pa === "trusted-non-ai-edit" ||
    c2pa === "valid-untrusted-non-ai"
  ) {
    return "credentials";
  }

  if (
    c2pa === "error" ||
    meta === "error" ||
    meta === "incomplete" ||
    remote === "error" ||
    remote === "cancelled" ||
    remote === "inconclusive"
  ) {
    return "incomplete";
  }

  return "no-signals";
}

const TRUTH_TABLE_CASES: [LocalC2paKey, LocalMetadataKey, RemoteProviderKey, HeadlineKind][] = [];
for (const c2pa of Object.keys(LOCAL_C2PA_CASES) as LocalC2paKey[]) {
  for (const meta of Object.keys(LOCAL_METADATA_CASES) as LocalMetadataKey[]) {
    for (const remote of Object.keys(REMOTE_PROVIDER_CASES) as RemoteProviderKey[]) {
      TRUTH_TABLE_CASES.push([c2pa, meta, remote, expectedTruthTableHeadline(c2pa, meta, remote)]);
    }
  }
}

describe("cross-checker reconciliation truth table", () => {
  it("covers all 495 combinations of local C2PA x local metadata x remote provider states", () => {
    expect(TRUTH_TABLE_CASES).toHaveLength(11 * 5 * 9);
  });

  it.each(TRUTH_TABLE_CASES)(
    "reconciles localC2pa=%s + localMetadata=%s + remote=%s -> %s",
    (c2pa, meta, remote, expectedKind) => {
      const result = deriveHeadline([
        LOCAL_C2PA_CASES[c2pa],
        LOCAL_METADATA_CASES[meta],
        REMOTE_PROVIDER_CASES[remote],
      ]);

      expect(result.kind).toBe(expectedKind);
      if (expectedKind === "review") {
        expect(result.title).toBe("Conflicting information found");
      }
      if (c2pa === "trusted-capture" && remote === "synthid-detected-unknown") {
        expect(result.kind).toBe("ai-provenance");
        expect(result.title).toBe("AI provenance found");
      }
    },
  );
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
