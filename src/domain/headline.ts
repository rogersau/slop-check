import type { Finding, RunStatus } from "./analysis";

export type HeadlineKind =
  | "ai-provenance"
  | "ai-related"
  | "credentials"
  | "unverified-credentials"
  | "no-signals"
  | "incomplete"
  | "review";

export type VerdictTone = "ai" | "verified" | "caution" | "neutral" | "conflict";

export type Headline = {
  kind: HeadlineKind;
  title: string;
  detail: string;
  /** True when a signed record is present but its signer is not confirmed by the trust list. */
  isUntrustedSigner?: boolean;
  /** Semantic color tone so unverified/untrusted signers style as amber caution, never green. */
  verdictTone?: VerdictTone;
};

export type CoverageSummary = {
  completed: string[];
  failed: { label: string; reason: string }[];
  unavailable: { label: string; reason: string }[];
  notRun: string[];
  running?: string[];
};

export type CheckOutcome = {
  checkerId: string;
  label: string;
  status: RunStatus;
  reasonCode: string | null;
  findings: Finding[];
};

export const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";

const HEADLINES: Record<HeadlineKind, { title: string; detail: string }> = {
  "ai-provenance": {
    title: "Made with AI",
    detail: "A trusted signed record says AI generated this image.",
  },
  "ai-related": {
    title: "Possible AI involvement",
    detail: "Unverified AI clues found in file details. Easy to edit — treat as a lead, not proof.",
  },
  credentials: {
    title: "Image history found",
    detail: "Verified digital record found. Doesn't prove the scene is real.",
  },
  "unverified-credentials": {
    title: "Image history couldn't be verified",
    detail: "A digital record is attached, but verification failed. Doesn't prove tampering.",
  },
  "no-signals": {
    title: "No background information found",
    detail: "No signed record or AI metadata found. Doesn't prove it's human-made.",
  },
  incomplete: {
    title: "We couldn't finish checking",
    detail: "Checks stopped before finishing.",
  },
  review: {
    title: "Conflicting information found",
    detail: "Parts of this image's history contradict each other.",
  },
};

const DEFAULT_HEADLINE_TONE: Record<HeadlineKind, VerdictTone> = {
  "ai-provenance": "ai",
  "ai-related": "ai",
  credentials: "verified",
  "unverified-credentials": "caution",
  "no-signals": "neutral",
  incomplete: "caution",
  review: "conflict",
};

export function getHeadlineVerdictTone(headlineValue: Headline): VerdictTone {
  if (headlineValue.verdictTone) return headlineValue.verdictTone;
  if (headlineValue.kind === "credentials" && headlineValue.isUntrustedSigner) {
    return "caution";
  }
  return DEFAULT_HEADLINE_TONE[headlineValue.kind];
}

function headline(kind: HeadlineKind, overrides: Partial<Omit<Headline, "kind">> = {}): Headline {
  const verdictTone =
    overrides.verdictTone ??
    (kind === "credentials" && overrides.isUntrustedSigner
      ? "caution"
      : DEFAULT_HEADLINE_TONE[kind]);
  return { kind, ...HEADLINES[kind], verdictTone, ...overrides };
}

function pendingHeadline(): Headline {
  return headline("incomplete", {
    title: "Checks still running",
    detail: "Completed findings appear below.",
  });
}

export function summarizeCoverage(outcomes: CheckOutcome[]): CoverageSummary {
  const coverage: CoverageSummary = {
    completed: [],
    failed: [],
    unavailable: [],
    notRun: [],
    running: [],
  };
  for (const outcome of outcomes) {
    if (outcome.status === "completed") {
      coverage.completed.push(outcome.label);
    } else if (outcome.status === "unavailable") {
      coverage.unavailable.push({
        label: outcome.label,
        reason: outcome.reasonCode ?? "not available",
      });
    } else if (outcome.status === "error") {
      coverage.failed.push({ label: outcome.label, reason: outcome.reasonCode ?? "failed" });
    } else if (outcome.status === "running") {
      coverage.running?.push(outcome.label);
    } else {
      coverage.notRun.push(outcome.label);
    }
  }
  return coverage;
}

function credentialFindings(findings: Finding[]): Finding[] {
  return findings.filter((finding) => finding.kind === "c2pa");
}

function aiProvenanceHeadline(findings: Finding[], providerWatermark: boolean): Headline {
  const trustedAi = findings.filter(
    (finding) =>
      finding.aiRelated && finding.detection === "detected" && finding.validation === "trusted",
  );

  if (trustedAi.some((finding) => finding.scope === "generation")) {
    return headline("ai-provenance");
  }
  if (trustedAi.some((finding) => finding.scope === "edit")) {
    return headline("ai-provenance", {
      title: "AI editing found",
      detail: "A trusted record says AI changed part of this image (not necessarily all of it).",
    });
  }
  if (trustedAi.some((finding) => finding.scope === "ingredient")) {
    return headline("ai-provenance", {
      title: "AI in source material",
      detail:
        "A trusted record lists AI source material (doesn't mean the whole image is AI-generated).",
    });
  }
  if (providerWatermark) {
    return headline("ai-provenance", {
      title: "AI provenance found",
      detail:
        "A provider detected its AI watermark (doesn't prove the entire image is AI-generated).",
    });
  }
  return headline("ai-provenance", {
    title: "AI provenance found",
    detail: "A trusted signed record notes AI involvement.",
  });
}

export function deriveHeadline(outcomes: CheckOutcome[]): Headline {
  const completed = outcomes.filter((outcome) => outcome.status === "completed");
  const findings = completed.flatMap((outcome) => outcome.findings);
  const pending = outcomes.some(
    (outcome) => outcome.status === "running" || outcome.status === "queued",
  );

  if (completed.length === 0) {
    return pending ? pendingHeadline() : headline("incomplete");
  }

  const aiEvidence = findings.filter(
    (finding) =>
      finding.aiRelated &&
      finding.detection === "detected" &&
      finding.validation !== "invalid" &&
      finding.validation !== "incomplete",
  );
  const trustedAi = aiEvidence.filter((finding) => finding.validation === "trusted");
  const providerWatermarks = findings.filter(
    (finding) =>
      finding.kind === "watermark" &&
      finding.detection === "detected" &&
      finding.aiRelated &&
      finding.validation === "not_applicable",
  );
  const providerWatermark = providerWatermarks.length > 0;
  const trustedCapture = findings.some(
    (finding) =>
      finding.detection === "detected" &&
      finding.scope === "capture" &&
      finding.validation === "trusted",
  );
  const trustedGeneration =
    trustedAi.some((finding) => finding.scope === "generation") ||
    providerWatermarks.some((finding) => finding.scope === "generation");

  const provenanceAi = trustedAi.length > 0 || providerWatermark;

  if (trustedGeneration && trustedCapture) {
    return headline("review");
  }

  if (provenanceAi) {
    return aiProvenanceHeadline(findings, providerWatermark);
  }
  if (aiEvidence.length > 0) {
    return headline("ai-related");
  }

  const credentials = credentialFindings(findings);
  const unverified = credentials.filter(
    (finding) =>
      finding.detection !== "not_detected" &&
      (finding.validation === "invalid" || finding.validation === "incomplete"),
  );
  if (unverified.length > 0) {
    return headline("unverified-credentials");
  }

  const established = credentials.filter(
    (finding) =>
      finding.detection !== "not_detected" &&
      (finding.validation === "trusted" || finding.validation === "valid_untrusted"),
  );
  if (established.length > 0) {
    const trustedRecord = established.some((finding) => finding.validation === "trusted");
    return trustedRecord
      ? headline("credentials", { isUntrustedSigner: false, verdictTone: "verified" })
      : headline("credentials", {
          detail: "Signed record found, but the signer is not confirmed by the trust list.",
          isUntrustedSigner: true,
          verdictTone: "caution",
        });
  }

  const detections = findings.filter(
    (finding) =>
      finding.detection === "detected" && (finding.kind === "c2pa" || finding.kind === "watermark"),
  );
  if (pending) {
    return pendingHeadline();
  }
  if (
    outcomes.some((outcome) => outcome.status === "error" || outcome.status === "cancelled") ||
    findings.some((finding) => finding.detection === "inconclusive")
  ) {
    return headline("incomplete");
  }
  if (detections.length === 0) {
    return headline("no-signals");
  }

  return headline("incomplete");
}
