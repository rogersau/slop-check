import type { Finding, RunStatus } from "./analysis";

export type HeadlineKind =
  | "ai-provenance"
  | "ai-related"
  | "credentials"
  | "unverified-credentials"
  | "no-signals"
  | "incomplete"
  | "review";

export type Headline = {
  kind: HeadlineKind;
  title: string;
  detail: string;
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
    detail:
      "A trusted signed record says AI was used to generate this image. That does not prove the depicted scene or event is accurate.",
  },
  "ai-related": {
    title: "Possible AI involvement",
    detail:
      "We found hints of AI in the image's details, but they aren't verified and are easy to fake. Treat this as a clue, not proof.",
  },
  credentials: {
    title: "Image history found",
    detail:
      "This image carries a digital record of where it came from or how it was made, and the record checks out. It doesn't prove the image is genuine or accurate.",
  },
  "unverified-credentials": {
    title: "Image history couldn't be verified",
    detail:
      "There is a digital record attached to this image, but it didn't fully pass our checks. That can mean missing information — not necessarily that someone tampered with it.",
  },
  "no-signals": {
    title: "No background information found",
    detail:
      "We didn't find a signed record or AI hints in this image. Many images have none, so this doesn't mean the image is original, real or human-made.",
  },
  incomplete: {
    title: "We couldn't finish checking",
    detail:
      "Something stopped the checks before they completed, so there is nothing reliable to report yet.",
  },
  review: {
    title: "Conflicting information found",
    detail:
      "Different parts of this image's history contradict each other. We're showing all of it rather than guessing which is right.",
  },
};

function headline(kind: HeadlineKind, overrides: Partial<Omit<Headline, "kind">> = {}): Headline {
  return { kind, ...HEADLINES[kind], ...overrides };
}

function pendingHeadline(): Headline {
  return headline("incomplete", {
    title: "Checks still running",
    detail: "The remaining checks may add more evidence. Any completed findings are shown below.",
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
      detail:
        "A trusted signed record says AI changed part of this image. That does not mean the entire image was AI-generated or that it is accurate.",
    });
  }
  if (trustedAi.some((finding) => finding.scope === "ingredient")) {
    return headline("ai-provenance", {
      title: "AI in source material",
      detail:
        "A trusted signed record identifies AI-related source material. That does not mean the entire image was AI-generated or that it is accurate.",
    });
  }
  if (providerWatermark) {
    return headline("ai-provenance", {
      title: "AI provenance found",
      detail:
        "A provider reported its AI watermark in this image. This supports AI involvement, but does not establish that the entire image was AI-generated or that it is accurate.",
    });
  }
  return headline("ai-provenance", {
    title: "AI provenance found",
    detail:
      "A trusted signed record reports AI involvement, but its scope is not identified here. That does not prove the image is accurate.",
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
      ? headline("credentials")
      : headline("credentials", {
          detail:
            "This image carries a signed digital record, but the signer is not confirmed by the current trust policy.",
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
