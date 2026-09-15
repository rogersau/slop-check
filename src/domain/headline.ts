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
    title: "AI provenance found",
    detail:
      "A supported mechanism explicitly records AI generation or modification. This is provenance evidence, not a guarantee about the depicted event.",
  },
  "ai-related": {
    title: "AI-related information found",
    detail:
      "AI-related evidence is present but its origin is not verified. Treat it as a hint, not confirmed origin.",
  },
  credentials: {
    title: "Content Credentials found",
    detail:
      "Validated credentials were found without sufficient AI-generation evidence. This is not proof that an image is unaltered or human-made.",
  },
  "unverified-credentials": {
    title: "Credentials could not be verified",
    detail:
      "A credential is present but did not validate completely. This is not an accusation of tampering.",
  },
  "no-signals": {
    title: "No supported provenance signals found",
    detail:
      "Completed checks found no supported provenance signals. Absence of provenance is not evidence of absence.",
  },
  incomplete: {
    title: "Checks incomplete",
    detail: "No meaningful check completed, so nothing can be concluded from this scan.",
  },
  review: {
    title: "Findings need review",
    detail:
      "Evidence appears inconsistent. The underlying claims are shown below without choosing one.",
  },
};

function headline(kind: HeadlineKind): Headline {
  return { kind, ...HEADLINES[kind] };
}

export function summarizeCoverage(outcomes: CheckOutcome[]): CoverageSummary {
  const coverage: CoverageSummary = { completed: [], failed: [], unavailable: [], notRun: [] };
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
    } else {
      coverage.notRun.push(outcome.label);
    }
  }
  return coverage;
}

function credentialFindings(findings: Finding[]): Finding[] {
  return findings.filter((finding) => finding.kind === "c2pa");
}

export function deriveHeadline(outcomes: CheckOutcome[]): Headline {
  const completed = outcomes.filter((outcome) => outcome.status === "completed");
  const findings = completed.flatMap((outcome) => outcome.findings);

  if (completed.length === 0) {
    return headline("incomplete");
  }

  const aiEvidence = findings.filter(
    (finding) =>
      finding.aiRelated &&
      finding.detection === "detected" &&
      finding.validation !== "invalid" &&
      finding.validation !== "incomplete",
  );
  const trustedAi = aiEvidence.filter((finding) => finding.validation === "trusted");
  const trustedCapture = findings.some(
    (finding) => finding.scope === "capture" && finding.validation === "trusted",
  );

  if (trustedAi.length > 0 && trustedCapture) {
    return headline("review");
  }

  if (trustedAi.length > 0) {
    return headline("ai-provenance");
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
    return headline("credentials");
  }

  const detections = findings.filter(
    (finding) =>
      finding.detection === "detected" && (finding.kind === "c2pa" || finding.kind === "watermark"),
  );
  if (detections.length === 0) {
    return headline("no-signals");
  }

  return headline("incomplete");
}
