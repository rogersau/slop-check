import { version } from "../../package.json";
import type { Finding } from "./analysis";
import type { EvidenceGuide } from "./evidenceGuide";
import type { CredentialCheck } from "./credentialChecks";
import type { RecordedHistory } from "./recordedHistory";
import type { CheckOutcome } from "./headline";
import { NEGATIVE_CAVEAT, type CoverageSummary, type Headline } from "./headline";
import type {
  FusionLayerId,
  FusionLayerStatus,
  SignalFusionSummary,
  SignalFusionTier,
} from "./signalFusion";

export const REPORT_SCHEMA_VERSION = 1;
export const APP_VERSION = version;

export type ReportInputMethod = "file" | "paste" | "url" | "example";

export type ReportImageFacts = {
  format: string;
  mime: string;
  width: number;
  height: number;
  bytes: number;
};

export type SanitisedLayerSummary = {
  id: FusionLayerId;
  title: string;
  status: FusionLayerStatus;
  badge: string;
  summary: string;
  caveat: string;
};

export type SanitisedSignalSummary = {
  tier: SignalFusionTier;
  title: string;
  subtitle: string;
  strengthLabel: string;
  caveat: string;
  layers: SanitisedLayerSummary[];
};

export type SanitisedReport = {
  schemaVersion: number;
  appVersion: string;
  generatedAt: string;
  scannedAt: string | null;
  inputMethod: ReportInputMethod;
  image: (ReportImageFacts & { sha256: string | null }) | null;
  headline: { kind: Headline["kind"]; title: string; detail: string };
  evidence: EvidenceGuide | null;
  signalSummary?: SanitisedSignalSummary;
  credentialChecks: CredentialCheck[];
  history: RecordedHistory | null;
  checks: {
    checkerId: string;
    label: string;
    status: CheckOutcome["status"];
    reason: string | null;
  }[];
  findings: Finding[];
  coverage: CoverageSummary;
  trustSnapshot: { retrievedAt: string; sha256: string };
  limitations: string[];
  caveats: string[];
};

export type ReportInput = {
  generatedAt: Date;
  scannedAt?: string | null;
  inputMethod: ReportInputMethod;
  image: ReportImageFacts | null;
  sha256: string | null;
  headline: Headline;
  evidence?: EvidenceGuide | null;
  signalSummary?: SignalFusionSummary | SanitisedSignalSummary | null;
  credentialChecks?: CredentialCheck[];
  history?: RecordedHistory | null;
  checks?: CheckOutcome[];
  findings: Finding[];
  coverage: CoverageSummary;
  limitations: string[];
  trustSnapshot: { retrievedAt: string; sha256: string };
};

/**
 * Explicitly allowlists multi-layer signal fusion fields so raw payloads,
 * filenames, source URLs, GPS coordinates, and prompts can never leak.
 */
export function sanitiseSignalSummary(
  summary: SignalFusionSummary | SanitisedSignalSummary,
): SanitisedSignalSummary {
  return {
    tier: summary.tier,
    title: summary.title,
    subtitle: summary.subtitle,
    strengthLabel: summary.strengthLabel,
    caveat: summary.caveat,
    layers: summary.layers.map((layer) => ({
      id: layer.id,
      title: layer.title,
      status: layer.status,
      badge: layer.badge,
      summary: layer.summary,
      caveat: layer.caveat,
    })),
  };
}

/**
 * Unifies Layer 1+2 headline and evidence guide with Layer 3/4 multi-layer
 * fusion when the Visual AI scan ran and flagged AI patterns or conflicted
 * with a camera credential, without elevating raw pixel anomalies alone.
 */
export function resolveUnifiedReportSummary(
  headline: Headline,
  evidence: EvidenceGuide | null,
  signalSummary: SanitisedSignalSummary | null | undefined,
): { headline: Headline; evidence: EvidenceGuide | null } {
  if (!signalSummary) {
    return { headline, evidence };
  }

  const visualLayer = signalSummary.layers.find((layer) => layer.id === "visual-model");
  const visualFlaggedAi = visualLayer?.status === "ai-clue";

  if (
    visualFlaggedAi &&
    headline.kind === "no-signals" &&
    (signalSummary.tier === "strong-ai-signals" || signalSummary.tier === "possible-ai-signals")
  ) {
    return {
      headline: {
        kind: "ai-related",
        title: signalSummary.title,
        detail: signalSummary.subtitle,
      },
      evidence: evidence
        ? {
            kind: "unverified-ai",
            strength: "limited",
            label: signalSummary.strengthLabel,
            explanation: signalSummary.subtitle,
            nextStep:
              "Visual and pixel checks are clues, not cryptographic proof. Look for the original source file if it matters.",
          }
        : null,
    };
  }

  if (visualFlaggedAi && headline.kind === "credentials" && signalSummary.tier === "conflicting") {
    return {
      headline: {
        kind: "review",
        title: signalSummary.title,
        detail: signalSummary.subtitle,
      },
      evidence: evidence
        ? {
            kind: "conflicting",
            strength: "conflicting",
            label: "Conflicting signals",
            explanation: signalSummary.subtitle,
            nextStep:
              "A verified camera record disagrees with the Visual AI scan. Review both findings and check the original source.",
          }
        : null,
    };
  }

  return { headline, evidence };
}

/**
 * Builds the downloadable report from an explicit allowlist of fields so that
 * filenames, full URLs, GPS, prompts and raw provider payloads can never leak
 * into it.
 */
export function buildSanitisedReport(input: ReportInput): SanitisedReport {
  const signalSummary = input.signalSummary
    ? sanitiseSignalSummary(input.signalSummary)
    : undefined;
  const rawEvidence: EvidenceGuide | null = input.evidence
    ? {
        kind: input.evidence.kind,
        strength: input.evidence.strength,
        label: input.evidence.label,
        explanation: input.evidence.explanation,
        nextStep: input.evidence.nextStep,
      }
    : null;
  const unified = resolveUnifiedReportSummary(
    {
      kind: input.headline.kind,
      title: input.headline.title,
      detail: input.headline.detail,
    },
    rawEvidence,
    signalSummary,
  );

  return {
    schemaVersion: REPORT_SCHEMA_VERSION,
    appVersion: APP_VERSION,
    generatedAt: input.generatedAt.toISOString(),
    scannedAt: input.scannedAt ?? null,
    inputMethod: input.inputMethod,
    image: input.image
      ? {
          format: input.image.format,
          mime: input.image.mime,
          width: input.image.width,
          height: input.image.height,
          bytes: input.image.bytes,
          sha256: input.sha256,
        }
      : null,
    credentialChecks: (input.credentialChecks ?? []).map((check) => ({
      id: check.id,
      label: check.label,
      status: check.status,
      explanation: check.explanation,
    })),
    history: input.history
      ? {
          verification: input.history.verification,
          disclosure: input.history.disclosure,
          entries: input.history.entries.map((entry) => ({
            label: entry.label,
            description: entry.description,
          })),
          omittedActions: input.history.omittedActions,
          sourceCount: input.history.sourceCount,
          aiSourceCount: input.history.aiSourceCount,
        }
      : null,
    headline: {
      kind: unified.headline.kind,
      title: unified.headline.title,
      detail: unified.headline.detail,
    },
    evidence: unified.evidence,
    ...(signalSummary ? { signalSummary } : {}),
    checks: (input.checks ?? []).map((check) => ({
      checkerId: check.checkerId,
      label: check.label,
      status: check.status,
      reason: check.reasonCode,
    })),
    findings: input.findings.map((finding) => ({
      kind: finding.kind,
      technique: finding.technique,
      detection: finding.detection,
      validation: finding.validation,
      scope: finding.scope,
      aiRelated: finding.aiRelated,
      issuer: finding.issuer,
      model: finding.model,
      generatedAt: finding.generatedAt,
      fieldPath: finding.fieldPath,
      summary: finding.summary,
    })),
    coverage: {
      completed: [...input.coverage.completed],
      failed: input.coverage.failed.map(({ label, reason }) => ({ label, reason })),
      unavailable: input.coverage.unavailable.map(({ label, reason }) => ({ label, reason })),
      notRun: [...input.coverage.notRun],
      ...(input.coverage.running ? { running: [...input.coverage.running] } : {}),
    },
    trustSnapshot: {
      retrievedAt: input.trustSnapshot.retrievedAt,
      sha256: input.trustSnapshot.sha256,
    },
    limitations: [...input.limitations],
    caveats: [
      NEGATIVE_CAVEAT,
      ...(input.inputMethod === "example"
        ? [
            "This is a synthetic example that demonstrates file evidence. It is not a known-source AI-generated image.",
          ]
        : []),
    ],
  };
}
