import packageJson from "../../package.json";
import type { Finding } from "./analysis";
import type { EvidenceGuide } from "./evidenceGuide";
import type { CredentialCheck } from "./credentialChecks";
import type { RecordedHistory } from "./recordedHistory";
import type { CheckOutcome } from "./headline";
import { NEGATIVE_CAVEAT, type CoverageSummary, type Headline } from "./headline";

export const REPORT_SCHEMA_VERSION = 1;
export const APP_VERSION = packageJson.version;

export type ReportInputMethod = "file" | "paste" | "url" | "example";

export type ReportImageFacts = {
  format: string;
  mime: string;
  width: number;
  height: number;
  bytes: number;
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
  credentialChecks?: CredentialCheck[];
  history?: RecordedHistory | null;
  checks?: CheckOutcome[];
  findings: Finding[];
  coverage: CoverageSummary;
  limitations: string[];
  trustSnapshot: { retrievedAt: string; sha256: string };
};

/**
 * Builds the downloadable report from an explicit allowlist of fields so that
 * filenames, full URLs, GPS, prompts and raw provider payloads can never leak
 * into it.
 */
export function buildSanitisedReport(input: ReportInput): SanitisedReport {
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
      kind: input.headline.kind,
      title: input.headline.title,
      detail: input.headline.detail,
    },
    evidence: input.evidence
      ? {
          kind: input.evidence.kind,
          strength: input.evidence.strength,
          label: input.evidence.label,
          explanation: input.evidence.explanation,
          nextStep: input.evidence.nextStep,
        }
      : null,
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
