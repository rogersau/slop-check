import packageJson from "../../package.json";
import type { Finding } from "./analysis";
import { NEGATIVE_CAVEAT, type CoverageSummary, type Headline } from "./headline";

export const REPORT_SCHEMA_VERSION = 1;
export const APP_VERSION = packageJson.version;

export type ReportInputMethod = "file" | "paste" | "url";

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
  inputMethod: ReportInputMethod;
  image: (ReportImageFacts & { sha256: string | null }) | null;
  headline: { kind: Headline["kind"]; title: string };
  findings: Finding[];
  coverage: CoverageSummary;
  trustSnapshot: { retrievedAt: string; sha256: string };
  limitations: string[];
  caveats: string[];
};

export type ReportInput = {
  generatedAt: Date;
  inputMethod: ReportInputMethod;
  image: ReportImageFacts | null;
  sha256: string | null;
  headline: Headline;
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
    headline: { kind: input.headline.kind, title: input.headline.title },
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
    coverage: input.coverage,
    trustSnapshot: {
      retrievedAt: input.trustSnapshot.retrievedAt,
      sha256: input.trustSnapshot.sha256,
    },
    limitations: [...input.limitations],
    caveats: [NEGATIVE_CAVEAT],
  };
}
