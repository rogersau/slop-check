export type RunStatus =
  | "queued"
  | "running"
  | "completed"
  | "skipped"
  | "unavailable"
  | "error"
  | "cancelled";

export type EvidenceKind = "c2pa" | "watermark" | "metadata" | "unknown";

export type Detection = "detected" | "not_detected" | "inconclusive";

export type CredentialValidation =
  | "trusted"
  | "valid_untrusted"
  | "invalid"
  | "not_present"
  | "incomplete"
  | "not_applicable";

export type FindingScope = "generation" | "edit" | "ingredient" | "capture" | "unknown";

export type Finding = {
  kind: EvidenceKind;
  technique: string;
  detection: Detection;
  validation: CredentialValidation;
  scope: FindingScope;
  /** True only when the evidence explicitly concerns AI generation or AI modification. */
  aiRelated: boolean;
  issuer: string | null;
  model: string | null;
  generatedAt: string | null;
  fieldPath: string | null;
  summary: string;
};

export type CheckResult = {
  scanId: string;
  checkerId: string;
  location: "browser" | "provider";
  status: RunStatus;
  findings: Finding[];
  reasonCode: string | null;
  durationMs: number;
  limitations: string[];
};
