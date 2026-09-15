import type { LocalCheckReport } from "../analysis/protocol";
import { metadataFindings } from "../analysis/metadataRules";
import type { Finding } from "./analysis";
import type { CheckOutcome } from "./headline";

export const REMOTE_UNAVAILABLE_REASON = "No provider checks are enabled in this build.";

export type LocalEvidence = {
  outcomes: CheckOutcome[];
  findings: Finding[];
};

/**
 * Builds the check outcome list from the local worker report. A failed adapter
 * stays a failure and never becomes a negative finding.
 */
export function localEvidence(local: LocalCheckReport): LocalEvidence {
  const c2paFindings = local.c2pa?.findings ?? [];
  const metadata = local.metadata ? metadataFindings(local.metadata) : [];

  const outcomes: CheckOutcome[] = [
    {
      checkerId: "local-c2pa",
      label: "Local C2PA",
      status: local.c2paError ? "error" : "completed",
      reasonCode: local.c2paError,
      findings: c2paFindings,
    },
    {
      checkerId: "local-metadata",
      label: "Local metadata",
      status: local.metadataError ? "error" : "completed",
      reasonCode: local.metadataError,
      findings: metadata,
    },
    {
      checkerId: "remote-providers",
      label: "Provider checks",
      status: "unavailable",
      reasonCode: REMOTE_UNAVAILABLE_REASON,
      findings: [],
    },
  ];

  return { outcomes, findings: outcomes.flatMap((outcome) => outcome.findings) };
}
