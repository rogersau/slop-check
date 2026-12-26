import type { LocalCheckReport } from "../analysis/protocol";
import { metadataFindings } from "../analysis/metadataRules";
import type { Finding } from "./analysis";
import type { CheckOutcome } from "./headline";
import type { RemoteCapabilities } from "../../shared/remote";
import type { RemoteScanState } from "./scan";

export const REMOTE_UNAVAILABLE_REASON = "Not included in this version.";
export const REMOTE_UNKNOWN_REASON = "Availability could not be checked. Local checks still work.";

export type LocalEvidence = {
  outcomes: CheckOutcome[];
  findings: Finding[];
};

/**
 * Builds the check outcome list from the local worker report. A failed adapter
 * stays a failure and never becomes a negative finding.
 */
function remoteFailureReason(reasonCode: string | null): string {
  const reasons: Record<string, string> = {
    access_denied: "The provider denied access to this check.",
    rate_limited: "The provider is limiting requests right now.",
    provider_error: "The provider could not complete the check.",
    malformed_response: "The provider returned an unreadable result.",
    timeout: "The provider took too long to respond.",
    cancelled: "The additional check was cancelled.",
    network_error: "The provider could not be reached.",
    invalid_input: "The provider could not use this image.",
    activation_missing: "The provider is not activated for this environment.",
    turnstile_required: "Human verification is required before sending.",
    turnstile_failed: "Human verification did not pass.",
    turnstile_replayed: "Human verification expired or was already used.",
    turnstile_unavailable: "Human verification is temporarily unavailable.",
    rate_limiter_unavailable: "Request limiting is temporarily unavailable.",
  };
  return (reasonCode && reasons[reasonCode]) ?? "The provider check did not complete.";
}

function watermarkFindings(local: LocalCheckReport): Finding[] {
  const hits = local.watermarks?.hits ?? [];
  return hits.map((hit) => ({
    // Open and stealth watermarks are non-cryptographic local clues, not authoritative
    // provider provenance, so they map as unverified local detections (never provider SynthID).
    kind: "metadata" as const,
    technique: hit.technique,
    detection: "detected" as const,
    validation: "not_applicable" as const,
    scope: "generation" as const,
    aiRelated: hit.aiRelated,
    issuer: null,
    model: null,
    generatedAt: null,
    fieldPath: hit.matchedPayload ? `${hit.technique}:${hit.matchedPayload}` : hit.variant,
    summary: hit.summary,
  }));
}

const SUPPORTED_REMOTE_CHECKER_IDS = new Set(["openai-provenance", "google-watermark-check"]);

function defaultRemoteLabel(checkerId: string): string {
  if (checkerId === "openai-provenance") return "OpenAI";
  if (checkerId === "google-watermark-check") return "Google Verify AI";
  return checkerId;
}

export function localEvidence(
  local: LocalCheckReport,
  capabilities: RemoteCapabilities | null = null,
  remote: RemoteScanState | null = null,
): LocalEvidence {
  const c2paFindings = local.c2pa?.findings ?? [];
  const metadata = local.metadata ? metadataFindings(local.metadata) : [];
  if (local.metadata && (local.metadata.limitsHit.length > 0 || local.metadata.skippedReason)) {
    metadata.push({
      kind: "metadata",
      technique: "metadata-coverage",
      detection: "inconclusive",
      validation: "incomplete",
      scope: "unknown",
      aiRelated: false,
      issuer: null,
      model: null,
      generatedAt: null,
      fieldPath: null,
      summary: "Some embedded file details could not be read. Metadata coverage is incomplete.",
    });
  }
  const availableCheckers =
    capabilities?.checkers.filter(
      (checker) =>
        checker.kind === "remote" &&
        checker.available &&
        SUPPORTED_REMOTE_CHECKER_IDS.has(checker.id),
    ) ?? [];
  const remoteOutcomes: CheckOutcome[] =
    availableCheckers.length > 0
      ? availableCheckers.map((checker) => {
          const provider = capabilities?.consent.providers.find((item) => item.id === checker.id);
          const matchesRemote =
            remote !== null &&
            (remote.checkerId === checker.id ||
              (availableCheckers.length === 1 && remote.checkerId === null));
          const activeRemote = matchesRemote ? remote : null;
          return {
            checkerId: checker.id,
            label: provider?.label ?? defaultRemoteLabel(checker.id),
            status:
              activeRemote?.status === "running"
                ? "running"
                : activeRemote?.status === "completed"
                  ? "completed"
                  : activeRemote?.status === "error"
                    ? "error"
                    : activeRemote?.status === "cancelled"
                      ? "cancelled"
                      : "skipped",
            reasonCode:
              activeRemote?.status === "error" || activeRemote?.status === "cancelled"
                ? remoteFailureReason(activeRemote.reasonCode)
                : null,
            findings: activeRemote?.status === "completed" ? activeRemote.findings : [],
          };
        })
      : [
          {
            checkerId: "remote-providers",
            label: "Extra services",
            status: "unavailable",
            reasonCode: capabilities === null ? REMOTE_UNKNOWN_REASON : REMOTE_UNAVAILABLE_REASON,
            findings: [],
          },
        ];

  const outcomes: CheckOutcome[] = [
    {
      checkerId: "local-c2pa",
      label: "Content Credentials",
      status: local.c2paError ? "error" : local.c2pa ? "completed" : "running",
      reasonCode: local.c2paError,
      findings: c2paFindings,
    },
    {
      checkerId: "local-metadata",
      label: "File details",
      status: local.metadataError ? "error" : local.metadata ? "completed" : "running",
      reasonCode: local.metadataError,
      findings: metadata,
    },
    ...(local.watermarks && local.watermarks.checked.length > 0
      ? [
          {
            checkerId: "local-watermarks",
            label: "Open watermarks",
            status: "completed" as const,
            reasonCode: null,
            findings: watermarkFindings(local),
          },
        ]
      : []),
    ...remoteOutcomes,
  ];

  return { outcomes, findings: outcomes.flatMap((outcome) => outcome.findings) };
}
