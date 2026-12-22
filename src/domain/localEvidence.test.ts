import { describe, expect, it } from "vite-plus/test";
import { localEvidence } from "./localEvidence";
import type { LocalCheckReport } from "../analysis/protocol";
import type { RemoteCapabilities } from "../../shared/remote";
import { initialRemoteState, type RemoteScanState } from "./scan";

const emptyLocal: LocalCheckReport = {
  c2pa: null,
  c2paError: null,
  metadata: null,
  metadataError: null,
};

const capabilities: RemoteCapabilities = {
  schemaVersion: 1,
  generatedAt: "2026-09-15T00:00:00Z",
  documentationReviewedAt: "2026-09-15",
  checkers: [
    {
      id: "openai-provenance",
      kind: "remote",
      available: true,
      reasonCode: null,
      techniques: ["c2pa", "synthid"],
    },
  ],
  turnstile: { required: false, siteKey: null },
  consent: {
    policyVersion: "policy",
    providers: [
      {
        id: "openai-provenance",
        label: "OpenAI",
        disclosure: "Disclosure",
      },
    ],
  },
};

function remote(overrides: Partial<RemoteScanState>): RemoteScanState {
  return { ...initialRemoteState, ...overrides };
}

describe("localEvidence", () => {
  it("marks truncated or unsupported metadata as inconclusive rather than absent", () => {
    const evidence = localEvidence({
      ...emptyLocal,
      metadata: { entries: [], limitsHit: ["entry limit reached"], skippedReason: null },
    });
    expect(evidence.findings).toContainEqual(
      expect.objectContaining({
        kind: "metadata",
        detection: "inconclusive",
        validation: "incomplete",
        aiRelated: false,
      }),
    );
  });
  it("keeps metadata findings when the C2PA adapter fails", () => {
    const evidence = localEvidence({
      ...emptyLocal,
      c2paError: "worker_terminated",
      metadata: {
        entries: [{ source: "png-text", field: "Software", value: "Midjourney", bytes: 10 }],
        limitsHit: [],
        skippedReason: null,
      },
    });
    expect(evidence.findings).toHaveLength(1);
    expect(evidence.outcomes[0]).toMatchObject({ checkerId: "local-c2pa", status: "error" });
    expect(evidence.outcomes[1]).toMatchObject({
      checkerId: "local-metadata",
      status: "completed",
    });
  });

  it("keeps the C2PA manifest finding when metadata inspection fails", () => {
    const evidence = localEvidence({
      ...emptyLocal,
      metadataError: "parse_failed",
      c2pa: {
        manifestPresent: true,
        activeLabel: "urn:uuid:test",
        validationState: "Trusted",
        validationCodes: { success: [], informational: [], failure: [] },
        signature: null,
        claimGenerator: [],
        actions: [],
        ingredients: [],
        findings: [
          {
            kind: "c2pa",
            technique: "c2pa",
            detection: "detected",
            validation: "trusted",
            scope: "unknown",
            aiRelated: false,
            issuer: null,
            model: null,
            generatedAt: null,
            fieldPath: null,
            summary: "C2PA manifest present.",
          },
        ],
        trustSnapshot: { source: "test", retrievedAt: "2026-09-15", sha256: "abc" },
        limitations: [],
      },
    });
    expect(evidence.findings).toHaveLength(1);
    expect(evidence.outcomes[0]).toMatchObject({ checkerId: "local-c2pa", status: "completed" });
    expect(evidence.outcomes[1]).toMatchObject({ checkerId: "local-metadata", status: "error" });
  });

  it("does not claim unavailable integrations when capability discovery failed", () => {
    const evidence = localEvidence(emptyLocal);
    expect(evidence.outcomes[2]).toMatchObject({
      checkerId: "remote-providers",
      status: "unavailable",
      reasonCode: "Availability could not be checked. Local checks still work.",
    });
  });

  it("shows an available provider as skipped until it is run", () => {
    expect(localEvidence(emptyLocal, capabilities, initialRemoteState).outcomes[2]).toMatchObject({
      checkerId: "openai-provenance",
      label: "OpenAI",
      status: "skipped",
    });
  });

  it("maps remote completion, failure and cancellation without creating negatives", () => {
    const completed = localEvidence(
      emptyLocal,
      capabilities,
      remote({
        status: "completed",
        checkerId: "openai-provenance",
        findings: [
          {
            kind: "unknown",
            technique: "future",
            detection: "inconclusive",
            validation: "not_applicable",
            scope: "unknown",
            aiRelated: false,
            issuer: null,
            model: null,
            generatedAt: null,
            fieldPath: "result.future",
            summary: "Unknown result.",
          },
        ],
      }),
    );
    expect(completed.outcomes[2]).toMatchObject({ status: "completed" });
    expect(completed.findings.at(-1)?.kind).toBe("unknown");

    const failed = localEvidence(
      emptyLocal,
      capabilities,
      remote({ status: "error", reasonCode: "rate_limited", findings: [] }),
    );
    expect(failed.outcomes[2]).toMatchObject({
      status: "error",
      reasonCode: "The provider is limiting requests right now.",
    });
    expect(failed.findings).toHaveLength(0);

    const cancelled = localEvidence(
      emptyLocal,
      capabilities,
      remote({ status: "cancelled", reasonCode: "cancelled", findings: [] }),
    );
    expect(cancelled.outcomes[2]).toMatchObject({
      status: "cancelled",
      reasonCode: "The additional check was cancelled.",
    });
  });
});
