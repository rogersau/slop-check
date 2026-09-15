import { describe, expect, it } from "vite-plus/test";
import { localEvidence } from "./localEvidence";
import type { LocalCheckReport } from "../analysis/protocol";

const emptyLocal: LocalCheckReport = {
  c2pa: null,
  c2paError: null,
  metadata: null,
  metadataError: null,
};

describe("localEvidence", () => {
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

  it("always reports remote providers as unavailable in this build", () => {
    const evidence = localEvidence(emptyLocal);
    expect(evidence.outcomes[2]).toMatchObject({
      checkerId: "remote-providers",
      status: "unavailable",
    });
  });
});
