import { describe, expect, it } from "vite-plus/test";
import { localEvidence } from "./localEvidence";
import { deriveHeadline, summarizeCoverage, type HeadlineKind } from "./headline";
import type { C2paReport } from "../analysis/c2paReport";
import type { MetadataReport } from "../analysis/metadata";
import type { LocalCheckReport } from "../analysis/protocol";
import type { RemoteCapabilities } from "../../shared/remote";
import type { Finding } from "./analysis";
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

const unavailableCapabilities: RemoteCapabilities = {
  ...capabilities,
  checkers: [
    {
      id: "openai-provenance",
      kind: "remote",
      available: false,
      reasonCode: "public_activation_not_approved",
      techniques: ["c2pa", "synthid"],
    },
  ],
};

function remote(overrides: Partial<RemoteScanState>): RemoteScanState {
  return { ...initialRemoteState, ...overrides };
}

function c2paReport(findings: Finding[], overrides: Partial<C2paReport> = {}): C2paReport {
  return {
    manifestPresent: findings.some((f) => f.detection !== "not_detected"),
    activeLabel: "urn:uuid:test",
    validationState: "Trusted",
    validationCodes: { success: [], informational: [], failure: [] },
    signature: null,
    claimGenerator: [],
    actions: [],
    ingredients: [],
    findings,
    trustSnapshot: { source: "test", retrievedAt: "2026-09-15", sha256: "abc" },
    limitations: [],
    ...overrides,
  };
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

  it("preserves local invalid C2PA finding visibly when remote synthid elevates headline to ai-provenance", () => {
    const invalidFinding: Finding = {
      kind: "c2pa",
      technique: "c2pa",
      detection: "detected",
      validation: "invalid",
      scope: "unknown",
      aiRelated: false,
      issuer: null,
      model: null,
      generatedAt: null,
      fieldPath: null,
      summary: "Content Credentials failed verification.",
    };
    const synthidFinding: Finding = {
      kind: "watermark",
      technique: "synthid",
      detection: "detected",
      validation: "not_applicable",
      scope: "generation",
      aiRelated: true,
      issuer: null,
      model: null,
      generatedAt: null,
      fieldPath: null,
      summary: "OpenAI's SynthID watermark was detected.",
    };
    const evidence = localEvidence(
      {
        c2pa: c2paReport([invalidFinding], { validationState: "Invalid" }),
        c2paError: null,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        metadataError: null,
      },
      capabilities,
      remote({
        status: "completed",
        checkerId: "openai-provenance",
        findings: [synthidFinding],
      }),
    );

    expect(deriveHeadline(evidence.outcomes).kind).toBe("ai-provenance");
    expect(evidence.findings).toContainEqual(invalidFinding);
    expect(evidence.findings).toContainEqual(synthidFinding);
  });

  it("maps every documented remote error code without injecting negative detections", () => {
    const errorCodes: [string, RegExp][] = [
      ["access_denied", /denied access/i],
      ["rate_limited", /limiting requests/i],
      ["provider_error", /could not complete/i],
      ["malformed_response", /unreadable result/i],
      ["timeout", /too long/i],
      ["network_error", /could not be reached/i],
      ["invalid_input", /could not use this image/i],
    ];

    for (const [reasonCode, expectedMessage] of errorCodes) {
      const evidence = localEvidence(
        {
          c2pa: c2paReport(
            [
              {
                kind: "c2pa",
                technique: "c2pa",
                detection: "not_detected",
                validation: "not_present",
                scope: "unknown",
                aiRelated: false,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "No Content Credentials found.",
              },
            ],
            { manifestPresent: false, validationState: null },
          ),
          c2paError: null,
          metadata: {
            entries: [{ source: "png-text", field: "Software", value: "Midjourney", bytes: 10 }],
            limitsHit: [],
            skippedReason: null,
          },
          metadataError: null,
        },
        capabilities,
        remote({ status: "error", checkerId: "openai-provenance", reasonCode, findings: [] }),
      );

      expect(evidence.outcomes[2]).toMatchObject({ status: "error" });
      expect(evidence.outcomes[2]?.reasonCode).toMatch(expectedMessage);
      expect(evidence.outcomes[2]?.findings).toEqual([]);
      expect(deriveHeadline(evidence.outcomes).kind).toBe("ai-related");
      expect(summarizeCoverage(evidence.outcomes).failed).toHaveLength(1);
    }
  });

  it("includes completed local watermark coverage without adding findings on clean images", () => {
    const evidence = localEvidence(
      {
        c2pa: c2paReport(
          [
            {
              kind: "c2pa",
              technique: "c2pa",
              detection: "not_detected",
              validation: "not_present",
              scope: "unknown",
              aiRelated: false,
              issuer: null,
              model: null,
              generatedAt: null,
              fieldPath: null,
              summary: "No Content Credentials found.",
            },
          ],
          { manifestPresent: false, validationState: null },
        ),
        c2paError: null,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        metadataError: null,
        watermarks: {
          checked: ["stealth-pnginfo", "sd-dwtdct"],
          hits: [],
          limitations: [],
        },
      },
      unavailableCapabilities,
      initialRemoteState,
    );

    expect(evidence.outcomes).toHaveLength(4);
    expect(evidence.outcomes[2]).toMatchObject({
      checkerId: "local-watermarks",
      label: "Open watermarks",
      status: "completed",
      findings: [],
    });
    expect(evidence.findings).toHaveLength(1);
    expect(deriveHeadline(evidence.outcomes).kind).toBe("no-signals");
    expect(summarizeCoverage(evidence.outcomes).completed).toContain("Open watermarks");
  });

  it("elevates local open DwtDct watermark hits to ai-related without claiming provider provenance", () => {
    const evidence = localEvidence(
      {
        c2pa: c2paReport(
          [
            {
              kind: "c2pa",
              technique: "c2pa",
              detection: "not_detected",
              validation: "not_present",
              scope: "unknown",
              aiRelated: false,
              issuer: null,
              model: null,
              generatedAt: null,
              fieldPath: null,
              summary: "No Content Credentials found.",
            },
          ],
          { manifestPresent: false, validationState: null },
        ),
        c2paError: null,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        metadataError: null,
        watermarks: {
          checked: ["stealth-pnginfo", "sd-dwtdct"],
          hits: [
            {
              technique: "sd-dwtdct",
              label: "Stable Diffusion DwtDct watermark",
              confidence: "strong",
              bitAccuracy: 1,
              matchedPayload: "SDV2",
              variant: "SDV2",
              summary:
                "Detected open Stable Diffusion / Diffusers DwtDct frequency-domain watermark (SDV2, 48/48 magic bits matched).",
              aiRelated: true,
            },
          ],
          limitations: [],
        },
      },
      unavailableCapabilities,
      initialRemoteState,
    );

    const headline = deriveHeadline(evidence.outcomes);
    expect(headline.kind).toBe("ai-related");
    expect(headline.title).toBe("Possible AI involvement");
    expect(evidence.findings).toContainEqual(
      expect.objectContaining({
        technique: "sd-dwtdct",
        detection: "detected",
        validation: "not_applicable",
        aiRelated: true,
        fieldPath: "sd-dwtdct:SDV2",
      }),
    );
  });
});

type LocalC2paMatrixKey =
  | "trusted-ai"
  | "trusted-capture"
  | "untrusted-ai"
  | "invalid"
  | "not-present"
  | "error";

type LocalMetaMatrixKey = "none" | "ai-tool" | "edit-tool" | "truncated" | "error";

type RemoteMatrixKey =
  | "c2pa-trusted"
  | "synthid-detected"
  | "not_detected"
  | "inconclusive"
  | "error"
  | "unavailable"
  | "cancelled";

const LOCAL_C2PA_REPORTS: Record<
  LocalC2paMatrixKey,
  { c2pa: C2paReport | null; c2paError: string | null }
> = {
  "trusted-ai": {
    c2pa: c2paReport([
      {
        kind: "c2pa",
        technique: "c2pa.actions",
        detection: "detected",
        validation: "trusted",
        scope: "generation",
        aiRelated: true,
        issuer: "Trusted AI Issuer",
        model: null,
        generatedAt: null,
        fieldPath: "c2pa.actions[].digitalSourceType",
        summary: "Trusted AI generation claim.",
      },
    ]),
    c2paError: null,
  },
  "trusted-capture": {
    c2pa: c2paReport([
      {
        kind: "c2pa",
        technique: "c2pa.actions",
        detection: "detected",
        validation: "trusted",
        scope: "capture",
        aiRelated: false,
        issuer: "Trusted Camera Issuer",
        model: null,
        generatedAt: null,
        fieldPath: "c2pa.actions[].digitalSourceType",
        summary: "Trusted capture claim.",
      },
    ]),
    c2paError: null,
  },
  "untrusted-ai": {
    c2pa: c2paReport(
      [
        {
          kind: "c2pa",
          technique: "c2pa.actions",
          detection: "detected",
          validation: "valid_untrusted",
          scope: "generation",
          aiRelated: true,
          issuer: "Unknown Issuer",
          model: null,
          generatedAt: null,
          fieldPath: "c2pa.actions[].digitalSourceType",
          summary: "Valid signature, untrusted signer.",
        },
      ],
      { validationState: "Valid" },
    ),
    c2paError: null,
  },
  invalid: {
    c2pa: c2paReport(
      [
        {
          kind: "c2pa",
          technique: "c2pa",
          detection: "detected",
          validation: "invalid",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "Invalid signature.",
        },
      ],
      { validationState: "Invalid" },
    ),
    c2paError: null,
  },
  "not-present": {
    c2pa: c2paReport(
      [
        {
          kind: "c2pa",
          technique: "c2pa",
          detection: "not_detected",
          validation: "not_present",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "No Content Credentials found.",
        },
      ],
      { manifestPresent: false, validationState: null },
    ),
    c2paError: null,
  },
  error: {
    c2pa: null,
    c2paError: "worker_terminated",
  },
};

const LOCAL_META_REPORTS: Record<
  LocalMetaMatrixKey,
  { metadata: MetadataReport | null; metadataError: string | null }
> = {
  none: { metadata: { entries: [], limitsHit: [], skippedReason: null }, metadataError: null },
  "ai-tool": {
    metadata: {
      entries: [{ source: "png-text", field: "Software", value: "FLUX.1 Dev", bytes: 10 }],
      limitsHit: [],
      skippedReason: null,
    },
    metadataError: null,
  },
  "edit-tool": {
    metadata: {
      entries: [{ source: "png-text", field: "Software", value: "Adobe Photoshop", bytes: 15 }],
      limitsHit: [],
      skippedReason: null,
    },
    metadataError: null,
  },
  truncated: {
    metadata: { entries: [], limitsHit: ["field exceeds 1 MiB"], skippedReason: null },
    metadataError: null,
  },
  error: { metadata: null, metadataError: "parse_failed" },
};

const REMOTE_MATRIX_STATES: Record<
  RemoteMatrixKey,
  { caps: RemoteCapabilities; state: RemoteScanState }
> = {
  "c2pa-trusted": {
    caps: capabilities,
    state: remote({
      status: "completed",
      checkerId: "openai-provenance",
      findings: [
        {
          kind: "c2pa",
          technique: "c2pa",
          detection: "detected",
          validation: "trusted",
          scope: "generation",
          aiRelated: true,
          issuer: "OpenAI",
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI reports AI-generation Content Credentials (trusted).",
        },
        {
          kind: "watermark",
          technique: "synthid",
          detection: "not_detected",
          validation: "not_applicable",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI did not detect its SynthID watermark.",
        },
      ],
    }),
  },
  "synthid-detected": {
    caps: capabilities,
    state: remote({
      status: "completed",
      checkerId: "openai-provenance",
      findings: [
        {
          kind: "c2pa",
          technique: "c2pa",
          detection: "not_detected",
          validation: "not_present",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
        },
        {
          kind: "watermark",
          technique: "synthid",
          detection: "detected",
          validation: "not_applicable",
          scope: "generation",
          aiRelated: true,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI's SynthID watermark was detected.",
        },
      ],
    }),
  },
  not_detected: {
    caps: capabilities,
    state: remote({
      status: "completed",
      checkerId: "openai-provenance",
      findings: [
        {
          kind: "c2pa",
          technique: "c2pa",
          detection: "not_detected",
          validation: "not_present",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
        },
        {
          kind: "watermark",
          technique: "synthid",
          detection: "not_detected",
          validation: "not_applicable",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI did not detect its SynthID watermark.",
        },
      ],
    }),
  },
  inconclusive: {
    caps: capabilities,
    state: remote({
      status: "completed",
      checkerId: "openai-provenance",
      findings: [
        {
          kind: "unknown",
          technique: "future_watermark",
          detection: "inconclusive",
          validation: "incomplete",
          scope: "unknown",
          aiRelated: false,
          issuer: null,
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: "OpenAI returned an unrecognised result type.",
        },
      ],
    }),
  },
  error: {
    caps: capabilities,
    state: remote({
      status: "error",
      checkerId: "openai-provenance",
      reasonCode: "timeout",
      findings: [],
    }),
  },
  unavailable: {
    caps: unavailableCapabilities,
    state: initialRemoteState,
  },
  cancelled: {
    caps: capabilities,
    state: remote({
      status: "cancelled",
      checkerId: "openai-provenance",
      reasonCode: "cancelled",
      findings: [],
    }),
  },
};

function expectedLocalEvidenceHeadline(
  c2pa: LocalC2paMatrixKey,
  meta: LocalMetaMatrixKey,
  remoteKey: RemoteMatrixKey,
): HeadlineKind {
  const anyCompleted =
    c2pa !== "error" ||
    meta !== "error" ||
    remoteKey === "c2pa-trusted" ||
    remoteKey === "synthid-detected" ||
    remoteKey === "not_detected" ||
    remoteKey === "inconclusive";
  if (!anyCompleted) return "incomplete";

  if (
    c2pa === "trusted-capture" &&
    (remoteKey === "c2pa-trusted" || remoteKey === "synthid-detected")
  ) {
    return "review";
  }

  if (c2pa === "trusted-ai" || remoteKey === "c2pa-trusted" || remoteKey === "synthid-detected") {
    return "ai-provenance";
  }

  if (c2pa === "untrusted-ai" || meta === "ai-tool") return "ai-related";
  if (c2pa === "invalid") return "unverified-credentials";
  if (c2pa === "trusted-capture") return "credentials";

  if (
    c2pa === "error" ||
    meta === "error" ||
    meta === "truncated" ||
    remoteKey === "error" ||
    remoteKey === "cancelled" ||
    remoteKey === "inconclusive"
  ) {
    return "incomplete";
  }

  return "no-signals";
}

const MATRIX_CASES: [LocalC2paMatrixKey, LocalMetaMatrixKey, RemoteMatrixKey, HeadlineKind][] = [];
for (const c2pa of Object.keys(LOCAL_C2PA_REPORTS) as LocalC2paMatrixKey[]) {
  for (const meta of Object.keys(LOCAL_META_REPORTS) as LocalMetaMatrixKey[]) {
    for (const remoteKey of Object.keys(REMOTE_MATRIX_STATES) as RemoteMatrixKey[]) {
      MATRIX_CASES.push([
        c2pa,
        meta,
        remoteKey,
        expectedLocalEvidenceHeadline(c2pa, meta, remoteKey),
      ]);
    }
  }
}

describe("localEvidence + deriveHeadline reconciliation matrix", () => {
  it("covers all 210 combinations of local C2PA x local metadata x remote provider states", () => {
    expect(MATRIX_CASES).toHaveLength(6 * 5 * 7);
  });

  it.each(MATRIX_CASES)(
    "composes localC2pa=%s + localMeta=%s + remote=%s -> %s",
    (c2pa, meta, remoteKey, expectedKind) => {
      const report: LocalCheckReport = {
        ...LOCAL_C2PA_REPORTS[c2pa],
        ...LOCAL_META_REPORTS[meta],
      };
      const remoteCase = REMOTE_MATRIX_STATES[remoteKey];
      const evidence = localEvidence(report, remoteCase.caps, remoteCase.state);
      const headline = deriveHeadline(evidence.outcomes);
      const coverage = summarizeCoverage(evidence.outcomes);

      expect(evidence.outcomes).toHaveLength(3);
      expect(headline.kind).toBe(expectedKind);

      if (remoteKey === "error") {
        expect(evidence.outcomes[2]?.findings).toEqual([]);
        expect(coverage.failed.some((entry) => entry.label === "OpenAI")).toBe(true);
      } else if (remoteKey === "unavailable") {
        expect(evidence.outcomes[2]?.findings).toEqual([]);
        expect(coverage.unavailable.some((entry) => entry.label === "Extra services")).toBe(true);
      } else if (remoteKey === "cancelled") {
        expect(evidence.outcomes[2]?.findings).toEqual([]);
        expect(coverage.notRun).toContain("OpenAI");
      } else {
        expect(coverage.completed).toContain("OpenAI");
      }

      if (c2pa === "invalid") {
        expect(
          evidence.findings.some((item) => item.kind === "c2pa" && item.validation === "invalid"),
        ).toBe(true);
      }
      if (c2pa === "not-present") {
        expect(
          evidence.findings.some(
            (item) => item.kind === "c2pa" && item.validation === "not_present",
          ),
        ).toBe(true);
      }
    },
  );

  it("supports Google Verify AI alongside OpenAI without mixing provider outcomes", () => {
    const dualCaps: RemoteCapabilities = {
      schemaVersion: 1,
      generatedAt: "2026-12-26T00:00:00Z",
      documentationReviewedAt: "2026-12-26",
      checkers: [
        {
          id: "openai-provenance",
          kind: "remote",
          available: true,
          reasonCode: null,
          techniques: ["c2pa", "synthid"],
        },
        {
          id: "google-watermark-check",
          kind: "remote",
          available: true,
          reasonCode: null,
          techniques: ["ai-detection", "c2pa"],
        },
      ],
      turnstile: { required: false, siteKey: null },
      consent: {
        policyVersion: "2026-12-26-v2",
        providers: [
          { id: "openai-provenance", label: "OpenAI", disclosure: "OpenAI disclosure." },
          {
            id: "google-watermark-check",
            label: "Google Verify AI",
            disclosure: "Google Verify AI disclosure.",
          },
        ],
      },
    };
    const verifyAiFinding: Finding = {
      kind: "unknown",
      technique: "google-verify-ai",
      detection: "detected",
      validation: "not_applicable",
      scope: "generation",
      aiRelated: true,
      issuer: "Google Cloud Verify AI",
      model: "ai-content-detection@001",
      generatedAt: null,
      fieldPath: "aiGeneratedLikelihood:HIGH",
      summary: "Google Verify AI reported a high statistical AI-generation likelihood (HIGH).",
    };

    const evidence = localEvidence(
      {
        c2pa: c2paReport([], { manifestPresent: false, validationState: null }),
        c2paError: null,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        metadataError: null,
      },
      dualCaps,
      remote({
        status: "completed",
        checkerId: "google-watermark-check",
        findings: [verifyAiFinding],
      }),
    );

    const openaiOutcome = evidence.outcomes.find((o) => o.checkerId === "openai-provenance");
    const googleOutcome = evidence.outcomes.find((o) => o.checkerId === "google-watermark-check");
    expect(openaiOutcome).toMatchObject({ label: "OpenAI", status: "skipped", findings: [] });
    expect(googleOutcome).toMatchObject({
      label: "Google Verify AI",
      status: "completed",
      findings: [verifyAiFinding],
    });
    // Statistical Verify AI score maps to ai-related (Possible AI involvement), never cryptographic ai-provenance
    expect(deriveHeadline(evidence.outcomes).kind).toBe("ai-related");
  });
});
