import { describe, expect, it } from "vite-plus/test";
import { initialScanState, scanReducer, type ScanState } from "./scan";
import type { ImageInfo } from "../acquisition/imageInfo";
import type { CheckResult } from "./analysis";

const info: ImageInfo = {
  format: "png",
  mime: "image/png",
  width: 64,
  height: 64,
  animated: false,
  bytes: 100,
};

describe("scanReducer", () => {
  it("cancelling releases the image, consent and all evidence and rejects late updates", () => {
    const state: ScanState = {
      ...initialScanState,
      scanId: "cancel-me",
      status: "analyzing",
      bytes: new Blob(["private bytes"]),
      previewUrl: "blob:private",
      hashSha256: "private-hash",
    };
    const cancelled = scanReducer(state, { type: "cancel", scanId: "cancel-me" });
    expect(cancelled).toEqual({ ...initialScanState, status: "cancelled" });
    expect(
      scanReducer(cancelled, { type: "hashed", scanId: "cancel-me", hashSha256: "late" }),
    ).toBe(cancelled);
    expect(
      scanReducer(cancelled, {
        type: "acquired",
        scanId: "cancel-me",
        info,
        bytes: new Blob(),
        previewUrl: null,
      }),
    ).toBe(cancelled);
  });

  it("a fingerprint failure does not turn a finished scan into a failure", () => {
    const state: ScanState = { ...initialScanState, scanId: "scan", status: "completed" };
    expect(scanReducer(state, { type: "hashFailed", scanId: "scan" })).toMatchObject({
      status: "completed",
      hashSha256: null,
      hashError: expect.any(String),
    });
  });
  it("starts a new scan and clears previous state", () => {
    const previous: ScanState = {
      ...initialScanState,
      status: "completed",
      scanId: "old",
      hashSha256: "abc",
    };
    const next = scanReducer(previous, {
      type: "start",
      scanId: "new",
      source: { kind: "file", label: "Selected file" },
    });
    expect(next).toMatchObject({ status: "acquiring", scanId: "new", hashSha256: null });
  });

  it("ignores updates from a superseded scan", () => {
    const state = scanReducer(initialScanState, {
      type: "start",
      scanId: "new",
      source: { kind: "file", label: "Selected file" },
    });
    const stale = scanReducer(state, {
      type: "acquired",
      scanId: "old",
      info,
      bytes: new Blob(),
      previewUrl: null,
    });
    expect(stale).toBe(state);
  });

  it("moves through acquiring, analyzing and completed", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "paste", label: "Pasted image" },
    });
    state = scanReducer(state, {
      type: "acquired",
      scanId: "scan",
      info,
      bytes: new Blob(),
      previewUrl: "blob:preview",
    });
    expect(state.status).toBe("analyzing");
    state = scanReducer(state, { type: "hashed", scanId: "scan", hashSha256: "deadbeef" });
    expect(state.hashSha256).toBe("deadbeef");
    state = scanReducer(state, {
      type: "local",
      scanId: "scan",
      outcome: {
        status: "completed",
        durationMs: 5,
        local: {
          c2pa: {
            manifestPresent: false,
            activeLabel: null,
            validationState: null,
            validationCodes: { success: [], informational: [], failure: [] },
            signature: null,
            claimGenerator: [],
            actions: [],
            ingredients: [],
            findings: [],
            trustSnapshot: { source: "", retrievedAt: "", sha256: "" },
            limitations: [],
          },
          c2paError: null,
          metadata: { entries: [], limitsHit: [], skippedReason: null },
          metadataError: null,
        },
      },
    });
    expect(state.status).toBe("completed");
    expect(state.localCheck?.status).toBe("completed");
  });

  it("resets remote consent when a new scan starts", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "file", label: "Selected file" },
    });
    state = scanReducer(state, {
      type: "remoteConsent",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "policy-1",
    });
    expect(state.remote.consent).toEqual({
      checkerId: "openai-provenance",
      policyVersion: "policy-1",
    });
    state = scanReducer(state, {
      type: "start",
      scanId: "next",
      source: { kind: "file", label: "Selected file" },
    });
    expect(state.remote).toMatchObject({ status: "idle", consent: null, findings: [] });
  });

  it("binds consent to the provider and policy version", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "file", label: "Selected file" },
    });
    state = scanReducer(state, {
      type: "remoteConsent",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    // Consent for another provider does not authorise a start.
    expect(
      scanReducer(state, {
        type: "remoteStart",
        scanId: "scan",
        checkerId: "microsoft-provenance",
        policyVersion: "2026-09-15-local",
      }),
    ).toBe(state);
    // A changed policy version invalidates the consent.
    expect(
      scanReducer(state, {
        type: "remoteStart",
        scanId: "scan",
        checkerId: "openai-provenance",
        policyVersion: "2026-10-01-local",
      }),
    ).toBe(state);
    // Revoking consent removes the record entirely.
    const revoked = scanReducer(state, { type: "remoteConsentRevoke", scanId: "scan" });
    expect(revoked.remote.consent).toBeNull();
    expect(
      scanReducer(revoked, {
        type: "remoteStart",
        scanId: "scan",
        checkerId: "openai-provenance",
        policyVersion: "2026-09-15-local",
      }),
    ).toBe(revoked);
    // The exact match starts the check and keeps the consent record.
    const started = scanReducer(state, {
      type: "remoteStart",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    expect(started.remote.status).toBe("running");
    expect(started.remote.consent).toEqual({
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
  });

  it("ignores stale remote results and keeps failures free of findings", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "current",
      source: { kind: "file", label: "Selected file" },
    });
    state = scanReducer(state, {
      type: "remoteConsent",
      scanId: "current",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    state = scanReducer(state, {
      type: "remoteStart",
      scanId: "current",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    const remoteResult: CheckResult = {
      scanId: "current",
      checkerId: "openai-provenance",
      location: "provider",
      status: "completed",
      findings: [],
      reasonCode: null,
      durationMs: 3,
      limitations: ["Provider limitation."],
    };
    const stale = scanReducer(state, {
      type: "remoteResult",
      scanId: "old",
      result: remoteResult,
    });
    expect(stale).toBe(state);
    state = scanReducer(state, {
      type: "remoteFail",
      scanId: "current",
      failure: { code: "provider_error", message: "Provider failed." },
    });
    expect(state.remote).toMatchObject({
      status: "error",
      reasonCode: "provider_error",
      findings: [],
    });
  });

  it("accumulates findings across several check_result events", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "file", label: "Selected file" },
    });
    state = scanReducer(state, {
      type: "remoteConsent",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    state = scanReducer(state, {
      type: "remoteStart",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    const result = (technique: string): CheckResult => ({
      scanId: "scan",
      checkerId: "openai-provenance",
      location: "provider",
      status: "completed",
      findings: [
        {
          kind: "watermark",
          technique,
          detection: "detected",
          validation: "not_applicable",
          scope: "generation",
          aiRelated: true,
          issuer: "OpenAI OpCo, LLC",
          model: null,
          generatedAt: null,
          fieldPath: null,
          summary: `${technique} reported.`,
        },
      ],
      reasonCode: null,
      durationMs: 1,
      limitations: ["Shared limitation", `${technique} limitation`],
    });
    const wrongProvider = { ...result("c2pa"), checkerId: "other" };
    expect(
      scanReducer(state, { type: "remoteResult", scanId: "scan", result: wrongProvider }),
    ).toBe(state);
    const wrongScan = { ...result("c2pa"), scanId: "old" };
    expect(scanReducer(state, { type: "remoteResult", scanId: "scan", result: wrongScan })).toBe(
      state,
    );
    state = scanReducer(state, { type: "remoteResult", scanId: "scan", result: result("c2pa") });
    state = scanReducer(state, { type: "remoteResult", scanId: "scan", result: result("synthid") });
    expect(state.remote.status).toBe("completed");
    expect(state.remote.findings.map((finding) => finding.technique)).toEqual(["c2pa", "synthid"]);
    state = scanReducer(state, { type: "remoteResult", scanId: "scan", result: result("synthid") });
    expect(state.remote.findings).toHaveLength(2);
    expect(state.remote.limitations).toEqual([
      "Shared limitation",
      "c2pa limitation",
      "synthid limitation",
    ]);
    const cancelled = scanReducer(state, { type: "remoteCancel", scanId: "scan" });
    expect(
      scanReducer(cancelled, {
        type: "remoteResult",
        scanId: "scan",
        result: result("synthid"),
      }),
    ).toBe(cancelled);
    const restarted = scanReducer(cancelled, {
      type: "remoteStart",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    expect(restarted.remote.findings).toEqual([]);
    expect(restarted.remote.limitations).toEqual([]);
  });

  it("maps completed, provider error and cancelled result statuses", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "file", label: "Selected file" },
    });
    state = scanReducer(state, {
      type: "remoteConsent",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    });
    const start = {
      type: "remoteStart",
      scanId: "scan",
      checkerId: "openai-provenance",
      policyVersion: "2026-09-15-local",
    } as const;
    state = scanReducer(state, start);
    const result = (status: CheckResult["status"]): CheckResult => ({
      scanId: "scan",
      checkerId: "openai-provenance",
      location: "provider",
      status,
      findings: [],
      reasonCode: status === "completed" ? null : "provider_error",
      durationMs: 1,
      limitations: [],
    });
    state = scanReducer(state, {
      type: "remoteResult",
      scanId: "scan",
      result: result("completed"),
    });
    expect(state.remote.status).toBe("completed");
    state = scanReducer(state, { type: "remoteResult", scanId: "scan", result: result("error") });
    expect(state.remote.status).toBe("error");
    state = scanReducer(state, start);
    state = scanReducer(state, {
      type: "remoteResult",
      scanId: "scan",
      result: result("cancelled"),
    });
    expect(state.remote.status).toBe("cancelled");
  });

  it("maps failed and cancelled checks to honest states", () => {
    let state = scanReducer(initialScanState, {
      type: "start",
      scanId: "scan",
      source: { kind: "url", label: "Direct link: images.example.org" },
    });
    state = scanReducer(state, {
      type: "local",
      scanId: "scan",
      outcome: { status: "timeout", code: "local_check_timeout", message: "too long" },
    });
    expect(state.status).toBe("error");
    expect(state.failure?.code).toBe("local_check_timeout");

    state = scanReducer(state, { type: "cancel", scanId: "scan" });
    expect(state.status).toBe("cancelled");
  });
});
