import { describe, expect, it } from "vite-plus/test";
import { initialScanState, scanReducer, type ScanState } from "./scan";
import type { ImageInfo } from "../acquisition/imageInfo";

const info: ImageInfo = {
  format: "png",
  mime: "image/png",
  width: 64,
  height: 64,
  animated: false,
  bytes: 100,
};

describe("scanReducer", () => {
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
