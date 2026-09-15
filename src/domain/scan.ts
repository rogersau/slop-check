import type { LocalCheckOutcome } from "../analysis/localClient";
import type { ImageInfo } from "../acquisition/imageInfo";

export type ScanSourceKind = "file" | "paste" | "url";

export type ScanSource = {
  kind: ScanSourceKind;
  label: string;
};

export type ScanStatus = "idle" | "acquiring" | "analyzing" | "completed" | "error" | "cancelled";

export type ScanFailure = {
  code: string;
  message: string;
};

export type ScanState = {
  status: ScanStatus;
  scanId: string | null;
  source: ScanSource | null;
  info: ImageInfo | null;
  bytes: Blob | null;
  previewUrl: string | null;
  hashSha256: string | null;
  localCheck: LocalCheckOutcome | null;
  failure: ScanFailure | null;
};

export const initialScanState: ScanState = {
  status: "idle",
  scanId: null,
  source: null,
  info: null,
  bytes: null,
  previewUrl: null,
  hashSha256: null,
  localCheck: null,
  failure: null,
};

export type ScanAction =
  | { type: "start"; scanId: string; source: ScanSource }
  | { type: "acquired"; scanId: string; info: ImageInfo; bytes: Blob; previewUrl: string | null }
  | { type: "hashed"; scanId: string; hashSha256: string }
  | { type: "local"; scanId: string; outcome: LocalCheckOutcome }
  | { type: "fail"; scanId: string; failure: ScanFailure }
  | { type: "cancel"; scanId?: string }
  | { type: "reset" };

function isStale(state: ScanState, action: { scanId: string }): boolean {
  return state.scanId !== action.scanId;
}

export function scanReducer(state: ScanState, action: ScanAction): ScanState {
  switch (action.type) {
    case "start":
      return {
        ...initialScanState,
        status: "acquiring",
        scanId: action.scanId,
        source: action.source,
      };
    case "acquired":
      if (isStale(state, action)) return state;
      return {
        ...state,
        status: "analyzing",
        info: action.info,
        bytes: action.bytes,
        previewUrl: action.previewUrl,
      };
    case "hashed":
      if (isStale(state, action)) return state;
      return { ...state, hashSha256: action.hashSha256 };
    case "local":
      if (isStale(state, action)) return state;
      return {
        ...state,
        status: action.outcome.status === "completed" ? "completed" : "error",
        localCheck: action.outcome,
        failure:
          action.outcome.status === "completed"
            ? null
            : { code: action.outcome.code, message: action.outcome.message },
      };
    case "fail":
      if (isStale(state, action)) return state;
      return { ...state, status: "error", failure: action.failure };
    case "cancel":
      if (action.scanId && state.scanId && action.scanId !== state.scanId) return state;
      return { ...state, status: "cancelled" };
    case "reset":
      return initialScanState;
    default:
      return state;
  }
}
