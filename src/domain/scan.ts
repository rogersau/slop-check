import type { LocalCheckOutcome } from "../analysis/localClient";
import type { LocalCheckReport } from "../analysis/protocol";
import type { ImageInfo } from "../acquisition/imageInfo";
import type { CheckResult, Finding } from "./analysis";

export type ScanSourceKind = "file" | "paste" | "url" | "example";

export type ScanSource = {
  kind: ScanSourceKind;
  label: string;
};

export type ScanStatus = "idle" | "acquiring" | "analyzing" | "completed" | "error" | "cancelled";

export type ScanFailure = {
  code: string;
  message: string;
};

export type RemoteScanStatus = "idle" | "running" | "completed" | "error" | "cancelled";

export type RemoteScanState = {
  status: RemoteScanStatus;
  checkerId: string | null;
  findings: Finding[];
  limitations: string[];
  reasonCode: string | null;
  message: string | null;
  consent: { checkerId: string; policyVersion: string } | null;
};

export type ScanState = {
  status: ScanStatus;
  scanId: string | null;
  startedAt: string | null;
  source: ScanSource | null;
  info: ImageInfo | null;
  bytes: Blob | null;
  previewUrl: string | null;
  hashSha256: string | null;
  hashError: string | null;
  localProgress: LocalCheckReport | null;
  localCheck: LocalCheckOutcome | null;
  failure: ScanFailure | null;
  remote: RemoteScanState;
};

export const initialRemoteState: RemoteScanState = {
  status: "idle",
  checkerId: null,
  findings: [],
  limitations: [],
  reasonCode: null,
  message: null,
  consent: null,
};

export const initialScanState: ScanState = {
  status: "idle",
  scanId: null,
  startedAt: null,
  source: null,
  info: null,
  bytes: null,
  previewUrl: null,
  hashSha256: null,
  hashError: null,
  localProgress: null,
  localCheck: null,
  failure: null,
  remote: initialRemoteState,
};

export type ScanAction =
  | { type: "start"; scanId: string; source: ScanSource; startedAt?: string }
  | { type: "acquired"; scanId: string; info: ImageInfo; bytes: Blob; previewUrl: string | null }
  | { type: "hashed"; scanId: string; hashSha256: string }
  | { type: "hashFailed"; scanId: string }
  | { type: "localProgress"; scanId: string; local: LocalCheckReport }
  | { type: "local"; scanId: string; outcome: LocalCheckOutcome }
  | { type: "remoteConsent"; scanId: string; checkerId: string; policyVersion: string }
  | { type: "remoteConsentRevoke"; scanId: string }
  | { type: "remoteStart"; scanId: string; checkerId: string; policyVersion: string }
  | { type: "remoteResult"; scanId: string; result: CheckResult }
  | { type: "remoteFail"; scanId: string; failure: ScanFailure }
  | { type: "remoteCancel"; scanId: string }
  | { type: "fail"; scanId: string; failure: ScanFailure }
  | { type: "cancel"; scanId?: string }
  | { type: "reset" };

function isStale(state: ScanState, action: { scanId: string }): boolean {
  return state.scanId !== action.scanId;
}

export function hasRemoteConsent(
  remote: RemoteScanState,
  checkerId: string,
  policyVersion: string,
): boolean {
  return (
    checkerId.length > 0 &&
    policyVersion.length > 0 &&
    remote.consent?.checkerId === checkerId &&
    remote.consent.policyVersion === policyVersion
  );
}

function mergeFindings(previous: Finding[], incoming: Finding[]): Finding[] {
  const findings = [...previous];
  for (const finding of incoming) {
    if (
      !findings.some((existing) =>
        (Object.keys(finding) as (keyof Finding)[]).every((key) => existing[key] === finding[key]),
      )
    )
      findings.push(finding);
  }
  return findings;
}

export function scanReducer(state: ScanState, action: ScanAction): ScanState {
  switch (action.type) {
    case "start":
      return {
        ...initialScanState,
        status: "acquiring",
        scanId: action.scanId,
        startedAt: action.startedAt ?? null,
        source: action.source,
        remote: initialRemoteState,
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
      return { ...state, hashSha256: action.hashSha256, hashError: null };
    case "hashFailed":
      if (isStale(state, action)) return state;
      return {
        ...state,
        hashError: "The file fingerprint couldn't be calculated. Other checks are unaffected.",
      };
    case "localProgress":
      if (isStale(state, action) || state.status !== "analyzing") return state;
      return { ...state, localProgress: action.local };
    case "local":
      if (isStale(state, action)) return state;
      return {
        ...state,
        status: action.outcome.status === "completed" ? "completed" : "error",
        localCheck: action.outcome,
        localProgress: null,
        failure:
          action.outcome.status === "completed"
            ? null
            : { code: action.outcome.code, message: action.outcome.message },
      };
    case "remoteConsent":
      if (isStale(state, action)) return state;
      return {
        ...state,
        remote: {
          ...state.remote,
          consent: { checkerId: action.checkerId, policyVersion: action.policyVersion },
        },
      };
    case "remoteConsentRevoke":
      if (isStale(state, action)) return state;
      return { ...state, remote: { ...state.remote, consent: null } };
    case "remoteStart": {
      if (isStale(state, action)) return state;
      if (!hasRemoteConsent(state.remote, action.checkerId, action.policyVersion)) return state;
      if (state.remote.status === "running") return state;
      return {
        ...state,
        remote: {
          ...initialRemoteState,
          status: "running",
          checkerId: action.checkerId,
          consent: state.remote.consent,
        },
      };
    }
    case "remoteResult":
      if (
        isStale(state, action) ||
        action.result.scanId !== state.scanId ||
        action.result.checkerId !== state.remote.checkerId ||
        (state.remote.status !== "running" && state.remote.status !== "completed")
      )
        return state;
      return {
        ...state,
        remote: {
          ...state.remote,
          status:
            action.result.status === "completed"
              ? "completed"
              : action.result.status === "cancelled"
                ? "cancelled"
                : "error",
          checkerId: action.result.checkerId,
          findings:
            action.result.status === "completed"
              ? mergeFindings(state.remote.findings, action.result.findings)
              : [],
          limitations: [...new Set([...state.remote.limitations, ...action.result.limitations])],
          reasonCode: action.result.reasonCode,
          message: null,
        },
      };
    case "remoteFail":
      if (isStale(state, action)) return state;
      return {
        ...state,
        remote: {
          ...state.remote,
          status: "error",
          findings: [],
          limitations: [],
          reasonCode: action.failure.code,
          message: action.failure.message,
        },
      };
    case "remoteCancel":
      if (isStale(state, action)) return state;
      return {
        ...state,
        remote: {
          ...state.remote,
          status: "cancelled",
          findings: [],
          limitations: [],
          reasonCode: "cancelled",
          message: "Additional check cancelled.",
        },
      };
    case "fail":
      if (isStale(state, action)) return state;
      return { ...state, status: "error", failure: action.failure };
    case "cancel":
      if (action.scanId && state.scanId && action.scanId !== state.scanId) return state;
      return { ...initialScanState, status: "cancelled" };
    case "reset":
      return initialScanState;
    default:
      return state;
  }
}
