import type { C2paReport } from "./c2paReport";
import type { ForensicContext } from "./forensicContext";
import type { MetadataReport } from "./metadata";
import type { LocalWatermarkReport } from "./watermarks";

export type LocalCheckReport = {
  c2pa: C2paReport | null;
  c2paError: string | null;
  metadata: MetadataReport | null;
  metadataError: string | null;
  forensics?: ForensicContext | null;
  watermarks?: LocalWatermarkReport | null;
};

export type LocalCheckRequest = {
  type: "check";
  scanId: string;
  requestId: number;
  format: string;
  width?: number;
  height?: number;
  blob: Blob;
  /** Local-development only trust override; ignored outside localhost. */
  testTrustAnchorsPem?: string;
};

export type LocalResetRequest = {
  type: "reset";
};

export type LocalWorkerRequest = LocalCheckRequest | LocalResetRequest;

export type LocalWorkerResult = {
  type: "result";
  scanId: string;
  requestId: number;
  local: LocalCheckReport;
  durationMs: number;
};

export type LocalWorkerFailure = {
  type: "error";
  scanId: string;
  requestId: number;
  code: string;
  message: string;
  durationMs: number;
};

export type LocalWorkerProgress = {
  type: "progress";
  scanId: string;
  requestId: number;
  local: LocalCheckReport;
};

export type LocalWorkerResponse = LocalWorkerResult | LocalWorkerFailure | LocalWorkerProgress;
