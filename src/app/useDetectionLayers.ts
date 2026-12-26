import { useCallback, useEffect, useRef, useState } from "react";
import { PREVIEW_PIXEL_LIMIT, type ImageInfo } from "../../shared/imageInfo";
import { runPixelForensics, type PixelForensicsResult } from "../analysis/forensicsClient";
import type { PosterQuad } from "../analysis/perspectiveRectify";
import type { RasterBuffer } from "../analysis/pixelForensics";
import type { NormalizedCropRect } from "../analysis/screenshotCrop";
import {
  getDeepScanExtraBytes,
  getVisualProfileForTier,
  type VisualCropSource,
  type VisualModelResult,
  type VisualScanMode,
  type VisualScanProgress,
  type VisualScanTier,
} from "../analysis/visualModel";
import { runVisualModelScan, VisualModelCancelledError } from "../analysis/visualModelClient";

export type PixelLabPhase = "deferred" | "running" | "ready" | "error";

export type PixelForensicsController = {
  phase: PixelLabPhase;
  result: PixelForensicsResult | null;
  errorMessage: string | null;
  trigger: () => void;
};

export function usePixelForensicsController(
  blob: Blob | null,
  info: ImageInfo | null,
  scanId: string | null,
  offline: boolean,
): PixelForensicsController {
  const isLargeImage = info ? info.width * info.height > PREVIEW_PIXEL_LIMIT : false;
  const shouldDefer = !blob || !info || !scanId || isLargeImage || offline;

  const [state, setState] = useState<{
    key: string | null;
    phase: PixelLabPhase;
    result: PixelForensicsResult | null;
    errorMessage: string | null;
    runNonce: number;
  }>(() => ({
    key: scanId,
    phase: shouldDefer ? "deferred" : "running",
    result: null,
    errorMessage: null,
    runNonce: shouldDefer ? 0 : 1,
  }));

  const matchesScan = state.key === scanId;
  const phase: PixelLabPhase = matchesScan ? state.phase : shouldDefer ? "deferred" : "running";
  const result = matchesScan ? state.result : null;
  const errorMessage = matchesScan ? state.errorMessage : null;
  const runNonce = matchesScan ? state.runNonce : shouldDefer ? 0 : 1;

  const trigger = useCallback(() => {
    if (!blob || !scanId) return;
    setState((prev) => ({
      key: scanId,
      phase: "running",
      result: null,
      errorMessage: null,
      runNonce: (prev.key === scanId ? prev.runNonce : 0) + 1,
    }));
  }, [blob, scanId]);

  useEffect(() => {
    if (!blob || !scanId || runNonce === 0) return;

    const controller = new AbortController();
    let ownedResult: PixelForensicsResult | null = null;
    let active = true;

    void runPixelForensics(blob, { signal: controller.signal })
      .then((forensicResult) => {
        if (!active || controller.signal.aborted) {
          forensicResult.dispose();
          return;
        }
        ownedResult = forensicResult;
        setState((prev) => ({
          key: scanId,
          phase: "ready",
          result: forensicResult,
          errorMessage: null,
          runNonce: prev.key === scanId ? prev.runNonce : runNonce,
        }));
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        const message =
          error instanceof Error && error.message
            ? error.message
            : "Local pixel checks could not complete on this image.";
        setState((prev) => ({
          key: scanId,
          phase: "error",
          result: null,
          errorMessage: message,
          runNonce: prev.key === scanId ? prev.runNonce : runNonce,
        }));
      });

    return () => {
      active = false;
      controller.abort();
      if (ownedResult) {
        ownedResult.dispose();
        ownedResult = null;
      }
    };
  }, [blob, scanId, runNonce]);

  return { phase, result, errorMessage, trigger };
}

export type VisualScanStatus = "idle" | "running" | "completed" | "cancelled" | "error";

export type VisualScanRunOptions = {
  scanTier?: VisualScanTier;
  scanMode?: VisualScanMode;
  rectifiedBuffer?: RasterBuffer;
  posterQuad?: PosterQuad;
  autoTrimArtwork?: boolean;
  descreen?: boolean;
  cropRect?: NormalizedCropRect;
  cropSource?: VisualCropSource;
};

export type VisualScanController = {
  status: VisualScanStatus;
  result: VisualModelResult | null;
  progress: VisualScanProgress | null;
  errorMessage: string | null;
  run: (options?: VisualScanRunOptions) => void;
  cancel: () => void;
};

export function useVisualScanController(
  blob: Blob | null,
  scanId: string | null,
): VisualScanController {
  const targetKey: string | Blob | null = scanId ?? blob;
  const [state, setState] = useState<{
    targetKey: string | Blob | null;
    status: VisualScanStatus;
    result: VisualModelResult | null;
    progress: VisualScanProgress | null;
    errorMessage: string | null;
  }>({
    targetKey,
    status: "idle",
    result: null,
    progress: null,
    errorMessage: null,
  });

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [blob, scanId]);

  const matches = state.targetKey === targetKey;
  const status: VisualScanStatus = matches ? state.status : "idle";
  const result = matches ? state.result : null;
  const progress = matches ? state.progress : null;
  const errorMessage = matches ? state.errorMessage : null;

  const run = useCallback(
    (options?: VisualScanRunOptions) => {
      if (!blob || status === "running") return;
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const scanTier = options?.scanTier ?? "standard";
      const scanMode = options?.scanMode;
      const rectifiedBuffer = options?.rectifiedBuffer;
      const posterQuad = options?.posterQuad;
      const autoTrimArtwork = options?.autoTrimArtwork;
      const descreen = options?.descreen;
      const cropRect = options?.cropRect;
      const cropSource = options?.cropSource;
      const isPosterScan = scanMode === "printed-poster" || Boolean(rectifiedBuffer || posterQuad);
      const isScreenshotCropScan = Boolean(!rectifiedBuffer && !posterQuad && cropRect);
      const activeProfile = getVisualProfileForTier(scanTier);
      const estimatedBytes =
        scanTier === "deep" && result !== null
          ? getDeepScanExtraBytes() || activeProfile.totalSizeBytes
          : activeProfile.totalSizeBytes;

      setState({
        targetKey,
        status: "running",
        result,
        progress: {
          phase: "downloading",
          percent: 0,
          bytesLoaded: 0,
          bytesTotal: estimatedBytes,
          detail:
            scanTier === "deep"
              ? "Preparing 2-model Deep Scan on your device…"
              : isPosterScan
                ? posterQuad
                  ? "Auto-straightening printed poster on your device…"
                  : "Preparing straightened poster scan on your device…"
                : isScreenshotCropScan
                  ? "Preparing cropped screenshot scan on your device…"
                  : "Checking device cache for AI model…",
        },
        errorMessage: null,
      });

      void runVisualModelScan(blob, {
        ...(scanTier !== "standard" ? { scanTier } : {}),
        ...(scanMode !== undefined ? { scanMode } : {}),
        ...(rectifiedBuffer !== undefined ? { rectifiedBuffer } : {}),
        ...(posterQuad !== undefined ? { posterQuad } : {}),
        ...(autoTrimArtwork !== undefined ? { autoTrimArtwork } : {}),
        ...(descreen !== undefined ? { descreen } : {}),
        ...(cropRect !== undefined ? { cropRect } : {}),
        ...(cropSource !== undefined ? { cropSource } : {}),
        signal: controller.signal,
        onProgress: (next) => {
          if (!controller.signal.aborted) {
            setState((prev) => (prev.targetKey === targetKey ? { ...prev, progress: next } : prev));
          }
        },
      })
        .then((scanResult) => {
          if (controller.signal.aborted) return;
          setState({
            targetKey,
            status: "completed",
            result: scanResult,
            progress: null,
            errorMessage: null,
          });
        })
        .catch((error: unknown) => {
          if (error instanceof VisualModelCancelledError || controller.signal.aborted) {
            setState((prev) => ({
              targetKey,
              status: "cancelled",
              result: prev.targetKey === targetKey ? prev.result : null,
              progress: null,
              errorMessage: null,
            }));
            return;
          }
          setState((prev) => ({
            targetKey,
            status: "error",
            result: prev.targetKey === targetKey ? prev.result : null,
            progress: null,
            errorMessage:
              error instanceof Error
                ? error.message
                : "The on-device visual AI scan could not complete. Try again.",
          }));
        })
        .finally(() => {
          if (abortRef.current === controller) {
            abortRef.current = null;
          }
        });
    },
    [blob, result, status, targetKey],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setState((prev) => ({
      targetKey,
      status: "cancelled",
      result: prev.targetKey === targetKey ? prev.result : null,
      progress: null,
      errorMessage: null,
    }));
  }, [targetKey]);

  return { status, result, progress, errorMessage, run, cancel };
}
