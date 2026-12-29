import type { PosterQuad } from "./perspectiveRectify";
import type { RasterBuffer } from "./pixelForensics";
import type { NormalizedCropRect } from "./screenshotCrop";
import type { VisualHotspotResult } from "./visualHotspots";
import type {
  VisualCropSource,
  VisualModelResult,
  VisualScanMode,
  VisualScanProgress,
  VisualScanTier,
} from "./visualModel";
import type { VisualWorkerRequest, VisualWorkerResponse } from "./visualModel.worker";

export type VisualModelScanOptions = {
  /** Scan profile tier ("standard" fast single model or opt-in "deep" multi-architecture ensemble). */
  scanTier?: VisualScanTier;
  /** Threshold & reporting mode; defaults to "standard" (or "printed-poster" when `rectifiedBuffer` or `posterQuad` is supplied). */
  scanMode?: VisualScanMode;
  /** Optional derived straightened poster buffer to score instead of decoding `blob` (original `blob` stays untouched). */
  rectifiedBuffer?: RasterBuffer;
  /** Optional normalized [0, 1] poster quad to straighten directly from full native decoded pixels inside the worker. */
  posterQuad?: PosterQuad;
  /** When true alongside `posterQuad`, runs automatic inner-artwork border/title trimming on the flattened poster. */
  autoTrimArtwork?: boolean;
  /** When true alongside `rectifiedBuffer` or `posterQuad`, runs selective 2D FFT notch halftone de-screening before inference. */
  descreen?: boolean;
  /** Optional normalized [0, 1] crop rect sliced from a full-resolution decoded copy (e.g. phone screenshot auto-crop). */
  cropRect?: NormalizedCropRect;
  /** Provenance label for `cropRect` ("auto-screenshot" or "manual-screenshot"). */
  cropSource?: VisualCropSource;
  onProgress?: (progress: VisualScanProgress) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
};

export type VisualHotspotOptions = {
  /** Optional normalized [0, 1] crop rect sliced from a full-resolution decoded copy. */
  cropRect?: NormalizedCropRect;
  /** Provenance label for `cropRect` ("auto-screenshot" or "manual-screenshot"). */
  cropSource?: VisualCropSource;
  onProgress?: (progress: VisualScanProgress) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
};

type WorkerLike = {
  postMessage: {
    (message: VisualWorkerRequest): void;
    (message: VisualWorkerRequest, transfer: Transferable[]): void;
  };
  addEventListener: (type: "message" | "error" | "messageerror", listener: EventListener) => void;
  removeEventListener: (
    type: "message" | "error" | "messageerror",
    listener: EventListener,
  ) => void;
  terminate: () => void;
};

type PendingRequest =
  | {
      kind: "scan";
      requestId: number;
      onProgress?: (progress: VisualScanProgress) => void;
      resolve: (result: VisualModelResult) => void;
      reject: (error: Error) => void;
      timer: ReturnType<typeof setTimeout>;
      signal?: AbortSignal;
      onAbort?: () => void;
    }
  | {
      kind: "hotspot";
      requestId: number;
      onProgress?: (progress: VisualScanProgress) => void;
      resolve: (result: VisualHotspotResult) => void;
      reject: (error: Error) => void;
      timer: ReturnType<typeof setTimeout>;
      signal?: AbortSignal;
      onAbort?: () => void;
    };

const DEFAULT_TIMEOUT_MS = 180_000;

export class VisualModelCancelledError extends Error {
  readonly code = "cancelled";
  constructor(message = "Deep visual AI scan cancelled.") {
    super(message);
    this.name = "VisualModelCancelledError";
  }
}

export class VisualModelClient {
  #worker: WorkerLike | null = null;
  #pending: PendingRequest | null = null;
  #nextRequestId = 1;
  readonly #createWorker: () => WorkerLike;

  constructor(createWorker?: () => WorkerLike) {
    this.#createWorker =
      createWorker ??
      (() =>
        new Worker(new URL("./visualModel.worker.ts", import.meta.url), {
          type: "module",
          name: "visual-ai-model",
        }));
  }

  #getWorker(): WorkerLike {
    if (this.#worker) return this.#worker;
    const worker = this.#createWorker();
    const onMessage: EventListener = (event) => {
      if (worker !== this.#worker) return;
      this.#handleMessage((event as MessageEvent<VisualWorkerResponse>).data);
    };
    const onFailure: EventListener = () => {
      if (worker !== this.#worker) return;
      this.#rejectPending(
        new Error("The local visual AI worker stopped unexpectedly. Retry to reload the model."),
      );
      this.#resetWorker();
    };
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onFailure);
    worker.addEventListener("messageerror", onFailure);
    this.#worker = worker;
    return worker;
  }

  #clearPending(): PendingRequest | null {
    const pending = this.#pending;
    if (!pending) return null;
    this.#pending = null;
    clearTimeout(pending.timer);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    return pending;
  }

  #rejectPending(error: Error): void {
    const pending = this.#clearPending();
    pending?.reject(error);
  }

  #softCancelHotspot(): void {
    const pending = this.#pending;
    if (!pending || pending.kind !== "hotspot") return;
    this.#clearPending();
    try {
      this.#worker?.postMessage({ type: "cancel", requestId: pending.requestId });
    } catch {
      // Ignore worker postMessage errors if already closing.
    }
    pending.reject(new VisualModelCancelledError("Spatial AI hotspot scan cancelled."));
  }

  #resetWorker(): void {
    this.#worker?.terminate();
    this.#worker = null;
  }

  #handleMessage(message: VisualWorkerResponse): void {
    const pending = this.#pending;
    if (!pending || message.type === "disposed" || message.requestId !== pending.requestId) return;

    if (message.type === "progress") {
      try {
        pending.onProgress?.(message.progress);
      } catch {
        // Ignore progress callback failures so inference completes cleanly.
      }
      return;
    }

    this.#clearPending();
    if (message.type === "result" && pending.kind === "scan") {
      pending.resolve(message.result);
    } else if (message.type === "hotspot-result" && pending.kind === "hotspot") {
      pending.resolve(message.result);
    } else if (message.type === "error") {
      pending.reject(
        message.code === "cancelled"
          ? new VisualModelCancelledError(message.message)
          : new Error(message.message),
      );
    } else {
      pending.reject(new Error("Unexpected response from the local visual AI worker."));
    }
  }

  scan(blob: Blob, options: VisualModelScanOptions = {}): Promise<VisualModelResult> {
    if (options.signal?.aborted) {
      return Promise.reject(new VisualModelCancelledError());
    }
    if (this.#pending) {
      if (this.#pending.kind === "hotspot") {
        this.#softCancelHotspot();
      } else {
        this.cancel();
      }
    }

    let worker: WorkerLike;
    try {
      worker = this.#getWorker();
    } catch {
      return Promise.reject(new Error("Your browser could not start the local visual AI worker."));
    }

    const requestId = this.#nextRequestId++;
    const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

    return new Promise<VisualModelResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.#pending?.requestId !== requestId) return;
        this.#rejectPending(
          new Error("The local visual AI scan timed out. Try again or use a smaller image."),
        );
        this.#resetWorker();
      }, timeoutMs);

      const onAbort = () => {
        if (this.#pending?.requestId !== requestId) return;
        this.cancel();
      };

      this.#pending = {
        kind: "scan",
        requestId,
        onProgress: options.onProgress,
        resolve,
        reject,
        timer,
        signal: options.signal,
        onAbort,
      };

      options.signal?.addEventListener("abort", onAbort, { once: true });

      try {
        if (options.rectifiedBuffer) {
          // Copy into a dedicated contiguous buffer before transferring so the caller's
          // `rectifiedBuffer.data` is never detached or mutated.
          const transferCopy = new Uint8ClampedArray(options.rectifiedBuffer.data);
          const request: VisualWorkerRequest = {
            type: "scan",
            requestId,
            blob,
            ...(options.scanTier !== undefined ? { scanTier: options.scanTier } : {}),
            ...(options.scanMode !== undefined ? { scanMode: options.scanMode } : {}),
            rectifiedBuffer: {
              width: options.rectifiedBuffer.width,
              height: options.rectifiedBuffer.height,
              data: transferCopy,
            },
            ...(options.descreen !== undefined ? { descreen: options.descreen } : {}),
          };
          worker.postMessage(request, [transferCopy.buffer]);
        } else {
          const request: VisualWorkerRequest = {
            type: "scan",
            requestId,
            blob,
            ...(options.scanTier !== undefined ? { scanTier: options.scanTier } : {}),
            ...(options.scanMode !== undefined ? { scanMode: options.scanMode } : {}),
            ...(options.posterQuad !== undefined
              ? {
                  posterQuad: [
                    { ...options.posterQuad[0] },
                    { ...options.posterQuad[1] },
                    { ...options.posterQuad[2] },
                    { ...options.posterQuad[3] },
                  ] as PosterQuad,
                }
              : {}),
            ...(options.autoTrimArtwork !== undefined
              ? { autoTrimArtwork: options.autoTrimArtwork }
              : {}),
            ...(options.descreen !== undefined ? { descreen: options.descreen } : {}),
            ...(options.cropRect !== undefined ? { cropRect: { ...options.cropRect } } : {}),
            ...(options.cropSource !== undefined ? { cropSource: options.cropSource } : {}),
          };
          worker.postMessage(request);
        }
      } catch {
        this.#rejectPending(
          new Error("Could not transfer the image to the local visual AI worker."),
        );
        this.#resetWorker();
      }
    });
  }

  /**
   * Scores a 3×3 overlapping crop grid using the already-loaded ViT-384 ONNX
   * session in the warm worker (zero extra downloads). Cancellable via
   * AbortSignal without destroying the loaded ONNX runtime.
   */
  hotspotMap(blob: Blob, options: VisualHotspotOptions = {}): Promise<VisualHotspotResult> {
    if (options.signal?.aborted) {
      return Promise.reject(new VisualModelCancelledError("Spatial AI hotspot scan cancelled."));
    }
    if (this.#pending) {
      if (this.#pending.kind === "hotspot") {
        this.#softCancelHotspot();
      } else {
        this.cancel();
      }
    }

    let worker: WorkerLike;
    try {
      worker = this.#getWorker();
    } catch {
      return Promise.reject(new Error("Your browser could not start the local visual AI worker."));
    }

    const requestId = this.#nextRequestId++;
    const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

    return new Promise<VisualHotspotResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.#pending?.requestId !== requestId) return;
        this.#rejectPending(
          new Error("The spatial AI hotspot map timed out. Try again or use a smaller image."),
        );
        this.#resetWorker();
      }, timeoutMs);

      const onAbort = () => {
        if (this.#pending?.requestId !== requestId) return;
        this.#softCancelHotspot();
      };

      this.#pending = {
        kind: "hotspot",
        requestId,
        onProgress: options.onProgress,
        resolve,
        reject,
        timer,
        signal: options.signal,
        onAbort,
      };

      options.signal?.addEventListener("abort", onAbort, { once: true });

      try {
        const request: VisualWorkerRequest = {
          type: "hotspot",
          requestId,
          blob,
          ...(options.cropRect !== undefined ? { cropRect: { ...options.cropRect } } : {}),
          ...(options.cropSource !== undefined ? { cropSource: options.cropSource } : {}),
        };
        worker.postMessage(request);
      } catch {
        this.#rejectPending(
          new Error("Could not transfer the image to the local visual AI worker."),
        );
        this.#resetWorker();
      }
    });
  }

  cancel(): void {
    this.#rejectPending(new VisualModelCancelledError());
    this.#resetWorker();
  }

  dispose(): void {
    this.cancel();
  }
}

let sharedClient: VisualModelClient | null = null;

/**
 * Runs an opt-in, local in-browser neural visual AI scan on the exact untouched
 * image Blob, reusing the warm worker across scans while supporting instant
 * cancellation via AbortSignal.
 */
export function runVisualModelScan(
  blob: Blob,
  options: VisualModelScanOptions = {},
): Promise<VisualModelResult> {
  sharedClient ??= new VisualModelClient();
  return sharedClient.scan(blob, options);
}

/**
 * Runs an opt-in 3×3 spatial AI hotspot map on the exact untouched image Blob,
 * reusing the already-loaded ViT-384 ONNX session in the shared warm worker
 * with zero extra model downloads.
 */
export function runVisualHotspotMap(
  blob: Blob,
  options: VisualHotspotOptions = {},
): Promise<VisualHotspotResult> {
  sharedClient ??= new VisualModelClient();
  return sharedClient.hotspotMap(blob, options);
}

export function disposeVisualModelWorker(): void {
  sharedClient?.dispose();
  sharedClient = null;
}
