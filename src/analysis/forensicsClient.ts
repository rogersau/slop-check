import type { ForensicsWorkerRequest, ForensicsWorkerResponse } from "./forensics.worker";
import type {
  PixelForensicsMetrics,
  PixelForensicsResult,
  PosterQuadResult,
  PrintRecaptureResult,
  ScreenshotCropResult,
} from "./pixelForensics";
import type { PosterQuadDetection, PrintRecaptureReport } from "./recaptureForensics";
import type { ScreenshotCropDetection } from "./screenshotCrop";

export type {
  PixelForensicsMetrics,
  PixelForensicsResult,
  PosterQuadDetection,
  PosterQuadResult,
  PrintRecaptureReport,
  PrintRecaptureResult,
  ScreenshotCropDetection,
  ScreenshotCropResult,
};

export type RunPixelForensicsOptions = {
  signal?: AbortSignal;
  timeoutMs?: number;
};

type PendingRequest = {
  resolve: (result: PixelForensicsResult) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
  signal?: AbortSignal;
  onAbort?: () => void;
};

const DEFAULT_TIMEOUT_MS = 12_000;

function makeAbortError(message = "Pixel forensics was cancelled."): Error {
  const error = new Error(message);
  error.name = "AbortError";
  return error;
}

function makeTimeoutError(message = "Pixel forensics took too long and was stopped."): Error {
  const error = new Error(message);
  error.name = "TimeoutError";
  return error;
}

function toResultWithObjectUrls(
  metrics: PixelForensicsMetrics,
  blobs: { elaBlob: Blob | null; noiseBlob: Blob | null; fftBlob: Blob | null },
  extras?: {
    recapture?: PrintRecaptureReport | null;
    posterQuad?: PosterQuadDetection | null;
    screenshotCrop?: ScreenshotCropDetection | null;
  },
): PixelForensicsResult {
  const elaUrl = blobs.elaBlob ? URL.createObjectURL(blobs.elaBlob) : null;
  const noiseUrl = blobs.noiseBlob ? URL.createObjectURL(blobs.noiseBlob) : null;
  const fftUrl = blobs.fftBlob ? URL.createObjectURL(blobs.fftBlob) : null;

  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    if (elaUrl) URL.revokeObjectURL(elaUrl);
    if (noiseUrl) URL.revokeObjectURL(noiseUrl);
    if (fftUrl) URL.revokeObjectURL(fftUrl);
  };

  return {
    metrics,
    maps: { elaUrl, noiseUrl, fftUrl },
    recapture: extras?.recapture ?? metrics.recapture ?? null,
    posterQuad: extras?.posterQuad ?? metrics.posterQuad ?? null,
    screenshotCrop: extras?.screenshotCrop ?? metrics.screenshotCrop ?? null,
    dispose,
  };
}

/**
 * Manages a dedicated pixel-forensics browser worker with clean reuse,
 * 12-second deadline enforcement, cancellation, and object-URL disposal.
 */
export class ForensicsClient {
  #worker: Worker | null = null;
  #pending = new Map<number, PendingRequest>();
  #nextRequestId = 1;

  #getWorker(): Worker {
    if (this.#worker) return this.#worker;
    const worker = new Worker(new URL("./forensics.worker.ts", import.meta.url), {
      type: "module",
      name: "pixel-forensics",
    });
    worker.addEventListener("message", (event: MessageEvent<ForensicsWorkerResponse>) => {
      if (worker === this.#worker) this.#settle(event.data);
    });
    const onFailure = () => {
      if (worker !== this.#worker) return;
      this.#failAll(new Error("The pixel forensics worker stopped unexpectedly."));
      this.#resetWorker();
    };
    worker.addEventListener("error", onFailure);
    worker.addEventListener("messageerror", onFailure);
    this.#worker = worker;
    return worker;
  }

  #resetWorker(): void {
    this.#worker?.terminate();
    this.#worker = null;
  }

  #remove(requestId: number): PendingRequest | undefined {
    const pending = this.#pending.get(requestId);
    if (!pending) return undefined;
    this.#pending.delete(requestId);
    clearTimeout(pending.timer);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    return pending;
  }

  #settle(response: ForensicsWorkerResponse): void {
    const pending = this.#remove(response.requestId);
    if (!pending) return;

    if (pending.signal?.aborted) {
      pending.reject(makeAbortError());
      return;
    }

    if (response.type === "result") {
      try {
        const result = toResultWithObjectUrls(
          response.metrics,
          {
            elaBlob: response.elaBlob,
            noiseBlob: response.noiseBlob,
            fftBlob: response.fftBlob,
          },
          {
            recapture: response.recapture,
            posterQuad: response.posterQuad,
            screenshotCrop: response.screenshotCrop,
          },
        );
        pending.resolve(result);
      } catch {
        pending.reject(new Error("Could not prepare forensic visualization images."));
      }
      return;
    }

    pending.reject(new Error(response.message || "Pixel forensics failed."));
  }

  #failAll(error: Error): void {
    for (const requestId of this.#pending.keys()) {
      this.#remove(requestId)?.reject(error);
    }
  }

  run(blob: Blob, options: RunPixelForensicsOptions = {}): Promise<PixelForensicsResult> {
    if (options.signal?.aborted) {
      return Promise.reject(makeAbortError());
    }

    // Cancel any previous in-flight image so a new scan never queues behind stale work.
    if (this.#pending.size > 0) {
      this.cancelAll();
    }

    let worker: Worker;
    try {
      worker = this.#getWorker();
    } catch {
      return Promise.reject(
        new Error("Your browser could not start the local pixel forensics worker."),
      );
    }

    const requestId = this.#nextRequestId++;
    const timeoutMs =
      options.timeoutMs !== undefined && Number.isFinite(options.timeoutMs) && options.timeoutMs > 0
        ? options.timeoutMs
        : DEFAULT_TIMEOUT_MS;

    return new Promise<PixelForensicsResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        const pending = this.#remove(requestId);
        if (!pending) return;
        this.#resetWorker();
        pending.reject(makeTimeoutError());
      }, timeoutMs);

      const onAbort = () => {
        const pending = this.#remove(requestId);
        if (!pending) return;
        this.#resetWorker();
        pending.reject(makeAbortError());
      };

      this.#pending.set(requestId, {
        resolve,
        reject,
        timer,
        signal: options.signal,
        onAbort,
      });

      options.signal?.addEventListener("abort", onAbort, { once: true });

      const request: ForensicsWorkerRequest = {
        type: "analyze",
        requestId,
        blob,
      };

      try {
        worker.postMessage(request);
      } catch {
        this.#failAll(new Error("Could not send the image to the pixel forensics worker."));
        this.#resetWorker();
      }
    });
  }

  cancelAll(): void {
    this.#failAll(makeAbortError());
    this.#resetWorker();
  }

  dispose(): void {
    this.cancelAll();
  }
}

const defaultClient = new ForensicsClient();

/**
 * Runs 100% local pixel & frequency forensics in a dedicated browser worker,
 * enforcing a 12-second timeout, AbortSignal cancellation, and clean URL disposal.
 */
export function runPixelForensics(
  blob: Blob,
  options?: RunPixelForensicsOptions,
): Promise<PixelForensicsResult> {
  return defaultClient.run(blob, options);
}

export function disposePixelForensicsWorker(): void {
  defaultClient.dispose();
}
