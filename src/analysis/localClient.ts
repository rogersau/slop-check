import type { LocalCheckReport, LocalCheckRequest, LocalWorkerResponse } from "./protocol";

export type LocalCheckOutcome =
  | { status: "completed"; local: LocalCheckReport; durationMs: number }
  | { status: "timeout"; code: "local_check_timeout"; message: string; local?: LocalCheckReport }
  | { status: "error"; code: string; message: string; local?: LocalCheckReport }
  | { status: "cancelled"; code: "cancelled"; message: string };

export type CheckOptions = {
  scanId: string;
  format: string;
  width?: number;
  height?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
  onProgress?: (report: LocalCheckReport) => void;
};

type Pending = {
  scanId: string;
  timeoutMs: number;
  local?: LocalCheckReport;
  onProgress?: (report: LocalCheckReport) => void;
  resolve: (outcome: LocalCheckOutcome) => void;
  timer: ReturnType<typeof setTimeout>;
  signal?: AbortSignal;
  onAbort?: () => void;
};

const DEFAULT_TIMEOUT_MS = 10_000;
const CANCELLED: LocalCheckOutcome = {
  status: "cancelled",
  code: "cancelled",
  message: "Check cancelled.",
};

export function localTestTrustAnchors(): string | undefined {
  if (typeof window === "undefined") return undefined;
  const { hostname } = window.location;
  if (hostname !== "localhost" && hostname !== "127.0.0.1") return undefined;
  const value = (globalThis as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: unknown })
    .__IMAGE_PROVENANCE_TEST_TRUST_PEM__;
  return typeof value === "string" && value.includes("BEGIN CERTIFICATE") ? value : undefined;
}

/** Local-development only override so tests can exercise the deadline path. */
export function localTestTimeoutMs(): number | undefined {
  if (typeof window === "undefined") return undefined;
  const { hostname } = window.location;
  if (hostname !== "localhost" && hostname !== "127.0.0.1") return undefined;
  const value = (globalThis as { __IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__?: unknown })
    .__IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

/** One active image at a time; cancellation terminates its parsing work. */
export class LocalChecker {
  #worker: Worker | null = null;
  #pending = new Map<number, Pending>();
  #nextRequestId = 1;

  #getWorker(): Worker {
    if (this.#worker) return this.#worker;
    const worker = new Worker(new URL("./local.worker.ts", import.meta.url), {
      type: "module",
      name: "local-analysis",
    });
    worker.addEventListener("message", (event: MessageEvent<LocalWorkerResponse>) => {
      if (worker === this.#worker) this.#settle(event.data);
    });
    const onFailure = () => {
      if (worker !== this.#worker) return;
      this.#failAll("worker_error", "The local analysis worker failed to run.");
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

  #remove(requestId: number): Pending | undefined {
    const pending = this.#pending.get(requestId);
    if (!pending) return undefined;
    this.#pending.delete(requestId);
    clearTimeout(pending.timer);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    return pending;
  }

  #partialFailure(pending: Pending, message: string): LocalCheckReport | undefined {
    if (!pending.local) return undefined;
    return {
      ...pending.local,
      c2paError: pending.local.c2pa || pending.local.c2paError ? pending.local.c2paError : message,
      metadataError:
        pending.local.metadata || pending.local.metadataError
          ? pending.local.metadataError
          : message,
    };
  }

  #deadline(requestId: number, timeoutMs: number): ReturnType<typeof setTimeout> {
    return setTimeout(() => {
      const pending = this.#remove(requestId);
      if (!pending) return;
      this.#resetWorker();
      const message =
        "A local check took too long and was stopped. Completed findings are still available.";
      pending.resolve({
        status: "timeout",
        code: "local_check_timeout",
        message,
        local: this.#partialFailure(pending, message),
      });
    }, timeoutMs);
  }

  #settle(response: LocalWorkerResponse): void {
    const pending = this.#pending.get(response.requestId);
    if (!pending || pending.scanId !== response.scanId) return;
    if (response.type === "progress") {
      pending.local = response.local;
      clearTimeout(pending.timer);
      pending.timer = this.#deadline(response.requestId, pending.timeoutMs);
      pending.onProgress?.(response.local);
      return;
    }
    this.#remove(response.requestId);
    if (response.type === "result") {
      pending.resolve({
        status: "completed",
        local: response.local,
        durationMs: response.durationMs,
      });
    } else {
      pending.resolve({
        status: "error",
        code: response.code,
        message: response.message,
        local: this.#partialFailure(pending, response.message),
      });
    }
  }

  #failAll(code: string, message: string): void {
    for (const requestId of this.#pending.keys()) {
      const pending = this.#remove(requestId);
      if (pending)
        pending.resolve({
          status: "error",
          code,
          message,
          local: this.#partialFailure(pending, message),
        });
    }
  }

  check(blob: Blob, options: CheckOptions): Promise<LocalCheckOutcome> {
    if (options.signal?.aborted) return Promise.resolve(CANCELLED);
    // A replacement must not queue behind a parser handling an older image.
    if (this.#pending.size > 0) this.cancelAll();
    let worker: Worker;
    try {
      worker = this.#getWorker();
    } catch {
      return Promise.resolve({
        status: "error",
        code: "worker_unavailable",
        message: "Your browser couldn't start local checks. Try again or use another browser.",
      });
    }
    const requestId = this.#nextRequestId++;
    return new Promise<LocalCheckOutcome>((resolve) => {
      const timeoutMs = options.timeoutMs ?? localTestTimeoutMs() ?? DEFAULT_TIMEOUT_MS;
      const onAbort = () => this.cancelAll();
      this.#pending.set(requestId, {
        resolve,
        scanId: options.scanId,
        timeoutMs,
        timer: this.#deadline(requestId, timeoutMs),
        signal: options.signal,
        onAbort,
        onProgress: options.onProgress,
      });
      options.signal?.addEventListener("abort", onAbort, { once: true });
      const testTrustAnchorsPem = localTestTrustAnchors();
      const request: LocalCheckRequest = {
        type: "check",
        scanId: options.scanId,
        requestId,
        format: options.format,
        ...(options.width !== undefined ? { width: options.width } : {}),
        ...(options.height !== undefined ? { height: options.height } : {}),
        blob,
        ...(testTrustAnchorsPem ? { testTrustAnchorsPem } : {}),
      };
      try {
        worker.postMessage(request);
      } catch {
        this.#failAll(
          "worker_send_failed",
          "The image couldn't be passed to local checks. Please try again.",
        );
        this.#resetWorker();
      }
    });
  }

  cancelAll(): void {
    for (const requestId of this.#pending.keys()) {
      this.#remove(requestId)?.resolve(CANCELLED);
    }
    this.#resetWorker();
  }

  dispose(): void {
    this.cancelAll();
  }
}
