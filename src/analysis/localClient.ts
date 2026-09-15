import type { LocalCheckReport, LocalCheckRequest, LocalWorkerResponse } from "./protocol";

export type LocalCheckOutcome =
  | { status: "completed"; local: LocalCheckReport; durationMs: number }
  | { status: "timeout"; code: "local_check_timeout"; message: string }
  | { status: "error"; code: string; message: string }
  | { status: "cancelled"; code: "cancelled"; message: string };

export type CheckOptions = {
  scanId: string;
  format: string;
  timeoutMs?: number;
  signal?: AbortSignal;
};

type Pending = {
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
      this.#settle(event.data);
    });
    worker.addEventListener("error", () => {
      this.#failAll("worker_error", "The local analysis worker failed to run.");
      this.#resetWorker();
    });
    this.#worker = worker;
    return worker;
  }

  #resetWorker(): void {
    this.#worker?.terminate();
    this.#worker = null;
  }

  #settle(response: LocalWorkerResponse): void {
    const pending = this.#pending.get(response.requestId);
    if (!pending) return;
    this.#pending.delete(response.requestId);
    clearTimeout(pending.timer);
    if (pending.signal && pending.onAbort) {
      pending.signal.removeEventListener("abort", pending.onAbort);
    }
    if (response.type === "result") {
      pending.resolve({
        status: "completed",
        local: response.local,
        durationMs: response.durationMs,
      });
    } else {
      pending.resolve({ status: "error", code: response.code, message: response.message });
    }
  }

  #failAll(code: string, message: string): void {
    for (const [, pending] of this.#pending) {
      clearTimeout(pending.timer);
      pending.resolve({ status: "error", code, message });
    }
    this.#pending.clear();
  }

  #cancelAll(): void {
    for (const [, pending] of this.#pending) {
      clearTimeout(pending.timer);
      pending.resolve(CANCELLED);
    }
    this.#pending.clear();
  }

  check(blob: Blob, options: CheckOptions): Promise<LocalCheckOutcome> {
    if (options.signal?.aborted) {
      return Promise.resolve(CANCELLED);
    }

    const worker = this.#getWorker();
    const requestId = this.#nextRequestId++;

    return new Promise<LocalCheckOutcome>((resolve) => {
      const timeoutMs = options.timeoutMs ?? localTestTimeoutMs() ?? DEFAULT_TIMEOUT_MS;
      const timer = setTimeout(() => {
        const pending = this.#pending.get(requestId);
        if (!pending) return;
        this.#pending.delete(requestId);
        if (pending.signal && pending.onAbort) {
          pending.signal.removeEventListener("abort", pending.onAbort);
        }
        this.#resetWorker();
        this.#failAll("worker_terminated", "The local analysis worker was restarted.");
        pending.resolve({
          status: "timeout",
          code: "local_check_timeout",
          message: "Local checks took too long and were stopped. Other evidence is unaffected.",
        });
      }, timeoutMs);

      const onAbort = () => {
        if (!this.#pending.delete(requestId)) return;
        clearTimeout(timer);
        resolve(CANCELLED);
      };

      this.#pending.set(requestId, { resolve, timer, signal: options.signal, onAbort });
      if (options.signal) options.signal.addEventListener("abort", onAbort, { once: true });

      const testTrustAnchorsPem = localTestTrustAnchors();
      const request: LocalCheckRequest = {
        type: "check",
        scanId: options.scanId,
        requestId,
        format: options.format,
        blob,
        ...(testTrustAnchorsPem ? { testTrustAnchorsPem } : {}),
      };
      worker.postMessage(request);
    });
  }

  cancelAll(): void {
    this.#cancelAll();
  }

  dispose(): void {
    this.#cancelAll();
    this.#resetWorker();
  }
}
