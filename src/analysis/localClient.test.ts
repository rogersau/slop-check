import { afterEach, beforeEach, describe, expect, it, vi } from "vite-plus/test";
import { LocalChecker } from "./localClient";
import type { LocalCheckReport, LocalCheckRequest, LocalWorkerResponse } from "./protocol";

// Transport double only: no detector result is synthesized by production code.
class TestWorker extends EventTarget {
  static instances: TestWorker[] = [];
  static unavailable = false;
  requests: LocalCheckRequest[] = [];
  terminate = vi.fn();
  postMessage = vi.fn((request: LocalCheckRequest) => this.requests.push(request));
  constructor() {
    super();
    if (TestWorker.unavailable) throw new Error("worker blocked");
    TestWorker.instances.push(this);
  }
  emit(response: LocalWorkerResponse) {
    this.dispatchEvent(new MessageEvent("message", { data: response }));
  }
}

const partial: LocalCheckReport = {
  c2pa: null,
  c2paError: null,
  metadataError: null,
  metadata: { entries: [], limitsHit: [], skippedReason: null },
};
const options = { scanId: "scan", format: "image/png", timeoutMs: 100 };

beforeEach(() => {
  vi.useFakeTimers();
  TestWorker.instances = [];
  TestWorker.unavailable = false;
  vi.stubGlobal("Worker", TestWorker);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function latestWorker(): TestWorker {
  return TestWorker.instances[TestWorker.instances.length - 1]!;
}

function progress(worker: TestWorker) {
  const request = worker.requests[0]!;
  worker.emit({
    type: "progress",
    requestId: request.requestId,
    scanId: request.scanId,
    local: partial,
  });
}

describe("local analysis lifecycle", () => {
  it("publishes completed metadata and preserves it if credentials time out", async () => {
    const checker = new LocalChecker();
    const onProgress = vi.fn();
    const result = checker.check(new Blob(), { ...options, onProgress });
    const worker = latestWorker();
    await vi.advanceTimersByTimeAsync(90);
    progress(worker);
    expect(onProgress).toHaveBeenCalledWith(partial);
    // Each local check gets its own deadline, rather than sharing the first check's remainder.
    await vi.advanceTimersByTimeAsync(90);
    expect(worker.terminate).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(10);
    expect(await result).toMatchObject({
      status: "timeout",
      local: {
        metadata: partial.metadata,
        c2pa: null,
        c2paError: expect.stringMatching(/too long/),
      },
    });
    expect(worker.terminate).toHaveBeenCalledOnce();
    checker.dispose();
  });

  it("terminates cancelled parsing and uses a fresh worker for the replacement", async () => {
    const checker = new LocalChecker();
    const controller = new AbortController();
    const first = checker.check(new Blob(), { ...options, signal: controller.signal });
    const old = latestWorker();
    controller.abort();
    expect(await first).toMatchObject({ status: "cancelled" });
    expect(old.terminate).toHaveBeenCalledOnce();
    const onProgress = vi.fn();
    const replacement = checker.check(new Blob(), { ...options, scanId: "new", onProgress });
    expect(latestWorker()).not.toBe(old);
    progress(old);
    expect(onProgress).not.toHaveBeenCalled();
    checker.dispose();
    expect(await replacement).toMatchObject({ status: "cancelled" });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("keeps completed metadata on a worker crash", async () => {
    const checker = new LocalChecker();
    const result = checker.check(new Blob(), options);
    const worker = latestWorker();
    progress(worker);
    worker.dispatchEvent(new Event("error"));
    expect(await result).toMatchObject({
      status: "error",
      local: { metadata: partial.metadata, c2paError: expect.any(String) },
    });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("handles unavailable workers and failed message transport without hanging", async () => {
    TestWorker.unavailable = true;
    const checker = new LocalChecker();
    expect(await checker.check(new Blob(), options)).toMatchObject({
      status: "error",
      code: "worker_unavailable",
    });
    TestWorker.unavailable = false;
    const first = checker.check(new Blob(), options);
    const worker = latestWorker();
    progress(worker);
    const request = worker.requests[0]!;
    // Finish the first request through the transport, then exercise a postMessage failure.
    worker.emit({
      type: "result",
      scanId: request.scanId,
      requestId: request.requestId,
      local: partial,
      durationMs: 1,
    });
    await first;
    worker.postMessage.mockImplementation(() => {
      throw new Error("clone failed");
    });
    expect(await checker.check(new Blob(), options)).toMatchObject({
      status: "error",
      code: "worker_send_failed",
    });
    expect(vi.getTimerCount()).toBe(0);
  });

  it("removes old abort listeners after a completed request", async () => {
    const checker = new LocalChecker();
    const controller = new AbortController();
    const first = checker.check(new Blob(), { ...options, signal: controller.signal });
    const worker = latestWorker();
    const request = worker.requests[0]!;
    worker.emit({
      type: "result",
      scanId: request.scanId,
      requestId: request.requestId,
      local: partial,
      durationMs: 1,
    });
    await first;
    const next = checker.check(new Blob(), { ...options, scanId: "next" });
    controller.abort();
    expect(worker.terminate).not.toHaveBeenCalled();
    checker.dispose();
    expect(await next).toMatchObject({ status: "cancelled" });
  });
});
