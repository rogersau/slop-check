import type { CandidateConfig } from "./benchmark.worker";

type WorkerReply =
  | { type: "loaded"; loadMs: number; inputName: string; outputName: string; backend: string }
  | {
      type: "result";
      score: number;
      rawLogit: number | null;
      inferenceMs: number;
      hashSha256: string;
      width: number;
      height: number;
    }
  | { type: "disposed" }
  | { type: "error"; message: string };

let worker: Worker | null = null;

function ensureWorker(): Worker {
  if (!worker) {
    worker = new Worker(new URL("./benchmark.worker.ts", import.meta.url), {
      type: "module",
      name: "visual-benchmark",
    });
  }
  return worker;
}

function send(message: unknown, timeoutMs = 120_000): Promise<WorkerReply> {
  const active = ensureWorker();
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      active.removeEventListener("message", onMessage);
      active.removeEventListener("error", onError);
    };
    const onMessage = (event: MessageEvent<WorkerReply>) => {
      cleanup();
      if (event.data.type === "error") reject(new Error(event.data.message));
      else resolve(event.data);
    };
    const onError = (err: ErrorEvent) => {
      cleanup();
      worker?.terminate();
      worker = null;
      reject(new Error(err.message || "Benchmark worker crashed"));
    };
    const timer = setTimeout(() => {
      cleanup();
      worker?.terminate();
      worker = null;
      reject(new Error("Benchmark worker timed out"));
    }, timeoutMs);
    active.addEventListener("message", onMessage);
    active.addEventListener("error", onError);
    active.postMessage(message);
  });
}

async function loadCandidate(candidate: CandidateConfig) {
  return await send({ type: "load", candidate }, 180_000);
}

async function inferBlob(blob: Blob) {
  return await send({ type: "infer", blob }, 120_000);
}

async function resetWorker() {
  if (worker) {
    worker.terminate();
    worker = null;
  }
}

declare global {
  interface Window {
    visualBenchmark: {
      loadCandidate: typeof loadCandidate;
      inferBlob: typeof inferBlob;
      resetWorker: typeof resetWorker;
    };
  }
}

window.visualBenchmark = { loadCandidate, inferBlob, resetWorker };
