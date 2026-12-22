import type { VisualResult, WorkerResponse } from "./types";

export class VisualCluesClient {
  #worker: Worker | null = null;
  #cancel: (() => void) | null = null;

  get running() { return this.#cancel !== null; }

  cancel() {
    this.#cancel?.();
    this.#cancel = null;
    this.#worker?.terminate();
    this.#worker = null;
  }

  check(blob: Blob, onProgress: (stage: "loading" | "analyzing") => void): Promise<VisualResult> {
    if (this.#cancel) return Promise.reject(new Error("A check is already running."));
    this.#worker ??= new Worker(new URL("./model.worker.ts", import.meta.url), { type: "module" });
    const worker = this.#worker;
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        worker.removeEventListener("message", receive);
        worker.removeEventListener("error", failed);
        this.#cancel = null;
      };
      const failed = () => {
        cleanup();
        this.cancel();
        reject(new Error("The experimental visual check could not complete."));
      };
      const receive = (event: MessageEvent<WorkerResponse>) => {
        if (event.data.type === "progress") {
          try { onProgress(event.data.stage); } catch { failed(); }
          return;
        }
        cleanup();
        if (event.data.type === "result") resolve(event.data.result);
        else { this.cancel(); reject(new Error(event.data.message)); }
      };
      const timer = setTimeout(() => {
        cleanup();
        this.cancel();
        reject(new Error("The visual check took too long. Try a smaller image or another browser."));
      }, 60_000);
      this.#cancel = () => { cleanup(); reject(new Error("Visual check cancelled.")); };
      worker.addEventListener("message", receive);
      worker.addEventListener("error", failed);
      try { worker.postMessage({ blob }); } catch { failed(); }
    });
  }
}
