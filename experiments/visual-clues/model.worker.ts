import { env, pipeline, RawImage, type ImageClassificationPipeline } from "@huggingface/transformers";
import { validateImageBytes } from "../../shared/imageInfo";
import { readAiScore, interpretScore } from "./interpret";
import type { WorkerResponse } from "./types";

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = "/models/";
env.useBrowserCache = false;
env.useWasmCache = false;
env.experimental_useCrossOriginStorage = false;
const wasm = env.backends.onnx.wasm;
if (!wasm) throw new Error("Browser runtime unavailable");
wasm.numThreads = 1;
wasm.proxy = false;
wasm.wasmPaths = {
  mjs: new URL("/wasm/ort-wasm-simd-threaded.jsep.mjs", self.location.origin).href,
  wasm: new URL("/wasm/ort-wasm-simd-threaded.jsep.wasm", self.location.origin).href,
};

let classifier: ImageClassificationPipeline | null = null;
let busy = false;
const post = (message: WorkerResponse) => self.postMessage(message);

self.addEventListener("message", (event: MessageEvent<{ blob: Blob }>) => {
  if (busy) return;
  busy = true;
  void check(event.data.blob).finally(() => { busy = false; });
});

async function check(blob: Blob) {
  try {
    if (!(blob instanceof Blob) || blob.size > 10 * 1024 * 1024) {
      post({ type: "error", message: "Choose a supported image no larger than 10 MB." });
      return;
    }
    const bytes = await blob.arrayBuffer();
    const validation = validateImageBytes(bytes, blob.type);
    if (!validation.ok) {
      post({ type: "error", message: validation.error.message });
      return;
    }
    if (validation.info.width * validation.info.height > 12_000_000) {
      post({ type: "error", message: "This prototype supports images up to 12 megapixels." });
      return;
    }
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const hashSha256 = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    let loadMs = 0;
    if (!classifier) {
      post({ type: "progress", stage: "loading" });
      const start = performance.now();
      classifier = await pipeline("image-classification", "visual-clues", {
        dtype: "q8", device: "wasm", local_files_only: true,
      });
      loadMs = performance.now() - start;
    }
    post({ type: "progress", stage: "analyzing" });
    const start = performance.now();
    // Decode a separate view of the original bytes. This never enters provenance checks.
    const bitmap = await createImageBitmap(new Blob([blob], { type: validation.info.mime }));
    let image: RawImage;
    try {
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
      const context = canvas.getContext("2d");
      if (!context) throw new Error("Image decoding unavailable");
      context.drawImage(bitmap, 0, 0);
      image = new RawImage(context.getImageData(0, 0, bitmap.width, bitmap.height).data,
        bitmap.width, bitmap.height, 4).rgb();
    } finally {
      bitmap.close();
    }
    const output = await classifier(image, { top_k: 2 });
    const score = readAiScore(output);
    post({ type: "result", result: {
      score, verdict: interpretScore(score), loadMs, inferenceMs: performance.now() - start,
      hashSha256, width: validation.info.width, height: validation.info.height,
    } });
  } catch {
    classifier = null;
    post({ type: "error", message: "The experimental visual check could not complete. Verify that local model assets are prepared, then retry." });
  }
}
