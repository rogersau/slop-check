import {
  env,
  pipeline,
  PreTrainedModel,
  RawImage,
  Tensor,
  type ImageClassificationPipeline,
} from "@huggingface/transformers";
import { validateImageBytes } from "../../shared/imageInfo";
import { preprocessRgbaToNchw, type PreprocessSpec } from "../../src/analysis/imageResample";

export type CandidateConfig = {
  id: string;
  label: string;
  repoId: string;
  revision: string;
  license: string;
  localDir: string;
  subfolder: string;
  modelFileName: string;
  onnxPath: string;
  bytes: number;
  sha256: string;
  preprocessingMode: "canvas" | "pil-parity";
  preprocess: PreprocessSpec;
  output:
    | { kind: "sigmoid"; slope: number; intercept: number }
    | { kind: "softmax"; aiIndices: number[]; numClasses: number };
};

type BenchmarkRequest =
  | { type: "load"; candidate: CandidateConfig }
  | { type: "infer"; blob: Blob }
  | { type: "dispose" };

type BenchmarkResponse =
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

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = "/models/";
env.useBrowserCache = false;
env.useWasmCache = false;
env.experimental_useCrossOriginStorage = false;

const wasm = env.backends.onnx.wasm;
if (!wasm) throw new Error("ONNX WASM runtime unavailable");
wasm.numThreads = 1;
wasm.proxy = false;
wasm.wasmPaths = {
  mjs: new URL("/wasm/ort-wasm-simd-threaded.jsep.mjs", self.location.origin).href,
  wasm: new URL("/wasm/ort-wasm-simd-threaded.jsep.wasm", self.location.origin).href,
};

type OrtSessionLike = {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: ArrayLike<number> }>>;
  release?: () => Promise<void>;
};

let activeCandidate: CandidateConfig | null = null;
let activeModel: PreTrainedModel | null = null;
let activeSession: OrtSessionLike | null = null;
let activePipeline: ImageClassificationPipeline | null = null;
let activeInputName = "pixel_values";
let activeOutputName = "logits";

function post(message: BenchmarkResponse): void {
  self.postMessage(message);
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function softmax(logits: number[]): number[] {
  let maxVal = -Infinity;
  for (const v of logits) {
    if (v > maxVal) maxVal = v;
  }
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

async function disposeActive(): Promise<void> {
  if (activeModel) {
    try {
      await activeModel.dispose();
    } catch {
      // ignore cleanup failures
    }
    activeModel = null;
  }
  if (activePipeline) {
    try {
      await activePipeline.dispose();
    } catch {
      // ignore cleanup failures
    }
    activePipeline = null;
  }
  activeSession = null;
  activeCandidate = null;
}

async function handleLoad(candidate: CandidateConfig): Promise<void> {
  await disposeActive();
  const start = performance.now();

  if (candidate.preprocessingMode === "canvas") {
    activePipeline = await pipeline("image-classification", candidate.localDir, {
      dtype: "q8",
      device: "wasm",
      local_files_only: true,
    });
    activeCandidate = candidate;
    activeInputName = "pixel_values";
    activeOutputName = "logits";
    post({
      type: "loaded",
      loadMs: performance.now() - start,
      inputName: activeInputName,
      outputName: activeOutputName,
      backend: "wasm",
    });
    return;
  }

  const model = await PreTrainedModel.from_pretrained(candidate.localDir, {
    local_files_only: true,
    subfolder: candidate.subfolder,
    model_file_name: candidate.modelFileName,
    dtype: "fp32",
    device: "wasm",
  });
  const sessions = (model as unknown as { sessions: Record<string, OrtSessionLike> }).sessions;
  const session = sessions.model ?? Object.values(sessions)[0];
  if (!session) throw new Error("ONNX session missing after load");
  activeModel = model;
  activeSession = session;
  activeCandidate = candidate;
  activeInputName = session.inputNames[0] ?? "pixel_values";
  activeOutputName = session.outputNames[0] ?? "logits";

  post({
    type: "loaded",
    loadMs: performance.now() - start,
    inputName: activeInputName,
    outputName: activeOutputName,
    backend: "wasm",
  });
}

async function handleInfer(blob: Blob): Promise<void> {
  if (!activeCandidate) throw new Error("No candidate loaded");
  const bytes = await blob.arrayBuffer();
  const validation = validateImageBytes(bytes, blob.type);
  if (!validation.ok) throw new Error(validation.error.message);

  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hashSha256 = Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");

  const start = performance.now();
  const bitmap = await createImageBitmap(new Blob([bytes], { type: validation.info.mime }));
  let rgba: Uint8ClampedArray;
  let width: number;
  let height: number;
  try {
    width = bitmap.width;
    height = bitmap.height;
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas context unavailable");
    ctx.drawImage(bitmap, 0, 0);
    rgba = ctx.getImageData(0, 0, width, height).data;
  } finally {
    bitmap.close();
  }

  let score: number;
  let rawLogit: number | null = null;

  if (activeCandidate.preprocessingMode === "canvas") {
    if (!activePipeline) throw new Error("Pipeline unavailable");
    const raw = new RawImage(rgba, width, height, 4).rgb();
    const out = (await activePipeline(raw, { top_k: 2 })) as { label: string; score: number }[];
    const fake = out.find((row) => row.label.toLowerCase() === "fake");
    if (!fake || !Number.isFinite(fake.score)) throw new Error("Unexpected pipeline output");
    score = fake.score;
  } else {
    if (!activeSession) throw new Error("ONNX session unavailable");
    const tensorData = preprocessRgbaToNchw(rgba, width, height, activeCandidate.preprocess);
    const inputTensor = new Tensor("float32", tensorData.data, tensorData.dims);
    const ortTensor = (inputTensor as unknown as { ort_tensor: unknown }).ort_tensor;
    const outputs = await activeSession.run({ [activeInputName]: ortTensor });
    const outTensor = outputs[activeOutputName] ?? Object.values(outputs)[0];
    if (!outTensor) throw new Error("Model returned no output tensor");
    const logits = Array.from(outTensor.data, Number);

    if (activeCandidate.output.kind === "sigmoid") {
      const x = logits[0];
      if (x === undefined || !Number.isFinite(x)) throw new Error("Invalid single-logit output");
      rawLogit = x;
      score = sigmoid(activeCandidate.output.slope * x + activeCandidate.output.intercept);
    } else {
      if (logits.length !== activeCandidate.output.numClasses) {
        throw new Error(
          `Expected ${activeCandidate.output.numClasses} logits, got ${logits.length}`,
        );
      }
      const probs = softmax(logits);
      score = activeCandidate.output.aiIndices.reduce((acc, idx) => acc + (probs[idx] ?? 0), 0);
      if (logits.length === 2) {
        const aiIdx = activeCandidate.output.aiIndices[0] ?? 0;
        const realIdx = 1 - aiIdx;
        rawLogit = (logits[aiIdx] ?? 0) - (logits[realIdx] ?? 0);
      }
    }
  }

  post({
    type: "result",
    score,
    rawLogit,
    inferenceMs: performance.now() - start,
    hashSha256,
    width: validation.info.width,
    height: validation.info.height,
  });
}

self.addEventListener("message", (event: MessageEvent<BenchmarkRequest>) => {
  void (async () => {
    try {
      if (event.data.type === "load") {
        await handleLoad(event.data.candidate);
      } else if (event.data.type === "infer") {
        await handleInfer(event.data.blob);
      } else if (event.data.type === "dispose") {
        await disposeActive();
        post({ type: "disposed" });
      }
    } catch (error) {
      post({
        type: "error",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  })();
});
