import { validateImageBytes } from "../../shared/imageInfo";
import { preprocessRgbaToNchw } from "./imageResample";
import {
  descreenHalftone,
  detectPosterArtworkCrop,
  rectifyPosterRegion,
  validatePosterQuad,
  type PosterQuad,
} from "./perspectiveRectify";
import type { RasterBuffer } from "./pixelForensics";
import { cropRasterBuffer, validateCropRect, type NormalizedCropRect } from "./screenshotCrop";
import {
  ACTIVE_VISUAL_PROFILE,
  buildModelUrls,
  combineEnsembleLogOdds,
  combineEnsembleScores,
  getVisualBenchmarkSummaryForMode,
  getVisualProfileForTier,
  getVisualThresholdsForMode,
  interpretVisualScore,
  MAX_VISUAL_SCAN_BYTES,
  MAX_VISUAL_SCAN_PIXELS,
  PRINT_POSTER_LIMITATIONS,
  scoreFromLogits,
  VISUAL_MODEL_CACHE_NAME,
  type PerModelScore,
  type VisualBackend,
  type VisualCroppedRegion,
  type VisualCropSource,
  type VisualDetectorProfile,
  type VisualModelResult,
  type VisualModelSpec,
  type VisualScanMode,
  type VisualScanProgress,
  type VisualScanTier,
} from "./visualModel";
import {
  buildHotspotGrid,
  HOTSPOT_GRID_COLS,
  HOTSPOT_GRID_ROWS,
  sliceHotspotTile,
  summarizeHotspotPeak,
  type HotspotTileScore,
  type VisualHotspotResult,
} from "./visualHotspots";
import {
  aggregateMultiViewScores,
  combinePosterMultiViewScores,
  extractNativeDetailPatches,
  extractPosterCenterCrop,
  extractPosterInteriorTiles,
  type MultiViewScoreSample,
  type VisualMultiCropSummary,
} from "./visualMultiCrop";

export type VisualWorkerRequest =
  | {
      type: "scan";
      requestId: number;
      blob: Blob;
      scanTier?: VisualScanTier;
      scanMode?: VisualScanMode;
      rectifiedBuffer?: RasterBuffer;
      /** Optional normalized [0, 1] poster quad to perspective-straighten directly from full native pixels. */
      posterQuad?: PosterQuad;
      /** When true alongside `posterQuad`, runs automatic inner-artwork border/title trimming on the straightened sheet. */
      autoTrimArtwork?: boolean;
      descreen?: boolean;
      cropRect?: NormalizedCropRect;
      cropSource?: VisualCropSource;
    }
  | {
      type: "hotspot";
      requestId: number;
      blob: Blob;
      /** Optional normalized [0, 1] crop rect sliced from a full-resolution decoded copy. */
      cropRect?: NormalizedCropRect;
      cropSource?: VisualCropSource;
    }
  | { type: "cancel"; requestId: number }
  | { type: "dispose" };

export type VisualWorkerResponse =
  | { type: "progress"; requestId: number; progress: VisualScanProgress }
  | { type: "result"; requestId: number; result: VisualModelResult }
  | { type: "hotspot-result"; requestId: number; result: VisualHotspotResult }
  | { type: "error"; requestId: number; code: string; message: string }
  | { type: "disposed" };

type OrtSessionLike = {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: ArrayLike<number> }>>;
  release?: () => Promise<void>;
};

type LoadedModelRuntime = {
  spec: VisualModelSpec;
  dispose: () => Promise<void>;
  session: OrtSessionLike;
  inputName: string;
  outputName: string;
  backend: VisualBackend;
};

type TransformersModule = typeof import("@huggingface/transformers");

let transformersPromise: Promise<TransformersModule> | null = null;
const loadedRuntimes = new Map<string, LoadedModelRuntime>();
const cancelledRequestIds = new Set<number>();
let taskQueue: Promise<void> = Promise.resolve();

function enqueueTask(task: () => Promise<void>): void {
  taskQueue = taskQueue.then(task, task);
}

function post(message: VisualWorkerResponse): void {
  self.postMessage(message);
}

async function loadTransformers(): Promise<TransformersModule> {
  if (!transformersPromise) {
    transformersPromise = import("@huggingface/transformers");
  }
  return await transformersPromise;
}

async function sha256Hex(bytes: ArrayBuffer | Uint8Array): Promise<string> {
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const copy = new Uint8Array(view.byteLength);
  copy.set(view);
  const digest = await crypto.subtle.digest("SHA-256", copy);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** Probes browser WebGPU availability cleanly without throwing in unsupported engines. */
async function detectWebGpuSupport(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
    if (!gpu || typeof gpu.requestAdapter !== "function") return false;
    const adapter = await gpu.requestAdapter();
    return adapter !== null && adapter !== undefined;
  } catch {
    return false;
  }
}

async function openModelCache(): Promise<Cache | null> {
  try {
    if (typeof caches === "undefined") return null;
    return await caches.open(VISUAL_MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function streamResponseWithProgress(
  response: Response,
  expectedBytes: number,
  onChunk: (loaded: number, total: number) => void,
): Promise<Uint8Array> {
  const contentLengthHeader = Number(response.headers.get("content-length") ?? 0);
  const totalBytes =
    Number.isFinite(contentLengthHeader) && contentLengthHeader > 0
      ? contentLengthHeader
      : expectedBytes;

  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    onChunk(buf.byteLength, totalBytes);
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let lastEmitAt = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;
    loaded += value.byteLength;
    if (loaded > expectedBytes + 1024 * 1024) {
      await reader.cancel();
      throw new Error("Model download exceeded the pinned artifact size.");
    }
    chunks.push(value);
    const now = performance.now();
    if (now - lastEmitAt >= 80 || loaded >= totalBytes) {
      lastEmitAt = now;
      onChunk(loaded, totalBytes);
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onChunk(loaded, totalBytes);
  return merged;
}

/**
 * Fetches model weights with Cache API persistence, same-origin self-hosted
 * preference, pinned Hugging Face Hub fallback, real-time streaming progress,
 * and strict SHA-256 verification before any bytes enter ONNX Runtime.
 */
async function fetchVerifiedModelBytes(
  spec: VisualModelSpec,
  baseLoaded: number,
  grandTotal: number,
  emitProgress: (progress: VisualScanProgress) => void,
): Promise<Uint8Array> {
  const origin =
    typeof self.location?.origin === "string" && self.location.origin !== "null"
      ? self.location.origin
      : undefined;
  const { localUrl, localPartUrls, hubUrl, cacheKey } = buildModelUrls(spec, origin);
  const cache = await openModelCache();

  // 1. Browser Cache API hit (instant subsequent scans, zero network)
  if (cache) {
    try {
      const cached = await cache.match(cacheKey);
      if (cached && cached.ok) {
        const bytes = new Uint8Array(await cached.arrayBuffer());
        if (bytes.byteLength === spec.sizeBytes && (await sha256Hex(bytes)) === spec.sha256) {
          emitProgress({
            phase: "downloading",
            percent: Math.min(
              100,
              Math.round(((baseLoaded + bytes.byteLength) / grandTotal) * 100),
            ),
            bytesLoaded: baseLoaded + bytes.byteLength,
            bytesTotal: grandTotal,
            detail: `Loaded ${spec.label} from browser cache`,
          });
          return bytes;
        }
        await cache.delete(cacheKey).catch(() => {});
      }
    } catch {
      // Cache read failure is non-fatal; proceed to fetch.
    }
  }

  const reportChunk = (loaded: number, total: number, sourceLabel: string) => {
    const overallLoaded = baseLoaded + loaded;
    const overallTotal = Math.max(grandTotal, baseLoaded + total);
    emitProgress({
      phase: "downloading",
      percent: Math.min(100, Math.round((overallLoaded / overallTotal) * 100)),
      bytesLoaded: overallLoaded,
      bytesTotal: overallTotal,
      detail: `Downloading ${spec.label} (${sourceLabel})…`,
    });
  };

  let verifiedBytes: Uint8Array | null = null;
  let integrityMismatch = false;

  // 2a. Try same-origin sharded static assets (`/models/<slug>/<onnxPath>.part0..N-1`) first (zero external network).
  if (origin && localPartUrls.length > 1) {
    try {
      const parts: Uint8Array[] = [];
      let loadedSoFar = 0;
      let allPartsOk = true;
      const expectedPartMax = Math.ceil(spec.sizeBytes / localPartUrls.length) + 1024 * 1024;
      for (let i = 0; i < localPartUrls.length; i++) {
        const partUrl = localPartUrls[i]!;
        const partResp = await fetch(partUrl, {
          credentials: "same-origin",
          cache: "default",
        });
        const contentType = (partResp.headers.get("content-type") ?? "").toLowerCase();
        if (!partResp.ok || contentType.includes("text/html")) {
          allPartsOk = false;
          break;
        }
        const prefixLoaded = loadedSoFar;
        const partBytes = await streamResponseWithProgress(
          partResp,
          expectedPartMax,
          (partLoaded) =>
            reportChunk(
              Math.min(spec.sizeBytes, prefixLoaded + partLoaded),
              spec.sizeBytes,
              `same-origin part ${i + 1}/${localPartUrls.length}`,
            ),
        );
        loadedSoFar += partBytes.byteLength;
        if (loadedSoFar > spec.sizeBytes + 1024 * 1024) {
          allPartsOk = false;
          integrityMismatch = true;
          break;
        }
        parts.push(partBytes);
      }
      if (allPartsOk && loadedSoFar === spec.sizeBytes) {
        const merged = new Uint8Array(loadedSoFar);
        let offset = 0;
        for (const p of parts) {
          merged.set(p, offset);
          offset += p.byteLength;
        }
        if ((await sha256Hex(merged)) === spec.sha256) {
          verifiedBytes = merged;
        } else {
          integrityMismatch = true;
        }
      } else if (allPartsOk) {
        integrityMismatch = true;
      }
    } catch {
      // Sharded same-origin assets unavailable; fall through to unsharded local asset.
    }
  }

  // 2b. Try unsharded same-origin self-hosted `/models/<slug>/<onnxPath>` (zero external network).
  if (!verifiedBytes && origin) {
    try {
      const localResp = await fetch(localUrl, {
        credentials: "same-origin",
        cache: "default",
      });
      const contentType = (localResp.headers.get("content-type") ?? "").toLowerCase();
      if (localResp.ok && !contentType.includes("text/html")) {
        const bytes = await streamResponseWithProgress(localResp, spec.sizeBytes, (loaded, total) =>
          reportChunk(loaded, total, "local asset"),
        );
        if (bytes.byteLength === spec.sizeBytes && (await sha256Hex(bytes)) === spec.sha256) {
          verifiedBytes = bytes;
        } else {
          integrityMismatch = true;
        }
      }
    } catch {
      // Same-origin model not hosted; fall through to pinned remote fallback if configured.
    }
  }

  // 3. Fallback to exact pinned Hugging Face Hub revision only when configured.
  if (!verifiedBytes && hubUrl) {
    const hubResp = await fetch(hubUrl, {
      mode: "cors",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    if (!hubResp.ok) {
      throw new Error(
        `Could not download model weights (HTTP ${hubResp.status}). Check your network connection and retry.`,
      );
    }
    const bytes = await streamResponseWithProgress(hubResp, spec.sizeBytes, (loaded, total) =>
      reportChunk(loaded, total, "pinned Hugging Face revision"),
    );
    const actualSha = await sha256Hex(bytes);
    if (bytes.byteLength !== spec.sizeBytes || actualSha !== spec.sha256) {
      throw new Error(
        "Downloaded model weights failed SHA-256 integrity verification and were rejected.",
      );
    }
    verifiedBytes = bytes;
  }

  if (!verifiedBytes) {
    throw new Error(
      integrityMismatch
        ? "Downloaded model weights failed SHA-256 integrity verification and were rejected."
        : "Could not download verified model weights. Check your network connection and retry.",
    );
  }

  // Persist verified weights in Cache API so subsequent scans are instant.
  if (cache) {
    try {
      const storedCopy = new Uint8Array(verifiedBytes.byteLength);
      storedCopy.set(verifiedBytes);
      await cache.put(
        cacheKey,
        new Response(storedCopy, {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(verifiedBytes.byteLength),
          },
        }),
      );
    } catch {
      // Storage quota or private-browsing cache errors are non-fatal.
    }
  }

  return verifiedBytes;
}

async function createRuntimeForSpec(
  transformers: TransformersModule,
  spec: VisualModelSpec,
  verifiedBytes: Uint8Array,
  preferWebGpu: boolean,
): Promise<LoadedModelRuntime> {
  const { env, PreTrainedModel } = transformers;

  // Serve strictly our in-memory SHA-256-verified bytes to Transformers.js; block any hidden remote fetches.
  const configBody = JSON.stringify({
    model_type: "vit",
    architectures: ["ViTForImageClassification"],
  });

  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = "/models/";
  env.useBrowserCache = false;
  env.useCustomCache = true;
  env.experimental_useCrossOriginStorage = false;
  env.customCache = {
    match: async (request: string | URL | Request) => {
      const url =
        typeof request === "string" ? request : request instanceof URL ? request.href : request.url;
      if (url.endsWith("config.json")) {
        return new Response(configBody, {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith(".onnx")) {
        const copy = new Uint8Array(verifiedBytes.byteLength);
        copy.set(verifiedBytes);
        return new Response(copy, {
          status: 200,
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(verifiedBytes.byteLength),
          },
        });
      }
      return undefined;
    },
    put: async () => {},
  };

  if (env.backends.onnx.wasm) {
    env.backends.onnx.wasm.numThreads = 1;
    env.backends.onnx.wasm.proxy = false;
  }

  const devicesToTry: VisualBackend[] = preferWebGpu ? ["webgpu", "wasm"] : ["wasm"];
  let lastError: unknown = null;

  for (const device of devicesToTry) {
    try {
      const model = await PreTrainedModel.from_pretrained(spec.localSlug, {
        local_files_only: true,
        subfolder: spec.subfolder,
        model_file_name: spec.modelFileName,
        dtype: "fp32",
        device,
      });
      const sessions = (model as unknown as { sessions: Record<string, OrtSessionLike> }).sessions;
      const session = sessions.model ?? Object.values(sessions)[0];
      if (!session) throw new Error("ONNX Runtime session was not created.");
      return {
        spec,
        dispose: async () => {
          await model.dispose();
        },
        session,
        inputName: session.inputNames[0] ?? "pixel_values",
        outputName: session.outputNames[0] ?? "logits",
        backend: device,
      };
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error("Failed to initialize ONNX Runtime session in browser.");
}

async function ensureLoaded(
  profile: VisualDetectorProfile,
  emitProgress: (progress: VisualScanProgress) => void,
): Promise<{ runtimes: LoadedModelRuntime[]; backend: VisualBackend; loadMs: number }> {
  const missingSpecs = profile.models.filter((spec) => !loadedRuntimes.has(spec.id));
  if (missingSpecs.length === 0) {
    const runtimes = profile.models.map((spec) => loadedRuntimes.get(spec.id)!);
    const backend: VisualBackend = runtimes.every((r) => r.backend === "webgpu")
      ? "webgpu"
      : "wasm";
    return { runtimes, backend, loadMs: 0 };
  }

  const start = performance.now();
  const pendingBytesTotal = missingSpecs.reduce((sum, spec) => sum + spec.sizeBytes, 0);
  const verifiedBuffers: Uint8Array[] = [];
  let loadedBytes = 0;

  for (const spec of missingSpecs) {
    const bytes = await fetchVerifiedModelBytes(spec, loadedBytes, pendingBytesTotal, emitProgress);
    verifiedBuffers.push(bytes);
    loadedBytes += bytes.byteLength;
  }

  emitProgress({
    phase: "initializing",
    percent: 15,
    bytesLoaded: pendingBytesTotal,
    bytesTotal: pendingBytesTotal,
    detail: "Initializing local ONNX runtime (WebGPU / WebAssembly)…",
  });

  const [transformers, hasWebGpu] = await Promise.all([loadTransformers(), detectWebGpuSupport()]);

  for (let i = 0; i < missingSpecs.length; i++) {
    const spec = missingSpecs[i]!;
    const buffer = verifiedBuffers[i]!;
    emitProgress({
      phase: "initializing",
      percent: Math.round(25 + ((i + 0.5) / missingSpecs.length) * 70),
      bytesLoaded: pendingBytesTotal,
      bytesTotal: pendingBytesTotal,
      detail: `Compiling ${spec.label} (${hasWebGpu ? "WebGPU with WASM fallback" : "WebAssembly"})…`,
    });
    const runtime = await createRuntimeForSpec(transformers, spec, buffer, hasWebGpu);
    loadedRuntimes.set(spec.id, runtime);
  }

  const runtimes = profile.models.map((spec) => loadedRuntimes.get(spec.id)!);
  const effectiveBackend: VisualBackend = runtimes.every((r) => r.backend === "webgpu")
    ? "webgpu"
    : "wasm";

  emitProgress({
    phase: "initializing",
    percent: 100,
    bytesLoaded: pendingBytesTotal,
    bytesTotal: pendingBytesTotal,
    detail: `Ready (${effectiveBackend.toUpperCase()})`,
  });

  return { runtimes, backend: effectiveBackend, loadMs: performance.now() - start };
}

async function decodeOriginalRgba(
  bytes: ArrayBuffer,
  mime: string,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  // Decode a fresh view of the untouched original bytes; never mutates the caller's Blob.
  const bitmap = await createImageBitmap(new Blob([bytes], { type: mime }));
  try {
    const width = bitmap.width;
    const height = bitmap.height;
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Browser 2D decoding context is unavailable.");
    ctx.drawImage(bitmap, 0, 0);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    return { rgba, width, height };
  } finally {
    bitmap.close();
  }
}

type VisualScanRequest = Extract<VisualWorkerRequest, { type: "scan" }>;
type VisualHotspotRequest = Extract<VisualWorkerRequest, { type: "hotspot" }>;

async function runSingleView(
  transformers: TransformersModule,
  runtime: LoadedModelRuntime,
  viewRgba: Uint8ClampedArray,
  viewW: number,
  viewH: number,
): Promise<{ score: number; rawLogit: number | null }> {
  const preprocessed = preprocessRgbaToNchw(viewRgba, viewW, viewH, runtime.spec.preprocess);
  const inputTensor = new transformers.Tensor("float32", preprocessed.data, preprocessed.dims);
  const ortTensor = (inputTensor as unknown as { ort_tensor: unknown }).ort_tensor;
  const outputs = await runtime.session.run({ [runtime.inputName]: ortTensor });
  const outTensor = outputs[runtime.outputName] ?? Object.values(outputs)[0];
  if (!outTensor) {
    throw new Error(`Model ${runtime.spec.id} produced no output tensor.`);
  }
  return scoreFromLogits(outTensor.data, runtime.spec.output);
}

function isValidDerivedBuffer(buffer: RasterBuffer): boolean {
  return (
    Number.isInteger(buffer.width) &&
    Number.isInteger(buffer.height) &&
    buffer.width >= 2 &&
    buffer.height >= 2 &&
    buffer.width * buffer.height <= MAX_VISUAL_SCAN_PIXELS &&
    buffer.data instanceof Uint8ClampedArray &&
    buffer.data.length >= buffer.width * buffer.height * 4
  );
}

async function handleScan(request: VisualScanRequest): Promise<void> {
  const {
    requestId,
    blob,
    rectifiedBuffer,
    posterQuad,
    autoTrimArtwork,
    descreen,
    cropRect,
    cropSource,
  } = request;
  const scanMode: VisualScanMode =
    request.scanMode ?? (rectifiedBuffer || posterQuad ? "printed-poster" : "standard");

  const emitProgress = (progress: VisualScanProgress) => {
    post({ type: "progress", requestId, progress });
  };

  if (!(blob instanceof Blob) || blob.size === 0) {
    post({
      type: "error",
      requestId,
      code: "invalid_image",
      message: "No image data was provided.",
    });
    return;
  }
  if (blob.size > MAX_VISUAL_SCAN_BYTES) {
    post({
      type: "error",
      requestId,
      code: "too_large",
      message: "Deep visual AI scan supports images up to 10 MB.",
    });
    return;
  }

  if (rectifiedBuffer !== undefined && !isValidDerivedBuffer(rectifiedBuffer)) {
    post({
      type: "error",
      requestId,
      code: "invalid_rectified_buffer",
      message: "The straightened poster image buffer is invalid.",
    });
    return;
  }

  if (!rectifiedBuffer && posterQuad !== undefined) {
    const quadCheck = validatePosterQuad(posterQuad);
    if (!quadCheck.valid || quadCheck.orientation !== "cw") {
      post({
        type: "error",
        requestId,
        code: "invalid_poster_quad",
        message: "The detected poster quadrilateral is invalid.",
      });
      return;
    }
  }

  if (!rectifiedBuffer && !posterQuad && cropRect !== undefined) {
    const cropCheck = validateCropRect(cropRect);
    if (!cropCheck.valid) {
      post({
        type: "error",
        requestId,
        code: "invalid_crop_rect",
        message: cropCheck.reason,
      });
      return;
    }
  }

  // Always validate and hash the exact untouched original Blob bytes.
  const bytes = await blob.arrayBuffer();
  const validation = validateImageBytes(bytes, blob.type);
  if (!validation.ok) {
    post({
      type: "error",
      requestId,
      code: validation.error.code,
      message: validation.error.message,
    });
    return;
  }
  if (validation.info.width * validation.info.height > MAX_VISUAL_SCAN_PIXELS) {
    post({
      type: "error",
      requestId,
      code: "dimensions",
      message: "Image exceeds the 40-megapixel safety limit.",
    });
    return;
  }

  const inputSha256 = await sha256Hex(bytes);
  const scanTier: VisualScanTier = request.scanTier === "deep" ? "deep" : "standard";
  const profile = getVisualProfileForTier(scanTier);
  const effectiveTier: VisualScanTier =
    scanTier === "deep" && profile.models.length > 1 ? "deep" : "standard";
  const { runtimes, backend, loadMs } = await ensureLoaded(profile, emitProgress);
  const transformers = await loadTransformers();

  const shouldAutoStraighten = Boolean(!rectifiedBuffer && posterQuad);
  const shouldDescreen = Boolean((rectifiedBuffer || shouldAutoStraighten) && descreen === true);
  const shouldCropScreenshot = Boolean(!rectifiedBuffer && !shouldAutoStraighten && cropRect);
  emitProgress({
    phase: "inferring",
    percent: 15,
    bytesLoaded: profile.totalSizeBytes,
    bytesTotal: profile.totalSizeBytes,
    detail: shouldAutoStraighten
      ? shouldDescreen
        ? "Auto-straightening poster, reducing halftone dots, and running local neural inference…"
        : "Auto-straightening poster and running local neural inference…"
      : shouldDescreen
        ? "Applying selective 2D FFT halftone de-screen and running local neural inference…"
        : rectifiedBuffer
          ? "Scoring straightened poster artwork with local neural inference…"
          : shouldCropScreenshot
            ? "Cropping phone screenshot UI and running local neural inference…"
            : "Running Pillow-parity resampling and local neural inference…",
  });

  const inferStart = performance.now();
  let rgba: Uint8ClampedArray;
  let width: number;
  let height: number;
  let descreened = false;
  let autoTrimmedPosterArtwork = false;
  let croppedRegion: VisualCroppedRegion | undefined;

  if (rectifiedBuffer) {
    if (shouldDescreen) {
      const cleaned = descreenHalftone(rectifiedBuffer, {
        method: "fft-notch",
        flattenIllumination: false,
      });
      rgba = cleaned.data;
      width = cleaned.width;
      height = cleaned.height;
      descreened = true;
    } else {
      rgba = rectifiedBuffer.data;
      width = rectifiedBuffer.width;
      height = rectifiedBuffer.height;
    }
  } else {
    const decoded = await decodeOriginalRgba(bytes, validation.info.mime);
    if (posterQuad) {
      const rectified = rectifyPosterRegion(
        { width: decoded.width, height: decoded.height, data: decoded.rgba },
        posterQuad,
        {
          maxDimension: 1280,
          coordinateMode: "normalized",
          interpolation: "bicubic",
        },
      );
      let working: RasterBuffer = {
        width: rectified.width,
        height: rectified.height,
        data: rectified.data,
      };
      if (autoTrimArtwork !== false) {
        const inner = detectPosterArtworkCrop(working);
        if (inner.detected) {
          working = cropRasterBuffer(working, inner.cropRect);
          autoTrimmedPosterArtwork = true;
        }
      }
      if (shouldDescreen) {
        const cleaned = descreenHalftone(working, {
          method: "fft-notch",
          flattenIllumination: false,
        });
        rgba = cleaned.data;
        width = cleaned.width;
        height = cleaned.height;
        descreened = true;
      } else {
        rgba = working.data;
        width = working.width;
        height = working.height;
      }
    } else if (cropRect) {
      const cropped = cropRasterBuffer(
        { width: decoded.width, height: decoded.height, data: decoded.rgba },
        cropRect,
      );
      rgba = cropped.data;
      width = cropped.width;
      height = cropped.height;
      croppedRegion = {
        rect: { ...cropRect },
        source: cropSource ?? "auto-screenshot",
        croppedWidth: cropped.width,
        croppedHeight: cropped.height,
        originalWidth: decoded.width,
        originalHeight: decoded.height,
      };
    } else {
      rgba = decoded.rgba;
      width = decoded.width;
      height = decoded.height;
    }
  }

  const thresholds = getVisualThresholdsForMode(scanMode, profile);
  const workingRaster: RasterBuffer = { width, height, data: rgba };
  const isStraightenedPoster = Boolean(rectifiedBuffer || shouldAutoStraighten);
  const maxPatchesNeeded =
    scanMode === "standard"
      ? Math.max(0, ...runtimes.map((r) => r.spec.multiCropMaxPatches ?? 0))
      : 0;
  const nativePatches =
    maxPatchesNeeded > 0
      ? extractNativeDetailPatches(workingRaster, { maxPatches: maxPatchesNeeded })
      : [];
  const posterCenterCrop =
    scanMode === "printed-poster" ? extractPosterCenterCrop(workingRaster) : null;
  const posterInteriorTiles =
    scanMode === "printed-poster" && isStraightenedPoster
      ? extractPosterInteriorTiles(workingRaster)
      : [];

  const perModel: PerModelScore[] = [];
  let primaryMultiCrop: VisualMultiCropSummary | undefined;

  for (let i = 0; i < runtimes.length; i++) {
    const runtime = runtimes[i]!;
    const modelStart = performance.now();
    const globalOut = await runSingleView(transformers, runtime, rgba, width, height);
    const patchLimit =
      scanMode === "standard" ? Math.max(0, runtime.spec.multiCropMaxPatches ?? 0) : 0;
    const patchesForModel = patchLimit > 0 ? nativePatches.slice(0, patchLimit) : [];

    let finalScore = globalOut.score;
    let finalLogit = globalOut.rawLogit;

    if (scanMode === "printed-poster" && posterCenterCrop) {
      const posterExtraViews = 1 + posterInteriorTiles.length;
      emitProgress({
        phase: "inferring",
        percent: Math.round(20 + ((i + 1 / (posterExtraViews + 1)) / runtimes.length) * 75),
        bytesLoaded: profile.totalSizeBytes,
        bytesTotal: profile.totalSizeBytes,
        detail: `Scanning poster interior center view (${runtime.spec.label})…`,
      });
      const centerOut = await runSingleView(
        transformers,
        runtime,
        posterCenterCrop.data,
        posterCenterCrop.width,
        posterCenterCrop.height,
      );
      const tileScores: number[] = [];
      for (let tIdx = 0; tIdx < posterInteriorTiles.length; tIdx++) {
        const tile = posterInteriorTiles[tIdx]!;
        emitProgress({
          phase: "inferring",
          percent: Math.round(
            20 + ((i + (tIdx + 2) / (posterExtraViews + 1)) / runtimes.length) * 75,
          ),
          bytesLoaded: profile.totalSizeBytes,
          bytesTotal: profile.totalSizeBytes,
          detail: `Scanning poster interior tile ${tIdx + 1}/${posterInteriorTiles.length} (${runtime.spec.label})…`,
        });
        const tileOut = await runSingleView(
          transformers,
          runtime,
          tile.data,
          tile.width,
          tile.height,
        );
        tileScores.push(tileOut.score);
      }
      const posterAgg = combinePosterMultiViewScores(globalOut.score, centerOut.score, tileScores);
      finalScore = posterAgg.score;
      finalLogit = null;
    } else if (patchesForModel.length > 0) {
      const patchSamples: MultiViewScoreSample[] = [];
      for (let pIdx = 0; pIdx < patchesForModel.length; pIdx++) {
        const patch = patchesForModel[pIdx]!;
        emitProgress({
          phase: "inferring",
          percent: Math.round(
            20 + ((i + (pIdx + 1) / (patchesForModel.length + 1)) / runtimes.length) * 75,
          ),
          bytesLoaded: profile.totalSizeBytes,
          bytesTotal: profile.totalSizeBytes,
          detail: `Scanning native 1:1 patch ${pIdx + 1}/${patchesForModel.length} (${runtime.spec.label})…`,
        });
        const pOut = await runSingleView(
          transformers,
          runtime,
          patch.buffer.data,
          patch.buffer.width,
          patch.buffer.height,
        );
        patchSamples.push({ ...pOut, rect: patch.rect });
      }
      const agg = aggregateMultiViewScores(globalOut, patchSamples, runtime.spec.output, {
        moderateThreshold: thresholds.moderateMin,
      });
      finalScore = agg.score;
      finalLogit = agg.rawLogit;
      if (i === 0 && agg.summary) {
        primaryMultiCrop = agg.summary;
      }
    }

    const effectiveWeight =
      scanMode === "printed-poster" && runtime.spec.posterWeight !== undefined
        ? runtime.spec.posterWeight
        : runtime.spec.weight;
    perModel.push({
      modelId: runtime.spec.id,
      modelLabel: runtime.spec.label,
      weight: effectiveWeight,
      rawScore: finalScore,
      rawLogit: finalLogit,
      inferenceMs: Number((performance.now() - modelStart).toFixed(1)),
    });
    emitProgress({
      phase: "inferring",
      percent: Math.round(25 + ((i + 1) / runtimes.length) * 75),
      bytesLoaded: profile.totalSizeBytes,
      bytesTotal: profile.totalSizeBytes,
      detail: `Completed ${runtime.spec.label}`,
    });
  }

  const scoreInputs = perModel.map((m) => ({ score: m.rawScore, weight: m.weight }));
  const aiScore =
    profile.ensembleMethod === "log-odds"
      ? combineEnsembleLogOdds(scoreInputs)
      : combineEnsembleScores(scoreInputs);
  const interpreted = interpretVisualScore(aiScore, thresholds, scanMode);
  const totalInferenceMs = Number((performance.now() - inferStart).toFixed(1));

  const posterMultiViewNote =
    posterInteriorTiles.length > 0
      ? ` + multi-view poster scan (whole + 75% center + ${posterInteriorTiles.length} interior tiles)`
      : " + multi-view poster scan (whole + 75% center)";

  const preprocessingParity =
    rectifiedBuffer || shouldAutoStraighten
      ? `${profile.preprocessingParity} · ${shouldAutoStraighten ? "Auto-straightened" : "Straightened"} poster${autoTrimmedPosterArtwork ? " + inner artwork trim" : " crop"}${descreened ? " + selective 2D FFT halftone notch" : ""}${posterMultiViewNote}`
      : croppedRegion
        ? `${profile.preprocessingParity} · ${croppedRegion.source === "auto-screenshot" ? "Auto-cropped" : "Cropped"} screenshot region (${croppedRegion.croppedWidth}×${croppedRegion.croppedHeight} from ${croppedRegion.originalWidth}×${croppedRegion.originalHeight})`
        : scanMode === "printed-poster"
          ? `${profile.preprocessingParity} · Printed-poster thresholds${posterMultiViewNote}`
          : profile.preprocessingParity;

  const limitations =
    scanMode === "printed-poster" ? [...PRINT_POSTER_LIMITATIONS] : [...profile.limitations];

  const result: VisualModelResult = {
    modelId: profile.id,
    modelLabel: profile.label,
    revision: profile.revision,
    backend,
    scanTier: effectiveTier,
    aiScore: Number(aiScore.toFixed(4)),
    verdict: interpreted.verdict,
    verdictLabel: interpreted.verdictLabel,
    summary: interpreted.summary,
    scanMode,
    descreened,
    ...(croppedRegion ? { croppedRegion } : {}),
    ...(primaryMultiCrop ? { multiCrop: primaryMultiCrop } : {}),
    ...(perModel.length > 1 ? { perModel } : {}),
    inferenceMs: totalInferenceMs,
    loadMs: Number(loadMs.toFixed(1)),
    preprocessingParity,
    benchmarkSummary: getVisualBenchmarkSummaryForMode(scanMode, profile),
    limitations,
    inputSha256,
  };

  post({ type: "result", requestId, result });
}

async function handleHotspot(request: VisualHotspotRequest): Promise<void> {
  const { requestId, blob, cropRect, cropSource } = request;
  const emitProgress = (progress: VisualScanProgress) => {
    if (!cancelledRequestIds.has(requestId)) {
      post({ type: "progress", requestId, progress });
    }
  };

  try {
    if (cancelledRequestIds.has(requestId)) return;

    if (!(blob instanceof Blob) || blob.size === 0) {
      post({
        type: "error",
        requestId,
        code: "invalid_image",
        message: "No image data was provided.",
      });
      return;
    }
    if (blob.size > MAX_VISUAL_SCAN_BYTES) {
      post({
        type: "error",
        requestId,
        code: "too_large",
        message: "Spatial AI hotspot map supports images up to 10 MB.",
      });
      return;
    }
    if (cropRect !== undefined) {
      const cropCheck = validateCropRect(cropRect);
      if (!cropCheck.valid) {
        post({
          type: "error",
          requestId,
          code: "invalid_crop_rect",
          message: cropCheck.reason,
        });
        return;
      }
    }

    const bytes = await blob.arrayBuffer();
    if (cancelledRequestIds.has(requestId)) return;

    const validation = validateImageBytes(bytes, blob.type);
    if (!validation.ok) {
      post({
        type: "error",
        requestId,
        code: validation.error.code,
        message: validation.error.message,
      });
      return;
    }
    if (validation.info.width * validation.info.height > MAX_VISUAL_SCAN_PIXELS) {
      post({
        type: "error",
        requestId,
        code: "dimensions",
        message: "Image exceeds the 40-megapixel safety limit.",
      });
      return;
    }

    const inputSha256 = await sha256Hex(bytes);
    if (cancelledRequestIds.has(requestId)) return;

    // Reuse the ALREADY-LOADED ViT-384 ONNX session (zero extra downloads when warm).
    const profile = ACTIVE_VISUAL_PROFILE;
    const { runtimes, backend, loadMs } = await ensureLoaded(profile, emitProgress);
    const runtime = runtimes[0];
    if (!runtime) {
      throw new Error("Primary ViT-384 ONNX runtime is unavailable.");
    }
    if (cancelledRequestIds.has(requestId)) return;

    const transformers = await loadTransformers();
    if (cancelledRequestIds.has(requestId)) return;

    const inferStart = performance.now();
    const decoded = await decodeOriginalRgba(bytes, validation.info.mime);
    if (cancelledRequestIds.has(requestId)) return;

    let workingRaster: RasterBuffer = {
      width: decoded.width,
      height: decoded.height,
      data: decoded.rgba,
    };
    let croppedRegion: VisualCroppedRegion | undefined;
    if (cropRect) {
      const cropped = cropRasterBuffer(workingRaster, cropRect);
      workingRaster = cropped;
      croppedRegion = {
        rect: { ...cropRect },
        source: cropSource ?? "auto-screenshot",
        croppedWidth: cropped.width,
        croppedHeight: cropped.height,
        originalWidth: decoded.width,
        originalHeight: decoded.height,
      };
    }

    const gridTiles = buildHotspotGrid(workingRaster.width, workingRaster.height, {
      rows: HOTSPOT_GRID_ROWS,
      cols: HOTSPOT_GRID_COLS,
    });
    const scoredTiles: HotspotTileScore[] = [];

    for (let i = 0; i < gridTiles.length; i += 1) {
      if (cancelledRequestIds.has(requestId)) return;
      const tile = gridTiles[i]!;
      emitProgress({
        phase: "inferring",
        percent: Math.round((i / gridTiles.length) * 100),
        bytesLoaded: 0,
        bytesTotal: 0,
        detail: `Mapping region ${i + 1}/${gridTiles.length} (${tile.regionLabel})…`,
      });
      const crop = sliceHotspotTile(workingRaster, tile);
      const out = await runSingleView(transformers, runtime, crop.data, crop.width, crop.height);
      if (cancelledRequestIds.has(requestId)) return;
      scoredTiles.push({
        ...tile,
        score: Number(out.score.toFixed(4)),
        rawLogit: out.rawLogit,
      });
    }

    emitProgress({
      phase: "inferring",
      percent: 100,
      bytesLoaded: 0,
      bytesTotal: 0,
      detail: "Rendering spatial hotspot map…",
    });

    const peak = summarizeHotspotPeak(scoredTiles);
    const result: VisualHotspotResult = {
      modelId: runtime.spec.id,
      modelLabel: runtime.spec.label,
      backend,
      rows: HOTSPOT_GRID_ROWS,
      cols: HOTSPOT_GRID_COLS,
      imageWidth: workingRaster.width,
      imageHeight: workingRaster.height,
      tiles: scoredTiles,
      peak,
      inferenceMs: Number((performance.now() - inferStart).toFixed(1)),
      loadMs: Number(loadMs.toFixed(1)),
      ...(croppedRegion ? { croppedRegion } : {}),
      inputSha256,
    };

    if (!cancelledRequestIds.has(requestId)) {
      post({ type: "hotspot-result", requestId, result });
    }
  } finally {
    cancelledRequestIds.delete(requestId);
  }
}

async function disposeAll(): Promise<void> {
  cancelledRequestIds.clear();
  if (loadedRuntimes.size > 0) {
    for (const runtime of loadedRuntimes.values()) {
      await runtime.dispose().catch(() => {});
    }
    loadedRuntimes.clear();
  }
  post({ type: "disposed" });
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (event: MessageEvent<VisualWorkerRequest>) => {
    const msg = event.data;
    if (msg.type === "cancel") {
      cancelledRequestIds.add(msg.requestId);
      return;
    }
    if (msg.type === "dispose") {
      enqueueTask(() => disposeAll());
      return;
    }
    if (msg.type === "scan") {
      enqueueTask(() =>
        handleScan(msg).catch((error: unknown) => {
          const message =
            error instanceof Error && error.message
              ? error.message
              : "The local visual AI scan could not complete.";
          post({ type: "error", requestId: msg.requestId, code: "visual_scan_failed", message });
        }),
      );
      return;
    }
    if (msg.type === "hotspot") {
      enqueueTask(() =>
        handleHotspot(msg).catch((error: unknown) => {
          if (cancelledRequestIds.has(msg.requestId)) {
            cancelledRequestIds.delete(msg.requestId);
            return;
          }
          const message =
            error instanceof Error && error.message
              ? error.message
              : "The spatial AI hotspot scan could not complete.";
          post({
            type: "error",
            requestId: msg.requestId,
            code: "visual_hotspot_failed",
            message,
          });
        }),
      );
    }
  });
}
