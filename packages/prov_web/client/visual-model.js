// Layer 4 Visual AI panel for the interactive `/app` page.
// Downloads pinned model shards from same-origin `/models/...`, verifies exact
// byte length + SHA-256 via WebCrypto BEFORE ONNX Runtime sees any bytes, runs
// ONNX Runtime Web locally (WebGPU then WASM), and falls back to the same-origin
// native Blood ONNX endpoint when Web ORT is unavailable. Safe DOM builders only.

import { h, clear, setStatus, formatBytes } from "./dom.js";
import { icon } from "./icons.js";

export const VISUAL_MODEL_CACHE_NAME = "slop-check-visual-models-v2";

const SHORTEST_EDGE = 440;
const CROP_SIZE = 384;
const TENSOR_LEN = 3 * 384 * 384;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const LOCALIZED_PEAK_MIN_SCORE = 0.93;
const LOCALIZED_PEAK_MIN_DELTA = 0.25;

const MODEL_VIT = {
  id: "slop-check-vit384-v10-fp16",
  label: "Slop Check ViT-384 v10 (Spatial-Distilled · FP16)",
  slug: "slop-check-vit384-v10-fp16",
  onnxPath: "slop_check_vit384_v10_fp16.onnx",
  shardCount: 2,
  sizeBytes: 43_772_290,
  sha256: "6bb662ca1ff2c6c1675cb8d643af34ce214dc0c314ea4aede871578d88ead45a",
  weight: 1.0,
  posterWeight: 1.0,
  slope: 2.362236,
  intercept: -0.8886,
  revision: "6bb662ca1ff2c6c1675cb8d643af34ce214dc0c3",
  license: "CC-BY-NC-4.0",
};

const MODEL_SIG = {
  id: "slop-check-siglip2-srm-v7-q4",
  label: "Slop Check SigLIP2-SRM 384 v7 (High-Pass Forensic · Q4)",
  slug: "slop-check-siglip2-srm-v7-q4",
  onnxPath: "slop_check_siglip2_srm_v7_q4.onnx",
  shardCount: 3,
  sizeBytes: 67_328_955,
  sha256: "97ecaecc676c487d17eefd9b3489282b1751e000b8e093003769531014291624",
  weight: 0.45,
  posterWeight: 0.70,
  slope: 1.111234,
  intercept: -0.706858,
  revision: "97ecaecc676c487d17eefd9b3489282b1751e000",
  license: "CC-BY-NC-4.0",
};

const THRESHOLDS = {
  standard: { noStrongMax: 0.35, moderateMin: 0.78, strongMin: 0.85 },
  poster: { noStrongMax: 0.35, moderateMin: 0.88, strongMin: 0.94 },
};

const BENCHMARKS = {
  standard: {
    corpusSize: 58,
    aiRecall: 0.875,
    nonAiFpr: 0.0714,
    evaluatedAt: "2026-12-29T05:00:00.000Z",
    rocAuc: 0.9896,
    tprAt5Fpr: 0.875,
  },
  deep: {
    corpusSize: 58,
    aiRecall: 0.875,
    nonAiFpr: 0.0476,
    evaluatedAt: "2026-12-29T05:00:00.000Z",
    rocAuc: 0.9911,
    tprAt5Fpr: 0.9375,
  },
  poster: {
    corpusSize: 51,
    aiRecall: 0.2857,
    nonAiFpr: 0.0,
    evaluatedAt: "2026-12-29T05:00:00.000Z",
    rocAuc: 0.8238,
    tprAt5Fpr: 0.381,
  },
};

const HONESTY_NOTE =
  "Learned pattern indicator — NOT a calibrated probability. Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.";
const NEVER_OVERRIDES_C2PA_CAVEAT =
  "Never overrides C2PA — visual clues are independent screening evidence and never override cryptographic C2PA provenance.";
const NO_STRONG_SIGNAL_CAVEAT = "No strong signal does not prove human authorship.";
const PRINT_POSTER_ANALOG_HOLE_CAVEAT =
  "Visual AI accuracy is substantially lower on photographed prints than on original digital files — treat this as a screening clue, not proof.";
const HOTSPOT_HONESTY_NOTE =
  "Hotspot maps show where the visual model responds most strongly across 3×3 overlapping crops; they do not prove tampering or AI editing.";

const LIMITATIONS = {
  standard: [
    "Learned pattern indicator — NOT a calibrated probability. Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Severe downscaling (e.g., <=128px), multi-hop social-media re-encoding, small partial AI edits, or unseen future generators can reduce recall.",
    "Heavily processed photographs, classical fine-art paintings, stylized digital illustrations, and screenshots can still occasionally trigger false positives.",
    "No strong visual signal does not prove an image is human-made.",
  ],
  deep: [
    "Learned pattern indicator — NOT a calibrated probability. Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Combining two distinct architectures (ViT-384 + SigLIP-2 with a high-pass SRM forensic branch) improves wild-social and photographed-print robustness and reduces fine-art false positives, but heavy downscaling, partial edits, or unseen generators can still reduce accuracy.",
    "Stylized digital illustrations and heavily processed photographs can occasionally trigger false positives even across two architectures.",
    "No strong visual signal does not prove an image is human-made.",
  ],
  poster: [
    PRINT_POSTER_ANALOG_HOLE_CAVEAT,
    "Measured on 51 real held-out camera/smartphone photos of physically printed posters, signs, banners, and menus (21 printed-AI vs. 30 pre-2022 printed-real): 29% recall at 0% FPR (>=0.88), ROC-AUC 0.824.",
    "Crisp poster borders and vector typography can raise false positives — framing the artwork interior improves reliability.",
    "Learned pattern indicator — NOT a calibrated probability. Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Many distant, weathered, backlit, or painterly printed AI posters score low or inconclusive — no strong signal never proves a print is human-made.",
  ],
};

const REGION_LABELS = [
  "Top-left",
  "Top-center",
  "Top-right",
  "Middle-left",
  "Center",
  "Middle-right",
  "Bottom-left",
  "Bottom-center",
  "Bottom-right",
];

const states = new WeakMap();

function getState(item) {
  let st = states.get(item);
  if (!st) {
    st = {
      status: "idle",
      progress: null,
      result: null,
      error: null,
      selectedMode: "standard",
      controller: null,
      hotspotOpacity: 65,
      hotspotResult: null,
      hotspotsRunning: false,
      canUseServerFallback: false,
      lastWantHotspots: false,
      lastScanOpts: null,
      listeners: new Set(),
    };
    states.set(item, st);
  }
  return st;
}

function notifyState(item) {
  const st = states.get(item);
  if (!st || !st.listeners) return;
  for (const fn of Array.from(st.listeners)) {
    try {
      fn(st);
    } catch {
      // Isolate listener errors.
    }
  }
}

export function getVisualScanState(item) {
  return getState(item);
}

export function subscribeVisualState(item, listener) {
  const st = getState(item);
  if (typeof listener === "function") {
    st.listeners.add(listener);
  }
  return () => {
    st.listeners.delete(listener);
  };
}

export function cancelVisualScan(item) {
  const st = getState(item);
  if (st.controller) {
    st.controller.abort();
    st.controller = null;
  }
  if (st.status === "running") {
    st.status = "cancelled";
    st.progress = null;
    st.error = null;
    notifyState(item);
  }
}

export async function triggerServerVisualScan(
  ctx,
  item,
  mode = "standard",
  wantHotspots = false,
  scanOpts = null,
) {
  const st = getState(item);
  if (!item || !item.bytes || st.status === "running") return st.result;
  if (st.controller) st.controller.abort();
  const controller = new AbortController();
  const effectiveOpts = scanOpts !== null && scanOpts !== undefined ? scanOpts : st.lastScanOpts;
  const hasRectified =
    effectiveOpts &&
    effectiveOpts.rectifiedBytes instanceof Uint8Array &&
    effectiveOpts.rectifiedBytes.length > 0;
  const effectiveMode = hasRectified && mode === "standard" ? "poster" : mode;
  st.controller = controller;
  st.selectedMode = effectiveMode;
  st.lastWantHotspots = Boolean(wantHotspots);
  st.lastScanOpts = effectiveOpts ? { ...effectiveOpts } : null;
  st.canUseServerFallback = false;
  st.status = "running";
  st.error = null;
  st.progress = {
    phase: "inferring",
    percent: 50,
    detail: "Running server native ONNX Runtime (opt-in upload)…",
  };
  notifyState(item);
  try {
    const result = await callNativeVisualCheck(
      ctx,
      item,
      effectiveMode,
      wantHotspots,
      effectiveOpts,
      controller.signal,
    );
    if (controller.signal.aborted) return null;
    st.result = result;
    st.status = "completed";
    st.progress = null;
    st.error = null;
    if (wantHotspots && result.hotspot && result.hotspot.heatmapDataUrl) {
      st.hotspotResult = result.hotspot;
    }
    st.controller = null;
    notifyState(item);
    return result;
  } catch (err) {
    st.controller = null;
    st.status = err && err.name === "AbortError" ? "cancelled" : "error";
    st.progress = null;
    st.error =
      err && err.name === "AbortError"
        ? null
        : (err && err.message) || "Server Visual AI scan failed.";
    notifyState(item);
    return null;
  }
}

export async function triggerVisualScan(
  ctx,
  item,
  mode = "standard",
  wantHotspots = false,
  scanOpts = null,
) {
  const st = getState(item);
  if (!item || !item.bytes || st.status === "running") return st.result;
  if (st.controller) st.controller.abort();
  const controller = new AbortController();
  const hasRectified =
    scanOpts &&
    scanOpts.rectifiedBytes instanceof Uint8Array &&
    scanOpts.rectifiedBytes.length > 0;
  const effectiveMode = hasRectified && mode === "standard" ? "poster" : mode;
  st.controller = controller;
  st.selectedMode = effectiveMode;
  st.lastWantHotspots = Boolean(wantHotspots);
  st.lastScanOpts = scanOpts ? { ...scanOpts } : null;
  st.canUseServerFallback = false;
  st.status = "running";
  st.error = null;
  st.progress = { phase: "initializing", percent: 0, detail: "Preparing Visual AI scan…" };
  if (!wantHotspots) st.hotspotResult = null;
  notifyState(item);
  const onProgress = (p) => {
    if (controller.signal.aborted) return;
    st.progress = p;
    notifyState(item);
  };
  try {
    let result;
    try {
      result = await runBrowserScan(
        ctx,
        item,
        effectiveMode,
        wantHotspots,
        scanOpts,
        controller.signal,
        onProgress,
      );
    } catch (browserErr) {
      if (browserErr && browserErr.name === "AbortError") throw browserErr;
      const health = await fetchHealth();
      const reason =
        browserErr && browserErr.message ? browserErr.message : "ONNX Runtime Web failed.";
      if (health && health.onnx_native_available) {
        st.canUseServerFallback = true;
        const err = new Error(
          `${reason} Browser ONNX failed; your image was NOT uploaded automatically. Click below to explicitly run it on this server's native ONNX Runtime instead.`,
        );
        err.code = "visual_browser_failed";
        throw err;
      }
      const err = new Error(
        `${reason} Same-origin server native ONNX Runtime is also unavailable. Stage /app/ort/ with scripts/stage-ort-web.sh, stage verified model shards under public/models/, or install libonnxruntime.so on the server (PROV_ONNX_LIB).`,
      );
      err.code = "visual_unavailable";
      throw err;
    }
    if (controller.signal.aborted) throw abortError();
    st.result = result;
    st.status = "completed";
    st.progress = null;
    st.error = null;
    if (wantHotspots && result.hotspot && result.hotspot.heatmapDataUrl) {
      st.hotspotResult = result.hotspot;
    }
    st.controller = null;
    notifyState(item);
    return result;
  } catch (err) {
    st.controller = null;
    if (err && err.name === "AbortError") {
      st.status = "cancelled";
      st.progress = null;
      st.error = null;
    } else {
      st.status = "error";
      st.progress = null;
      st.error =
        err && err.message
          ? err.message
          : "The local visual AI scan could not complete. Retry to try again.";
    }
    notifyState(item);
    return null;
  }
}

function abortError() {
  const err = new Error("The visual AI scan was cancelled.");
  err.name = "AbortError";
  return err;
}

function formatModelSize(n) {
  return `${(Number(n) / (1024 * 1024)).toFixed(0)} MB`;
}

function formatPercent(ratio) {
  return `${(Number(ratio) * 100).toFixed(1)}%`;
}

function hexFromBytes(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) out += bytes[i].toString(16).padStart(2, "0");
  return out;
}

async function sha256Hex(bytes) {
  if (!globalThis.crypto || !globalThis.crypto.subtle) {
    throw new Error("WebCrypto SHA-256 is unavailable in this browser, so model bytes cannot be verified.");
  }
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return hexFromBytes(new Uint8Array(digest));
}

function modelCacheKey(model) {
  return new Request(
    `${window.location.origin}/models/${model.slug}/${model.onnxPath}.merged`,
    { method: "GET" },
  );
}

async function readCachedVerified(model) {
  if (!("caches" in globalThis)) return null;
  try {
    const cache = await caches.open(VISUAL_MODEL_CACHE_NAME);
    const hit = await cache.match(modelCacheKey(model));
    if (!hit) return null;
    const buf = new Uint8Array(await hit.arrayBuffer());
    if (buf.byteLength !== model.sizeBytes) {
      await cache.delete(modelCacheKey(model));
      return null;
    }
    const hex = await sha256Hex(buf);
    if (hex !== model.sha256) {
      await cache.delete(modelCacheKey(model));
      return null;
    }
    return buf;
  } catch {
    return null;
  }
}

async function storeCachedVerified(model, bytes) {
  if (!("caches" in globalThis)) return;
  try {
    const cache = await caches.open(VISUAL_MODEL_CACHE_NAME);
    const copy = bytes.slice();
    await cache.put(
      modelCacheKey(model),
      new Response(copy.buffer, {
        status: 200,
        headers: { "Content-Type": "application/octet-stream" },
      }),
    );
  } catch {
    // Cache API is an optimization only; verified bytes still work in memory.
  }
}

let cachedModelsBaseUrl = undefined;

async function resolveModelsBaseUrl() {
  if (cachedModelsBaseUrl !== undefined) return cachedModelsBaseUrl;
  const health = await fetchHealth();
  const raw = health && typeof health.models_base_url === "string" ? health.models_base_url.trim() : "";
  if (raw.startsWith("https://")) {
    cachedModelsBaseUrl = raw.replace(/\/+$/, "");
  } else {
    cachedModelsBaseUrl = null;
  }
  return cachedModelsBaseUrl;
}

async function downloadSingleExternalModel(baseUrl, model, signal, onProgress) {
  const url = `${baseUrl}/${model.onnxPath}`;
  onProgress({
    phase: "downloading",
    percent: 0,
    detail: `Downloading ${model.label} from CDN…`,
  });
  const res = await fetch(url, {
    method: "GET",
    mode: "cors",
    credentials: "omit",
    referrerPolicy: "no-referrer",
    cache: "force-cache",
    signal,
  });
  if (!res.ok) {
    throw new Error(`CDN model download failed (HTTP ${res.status}).`);
  }
  const expected = model.sizeBytes;
  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    try {
      while (true) {
        if (signal.aborted) {
          await reader.cancel().catch(() => undefined);
          throw abortError();
        }
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          loaded += value.byteLength;
          if (loaded > expected) {
            await reader.cancel().catch(() => undefined);
            throw new Error(
              `Downloaded model exceeded expected length (${expected} bytes). Refusing unverified weights.`,
            );
          }
          chunks.push(value);
          onProgress({
            phase: "downloading",
            percent: Math.min(98, Math.round((loaded / expected) * 98)),
            detail: `Downloading from Hugging Face (${formatBytes(loaded)} / ${formatBytes(expected)})`,
          });
        }
      }
    } finally {
      reader.releaseLock();
    }
    if (loaded !== expected) {
      throw new Error(
        `Downloaded model length mismatch (${loaded} bytes, expected ${expected}). Refusing to run unverified weights.`,
      );
    }
    const merged = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    return merged;
  }
  const buf = new Uint8Array(await res.arrayBuffer());
  if (buf.byteLength !== expected) {
    throw new Error(
      `Downloaded model length mismatch (${buf.byteLength} bytes, expected ${expected}). Refusing to run unverified weights.`,
    );
  }
  return buf;
}

async function downloadVerifiedModel(model, signal, onProgress) {
  const cached = await readCachedVerified(model);
  if (cached) {
    onProgress({
      phase: "downloading",
      percent: 100,
      detail: `${model.label}: verified cached model ready`,
    });
    return cached;
  }

  // Prefer pinned external HTTPS CDN (e.g. Hugging Face Hub) when configured by the server,
  // still enforcing exact byte length + WebCrypto SHA-256; fall back to same-origin `/models/*`.
  let merged = null;
  const cdnBase = await resolveModelsBaseUrl();
  if (cdnBase) {
    try {
      merged = await downloadSingleExternalModel(cdnBase, model, signal, onProgress);
    } catch (cdnErr) {
      if (cdnErr && cdnErr.name === "AbortError") throw cdnErr;
      merged = null;
    }
  }

  if (!merged) {
    const shards = [];
    let loaded = 0;
    for (let i = 0; i < model.shardCount; i += 1) {
      if (signal.aborted) throw abortError();
      const url = `/models/${model.slug}/${model.onnxPath}.part${i}`;
      onProgress({
        phase: "downloading",
        percent: Math.round((loaded / model.sizeBytes) * 100),
        detail: `Downloading shard ${i + 1}/${model.shardCount}…`,
      });
      const res = await fetch(url, {
        method: "GET",
        mode: "same-origin",
        credentials: "same-origin",
        cache: "force-cache",
        signal,
      });
      if (!res.ok) {
        const err = new Error(
          `Model shard unavailable (${url}, HTTP ${res.status}). Stage verified shards under public/models/ or set PROV_MODELS_BASE_URL.`,
        );
        err.code = "model_unavailable";
        throw err;
      }
      const part = new Uint8Array(await res.arrayBuffer());
      if (part.byteLength === 0) {
        const err = new Error(`Model shard ${i + 1}/${model.shardCount} was empty.`);
        err.code = "model_unavailable";
        throw err;
      }
      shards.push(part);
      loaded += part.byteLength;
      onProgress({
        phase: "downloading",
        percent: Math.min(99, Math.round((loaded / model.sizeBytes) * 100)),
        detail: `Downloaded shard ${i + 1}/${model.shardCount} (${formatBytes(loaded)} / ${formatBytes(model.sizeBytes)})`,
      });
    }
    if (signal.aborted) throw abortError();
    const total = shards.reduce((sum, s) => sum + s.byteLength, 0);
    if (total !== model.sizeBytes) {
      throw new Error(
        `Downloaded model length mismatch (${total} bytes, expected ${model.sizeBytes}). Refusing to run unverified weights.`,
      );
    }
    merged = new Uint8Array(total);
    let off = 0;
    for (const s of shards) {
      merged.set(s, off);
      off += s.byteLength;
    }
  }

  onProgress({ phase: "downloading", percent: 99, detail: "Verifying SHA-256…" });
  const hex = await sha256Hex(merged);
  if (hex !== model.sha256) {
    throw new Error(
      `Model SHA-256 mismatch for ${model.label}. Refusing to run unverified weights.`,
    );
  }
  await storeCachedVerified(model, merged);
  onProgress({ phase: "downloading", percent: 100, detail: `${model.label}: SHA-256 verified` });
  return merged;
}

// ---------------------------------------------------------------------------
// ONNX Runtime Web loading (same-origin `/app/ort/`, no external origins)
// ---------------------------------------------------------------------------
let ortPromise = null;

async function loadOrtModule(url) {
  const ort = await import(url);
  if (ort && ort.env && ort.env.wasm) {
    ort.env.wasm.wasmPaths = "/app/ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
  }
  if (!ort || !ort.InferenceSession || !ort.Tensor) {
    throw new Error("ONNX Runtime Web module did not expose InferenceSession/Tensor.");
  }
  return ort;
}

async function getOrtWebgpu() {
  if (!ortPromise) {
    ortPromise = loadOrtModule("/app/ort/ort.webgpu.min.mjs").catch((err) => {
      ortPromise = null;
      throw err;
    });
  }
  return ortPromise;
}

let webgpuAdapterChecked = false;
let webgpuAdapterAvailable = false;

async function hasWorkingWebGpu() {
  if (webgpuAdapterChecked) return webgpuAdapterAvailable;
  webgpuAdapterChecked = true;
  try {
    if (typeof navigator !== "undefined" && navigator.gpu && typeof navigator.gpu.requestAdapter === "function") {
      const adapter = await navigator.gpu.requestAdapter();
      webgpuAdapterAvailable = Boolean(adapter);
    }
  } catch {
    webgpuAdapterAvailable = false;
  }
  return webgpuAdapterAvailable;
}

async function getOrtWasm() {
  return loadOrtModule("/app/ort/ort.wasm.min.mjs");
}

async function getPreferredOrt() {
  if (await hasWorkingWebGpu()) {
    try {
      return await getOrtWebgpu();
    } catch {
      return getOrtWasm();
    }
  }
  return getOrtWasm();
}

async function createSessionWithOrt(ort, modelBytes, signal, preferWebGpu = false) {
  if (signal.aborted) throw abortError();
  let session = null;
  let backend = "wasm";
  if (preferWebGpu) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
      });
      backend = "webgpu";
    } catch {
      session = null;
    }
  }
  if (!session) {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
    });
    backend = "wasm";
  }
  return { session, backend };
}

async function runOrtModel(model, modelBytes, tensorData, signal, onProgress) {
  let ort = null;
  let usedBackend = "wasm";
  let session = null;
  const preferWebGpu = await hasWorkingWebGpu();
  try {
    ort = preferWebGpu ? await getOrtWebgpu() : await getOrtWasm();
    const created = await createSessionWithOrt(ort, modelBytes, signal, preferWebGpu);
    session = created.session;
    usedBackend = preferWebGpu ? created.backend : "wasm";
  } catch (firstErr) {
    if (!preferWebGpu) {
      const err = new Error(
        `ONNX Runtime Web could not start (${firstErr && firstErr.message ? firstErr.message : "module unavailable"}).`,
      );
      err.code = "ort_unavailable";
      throw err;
    }
    try {
      ort = await getOrtWasm();
      const created = await createSessionWithOrt(ort, modelBytes, signal, false);
      session = created.session;
      usedBackend = created.backend === "webgpu" ? "wasm" : created.backend;
    } catch (wasmErr) {
      const err = new Error(
        `ONNX Runtime Web could not start (${wasmErr && wasmErr.message ? wasmErr.message : "module unavailable"}).`,
      );
      err.code = "ort_unavailable";
      throw err;
    }
  }
  if (signal.aborted) {
    if (session && typeof session.release === "function") await session.release().catch(() => undefined);
    throw abortError();
  }
  try {
    const inputName = (session.inputNames && session.inputNames[0]) || "input";
    const outputName = (session.outputNames && session.outputNames[0]) || "output";
    onProgress({
      phase: "inferring",
      percent: 50,
      detail: `Running ${model.label}…`,
    });
    const input = new ort.Tensor("float32", tensorData, [1, 3, CROP_SIZE, CROP_SIZE]);
    const outputs = await session.run({ [inputName]: input });
    if (signal.aborted) throw abortError();
    const out = outputs[outputName] || outputs[Object.keys(outputs)[0]];
    const data = out && out.data ? out.data : null;
    let raw = NaN;
    if (data) {
      for (let i = 0; i < data.length; i += 1) {
        const v = Number(data[i]);
        if (Number.isFinite(v)) {
          raw = v;
          break;
        }
      }
    }
    if (!Number.isFinite(raw)) throw new Error("ONNX model returned a non-finite output.");
    return { rawLogit: raw, backend: usedBackend };
  } finally {
    if (session && typeof session.release === "function") {
      await session.release().catch(() => undefined);
    }
  }
}

// ---------------------------------------------------------------------------
// Pure-JS Pillow-parity-ish bicubic preprocessing + scoring fallback
// ---------------------------------------------------------------------------
function bicubicKernel(x) {
  const a = -0.5;
  const ax = Math.abs(x);
  if (ax <= 1) return (a + 2) * ax * ax * ax - (a + 3) * ax * ax + 1;
  if (ax < 2) return a * ax * ax * ax - 5 * a * ax * ax + 8 * a * ax - 4 * a;
  return 0;
}

function superSampleRange(srcLen, dstLen, dstIndex) {
  const scale = srcLen / dstLen;
  const fscale = scale > 1 ? scale : 1;
  const support = 2 * fscale;
  const center = (dstIndex + 0.5) * scale - 0.5;
  const xmin = Math.floor(center - support);
  const xmax = Math.ceil(center + support);
  const weights = [];
  let total = 0;
  for (let i = xmin; i <= xmax; i += 1) {
    const w = bicubicKernel((i - center) / fscale) / fscale;
    weights.push({ i, w });
    total += w;
  }
  if (total !== 0) {
    for (const item of weights) item.w /= total;
  }
  return weights;
}

function computeShortestEdge(srcW, srcH, edge) {
  if (srcW <= srcH) {
    if (srcW === edge) return [srcW, srcH];
    return [edge, Math.max(1, Math.floor((srcH * edge) / srcW))];
  }
  if (srcH === edge) return [srcW, srcH];
  return [Math.max(1, Math.floor((srcW * edge) / srcH)), edge];
}

function resampleRgbaToRgbBicubic(rgba, sw, sh, dw, dh) {
  const horiz = new Float32Array(dw * sh * 3);
  const hTables = new Array(dw);
  for (let x = 0; x < dw; x += 1) hTables[x] = superSampleRange(sw, dw, x);
  for (let y = 0; y < sh; y += 1) {
    const rowBase = y * sw * 4;
    for (let x = 0; x < dw; x += 1) {
      const taps = hTables[x];
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = 0; k < taps.length; k += 1) {
        const sx = Math.min(sw - 1, Math.max(0, taps[k].i));
        const si = rowBase + sx * 4;
        const w = taps[k].w;
        r += rgba[si] * w;
        g += rgba[si + 1] * w;
        b += rgba[si + 2] * w;
      }
      const oi = (y * dw + x) * 3;
      horiz[oi] = r;
      horiz[oi + 1] = g;
      horiz[oi + 2] = b;
    }
  }
  const out = new Uint8Array(dw * dh * 3);
  const vTables = new Array(dh);
  for (let y = 0; y < dh; y += 1) vTables[y] = superSampleRange(sh, dh, y);
  const rowStride = dw * 3;
  for (let y = 0; y < dh; y += 1) {
    const taps = vTables[y];
    for (let x = 0; x < dw; x += 1) {
      let r = 0;
      let g = 0;
      let b = 0;
      const col = x * 3;
      for (let k = 0; k < taps.length; k += 1) {
        const sy = Math.min(sh - 1, Math.max(0, taps[k].i));
        const si = sy * rowStride + col;
        const w = taps[k].w;
        r += horiz[si] * w;
        g += horiz[si + 1] * w;
        b += horiz[si + 2] * w;
      }
      const oi = y * rowStride + col;
      out[oi] = Math.min(255, Math.max(0, Math.round(r)));
      out[oi + 1] = Math.min(255, Math.max(0, Math.round(g)));
      out[oi + 2] = Math.min(255, Math.max(0, Math.round(b)));
    }
  }
  return out;
}

function centerCropRgb(rgb, sw, sh, cw, ch) {
  const out = new Uint8Array(cw * ch * 3);
  const top = Math.floor((sh - ch) / 2);
  const left = Math.floor((sw - cw) / 2);
  for (let y = 0; y < ch; y += 1) {
    const sy = y + top;
    if (sy < 0 || sy >= sh) continue;
    for (let x = 0; x < cw; x += 1) {
      const sx = x + left;
      if (sx < 0 || sx >= sw) continue;
      const si = (sy * sw + sx) * 3;
      const di = (y * cw + x) * 3;
      out[di] = rgb[si];
      out[di + 1] = rgb[si + 1];
      out[di + 2] = rgb[si + 2];
    }
  }
  return out;
}

function rgbToNchw(rgb) {
  const plane = CROP_SIZE * CROP_SIZE;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    const si = i * 3;
    tensor[i] = (rgb[si] / 255 - MEAN[0]) / STD[0];
    tensor[plane + i] = (rgb[si + 1] / 255 - MEAN[1]) / STD[1];
    tensor[2 * plane + i] = (rgb[si + 2] / 255 - MEAN[2]) / STD[2];
  }
  return tensor;
}

function preprocessRgbaToNchw(rgba, sw, sh) {
  const [rw, rh] = computeShortestEdge(sw, sh, SHORTEST_EDGE);
  const resized = resampleRgbaToRgbBicubic(rgba, sw, sh, rw, rh);
  const cropped = centerCropRgb(resized, rw, rh, CROP_SIZE, CROP_SIZE);
  return rgbToNchw(cropped);
}

async function decodeImageRgba(bytes, mime) {
  const blob = new Blob([bytes], { type: mime || "application/octet-stream" });
  let bitmap = null;
  let imgUrl = null;
  let img = null;
  try {
    if (typeof createImageBitmap === "function") {
      bitmap = await createImageBitmap(blob);
    } else {
      imgUrl = URL.createObjectURL(blob);
      img = new Image();
      img.decoding = "async";
      await new Promise((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("Image could not be decoded in this browser."));
        img.src = imgUrl;
      });
    }
    const w = bitmap ? bitmap.width : img.naturalWidth;
    const h = bitmap ? bitmap.height : img.naturalHeight;
    if (!w || !h) throw new Error("Image dimensions were empty.");
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const c2d = canvas.getContext("2d", { willReadFrequently: true });
    if (!c2d) throw new Error("Canvas 2D is unavailable for visual preprocessing.");
    c2d.drawImage(bitmap || img, 0, 0);
    const data = c2d.getImageData(0, 0, w, h);
    return { width: w, height: h, rgba: new Uint8ClampedArray(data.data.buffer.slice(0)) };
  } finally {
    if (bitmap && typeof bitmap.close === "function") bitmap.close();
    if (imgUrl) URL.revokeObjectURL(imgUrl);
  }
}

function cropRgba(rgba, srcW, srcH, sx, sy, cw, ch) {
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y += 1) {
    const syy = Math.min(srcH - 1, Math.max(0, sy + y));
    for (let x = 0; x < cw; x += 1) {
      const sxx = Math.min(srcW - 1, Math.max(0, sx + x));
      const si = (syy * srcW + sxx) * 4;
      const di = (y * cw + x) * 4;
      out[di] = rgba[si];
      out[di + 1] = rgba[si + 1];
      out[di + 2] = rgba[si + 2];
      out[di + 3] = rgba[si + 3];
    }
  }
  return out;
}

function sigmoid(x) {
  if (!Number.isFinite(x)) throw new Error("Non-finite logit in scoring.");
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const z = Math.exp(x);
  return z / (1 + z);
}

function scoreFromLogit(rawLogit, spec) {
  if (!Number.isFinite(rawLogit)) throw new Error("Non-finite raw logit.");
  return sigmoid(spec.slope * rawLogit + spec.intercept);
}

function clampedLogOdds(score, cap = 6.0) {
  const p = Math.min(1 - 1e-6, Math.max(1e-6, score));
  const lo = Math.log(p / (1 - p));
  return Math.max(-cap, Math.min(cap, lo));
}

function combineLogOdds(entries) {
  if (entries.length === 1) return entries[0].score;
  let weighted = 0;
  let total = 0;
  for (const e of entries) {
    weighted += clampedLogOdds(e.score) * e.weight;
    total += e.weight;
  }
  return sigmoid(weighted / total);
}

function interpretScore(score, posterMode) {
  const th = posterMode ? THRESHOLDS.poster : THRESHOLDS.standard;
  let bandKey = "no_strong_signal";
  if (score >= th.strongMin) bandKey = "strong_ai_clue";
  else if (score >= th.moderateMin) bandKey = "moderate_ai_clue";
  else if (score > th.noStrongMax) bandKey = "inconclusive";
  if (posterMode) {
    if (bandKey === "strong_ai_clue") {
      return {
        bandKey,
        verdictLabel: "Strong visual AI pattern (poster scan)",
        summary:
          "Visual patterns in the straightened poster strongly match AI-generated images. Accuracy is substantially lower on photographed prints than on original digital files — treat as a screening clue, not proof.",
      };
    }
    if (bandKey === "moderate_ai_clue") {
      return {
        bandKey,
        verdictLabel: "Moderate visual AI pattern (poster scan)",
        summary:
          "Visual patterns in the straightened poster lean synthetic, though print dots and camera capture raise false positives. Accuracy is lower on photographed prints — treat as a screening clue, not proof.",
      };
    }
    if (bandKey === "inconclusive") {
      return {
        bandKey,
        verdictLabel: "Inconclusive (poster scan)",
        summary:
          "Score is inside the wide printed-poster abstention band where photographed real and AI prints overlap. Accuracy is lower on photographed prints than on original digital files.",
      };
    }
    return {
      bandKey,
      verdictLabel: "No strong AI pattern",
      summary:
        "No strong AI visual patterns found in the straightened poster. Printing and camera capture can obscure AI cues — does not prove human authorship.",
    };
  }
  if (bandKey === "strong_ai_clue") {
    return {
      bandKey,
      verdictLabel: "Strong visual AI pattern",
      summary: "Visual patterns strongly match AI-generated images. Heuristic signal — not proof.",
    };
  }
  if (bandKey === "moderate_ai_clue") {
    return {
      bandKey,
      verdictLabel: "Moderate visual AI pattern",
      summary: "Visual patterns lean synthetic. Check credentials or source context.",
    };
  }
  if (bandKey === "inconclusive") {
    return {
      bandKey,
      verdictLabel: "Inconclusive",
      summary: "Score is inside the abstention band where real and AI images overlap.",
    };
  }
  return {
    bandKey,
    verdictLabel: "No strong AI pattern",
    summary: "No strong AI visual patterns found. Does not prove human authorship.",
  };
}

function normalizeCropRect(rect) {
  if (!rect || typeof rect !== "object") return null;
  const x = Math.min(1, Math.max(0, Number(rect.x) || 0));
  const y = Math.min(1, Math.max(0, Number(rect.y) || 0));
  const width = Math.min(1 - x, Math.max(0, Number(rect.width) || 0));
  const height = Math.min(1 - y, Math.max(0, Number(rect.height) || 0));
  if (width < 0.05 || height < 0.05) return null;
  if (x <= 0.001 && y <= 0.001 && width >= 0.998 && height >= 0.998) return null;
  return { x, y, width, height };
}

function toPixelCropRect(normRect, imgW, imgH) {
  if (!normRect || imgW < 2 || imgH < 2) return null;
  let x = Math.round(normRect.x * imgW);
  let y = Math.round(normRect.y * imgH);
  let width = Math.round(normRect.width * imgW);
  let height = Math.round(normRect.height * imgH);
  x = Math.min(imgW - 2, Math.max(0, x));
  y = Math.min(imgH - 2, Math.max(0, y));
  width = Math.min(imgW - x, Math.max(2, width));
  height = Math.min(imgH - y, Math.max(2, height));
  return { x, y, width, height };
}

function medianValue(values) {
  if (!Array.isArray(values) || values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function planFallbackNativePatches(width, height) {
  const patchSize = SHORTEST_EDGE;
  if (width < patchSize + 120 || height < patchSize + 120) return [];
  const cx = Math.max(0, Math.floor((width - patchSize) / 2));
  const cy = Math.max(0, Math.floor((height - patchSize) / 2));
  const qx1 = Math.max(0, Math.floor(width * 0.25 - patchSize / 2));
  const qy1 = Math.max(0, Math.floor(height * 0.25 - patchSize / 2));
  const qx2 = Math.max(0, Math.min(width - patchSize, Math.floor(width * 0.75 - patchSize / 2)));
  const qy2 = Math.max(0, Math.min(height - patchSize, Math.floor(height * 0.75 - patchSize / 2)));
  return [
    { kind: "patch", x: cx, y: cy, w: patchSize, h: patchSize },
    { kind: "patch", x: qx1, y: qy1, w: patchSize, h: patchSize },
    { kind: "patch", x: qx2, y: qy2, w: patchSize, h: patchSize },
  ];
}

function buildResult({
  tier,
  mode,
  posterMode = false,
  modelSpecs,
  modelEntries,
  score,
  backend,
  benchmark,
  limitations,
  caveats,
  hotspot,
  croppedRegion = null,
  descreened = false,
  multiCrop = null,
}) {
  const isPoster = Boolean(posterMode || mode === "poster" || mode === "printed-poster");
  const interpreted = interpretScore(score, isPoster);
  return {
    tier,
    mode: isPoster ? "poster" : mode,
    scanMode: isPoster ? "printed-poster" : "standard",
    modelLabel:
      tier === "deep"
        ? "Slop Check Deep Scan (ViT-384 v10 + SigLIP2-SRM 384 v7 · 2-Model Ensemble)"
        : MODEL_VIT.label,
    revision: tier === "deep" ? MODEL_SIG.revision : MODEL_VIT.revision,
    license:
      tier === "deep"
        ? "CC-BY-NC-4.0 (ViT-384 v10 + Apache-2.0 SigLIP-2 Base/384 SRM fine-tune)"
        : "CC-BY-NC-4.0",
    score,
    bandKey: interpreted.bandKey,
    verdictLabel: interpreted.verdictLabel,
    summary: interpreted.summary,
    models: modelSpecs.map((spec, idx) => ({
      modelId: spec.id,
      modelLabel: spec.label,
      weight: modelEntries[idx].weight,
      score: modelEntries[idx].score,
      rawLogit: modelEntries[idx].rawLogit,
    })),
    backend,
    benchmark,
    limitations,
    caveats,
    hotspot: hotspot || null,
    croppedRegion: croppedRegion || null,
    descreened: Boolean(isPoster && descreened),
    multiCrop: multiCrop || null,
  };
}

function buildHotspotHeatmap(scores, width, height, outW, outH) {
  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const c2d = canvas.getContext("2d");
  if (!c2d) throw new Error("Canvas 2D unavailable for hotspot rendering.");
  const img = c2d.createImageData(outW, outH);
  const data = img.data;
  function sampleGrid(gx, gy) {
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const x1 = Math.min(2, x0 + 1);
    const y1 = Math.min(2, y0 + 1);
    const fx = gx - x0;
    const fy = gy - y0;
    const sx0 = Math.min(2, Math.max(0, x0));
    const sy0 = Math.min(2, Math.max(0, y0));
    const s00 = scores[sy0 * 3 + sx0];
    const s10 = scores[sy0 * 3 + x1];
    const s01 = scores[y1 * 3 + sx0];
    const s11 = scores[y1 * 3 + x1];
    return s00 * (1 - fx) * (1 - fy) + s10 * fx * (1 - fy) + s01 * (1 - fx) * fy + s11 * fx * fy;
  }
  for (let y = 0; y < outH; y += 1) {
    const v = (y + 0.5) / outH;
    const gy = Math.min(2, Math.max(0, v * 4 - 1));
    for (let x = 0; x < outW; x += 1) {
      const u = (x + 0.5) / outW;
      const gx = Math.min(2, Math.max(0, u * 4 - 1));
      const s = sampleGrid(gx, gy);
      const t = Math.min(1, Math.max(0, (s - 0.1) / 0.85));
      const r = Math.round(255 * Math.min(1, Math.max(0, t * 1.8 - 0.1)));
      const g = Math.round(255 * Math.min(1, Math.max(0, 1.4 * t - Math.abs(t - 0.55) * 1.6)));
      const b = Math.round(255 * Math.min(1, Math.max(0, 1 - t * 1.9)));
      const oi = (y * outW + x) * 4;
      data[oi] = r;
      data[oi + 1] = g;
      data[oi + 2] = b;
      data[oi + 3] = 205;
    }
  }
  c2d.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}

async function computeBrowserHotspots(ort, modelBytes, modelSpec, decoded, signal, onProgress, backend) {
  const w = decoded.width;
  const h = decoded.height;
  const tileW = Math.max(1, Math.round(w * 0.5));
  const tileH = Math.max(1, Math.round(h * 0.5));
  const startsX = [0, Math.floor(w * 0.25), Math.max(0, w - tileW)];
  const startsY = [0, Math.floor(h * 0.25), Math.max(0, h - tileH)];
  const scores = [];
  let session = null;
  let ortMod = ort;
  let usedBackend = backend;
  try {
    let created;
    try {
      created = await createSessionWithOrt(ortMod, modelBytes, signal);
    } catch {
      ortMod = await getOrtWasm();
      created = await createSessionWithOrt(ortMod, modelBytes, signal);
    }
    session = created.session;
    usedBackend = created.backend;
    const inputName = (session.inputNames && session.inputNames[0]) || "input";
    const outputName = (session.outputNames && session.outputNames[0]) || "output";
    let idx = 0;
    for (let gy = 0; gy < 3; gy += 1) {
      for (let gx = 0; gx < 3; gx += 1) {
        if (signal.aborted) throw abortError();
        onProgress({
          phase: "inferring",
          percent: Math.round((idx / 9) * 100),
          detail: `Scoring hotspot tile ${idx + 1}/9 (${REGION_LABELS[idx]})…`,
        });
        const crop = cropRgba(decoded.rgba, w, h, startsX[gx], startsY[gy], tileW, tileH);
        const tensorData = preprocessRgbaToNchw(crop, tileW, tileH);
        const input = new ortMod.Tensor("float32", tensorData, [1, 3, CROP_SIZE, CROP_SIZE]);
        const outputs = await session.run({ [inputName]: input });
        const out = outputs[outputName] || outputs[Object.keys(outputs)[0]];
        let raw = NaN;
        if (out && out.data) {
          for (let i = 0; i < out.data.length; i += 1) {
            const v = Number(out.data[i]);
            if (Number.isFinite(v)) {
              raw = v;
              break;
            }
          }
        }
        if (!Number.isFinite(raw)) throw new Error("Hotspot model returned a non-finite output.");
        scores.push(scoreFromLogit(raw, modelSpec));
        idx += 1;
      }
    }
  } finally {
    if (session && typeof session.release === "function") {
      await session.release().catch(() => undefined);
    }
  }
  const maxScore = Math.max(...scores);
  const minScore = Math.min(...scores);
  const meanScore = scores.reduce((a, b) => a + b, 0) / scores.length;
  const maxIdx = scores.indexOf(maxScore);
  const peakRegion = REGION_LABELS[maxIdx] || "Center";
  const maxEdge = 512;
  const scale = Math.min(1, maxEdge / Math.max(w, h));
  const outW = Math.max(1, Math.round(w * scale));
  const outH = Math.max(1, Math.round(h * scale));
  const heatmapDataUrl = buildHotspotHeatmap(scores, w, h, outW, outH);
  return {
    description:
      `Peak model response is in the ${peakRegion.toLowerCase()} region (${maxScore.toFixed(2)}), range ${minScore.toFixed(2)}–${maxScore.toFixed(2)}.`,
    peakRegions: [peakRegion],
    minScore,
    maxScore,
    meanScore,
    uniform: maxScore - minScore < 0.06,
    width: outW,
    height: outH,
    honestyNote: HOTSPOT_HONESTY_NOTE,
    heatmapDataUrl,
    backend: usedBackend,
  };
}

async function fetchHealth() {
  try {
    const res = await fetch("/health", {
      method: "GET",
      mode: "same-origin",
      credentials: "same-origin",
      cache: "no-store",
    });
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

async function callNativeVisualCheck(ctx, item, mode, wantHotspots, scanOpts, signal) {
  const form = new FormData();
  const hasRectified =
    scanOpts &&
    scanOpts.rectifiedBytes instanceof Uint8Array &&
    scanOpts.rectifiedBytes.length > 0;
  const normCrop = !hasRectified && scanOpts && scanOpts.cropRect ? normalizeCropRect(scanOpts.cropRect) : null;
  let bytes = hasRectified
    ? scanOpts.rectifiedBytes
    : item.bytes instanceof Uint8Array
      ? item.bytes
      : new Uint8Array(item.bytes);
  let mime = hasRectified
    ? "image/png"
    : (item.report && item.report.image_info && item.report.image_info.mime) || "application/octet-stream";
  let pixelCrop = null;
  if (normCrop && ctx && ctx.wasm && typeof ctx.wasm.cropRectPng === "function") {
    const info = (item.report && item.report.image_info) || {};
    pixelCrop = toPixelCropRect(normCrop, info.width || 0, info.height || 0);
    if (pixelCrop) {
      try {
        bytes = ctx.wasm.cropRectPng(bytes, pixelCrop.x, pixelCrop.y, pixelCrop.width, pixelCrop.height);
        mime = "image/png";
      } catch {
        pixelCrop = null;
      }
    }
  }
  const uploadMode = hasRectified ? "poster" : mode;
  form.append("image", new Blob([bytes], { type: mime }), "image");
  form.append("mode", uploadMode);
  if (wantHotspots) form.append("hotspots", "1");
  const res = await fetch("/api/visual-check", {
    method: "POST",
    mode: "same-origin",
    credentials: "same-origin",
    cache: "no-store",
    body: form,
    signal,
  });
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  if (!res.ok || !payload || !payload.ok || !payload.visual_clue) {
    throw new Error(
      (payload && payload.error) ||
        `Server-side Visual AI scan failed (HTTP ${res.status}).`,
    );
  }
  const vc = payload.visual_clue;
  const posterMode = vc.scan_mode === "printed-poster" || hasRectified;
  const tier = vc.requested_tier === "deep" ? "deep" : "standard";
  const hotspotRaw = vc.hotspot || null;
  const heatmapDataUrl =
    vc.hotspot_png_data_url || (hotspotRaw && hotspotRaw.png_data_url) || "";
  const hotspot =
    hotspotRaw || heatmapDataUrl
      ? {
          description: (hotspotRaw && hotspotRaw.description) || "3×3 spatial hotspot heatmap",
          peakRegions: (hotspotRaw && hotspotRaw.peak_regions) || [],
          minScore: Number((hotspotRaw && hotspotRaw.min_score) || 0),
          maxScore: Number((hotspotRaw && hotspotRaw.max_score) || 0),
          meanScore: Number((hotspotRaw && hotspotRaw.mean_score) || 0),
          uniform: Boolean(hotspotRaw && hotspotRaw.uniform),
          width: Number((hotspotRaw && hotspotRaw.width) || 0),
          height: Number((hotspotRaw && hotspotRaw.height) || 0),
          honestyNote: (hotspotRaw && hotspotRaw.honesty_note) || HOTSPOT_HONESTY_NOTE,
          heatmapDataUrl,
          backend: "server-onnx",
        }
      : null;
  const models = Array.isArray(vc.models)
    ? vc.models.map((m) => ({
        modelId: m.model_id || "",
        modelLabel: m.model_label || "",
        weight: Number(m.weight || 0),
        score: Number(m.score || 0),
        rawLogit: m.raw_logit === null || m.raw_logit === undefined ? null : Number(m.raw_logit),
      }))
    : [];
  const bench = vc.benchmark_summary || {};
  return {
    tier,
    mode: posterMode ? "poster" : vc.scan_mode || mode,
    scanMode: posterMode ? "printed-poster" : "standard",
    modelLabel: vc.model_label || "",
    revision: vc.revision || "",
    license: vc.license || "CC-BY-NC-4.0",
    score: Number(vc.score || 0),
    bandKey: vc.band_key || "",
    verdictLabel: vc.verdict_label || "",
    summary: vc.summary || "",
    models,
    backend: "server-onnx",
    benchmark: {
      corpusSize: Number(bench.corpus_size || 0),
      aiRecall: Number(bench.ai_recall || 0),
      nonAiFpr: Number(bench.non_ai_fpr || 0),
      evaluatedAt: bench.evaluated_at || "",
      rocAuc: bench.roc_auc === null || bench.roc_auc === undefined ? null : Number(bench.roc_auc),
      tprAt5Fpr:
        bench.tpr_at_5_fpr === null || bench.tpr_at_5_fpr === undefined ? null : Number(bench.tpr_at_5_fpr),
    },
    limitations: Array.isArray(vc.limitations) ? vc.limitations : LIMITATIONS[posterMode ? "poster" : tier],
    caveats: Array.isArray(vc.caveats) ? vc.caveats : [],
    hotspot,
    croppedRegion:
      normCrop && pixelCrop
        ? {
            rect: normCrop,
            pixelRect: pixelCrop,
            source: (scanOpts && scanOpts.cropSource) || "manual-crop",
          }
        : null,
    descreened: Boolean(posterMode && scanOpts && scanOpts.descreen),
    multiCrop: null,
  };
}

async function runBrowserScan(ctx, item, mode, wantHotspots, scanOpts, signal, onProgress) {
  const rectifiedBytes =
    scanOpts &&
    scanOpts.rectifiedBytes instanceof Uint8Array &&
    scanOpts.rectifiedBytes.length > 0
      ? scanOpts.rectifiedBytes
      : null;
  const normCrop =
    !rectifiedBytes && scanOpts && scanOpts.cropRect
      ? normalizeCropRect(scanOpts.cropRect)
      : null;
  const tier = mode === "deep" ? "deep" : "standard";
  const posterMode = mode === "poster" || mode === "printed-poster" || Boolean(rectifiedBytes);
  const modelSpecs = tier === "deep" ? [MODEL_VIT, MODEL_SIG] : [MODEL_VIT];
  const weights = tier === "deep"
    ? modelSpecs.map((m) => (posterMode ? m.posterWeight : m.weight))
    : [1.0];

  onProgress({ phase: "initializing", percent: 0, detail: "Preparing on-device scan…" });

  const modelBytesList = [];
  for (let i = 0; i < modelSpecs.length; i += 1) {
    const bytes = await downloadVerifiedModel(modelSpecs[i], signal, (p) => {
      const base = Math.round((i / modelSpecs.length) * 80);
      onProgress({
        phase: p.phase,
        percent: Math.min(84, base + Math.round((p.percent / 100) * (80 / modelSpecs.length))),
        detail: p.detail,
      });
    });
    modelBytesList.push(bytes);
  }
  if (signal.aborted) throw abortError();

  // Never mutate item.bytes — rectifiedBytes is a separate PNG copy when provided.
  const effectiveBytes = rectifiedBytes || item.bytes;
  const effectiveMime = rectifiedBytes ? "image/png" : item.report?.image_info?.mime;

  onProgress({
    phase: "initializing",
    percent: 86,
    detail: rectifiedBytes
      ? "Decoding straightened poster locally…"
      : normCrop
        ? "Decoding cropped screenshot region locally…"
        : "Decoding image pixels locally…",
  });
  const decodedFull = await decodeImageRgba(effectiveBytes, effectiveMime);
  if (signal.aborted) throw abortError();

  let pixelCrop = null;
  let activeDecoded = decodedFull;
  if (normCrop) {
    pixelCrop = toPixelCropRect(normCrop, decodedFull.width, decodedFull.height);
    if (pixelCrop) {
      const croppedRgba = cropRgba(
        decodedFull.rgba,
        decodedFull.width,
        decodedFull.height,
        pixelCrop.x,
        pixelCrop.y,
        pixelCrop.width,
        pixelCrop.height,
      );
      activeDecoded = {
        width: pixelCrop.width,
        height: pixelCrop.height,
        rgba: croppedRgba,
      };
    }
  }

  // Prefer Blood Wasm visual preprocessing export (exact Pillow-parity bicubic 440->384 NCHW)
  // when present; otherwise use the pure-JS fallback.
  const wasmMode = posterMode ? 2 : tier === "deep" ? 1 : 0;
  let wasmPlan = null;
  if (!pixelCrop && ctx.wasm && typeof ctx.wasm.visualPlanJson === "function") {
    try {
      wasmPlan = ctx.wasm.visualPlanJson(effectiveBytes, wasmMode);
    } catch {
      wasmPlan = null;
    }
  }
  let tensorData = null;
  if (ctx.wasm && typeof ctx.wasm.visualPreprocessF32 === "function") {
    try {
      const maybe = pixelCrop
        ? ctx.wasm.visualPreprocessF32(
            effectiveBytes,
            pixelCrop.x,
            pixelCrop.y,
            pixelCrop.width,
            pixelCrop.height,
          )
        : ctx.wasm.visualPreprocessF32(effectiveBytes, 0, 0, 0, 0);
      if (maybe && maybe.length === TENSOR_LEN) tensorData = maybe;
    } catch {
      tensorData = null;
    }
  }
  if (!tensorData) {
    onProgress({ phase: "initializing", percent: 88, detail: "Running bicubic 440→384 preprocessing…" });
    tensorData = preprocessRgbaToNchw(activeDecoded.rgba, activeDecoded.width, activeDecoded.height);
  }
  if (signal.aborted) throw abortError();

  const modelEntries = [];
  let backend = "wasm";
  let vitGlobalLogit = null;
  let siglipGlobalLogit = null;
  const vitPatchLogits = [];
  const vitPatchEntries = [];
  let posterCenterLogit = null;
  const posterTileLogits = [];

  for (let i = 0; i < modelSpecs.length; i += 1) {
    const spec = modelSpecs[i];
    const run = await runOrtModel(spec, modelBytesList[i], tensorData, signal, (p) => {
      onProgress({
        phase: p.phase,
        percent: Math.min(94, 88 + Math.round(((i + 0.5) / modelSpecs.length) * 6)),
        detail: p.detail,
      });
    });
    backend = run.backend;
    if (i === 0) vitGlobalLogit = run.rawLogit;
    else siglipGlobalLogit = run.rawLogit;
    const score = scoreFromLogit(run.rawLogit, spec);
    modelEntries.push({ weight: weights[i], score, rawLogit: run.rawLogit, backend });
  }

  // Run additional Blood-planned views (multi-crop native 440px patches or poster views)
  // through Blood Wasm preprocessing + ViT-384 when available (or JS fallback for cropped regions).
  let extraViews = [];
  if (wasmPlan && Array.isArray(wasmPlan.views)) {
    extraViews = wasmPlan.views.filter((v) => v && v.kind && v.kind !== "whole");
  } else if (!posterMode) {
    extraViews = planFallbackNativePatches(activeDecoded.width, activeDecoded.height);
  }

  for (let vi = 0; vi < extraViews.length; vi += 1) {
    if (signal.aborted) throw abortError();
    const view = extraViews[vi];
    onProgress({
      phase: "inferring",
      percent: Math.min(97, 94 + Math.round(((vi + 1) / Math.max(1, extraViews.length)) * 3)),
      detail: `Scoring ${String(view.kind).replace(/_/g, " ")} view ${vi + 1}/${extraViews.length}…`,
    });
    try {
      let subTensor = null;
      if (ctx.wasm && typeof ctx.wasm.visualPreprocessF32 === "function") {
        const offX = pixelCrop ? pixelCrop.x + view.x : view.x;
        const offY = pixelCrop ? pixelCrop.y + view.y : view.y;
        const maybe = ctx.wasm.visualPreprocessF32(effectiveBytes, offX, offY, view.w, view.h);
        if (maybe && maybe.length === TENSOR_LEN) subTensor = maybe;
      }
      if (!subTensor) {
        const subCrop = cropRgba(
          activeDecoded.rgba,
          activeDecoded.width,
          activeDecoded.height,
          view.x,
          view.y,
          view.w,
          view.h,
        );
        subTensor = preprocessRgbaToNchw(subCrop, view.w, view.h);
      }
      if (subTensor && subTensor.length === TENSOR_LEN) {
        const subRun = await runOrtModel(MODEL_VIT, modelBytesList[0], subTensor, signal, () => {});
        if (view.kind === "patch") {
          vitPatchLogits.push(subRun.rawLogit);
          vitPatchEntries.push({
            rawLogit: subRun.rawLogit,
            score: scoreFromLogit(subRun.rawLogit, MODEL_VIT),
            rect: { x: view.x, y: view.y, width: view.w, height: view.h },
          });
        } else if (view.kind === "poster_center") {
          posterCenterLogit = subRun.rawLogit;
        } else if (view.kind === "poster_tile") {
          posterTileLogits.push(subRun.rawLogit);
        }
      }
    } catch {
      // Ignore single sub-view failure; global view already succeeded.
    }
  }

  let hotspot = null;
  let hotspotLogits = [];
  if (wantHotspots) {
    onProgress({ phase: "inferring", percent: 98, detail: "Mapping 3×3 spatial hotspot grid…" });
    const ortMod = await getPreferredOrt();
    hotspot = await computeBrowserHotspots(
      ortMod,
      modelBytesList[0],
      MODEL_VIT,
      activeDecoded,
      signal,
      onProgress,
      backend,
    );
    if (hotspot && Array.isArray(hotspot.tiles) && hotspot.tiles.length === 9) {
      hotspotLogits = hotspot.tiles.map((t) => t.rawLogit).filter((v) => Number.isFinite(v));
    }
  }

  // Score via Blood Wasm `prov_wasm_visual_score_json` using the exact VisualScoreInputJson
  // schema (falling back to JS only if an older Wasm binary without visual exports is loaded).
  let finalScore =
    tier === "deep"
      ? combineLogOdds(modelEntries.map((e) => ({ score: e.score, weight: e.weight })))
      : modelEntries[0].score;
  if (ctx.wasm && typeof ctx.wasm.visualScoreJson === "function" && Number.isFinite(vitGlobalLogit)) {
    try {
      const scoreReq = {
        mode: wasmMode,
        width: activeDecoded.width,
        height: activeDecoded.height,
        vit_global_logit: vitGlobalLogit,
        vit_patch_logits: vitPatchLogits,
        siglip_global_logit: siglipGlobalLogit,
        poster_center_logit: posterCenterLogit,
        poster_tile_logits: posterTileLogits,
        hotspot_logits: hotspotLogits.length === 9 ? hotspotLogits : [],
      };
      const scored = ctx.wasm.visualScoreJson(scoreReq);
      if (scored && Number.isFinite(Number(scored.score))) {
        finalScore = Number(scored.score);
        if (scored.hotspot_png_data_url && hotspot) {
          hotspot.heatmapDataUrl = scored.hotspot_png_data_url;
        }
      }
    } catch {
      // Keep JS-computed finalScore fallback.
    }
  }

  // Compute multi-crop summary & localized peak clue (non-overriding partial-edit screening clue).
  let multiCrop = null;
  if (vitPatchEntries.length > 0) {
    const globalScore = modelEntries[0].score;
    const patchScores = vitPatchEntries.map((p) => p.score);
    let bestPatch = vitPatchEntries[0];
    for (let i = 1; i < vitPatchEntries.length; i += 1) {
      if (vitPatchEntries[i].score > bestPatch.score) bestPatch = vitPatchEntries[i];
    }
    const nativeMaxScore = bestPatch.score;
    const nativeMedianScore = medianValue(patchScores);
    const moderateMin = posterMode ? THRESHOLDS.poster.moderateMin : THRESHOLDS.standard.moderateMin;
    const localizedPeak =
      finalScore < moderateMin &&
      nativeMaxScore >= LOCALIZED_PEAK_MIN_SCORE &&
      nativeMaxScore - globalScore >= LOCALIZED_PEAK_MIN_DELTA
        ? { score: nativeMaxScore, rect: bestPatch.rect }
        : null;
    multiCrop = {
      viewCount: 1 + vitPatchEntries.length,
      patchCount: vitPatchEntries.length,
      globalScore,
      nativeMedianScore,
      nativeMaxScore,
      ...(localizedPeak ? { localizedPeak } : {}),
    };
  }

  onProgress({ phase: "inferring", percent: 100, detail: "Visual AI scan complete." });

  return buildResult({
    tier,
    mode: posterMode ? "poster" : mode,
    posterMode,
    modelSpecs,
    modelEntries,
    score: finalScore,
    backend,
    benchmark: BENCHMARKS[posterMode ? "poster" : tier],
    limitations: LIMITATIONS[posterMode ? "poster" : tier],
    caveats: [
      HONESTY_NOTE,
      NEVER_OVERRIDES_C2PA_CAVEAT,
      NO_STRONG_SIGNAL_CAVEAT,
      ...(posterMode ? [PRINT_POSTER_ANALOG_HOLE_CAVEAT] : []),
    ],
    hotspot,
    croppedRegion:
      normCrop && pixelCrop
        ? {
            rect: normCrop,
            pixelRect: pixelCrop,
            source: (scanOpts && scanOpts.cropSource) || "manual-crop",
          }
        : null,
    descreened: Boolean(posterMode && scanOpts && scanOpts.descreen),
    multiCrop,
  });
}

export function mountVisualModelPanel(container, ctx, item, options = {}) {
  const compact = Boolean(options && options.compact);
  const st = getState(item);
  let objectPreviewUrl = null;
  let mounted = true;
  if (!item.previewUrl && item.bytes) {
    try {
      objectPreviewUrl = URL.createObjectURL(
        new Blob([item.bytes], {
          type: (item.report && item.report.image_info && item.report.image_info.mime) || "application/octet-stream",
        }),
      );
    } catch {
      objectPreviewUrl = null;
    }
  }
  const basePreviewUrl = item.previewUrl || objectPreviewUrl || "";

  const heading = h("h4", { id: compact ? "visual-model-compact-heading" : "visual-model-heading" }, "Visual AI Scan");
  const progressBox = h("div", { class: "visual-progress-box", role: "status", "aria-live": "polite", hidden: true });
  const progressLabel = h("span", { class: "visual-progress-label" }, "");
  const progressPct = h("span", { class: "visual-progress-pct" }, "0%");
  const progressBar = h("progress", { class: "visual-progress-bar", max: "100", value: "0", "aria-label": "Visual AI scan progress" });
  const progressMeta = h("span", { class: "small muted" }, "");
  const cancelBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: compact ? "visual-compact-cancel-btn" : "visual-cancel-btn",
      onClick: () => cancelVisualScan(item),
    },
    "Cancel",
  );
  progressBox.append(
    h("div", { class: "visual-progress-top" }, progressLabel, progressPct),
    progressBar,
    h("div", { class: "visual-progress-meta" }, progressMeta, cancelBtn),
  );

  const statusNote = h("p", { class: "inline-status visual-status-note", role: "status", "aria-live": "polite" });
  const errorBox = h("div", { class: "visual-error-box", role: "alert", hidden: true });
  const resultHost = h("div", { class: "visual-result-host" });
  const hotspotHost = h("div", { class: "visual-hotspot-host" });

  const modeSelect = h(
    "select",
    { id: compact ? "visual-compact-scan-mode" : "visual-scan-mode", "aria-label": "Visual scan tier and mode" },
    h("option", { value: "standard" }, "Standard (ViT-384 v10 · 42 MB once)"),
    h("option", { value: "deep" }, "Deep Ensemble (ViT-384 + SigLIP2-SRM v7 · 107 MB once)"),
    h("option", { value: "poster" }, "Printed Poster mode (wide abstention band)"),
  );
  modeSelect.value = st.selectedMode || "standard";
  modeSelect.addEventListener("change", () => {
    st.selectedMode = modeSelect.value;
  });

  const runBtn = h(
    "button",
    {
      type: "button",
      class: "button-primary",
      id: compact ? "visual-compact-run-btn" : "visual-run-btn",
      onClick: () => {
        if (typeof options.onRun === "function") options.onRun();
        else void triggerVisualScan(ctx, item, modeSelect.value, false, st.lastScanOpts);
      },
    },
    icon("shield"),
    "Run Visual AI Scan",
  );
  const deepBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: compact ? "visual-compact-deep-btn" : "visual-deep-btn",
      onClick: () => {
        modeSelect.value = "deep";
        st.selectedMode = "deep";
        if (typeof options.onRunDeep === "function") options.onRunDeep();
        else void triggerVisualScan(ctx, item, "deep", false, st.lastScanOpts);
      },
    },
    "Deep Scan (2 models · +65 MB)",
  );
  const hotspotBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: compact ? "visual-compact-hotspot-btn" : "visual-hotspot-btn",
      onClick: () => {
        const mode = modeSelect.value === "deep" ? "standard" : modeSelect.value;
        void triggerVisualScan(ctx, item, mode, true, st.lastScanOpts);
      },
    },
    "3×3 Hotspot Heatmap",
  );

  const caveatsList = h(
    "ul",
    { class: "visual-mandatory-caveats small" },
    h("li", {}, HONESTY_NOTE),
    h("li", {}, NEVER_OVERRIDES_C2PA_CAVEAT),
    h("li", {}, NO_STRONG_SIGNAL_CAVEAT),
    h("li", {}, "Model weights: CC-BY-NC-4.0 (never committed to this repository; SHA-256 verified before ONNX Runtime)."),
  );

  const panel = compact
    ? h(
        "section",
        {
          class: "visual-model-panel visual-model-panel-compact",
          id: "visual-model-compact-panel",
          "aria-label": "Visual AI scan result",
        },
        progressBox,
        statusNote,
        errorBox,
        resultHost,
        hotspotHost,
        h("div", { class: "visual-model-actions-row" }, deepBtn, hotspotBtn),
      )
    : h(
        "section",
        {
          class: "visual-model-panel card",
          id: "visual-model-panel",
          "aria-labelledby": "visual-model-heading",
        },
        h(
          "div",
          { class: "visual-model-head" },
          h(
            "div",
            { class: "card-head-copy" },
            h("span", { class: "eyebrow" }, "Layer 4 · On-Device Visual AI"),
            heading,
            h(
              "p",
              { class: "section-sub" },
              "Looks for visual patterns common in AI-generated images. Runs privately in your browser with verified models; your image is never uploaded unless you click the opt-in server fallback.",
            ),
          ),
          h(
            "div",
            { class: "visual-model-chips" },
            h("span", { class: "pill" }, "42 MB standard · 107 MB deep (once)"),
            h("span", { class: "pill" }, "On-device"),
          ),
        ),
        h(
          "div",
          { class: "visual-model-controls" },
          h("label", { for: "visual-scan-mode", class: "field-label" }, "Mode"),
          modeSelect,
          h("div", { class: "visual-model-actions-row" }, runBtn, deepBtn, hotspotBtn),
        ),
        progressBox,
        statusNote,
        errorBox,
        resultHost,
        hotspotHost,
        caveatsList,
        h(
          "p",
          { class: "small muted visual-privacy-hint" },
          "Learned pattern indicator — NOT a calibrated probability · Never overrides C2PA · No strong signal does not prove human authorship · CC-BY-NC-4.0",
        ),
      );

  container.appendChild(panel);

  function updateProgressUI() {
    if (st.status !== "running" || !st.progress) {
      progressBox.hidden = true;
      return;
    }
    progressBox.hidden = false;
    progressLabel.textContent = st.progress.detail || "Scanning…";
    const pct = Math.max(0, Math.min(100, Math.round(st.progress.percent || 0)));
    progressPct.textContent = `${pct}%`;
    progressBar.value = pct;
    progressBar.setAttribute("aria-valuenow", String(pct));
    progressMeta.textContent = st.progress.phase ? `Phase: ${st.progress.phase}` : "";
  }

  function renderHotspotViewer() {
    clear(hotspotHost);
    const hs = st.hotspotResult || (st.result && st.result.hotspot) || null;
    if (!hs || !hs.heatmapDataUrl) return;
    const overlay = h("img", {
      src: hs.heatmapDataUrl,
      alt: "",
      "aria-hidden": "true",
      class: "visual-hotspot-overlay",
      dataset: { opacity: String(st.hotspotOpacity) },
    });
    const base = h("img", {
      src: basePreviewUrl,
      alt: "Analyzed image with spatial AI hotspot overlay",
      class: "visual-hotspot-base",
    });
    const opacityValue = h("span", { class: "visual-hotspot-opacity-value" }, `${st.hotspotOpacity}%`);
    const slider = h("input", {
      type: "range",
      id: "visual-hotspot-opacity",
      class: "visual-hotspot-slider",
      min: "0",
      max: "100",
      step: "5",
      value: String(st.hotspotOpacity),
      "aria-label": "Hotspot overlay opacity",
      onInput: (event) => {
        const val = Math.max(0, Math.min(100, Math.round(Number(event.target.value) / 5) * 5));
        st.hotspotOpacity = val;
        overlay.dataset.opacity = String(val);
        opacityValue.textContent = `${val}%`;
      },
    });
    hotspotHost.append(
      h(
        "div",
        { class: "visual-hotspot-viewer" },
        h(
          "div",
          { class: "visual-hotspot-head" },
          h(
            "div",
            {},
            h("strong", {}, "Spatial AI Hotspot Map (3×3 overlapping crops)"),
            h("p", { class: "small muted" }, hs.description || ""),
          ),
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              onClick: () => {
                st.hotspotResult = null;
                renderHotspotViewer();
                renderResult();
              },
            },
            "Hide",
          ),
        ),
        h("div", { class: "visual-hotspot-frame" }, h("div", { class: "visual-hotspot-stage" }, base, overlay)),
        h(
          "div",
          { class: "visual-hotspot-controls" },
          h("label", { for: "visual-hotspot-opacity" }, "Overlay opacity"),
          slider,
          opacityValue,
        ),
        hs.width && hs.height
          ? h(
              "p",
              { class: "small muted" },
              `3×3 overlapping crops · ${hs.width} × ${hs.height} px · score range ${Number(hs.minScore).toFixed(2)}–${Number(hs.maxScore).toFixed(2)} · mean ${Number(hs.meanScore).toFixed(2)}`,
            )
          : null,
        h(
          "p",
          { class: "small muted" },
          `${hs.honestyNote || HOTSPOT_HONESTY_NOTE} Hotspot maps are screening clues — never proof of tampering.`,
        ),
      ),
    );
  }

  function renderResult() {
    clear(resultHost);
    const result = st.result;
    if (!result) return;
    const pct = Math.round(result.score * 100);
    const isDeep = result.tier === "deep";
    const posterMode = result.mode === "poster" || result.mode === "printed-poster";
    const bench = result.benchmark || {};
    const modelRows = (result.models || []).map((m) =>
      h(
        "tr",
        {},
        h("td", {}, h("strong", {}, m.modelLabel || m.modelId)),
        h("td", { class: "mono" }, `${Math.round(Number(m.weight) * 100)}%`),
        h("td", { class: "mono" }, Number(m.score).toFixed(3)),
        h(
          "td",
          { class: "mono" },
          m.rawLogit === null || m.rawLogit === undefined ? "—" : Number(m.rawLogit).toFixed(3),
        ),
      ),
    );
    const benchText =
      bench.corpusSize !== undefined
        ? `Measured corpus: ${bench.corpusSize} public images · AI recall ${formatPercent(bench.aiRecall)} · non-AI false positive rate ${formatPercent(bench.nonAiFpr)}${bench.rocAuc !== null && bench.rocAuc !== undefined ? ` · ROC-AUC ${Number(bench.rocAuc).toFixed(3)}` : ""} · evaluated ${bench.evaluatedAt || "unknown"}`
        : "Benchmark summary unavailable.";

    const localizedPeak = result.multiCrop && result.multiCrop.localizedPeak ? result.multiCrop.localizedPeak : null;
    resultHost.append(
      h(
        "div",
        { class: "visual-result-card", dataset: { tone: result.bandKey } },
        h(
          "div",
          { class: "visual-result-top" },
          h(
            "div",
            { class: "visual-result-badges" },
            h("span", { class: "visual-verdict-badge", dataset: { tone: result.bandKey } }, result.verdictLabel),
            isDeep ? h("span", { class: "visual-mode-badge" }, "Deep Scan (2 models)") : null,
            posterMode ? h("span", { class: "visual-mode-badge" }, "Printed poster scan") : null,
            posterMode && result.descreened
              ? h("span", { class: "visual-mode-badge visual-mode-badge-subtle" }, "Halftone de-screened")
              : null,
            !posterMode && result.croppedRegion
              ? h(
                  "span",
                  { class: "visual-mode-badge" },
                  result.croppedRegion.source === "auto-screenshot"
                    ? "Screenshot auto-cropped"
                    : "Cropped region scanned",
                )
              : null,
            !compact && result.multiCrop
              ? h(
                  "span",
                  { class: "visual-mode-badge visual-mode-badge-subtle" },
                  `${result.multiCrop.viewCount} views · 1:1 patches`,
                )
              : null,
            localizedPeak
              ? h("span", { class: "visual-mode-badge visual-mode-badge-caution" }, "Localized peak")
              : null,
          ),
          h(
            "span",
            { class: "visual-timing-meta small muted" },
            `${String(result.backend || "wasm").toUpperCase()} · local`,
          ),
        ),
        h("p", { class: "visual-result-summary" }, result.summary),
        localizedPeak
          ? h(
              "p",
              { class: "visual-localized-note", role: "note" },
              compact
                ? "Part of this picture looks much more AI-like than the rest — it could be a collage, pasted cutout, or partial edit. Take a closer look."
                : [
                    "Localized AI-like region detected in a native 1:1 patch (index ",
                    h("code", {}, Number(localizedPeak.score).toFixed(2)),
                    ") — possible collage, pasted inset, or partial edit. Inspect closely.",
                  ],
            )
          : null,
        h(
          "p",
          { class: "small muted" },
          "Pattern index: ",
          h("code", {}, Number(result.score).toFixed(3)),
          ` (${pct} / 100, higher = more AI-like visual patterns; not a calibrated probability) · band `,
          h("code", {}, result.bandKey),
        ),
        h(
          "progress",
          {
            class: "visual-meter-bar",
            max: "100",
            value: String(pct),
            "aria-label": "Visual AI pattern index (qualitative, not calibrated)",
          },
        ),
        (result.limitations || []).length
          ? h(
              "details",
              { class: "visual-details" },
              h("summary", {}, "Model & benchmark details"),
              h(
                "dl",
                { class: "kv-grid compact-kv" },
                h("dt", {}, "Model"),
                h("dd", {}, result.modelLabel || ""),
                h("dt", {}, "Runtime & pinned revision"),
                h(
                  "dd",
                  {},
                  `${String(result.backend || "wasm").toUpperCase()} · `,
                  h("code", {}, String(result.revision || "").slice(0, 12)),
                  " (SHA-256 verified)",
                ),
                h("dt", {}, "License"),
                h("dd", {}, result.license || "CC-BY-NC-4.0"),
                h("dt", {}, "Benchmark"),
                h("dd", {}, benchText),
              ),
              h(
                "ul",
                { class: "small muted visual-limitations" },
                (result.limitations || []).map((l) => h("li", {}, l)),
              ),
            )
          : null,
        (result.models || []).length > 0
          ? h(
              "div",
              { class: "visual-ensemble-breakdown" },
              h("h5", {}, isDeep ? "Per-model ensemble breakdown" : "Model score"),
              h(
                "div",
                { class: "table-wrap" },
                h(
                  "table",
                  { class: "data-table" },
                  h(
                    "thead",
                    {},
                    h("tr", {}, h("th", {}, "Model"), h("th", {}, "Weight"), h("th", {}, "Score index"), h("th", {}, "Raw logit")),
                  ),
                  h("tbody", {}, modelRows),
                ),
              ),
            )
          : null,
        result.hotspot && result.hotspot.heatmapDataUrl && !st.hotspotResult
          ? h(
              "div",
              { class: "visual-hotspot-cta-row" },
              h(
                "button",
                {
                  type: "button",
                  class: "button button-small",
                  onClick: () => {
                    st.hotspotResult = result.hotspot;
                    renderHotspotViewer();
                    renderResult();
                  },
                },
                "Show 3×3 Hotspot Heatmap",
              ),
            )
          : null,
      ),
    );
    if (result.hotspot && result.hotspot.heatmapDataUrl && !st.hotspotResult) {
      st.hotspotResult = result.hotspot;
    }
    renderHotspotViewer();
  }

  function updateControls() {
    const running = st.status === "running";
    runBtn.disabled = running;
    deepBtn.disabled = running;
    hotspotBtn.disabled = running;
    modeSelect.value = st.selectedMode || "standard";
    statusNote.hidden = st.status !== "cancelled" && !st.error;
    if (st.status === "cancelled") {
      setStatus(statusNote, "Visual AI scan cancelled.", "neutral");
      errorBox.hidden = true;
    } else if (st.error) {
      errorBox.hidden = false;
      clear(errorBox);
      errorBox.append(h("p", {}, st.error));
      if (st.canUseServerFallback) {
        errorBox.append(
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              id: "visual-server-fallback-btn",
              onClick: () =>
                void triggerServerVisualScan(
                  ctx,
                  item,
                  st.selectedMode || "standard",
                  Boolean(st.lastWantHotspots),
                  st.lastScanOpts,
                ),
            },
            "Upload image to server ONNX instead",
          ),
        );
      }
      setStatus(statusNote, "", "neutral");
      statusNote.hidden = true;
    } else {
      errorBox.hidden = true;
    }
  }

  let lastResultRef = null;
  let lastHotspotRef = null;
  function syncFromState() {
    if (!mounted) return;
    updateControls();
    updateProgressUI();
    if (st.result !== lastResultRef) {
      lastResultRef = st.result;
      lastHotspotRef = st.hotspotResult || (st.result && st.result.hotspot) || null;
      renderResult();
    } else {
      const curHs = st.hotspotResult || (st.result && st.result.hotspot) || null;
      if (curHs !== lastHotspotRef) {
        lastHotspotRef = curHs;
        renderHotspotViewer();
      }
    }
  }

  const unsubscribe = subscribeVisualState(item, syncFromState);
  // Restore current state for this item across tab switches.
  syncFromState();

  return {
    el: panel,
    destroy() {
      mounted = false;
      unsubscribe();
      if (objectPreviewUrl) {
        URL.revokeObjectURL(objectPreviewUrl);
        objectPreviewUrl = null;
      }
    },
  };
}
