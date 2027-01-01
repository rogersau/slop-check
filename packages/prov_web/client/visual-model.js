// Layer 4 Visual AI panel for the interactive `/` page.
// Downloads a single pinned `.slop` v1 model file (from same-origin `/models/...`
// or `PROV_MODELS_BASE_URL`), verifies exact byte length + SHA-256 via WebCrypto
// BEFORE inference, and runs 100% pure-Blood SIMD inference inside zero-import
// `prov_wasm` (zero ONNX Runtime Web, zero sharding), with opt-in native Blood
// server fallback (`POST /api/visual-check`). Safe DOM builders only.

import { h, clear, setStatus, formatBytes } from "./dom.js";
import { icon } from "./icons.js";

export const VISUAL_MODEL_CACHE_NAME = "slop-check-visual-models-v5";

const FALLBACK_PRIMARY_MODEL = {
  id: "slop-check-convnext-tiny256-v13c-q8",
  label: "Slop Check ConvNeXt-Tiny-F8+GRN+FPN 256 v13c (MIT · SLOP v2.1 · Q8 QAT)",
  fileName: "slop-check-convnext-tiny256-v13c-q8.slop",
  sizeBytes: 34_387_672,
  sha256: "85ee96bbea6f807649386d895922f85d2f522338ca56a67a65c253894132982b",
  revision: "slop-v2.1",
  license: "MIT",
};

function resolvePrimaryModelSpec(ctx) {
  try {
    if (ctx && ctx.wasm && typeof ctx.wasm.visualRegistryJson === "function") {
      const reg = ctx.wasm.visualRegistryJson();
      if (Array.isArray(reg) && reg.length > 0) {
        const primary = reg.find((e) => e && e.role === "visual.primary") || reg[0];
        if (primary && primary.file_name && primary.sha256 && Number(primary.size_bytes) > 0) {
          return {
            id: primary.id || FALLBACK_PRIMARY_MODEL.id,
            label: primary.label || FALLBACK_PRIMARY_MODEL.label,
            fileName: primary.file_name,
            sizeBytes: Number(primary.size_bytes),
            sha256: String(primary.sha256),
            revision: "slop-registry",
            license: primary.license || FALLBACK_PRIMARY_MODEL.license,
          };
        }
      }
    }
  } catch {
    // Fall back to compiled default spec if older Wasm lacks registry export.
  }
  return FALLBACK_PRIMARY_MODEL;
}

const HONESTY_NOTE =
  "Learned pattern indicator — NOT a calibrated probability. Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.";
const NEVER_OVERRIDES_C2PA_CAVEAT =
  "Never overrides C2PA — visual clues are independent screening evidence and never override cryptographic C2PA provenance.";
const NO_STRONG_SIGNAL_CAVEAT = "No strong signal does not prove human authorship.";
const HOTSPOT_HONESTY_NOTE =
  "Hotspot maps show where the visual model responds most strongly across spatial regions; they do not prove tampering or AI editing.";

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
      hotspotHidden: false,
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
    detail: "Running native Blood SIMD engine (opt-in upload)…",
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
      st.hotspotHidden = false;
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
        browserErr && browserErr.message ? browserErr.message : "Browser Blood Wasm SLOP scan failed.";
      if (health && health.visual_models_staged) {
        st.canUseServerFallback = true;
        const err = new Error(
          `${reason} Your image was NOT uploaded automatically. Click below to explicitly run it on this server's native pure-Blood SIMD engine instead.`,
        );
        err.code = "visual_browser_failed";
        throw err;
      }
      const primaryModel = resolvePrimaryModelSpec(ctx);
      const err = new Error(
        `${reason} Stage ${primaryModel.fileName} under public/models/ or configure PROV_MODELS_BASE_URL.`,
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
      st.hotspotHidden = false;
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
    `${window.location.origin}/models/${model.fileName}`,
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
  if (!health) return null; // Do not permanently cache transient /health failures.
  const raw = typeof health.models_base_url === "string" ? health.models_base_url.trim() : "";
  if (raw.startsWith("https://")) {
    cachedModelsBaseUrl = raw.replace(/\/+$/, "");
  } else {
    cachedModelsBaseUrl = null;
  }
  return cachedModelsBaseUrl;
}

async function downloadSingleFileModel(url, label, expected, isExternal, signal, onProgress) {
  onProgress({
    phase: "downloading",
    percent: 0,
    detail: `Downloading ${label}…`,
  });
  const res = await fetch(
    url,
    isExternal
      ? {
          method: "GET",
          mode: "cors",
          credentials: "omit",
          referrerPolicy: "no-referrer",
          cache: "force-cache",
          signal,
        }
      : {
          method: "GET",
          mode: "same-origin",
          credentials: "same-origin",
          cache: "force-cache",
          signal,
        },
  );
  if (!res.ok) {
    throw new Error(`SLOP model download failed (${url}, HTTP ${res.status}).`);
  }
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
              `Downloaded SLOP model exceeded expected length (${expected} bytes). Refusing unverified weights.`,
            );
          }
          chunks.push(value);
          onProgress({
            phase: "downloading",
            percent: Math.min(98, Math.round((loaded / expected) * 98)),
            detail: `Downloading ${formatBytes(loaded)} / ${formatBytes(expected)}`,
          });
        }
      }
    } finally {
      reader.releaseLock();
    }
    if (loaded !== expected) {
      throw new Error(
        `Downloaded SLOP model length mismatch (${loaded} bytes, expected ${expected}). Refusing to run unverified weights.`,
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
      `Downloaded SLOP model length mismatch (${buf.byteLength} bytes, expected ${expected}). Refusing to run unverified weights.`,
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

  // Prefer same-origin `/models/<file>.slop` when staged locally, or pinned external HTTPS CDN.
  let bytes = null;
  const cdnBase = await resolveModelsBaseUrl();
  if (cdnBase) {
    try {
      bytes = await downloadSingleFileModel(
        `${cdnBase}/${model.fileName}`,
        model.label,
        model.sizeBytes,
        true,
        signal,
        onProgress,
      );
    } catch (cdnErr) {
      if (cdnErr && cdnErr.name === "AbortError") throw cdnErr;
      bytes = null;
    }
  }
  if (!bytes) {
    bytes = await downloadSingleFileModel(
      `/models/${model.fileName}`,
      model.label,
      model.sizeBytes,
      false,
      signal,
      onProgress,
    );
  }

  onProgress({ phase: "downloading", percent: 99, detail: "Verifying SHA-256…" });
  const hex = await sha256Hex(bytes);
  if (hex !== model.sha256) {
    throw new Error(
      `SLOP model SHA-256 mismatch for ${model.label}. Refusing to run unverified weights.`,
    );
  }
  await storeCachedVerified(model, bytes);
  onProgress({ phase: "downloading", percent: 100, detail: `${model.label}: SHA-256 verified` });
  return bytes;
}

// ---------------------------------------------------------------------------
// Browser image decode + crop helpers (all preprocessing, neural inference,
// scoring, threshold interpretation, and hotspot PNG rendering run in Blood Wasm)
// ---------------------------------------------------------------------------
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

function extractSubRectRgba(decoded, pixelCrop) {
  const { x, y, width, height } = pixelCrop;
  const out = new Uint8ClampedArray(width * height * 4);
  for (let row = 0; row < height; row += 1) {
    const srcStart = ((y + row) * decoded.width + x) * 4;
    out.set(decoded.rgba.subarray(srcStart, srcStart + width * 4), row * width * 4);
  }
  return out;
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
          backend: "server-blood-simd",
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
    license: vc.license || FALLBACK_PRIMARY_MODEL.license,
    score: Number(vc.score || 0),
    bandKey: vc.band_key || "",
    verdictLabel: vc.verdict_label || "",
    summary: vc.summary || "",
    models,
    backend: "server-blood-simd",
    benchmark: {
      corpusSize: Number(bench.corpus_size || 0),
      aiRecall: Number(bench.ai_recall || 0),
      nonAiFpr: Number(bench.non_ai_fpr || 0),
      evaluatedAt: bench.evaluated_at || "",
      rocAuc: bench.roc_auc === null || bench.roc_auc === undefined ? null : Number(bench.roc_auc),
      tprAt5Fpr:
        bench.tpr_at_5_fpr === null || bench.tpr_at_5_fpr === undefined ? null : Number(bench.tpr_at_5_fpr),
    },
    limitations: Array.isArray(vc.limitations) ? vc.limitations : [],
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

  if (
    !ctx ||
    !ctx.wasm ||
    typeof ctx.wasm.visualInferSlopJson !== "function" ||
    typeof ctx.wasm.visualInferSlopRgbaJson !== "function"
  ) {
    throw new Error("Pure-Blood Wasm SLOP inference engine is unavailable in this build.");
  }

  onProgress({ phase: "initializing", percent: 0, detail: "Preparing on-device pure-Blood scan…" });
  const activeModel = resolvePrimaryModelSpec(ctx);

  // Prefer stateful Wasm handle cache: verifies & loads the model ONCE per session
  // (zero per-scan Cache API read, WebCrypto hash, JS->Wasm byte copy, or Wasm SHA-256).
  const canUseHandle =
    typeof ctx.wasm.loadVisualSlopModel === "function" &&
    typeof ctx.wasm.visualInferSlopHandleJson === "function" &&
    typeof ctx.wasm.visualInferSlopHandleRgbaJson === "function" &&
    typeof ctx.wasm.hasVisualExport === "function" &&
    ctx.wasm.hasVisualExport("prov_wasm_visual_slop_load");

  let slopHandle = null;
  let slopBytes = null;
  if (canUseHandle) {
    const existing =
      typeof ctx.wasm.getLoadedVisualSlopHandle === "function"
        ? ctx.wasm.getLoadedVisualSlopHandle(activeModel.sha256)
        : null;
    if (existing && existing.handle) {
      slopHandle = existing.handle;
      onProgress({
        phase: "downloading",
        percent: 82,
        detail: `${activeModel.label}: verified model ready in memory`,
      });
    } else {
      const downloaded = await downloadVerifiedModel(activeModel, signal, (p) => {
        onProgress({
          phase: p.phase,
          percent: Math.min(80, Math.round((p.percent / 100) * 80)),
          detail: p.detail,
        });
      });
      if (signal.aborted) throw abortError();
      onProgress({ phase: "loading", percent: 82, detail: "Loading verified SLOP model into Wasm…" });
      const loaded = ctx.wasm.loadVisualSlopModel(downloaded, activeModel.sha256);
      if (loaded && loaded.handle) {
        slopHandle = loaded.handle;
      } else {
        slopBytes = downloaded;
      }
    }
  } else {
    slopBytes = await downloadVerifiedModel(activeModel, signal, (p) => {
      onProgress({
        phase: p.phase,
        percent: Math.min(82, Math.round((p.percent / 100) * 82)),
        detail: p.detail,
      });
    });
  }
  if (signal.aborted) throw abortError();

  // Never mutate item.bytes — rectifiedBytes is a separate PNG copy when provided.
  const effectiveBytes = rectifiedBytes || item.bytes;
  const effectiveMime = rectifiedBytes ? "image/png" : item.report?.image_info?.mime;

  // SLOP Wasm flags: bit 0 = poster mode, bit 1 = multi-crop/poster multi-view, bit 2 = hotspots.
  const useMulticrop = tier === "deep" || posterMode;
  const flags = (posterMode ? 1 : 0) | (useMulticrop ? 2 : 0) | (wantHotspots ? 4 : 0);

  const inferBytes = (bytesIn) =>
    slopHandle
      ? ctx.wasm.visualInferSlopHandleJson(slopHandle, bytesIn, flags)
      : ctx.wasm.visualInferSlopJson(bytesIn, slopBytes, flags);
  const inferRgba = (rgbaIn, w, h) =>
    slopHandle
      ? ctx.wasm.visualInferSlopHandleRgbaJson(slopHandle, rgbaIn, w, h, flags)
      : ctx.wasm.visualInferSlopRgbaJson(rgbaIn, w, h, slopBytes, flags);

  let pixelCrop = null;
  let scored = null;
  if (normCrop) {
    onProgress({
      phase: "inferring",
      percent: 86,
      detail: "Decoding cropped region and running pure-Blood SLOP inference…",
    });
    const decodedFull = await decodeImageRgba(effectiveBytes, effectiveMime);
    if (signal.aborted) throw abortError();
    pixelCrop = toPixelCropRect(normCrop, decodedFull.width, decodedFull.height);
    if (pixelCrop) {
      const subRgba = extractSubRectRgba(decodedFull, pixelCrop);
      scored = inferRgba(subRgba, pixelCrop.width, pixelCrop.height);
    } else {
      scored = inferRgba(decodedFull.rgba, decodedFull.width, decodedFull.height);
    }
  } else {
    onProgress({
      phase: "inferring",
      percent: 88,
      detail: rectifiedBytes
        ? "Running pure-Blood SLOP inference on straightened poster…"
        : wantHotspots
          ? "Running pure-Blood SLOP inference + spatial hotspot map…"
          : "Running pure-Blood SLOP inference locally…",
    });
    try {
      scored = inferBytes(effectiveBytes);
    } catch {
      // Fallback for browser-decoded formats (e.g. AVIF) via Canvas RGBA -> Blood Wasm SLOP.
      const decodedFull = await decodeImageRgba(effectiveBytes, effectiveMime);
      if (signal.aborted) throw abortError();
      scored = inferRgba(decodedFull.rgba, decodedFull.width, decodedFull.height);
    }
  }
  if (signal.aborted) throw abortError();
  if (!scored || !Number.isFinite(Number(scored.score))) {
    throw new Error("Pure-Blood Wasm SLOP inference returned an invalid result.");
  }

  const backend = "blood-wasm-slop";
  let multiCrop = null;
  if (scored.multi_crop) {
    const peakScore = scored.multi_crop.localized_peak_score;
    multiCrop = {
      viewCount: Number(scored.multi_crop.view_count || 0),
      patchCount: Number(scored.multi_crop.patch_count || 0),
      globalScore: Number(scored.multi_crop.global_score || 0),
      nativeMedianScore: Number(scored.multi_crop.native_median_score || 0),
      nativeMaxScore: Number(scored.multi_crop.native_max_score || 0),
      ...(peakScore !== null && peakScore !== undefined && Number.isFinite(Number(peakScore))
        ? { localizedPeak: { score: Number(peakScore), rect: null } }
        : {}),
    };
  }

  const hsRaw = scored.hotspot || null;
  const hotspot = hsRaw
    ? {
        description: (hsRaw.peak && hsRaw.peak.description) || "Spatial hotspot heatmap",
        peakRegions: (hsRaw.peak && hsRaw.peak.peak_regions) || [],
        rows: Number(hsRaw.rows || 3),
        cols: Number(hsRaw.cols || 3),
        minScore: Number((hsRaw.peak && hsRaw.peak.min_score) || 0),
        maxScore: Number((hsRaw.peak && hsRaw.peak.max_score) || 0),
        meanScore: Number((hsRaw.peak && hsRaw.peak.mean_score) || 0),
        uniform: Boolean(hsRaw.peak && hsRaw.peak.uniform),
        width: Number(hsRaw.heatmap_width || 0),
        height: Number(hsRaw.heatmap_height || 0),
        honestyNote: hsRaw.honesty_note || HOTSPOT_HONESTY_NOTE,
        heatmapDataUrl: scored.hotspot_png_data_url || hsRaw.hotspot_png_data_url || "",
        backend,
      }
    : null;

  const bench = scored.benchmark_summary || {};
  const models = Array.isArray(scored.models)
    ? scored.models.map((m) => ({
        modelId: m.model_id || "",
        modelLabel: m.model_label || "",
        weight: Number(m.weight || 0),
        score: Number(m.score || 0),
        rawLogit: m.raw_logit === null || m.raw_logit === undefined ? null : Number(m.raw_logit),
      }))
    : [];

  onProgress({ phase: "inferring", percent: 100, detail: "Visual AI scan complete." });

  return {
    tier,
    mode: posterMode ? "poster" : mode,
    scanMode: posterMode ? "printed-poster" : "standard",
    modelLabel: (models[0] && models[0].modelLabel) || activeModel.label,
    revision: activeModel.revision,
    license: activeModel.license,
    score: Number(scored.score),
    bandKey: scored.band_key || "",
    verdictLabel: scored.verdict_label || "",
    summary: scored.summary || "",
    models,
    backend,
    benchmark: {
      corpusSize: Number(bench.corpus_size || 0),
      aiRecall: Number(bench.ai_recall || 0),
      nonAiFpr: Number(bench.non_ai_fpr || 0),
      evaluatedAt: bench.evaluated_at || "",
      rocAuc: bench.roc_auc === null || bench.roc_auc === undefined ? null : Number(bench.roc_auc),
      tprAt5Fpr:
        bench.tpr_at_5_fpr === null || bench.tpr_at_5_fpr === undefined ? null : Number(bench.tpr_at_5_fpr),
    },
    limitations: Array.isArray(scored.limitations) ? scored.limitations : [],
    caveats: Array.isArray(scored.caveats) ? scored.caveats : [],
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
  };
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
    h("option", { value: "standard" }, "Standard (ViT-384 v10 · 23 MB SLOP v1 once)"),
    h("option", { value: "deep" }, "Deep Multi-View (native 1:1 patches · same 23 MB model)"),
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
    "Deep Multi-View Scan",
  );
  const hotspotBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: compact ? "visual-compact-hotspot-btn" : "visual-hotspot-btn",
      onClick: () => {
        void triggerVisualScan(ctx, item, modeSelect.value || "standard", true, st.lastScanOpts);
      },
    },
    "Spatial Hotspot Map",
  );

  const activeModelMeta = resolvePrimaryModelSpec(ctx);

  const caveatsList = h(
    "ul",
    { class: "visual-mandatory-caveats small" },
    h("li", {}, HONESTY_NOTE),
    h("li", {}, NEVER_OVERRIDES_C2PA_CAVEAT),
    h("li", {}, NO_STRONG_SIGNAL_CAVEAT),
    h("li", {}, `Model weights: ${activeModelMeta.license} (never committed to this repository; SHA-256 verified before pure-Blood SLOP inference).`),
  );

  const modelReadyInMem = Boolean(
    ctx &&
      ctx.wasm &&
      typeof ctx.wasm.getLoadedVisualSlopHandle === "function" &&
      ctx.wasm.getLoadedVisualSlopHandle(activeModelMeta.sha256),
  );
  const modelSizePill = h(
    "span",
    { class: "pill" },
    modelReadyInMem
      ? "Model ready on device"
      : `${formatBytes(activeModelMeta.sizeBytes)} once · cached`,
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
              "Looks for visual patterns common in AI-generated images. Runs privately on your device with a SHA-256 verified model; your image is never uploaded unless you click the opt-in server fallback.",
            ),
          ),
          h(
            "div",
            { class: "visual-model-chips" },
            modelSizePill,
            h("span", { class: "pill" }, "Pure Blood Wasm"),
          ),
        ),
        h(
          "div",
          { class: "visual-model-controls" },
          h("div", { class: "visual-model-actions-row" }, runBtn, hotspotBtn),
          h(
            "details",
            { class: "visual-advanced-options" },
            h("summary", { class: "small muted" }, "Scan options (auto-routed by default)"),
            h("label", { for: "visual-scan-mode", class: "field-label" }, "Scan mode override"),
            modeSelect,
            h("div", { class: "visual-model-actions-row" }, deepBtn),
          ),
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
          `Learned pattern indicator — NOT a calibrated probability · Never overrides C2PA · No strong signal does not prove human authorship · ${activeModelMeta.license}`,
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
    if (st.hotspotHidden) return;
    const hs = st.hotspotResult || (st.result && st.result.hotspot) || null;
    if (!hs || !hs.heatmapDataUrl) return;
    const gridLabel =
      hs.rows && hs.cols
        ? hs.rows === 3 && hs.cols === 3
          ? "3×3 overlapping crops"
          : `${hs.rows}×${hs.cols} dense spatial grid`
        : "spatial grid";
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
            h("strong", {}, `Spatial AI Hotspot Map (${gridLabel})`),
            h("p", { class: "small muted" }, hs.description || ""),
          ),
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              onClick: () => {
                st.hotspotHidden = true;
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
              `${gridLabel} · ${hs.width} × ${hs.height} px · score range ${Number(hs.minScore).toFixed(2)}–${Number(hs.maxScore).toFixed(2)} · mean ${Number(hs.meanScore).toFixed(2)}`,
            )
          : null,
        h(
          "p",
          { class: "small muted" },
          `${hs.honestyNote || HOTSPOT_HONESTY_NOTE} Attention map, not a tampering mask.`,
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
            isDeep ? h("span", { class: "visual-mode-badge" }, "Detail multi-view (1:1 patches)") : null,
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
            result.backend === "server-blood-simd" ? "Server Blood SIMD" : "Runs on your device",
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
                    "Localized AI-like region detected in a native 1:1 patch (raw score index ",
                    h("code", {}, Number(localizedPeak.score).toFixed(2)),
                    ") — possible collage, pasted inset, or partial edit. Inspect closely.",
                  ],
            )
          : null,
        h(
          "details",
          { class: "visual-details" },
          h("summary", {}, "Model & technical details"),
          h(
            "dl",
            { class: "kv-grid compact-kv" },
            h("dt", {}, "Qualitative band"),
            h("dd", {}, h("code", {}, result.bandKey)),
            h("dt", {}, "Raw score index (not a probability)"),
            h("dd", {}, h("code", {}, Number(result.score).toFixed(3))),
            h("dt", {}, "Model"),
            h("dd", {}, result.modelLabel || ""),
            h("dt", {}, "Runtime & format"),
            h(
              "dd",
              {},
              `${String(result.backend || "wasm").toUpperCase()} · `,
              h("code", {}, String(result.revision || "").slice(0, 12)),
              " (SHA-256 verified)",
            ),
            h("dt", {}, "License"),
            h("dd", {}, result.license || activeModelMeta.license),
            h("dt", {}, "Benchmark"),
            h("dd", {}, benchText),
          ),
          (result.models || []).length > 0
            ? h(
                "div",
                { class: "visual-ensemble-breakdown" },
                h("h5", {}, "Model breakdown"),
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
          (result.limitations || []).length
            ? h(
                "ul",
                { class: "small muted visual-limitations" },
                (result.limitations || []).map((l) => h("li", {}, l)),
              )
            : null,
        ),
        result.hotspot && result.hotspot.heatmapDataUrl && st.hotspotHidden
          ? h(
              "div",
              { class: "visual-hotspot-cta-row" },
              h(
                "button",
                {
                  type: "button",
                  class: "button button-small",
                  onClick: () => {
                    st.hotspotHidden = false;
                    st.hotspotResult = result.hotspot;
                    renderHotspotViewer();
                    renderResult();
                  },
                },
                "Show Hotspot Heatmap",
              ),
            )
          : null,
      ),
    );
    if (result.hotspot && result.hotspot.heatmapDataUrl && !st.hotspotHidden) {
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
      const errActions = h("div", { class: "visual-model-actions-row" });
      errActions.append(
        h(
          "button",
          {
            type: "button",
            class: "button button-small",
            id: "visual-retry-btn",
            onClick: () =>
              void triggerVisualScan(
                ctx,
                item,
                st.selectedMode || "standard",
                Boolean(st.lastWantHotspots),
                st.lastScanOpts,
              ),
          },
          "Retry on device",
        ),
      );
      if (st.canUseServerFallback) {
        errActions.append(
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
            "Run on server instead (uploads image)",
          ),
        );
      }
      errorBox.append(errActions);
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
