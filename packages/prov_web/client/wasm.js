// Typed wrapper around the zero-import Blood WebAssembly ABI v2 core.
// Every allocation is released with `prov_wasm_free` in `finally`, and all
// memory views are recreated after every call because `memory.grow` detaches
// previously-created ArrayBuffer views.

export const ABI_VERSION = 2;
export const FLAG_NONE = 0;
export const FLAG_SKIP_C2PA = 1;
export const FLAG_DEEP_FORENSICS = 2;
export const FLAG_SKIP_FORENSICS = 4;

export const BIT_PLANE_CHANNEL = Object.freeze({
  LUMA: 0,
  R: 1,
  G: 2,
  B: 3,
});

export const MAX_BROWSER_DECODE_EDGE = 4096;
export const MAX_BROWSER_DECODE_PIXELS = 16_000_000;
const MAX_RGBA_WASM_EDGE = 16384;
const MAX_RGBA_WASM_PIXELS = 16_000_000;

const encoder = new TextEncoder();
export const decoder = new TextDecoder("utf-8");

function ascii4(bytes, offset) {
  if (!bytes || offset < 0 || offset + 4 > bytes.length) return "";
  return String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
}

export function isAvifBytes(bytes, mime = "") {
  if (typeof mime === "string" && mime.toLowerCase().includes("avif")) return true;
  if (!bytes || bytes.length < 12) return false;
  if (ascii4(bytes, 4) !== "ftyp") return false;
  const boxSize =
    ((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]) >>> 0;
  const end = Math.min(bytes.length, boxSize >= 12 ? boxSize : 64, 64);
  const major = ascii4(bytes, 8);
  if (major === "avif" || major === "avis") return true;
  for (let off = 16; off + 4 <= end; off += 4) {
    const brand = ascii4(bytes, off);
    if (brand === "avif" || brand === "avis") return true;
  }
  return false;
}

function toUint8View(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof Uint8ClampedArray || ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  throw new Error("Expected a byte buffer (Uint8Array or Uint8ClampedArray)");
}

function validateRgbaBuffer(rgbaBytes, width, height) {
  const rgba = toUint8View(rgbaBytes);
  const w = Math.trunc(Number(width));
  const h = Math.trunc(Number(height));
  if (
    !Number.isFinite(w) ||
    !Number.isFinite(h) ||
    w <= 0 ||
    h <= 0 ||
    w > MAX_RGBA_WASM_EDGE ||
    h > MAX_RGBA_WASM_EDGE ||
    w * h > MAX_RGBA_WASM_PIXELS
  ) {
    throw new Error(`RGBA dimensions ${width}×${height} exceed safety bounds`);
  }
  const expected = w * h * 4;
  if (rgba.length !== expected) {
    throw new Error(`RGBA buffer length ${rgba.length} does not match ${w}×${h}×4 (${expected})`);
  }
  return { rgba, width: w, height: h };
}

function normalizeBitPlaneChannel(channel) {
  if (typeof channel === "string") {
    const key = channel.trim().toLowerCase();
    if (key === "r" || key === "red") return BIT_PLANE_CHANNEL.R;
    if (key === "g" || key === "green") return BIT_PLANE_CHANNEL.G;
    if (key === "b" || key === "blue") return BIT_PLANE_CHANNEL.B;
    return BIT_PLANE_CHANNEL.LUMA;
  }
  const num = Math.round(Number(channel) || 0);
  return Math.max(0, Math.min(3, num));
}

function computeBoundedDimensions(srcW, srcH, maxEdge, maxPixels) {
  const safeW = Math.max(1, Math.round(Number(srcW) || 0));
  const safeH = Math.max(1, Math.round(Number(srcH) || 0));
  if (safeW <= maxEdge && safeH <= maxEdge && safeW * safeH <= maxPixels) {
    return { width: safeW, height: safeH };
  }
  let scale = 1;
  if (safeW > maxEdge || safeH > maxEdge) {
    scale = Math.min(scale, maxEdge / Math.max(safeW, safeH));
  }
  if (safeW * scale * safeH * scale > maxPixels) {
    scale = Math.min(scale, Math.sqrt(maxPixels / (safeW * safeH)));
  }
  let w = Math.max(1, Math.floor(safeW * scale));
  let h = Math.max(1, Math.floor(safeH * scale));
  while ((w > maxEdge || h > maxEdge || w * h > maxPixels) && (w > 1 || h > 1)) {
    w = Math.max(1, Math.floor(w * 0.95));
    h = Math.max(1, Math.floor(h * 0.95));
  }
  return { width: w, height: h };
}

/**
 * Decodes encoded image bytes into a bounded RGBA Uint8Array locally in the
 * browser via createImageBitmap (with HTMLImageElement fallback) + an offscreen
 * canvas. Never mutates the input bytes.
 */
export async function decodeImageBytesToRgba(bytes, mime = "application/octet-stream", options = {}) {
  const maxEdge = Math.max(1, Math.min(MAX_BROWSER_DECODE_EDGE, Math.round(Number(options.maxEdge) || MAX_BROWSER_DECODE_EDGE)));
  const maxPixels = Math.max(1, Math.min(MAX_BROWSER_DECODE_PIXELS, Math.round(Number(options.maxPixels) || MAX_BROWSER_DECODE_PIXELS)));
  const view = toUint8View(bytes);
  const copy = view.slice();
  const blob = new Blob([copy], { type: mime || "application/octet-stream" });

  let source = null;
  let bitmap = null;
  let objectUrl = null;
  let srcW = 0;
  let srcH = 0;
  let canvas = null;

  try {
    if (typeof createImageBitmap === "function") {
      try {
        bitmap = await createImageBitmap(blob);
        source = bitmap;
        srcW = bitmap.width;
        srcH = bitmap.height;
      } catch {
        bitmap = null;
      }
    }

    if (!source) {
      if (typeof Image === "undefined" || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
        throw new Error("Browser image decoding is unavailable in this environment");
      }
      objectUrl = URL.createObjectURL(blob);
      const img = new Image();
      img.decoding = "async";
      await new Promise((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("Browser could not decode image pixels"));
        img.src = objectUrl;
      });
      source = img;
      srcW = img.naturalWidth || img.width;
      srcH = img.naturalHeight || img.height;
    }

    if (srcW <= 0 || srcH <= 0) {
      throw new Error("Decoded image has invalid dimensions");
    }

    const { width, height } = computeBoundedDimensions(srcW, srcH, maxEdge, maxPixels);
    let ctx2d = null;
    if (typeof OffscreenCanvas === "function") {
      try {
        canvas = new OffscreenCanvas(width, height);
        ctx2d = canvas.getContext("2d", { willReadFrequently: true });
      } catch {
        canvas = null;
        ctx2d = null;
      }
    }
    if (!ctx2d) {
      if (typeof document === "undefined" || typeof document.createElement !== "function") {
        throw new Error("Offscreen 2D canvas is unavailable for RGBA decoding");
      }
      canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      ctx2d = canvas.getContext("2d", { willReadFrequently: true });
    }
    if (!ctx2d) {
      throw new Error("Could not acquire 2D canvas context for RGBA decoding");
    }

    ctx2d.clearRect(0, 0, width, height);
    ctx2d.drawImage(source, 0, 0, width, height);
    const imageData = ctx2d.getImageData(0, 0, width, height);
    const rgba = new Uint8Array(
      imageData.data.buffer,
      imageData.data.byteOffset,
      imageData.data.byteLength,
    ).slice();

    return {
      rgba,
      width,
      height,
      originalWidth: srcW,
      originalHeight: srcH,
      downscaled: width !== srcW || height !== srcH,
    };
  } finally {
    if (bitmap && typeof bitmap.close === "function") {
      try {
        bitmap.close();
      } catch {
        // Ignore cleanup failure.
      }
    }
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
    }
    if (canvas) {
      try {
        canvas.width = 0;
        canvas.height = 0;
      } catch {
        // Ignore cleanup failure.
      }
    }
  }
}

async function instantiateWasm(url) {
  const response = await fetch(url, { credentials: "same-origin", cache: "no-cache" });
  if (!response.ok) {
    let detail = "";
    try {
      detail = (await response.text()).trim();
    } catch {
      detail = "";
    }
    throw new Error(detail || `Wasm request failed (${response.status})`);
  }
  let result;
  if (typeof WebAssembly.instantiateStreaming === "function") {
    try {
      result = await WebAssembly.instantiateStreaming(response.clone(), {});
    } catch {
      const bytes = await response.arrayBuffer();
      result = await WebAssembly.instantiate(bytes, {});
    }
  } else {
    const bytes = await response.arrayBuffer();
    result = await WebAssembly.instantiate(bytes, {});
  }
  if (result.module && WebAssembly.Module.imports(result.module).length !== 0) {
    throw new Error("Wasm module unexpectedly requires host imports");
  }
  return {
    instance: result.instance || result,
    module: result.module || null,
  };
}

async function fetchBytes(url, optional = false) {
  const response = await fetch(url, { credentials: "same-origin", cache: "no-cache" });
  if (!response.ok) {
    if (optional) return new Uint8Array(0);
    throw new Error(`Could not load ${url} (${response.status})`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

function encodeText(text) {
  return encoder.encode(String(text));
}

export class ProvWasm {
  constructor(loaded, trustPem, options = {}) {
    const instance = loaded && loaded.instance ? loaded.instance : loaded;
    this.module = loaded && loaded.module ? loaded.module : null;
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = this.exports.memory;
    this.retired = false;
    this.trustPem = trustPem;
    this.weightsUrl = options.weightsUrl || "/app/poster-quad-v1.bin";
    this._posterWeightsPromise = null;
    this._slopHandles = new Map();
    const abi = this.exports.prov_wasm_abi_version();
    if (abi !== ABI_VERSION) {
      throw new Error(`Unsupported prov_wasm ABI version ${abi} (expected ${ABI_VERSION})`);
    }
  }

  _retireInstance() {
    this.retired = true;
    if (this._slopHandles) this._slopHandles.clear();
    if (this.module) {
      try {
        const fresh = new WebAssembly.Instance(this.module, {});
        this.instance = fresh;
        this.exports = fresh.exports;
        this.memory = fresh.exports.memory;
        this.retired = false;
      } catch {
        // Leave retired if synchronous re-instantiation is disallowed.
      }
    }
  }

  _ensureActive() {
    if (this.retired) {
      throw new Error("Blood Wasm instance retired after a trap; reload the page to re-initialize.");
    }
  }

  _alloc(len) {
    this._ensureActive();
    const size = Math.max(1, Number(len) || 0);
    const ptr = this.exports.prov_wasm_alloc(size) >>> 0;
    if (ptr === 0) throw new Error("Wasm allocation failed");
    return { ptr, size };
  }

  _free(ptr, size) {
    if (ptr && !this.retired) this.exports.prov_wasm_free(ptr, size);
  }

  _readLastError() {
    if (this.retired) return "";
    let outSlot = 0;
    let trapped = false;
    try {
      outSlot = this._alloc(4).ptr;
      new DataView(this.memory.buffer).setUint32(outSlot, 0, true);
      const ptr = this.exports.prov_wasm_last_error(outSlot) >>> 0;
      const len = new DataView(this.memory.buffer).getUint32(outSlot, true);
      if (!ptr || len === 0) return "";
      const msg = decoder.decode(new Uint8Array(this.memory.buffer, ptr, len).slice());
      this._free(ptr, len);
      return msg;
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        trapped = true;
        this._retireInstance();
      }
      return "";
    } finally {
      if (outSlot && !trapped) this._free(outSlot, 4);
    }
  }

  _callRaw(exportName, inputArrays, extraArgs = []) {
    this._ensureActive();
    if (typeof this.exports.prov_wasm_set_clock_epoch === "function") {
      this.exports.prov_wasm_set_clock_epoch(Math.floor(Date.now() / 1000) >>> 0);
    }
    const allocs = [];
    let outSlot = 0;
    let resPtr = 0;
    let trapped = false;
    try {
      for (const arr of inputArrays) {
        const alloc = this._alloc(arr.length);
        allocs.push({ ...alloc, arr });
      }
      outSlot = this._alloc(4).ptr;

      // All allocations finished — now (re)create the byte view and copy input bytes.
      const bytesView = new Uint8Array(this.memory.buffer);
      for (const item of allocs) {
        if (item.arr.length > 0) bytesView.set(item.arr, item.ptr);
      }
      new DataView(this.memory.buffer).setUint32(outSlot, 0, true);

      const args = [];
      for (const item of allocs) {
        args.push(item.ptr, item.arr.length);
      }
      for (const value of extraArgs) args.push(Number(value) | 0);
      args.push(outSlot);

      const fn = this.exports[exportName];
      if (typeof fn !== "function") throw new Error(`Missing Wasm export ${exportName}`);
      let callError = null;
      try {
        resPtr = fn(...args) >>> 0;
      } catch (err) {
        callError = err;
        trapped = true;
        // Blood 0.0.27 retires a wasm32 instance on trap and rejects re-entry
        // (including alloc/free). Skip _readLastError/_free and recreate cleanly.
        this._retireInstance();
        throw new Error(err instanceof Error ? err.message : String(err));
      }
      const outLen = new DataView(this.memory.buffer).getUint32(outSlot, true);
      if (!resPtr || callError) {
        const last = this._readLastError();
        if (callError) throw new Error(last || String(callError));
        throw new Error(last || `Wasm ${exportName} returned no data`);
      }
      const copy = outLen > 0 ? new Uint8Array(this.memory.buffer, resPtr, outLen).slice() : new Uint8Array(0);
      this._free(resPtr, outLen);
      resPtr = 0;
      return copy;
    } finally {
      if (!trapped) {
        if (resPtr) {
          try {
            const len = new DataView(this.memory.buffer).getUint32(outSlot, true);
            this._free(resPtr, len);
          } catch {
            // Ignore cleanup failure after a trap.
          }
        }
        for (const item of allocs) this._free(item.ptr, item.size);
        if (outSlot) this._free(outSlot, 4);
      }
    }
  }

  _callUtf8(exportName, inputArrays, extraArgs = []) {
    return decoder.decode(this._callRaw(exportName, inputArrays, extraArgs));
  }

  _callJson(exportName, inputArrays, extraArgs = []) {
    const text = this._callUtf8(exportName, inputArrays, extraArgs);
    try {
      return JSON.parse(text);
    } catch {
      throw new Error(`Wasm ${exportName} returned invalid JSON`);
    }
  }

  abiVersion() {
    return this.exports.prov_wasm_abi_version();
  }

  probeBytes(bytes) {
    this._ensureActive();
    const alloc = this._alloc(bytes.length);
    let trapped = false;
    try {
      const view = new Uint8Array(this.memory.buffer);
      if (bytes.length > 0) view.set(bytes, alloc.ptr);
      return this.exports.prov_wasm_probe_bytes(alloc.ptr, bytes.length) >>> 0;
    } catch (err) {
      if (err instanceof WebAssembly.RuntimeError) {
        trapped = true;
        this._retireInstance();
      }
      throw err;
    } finally {
      if (!trapped) this._free(alloc.ptr, alloc.size);
    }
  }

  inspectJson(bytes, options = {}) {
    let flags = FLAG_NONE;
    if (options.skipC2pa) flags |= FLAG_SKIP_C2PA;
    if (options.deep) flags |= FLAG_DEEP_FORENSICS;
    if (options.skipForensics) flags |= FLAG_SKIP_FORENSICS;
    return this._callJson("prov_wasm_inspect_json", [bytes, this.trustPem], [flags]);
  }

  inspectSensitiveJson(bytes) {
    return this._callJson("prov_wasm_inspect_sensitive_json", [bytes]);
  }

  hasExport(name) {
    return typeof this.exports[name] === "function";
  }

  forensicMapsJson(bytes, elaQuality = 90) {
    return this._callJson("prov_wasm_forensic_maps_json", [bytes], [Math.round(elaQuality)]);
  }

  forensicMapsRgbaJson(rgbaBytes, width, height, elaQuality = 90) {
    if (!this.hasExport("prov_wasm_forensic_maps_rgba_json")) {
      throw new Error("Wasm module does not export prov_wasm_forensic_maps_rgba_json");
    }
    const { rgba, width: w, height: h } = validateRgbaBuffer(rgbaBytes, width, height);
    const q = Math.max(1, Math.min(100, Math.round(Number(elaQuality) || 90)));
    return this._callJson("prov_wasm_forensic_maps_rgba_json", [rgba], [w, h, q]);
  }

  elaPng(bytes, quality) {
    return this._callRaw("prov_wasm_ela_png", [bytes], [Math.round(quality)]);
  }

  levelSweepPng(bytes, lowPct, highPct) {
    const lo = Math.max(0, Math.min(100, Math.round(Number(lowPct) || 0)));
    const hi = Math.max(0, Math.min(100, Math.round(Number(highPct) || 0)));
    return this._callRaw("prov_wasm_level_sweep_png", [bytes], [lo, hi]);
  }

  bitPlanePng(bytes, bit, channel = BIT_PLANE_CHANNEL.LUMA) {
    if (!this.hasExport("prov_wasm_bit_plane_png")) {
      throw new Error("Wasm module does not export prov_wasm_bit_plane_png");
    }
    const bitIndex = Math.max(0, Math.min(7, Math.round(Number(bit) || 0)));
    const channelCode = normalizeBitPlaneChannel(channel);
    return this._callRaw("prov_wasm_bit_plane_png", [bytes], [bitIndex, channelCode]);
  }

  compareJson(bytesA, bytesB, gain = 5) {
    return this._callJson(
      "prov_wasm_compare_json",
      [bytesA, bytesB, this.trustPem],
      [Math.round(gain)],
    );
  }

  scrubReencode(bytes, targetFmt, quality = 92) {
    return this._callRaw("prov_wasm_scrub_reencode", [bytes], [
      Math.round(targetFmt),
      Math.round(quality),
    ]);
  }

  scrubReencodeRgba(rgbaBytes, width, height, targetFmt = 0, quality = 92) {
    if (!this.hasExport("prov_wasm_scrub_reencode_rgba")) {
      throw new Error("Wasm module does not export prov_wasm_scrub_reencode_rgba");
    }
    const { rgba, width: w, height: h } = validateRgbaBuffer(rgbaBytes, width, height);
    const fmt = Math.round(Number(targetFmt) || 0);
    const q = Math.max(1, Math.min(100, Math.round(Number(quality) || 92)));
    return this._callRaw("prov_wasm_scrub_reencode_rgba", [rgba], [w, h, fmt, q]);
  }

  async scrubReencodeAuto(bytes, mime = "", targetFmt = 0, quality = 92) {
    try {
      return this.scrubReencode(bytes, targetFmt, quality);
    } catch (err) {
      if (isAvifBytes(bytes, mime) && this.hasExport("prov_wasm_scrub_reencode_rgba")) {
        const decoded = await decodeImageBytesToRgba(bytes, mime || "image/avif");
        return this.scrubReencodeRgba(
          decoded.rgba,
          decoded.width,
          decoded.height,
          targetFmt,
          quality,
        );
      }
      throw err;
    }
  }

  detectScreenshotCropJson(bytes) {
    return this._callJson("prov_wasm_detect_screenshot_crop_json", [bytes]);
  }

  cropRectPng(bytes, x, y, w, h) {
    return this._callRaw("prov_wasm_crop_rect_png", [bytes], [
      Math.round(x),
      Math.round(y),
      Math.round(w),
      Math.round(h),
    ]);
  }

  detectPosterQuadJson(bytes, weights) {
    return this._callJson("prov_wasm_detect_poster_quad_json", [bytes, weights || new Uint8Array(0)]);
  }

  rectifyPosterPng(bytes, coords, descreenMode = 0) {
    const coordsBytes =
      coords instanceof Uint8Array ? coords : encodeText(typeof coords === "string" ? coords : JSON.stringify(coords));
    return this._callRaw("prov_wasm_rectify_poster_png", [bytes, coordsBytes], [descreenMode ? 1 : 0]);
  }

  exportMarkdown(bytes, flags = FLAG_NONE) {
    return this._callUtf8("prov_wasm_export_markdown", [bytes, this.trustPem], [flags]);
  }

  exportPrintableHtml(bytes, flags = FLAG_NONE) {
    return this._callUtf8("prov_wasm_export_printable_html", [bytes, this.trustPem], [flags]);
  }

  validateUrlJson(url) {
    return this._callJson("prov_wasm_validate_url_json", [encodeText(url)]);
  }

  batchCsvFromJson(itemsOrJson) {
    const input =
      itemsOrJson instanceof Uint8Array
        ? itemsOrJson
        : encodeText(typeof itemsOrJson === "string" ? itemsOrJson : JSON.stringify(itemsOrJson));
    return this._callUtf8("prov_wasm_batch_csv_from_json", [input]);
  }

  quickInspectJson(bytes) {
    return this._callJson("prov_wasm_quick_inspect_json", [bytes, this.trustPem]);
  }

  verdictCardSvg(bytes) {
    return this._callUtf8("prov_wasm_verdict_card_svg", [bytes, this.trustPem]);
  }

  verdictCardSvgWithVisual(bytes, visualObj) {
    if (
      !this.hasExport("prov_wasm_verdict_card_svg_with_visual") ||
      visualObj === null ||
      visualObj === undefined ||
      visualObj === ""
    ) {
      return this.verdictCardSvg(bytes);
    }
    const visualBytes =
      visualObj instanceof Uint8Array
        ? visualObj
        : encodeText(typeof visualObj === "string" ? visualObj : JSON.stringify(visualObj));
    return this._callUtf8("prov_wasm_verdict_card_svg_with_visual", [
      bytes,
      this.trustPem,
      visualBytes,
    ]);
  }

  scrubLossless(bytes, keepIcc = false) {
    return this._callRaw("prov_wasm_scrub_lossless", [bytes], [keepIcc ? 1 : 0]);
  }

  loadPosterWeights() {
    if (!this._posterWeightsPromise) {
      this._posterWeightsPromise = fetchBytes(this.weightsUrl, true).catch(() => new Uint8Array(0));
    }
    return this._posterWeightsPromise;
  }

  hasVisualExport(name) {
    return typeof this.exports[name] === "function";
  }

  hasVisualExports() {
    return (
      this.hasVisualExport("prov_wasm_visual_specs_json") ||
      this.hasVisualExport("prov_wasm_visual_plan_json") ||
      this.hasVisualExport("prov_wasm_visual_preprocess_f32") ||
      this.hasVisualExport("prov_wasm_visual_score_json")
    );
  }

  visualSpecsJson() {
    if (!this.hasVisualExport("prov_wasm_visual_specs_json")) return null;
    return this._callJson("prov_wasm_visual_specs_json", []);
  }

  visualPlanJson(bytes, mode = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_plan_json")) return null;
    return this._callJson("prov_wasm_visual_plan_json", [bytes], [mode >>> 0]);
  }

  visualPlanRgbaJson(rgbaBytes, width, height, mode = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_plan_rgba_json")) return null;
    const valid = validateRgbaBuffer(rgbaBytes, width, height);
    return this._callJson(
      "prov_wasm_visual_plan_rgba_json",
      [valid.rgba],
      [valid.width >>> 0, valid.height >>> 0, mode >>> 0],
    );
  }

  visualPreprocessF32(bytes, x = 0, y = 0, w = 0, h = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_preprocess_f32")) return null;
    const raw = this._callRaw(
      "prov_wasm_visual_preprocess_f32",
      [bytes],
      [x >>> 0, y >>> 0, w >>> 0, h >>> 0],
    );
    if (raw.byteLength % 4 !== 0) throw new Error("Wasm visual preprocess returned invalid float bytes");
    if (raw.byteOffset % 4 === 0) {
      return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
    }
    const copy = new Uint8Array(raw);
    return new Float32Array(copy.buffer, 0, copy.byteLength / 4).slice();
  }

  visualPreprocessRgbaF32(rgbaBytes, width, height, x = 0, y = 0, w = 0, h = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_preprocess_rgba_f32")) return null;
    const valid = validateRgbaBuffer(rgbaBytes, width, height);
    const raw = this._callRaw(
      "prov_wasm_visual_preprocess_rgba_f32",
      [valid.rgba],
      [
        valid.width >>> 0,
        valid.height >>> 0,
        x >>> 0,
        y >>> 0,
        w >>> 0,
        h >>> 0,
      ],
    );
    if (raw.byteLength % 4 !== 0) throw new Error("Wasm visual RGBA preprocess returned invalid float bytes");
    if (raw.byteOffset % 4 === 0) {
      return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
    }
    const copy = new Uint8Array(raw);
    return new Float32Array(copy.buffer, 0, copy.byteLength / 4).slice();
  }

  visualScoreJson(scoreRequest) {
    if (!this.hasVisualExport("prov_wasm_visual_score_json")) return null;
    const payload =
      typeof scoreRequest === "string" ? scoreRequest : JSON.stringify(scoreRequest || {});
    return this._callJson("prov_wasm_visual_score_json", [encodeText(payload)]);
  }

  visualRegistryJson() {
    if (!this.hasVisualExport("prov_wasm_visual_registry_json")) return null;
    return this._callJson("prov_wasm_visual_registry_json", []);
  }

  getLoadedVisualSlopHandle(sha256) {
    if (!sha256 || !this._slopHandles) return null;
    return this._slopHandles.get(sha256) || null;
  }

  loadVisualSlopModel(slopModelBytes, expectedSha256 = "") {
    if (!this.hasVisualExport("prov_wasm_visual_slop_load")) return null;
    if (expectedSha256 && this._slopHandles && this._slopHandles.has(expectedSha256)) {
      return this._slopHandles.get(expectedSha256);
    }
    const shaBytes = expectedSha256 ? encodeText(expectedSha256) : new Uint8Array(0);
    const meta = this._callJson("prov_wasm_visual_slop_load", [slopModelBytes, shaBytes]);
    if (meta && meta.handle && meta.sha256 && this._slopHandles) {
      this._slopHandles.set(meta.sha256, meta);
    }
    return meta;
  }

  releaseVisualSlopModel(handle) {
    if (!this.hasVisualExport("prov_wasm_visual_slop_release") || !handle) return false;
    this._ensureActive();
    const released = this.exports.prov_wasm_visual_slop_release(handle >>> 0) >>> 0;
    if (this._slopHandles) {
      for (const [k, v] of this._slopHandles.entries()) {
        if (v && v.handle === handle) this._slopHandles.delete(k);
      }
    }
    return released !== 0;
  }

  visualInferSlopHandleJson(handle, imgBytes, flags = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_slop_infer_handle_json")) return null;
    return this._callJson(
      "prov_wasm_visual_slop_infer_handle_json",
      [imgBytes],
      [handle >>> 0, flags >>> 0],
    );
  }

  visualInferSlopHandleRgbaJson(handle, rgbaBytes, width, height, flags = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_slop_infer_handle_rgba_json")) return null;
    const valid = validateRgbaBuffer(rgbaBytes, width, height);
    return this._callJson(
      "prov_wasm_visual_slop_infer_handle_rgba_json",
      [valid.rgba],
      [valid.width >>> 0, valid.height >>> 0, handle >>> 0, flags >>> 0],
    );
  }

  fuseVisualJson(report, visualResult, captureCtx = null) {
    if (!this.hasExport("prov_wasm_fuse_visual_json") || !report || !visualResult) return null;
    const payload = {
      model_id: (visualResult.models && visualResult.models[0] && visualResult.models[0].modelId) || "",
      model_label: visualResult.modelLabel || "",
      band_key: visualResult.bandKey || "",
      verdict_label: visualResult.verdictLabel || "",
      score: Number(visualResult.score || 0),
      summary: visualResult.summary || "",
      scan_mode:
        visualResult.scanMode === "printed-poster" || visualResult.mode === "poster"
          ? "printed-poster"
          : "standard",
      is_deep_scan: visualResult.tier === "deep",
      descreened: Boolean(visualResult.descreened),
      recapture_likelihood:
        captureCtx && captureCtx.recaptureTier ? String(captureCtx.recaptureTier) : "",
      recapture_surface:
        captureCtx && captureCtx.recaptureSurface ? String(captureCtx.recaptureSurface) : "",
      recapture_summary:
        captureCtx && captureCtx.recaptureSummary ? String(captureCtx.recaptureSummary) : "",
      screenshot_detected: Boolean(captureCtx && captureCtx.isScreenshot),
      screenshot_summary:
        captureCtx && captureCtx.screenshotSummary ? String(captureCtx.screenshotSummary) : "",
    };
    return this._callJson("prov_wasm_fuse_visual_json", [
      encodeText(JSON.stringify(report)),
      encodeText(JSON.stringify(payload)),
    ]);
  }

  visualInferSlopJson(imgBytes, slopModelBytes, flags = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_infer_slop_json")) return null;
    return this._callJson(
      "prov_wasm_visual_infer_slop_json",
      [imgBytes, slopModelBytes],
      [flags >>> 0],
    );
  }

  visualInferSlopRgbaJson(rgbaBytes, width, height, slopModelBytes, flags = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_infer_slop_rgba_json")) return null;
    const valid = validateRgbaBuffer(rgbaBytes, width, height);
    return this._callJson(
      "prov_wasm_visual_infer_slop_rgba_json",
      [valid.rgba, slopModelBytes],
      [valid.width >>> 0, valid.height >>> 0, flags >>> 0],
    );
  }
}

export async function loadProvWasm(options = {}) {
  const wasmUrl = options.wasmUrl || "/app/prov_wasm.wasm";
  const trustUrl = options.trustUrl || "/app/trust.pem";
  const [instance, trustPem] = await Promise.all([instantiateWasm(wasmUrl), fetchBytes(trustUrl)]);
  if (trustPem.length === 0) throw new Error("Trust snapshot is empty");
  return new ProvWasm(instance, trustPem, options);
}

export { encodeText, decodeText };

function decodeText(bytes) {
  return decoder.decode(bytes);
}
