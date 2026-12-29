// Typed wrapper around the zero-import Blood WebAssembly ABI v2 core.
// Every allocation is released with `prov_wasm_free` in `finally`, and all
// memory views are recreated after every call because `memory.grow` detaches
// previously-created ArrayBuffer views.

export const ABI_VERSION = 2;
export const FLAG_NONE = 0;
export const FLAG_SKIP_C2PA = 1;
export const FLAG_DEEP_FORENSICS = 2;
export const FLAG_SKIP_FORENSICS = 4;

const encoder = new TextEncoder();
export const decoder = new TextDecoder("utf-8");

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
  return result.instance || result;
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
  constructor(instance, trustPem, options = {}) {
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = this.exports.memory;
    this.trustPem = trustPem;
    this.weightsUrl = options.weightsUrl || "/app/poster-quad-v1.bin";
    this._posterWeightsPromise = null;
    const abi = this.exports.prov_wasm_abi_version();
    if (abi !== ABI_VERSION) {
      throw new Error(`Unsupported prov_wasm ABI version ${abi} (expected ${ABI_VERSION})`);
    }
  }

  _alloc(len) {
    const size = Math.max(1, Number(len) || 0);
    const ptr = this.exports.prov_wasm_alloc(size) >>> 0;
    if (ptr === 0) throw new Error("Wasm allocation failed");
    return { ptr, size };
  }

  _free(ptr, size) {
    if (ptr) this.exports.prov_wasm_free(ptr, size);
  }

  _readLastError() {
    let outSlot = 0;
    try {
      outSlot = this._alloc(4).ptr;
      new DataView(this.memory.buffer).setUint32(outSlot, 0, true);
      const ptr = this.exports.prov_wasm_last_error(outSlot) >>> 0;
      const len = new DataView(this.memory.buffer).getUint32(outSlot, true);
      if (!ptr || len === 0) return "";
      const msg = decoder.decode(new Uint8Array(this.memory.buffer, ptr, len).slice());
      this._free(ptr, len);
      return msg;
    } catch {
      return "";
    } finally {
      if (outSlot) this._free(outSlot, 4);
    }
  }

  _callRaw(exportName, inputArrays, extraArgs = []) {
    if (typeof this.exports.prov_wasm_set_clock_epoch === "function") {
      this.exports.prov_wasm_set_clock_epoch(Math.floor(Date.now() / 1000) >>> 0);
    }
    const allocs = [];
    let outSlot = 0;
    let resPtr = 0;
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
    const alloc = this._alloc(bytes.length);
    try {
      const view = new Uint8Array(this.memory.buffer);
      if (bytes.length > 0) view.set(bytes, alloc.ptr);
      return this.exports.prov_wasm_probe_bytes(alloc.ptr, bytes.length) >>> 0;
    } finally {
      this._free(alloc.ptr, alloc.size);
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

  forensicMapsJson(bytes, elaQuality = 90) {
    return this._callJson("prov_wasm_forensic_maps_json", [bytes], [Math.round(elaQuality)]);
  }

  elaPng(bytes, quality) {
    return this._callRaw("prov_wasm_ela_png", [bytes], [Math.round(quality)]);
  }

  levelSweepPng(bytes, lowPct, highPct) {
    return this._callRaw("prov_wasm_level_sweep_png", [bytes], [
      Math.round(lowPct),
      Math.round(highPct),
    ]);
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
    return this._callJson("prov_wasm_visual_plan_json", [bytes, mode >>> 0]);
  }

  visualPreprocessF32(bytes, x = 0, y = 0, w = 0, h = 0) {
    if (!this.hasVisualExport("prov_wasm_visual_preprocess_f32")) return null;
    const raw = this._callRaw("prov_wasm_visual_preprocess_f32", [
      bytes,
      x >>> 0,
      y >>> 0,
      w >>> 0,
      h >>> 0,
    ]);
    if (raw.byteLength % 4 !== 0) throw new Error("Wasm visual preprocess returned invalid float bytes");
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
