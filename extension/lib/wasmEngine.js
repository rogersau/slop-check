/**
 * Zero-dependency WebAssembly loader and typed wrappers for the pure-Blood
 * `prov_wasm` core (ABI v2, zero host imports).
 *
 * ABI v2 memory contract:
 * - Every `[u8]` slice expands to `(ptr, len)` i32 parameters.
 * - `mut out_len: u32` is a trailing pointer to a 4-byte little-endian u32 slot.
 * - Inputs are allocated with `prov_wasm_alloc(len)` and freed with
 *   `prov_wasm_free(ptr, len)`.
 * - Returned output buffers are copied out of Wasm memory and freed in `finally`.
 * - Views of `memory.buffer` are recreated after every allocation/call because
 *   linear memory may grow.
 */

import {
  MAX_BYTES,
  NEGATIVE_CAVEAT,
  WASM_BUILD_HINT,
  makeErrorResult,
  normalizeQuickResult,
  sanitizeText,
} from "./resultModel.js";

export {
  APP_URL_STORAGE_KEY,
  DEFAULT_APP_URL,
  MAX_BYTES,
  NEGATIVE_CAVEAT,
  WASM_BUILD_HINT,
  formatByteSize,
  makeErrorResult,
  sanitizeAppUrl,
  sanitizeResultForStorage,
  sanitizeText,
} from "./resultModel.js";

export const PROV_WASM_ABI_VERSION = 2;
export const PROV_WASM_FLAG_NONE = 0;
export const PROV_WASM_FLAG_SKIP_C2PA = 1;
export const PROV_WASM_FLAG_DEEP_FORENSICS = 2;
export const PROV_WASM_FLAG_SKIP_FORENSICS = 4;

const REQUIRED_EXPORTS = [
  "memory",
  "prov_wasm_abi_version",
  "prov_wasm_alloc",
  "prov_wasm_free",
  "prov_wasm_probe_bytes",
  "prov_wasm_quick_inspect_json",
  "prov_wasm_inspect_json",
  "prov_wasm_last_error",
];

let runtime = null;
let initPromise = null;

class WasmCallError extends Error {
  constructor(message) {
    super(message);
    this.name = "WasmCallError";
  }
}

function isNodeRuntime() {
  return (
    typeof process !== "undefined" &&
    Boolean(process?.versions?.node) &&
    typeof process.cwd === "function"
  );
}

function toBytes(input, label = "input") {
  if (input instanceof Uint8Array) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (typeof input === "string") {
    return new TextEncoder().encode(input);
  }
  throw new TypeError(`${label} must be a Uint8Array, ArrayBuffer, or ArrayBufferView`);
}

function decodeUtf8(bytes) {
  return new TextDecoder("utf-8", { fatal: false }).decode(bytes);
}

function buildLoadError(detail) {
  const suffix = detail ? ` (${detail})` : "";
  const err = new Error(`Blood prov_wasm is not available${suffix}. ${WASM_BUILD_HINT}`);
  err.code = "PROV_WASM_UNAVAILABLE";
  return err;
}

async function readNodeFileIfPresent(paths) {
  if (!isNodeRuntime()) return null;
  let fs;
  try {
    fs = await import("node:fs/promises");
  } catch {
    return null;
  }
  for (const candidate of paths) {
    if (!candidate) continue;
    try {
      return await fs.readFile(candidate);
    } catch {
      // Try the next candidate path.
    }
  }
  return null;
}

async function loadWasmFromSource(options) {
  const direct =
    options.wasmBytes ?? options.wasmBinary ?? options.wasmModuleBytes ?? null;
  if (direct) {
    const bytes = toBytes(direct, "wasmBytes");
    return WebAssembly.instantiate(bytes, {});
  }

  if (options.wasmPath) {
    const bytes = await readNodeFileIfPresent([options.wasmPath]);
    if (!bytes) {
      throw buildLoadError(`could not read wasm path ${options.wasmPath}`);
    }
    return WebAssembly.instantiate(bytes, {});
  }

  if (isNodeRuntime()) {
    const nodeBytes = await readNodeFileIfPresent([
      typeof process.env?.PROV_WASM_PATH === "string"
        ? process.env.PROV_WASM_PATH
        : null,
      (await import("node:url")).fileURLToPath(
        new URL("../wasm/prov_wasm.wasm", import.meta.url),
      ),
    ]);
    if (nodeBytes) {
      return WebAssembly.instantiate(nodeBytes, {});
    }
  }

  const wasmUrl = options.wasmUrl || new URL("../wasm/prov_wasm.wasm", import.meta.url);
  let response;
  try {
    response = await fetch(wasmUrl, {
      method: "GET",
      credentials: "omit",
      cache: "no-store",
    });
  } catch (err) {
    throw buildLoadError(err instanceof Error ? err.message : "fetch failed");
  }
  if (!response.ok) {
    throw buildLoadError(`wasm/prov_wasm.wasm HTTP ${response.status}`);
  }

  if (typeof WebAssembly.instantiateStreaming === "function") {
    const fallbackResponse = response.clone();
    try {
      return await WebAssembly.instantiateStreaming(response, {});
    } catch {
      // Fall back to ArrayBuffer instantiation if streaming/MIME is unavailable.
      const buffer = await fallbackResponse.arrayBuffer();
      return WebAssembly.instantiate(buffer, {});
    }
  }
  const buffer = await response.arrayBuffer();
  return WebAssembly.instantiate(buffer, {});
}

async function loadTrustPem(options) {
  const direct = options.trustPemBytes ?? options.trustPem ?? options.pemBytes ?? null;
  if (direct !== null && direct !== undefined) {
    const bytes = toBytes(direct, "trustPemBytes");
    if (bytes.byteLength === 0) {
      throw buildLoadError("c2pa-trust-list.pem is empty");
    }
    return bytes;
  }

  if (options.trustPemPath) {
    const bytes = await readNodeFileIfPresent([options.trustPemPath]);
    if (!bytes || bytes.byteLength === 0) {
      throw buildLoadError(`could not read trust PEM path ${options.trustPemPath}`);
    }
    return new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  if (isNodeRuntime()) {
    const nodeBytes = await readNodeFileIfPresent([
      typeof process.env?.PROV_TRUST_PEM_PATH === "string"
        ? process.env.PROV_TRUST_PEM_PATH
        : null,
      (await import("node:url")).fileURLToPath(
        new URL("../wasm/c2pa-trust-list.pem", import.meta.url),
      ),
      (await import("node:url")).fileURLToPath(
        new URL("../../assets/trust/c2pa-trust-list.pem", import.meta.url),
      ),
    ]);
    if (nodeBytes && nodeBytes.byteLength > 0) {
      return new Uint8Array(nodeBytes.buffer, nodeBytes.byteOffset, nodeBytes.byteLength);
    }
  }

  const pemUrl =
    options.trustPemUrl || new URL("../wasm/c2pa-trust-list.pem", import.meta.url);
  let response;
  try {
    response = await fetch(pemUrl, {
      method: "GET",
      credentials: "omit",
      cache: "no-store",
    });
  } catch (err) {
    throw buildLoadError(err instanceof Error ? err.message : "trust PEM fetch failed");
  }
  if (!response.ok) {
    throw buildLoadError(`wasm/c2pa-trust-list.pem HTTP ${response.status}`);
  }
  const pemBytes = new Uint8Array(await response.arrayBuffer());
  if (pemBytes.byteLength === 0) {
    throw buildLoadError("c2pa-trust-list.pem is empty");
  }
  return pemBytes;
}

async function instantiateRuntime(options) {
  const result = await loadWasmFromSource(options);
  const instance = result?.instance ?? result;
  const module = result?.module ?? null;
  const exports = instance?.exports;

  if (!exports) {
    throw buildLoadError("WebAssembly instantiation returned no exports");
  }
  if (module) {
    const imports = WebAssembly.Module.imports(module);
    if (imports.length !== 0) {
      throw buildLoadError(`expected zero host imports, found ${imports.length}`);
    }
  }
  for (const name of REQUIRED_EXPORTS) {
    if (!(name in exports)) {
      throw buildLoadError(`missing export ${name}`);
    }
  }
  const abiVersion = exports.prov_wasm_abi_version();
  if (abiVersion !== PROV_WASM_ABI_VERSION) {
    throw buildLoadError(
      `ABI version ${abiVersion} does not match expected v${PROV_WASM_ABI_VERSION}`,
    );
  }

  const pemBytes = await loadTrustPem(options);
  return {
    module,
    instance,
    exports,
    wasmMemory: exports.memory,
    pemBytes,
    abiVersion,
    importCount: module ? WebAssembly.Module.imports(module).length : 0,
  };
}

/**
 * Loads `wasm/prov_wasm.wasm` and `wasm/c2pa-trust-list.pem`.
 * Accepts optional injected bytes/paths for Node tests; the browser default
 * fetches extension-local packaged resources only.
 */
export async function initWasm(options = {}) {
  if (runtime) {
    return {
      abiVersion: runtime.abiVersion,
      importCount: runtime.importCount,
      trustPemBytes: runtime.pemBytes.byteLength,
    };
  }
  if (!initPromise) {
    initPromise = instantiateRuntime(options)
      .then((loaded) => {
        runtime = loaded;
        return {
          abiVersion: loaded.abiVersion,
          importCount: loaded.importCount,
          trustPemBytes: loaded.pemBytes.byteLength,
        };
      })
      .catch((err) => {
        initPromise = null;
        throw err;
      });
  }
  return initPromise;
}

export function isWasmReady() {
  return runtime !== null;
}

export function resetWasmForTests() {
  runtime = null;
  initPromise = null;
}

async function ensureRuntime() {
  if (runtime) return runtime;
  await initWasm();
  return runtime;
}

function allocBytes(rt, length) {
  if (!Number.isInteger(length) || length < 0) {
    throw new WasmCallError("invalid Wasm allocation length");
  }
  const ptr = rt.exports.prov_wasm_alloc(length) >>> 0;
  if (ptr === 0) {
    throw new WasmCallError("prov_wasm_alloc returned null");
  }
  return { ptr, len: length };
}

function freeBytes(rt, alloc) {
  if (alloc && alloc.ptr) {
    try {
      rt.exports.prov_wasm_free(alloc.ptr, alloc.len);
    } catch {
      // Freeing during shutdown should not mask the primary error.
    }
  }
}

function writeBytes(rt, alloc, bytes) {
  const memory = rt.exports.memory.buffer;
  new Uint8Array(memory, alloc.ptr, alloc.len).set(bytes);
}

function readLastError(rt) {
  let lenAlloc = null;
  let errPtr = 0;
  let errLen = 0;
  try {
    lenAlloc = allocBytes(rt, 4);
    new DataView(rt.exports.memory.buffer).setUint32(lenAlloc.ptr, 0, true);
    errPtr = rt.exports.prov_wasm_last_error(lenAlloc.ptr) >>> 0;
    if (!errPtr) return "Unknown Blood Wasm error";
    errLen = new DataView(rt.exports.memory.buffer).getUint32(lenAlloc.ptr, true);
    if (!errLen) return "Unknown Blood Wasm error";
    const bytes = new Uint8Array(rt.exports.memory.buffer, errPtr, errLen).slice();
    return decodeUtf8(bytes);
  } finally {
    if (errPtr) {
      try {
        rt.exports.prov_wasm_free(errPtr, errLen);
      } catch {
        // Ignore cleanup failure.
      }
    }
    freeBytes(rt, lenAlloc);
  }
}

function retireRuntimeOnTrap(rt) {
  if (rt && rt.module) {
    try {
      const fresh = new WebAssembly.Instance(rt.module, {});
      rt.instance = fresh;
      rt.exports = fresh.exports;
      rt.wasmMemory = fresh.exports.memory;
      return;
    } catch {
      // Fall through to full re-init on next call.
    }
  }
  if (runtime === rt) {
    runtime = null;
    initPromise = null;
  }
}

function callBytesExport(rt, { inputBytes, pemBytes = null, flags = null, exportName }) {
  if (typeof rt.exports.prov_wasm_set_clock_epoch === "function") {
    rt.exports.prov_wasm_set_clock_epoch(Math.floor(Date.now() / 1000) >>> 0);
  }
  let inputAlloc = null;
  let pemAlloc = null;
  let outLenAlloc = null;
  let outPtr = 0;
  let outLen = 0;
  let trapped = false;

  try {
    if (inputBytes.byteLength === 0) {
      throw new WasmCallError("input image is empty");
    }
    inputAlloc = allocBytes(rt, inputBytes.byteLength);
    let effectivePem = pemBytes;
    if (effectivePem !== null) {
      pemAlloc = allocBytes(rt, effectivePem.byteLength);
    }
    outLenAlloc = allocBytes(rt, 4);

    // All allocations are complete; recreate views before writing bytes.
    writeBytes(rt, inputAlloc, inputBytes);
    if (pemAlloc) writeBytes(rt, pemAlloc, effectivePem);
    new DataView(rt.exports.memory.buffer).setUint32(outLenAlloc.ptr, 0, true);

    if (exportName === "prov_wasm_probe_bytes") {
      return rt.exports.prov_wasm_probe_bytes(inputAlloc.ptr, inputAlloc.len) >>> 0;
    }

    if (exportName === "prov_wasm_quick_inspect_json") {
      if (!pemAlloc) {
        throw new WasmCallError("missing trust list for quick inspect");
      }
      outPtr =
        rt.exports.prov_wasm_quick_inspect_json(
          inputAlloc.ptr,
          inputAlloc.len,
          pemAlloc.ptr,
          pemAlloc.len,
          outLenAlloc.ptr,
        ) >>> 0;
    } else if (exportName === "prov_wasm_inspect_json") {
      if (!pemAlloc) {
        throw new WasmCallError("missing trust list for inspect");
      }
      outPtr =
        rt.exports.prov_wasm_inspect_json(
          inputAlloc.ptr,
          inputAlloc.len,
          pemAlloc.ptr,
          pemAlloc.len,
          flags ?? PROV_WASM_FLAG_NONE,
          outLenAlloc.ptr,
        ) >>> 0;
    } else {
      throw new WasmCallError(`unknown Wasm export ${exportName}`);
    }

    if (!outPtr) {
      throw new WasmCallError(readLastError(rt));
    }

    outLen = new DataView(rt.exports.memory.buffer).getUint32(outLenAlloc.ptr, true);
    if (!outLen) {
      throw new WasmCallError("Blood Wasm returned an empty output buffer");
    }
    return new Uint8Array(rt.exports.memory.buffer, outPtr, outLen).slice();
  } catch (err) {
    if (err instanceof WebAssembly.RuntimeError) {
      trapped = true;
      retireRuntimeOnTrap(rt);
    }
    throw err;
  } finally {
    if (!trapped) {
      if (outPtr) {
        try {
          rt.exports.prov_wasm_free(outPtr, outLen);
        } catch {
          // Ignore cleanup failure.
        }
      }
      freeBytes(rt, outLenAlloc);
      freeBytes(rt, pemAlloc);
      freeBytes(rt, inputAlloc);
    }
  }
}

function classifyInspectError(message, inputLength) {
  const lower = String(message ?? "").toLowerCase();
  if (lower.includes("empty")) {
    return {
      kind: "error",
      tone: "warn",
      code: "empty",
      headline: "Image file is empty",
      summary: "That file is empty. Choose a JPEG, PNG, WebP, or AVIF image.",
    };
  }
  if (
    lower.includes("isn't supported") ||
    lower.includes("unsupported") ||
    lower.includes("gif") ||
    lower.includes("heic") ||
    lower.includes("heif") ||
    lower.includes("svg") ||
    lower.includes("animation") ||
    lower.includes("animated")
  ) {
    return {
      kind: "unsupported",
      tone: "caution",
      code: "unsupported",
      headline: "Unsupported image format",
      summary: sanitizeText(message, 480) ?? "That image format is not supported.",
    };
  }
  if (inputLength > MAX_BYTES) {
    return {
      kind: "error",
      tone: "warn",
      code: "too_large",
      headline: "Image exceeds 10 MB limit",
      summary: "That image exceeds the 10 MB local-inspection limit.",
    };
  }
  return {
    kind: "error",
    tone: "warn",
    code: "malformed",
    headline: "Could not inspect image",
    summary:
      sanitizeText(message, 480) ??
      "The file did not contain a readable supported image.",
  };
}

/**
 * Returns the prov_wasm probe bitmask:
 * bit 0 = valid image container, bit 1 = C2PA manifest present, bit 2 = dimensions.
 */
export async function probeBytes(input) {
  const bytes = toBytes(input);
  if (bytes.byteLength > MAX_BYTES) {
    return 0;
  }
  const rt = await ensureRuntime();
  if (bytes.byteLength === 0) return 0;
  return callBytesExport(rt, {
    inputBytes: bytes,
    exportName: "prov_wasm_probe_bytes",
  });
}

/**
 * Runs the Blood `prov_wasm_quick_inspect_json` export (metadata + full local
 * C2PA cryptographic verification, skipping pixel/watermark forensics) and
 * returns a UI-safe normalized result.
 */
export async function quickInspect(input) {
  let bytes;
  try {
    bytes = toBytes(input, "image bytes");
  } catch (err) {
    return makeErrorResult({
      headline: "Could not inspect image",
      summary: err instanceof Error ? err.message : "Invalid image buffer.",
      kind: "error",
      tone: "warn",
      code: "invalid_input",
    });
  }

  const inputLength = bytes.byteLength;
  if (inputLength === 0) {
    return makeErrorResult({
      headline: "Image file is empty",
      summary: "That file is empty. Choose a JPEG, PNG, WebP, or AVIF image.",
      kind: "error",
      tone: "warn",
      code: "empty",
      bytes: 0,
    });
  }
  if (inputLength > MAX_BYTES) {
    return makeErrorResult({
      headline: "Image exceeds 10 MB limit",
      summary: "That image exceeds the 10 MB local-inspection limit.",
      kind: "error",
      tone: "warn",
      code: "too_large",
      bytes: inputLength,
    });
  }

  let rt;
  try {
    rt = await ensureRuntime();
  } catch (err) {
    return makeErrorResult({
      headline: "Blood inspection core not built yet",
      summary: err instanceof Error ? err.message : WASM_BUILD_HINT,
      kind: "error",
      tone: "caution",
      code: "wasm_unavailable",
      bytes: inputLength,
    });
  }

  try {
    const output = callBytesExport(rt, {
      inputBytes: bytes,
      pemBytes: rt.pemBytes,
      exportName: "prov_wasm_quick_inspect_json",
    });
    const parsed = JSON.parse(decodeUtf8(output));
    return normalizeQuickResult(parsed, inputLength);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const info = classifyInspectError(message, inputLength);
    return makeErrorResult({
      ...info,
      bytes: inputLength,
    });
  }
}

/**
 * Runs the Blood `prov_wasm_inspect_json` export (full analysis report).
 * Options: { deep, skipC2pa, skipForensics }.
 */
export async function fullInspect(input, options = {}) {
  let bytes;
  try {
    bytes = toBytes(input, "image bytes");
  } catch (err) {
    return {
      ok: false,
      error: {
        code: "invalid_input",
        message: err instanceof Error ? err.message : "Invalid image buffer.",
      },
      caveat: NEGATIVE_CAVEAT,
    };
  }

  const { deep = false, skipC2pa = false, skipForensics = false } = options ?? {};
  if (bytes.byteLength === 0) {
    return {
      ok: false,
      error: { code: "empty", message: "That file is empty." },
      caveat: NEGATIVE_CAVEAT,
    };
  }
  if (bytes.byteLength > MAX_BYTES) {
    return {
      ok: false,
      error: {
        code: "too_large",
        message: "That image exceeds the 10 MB local-inspection limit.",
      },
      caveat: NEGATIVE_CAVEAT,
    };
  }

  let rt;
  try {
    rt = await ensureRuntime();
  } catch (err) {
    return {
      ok: false,
      error: {
        code: "wasm_unavailable",
        message: err instanceof Error ? err.message : WASM_BUILD_HINT,
      },
      caveat: NEGATIVE_CAVEAT,
    };
  }

  const flags =
    (skipC2pa ? PROV_WASM_FLAG_SKIP_C2PA : 0) |
    (deep ? PROV_WASM_FLAG_DEEP_FORENSICS : 0) |
    (skipForensics ? PROV_WASM_FLAG_SKIP_FORENSICS : 0);

  try {
    const output = callBytesExport(rt, {
      inputBytes: bytes,
      pemBytes: rt.pemBytes,
      flags,
      exportName: "prov_wasm_inspect_json",
    });
    const parsed = JSON.parse(decodeUtf8(output));
    return {
      ok: true,
      ...parsed,
      caveat: NEGATIVE_CAVEAT,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      error: {
        code: "inspect_failed",
        message: sanitizeText(message, 480) ?? "Blood inspection failed.",
      },
      caveat: NEGATIVE_CAVEAT,
    };
  }
}
