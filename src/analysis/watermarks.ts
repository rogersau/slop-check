export type LocalWatermarkTechnique = "stealth-pnginfo" | "sd-dwtdct";

export type StealthVariant =
  | "stealth_pnginfo"
  | "stealth_pngcomp"
  | "stealth_rgbinfo"
  | "stealth_rgbcomp";

export type SdDwtDctPayloadId = "SDV2" | "StableDiffusionV1" | "StableDiffusionV1-48" | "SDV2-32";

export type LocalWatermarkHit = {
  technique: LocalWatermarkTechnique;
  label: string;
  confidence: "strong" | "moderate";
  /** Fraction of matched magic bits (0..1) for bit-voted watermarks such as DwtDct. */
  bitAccuracy?: number;
  /** Safe, redacted descriptor of the matched payload — NEVER raw prompt text. */
  matchedPayload?: string;
  /** Specific sub-variant identifier (e.g. "stealth_pngcomp", "SDV2", "StableDiffusionV1"). */
  variant: string;
  /** Decompressed payload byte size for stealth PNG metadata hits (contents redacted). */
  payloadBytes?: number;
  summary: string;
  aiRelated: boolean;
};

export type LocalWatermarkReport = {
  checked: LocalWatermarkTechnique[];
  hits: LocalWatermarkHit[];
  limitations: string[];
};

export type DetectLocalWatermarksOptions = {
  /** Inspect column-major Alpha/RGB LSB stealth PNG metadata. Default: true. */
  checkStealthPng?: boolean;
  /** Inspect Stable Diffusion / Diffusers DwtDct frequency-domain watermark. Default: true. */
  checkSdDwtDct?: boolean;
  /** Quantization scale for DwtDct (imwatermark default is 36). */
  dwtDctScale?: number;
};

const MAX_STEALTH_DECOMPRESSED_BYTES = 512 * 1024;
const STEALTH_MAGIC_BYTES = 15;
const STEALTH_MAGIC_BITS = STEALTH_MAGIC_BYTES * 8;
const STEALTH_LEN_BITS = 32;
const DEFAULT_DWTDCT_SCALE = 36;
const MIN_DWTDCT_DIM = 64;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: false });

const ALPHA_STEALTH_SIGNATURES = new Set<StealthVariant>(["stealth_pnginfo", "stealth_pngcomp"]);
const RGB_STEALTH_SIGNATURES = new Set<StealthVariant>(["stealth_rgbinfo", "stealth_rgbcomp"]);

/**
 * Exact 48-bit `WATERMARK_MESSAGE` embedded by Hugging Face `diffusers`
 * (`StableDiffusionWatermarker` / `StableDiffusionXLWatermarker`):
 * `0b10110011_11101100_10010000_01111011_10110001_10011110`
 */
const DIFFUSERS_SDV2_BITS: readonly number[] = [
  1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1,
  0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0,
];

function asciiToBits(text: string): number[] {
  const bytes = textEncoder.encode(text);
  const bits: number[] = [];
  for (const byte of bytes) {
    for (let shift = 7; shift >= 0; shift -= 1) {
      bits.push((byte >> shift) & 1);
    }
  }
  return bits;
}

const SDV1_FULL_BITS: readonly number[] = asciiToBits("StableDiffusionV1"); // 136 bits
const SDV1_PREFIX48_BITS: readonly number[] = SDV1_FULL_BITS.slice(0, 48); // "Stable" (48 bits)
const SDV2_ASCII32_BITS: readonly number[] = asciiToBits("SDV2"); // 32 bits

type DwtDctPayloadSpec = {
  id: SdDwtDctPayloadId;
  label: string;
  bits: readonly number[];
  /** Strict Hamming distance threshold for strong confidence (union-bound FP < 10^-9). */
  strongMaxHamming: number;
  /** Strict Hamming distance threshold for moderate confidence (union-bound FP < 10^-9). */
  moderateMaxHamming: number;
  minVotesPerBit: number;
};

/**
 * False-positive math (independent uniform bits under null hypothesis):
 * - 48-bit SDV2 (d <= 3): sum_{k=0..3} C(48,k) / 2^48 = 18,473 / 2.81e14 = 6.56e-11
 * - 136-bit StableDiffusionV1 (d <= 20): P(Bin(136,0.5) >= 116) < 1e-15
 * - 48-bit StableDiffusionV1-48 (d <= 3): 6.56e-11
 * - 32-bit SDV2-32 (d == 0): 1 / 2^32 = 2.33e-10
 * Total union-bound false-positive rate across all 4 payloads <= 3.64e-10 (< 10^-9).
 */
const DWTDCT_PAYLOADS: readonly DwtDctPayloadSpec[] = [
  {
    id: "SDV2",
    label: "Stable Diffusion / Diffusers (48-bit SDV2)",
    bits: DIFFUSERS_SDV2_BITS,
    strongMaxHamming: 2,
    moderateMaxHamming: 3,
    minVotesPerBit: 1,
  },
  {
    id: "StableDiffusionV1",
    label: "Stable Diffusion v1 (136-bit StableDiffusionV1)",
    bits: SDV1_FULL_BITS,
    strongMaxHamming: 14,
    moderateMaxHamming: 20,
    minVotesPerBit: 1,
  },
  {
    id: "StableDiffusionV1-48",
    label: "Stable Diffusion v1 (48-bit prefix)",
    bits: SDV1_PREFIX48_BITS,
    strongMaxHamming: 2,
    moderateMaxHamming: 3,
    minVotesPerBit: 1,
  },
  {
    id: "SDV2-32",
    label: "Stable Diffusion (32-bit SDV2)",
    bits: SDV2_ASCII32_BITS,
    strongMaxHamming: 0,
    moderateMaxHamming: 0,
    minVotesPerBit: 4,
  },
];

function payloadBitsForId(id: SdDwtDctPayloadId): readonly number[] {
  const found = DWTDCT_PAYLOADS.find((spec) => spec.id === id);
  return found ? found.bits : DIFFUSERS_SDV2_BITS;
}

/** Precomputed 4x4 orthonormal DCT-II basis matrix C[u * 4 + x]. */
const DCT4_MATRIX: readonly number[] = (() => {
  const out = new Array<number>(16);
  for (let u = 0; u < 4; u += 1) {
    const alpha = u === 0 ? 0.5 : Math.SQRT1_2;
    for (let x = 0; x < 4; x += 1) {
      out[u * 4 + x] = alpha * Math.cos(((2 * x + 1) * u * Math.PI) / 8);
    }
  }
  return out;
})();

/** Exact 2D orthonormal 4x4 DCT-II: D = C * B * C^T. */
function dct2d4x4(block: Float64Array, out: Float64Array, tmp: Float64Array): void {
  // tmp = C * block
  for (let r = 0; r < 4; r += 1) {
    const cr0 = DCT4_MATRIX[r * 4]!;
    const cr1 = DCT4_MATRIX[r * 4 + 1]!;
    const cr2 = DCT4_MATRIX[r * 4 + 2]!;
    const cr3 = DCT4_MATRIX[r * 4 + 3]!;
    for (let c = 0; c < 4; c += 1) {
      tmp[r * 4 + c] =
        cr0 * block[c]! + cr1 * block[4 + c]! + cr2 * block[8 + c]! + cr3 * block[12 + c]!;
    }
  }
  // out = tmp * C^T
  for (let r = 0; r < 4; r += 1) {
    const t0 = tmp[r * 4]!;
    const t1 = tmp[r * 4 + 1]!;
    const t2 = tmp[r * 4 + 2]!;
    const t3 = tmp[r * 4 + 3]!;
    for (let c = 0; c < 4; c += 1) {
      out[r * 4 + c] =
        t0 * DCT4_MATRIX[c * 4]! +
        t1 * DCT4_MATRIX[c * 4 + 1]! +
        t2 * DCT4_MATRIX[c * 4 + 2]! +
        t3 * DCT4_MATRIX[c * 4 + 3]!;
    }
  }
}

/** Exact 2D orthonormal 4x4 IDCT-II: B = C^T * D * C. */
function idct2d4x4(dct: Float64Array, out: Float64Array, tmp: Float64Array): void {
  // tmp = C^T * dct
  for (let r = 0; r < 4; r += 1) {
    const c0r = DCT4_MATRIX[r]!;
    const c1r = DCT4_MATRIX[4 + r]!;
    const c2r = DCT4_MATRIX[8 + r]!;
    const c3r = DCT4_MATRIX[12 + r]!;
    for (let c = 0; c < 4; c += 1) {
      tmp[r * 4 + c] = c0r * dct[c]! + c1r * dct[4 + c]! + c2r * dct[8 + c]! + c3r * dct[12 + c]!;
    }
  }
  // out = tmp * C
  for (let r = 0; r < 4; r += 1) {
    const t0 = tmp[r * 4]!;
    const t1 = tmp[r * 4 + 1]!;
    const t2 = tmp[r * 4 + 2]!;
    const t3 = tmp[r * 4 + 3]!;
    for (let c = 0; c < 4; c += 1) {
      out[r * 4 + c] =
        t0 * DCT4_MATRIX[c]! +
        t1 * DCT4_MATRIX[4 + c]! +
        t2 * DCT4_MATRIX[8 + c]! +
        t3 * DCT4_MATRIX[12 + c]!;
    }
  }
}

/** OpenCV COLOR_BGR2YUV U-channel value from RGB pixel. */
function rgbToU(r: number, g: number, b: number): number {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  return 0.492 * (b - y) + 128;
}

/**
 * Column-major LSB bit reader matching the documented stealth PNG spec
 * (NovelAI / sd-webui-stealth-pnginfo / ComfyUI stealth nodes).
 */
class ColumnMajorLsbReader {
  private readonly rgba: Uint8ClampedArray;
  private readonly width: number;
  private readonly height: number;
  private readonly mode: "alpha" | "rgb";
  private x = 0;
  private y = 0;
  private channel = 0; // 0..2 for rgb mode

  constructor(rgba: Uint8ClampedArray, width: number, height: number, mode: "alpha" | "rgb") {
    this.rgba = rgba;
    this.width = width;
    this.height = height;
    this.mode = mode;
  }

  get totalBits(): number {
    return this.width * this.height * (this.mode === "alpha" ? 1 : 3);
  }

  readBit(): number | null {
    if (this.x >= this.width) return null;
    const pixelIndex = (this.y * this.width + this.x) * 4;
    let bit: number;
    if (this.mode === "alpha") {
      bit = this.rgba[pixelIndex + 3]! & 1;
      this.y += 1;
      if (this.y >= this.height) {
        this.y = 0;
        this.x += 1;
      }
    } else {
      bit = this.rgba[pixelIndex + this.channel]! & 1;
      this.channel += 1;
      if (this.channel >= 3) {
        this.channel = 0;
        this.y += 1;
        if (this.y >= this.height) {
          this.y = 0;
          this.x += 1;
        }
      }
    }
    return bit;
  }

  readBytes(count: number): Uint8Array | null {
    const out = new Uint8Array(count);
    for (let i = 0; i < count; i += 1) {
      let byte = 0;
      for (let b = 0; b < 8; b += 1) {
        const bit = this.readBit();
        if (bit === null) return null;
        byte = (byte << 1) | bit;
      }
      out[i] = byte;
    }
    return out;
  }

  readU32BE(): number | null {
    const bytes = this.readBytes(4);
    if (!bytes) return null;
    return (
      ((bytes[0]! << 24) >>> 0) + ((bytes[1]! << 16) >>> 0) + ((bytes[2]! << 8) >>> 0) + bytes[3]!
    );
  }
}

async function gunzipBounded(
  compressed: Uint8Array,
  maxBytes: number,
): Promise<{ data: Uint8Array | null; exceeded: boolean; failed: boolean }> {
  try {
    const body = new Response(compressed.slice().buffer as ArrayBuffer).body;
    if (body === null) {
      return { data: null, exceeded: false, failed: true };
    }
    const reader = body.pipeThrough(new DecompressionStream("gzip")).getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        const step = await reader.read();
        if (step.done) break;
        const chunk = step.value;
        if (total + chunk.byteLength > maxBytes) {
          try {
            await reader.cancel();
          } catch {
            // Cancellation errors are secondary to enforcing the decompression cap.
          }
          return { data: null, exceeded: true, failed: false };
        }
        chunks.push(chunk);
        total += chunk.byteLength;
      }
    } finally {
      reader.releaseLock();
    }

    const out = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { data: out, exceeded: false, failed: false };
  } catch {
    return { data: null, exceeded: false, failed: true };
  }
}

async function gzipBytes(raw: Uint8Array): Promise<Uint8Array> {
  const body = new Response(raw.slice().buffer as ArrayBuffer).body;
  if (body === null) {
    throw new Error("runtime lacks Response body for CompressionStream");
  }
  const stream = body.pipeThrough(new CompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Validates that decompressed stealth payload text is structured AI generation
 * metadata (JSON object or A1111 generation parameter block). Returns ONLY a safe
 * format label — never returns any prompt or field content!
 */
function classifyStealthPayloadFormat(
  payloadBytes: Uint8Array,
): "JSON" | "A1111 parameters" | null {
  if (payloadBytes.byteLength === 0) return null;
  const text = textDecoder.decode(payloadBytes).trim();
  if (text.length === 0) return null;

  if (text.startsWith("{") && text.endsWith("}")) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
        if (Object.keys(parsed as Record<string, unknown>).length > 0) {
          return "JSON";
        }
      }
    } catch {
      // Not valid JSON; fall through to parameter check.
    }
  }

  const isA1111Params =
    /\bSteps:\s*\d+/i.test(text) &&
    /\b(?:Sampler|CFG scale|Schedule type|Seed|Model|Size):/i.test(text);
  if (isA1111Params) {
    return "A1111 parameters";
  }

  return null;
}

async function detectStealthMode(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mode: "alpha" | "rgb",
  limitations: string[],
): Promise<LocalWatermarkHit | null> {
  const reader = new ColumnMajorLsbReader(rgba, width, height, mode);
  if (reader.totalBits < STEALTH_MAGIC_BITS + STEALTH_LEN_BITS + 8) {
    return null;
  }

  const magicBytes = reader.readBytes(STEALTH_MAGIC_BYTES);
  if (!magicBytes) return null;
  const magic = textDecoder.decode(magicBytes) as StealthVariant;
  const expectedSet = mode === "alpha" ? ALPHA_STEALTH_SIGNATURES : RGB_STEALTH_SIGNATURES;
  if (!expectedSet.has(magic)) {
    return null;
  }

  const paramLenBits = reader.readU32BE();
  if (
    paramLenBits === null ||
    paramLenBits === 0 ||
    paramLenBits % 8 !== 0 ||
    STEALTH_MAGIC_BITS + STEALTH_LEN_BITS + paramLenBits > reader.totalBits
  ) {
    limitations.push(
      `Found ${magic} header, but its declared payload length was invalid or truncated.`,
    );
    return null;
  }

  const rawByteLen = paramLenBits / 8;
  const isCompressed = magic === "stealth_pngcomp" || magic === "stealth_rgbcomp";
  if (rawByteLen > MAX_STEALTH_DECOMPRESSED_BYTES) {
    limitations.push(
      `Found ${magic} header, but the embedded payload exceeded the 512 KiB safety bound and was skipped.`,
    );
    return null;
  }

  const rawPayload = reader.readBytes(rawByteLen);
  if (!rawPayload) return null;

  let decodedBytes: Uint8Array;
  if (isCompressed) {
    const inflated = await gunzipBounded(rawPayload, MAX_STEALTH_DECOMPRESSED_BYTES);
    if (inflated.exceeded) {
      limitations.push(
        `Found ${magic} header, but decompressed payload exceeded the 512 KiB safety bound.`,
      );
      return null;
    }
    if (inflated.failed || inflated.data === null) {
      limitations.push(`Found ${magic} header, but its gzip stream could not be decompressed.`);
      return null;
    }
    decodedBytes = inflated.data;
  } else {
    decodedBytes = rawPayload;
  }

  const formatKind = classifyStealthPayloadFormat(decodedBytes);
  if (formatKind === null) {
    limitations.push(
      `Found ${magic} header, but payload did not validate as structured generation JSON or parameters.`,
    );
    return null;
  }

  const compressionLabel = isCompressed ? "gzip, " : "";
  return {
    technique: "stealth-pnginfo",
    label: "Stealth PNG metadata",
    confidence: "strong",
    matchedPayload: `${magic} (${compressionLabel}${formatKind})`,
    variant: magic,
    payloadBytes: decodedBytes.byteLength,
    summary: `Found hidden pixel-LSB stealth metadata (${magic}, ${decodedBytes.byteLength} bytes) commonly written by NovelAI, Automatic1111, or ComfyUI. Contents are redacted and never displayed.`,
    aiRelated: true,
  };
}

function detectSdDwtDct(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  scale: number,
): { hit: LocalWatermarkHit | null; skippedReason: string | null } {
  if (width < MIN_DWTDCT_DIM || height < MIN_DWTDCT_DIM) {
    return {
      hit: null,
      skippedReason: `Image dimensions (${width}×${height}) are below the ${MIN_DWTDCT_DIM}×${MIN_DWTDCT_DIM} minimum needed for Stable Diffusion DwtDct watermark decoding.`,
    };
  }

  const llW = Math.floor(width / 2);
  const llH = Math.floor(height / 2);
  const blockCols = Math.floor(llW / 4);
  const blockRows = Math.floor(llH / 4);
  const totalBlocks = blockRows * blockCols;
  if (totalBlocks < 48) {
    return {
      hit: null,
      skippedReason: "Image does not contain enough 4×4 DWT-DCT blocks for reliable bit voting.",
    };
  }

  // Extract one hard bit vote per 4x4 block in the level-1 Haar LL subband of U.
  // Process 4 LL rows (= 8 image rows) at a time so peak memory stays O(width).
  const blockBits = new Uint8Array(totalBlocks);
  const llStrip = new Float64Array(4 * llW);
  const block4x4 = new Float64Array(16);
  const dct4x4 = new Float64Array(16);
  const tmp4x4 = new Float64Array(16);
  const halfScale = scale * 0.5;

  let blockIndex = 0;
  for (let br = 0; br < blockRows; br += 1) {
    const llRowStart = br * 4;
    for (let r = 0; r < 4; r += 1) {
      const y0 = (llRowStart + r) * 2;
      const y1 = y0 + 1;
      const rowOff0 = y0 * width * 4;
      const rowOff1 = y1 * width * 4;
      const stripOff = r * llW;
      for (let c = 0; c < llW; c += 1) {
        const xOff0 = rowOff0 + c * 8;
        const xOff1 = rowOff1 + c * 8;
        const u00 = rgbToU(rgba[xOff0]!, rgba[xOff0 + 1]!, rgba[xOff0 + 2]!);
        const u01 = rgbToU(rgba[xOff0 + 4]!, rgba[xOff0 + 5]!, rgba[xOff0 + 6]!);
        const u10 = rgbToU(rgba[xOff1]!, rgba[xOff1 + 1]!, rgba[xOff1 + 2]!);
        const u11 = rgbToU(rgba[xOff1 + 4]!, rgba[xOff1 + 5]!, rgba[xOff1 + 6]!);
        llStrip[stripOff + c] = 0.5 * (u00 + u01 + u10 + u11);
      }
    }

    for (let bc = 0; bc < blockCols; bc += 1) {
      const cStart = bc * 4;
      for (let r = 0; r < 4; r += 1) {
        const srcOff = r * llW + cStart;
        const dstOff = r * 4;
        block4x4[dstOff] = llStrip[srcOff]!;
        block4x4[dstOff + 1] = llStrip[srcOff + 1]!;
        block4x4[dstOff + 2] = llStrip[srcOff + 2]!;
        block4x4[dstOff + 3] = llStrip[srcOff + 3]!;
      }
      dct2d4x4(block4x4, dct4x4, tmp4x4);
      const dc = dct4x4[0]!;
      const rem = ((dc % scale) + scale) % scale;
      blockBits[blockIndex] = rem > halfScale ? 1 : 0;
      blockIndex += 1;
    }
  }

  for (const spec of DWTDCT_PAYLOADS) {
    const wmLen = spec.bits.length;
    if (totalBlocks < wmLen * spec.minVotesPerBit) continue;

    const ones = new Uint32Array(wmLen);
    const counts = new Uint32Array(wmLen);
    for (let i = 0; i < totalBlocks; i += 1) {
      const slot = i % wmLen;
      counts[slot] = counts[slot]! + 1;
      if (blockBits[i] === 1) {
        ones[slot] = ones[slot]! + 1;
      }
    }

    let hamming = 0;
    for (let slot = 0; slot < wmLen; slot += 1) {
      const recoveredBit = ones[slot]! * 2 > counts[slot]! ? 1 : 0;
      if (recoveredBit !== spec.bits[slot]) {
        hamming += 1;
      }
    }

    if (hamming <= spec.moderateMaxHamming) {
      const matched = wmLen - hamming;
      const bitAccuracy = Number((matched / wmLen).toFixed(4));
      const confidence: "strong" | "moderate" =
        hamming <= spec.strongMaxHamming ? "strong" : "moderate";
      return {
        hit: {
          technique: "sd-dwtdct",
          label: "Stable Diffusion DwtDct watermark",
          confidence,
          bitAccuracy,
          matchedPayload: spec.id,
          variant: spec.id,
          summary: `Detected open Stable Diffusion / Diffusers DwtDct frequency-domain watermark (${spec.id}, ${matched}/${wmLen} magic bits matched).`,
          aiRelated: true,
        },
        skippedReason: null,
      };
    }
  }

  return { hit: null, skippedReason: null };
}

/**
 * Runs deterministic, browser-side open watermark and stealth metadata decoders
 * over raw RGBA pixel data without issuing any network requests or mutating the buffer.
 */
export async function detectLocalWatermarksFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: DetectLocalWatermarksOptions = {},
): Promise<LocalWatermarkReport> {
  const checked: LocalWatermarkTechnique[] = [];
  const hits: LocalWatermarkHit[] = [];
  const limitations: string[] = [];

  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width <= 0 ||
    height <= 0 ||
    rgba.length < width * height * 4
  ) {
    return {
      checked,
      hits,
      limitations: ["Invalid or incomplete RGBA pixel buffer; local watermark decoding skipped."],
    };
  }

  const checkStealth = options.checkStealthPng ?? true;
  const checkDwtDct = options.checkSdDwtDct ?? true;
  const scale =
    typeof options.dwtDctScale === "number" &&
    Number.isFinite(options.dwtDctScale) &&
    options.dwtDctScale > 0
      ? options.dwtDctScale
      : DEFAULT_DWTDCT_SCALE;

  if (checkStealth) {
    checked.push("stealth-pnginfo");
    const alphaHit = await detectStealthMode(rgba, width, height, "alpha", limitations);
    if (alphaHit) {
      hits.push(alphaHit);
    } else {
      const rgbHit = await detectStealthMode(rgba, width, height, "rgb", limitations);
      if (rgbHit) {
        hits.push(rgbHit);
      }
    }
  }

  if (checkDwtDct) {
    const res = detectSdDwtDct(rgba, width, height, scale);
    if (res.skippedReason) {
      limitations.push(res.skippedReason);
    } else {
      checked.push("sd-dwtdct");
      if (res.hit) {
        hits.push(res.hit);
      }
    }
  }

  limitations.push(
    "Local watermark checks only inspect documented open formats (Stealth PNG Info and Stable Diffusion DwtDct), not proprietary vendor watermarks such as SynthID. Resizing, cropping, or heavy recompression can remove open watermarks.",
  );

  return { checked, hits, limitations };
}

/**
 * Deterministic test helper: embeds a real `imwatermark` DwtDct watermark
 * (level-1 2D Haar DWT on U channel + 4x4 2D DCT DC quantization) into a copy of `rgba`.
 */
export function embedSdDwtDctWatermarkForTest(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: {
    payload?: SdDwtDctPayloadId;
    scale?: number;
  } = {},
): Uint8ClampedArray {
  if (width < MIN_DWTDCT_DIM || height < MIN_DWTDCT_DIM || rgba.length < width * height * 4) {
    throw new Error("RGBA buffer is too small for DwtDct watermark embedding");
  }

  const out = new Uint8ClampedArray(rgba);
  const scale = options.scale ?? DEFAULT_DWTDCT_SCALE;
  const wmBits = payloadBitsForId(options.payload ?? "SDV2");
  const wmLen = wmBits.length;

  const pixelCount = width * height;
  const yPlane = new Float64Array(pixelCount);
  const uPlane = new Float64Array(pixelCount);
  const vPlane = new Float64Array(pixelCount);

  for (let i = 0; i < pixelCount; i += 1) {
    const idx = i * 4;
    const r = out[idx]!;
    const g = out[idx + 1]!;
    const b = out[idx + 2]!;
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    yPlane[i] = y;
    uPlane[i] = 0.492 * (b - y) + 128;
    vPlane[i] = 0.877 * (r - y) + 128;
  }

  // Level-1 2D Haar DWT on U channel
  const llW = Math.floor(width / 2);
  const llH = Math.floor(height / 2);
  const subSize = llW * llH;
  const ll = new Float64Array(subSize);
  const lh = new Float64Array(subSize);
  const hl = new Float64Array(subSize);
  const hh = new Float64Array(subSize);

  for (let r = 0; r < llH; r += 1) {
    const y0 = r * 2;
    const y1 = y0 + 1;
    for (let c = 0; c < llW; c += 1) {
      const x0 = c * 2;
      const x1 = x0 + 1;
      const a = uPlane[y0 * width + x0]!;
      const b = uPlane[y0 * width + x1]!;
      const cVal = uPlane[y1 * width + x0]!;
      const d = uPlane[y1 * width + x1]!;
      const sIdx = r * llW + c;
      ll[sIdx] = 0.5 * (a + b + cVal + d);
      lh[sIdx] = 0.5 * (a + b - cVal - d);
      hl[sIdx] = 0.5 * (a - b + cVal - d);
      hh[sIdx] = 0.5 * (a - b - cVal + d);
    }
  }

  // 4x4 block 2D DCT quantization on LL subband
  const blockCols = Math.floor(llW / 4);
  const blockRows = Math.floor(llH / 4);
  const block4x4 = new Float64Array(16);
  const dct4x4 = new Float64Array(16);
  const tmp4x4 = new Float64Array(16);

  let blockIndex = 0;
  for (let br = 0; br < blockRows; br += 1) {
    for (let bc = 0; bc < blockCols; bc += 1) {
      for (let r = 0; r < 4; r += 1) {
        const srcOff = (br * 4 + r) * llW + bc * 4;
        const dstOff = r * 4;
        block4x4[dstOff] = ll[srcOff]!;
        block4x4[dstOff + 1] = ll[srcOff + 1]!;
        block4x4[dstOff + 2] = ll[srcOff + 2]!;
        block4x4[dstOff + 3] = ll[srcOff + 3]!;
      }

      dct2d4x4(block4x4, dct4x4, tmp4x4);
      const wmBit = wmBits[blockIndex % wmLen]!;
      const q = Math.floor(dct4x4[0]! / scale);
      dct4x4[0] = (q + 0.25 + 0.5 * wmBit) * scale;
      idct2d4x4(dct4x4, block4x4, tmp4x4);

      for (let r = 0; r < 4; r += 1) {
        const dstOff = (br * 4 + r) * llW + bc * 4;
        const srcOff = r * 4;
        ll[dstOff] = block4x4[srcOff]!;
        ll[dstOff + 1] = block4x4[srcOff + 1]!;
        ll[dstOff + 2] = block4x4[srcOff + 2]!;
        ll[dstOff + 3] = block4x4[srcOff + 3]!;
      }
      blockIndex += 1;
    }
  }

  // Inverse 2D Haar DWT back into U plane
  for (let r = 0; r < llH; r += 1) {
    const y0 = r * 2;
    const y1 = y0 + 1;
    for (let c = 0; c < llW; c += 1) {
      const x0 = c * 2;
      const x1 = x0 + 1;
      const sIdx = r * llW + c;
      const vLL = ll[sIdx]!;
      const vLH = lh[sIdx]!;
      const vHL = hl[sIdx]!;
      const vHH = hh[sIdx]!;
      uPlane[y0 * width + x0] = 0.5 * (vLL + vLH + vHL + vHH);
      uPlane[y0 * width + x1] = 0.5 * (vLL + vLH - vHL - vHH);
      uPlane[y1 * width + x0] = 0.5 * (vLL - vLH + vHL - vHH);
      uPlane[y1 * width + x1] = 0.5 * (vLL - vLH - vHL + vHH);
    }
  }

  // Inverse YUV -> RGB (preserving Alpha)
  for (let i = 0; i < pixelCount; i += 1) {
    const idx = i * 4;
    const y = yPlane[i]!;
    const u = uPlane[i]! - 128;
    const v = vPlane[i]! - 128;
    const r = y + v / 0.877;
    const b = y + u / 0.492;
    const g = (y - 0.299 * r - 0.114 * b) / 0.587;
    out[idx] = Math.max(0, Math.min(255, Math.round(r)));
    out[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
    out[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
  }

  return out;
}

/**
 * Deterministic test helper: embeds column-major Alpha or RGB LSB stealth PNG metadata
 * matching the documented NovelAI / A1111 / ComfyUI stealth PNG specification.
 */
export async function embedStealthPngInfoForTest(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  payload: string,
  options: {
    mode?: "alpha" | "rgb";
    compressed?: boolean;
  } = {},
): Promise<Uint8ClampedArray> {
  const mode = options.mode ?? "alpha";
  const compressed = options.compressed ?? true;
  const signature: StealthVariant =
    mode === "alpha"
      ? compressed
        ? "stealth_pngcomp"
        : "stealth_pnginfo"
      : compressed
        ? "stealth_rgbcomp"
        : "stealth_rgbinfo";

  const rawBytes = textEncoder.encode(payload);
  const bodyBytes = compressed ? await gzipBytes(rawBytes) : rawBytes;
  const sigBytes = textEncoder.encode(signature);
  const lenBytes = new Uint8Array(4);
  new DataView(lenBytes.buffer).setUint32(0, bodyBytes.byteLength * 8, false);

  const wireBytes = new Uint8Array(sigBytes.byteLength + 4 + bodyBytes.byteLength);
  wireBytes.set(sigBytes, 0);
  wireBytes.set(lenBytes, sigBytes.byteLength);
  wireBytes.set(bodyBytes, sigBytes.byteLength + 4);

  const totalBitsNeeded = wireBytes.byteLength * 8;
  const capacityBits = width * height * (mode === "alpha" ? 1 : 3);
  if (totalBitsNeeded > capacityBits) {
    throw new Error(
      `Image capacity (${capacityBits} bits) is too small for stealth payload (${totalBitsNeeded} bits)`,
    );
  }

  const out = new Uint8ClampedArray(rgba);
  let x = 0;
  let y = 0;
  let channel = 0;

  for (let byteIdx = 0; byteIdx < wireBytes.byteLength; byteIdx += 1) {
    const byte = wireBytes[byteIdx]!;
    for (let shift = 7; shift >= 0; shift -= 1) {
      const bit = (byte >> shift) & 1;
      const pixelIndex = (y * width + x) * 4;
      if (mode === "alpha") {
        out[pixelIndex + 3] = (out[pixelIndex + 3]! & 0xfe) | bit;
        y += 1;
        if (y >= height) {
          y = 0;
          x += 1;
        }
      } else {
        out[pixelIndex + channel] = (out[pixelIndex + channel]! & 0xfe) | bit;
        channel += 1;
        if (channel >= 3) {
          channel = 0;
          y += 1;
          if (y >= height) {
            y = 0;
            x += 1;
          }
        }
      }
    }
  }

  return out;
}
