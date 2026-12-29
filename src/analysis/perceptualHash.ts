/**
 * Pure local 64-bit perceptual hashing (pHash + dHash) and heuristic similarity scoring.
 *
 * Strictly operates on bounded derived canvases/rasters — never mutates original
 * image bytes, never makes network requests, and never presents similarity as a
 * calibrated probability or cryptographic proof of origin.
 */

import { MAX_PIXELS, MAX_SIDE } from "../../shared/imageInfo";

export type PerceptualHashes = {
  /** 16-character lowercase hex string from 32×32 -> 8×8 low-frequency 2D DCT (excluding DC). */
  pHash: string;
  /** 16-character lowercase hex string from 9×8 horizontal luminance gradients. */
  dHash: string;
};

export type PerceptualSimilarityBand = "near-identical" | "similar" | "partial" | "different";

export type PerceptualSimilarityClassification = {
  band: PerceptualSimilarityBand;
  label: string;
  detail: string;
};

const PHASH_SIZE = 32;
const PHASH_PIXELS = PHASH_SIZE * PHASH_SIZE;
const DHASH_WIDTH = 9;
const DHASH_HEIGHT = 8;
const DHASH_PIXELS = DHASH_WIDTH * DHASH_HEIGHT;
const DCT_LOW_FREQ = 8;
const DCT_MAX_FREQ = 9; // 0..8 so symmetric AC (8, 8) replaces DC (0, 0) for full 64-bit AC entropy
const FLOAT_EPSILON = 1e-9;

const NIBBLE_POPCOUNT = new Uint8Array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]);

// Precomputed 1D DCT-II cosine table for N = 32, k = 0..8.
const COS_TABLE_32: readonly Float64Array[] = (() => {
  const table: Float64Array[] = [];
  for (let k = 0; k < DCT_MAX_FREQ; k += 1) {
    const row = new Float64Array(PHASH_SIZE);
    const scale = k === 0 ? 1 / Math.SQRT2 : 1;
    for (let n = 0; n < PHASH_SIZE; n += 1) {
      row[n] = scale * Math.cos(((2 * n + 1) * k * Math.PI) / (2 * PHASH_SIZE));
    }
    table.push(row);
  }
  return table;
})();

function bitsToHex64(bits: Uint8Array): string {
  let hex = "";
  for (let i = 0; i < 64; i += 4) {
    const nibble =
      ((bits[i]! & 1) << 3) |
      ((bits[i + 1]! & 1) << 2) |
      ((bits[i + 2]! & 1) << 1) |
      (bits[i + 3]! & 1);
    hex += nibble.toString(16);
  }
  return hex;
}

function snapNoise(value: number): number {
  return Math.abs(value) < FLOAT_EPSILON ? 0 : value;
}

/**
 * Computes a 64-bit perceptual hash (pHash) from a 32×32 grayscale luminance buffer.
 *
 * Uses separable 2D DCT-II over the 32×32 grid and extracts 64 low-frequency AC
 * coefficients from the 8×8 low-frequency block while excluding the (0, 0) DC term
 * (substituting symmetric AC (8, 8) so brightness offsets and contrast scaling do
 * not perturb the hash and all 64 bits carry structural AC information).
 */
export function computePHash64(luma32x32: ArrayLike<number>): string {
  if (luma32x32.length < PHASH_PIXELS) {
    throw new RangeError(
      `computePHash64 requires at least ${PHASH_PIXELS} luminance samples (32×32), got ${luma32x32.length}`,
    );
  }

  // Stage 1: 1D DCT along each row for u = 0..8
  const rowDct = new Float64Array(PHASH_SIZE * DCT_MAX_FREQ);
  for (let y = 0; y < PHASH_SIZE; y += 1) {
    const rowOffset = y * PHASH_SIZE;
    const dstOffset = y * DCT_MAX_FREQ;
    for (let u = 0; u < DCT_MAX_FREQ; u += 1) {
      const cosU = COS_TABLE_32[u]!;
      let sum = 0;
      for (let x = 0; x < PHASH_SIZE; x += 1) {
        const raw = luma32x32[rowOffset + x]!;
        const sample = Number.isFinite(raw) ? raw : 0;
        sum += sample * cosU[x]!;
      }
      rowDct[dstOffset + u] = sum;
    }
  }

  // Stage 2: 1D DCT along each column for the 64 low-frequency AC coordinates
  const ac = new Float64Array(64);
  let idx = 0;
  for (let v = 0; v < DCT_LOW_FREQ; v += 1) {
    for (let u = 0; u < DCT_LOW_FREQ; u += 1) {
      // Exclude DC (0, 0) and substitute symmetric AC (8, 8)
      const fv = u === 0 && v === 0 ? 8 : v;
      const fu = u === 0 && v === 0 ? 8 : u;
      const cosV = COS_TABLE_32[fv]!;
      let sum = 0;
      for (let y = 0; y < PHASH_SIZE; y += 1) {
        sum += rowDct[y * DCT_MAX_FREQ + fu]! * cosV[y]!;
      }
      ac[idx++] = snapNoise(sum);
    }
  }

  let acSum = 0;
  for (let i = 0; i < 64; i += 1) {
    acSum += ac[i]!;
  }
  const mean = acSum / 64;

  const bits = new Uint8Array(64);
  for (let i = 0; i < 64; i += 1) {
    bits[i] = ac[i]! > mean + FLOAT_EPSILON ? 1 : 0;
  }

  return bitsToHex64(bits);
}

/**
 * Computes a 64-bit horizontal difference hash (dHash) from a 9×8 grayscale luminance buffer.
 */
export function computeDHash64(luma9x8: ArrayLike<number>): string {
  if (luma9x8.length < DHASH_PIXELS) {
    throw new RangeError(
      `computeDHash64 requires at least ${DHASH_PIXELS} luminance samples (9×8), got ${luma9x8.length}`,
    );
  }

  const bits = new Uint8Array(64);
  let bitIndex = 0;
  for (let y = 0; y < DHASH_HEIGHT; y += 1) {
    const rowOffset = y * DHASH_WIDTH;
    for (let x = 0; x < 8; x += 1) {
      const leftRaw = luma9x8[rowOffset + x]!;
      const rightRaw = luma9x8[rowOffset + x + 1]!;
      const left = Number.isFinite(leftRaw) ? leftRaw : 0;
      const right = Number.isFinite(rightRaw) ? rightRaw : 0;
      bits[bitIndex++] = left > right + FLOAT_EPSILON ? 1 : 0;
    }
  }

  return bitsToHex64(bits);
}

/**
 * Computes the exact bitwise Hamming distance between two equal-length hex hash strings.
 */
export function hammingDistanceHex(hexA: string, hexB: string): number {
  const a = hexA.trim().toLowerCase();
  const b = hexB.trim().toLowerCase();
  if (a.length === 0 || a.length !== b.length) {
    throw new RangeError(
      `hammingDistanceHex requires non-empty equal-length hex strings (got ${a.length} and ${b.length})`,
    );
  }
  if (!/^[0-9a-f]+$/.test(a) || !/^[0-9a-f]+$/.test(b)) {
    throw new RangeError("hammingDistanceHex requires valid hexadecimal strings");
  }

  let distance = 0;
  for (let i = 0; i < a.length; i += 1) {
    const na = Number.parseInt(a[i]!, 16);
    const nb = Number.parseInt(b[i]!, 16);
    distance += NIBBLE_POPCOUNT[na ^ nb]!;
  }
  return distance;
}

function clampDistance(value: number): number {
  if (!Number.isFinite(value)) return 64;
  return Math.min(64, Math.max(0, value));
}

/**
 * Classifies perceptual hash bit distance into a plain-English heuristic band.
 * Always framed as a visual heuristic clue — never a calibrated probability or proof.
 */
export function classifyPerceptualSimilarity(
  pHashDist: number,
  dHashDist?: number | null,
): PerceptualSimilarityClassification {
  const p = clampDistance(pHashDist);
  const hasD = typeof dHashDist === "number" && Number.isFinite(dHashDist);
  const d = hasD ? clampDistance(dHashDist) : p;
  const combined = hasD ? p * 0.65 + d * 0.35 : p;

  if (combined <= 5 && p <= 6) {
    return {
      band: "near-identical",
      label: "Visually near-identical (heuristic clue)",
      detail:
        "Perceptual hashes are very close — typical of the same image after resizing, format conversion, or re-saving. This is a heuristic visual clue, not cryptographic proof; crops, rotations, or flips can still make matching scenes look different.",
    };
  }

  if (combined <= 12 && p <= 14) {
    return {
      band: "similar",
      label: "Visually similar (heuristic clue)",
      detail:
        "Perceptual hashes share strong low-frequency structure — consistent with re-encoding, colour adjustments, or light edits to the same scene. Heuristic visual clue only (not a probability); crops or rotations weaken similarity.",
    };
  }

  if (combined <= 20 && p <= 22) {
    return {
      band: "partial",
      label: "Partial visual overlap (heuristic clue)",
      detail:
        "Perceptual hashes share some broad layout structure, which can happen after heavier edits, mild cropping, or unrelated scenes with similar lighting. Heuristic visual clue only — crops, rotations, and aspect changes strongly weaken similarity.",
    };
  }

  return {
    band: "different",
    label: "Visually different (heuristic clue)",
    detail:
      "Perceptual hashes differ substantially. Heuristic visual clue only — heavy crops, rotations, mirroring, or framing changes can make two copies of the same photo appear different.",
  };
}

/**
 * Converts an RGBA buffer into BT.601 grayscale luminance (compositing alpha over white).
 */
export function rgbaToLuma(rgba: ArrayLike<number>, width: number, height: number): Float32Array {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`Invalid RGBA dimensions: ${width}×${height}`);
  }
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new RangeError(
      `Invalid RGBA buffer length: expected at least ${pixelCount * 4}, got ${rgba.length}`,
    );
  }

  const luma = new Float32Array(pixelCount);
  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const a = (rgba[p + 3]! ?? 255) / 255;
    const invA = 1 - a;
    const r = rgba[p]! * a + 255 * invA;
    const g = rgba[p + 1]! * a + 255 * invA;
    const b = rgba[p + 2]! * a + 255 * invA;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  return luma;
}

function resampleLumaBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  if (srcW === dstW && srcH === dstH) {
    return src;
  }
  const out = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y += 1) {
    const sy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const wy0 = 1 - fy;

    for (let x = 0; x < dstW; x += 1) {
      const sx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const wx0 = 1 - fx;

      const v00 = src[y0 * srcW + x0]!;
      const v10 = src[y0 * srcW + x1]!;
      const v01 = src[y1 * srcW + x0]!;
      const v11 = src[y1 * srcW + x1]!;
      out[y * dstW + x] = v00 * wx0 * wy0 + v10 * fx * wy0 + v01 * wx0 * fy + v11 * fx * fy;
    }
  }
  return out;
}

/**
 * Pure raster helper computing both 64-bit pHash and dHash from an RGBA pixel buffer.
 * Never mutates the input buffer.
 */
export function computePerceptualHashesFromRgba(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
): PerceptualHashes {
  const fullLuma = rgbaToLuma(rgba, width, height);
  const luma32 = resampleLumaBilinear(fullLuma, width, height, PHASH_SIZE, PHASH_SIZE);
  const luma9x8 = resampleLumaBilinear(fullLuma, width, height, DHASH_WIDTH, DHASH_HEIGHT);
  return {
    pHash: computePHash64(luma32),
    dHash: computeDHash64(luma9x8),
  };
}

function isSafeLocalUrl(url: string): boolean {
  return (
    url.startsWith("blob:") ||
    url.startsWith("data:image/") ||
    (url.startsWith("/") && !url.startsWith("//"))
  );
}

function isSafeDimensions(width: number, height: number): boolean {
  return (
    Number.isFinite(width) &&
    Number.isFinite(height) &&
    width > 0 &&
    height > 0 &&
    width <= MAX_SIDE &&
    height <= MAX_SIDE &&
    width * height <= MAX_PIXELS
  );
}

function drawDrawableToLuma(
  drawable: CanvasImageSource,
  dstWidth: number,
  dstHeight: number,
): Float32Array | null {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(dstWidth, dstHeight);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, dstWidth, dstHeight);
    ctx.imageSmoothingEnabled = true;
    if ("imageSmoothingQuality" in ctx) {
      ctx.imageSmoothingQuality = "high";
    }
    ctx.drawImage(drawable, 0, 0, dstWidth, dstHeight);
    const data = ctx.getImageData(0, 0, dstWidth, dstHeight).data;
    return rgbaToLuma(data, dstWidth, dstHeight);
  }

  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = dstWidth;
    canvas.height = dstHeight;
    try {
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return null;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, dstWidth, dstHeight);
      ctx.imageSmoothingEnabled = true;
      if ("imageSmoothingQuality" in ctx) {
        ctx.imageSmoothingQuality = "high";
      }
      ctx.drawImage(drawable, 0, 0, dstWidth, dstHeight);
      const data = ctx.getImageData(0, 0, dstWidth, dstHeight).data;
      return rgbaToLuma(data, dstWidth, dstHeight);
    } finally {
      canvas.width = 0;
      canvas.height = 0;
    }
  }

  return null;
}

function computeHashesFromDrawable(
  drawable: CanvasImageSource,
  width: number,
  height: number,
): PerceptualHashes | null {
  if (!isSafeDimensions(width, height)) return null;
  const luma32 = drawDrawableToLuma(drawable, PHASH_SIZE, PHASH_SIZE);
  const luma9x8 = drawDrawableToLuma(drawable, DHASH_WIDTH, DHASH_HEIGHT);
  if (!luma32 || !luma9x8) return null;
  return {
    pHash: computePHash64(luma32),
    dHash: computeDHash64(luma9x8),
  };
}

function loadLocalImage(url: string, signal?: AbortSignal): Promise<HTMLImageElement | null> {
  if (typeof Image === "undefined" || !isSafeLocalUrl(url) || signal?.aborted) {
    return Promise.resolve(null);
  }
  return new Promise<HTMLImageElement | null>((resolve) => {
    const img = new Image();
    let settled = false;

    const cleanup = () => {
      img.onload = null;
      img.onerror = null;
      signal?.removeEventListener("abort", onAbort);
    };

    const finish = (value: HTMLImageElement | null) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(value);
    };

    const onAbort = () => finish(null);
    signal?.addEventListener("abort", onAbort, { once: true });

    img.onload = () => {
      if (img.naturalWidth > 0 && img.naturalHeight > 0) finish(img);
      else finish(null);
    };
    img.onerror = () => finish(null);
    img.decoding = "async";
    img.src = url;
  });
}

/**
 * Lazily computes 64-bit pHash and dHash from a local image Blob using a bounded
 * derived canvas (32×32 and 9×8). Original Blob bytes are never mutated.
 */
export async function computePerceptualHashesFromBlob(
  blob: Blob,
  options: { signal?: AbortSignal } = {},
): Promise<PerceptualHashes | null> {
  if (!blob || blob.size === 0 || options.signal?.aborted) return null;

  if (typeof createImageBitmap === "function") {
    let bitmap: ImageBitmap | null = null;
    try {
      bitmap = await createImageBitmap(blob);
      if (options.signal?.aborted) return null;
      return computeHashesFromDrawable(bitmap, bitmap.width, bitmap.height);
    } catch {
      // Fall through to HTMLImageElement fallback.
    } finally {
      bitmap?.close();
    }
  }

  if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
    return null;
  }

  const tempUrl = URL.createObjectURL(blob);
  try {
    const img = await loadLocalImage(tempUrl, options.signal);
    if (!img || options.signal?.aborted) return null;
    return computeHashesFromDrawable(img, img.naturalWidth, img.naturalHeight);
  } catch {
    return null;
  } finally {
    URL.revokeObjectURL(tempUrl);
  }
}

/**
 * Lazily computes 64-bit pHash and dHash from a local `blob:` / `data:image/` preview URL
 * via a bounded derived canvas. Never fetches remote URLs.
 */
export async function computePerceptualHashesFromUrl(
  localUrl: string,
  options: { signal?: AbortSignal } = {},
): Promise<PerceptualHashes | null> {
  if (!localUrl || !isSafeLocalUrl(localUrl) || options.signal?.aborted) {
    return null;
  }
  try {
    const img = await loadLocalImage(localUrl, options.signal);
    if (!img || options.signal?.aborted) return null;
    return computeHashesFromDrawable(img, img.naturalWidth, img.naturalHeight);
  } catch {
    return null;
  }
}
