/**
 * Pure, deterministic Pro Forensic lenses:
 * 1. Copy-Move / Clone Region Detector (overlapping 16×16 descriptors + shift clustering)
 * 2. Level Sweep (luminance window stretch)
 * 3. JPEG Ghost Quality Sweep (multi-quality recompression difference & unevenness)
 *
 * Operates strictly on bounded derived copies — never mutates original image
 * bytes, never makes network requests, never uses `fetch(dataUrl)`, and never
 * emits NaN/Infinity.
 */

import { decodeBlobToBoundedRaster } from "./channelForensics";
import { computeAnalysisDimensions, type RasterBuffer } from "./pixelForensics";

export const CLONE_DETECT_MAX_EDGE = 640;
export const CLONE_BLOCK_SIZE = 16;
export const CLONE_MIN_SHIFT_DISTANCE = 24;

export const JPEG_GHOST_MAX_EDGE = 512;
export const DEFAULT_JPEG_GHOST_QUALITIES: readonly number[] = [45, 55, 65, 75, 85, 95];

export type CloneSensitivity = "low" | "medium" | "high";

export type CloneDetectOptions = {
  sensitivity?: CloneSensitivity;
  /** Optional longest-edge bound (default 640, clamped to [64, 640]). */
  maxEdge?: number;
};

export type CloneRegionBounds = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export type CloneCluster = {
  dx: number;
  dy: number;
  pairCount: number;
  sourceBounds: CloneRegionBounds;
  targetBounds: CloneRegionBounds;
};

export type CloneDetectionResult = {
  /** RGBA overlay marking source clusters in orange and matched copies in cyan. */
  raster: RasterBuffer;
  clusterCount: number;
  matchedBlockPairs: number;
  clusters: CloneCluster[];
  sensitivity: CloneSensitivity;
  analyzedWidth: number;
  analyzedHeight: number;
  summary: string;
};

export type JpegGhostFrame = {
  quality: number;
  diffRaster: RasterBuffer;
  meanDiff: number;
  regionalVariance: number;
};

export type JpegGhostDecodeFn = (
  blob: Blob,
  maxEdge: number,
  signal?: AbortSignal,
) => Promise<RasterBuffer>;

export type JpegGhostReencodeFn = (
  raster: RasterBuffer,
  quality: number,
  signal?: AbortSignal,
) => Promise<RasterBuffer>;

export type JpegGhostSweepOptions = {
  qualities?: readonly number[];
  signal?: AbortSignal;
  /** Optional longest-edge bound (default 512, clamped to [64, 512]). */
  maxEdge?: number;
  /** Optional override used in tests for deterministic decoding without DOM Canvas. */
  decodeBaseRaster?: JpegGhostDecodeFn;
  /** Optional override used in tests for deterministic JPEG re-encoding without DOM Canvas. */
  reencodeAndDecode?: JpegGhostReencodeFn;
};

export type JpegGhostSweepResult = {
  isJpeg: boolean;
  width: number;
  height: number;
  frames: JpegGhostFrame[];
  mostUnevenQuality: number | null;
  summary: string;
};

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function clampByte(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.round(value);
}

function roundMetric(value: number, decimals = 4): number {
  if (!Number.isFinite(value)) return 0;
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function isValidRaster(raster: RasterBuffer | null | undefined): raster is RasterBuffer {
  return (
    raster !== null &&
    raster !== undefined &&
    Number.isInteger(raster.width) &&
    Number.isInteger(raster.height) &&
    raster.width > 0 &&
    raster.height > 0 &&
    raster.data.length >= raster.width * raster.height * 4
  );
}

function makeEmptyRaster(width = 1, height = 1): RasterBuffer {
  const safeW = Number.isInteger(width) && width > 0 ? width : 1;
  const safeH = Number.isInteger(height) && height > 0 ? height : 1;
  const data = new Uint8ClampedArray(safeW * safeH * 4);
  for (let i = 3; i < data.length; i += 4) {
    data[i] = 255;
  }
  return { width: safeW, height: safeH, data };
}

function makeAbortError(message = "Pro forensic analysis was cancelled."): Error {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

/**
 * Pure deterministic bilinear downsampler for bounding derived rasters
 * without mutating the source buffer or requiring DOM canvas APIs.
 */
function downsampleRaster(
  raster: RasterBuffer,
  targetWidth: number,
  targetHeight: number,
): RasterBuffer {
  if (raster.width === targetWidth && raster.height === targetHeight) {
    return raster;
  }
  const srcW = raster.width;
  const srcH = raster.height;
  const src = raster.data;
  const out = new Uint8ClampedArray(targetWidth * targetHeight * 4);
  const scaleX = srcW / targetWidth;
  const scaleY = srcH / targetHeight;

  for (let y = 0; y < targetHeight; y += 1) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(fy), 0, srcH - 1);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = clamp(fy - y0, 0, 1);
    const wy0 = 1 - wy;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const outRow = y * targetWidth;

    for (let x = 0; x < targetWidth; x += 1) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(fx), 0, srcW - 1);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = clamp(fx - x0, 0, 1);
      const wx0 = 1 - wx;

      const w00 = wx0 * wy0;
      const w10 = wx * wy0;
      const w01 = wx0 * wy;
      const w11 = wx * wy;

      const p00 = (row0 + x0) * 4;
      const p10 = (row0 + x1) * 4;
      const p01 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;
      const dst = (outRow + x) * 4;

      out[dst] = clampByte(
        (src[p00] ?? 0) * w00 +
          (src[p10] ?? 0) * w10 +
          (src[p01] ?? 0) * w01 +
          (src[p11] ?? 0) * w11,
      );
      out[dst + 1] = clampByte(
        (src[p00 + 1] ?? 0) * w00 +
          (src[p10 + 1] ?? 0) * w10 +
          (src[p01 + 1] ?? 0) * w01 +
          (src[p11 + 1] ?? 0) * w11,
      );
      out[dst + 2] = clampByte(
        (src[p00 + 2] ?? 0) * w00 +
          (src[p10 + 2] ?? 0) * w10 +
          (src[p01 + 2] ?? 0) * w01 +
          (src[p11 + 2] ?? 0) * w11,
      );
      out[dst + 3] = 255;
    }
  }

  return { width: targetWidth, height: targetHeight, data: out };
}

/* ==========================================================================
   1. Level Sweep (Luminance Window Stretch)
   ========================================================================== */

/**
 * Stretches luminance values in `[position - width/2, position + width/2]`
 * linearly across `[0, 255]`, clamping values below the window to 0 and above
 * to 255. Reveals subtle compositing halos, matte cutouts, banding, and tonal seams.
 */
export function renderLevelSweep(
  raster: RasterBuffer,
  position: number,
  width: number,
): RasterBuffer {
  if (!isValidRaster(raster)) {
    return makeEmptyRaster(1, 1);
  }

  const safePosition = Number.isFinite(position) ? clamp(position, 0, 255) : 128;
  const safeWidth = Number.isFinite(width) ? clamp(width, 1, 255) : 64;
  const low = safePosition - safeWidth / 2;
  const high = safePosition + safeWidth / 2;
  const invSpan = 255 / safeWidth;

  const { width: imgW, height: imgH, data } = raster;
  const totalPixels = imgW * imgH;
  const out = new Uint8ClampedArray(totalPixels * 4);

  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const r = data[p] ?? 0;
    const g = data[p + 1] ?? 0;
    const b = data[p + 2] ?? 0;
    const luma = r === g && g === b ? r : (299 * r + 587 * g + 114 * b) / 1000;

    let mapped = 0;
    if (luma <= low) {
      mapped = 0;
    } else if (luma >= high) {
      mapped = 255;
    } else {
      mapped = clampByte((luma - low) * invSpan);
    }

    out[p] = mapped;
    out[p + 1] = mapped;
    out[p + 2] = mapped;
    out[p + 3] = 255;
  }

  return { width: imgW, height: imgH, data: out };
}

/* ==========================================================================
   2. Copy-Move / Clone Region Detector
   ========================================================================== */

type CloneThresholds = {
  minBlockStd: number;
  minCellRange: number;
  maxRgbSumDiff: number;
  maxPatternMad: number;
  maxRelativeMad: number;
  minPatternCorrelation: number;
  maxSingleCellDiff: number;
  minClusterPairsStride4: number;
  minClusterPairsStride2: number;
};

const CLONE_THRESHOLDS: Record<CloneSensitivity, CloneThresholds> = {
  low: {
    minBlockStd: 9.0,
    minCellRange: 12.0,
    maxRgbSumDiff: 12.0,
    maxPatternMad: 5.0,
    maxRelativeMad: 0.28,
    minPatternCorrelation: 0.93,
    maxSingleCellDiff: 16.0,
    minClusterPairsStride4: 16,
    minClusterPairsStride2: 45,
  },
  medium: {
    minBlockStd: 7.0,
    minCellRange: 9.0,
    maxRgbSumDiff: 20.0,
    maxPatternMad: 8.0,
    maxRelativeMad: 0.42,
    minPatternCorrelation: 0.87,
    maxSingleCellDiff: 24.0,
    minClusterPairsStride4: 9,
    minClusterPairsStride2: 24,
  },
  high: {
    minBlockStd: 5.0,
    minCellRange: 6.5,
    maxRgbSumDiff: 30.0,
    maxPatternMad: 12.0,
    maxRelativeMad: 0.58,
    minPatternCorrelation: 0.78,
    maxSingleCellDiff: 34.0,
    minClusterPairsStride4: 5,
    minClusterPairsStride2: 14,
  },
};

const CLONE_SORT_WINDOW = 14;
const CLONE_MAX_CANDIDATE_PAIRS = 45_000;
const CLONE_MAX_CLUSTERS = 12;
const PACK_IDX_MULT = 65536;

function boxSum(
  integral: Float64Array,
  strideW: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): number {
  const top = y0 * strideW;
  const bot = y1 * strideW;
  return (
    (integral[bot + x1] ?? 0) -
    (integral[top + x1] ?? 0) -
    (integral[bot + x0] ?? 0) +
    (integral[top + x0] ?? 0)
  );
}

function quantizeBits(value: number, minVal: number, step: number, maxBin: number): number {
  const b = Math.floor((value - minVal) / step);
  if (b <= 0) return 0;
  if (b >= maxBin) return maxBin;
  return b;
}

function makeDimmedGrayOverlay(raster: RasterBuffer): Uint8ClampedArray {
  const total = raster.width * raster.height;
  const out = new Uint8ClampedArray(total * 4);
  const src = raster.data;
  for (let i = 0; i < total; i += 1) {
    const p = i * 4;
    const luma = 0.299 * (src[p] ?? 0) + 0.587 * (src[p + 1] ?? 0) + 0.114 * (src[p + 2] ?? 0);
    const v = clampByte(luma * 0.42);
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  return out;
}

function drawConnectorLine(
  out: Uint8ClampedArray,
  width: number,
  height: number,
  sourceMask: Uint8Array,
  targetMask: Uint8Array,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): void {
  let cx = clamp(Math.round(x0), 0, width - 1);
  let cy = clamp(Math.round(y0), 0, height - 1);
  const tx = clamp(Math.round(x1), 0, width - 1);
  const ty = clamp(Math.round(y1), 0, height - 1);

  const dx = Math.abs(tx - cx);
  const dy = Math.abs(ty - cy);
  const sx = cx < tx ? 1 : -1;
  const sy = cy < ty ? 1 : -1;
  let err = dx - dy;

  for (let step = 0; step <= dx + dy + 1; step += 1) {
    const idx = cy * width + cx;
    // Draw only across unmasked pixels so source (orange) and pasted (cyan) pixels remain intact.
    if (sourceMask[idx] === 0 && targetMask[idx] === 0) {
      const p = idx * 4;
      out[p] = clampByte((out[p] ?? 0) * 0.45 + 255 * 0.55);
      out[p + 1] = clampByte((out[p + 1] ?? 0) * 0.45 + 236 * 0.55);
      out[p + 2] = clampByte((out[p + 2] ?? 0) * 0.45 + 179 * 0.55);
      out[p + 3] = 255;
    }
    if (cx === tx && cy === ty) break;
    const e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      cx += sx;
    }
    if (e2 < dx) {
      err += dx;
      cy += sy;
    }
  }
}

/**
 * Deterministic block-matching Copy-Move / Clone region detector.
 *
 * Extracts overlapping 16×16 descriptors (mean RGB + 4×4 coarse luma pattern),
 * skips flat low-variance blocks (sky, walls), matches similar blocks separated
 * by at least 24px via multi-pass packed lexicographical sorting, clusters
 * repeated parallel shift vectors `(dx, dy)` with spatial coherence filtering,
 * and renders an RGBA overlay highlighting source clusters in orange and
 * matched copies in cyan.
 */
export function detectCloneRegions(
  raster: RasterBuffer,
  options: CloneDetectOptions = {},
): CloneDetectionResult {
  const sensitivity: CloneSensitivity = options.sensitivity ?? "medium";
  if (!isValidRaster(raster)) {
    return {
      raster: makeEmptyRaster(1, 1),
      clusterCount: 0,
      matchedBlockPairs: 0,
      clusters: [],
      sensitivity,
      analyzedWidth: 1,
      analyzedHeight: 1,
      summary: "Clone detection requires a valid decoded image.",
    };
  }

  const maxEdge = clamp(
    Math.round(options.maxEdge ?? CLONE_DETECT_MAX_EDGE),
    64,
    CLONE_DETECT_MAX_EDGE,
  );
  const dims = computeAnalysisDimensions(raster.width, raster.height, maxEdge);
  const work = dims.scaled ? downsampleRaster(raster, dims.width, dims.height) : raster;
  const { width, height, data } = work;

  if (width < 48 || height < 48) {
    return {
      raster: { width, height, data: makeDimmedGrayOverlay(work) },
      clusterCount: 0,
      matchedBlockPairs: 0,
      clusters: [],
      sensitivity,
      analyzedWidth: width,
      analyzedHeight: height,
      summary: "Image is too small (< 48 px) for block-level copy-move comparison.",
    };
  }

  const cfg = CLONE_THRESHOLDS[sensitivity];
  const stride = width * height <= 90_000 ? 2 : 4;
  const minClusterPairs = stride === 2 ? cfg.minClusterPairsStride2 : cfg.minClusterPairsStride4;
  const minBlockVar = cfg.minBlockStd * cfg.minBlockStd;
  const minDistSq = CLONE_MIN_SHIFT_DISTANCE * CLONE_MIN_SHIFT_DISTANCE;

  // Build summed-area tables (integral images) for O(1) 16x16 & 4x4 block descriptors.
  const intW = width + 1;
  const intSize = intW * (height + 1);
  const intR = new Float64Array(intSize);
  const intG = new Float64Array(intSize);
  const intB = new Float64Array(intSize);
  const intY = new Float64Array(intSize);
  const intY2 = new Float64Array(intSize);

  for (let y = 0; y < height; y += 1) {
    const srcRow = y * width;
    const prevIntRow = y * intW;
    const curIntRow = (y + 1) * intW;
    let rowR = 0;
    let rowG = 0;
    let rowB = 0;
    let rowY = 0;
    let rowY2 = 0;

    for (let x = 0; x < width; x += 1) {
      const p = (srcRow + x) * 4;
      const r = data[p] ?? 0;
      const g = data[p + 1] ?? 0;
      const b = data[p + 2] ?? 0;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;

      rowR += r;
      rowG += g;
      rowB += b;
      rowY += luma;
      rowY2 += luma * luma;

      const idx = curIntRow + x + 1;
      const above = prevIntRow + x + 1;
      intR[idx] = (intR[above] ?? 0) + rowR;
      intG[idx] = (intG[above] ?? 0) + rowG;
      intB[idx] = (intB[above] ?? 0) + rowB;
      intY[idx] = (intY[above] ?? 0) + rowY;
      intY2[idx] = (intY2[above] ?? 0) + rowY2;
    }
  }

  const maxCols = Math.floor((width - CLONE_BLOCK_SIZE) / stride) + 1;
  const maxRows = Math.floor((height - CLONE_BLOCK_SIZE) / stride) + 1;
  const maxBlocks = Math.min(maxCols * maxRows, PACK_IDX_MULT - 1);

  const bxCoords = new Int16Array(maxBlocks);
  const byCoords = new Int16Array(maxBlocks);
  const meanR = new Float32Array(maxBlocks);
  const meanG = new Float32Array(maxBlocks);
  const meanB = new Float32Array(maxBlocks);
  const meanY = new Float32Array(maxBlocks);
  const cellNorm = new Float32Array(maxBlocks);
  const hxFeat = new Float32Array(maxBlocks);
  const vyFeat = new Float32Array(maxBlocks);
  const diagFeat = new Float32Array(maxBlocks);
  const rgFeat = new Float32Array(maxBlocks);
  const bgFeat = new Float32Array(maxBlocks);
  const cells = new Float32Array(maxBlocks * 16);

  const invBlockArea = 1 / (CLONE_BLOCK_SIZE * CLONE_BLOCK_SIZE);
  const invCellArea = 1 / 16;

  let blockCount = 0;
  for (let y = 0; y <= height - CLONE_BLOCK_SIZE && blockCount < maxBlocks; y += stride) {
    for (let x = 0; x <= width - CLONE_BLOCK_SIZE && blockCount < maxBlocks; x += stride) {
      const sumY = boxSum(intY, intW, x, y, x + 16, y + 16);
      const mY = sumY * invBlockArea;
      const sumY2 = boxSum(intY2, intW, x, y, x + 16, y + 16);
      const varY = sumY2 * invBlockArea - mY * mY;
      if (varY < minBlockVar) continue;

      const cellOff = blockCount * 16;
      let minCell = 255;
      let maxCell = 0;
      let sumCellSq = 0;
      let qTL = 0;
      let qTR = 0;
      let qBL = 0;
      let qBR = 0;

      for (let cy = 0; cy < 4; cy += 1) {
        const py0 = y + cy * 4;
        const py1 = py0 + 4;
        for (let cx = 0; cx < 4; cx += 1) {
          const px0 = x + cx * 4;
          const cMean = boxSum(intY, intW, px0, py0, px0 + 4, py1) * invCellArea;
          cells[cellOff + cy * 4 + cx] = cMean;
          const dc = cMean - mY;
          sumCellSq += dc * dc;
          if (cMean < minCell) minCell = cMean;
          if (cMean > maxCell) maxCell = cMean;
          if (cy < 2) {
            if (cx < 2) qTL += cMean;
            else qTR += cMean;
          } else {
            if (cx < 2) qBL += cMean;
            else qBR += cMean;
          }
        }
      }

      if (maxCell - minCell < cfg.minCellRange) continue;
      const cNorm = Math.sqrt(sumCellSq);
      if (cNorm < 8) continue;

      const mR = boxSum(intR, intW, x, y, x + 16, y + 16) * invBlockArea;
      const mG = boxSum(intG, intW, x, y, x + 16, y + 16) * invBlockArea;
      const mB = boxSum(intB, intW, x, y, x + 16, y + 16) * invBlockArea;

      qTL *= 0.25;
      qTR *= 0.25;
      qBL *= 0.25;
      qBR *= 0.25;

      bxCoords[blockCount] = x;
      byCoords[blockCount] = y;
      meanR[blockCount] = mR;
      meanG[blockCount] = mG;
      meanB[blockCount] = mB;
      meanY[blockCount] = mY;
      cellNorm[blockCount] = cNorm;
      hxFeat[blockCount] = (qTR + qBR - (qTL + qBL)) * 0.5;
      vyFeat[blockCount] = (qBL + qBR - (qTL + qTR)) * 0.5;
      diagFeat[blockCount] = (qTL + qBR - (qTR + qBL)) * 0.5;
      rgFeat[blockCount] = mR - mG;
      bgFeat[blockCount] = mB - mG;
      blockCount += 1;
    }
  }

  if (blockCount < minClusterPairs * 2) {
    return {
      raster: { width, height, data: makeDimmedGrayOverlay(work) },
      clusterCount: 0,
      matchedBlockPairs: 0,
      clusters: [],
      sensitivity,
      analyzedWidth: width,
      analyzedHeight: height,
      summary: `No repeated copy-move block clusters found at ${sensitivity} sensitivity. Absence does not rule out rotated, scaled, or AI-inpainted edits.`,
    };
  }

  // Multi-pass packed numeric sort (3 complementary quantization grids) to catch exact
  // clones and boundary-straddling / mildly recompressed clones in O(N log N) time.
  const packed = new Float64Array(blockCount);
  const seenPairs = new Set<number>();
  const pairFirst: number[] = [];
  const pairSecond: number[] = [];

  for (let pass = 0; pass < 3 && pairFirst.length < CLONE_MAX_CANDIDATE_PAIRS; pass += 1) {
    for (let i = 0; i < blockCount; i += 1) {
      const dc = meanY[i] ?? 0;
      const hx = hxFeat[i] ?? 0;
      const vy = vyFeat[i] ?? 0;
      const dg = diagFeat[i] ?? 0;
      const rg = rgFeat[i] ?? 0;
      const bg = bgFeat[i] ?? 0;

      let key = 0;
      if (pass === 0) {
        // Primary fine 32-bit key (exact clones share identical key)
        const kDc = quantizeBits(dc, 0, 8, 31);
        const kHx = quantizeBits(hx, -256, 8, 63);
        const kVy = quantizeBits(vy, -256, 8, 63);
        const kRg = quantizeBits(rg, -256, 16, 31);
        const kBg = quantizeBits(bg, -256, 16, 31);
        const kDg = quantizeBits(dg, -256, 16, 31);
        key = kDc * 134_217_728 + kHx * 2_097_152 + kVy * 32_768 + kRg * 1024 + kBg * 32 + kDg;
      } else if (pass === 1) {
        // Half-bin shifted key so boundary-straddling similar blocks land adjacent
        const kDc = quantizeBits(dc + 4, 0, 8, 31);
        const kHx = quantizeBits(hx + 4, -256, 8, 63);
        const kVy = quantizeBits(vy + 4, -256, 8, 63);
        const kRg = quantizeBits(rg + 8, -256, 16, 31);
        const kBg = quantizeBits(bg + 8, -256, 16, 31);
        const kDg = quantizeBits(dg + 8, -256, 16, 31);
        key = kDc * 134_217_728 + kHx * 2_097_152 + kVy * 32_768 + kRg * 1024 + kBg * 32 + kDg;
      } else {
        // Gradient-first coarser key resilient to slight brightness or sub-stride shifts
        const kHx = quantizeBits(hx, -256, 16, 31);
        const kVy = quantizeBits(vy, -256, 16, 31);
        const kDc = quantizeBits(dc, 0, 16, 15);
        const kRg = quantizeBits(rg, -256, 20, 31);
        const kBg = quantizeBits(bg, -256, 20, 31);
        const kDg = quantizeBits(dg, -256, 20, 31);
        key = kHx * 134_217_728 + kVy * 4_194_304 + kDc * 262_144 + kRg * 8192 + kBg * 256 + kDg;
      }

      packed[i] = key * PACK_IDX_MULT + i;
    }

    packed.sort();

    for (let i = 0; i < blockCount && pairFirst.length < CLONE_MAX_CANDIDATE_PAIRS; i += 1) {
      const aVal = packed[i] ?? 0;
      const a = aVal - Math.floor(aVal / PACK_IDX_MULT) * PACK_IDX_MULT;
      const ax = bxCoords[a] ?? 0;
      const ay = byCoords[a] ?? 0;
      const aR = meanR[a] ?? 0;
      const aG = meanG[a] ?? 0;
      const aB = meanB[a] ?? 0;
      const aCellOff = a * 16;

      const limit = Math.min(blockCount, i + 1 + CLONE_SORT_WINDOW);
      for (let j = i + 1; j < limit; j += 1) {
        const bVal = packed[j] ?? 0;
        const b = bVal - Math.floor(bVal / PACK_IDX_MULT) * PACK_IDX_MULT;
        const bx = bxCoords[b] ?? 0;
        const by = byCoords[b] ?? 0;

        const ddx = bx - ax;
        const ddy = by - ay;
        if (ddx * ddx + ddy * ddy < minDistSq) continue;

        const rgbDiff =
          Math.abs(aR - (meanR[b] ?? 0)) +
          Math.abs(aG - (meanG[b] ?? 0)) +
          Math.abs(aB - (meanB[b] ?? 0));
        if (rgbDiff > cfg.maxRgbSumDiff) continue;

        const bCellOff = b * 16;
        const aMeanY = meanY[a] ?? 0;
        const bMeanY = meanY[b] ?? 0;
        let sumAbs = 0;
        let maxAbs = 0;
        let dot = 0;
        let failed = false;
        for (let c = 0; c < 16; c += 1) {
          const ca = cells[aCellOff + c] ?? 0;
          const cb = cells[bCellOff + c] ?? 0;
          const diff = Math.abs(ca - cb);
          if (diff > cfg.maxSingleCellDiff) {
            failed = true;
            break;
          }
          if (diff > maxAbs) maxAbs = diff;
          sumAbs += diff;
          dot += (ca - aMeanY) * (cb - bMeanY);
        }
        if (failed || sumAbs > cfg.maxPatternMad * 16 || maxAbs > cfg.maxSingleCellDiff) {
          continue;
        }

        const normA = cellNorm[a] ?? 1;
        const normB = cellNorm[b] ?? 1;
        const corr = dot / (normA * normB + 1e-6);
        if (corr < cfg.minPatternCorrelation) continue;

        const avgStd = (normA + normB) * 0.125; // norm / 4 is cell std dev; avg of both is (nA+nB)/8
        const relMad = sumAbs / 16 / Math.max(avgStd, 1);
        if (relMad > cfg.maxRelativeMad) continue;

        // Canonical spatial ordering so (A, B) and (B, A) map to the same shift vector (dx, dy)
        const aFirst = ax < bx || (ax === bx && ay < by);
        const first = aFirst ? a : b;
        const second = aFirst ? b : a;
        const pairKey = first * PACK_IDX_MULT + second;
        if (seenPairs.has(pairKey)) continue;
        seenPairs.add(pairKey);
        pairFirst.push(first);
        pairSecond.push(second);
        if (pairFirst.length >= CLONE_MAX_CANDIDATE_PAIRS) break;
      }
    }
  }

  // Group matched pairs by quantized shift vector (dx, dy)
  const shiftBinSize = stride;
  const shiftBins = new Map<number, number[]>();
  const shiftOffset = 1024;
  const shiftKeyStride = 2048;

  for (let i = 0; i < pairFirst.length; i += 1) {
    const a = pairFirst[i]!;
    const b = pairSecond[i]!;
    const dx = (bxCoords[b] ?? 0) - (bxCoords[a] ?? 0);
    const dy = (byCoords[b] ?? 0) - (byCoords[a] ?? 0);
    const qx = Math.round(dx / shiftBinSize);
    const qy = Math.round(dy / shiftBinSize);
    const binKey = (qx + shiftOffset) * shiftKeyStride + (qy + shiftOffset);
    let list = shiftBins.get(binKey);
    if (!list) {
      list = [];
      shiftBins.set(binKey, list);
    }
    list.push(i);
  }

  // Sort shift bins by descending pair count (deterministic tie-break by binKey)
  const sortedBins = Array.from(shiftBins.entries()).sort(
    (a, b) => b[1].length - a[1].length || a[0] - b[0],
  );

  const consumedBins = new Set<number>();
  const acceptedClusters: {
    cluster: CloneCluster;
    pairs: number[];
  }[] = [];

  for (const [binKey] of sortedBins) {
    if (consumedBins.has(binKey)) continue;
    if (acceptedClusters.length >= CLONE_MAX_CLUSTERS) break;

    const qx = Math.floor(binKey / shiftKeyStride) - shiftOffset;
    const qy = (binKey % shiftKeyStride) - shiftOffset;

    // Merge 3x3 neighboring shift bins to absorb 1-stride alignment jitter
    const mergedIndices: number[] = [];
    const candidateNeighborKeys: number[] = [];
    for (let ox = -1; ox <= 1; ox += 1) {
      for (let oy = -1; oy <= 1; oy += 1) {
        const nk = (qx + ox + shiftOffset) * shiftKeyStride + (qy + oy + shiftOffset);
        if (consumedBins.has(nk)) continue;
        const list = shiftBins.get(nk);
        if (list && list.length > 0) {
          candidateNeighborKeys.push(nk);
          for (let k = 0; k < list.length; k += 1) {
            mergedIndices.push(list[k]!);
          }
        }
      }
    }

    if (mergedIndices.length < minClusterPairs) continue;

    // Deduplicate by unique source grid cell and extract largest spatially connected patches (BFS)
    const gridStride = 1024;
    const cellToPair = new Map<number, number>();
    for (let k = 0; k < mergedIndices.length; k += 1) {
      const pairIdx = mergedIndices[k]!;
      const srcBlock = pairFirst[pairIdx]!;
      const gx = Math.floor((bxCoords[srcBlock] ?? 0) / stride);
      const gy = Math.floor((byCoords[srcBlock] ?? 0) / stride);
      const cellKey = gx * gridStride + gy;
      if (!cellToPair.has(cellKey)) {
        cellToPair.set(cellKey, pairIdx);
      }
    }
    if (cellToPair.size < minClusterPairs) continue;

    const visited = new Set<number>();
    const coherentPairs: number[] = [];
    for (const startKey of cellToPair.keys()) {
      if (visited.has(startKey)) continue;
      const queue: number[] = [startKey];
      visited.add(startKey);
      const component: number[] = [];

      for (let head = 0; head < queue.length; head += 1) {
        const curKey = queue[head]!;
        component.push(cellToPair.get(curKey)!);
        const gx = Math.floor(curKey / gridStride);
        const gy = curKey % gridStride;
        for (let oy = -1; oy <= 1; oy += 1) {
          for (let ox = -1; ox <= 1; ox += 1) {
            if (ox === 0 && oy === 0) continue;
            const nk = (gx + ox) * gridStride + (gy + oy);
            if (!visited.has(nk) && cellToPair.has(nk)) {
              visited.add(nk);
              queue.push(nk);
            }
          }
        }
      }

      if (component.length >= minClusterPairs) {
        for (let c = 0; c < component.length; c += 1) {
          coherentPairs.push(component[c]!);
        }
      }
    }

    if (coherentPairs.length < minClusterPairs) continue;

    for (const nk of candidateNeighborKeys) {
      consumedBins.add(nk);
    }

    let sumDx = 0;
    let sumDy = 0;
    let sMinX = width;
    let sMinY = height;
    let sMaxX = 0;
    let sMaxY = 0;
    let tMinX = width;
    let tMinY = height;
    let tMaxX = 0;
    let tMaxY = 0;

    for (let k = 0; k < coherentPairs.length; k += 1) {
      const pairIdx = coherentPairs[k]!;
      const a = pairFirst[pairIdx]!;
      const b = pairSecond[pairIdx]!;
      const ax = bxCoords[a] ?? 0;
      const ay = byCoords[a] ?? 0;
      const bx = bxCoords[b] ?? 0;
      const by = byCoords[b] ?? 0;

      sumDx += bx - ax;
      sumDy += by - ay;

      if (ax < sMinX) sMinX = ax;
      if (ay < sMinY) sMinY = ay;
      if (ax + CLONE_BLOCK_SIZE > sMaxX) sMaxX = ax + CLONE_BLOCK_SIZE;
      if (ay + CLONE_BLOCK_SIZE > sMaxY) sMaxY = ay + CLONE_BLOCK_SIZE;

      if (bx < tMinX) tMinX = bx;
      if (by < tMinY) tMinY = by;
      if (bx + CLONE_BLOCK_SIZE > tMaxX) tMaxX = bx + CLONE_BLOCK_SIZE;
      if (by + CLONE_BLOCK_SIZE > tMaxY) tMaxY = by + CLONE_BLOCK_SIZE;
    }

    acceptedClusters.push({
      cluster: {
        dx: Math.round(sumDx / coherentPairs.length),
        dy: Math.round(sumDy / coherentPairs.length),
        pairCount: coherentPairs.length,
        sourceBounds: {
          x: sMinX,
          y: sMinY,
          width: Math.max(CLONE_BLOCK_SIZE, sMaxX - sMinX),
          height: Math.max(CLONE_BLOCK_SIZE, sMaxY - sMinY),
        },
        targetBounds: {
          x: tMinX,
          y: tMinY,
          width: Math.max(CLONE_BLOCK_SIZE, tMaxX - tMinX),
          height: Math.max(CLONE_BLOCK_SIZE, tMaxY - tMinY),
        },
      },
      pairs: coherentPairs,
    });
  }

  // Render RGBA overlay: dimmed grayscale base + orange source clusters + cyan pasted clusters
  const out = makeDimmedGrayOverlay(work);
  const sourceMask = new Uint8Array(width * height);
  const targetMask = new Uint8Array(width * height);

  let totalMatchedPairs = 0;
  for (const entry of acceptedClusters) {
    totalMatchedPairs += entry.pairs.length;
    for (let k = 0; k < entry.pairs.length; k += 1) {
      const pairIdx = entry.pairs[k]!;
      const a = pairFirst[pairIdx]!;
      const b = pairSecond[pairIdx]!;
      const ax = bxCoords[a] ?? 0;
      const ay = byCoords[a] ?? 0;
      const bx = bxCoords[b] ?? 0;
      const by = byCoords[b] ?? 0;

      for (let dy = 0; dy < CLONE_BLOCK_SIZE; dy += 1) {
        const sRow = (ay + dy) * width + ax;
        const tRow = (by + dy) * width + bx;
        for (let dx = 0; dx < CLONE_BLOCK_SIZE; dx += 1) {
          sourceMask[sRow + dx] = 1;
          targetMask[tRow + dx] = 1;
        }
      }
    }
  }

  // Composite orange (source) and cyan (pasted copy) with crisp region edges
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      const isSrc = sourceMask[idx] === 1;
      const isTgt = targetMask[idx] === 1;
      if (!isSrc && !isTgt) continue;

      const isBorder =
        x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        (isSrc &&
          (sourceMask[idx - 1] === 0 ||
            sourceMask[idx + 1] === 0 ||
            sourceMask[idx - width] === 0 ||
            sourceMask[idx + width] === 0)) ||
        (isTgt &&
          (targetMask[idx - 1] === 0 ||
            targetMask[idx + 1] === 0 ||
            targetMask[idx - width] === 0 ||
            targetMask[idx + width] === 0));

      const p = idx * 4;
      const base = out[p] ?? 0;
      const alpha = isBorder ? 0.94 : 0.72;
      const inv = 1 - alpha;

      if (isSrc && isTgt) {
        // Overlap: bright gold
        out[p] = clampByte(base * inv + 255 * alpha);
        out[p + 1] = clampByte(base * inv + 220 * alpha);
        out[p + 2] = clampByte(base * inv + 92 * alpha);
      } else if (isSrc) {
        // Source cluster: vibrant orange (#FF8A1F)
        out[p] = clampByte(base * inv + 255 * alpha);
        out[p + 1] = clampByte(base * inv + 138 * alpha);
        out[p + 2] = clampByte(base * inv + 31 * alpha);
      } else {
        // Pasted/matched cluster: vibrant cyan (#00D4FF)
        out[p] = clampByte(base * inv);
        out[p + 1] = clampByte(base * inv + 212 * alpha);
        out[p + 2] = clampByte(base * inv + 255 * alpha);
      }
      out[p + 3] = 255;
    }
  }

  for (const entry of acceptedClusters) {
    const sb = entry.cluster.sourceBounds;
    const tb = entry.cluster.targetBounds;
    drawConnectorLine(
      out,
      width,
      height,
      sourceMask,
      targetMask,
      sb.x + sb.width / 2,
      sb.y + sb.height / 2,
      tb.x + tb.width / 2,
      tb.y + tb.height / 2,
    );
  }

  const clusters = acceptedClusters.map((entry) => entry.cluster);
  const clusterCount = clusters.length;
  const summary =
    clusterCount === 0
      ? `No repeated copy-move block clusters found at ${sensitivity} sensitivity. Absence does not rule out rotated, scaled, or AI-inpainted edits.`
      : `Found ${clusterCount} repeated ${clusterCount === 1 ? "cluster" : "clusters"} (${totalMatchedPairs} matched block pairs) — source regions shown in orange, matching regions in cyan. Check whether these are cloned edits or natural repeating textures.`;

  return {
    raster: { width, height, data: out },
    clusterCount,
    matchedBlockPairs: totalMatchedPairs,
    clusters,
    sensitivity,
    analyzedWidth: width,
    analyzedHeight: height,
    summary,
  };
}

/* ==========================================================================
   3. JPEG Ghost Quality Sweep
   ========================================================================== */

type ColorStop = readonly [number, number, number, number];

function buildGhostLut(stops: readonly ColorStop[]): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let s0 = stops[0]!;
    let s1 = stops[stops.length - 1]!;
    for (let k = 0; k < stops.length - 1; k += 1) {
      const a = stops[k]!;
      const b = stops[k + 1]!;
      if (t >= a[0] && t <= b[0]) {
        s0 = a;
        s1 = b;
        break;
      }
    }
    const span = s1[0] - s0[0];
    const u = span > 0 ? (t - s0[0]) / span : 0;
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * u);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u);
  }
  return lut;
}

/** Midnight indigo -> plum -> coral-orange -> glowing gold ramp for JPEG Ghost differences. */
const GHOST_LUT = buildGhostLut([
  [0.0, 9, 12, 34],
  [0.22, 43, 20, 87],
  [0.48, 138, 32, 107],
  [0.74, 230, 97, 46],
  [0.9, 252, 188, 62],
  [1.0, 255, 246, 168],
]);

/**
 * Checks raw container magic bytes (`FF D8 FF`) to identify a JPEG without
 * trusting filename extensions or browser-declared MIME strings.
 */
export function isJpegMagicBytes(bytes: Uint8Array): boolean {
  return bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
}

function histQuantile(hist: Uint32Array, total: number, q: number): number {
  if (total <= 0) return 0;
  const target = clamp(q, 0, 1) * (total - 1);
  let acc = 0;
  for (let i = 0; i < hist.length; i += 1) {
    acc += hist[i] ?? 0;
    if (acc > target) return i;
  }
  return hist.length - 1;
}

/**
 * Pure per-quality JPEG Ghost difference & spatial unevenness computation.
 *
 * `regionalVariance` measures normalized spatial variance across an 8×8 grid
 * (`Var(cellMean) / (meanDiff + 1)^2`), peaking at the quality level where a
 * spliced patch drops near a local minimum while surrounding areas stay brighter.
 */
export function computeJpegGhostFrame(
  original: RasterBuffer,
  recompressed: RasterBuffer,
  quality: number,
): JpegGhostFrame {
  const safeQuality = clamp(Math.round(quality), 1, 100);
  if (
    !isValidRaster(original) ||
    !isValidRaster(recompressed) ||
    original.width !== recompressed.width ||
    original.height !== recompressed.height
  ) {
    return {
      quality: safeQuality,
      diffRaster: makeEmptyRaster(1, 1),
      meanDiff: 0,
      regionalVariance: 0,
    };
  }

  const { width, height } = original;
  const orig = original.data;
  const comp = recompressed.data;
  const pixelCount = width * height;
  const diffs = new Float32Array(pixelCount);
  const hist = new Uint32Array(766); // dr + dg + db in [0..765]

  let totalSum = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const dr = Math.abs((orig[p] ?? 0) - (comp[p] ?? 0));
    const dg = Math.abs((orig[p + 1] ?? 0) - (comp[p + 1] ?? 0));
    const db = Math.abs((orig[p + 2] ?? 0) - (comp[p + 2] ?? 0));
    const sum3 = dr + dg + db;
    hist[sum3] = (hist[sum3] ?? 0) + 1;
    const avg = sum3 / 3;
    diffs[i] = avg;
    totalSum += avg;
  }

  const meanDiff = totalSum / pixelCount;
  const p02 = histQuantile(hist, pixelCount, 0.02) / 3;
  const p98 = histQuantile(hist, pixelCount, 0.98) / 3;

  // 8x8 macro-grid normalized spatial variance (peaks where one region forms a dark ghost hole)
  const gridCols = Math.min(8, width);
  const gridRows = Math.min(8, height);
  const cellMeans: number[] = [];

  for (let gy = 0; gy < gridRows; gy += 1) {
    const y0 = Math.floor((gy * height) / gridRows);
    const y1 = Math.floor(((gy + 1) * height) / gridRows);
    for (let gx = 0; gx < gridCols; gx += 1) {
      const x0 = Math.floor((gx * width) / gridCols);
      const x1 = Math.floor(((gx + 1) * width) / gridCols);
      let sum = 0;
      let count = 0;
      for (let y = y0; y < y1; y += 1) {
        const rowOff = y * width;
        for (let x = x0; x < x1; x += 1) {
          sum += diffs[rowOff + x] ?? 0;
          count += 1;
        }
      }
      if (count > 0) cellMeans.push(sum / count);
    }
  }

  let regionalVariance = 0;
  if (cellMeans.length > 1) {
    let meanOfCells = 0;
    for (let i = 0; i < cellMeans.length; i += 1) {
      meanOfCells += cellMeans[i] ?? 0;
    }
    meanOfCells /= cellMeans.length;

    let sqSum = 0;
    for (let i = 0; i < cellMeans.length; i += 1) {
      const delta = (cellMeans[i] ?? 0) - meanOfCells;
      sqSum += delta * delta;
    }
    const rawVar = sqSum / cellMeans.length;
    const normDenom = (meanDiff + 1) * (meanDiff + 1);
    regionalVariance = rawVar / normDenom;
  }

  // Render contrast-amplified heatmap highlighting low-difference ghost holes against bright regions
  const span = Math.max(p98 - p02, 4);
  const out = new Uint8ClampedArray(pixelCount * 4);
  for (let i = 0; i < pixelCount; i += 1) {
    const norm = clamp(((diffs[i] ?? 0) - p02) / span, 0, 1);
    const lutIdx = clampByte(norm * 255) * 3;
    const p = i * 4;
    out[p] = GHOST_LUT[lutIdx] ?? 0;
    out[p + 1] = GHOST_LUT[lutIdx + 1] ?? 0;
    out[p + 2] = GHOST_LUT[lutIdx + 2] ?? 0;
    out[p + 3] = 255;
  }

  return {
    quality: safeQuality,
    diffRaster: { width, height, data: out },
    meanDiff: roundMetric(meanDiff, 4),
    regionalVariance: roundMetric(regionalVariance, 4),
  };
}

/**
 * Picks the quality level with the strongest spatial unevenness (deterministic
 * tie-break favouring higher quality).
 */
export function selectMostUnevenGhostQuality(frames: readonly JpegGhostFrame[]): number | null {
  if (frames.length === 0) return null;
  let best = frames[0]!;
  for (let i = 1; i < frames.length; i += 1) {
    const cur = frames[i]!;
    if (
      cur.regionalVariance > best.regionalVariance ||
      (cur.regionalVariance === best.regionalVariance && cur.quality > best.quality)
    ) {
      best = cur;
    }
  }
  return best.quality;
}

async function encodeRasterAsJpegBlob(raster: RasterBuffer, quality: number): Promise<Blob> {
  const qNorm = clamp(quality / 100, 0.05, 1);
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = raster.width;
    canvas.height = raster.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("2D canvas rendering is unavailable in this browser.");
    }
    const imageData = ctx.createImageData(raster.width, raster.height);
    imageData.data.set(raster.data);
    ctx.putImageData(imageData, 0, 0);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject(new Error(`Could not re-encode JPEG ghost frame at Q${quality}.`));
        },
        "image/jpeg",
        qNorm,
      );
    });
  }

  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(raster.width, raster.height);
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("2D canvas rendering is unavailable in this environment.");
    }
    const imageData = ctx.createImageData(raster.width, raster.height);
    imageData.data.set(raster.data);
    ctx.putImageData(imageData, 0, 0);
    return canvas.convertToBlob({ type: "image/jpeg", quality: qNorm });
  }

  throw new Error("Canvas JPEG re-encoding is unavailable in this environment.");
}

async function defaultReencodeAndDecode(
  raster: RasterBuffer,
  quality: number,
  signal?: AbortSignal,
): Promise<RasterBuffer> {
  if (signal?.aborted) throw makeAbortError();
  const reencoded = await encodeRasterAsJpegBlob(raster, quality);
  if (signal?.aborted) throw makeAbortError();
  const maxEdge = Math.max(raster.width, raster.height);
  const decoded = await decodeBlobToBoundedRaster(reencoded, maxEdge, signal);
  if (decoded.width === raster.width && decoded.height === raster.height) {
    return decoded;
  }
  return downsampleRaster(decoded, raster.width, raster.height);
}

/**
 * Runs a multi-quality JPEG Ghost sweep (`[45, 55, 65, 75, 85, 95]` by default)
 * on a bounded derived copy (`<= 512px` longest edge) of a JPEG `Blob`.
 *
 * Non-JPEG files return cleanly with `isJpeg: false` and zero re-encoding work.
 * Original bytes are never mutated.
 */
export async function computeJpegGhostSweep(
  blob: Blob,
  options: JpegGhostSweepOptions = {},
): Promise<JpegGhostSweepResult> {
  const signal = options.signal;
  if (signal?.aborted) throw makeAbortError();

  const headerBuf = await blob.slice(0, 4).arrayBuffer();
  if (signal?.aborted) throw makeAbortError();

  const headerBytes = new Uint8Array(headerBuf);
  if (!isJpegMagicBytes(headerBytes)) {
    return {
      isJpeg: false,
      width: 0,
      height: 0,
      frames: [],
      mostUnevenQuality: null,
      summary: "JPEG Ghost sweep only applies to JPEG images — this file is not a JPEG.",
    };
  }

  const maxEdge = clamp(
    Math.round(options.maxEdge ?? JPEG_GHOST_MAX_EDGE),
    64,
    JPEG_GHOST_MAX_EDGE,
  );
  const decodeFn = options.decodeBaseRaster ?? decodeBlobToBoundedRaster;
  const reencodeFn = options.reencodeAndDecode ?? defaultReencodeAndDecode;

  const baseRaw = await decodeFn(blob, maxEdge, signal);
  if (signal?.aborted) throw makeAbortError();

  const dims = computeAnalysisDimensions(baseRaw.width, baseRaw.height, maxEdge);
  const baseRaster = dims.scaled ? downsampleRaster(baseRaw, dims.width, dims.height) : baseRaw;

  const rawQualities =
    options.qualities && options.qualities.length > 0
      ? options.qualities
      : DEFAULT_JPEG_GHOST_QUALITIES;
  const qualities = Array.from(
    new Set(
      rawQualities.filter((q) => Number.isFinite(q)).map((q) => clamp(Math.round(q), 10, 100)),
    ),
  ).sort((a, b) => a - b);

  const frames: JpegGhostFrame[] = [];
  for (const quality of qualities) {
    if (signal?.aborted) throw makeAbortError();
    const recompressed = await reencodeFn(baseRaster, quality, signal);
    if (signal?.aborted) throw makeAbortError();
    frames.push(computeJpegGhostFrame(baseRaster, recompressed, quality));
  }

  const mostUnevenQuality = selectMostUnevenGhostQuality(frames);
  const summary =
    mostUnevenQuality !== null
      ? `Swept ${frames.length} JPEG qualities (Q${qualities[0]}–Q${qualities[qualities.length - 1]}). Spatial unevenness peaks at Q${mostUnevenQuality} — inspect for darker patches that stand out from surrounding areas.`
      : "No JPEG Ghost frames could be computed for this image.";

  return {
    isJpeg: true,
    width: baseRaster.width,
    height: baseRaster.height,
    frames,
    mostUnevenQuality,
    summary,
  };
}
