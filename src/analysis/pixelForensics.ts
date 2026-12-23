/**
 * Pure, deterministic pixel & frequency forensic analyzers.
 *
 * Operates strictly on decoded RGBA pixel buffers — never mutates original
 * container bytes, never makes network requests, and never emits NaN/Infinity.
 */

export type PixelSignalIndicatorId =
  | "ela-splice"
  | "noise-inconsistency"
  | "fft-periodic"
  | "fft-rolloff"
  | "cfa-demosaic";

export type PixelSignalStatus = "elevated" | "typical" | "inconclusive";

export type PixelSignalIndicator = {
  id: PixelSignalIndicatorId;
  label: string;
  status: PixelSignalStatus;
  score: number;
  summary: string;
};

export type PixelForensicsMetrics = {
  width: number;
  height: number;
  ela: {
    meanDiff: number;
    p95Diff: number;
    regionVarianceRatio: number;
    hotspotFraction: number;
  };
  noise: {
    globalStd: number;
    gridMinStd: number;
    gridMaxStd: number;
    varianceRatio: number;
    chromaLumaRatio: number;
  };
  fft: {
    highFreqSlope: number;
    periodicSpikeRatio: number;
    midHighEnergyRatio: number;
  };
  cfa: {
    bayerScore: number;
    applicable: boolean;
  };
  indicators: PixelSignalIndicator[];
  overallAnomalyLevel: "none" | "mild" | "notable";
  durationMs: number;
  limitations: string[];
};

export type PixelForensicsResult = {
  metrics: PixelForensicsMetrics;
  maps: {
    elaUrl: string | null;
    noiseUrl: string | null;
    fftUrl: string | null;
  };
  dispose: () => void;
};

export type RasterBuffer = {
  width: number;
  height: number;
  data: Uint8ClampedArray;
};

export type PixelForensicsMapsRaw = {
  ela: RasterBuffer | null;
  noise: RasterBuffer;
  fft: RasterBuffer;
};

export type PixelForensicsOutput = {
  metrics: PixelForensicsMetrics;
  maps: PixelForensicsMapsRaw;
};

export type AnalyzePixelForensicsInput = {
  original: RasterBuffer;
  recompressed?: RasterBuffer | null;
  /** Optional unscaled 1:1 native-resolution crop for accurate Bayer CFA analysis when `original` was downscaled. */
  nativeCrop?: RasterBuffer | null;
  sourceWidth?: number;
  sourceHeight?: number;
  sourceMime?: string;
  sourceBytes?: number;
};

export const MAX_ANALYSIS_LONG_EDGE = 1024;
export const FFT_PATCH_SIZE = 256;
export const CFA_NATIVE_CROP_SIZE = 512;
export const ELA_JPEG_QUALITY = 0.9;

/** Truncated-RMS correction factor for |Z| <= Phi^-1(0.90) (lower 80% of N(0,1)). */
const TRUNCATED_RMS_80_FACTOR = 1.5115;

const ELA_DIFF_HIST_BINS = 766; // dr + dg + db in [0, 765]
const NOISE_HIST_BINS = 1024; // 0.125 grey-level resolution up to 128
const NOISE_HIST_SCALE = 8;

type ColorStop = readonly [number, number, number, number];

function buildColorLut(stops: readonly ColorStop[]): Uint8Array {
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

/** Perceptual inferno/magma ramp for Error Level Analysis heatmaps. */
const INFERNO_LUT = buildColorLut([
  [0.0, 0, 0, 4],
  [0.14, 27, 12, 65],
  [0.28, 74, 12, 107],
  [0.42, 120, 28, 109],
  [0.56, 165, 44, 96],
  [0.7, 207, 68, 70],
  [0.82, 237, 105, 37],
  [0.92, 251, 155, 6],
  [1.0, 252, 255, 164],
]);

/** Midnight-navy -> teal -> cyan -> amber -> coral ramp for Noise Residual maps. */
const NOISE_LUT = buildColorLut([
  [0.0, 8, 16, 30],
  [0.22, 18, 56, 84],
  [0.45, 29, 126, 146],
  [0.68, 86, 210, 218],
  [0.86, 252, 208, 92],
  [1.0, 255, 112, 74],
]);

/** Deep indigo -> cobalt -> cyan -> amber -> crisp white ramp for 2D FFT spectra. */
const FFT_LUT = buildColorLut([
  [0.0, 7, 8, 22],
  [0.22, 23, 30, 88],
  [0.45, 26, 98, 145],
  [0.68, 62, 188, 176],
  [0.86, 246, 186, 70],
  [1.0, 255, 252, 236],
]);

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function finite(value: number, fallback = 0): number {
  return Number.isFinite(value) ? value : fallback;
}

function roundMetric(value: number, decimals = 4): number {
  const safe = finite(value, 0);
  const factor = 10 ** decimals;
  return Math.round(safe * factor) / factor;
}

function quantileSorted(
  sorted: readonly number[] | Float32Array | Float64Array,
  q: number,
): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0]!;
  const pos = clamp(q, 0, 1) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

function histogramQuantile(hist: Uint32Array, total: number, q: number): number {
  if (total <= 0) return 0;
  const target = clamp(q, 0, 1) * (total - 1);
  let acc = 0;
  for (let i = 0; i < hist.length; i += 1) {
    acc += hist[i]!;
    if (acc > target) return i;
  }
  return hist.length - 1;
}

/**
 * Computes capped working dimensions while preserving aspect ratio.
 */
export function computeAnalysisDimensions(
  width: number,
  height: number,
  maxEdge = MAX_ANALYSIS_LONG_EDGE,
): { width: number; height: number; scaled: boolean } {
  const safeW = Math.max(1, Math.floor(finite(width, 1)));
  const safeH = Math.max(1, Math.floor(finite(height, 1)));
  const limit = Math.max(1, Math.floor(finite(maxEdge, MAX_ANALYSIS_LONG_EDGE)));
  const longest = Math.max(safeW, safeH);
  if (longest <= limit) {
    return { width: safeW, height: safeH, scaled: false };
  }
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(safeW * scale)),
    height: Math.max(1, Math.round(safeH * scale)),
    scaled: true,
  };
}

function isValidRaster(buffer: RasterBuffer | null | undefined): buffer is RasterBuffer {
  return (
    buffer !== null &&
    buffer !== undefined &&
    Number.isInteger(buffer.width) &&
    Number.isInteger(buffer.height) &&
    buffer.width > 0 &&
    buffer.height > 0 &&
    buffer.data.length >= buffer.width * buffer.height * 4
  );
}

/* ==========================================================================
   1. Error Level Analysis (ELA)
   ========================================================================== */

export type ElaAnalysisOutput = {
  metrics: PixelForensicsMetrics["ela"];
  indicator: PixelSignalIndicator;
  map: RasterBuffer | null;
  limitation: string | null;
};

export function computeElaAnalysis(
  original: RasterBuffer,
  recompressed: RasterBuffer | null | undefined,
): ElaAnalysisOutput {
  if (
    !isValidRaster(original) ||
    !isValidRaster(recompressed) ||
    original.width !== recompressed.width ||
    original.height !== recompressed.height
  ) {
    return {
      metrics: {
        meanDiff: 0,
        p95Diff: 0,
        regionVarianceRatio: 1,
        hotspotFraction: 0,
      },
      indicator: {
        id: "ela-splice",
        label: "Error Level Analysis (ELA)",
        status: "inconclusive",
        score: 0,
        summary: "JPEG recompression comparison was unavailable for this image.",
      },
      map: null,
      limitation: "Error Level Analysis map could not be generated in this browser context.",
    };
  }

  const { width, height } = original;
  const orig = original.data;
  const comp = recompressed.data;
  const pixelCount = width * height;
  const diffs = new Float32Array(pixelCount);
  const hist = new Uint32Array(ELA_DIFF_HIST_BINS);

  let totalSumDiff = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const dr = Math.abs(orig[p]! - comp[p]!);
    const dg = Math.abs(orig[p + 1]! - comp[p + 1]!);
    const db = Math.abs(orig[p + 2]! - comp[p + 2]!);
    const sumDiff = dr + dg + db;
    hist[sumDiff]! += 1;
    totalSumDiff += sumDiff;
    diffs[i] = sumDiff / 3;
  }

  const meanDiff = totalSumDiff / (3 * pixelCount);
  const p50Diff = histogramQuantile(hist, pixelCount, 0.5) / 3;
  const p75Diff = histogramQuantile(hist, pixelCount, 0.75) / 3;
  const p95Diff = histogramQuantile(hist, pixelCount, 0.95) / 3;
  const p99Diff = histogramQuantile(hist, pixelCount, 0.99) / 3;

  // 8x8 spatial macro-grid regional error analysis
  const gridCols = Math.min(8, width);
  const gridRows = Math.min(8, height);
  const regionMeans: number[] = [];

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
          sum += diffs[rowOff + x]!;
          count += 1;
        }
      }
      if (count > 0) {
        regionMeans.push(sum / count);
      }
    }
  }

  regionMeans.sort((a, b) => a - b);
  const medianRegion = quantileSorted(regionMeans, 0.5);
  const topCount = Math.min(2, regionMeans.length);
  let topSum = 0;
  for (let i = regionMeans.length - topCount; i < regionMeans.length; i += 1) {
    topSum += regionMeans[i]!;
  }
  const topMean = topCount > 0 ? topSum / topCount : 0;
  const regionVarianceRatio = topMean < 0.25 ? 1 : topMean / Math.max(medianRegion, 1.5);

  const hotspotThreshold = Math.max(10, p50Diff * 2.5 + 4, p75Diff * 2.0 + 3);
  let hotspotCount = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    if (diffs[i]! >= hotspotThreshold) {
      hotspotCount += 1;
    }
  }
  const hotspotFraction = hotspotCount / pixelCount;

  // Render high-contrast perceptual inferno heatmap
  const mapData = new Uint8ClampedArray(pixelCount * 4);
  const gain = clamp(255 / Math.max(p99Diff * 1.15, 16), 4, 22);
  for (let i = 0; i < pixelCount; i += 1) {
    const lutIdx = Math.min(255, Math.max(0, Math.round(diffs[i]! * gain))) * 3;
    const p = i * 4;
    mapData[p] = INFERNO_LUT[lutIdx]!;
    mapData[p + 1] = INFERNO_LUT[lutIdx + 1]!;
    mapData[p + 2] = INFERNO_LUT[lutIdx + 2]!;
    mapData[p + 3] = 255;
  }

  let status: PixelSignalStatus;
  let score = 0;
  let summary: string;

  if (width < 64 || height < 64) {
    status = "inconclusive";
    summary = "Image is too small (< 64 px) for reliable regional ELA comparison.";
  } else if (meanDiff < 0.15 && p95Diff < 0.5) {
    status = "inconclusive";
    summary = "Recompression delta is near zero across this image (very flat or uniform tones).";
  } else {
    const ratioScore = clamp((regionVarianceRatio - 1.8) / 3.2, 0, 1);
    const hotspotScore = clamp(hotspotFraction / 0.08, 0, 1);
    score = clamp(0.65 * ratioScore + 0.35 * hotspotScore, 0, 1);

    if ((regionVarianceRatio >= 3.2 && hotspotFraction >= 0.015) || score >= 0.65) {
      status = "elevated";
      summary = `Localized error-level contrast is ${regionVarianceRatio.toFixed(1)}× the image baseline (${(hotspotFraction * 100).toFixed(1)}% hotspot pixels), which can indicate a freshly spliced or edited region.`;
    } else {
      status = "typical";
      summary = `Recompression error is broadly consistent across regions (${regionVarianceRatio.toFixed(1)}× regional ratio, p95 ${p95Diff.toFixed(1)}).`;
    }
  }

  return {
    metrics: {
      meanDiff: roundMetric(meanDiff, 3),
      p95Diff: roundMetric(p95Diff, 3),
      regionVarianceRatio: roundMetric(regionVarianceRatio, 3),
      hotspotFraction: roundMetric(hotspotFraction, 4),
    },
    indicator: {
      id: "ela-splice",
      label: "Error Level Analysis (ELA)",
      status,
      score: roundMetric(score, 3),
      summary,
    },
    map: { width, height, data: mapData },
    limitation: null,
  };
}

/* ==========================================================================
   2. High-Pass / SRM Noise Residual & Variance Map
   ========================================================================== */

export type NoiseAnalysisOutput = {
  metrics: PixelForensicsMetrics["noise"];
  indicator: PixelSignalIndicator;
  map: RasterBuffer;
};

function computeTrimmedRmsFromHist(
  binCounts: Uint32Array,
  binSumSq: Float64Array,
  total: number,
): number {
  if (total <= 0) return 0;
  const keepTarget = Math.max(1, Math.floor(total * 0.8));
  let kept = 0;
  let sumSq = 0;
  for (let b = 0; b < binCounts.length && kept < keepTarget; b += 1) {
    const c = binCounts[b]!;
    if (c === 0) continue;
    const take = Math.min(c, keepTarget - kept);
    sumSq += binSumSq[b]! * (take / c);
    kept += take;
  }
  if (kept <= 0) return 0;
  return Math.sqrt(sumSq / kept) * TRUNCATED_RMS_80_FACTOR;
}

export function computeNoiseAnalysis(buffer: RasterBuffer): NoiseAnalysisOutput {
  if (!isValidRaster(buffer)) {
    return {
      metrics: {
        globalStd: 0,
        gridMinStd: 0,
        gridMaxStd: 0,
        varianceRatio: 1,
        chromaLumaRatio: 0,
      },
      indicator: {
        id: "noise-inconsistency",
        label: "Noise Residual Consistency",
        status: "inconclusive",
        score: 0,
        summary: "Image pixel buffer could not be analyzed for noise consistency.",
      },
      map: { width: 1, height: 1, data: new Uint8ClampedArray([8, 16, 30, 255]) },
    };
  }

  const { width, height, data } = buffer;
  const pixelCount = width * height;
  const luma = new Float32Array(pixelCount);
  const cb = new Float32Array(pixelCount);
  const cr = new Float32Array(pixelCount);

  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
    cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
  }

  // 3x3 SRM KB high-pass residual normalized by sqrt(36) = 6:
  // [-1,  2, -1]
  // [ 2, -4,  2] / 6
  // [-1,  2, -1]
  const resY = new Float32Array(pixelCount);
  const yHistCount = new Uint32Array(NOISE_HIST_BINS);
  const yHistSumSq = new Float64Array(NOISE_HIST_BINS);
  const cbHistCount = new Uint32Array(NOISE_HIST_BINS);
  const cbHistSumSq = new Float64Array(NOISE_HIST_BINS);
  const crHistCount = new Uint32Array(NOISE_HIST_BINS);
  const crHistSumSq = new Float64Array(NOISE_HIST_BINS);
  let interiorCount = 0;

  for (let y = 1; y < height - 1; y += 1) {
    const rowPrev = (y - 1) * width;
    const rowCurr = y * width;
    const rowNext = (y + 1) * width;
    for (let x = 1; x < width - 1; x += 1) {
      const idx = rowCurr + x;

      const rY =
        (-luma[rowPrev + x - 1]! +
          2 * luma[rowPrev + x]! -
          luma[rowPrev + x + 1]! +
          2 * luma[rowCurr + x - 1]! -
          4 * luma[idx]! +
          2 * luma[rowCurr + x + 1]! -
          luma[rowNext + x - 1]! +
          2 * luma[rowNext + x]! -
          luma[rowNext + x + 1]!) /
        6;
      resY[idx] = rY;
      const absY = Math.abs(rY);
      const binY = Math.min(NOISE_HIST_BINS - 1, Math.floor(absY * NOISE_HIST_SCALE));
      yHistCount[binY]! += 1;
      yHistSumSq[binY]! += rY * rY;

      const rCb =
        (-cb[rowPrev + x - 1]! +
          2 * cb[rowPrev + x]! -
          cb[rowPrev + x + 1]! +
          2 * cb[rowCurr + x - 1]! -
          4 * cb[idx]! +
          2 * cb[rowCurr + x + 1]! -
          cb[rowNext + x - 1]! +
          2 * cb[rowNext + x]! -
          cb[rowNext + x + 1]!) /
        6;
      const absCb = Math.abs(rCb);
      const binCb = Math.min(NOISE_HIST_BINS - 1, Math.floor(absCb * NOISE_HIST_SCALE));
      cbHistCount[binCb]! += 1;
      cbHistSumSq[binCb]! += rCb * rCb;

      const rCr =
        (-cr[rowPrev + x - 1]! +
          2 * cr[rowPrev + x]! -
          cr[rowPrev + x + 1]! +
          2 * cr[rowCurr + x - 1]! -
          4 * cr[idx]! +
          2 * cr[rowCurr + x + 1]! -
          cr[rowNext + x - 1]! +
          2 * cr[rowNext + x]! -
          cr[rowNext + x + 1]!) /
        6;
      const absCr = Math.abs(rCr);
      const binCr = Math.min(NOISE_HIST_BINS - 1, Math.floor(absCr * NOISE_HIST_SCALE));
      crHistCount[binCr]! += 1;
      crHistSumSq[binCr]! += rCr * rCr;

      interiorCount += 1;
    }
  }

  const globalStd = computeTrimmedRmsFromHist(yHistCount, yHistSumSq, interiorCount);
  const stdCb = computeTrimmedRmsFromHist(cbHistCount, cbHistSumSq, interiorCount);
  const stdCr = computeTrimmedRmsFromHist(crHistCount, crHistSumSq, interiorCount);
  const chromaStd = Math.sqrt(0.5 * (stdCb * stdCb + stdCr * stdCr));
  const chromaLumaRatio = globalStd > 0.2 ? chromaStd / globalStd : 0;

  // 8x8 pixel block noise standard deviation map
  const blocksX = Math.floor(width / 8);
  const blocksY = Math.floor(height / 8);
  const blockGrid = new Float32Array(Math.max(1, blocksX * blocksY));
  const validBlockStds: number[] = [];
  const blockAbsScratch = new Float32Array(64);

  for (let by = 0; by < blocksY; by += 1) {
    const yStart = by * 8;
    const yEnd = yStart + 8;
    for (let bx = 0; bx < blocksX; bx += 1) {
      const xStart = bx * 8;
      const xEnd = xStart + 8;
      let count = 0;
      let minY = 255;
      let maxY = 0;

      for (let y = yStart; y < yEnd; y += 1) {
        if (y === 0 || y === height - 1) continue;
        const rowOff = y * width;
        for (let x = xStart; x < xEnd; x += 1) {
          if (x === 0 || x === width - 1) continue;
          const idx = rowOff + x;
          const yVal = luma[idx]!;
          if (yVal < minY) minY = yVal;
          if (yVal > maxY) maxY = yVal;
          blockAbsScratch[count] = Math.abs(resY[idx]!);
          count += 1;
        }
      }

      const clipped = maxY <= 2 || minY >= 253;
      if (count < 9 || clipped) {
        blockGrid[by * blocksX + bx] = 0;
        continue;
      }

      const slice = blockAbsScratch.subarray(0, count);
      slice.sort();
      const keep = Math.max(1, Math.floor(count * 0.8));
      let sumSq = 0;
      for (let k = 0; k < keep; k += 1) {
        const v = slice[k]!;
        sumSq += v * v;
      }
      const blockStd = Math.sqrt(sumSq / keep) * TRUNCATED_RMS_80_FACTOR;
      blockGrid[by * blocksX + bx] = blockStd;
      validBlockStds.push(blockStd);
    }
  }

  validBlockStds.sort((a, b) => a - b);
  let gridMinStd = 0;
  let gridMaxStd = 0;
  let p10 = 0;
  let p90 = 0;
  let varianceRatio = 1;

  if (validBlockStds.length > 0) {
    gridMinStd = validBlockStds[0]!;
    gridMaxStd = validBlockStds[validBlockStds.length - 1]!;
    p10 = quantileSorted(validBlockStds, 0.1);
    p90 = quantileSorted(validBlockStds, 0.9);
    varianceRatio = p90 < 0.25 ? 1 : p90 / Math.max(p10, 0.25);
  }

  // Render visual Noise Residual Map (pixel high-pass grain + smooth bilinear local block std)
  const mapData = new Uint8ClampedArray(pixelCount * 4);
  const resScale = Math.max(globalStd * 3.5, 4.0);
  const blockScale = Math.max(p90 * 1.35, 3.0);

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width;
    const fy = blocksY > 0 ? clamp((y - 3.5) / 8, 0, blocksY - 1) : 0;
    const by0 = Math.floor(fy);
    const by1 = Math.min(Math.max(0, blocksY - 1), by0 + 1);
    const ty = fy - by0;

    for (let x = 0; x < width; x += 1) {
      const idx = rowOff + x;
      let localBlockStd = globalStd;
      if (blocksX > 0 && blocksY > 0) {
        const fx = clamp((x - 3.5) / 8, 0, blocksX - 1);
        const bx0 = Math.floor(fx);
        const bx1 = Math.min(blocksX - 1, bx0 + 1);
        const tx = fx - bx0;
        const b00 = blockGrid[by0 * blocksX + bx0]!;
        const b10 = blockGrid[by0 * blocksX + bx1]!;
        const b01 = blockGrid[by1 * blocksX + bx0]!;
        const b11 = blockGrid[by1 * blocksX + bx1]!;
        localBlockStd = (b00 * (1 - tx) + b10 * tx) * (1 - ty) + (b01 * (1 - tx) + b11 * tx) * ty;
      }

      const normRes = clamp(Math.abs(resY[idx]!) / resScale, 0, 1);
      const normBlock = clamp(localBlockStd / blockScale, 0, 1);
      const combined = clamp(0.62 * normRes + 0.38 * normBlock, 0, 1);
      const lutIdx = Math.round(combined * 255) * 3;
      const p = idx * 4;
      mapData[p] = NOISE_LUT[lutIdx]!;
      mapData[p + 1] = NOISE_LUT[lutIdx + 1]!;
      mapData[p + 2] = NOISE_LUT[lutIdx + 2]!;
      mapData[p + 3] = 255;
    }
  }

  let status: PixelSignalStatus;
  let score = 0;
  let summary: string;

  if (validBlockStds.length < 16 || globalStd < 0.25) {
    status = "inconclusive";
    summary = "Image is too small or too smooth to measure spatial noise-floor variation.";
  } else {
    score = clamp((varianceRatio - 2.6) / 4.4, 0, 1);
    if (varianceRatio >= 4.2) {
      status = "elevated";
      summary = `Noise floor varies strongly across 8×8 blocks (${varianceRatio.toFixed(1)}× p90/p10 ratio; global σ ${globalStd.toFixed(2)}), suggesting mixed smooth and grainy regions.`;
    } else {
      status = "typical";
      summary = `Noise residual is relatively even across non-clipped blocks (${varianceRatio.toFixed(1)}× p90/p10 ratio; global σ ${globalStd.toFixed(2)}).`;
    }
  }

  return {
    metrics: {
      globalStd: roundMetric(globalStd, 3),
      gridMinStd: roundMetric(gridMinStd, 3),
      gridMaxStd: roundMetric(gridMaxStd, 3),
      varianceRatio: roundMetric(varianceRatio, 3),
      chromaLumaRatio: roundMetric(chromaLumaRatio, 3),
    },
    indicator: {
      id: "noise-inconsistency",
      label: "Noise Residual Consistency",
      status,
      score: roundMetric(score, 3),
      summary,
    },
    map: { width, height, data: mapData },
  };
}

/* ==========================================================================
   3. 2D Radix-2 FFT Frequency Spectrum & Periodic Artifact Detector
   ========================================================================== */

const FFT_N = FFT_PATCH_SIZE; // 256
const FFT_HALF = FFT_N >> 1; // 128

// Precomputed bit-reversal & twiddle tables for 256-point radix-2 FFT
const FFT_BIT_REV = new Uint16Array(FFT_N);
const FFT_COS = new Float64Array(FFT_N >> 1);
const FFT_SIN = new Float64Array(FFT_N >> 1);

(() => {
  const bits = Math.round(Math.log2(FFT_N));
  for (let i = 0; i < FFT_N; i += 1) {
    let rev = 0;
    let x = i;
    for (let b = 0; b < bits; b += 1) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    FFT_BIT_REV[i] = rev;
  }
  for (let k = 0; k < FFT_N >> 1; k += 1) {
    const angle = (-2 * Math.PI * k) / FFT_N;
    FFT_COS[k] = Math.cos(angle);
    FFT_SIN[k] = Math.sin(angle);
  }
})();

/** Iterative in-place 256-point radix-2 Cooley-Tukey FFT on a contiguous slice. */
function fft1d256(re: Float64Array, im: Float64Array, baseOffset: number): void {
  // Bit-reversal permutation
  for (let i = 0; i < FFT_N; i += 1) {
    const j = FFT_BIT_REV[i]!;
    if (j > i) {
      const ai = baseOffset + i;
      const aj = baseOffset + j;
      const tr = re[ai]!;
      re[ai] = re[aj]!;
      re[aj] = tr;
      const ti = im[ai]!;
      im[ai] = im[aj]!;
      im[aj] = ti;
    }
  }

  // Butterfly stages
  for (let size = 2; size <= FFT_N; size <<= 1) {
    const halfSize = size >> 1;
    const tableStep = FFT_N / size;
    for (let start = 0; start < FFT_N; start += size) {
      const startOff = baseOffset + start;
      for (let k = 0; k < halfSize; k += 1) {
        const twIdx = k * tableStep;
        const wr = FFT_COS[twIdx]!;
        const wi = FFT_SIN[twIdx]!;
        const i0 = startOff + k;
        const i1 = i0 + halfSize;
        const r1 = re[i1]!;
        const m1 = im[i1]!;
        const tr = wr * r1 - wi * m1;
        const ti = wr * m1 + wi * r1;
        const r0 = re[i0]!;
        const m0 = im[i0]!;
        re[i0] = r0 + tr;
        im[i0] = m0 + ti;
        re[i1] = r0 - tr;
        im[i1] = m0 - ti;
      }
    }
  }
}

function makeHannWindow(length: number): Float64Array {
  const win = new Float64Array(length);
  if (length <= 1) {
    if (length === 1) win[0] = 1;
    return win;
  }
  const denom = length - 1;
  for (let i = 0; i < length; i += 1) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
  }
  return win;
}

export type FftAnalysisOutput = {
  metrics: PixelForensicsMetrics["fft"];
  periodicIndicator: PixelSignalIndicator;
  rolloffIndicator: PixelSignalIndicator;
  map: RasterBuffer;
};

export function computeFftAnalysis(buffer: RasterBuffer): FftAnalysisOutput {
  const totalBins = FFT_N * FFT_N;
  const emptyMap = (): RasterBuffer => {
    const out = new Uint8ClampedArray(totalBins * 4);
    for (let i = 0; i < totalBins; i += 1) {
      const p = i * 4;
      out[p] = FFT_LUT[0]!;
      out[p + 1] = FFT_LUT[1]!;
      out[p + 2] = FFT_LUT[2]!;
      out[p + 3] = 255;
    }
    return { width: FFT_N, height: FFT_N, data: out };
  };

  if (!isValidRaster(buffer)) {
    return {
      metrics: { highFreqSlope: 0, periodicSpikeRatio: 1, midHighEnergyRatio: 0 },
      periodicIndicator: {
        id: "fft-periodic",
        label: "2D FFT Periodic Peaks",
        status: "inconclusive",
        score: 0,
        summary: "Frequency spectrum could not be computed for this image.",
      },
      rolloffIndicator: {
        id: "fft-rolloff",
        label: "Frequency Roll-Off",
        status: "inconclusive",
        score: 0,
        summary: "Frequency roll-off could not be computed for this image.",
      },
      map: emptyMap(),
    };
  }

  const { width, height, data } = buffer;
  const patchW = Math.min(width, FFT_N);
  const patchH = Math.min(height, FFT_N);
  const srcX0 = Math.floor((width - patchW) / 2);
  const srcY0 = Math.floor((height - patchH) / 2);
  const dstX0 = Math.floor((FFT_N - patchW) / 2);
  const dstY0 = Math.floor((FFT_N - patchH) / 2);

  // Compute patch luminance mean first to suppress DC leakage
  const patchLuma = new Float64Array(patchW * patchH);
  let sumY = 0;
  for (let py = 0; py < patchH; py += 1) {
    const srcRow = (srcY0 + py) * width + srcX0;
    const dstRow = py * patchW;
    for (let px = 0; px < patchW; px += 1) {
      const p = (srcRow + px) * 4;
      const yVal = 0.299 * data[p]! + 0.587 * data[p + 1]! + 0.114 * data[p + 2]!;
      patchLuma[dstRow + px] = yVal;
      sumY += yVal;
    }
  }
  const meanY = patchLuma.length > 0 ? sumY / patchLuma.length : 0;

  const winX = makeHannWindow(patchW);
  const winY = makeHannWindow(patchH);

  const re = new Float64Array(totalBins);
  const im = new Float64Array(totalBins);
  let patchEnergy = 0;

  for (let py = 0; py < patchH; py += 1) {
    const wy = winY[py]!;
    const srcRow = py * patchW;
    const dstRow = (dstY0 + py) * FFT_N + dstX0;
    for (let px = 0; px < patchW; px += 1) {
      const centered = patchLuma[srcRow + px]! - meanY;
      patchEnergy += centered * centered;
      re[dstRow + px] = centered * wy * winX[px]!;
    }
  }

  const patchVariance = patchLuma.length > 0 ? patchEnergy / patchLuma.length : 0;

  // Row-wise 1D FFT
  for (let row = 0; row < FFT_N; row += 1) {
    fft1d256(re, im, row * FFT_N);
  }

  // Transpose into contiguous column buffer
  const reT = new Float64Array(totalBins);
  const imT = new Float64Array(totalBins);
  for (let y = 0; y < FFT_N; y += 1) {
    const rowOff = y * FFT_N;
    for (let x = 0; x < FFT_N; x += 1) {
      const dst = x * FFT_N + y;
      reT[dst] = re[rowOff + x]!;
      imT[dst] = im[rowOff + x]!;
    }
  }

  // Column-wise 1D FFT (contiguous in reT/imT)
  for (let col = 0; col < FFT_N; col += 1) {
    fft1d256(reT, imT, col * FFT_N);
  }

  // Transpose back + FFT-shift so DC sits at (128, 128)
  const power = new Float64Array(totalBins);
  const logMag = new Float32Array(totalBins);
  let minLog = Number.POSITIVE_INFINITY;
  let maxLog = Number.NEGATIVE_INFINITY;

  const radialPowerSum = new Float64Array(FFT_HALF);
  const radialCounts = new Uint32Array(FFT_HALF);
  const radialBins: number[][] = Array.from({ length: FFT_HALF }, () => []);

  for (let u = 0; u < FFT_N; u += 1) {
    const sx = (u + FFT_HALF) & (FFT_N - 1);
    const kx = sx - FFT_HALF;
    const colOff = u * FFT_N;
    for (let v = 0; v < FFT_N; v += 1) {
      const sy = (v + FFT_HALF) & (FFT_N - 1);
      const ky = sy - FFT_HALF;
      const rVal = reT[colOff + v]!;
      const iVal = imT[colOff + v]!;
      const pwr = rVal * rVal + iVal * iVal;
      const shiftedIdx = sy * FFT_N + sx;
      power[shiftedIdx] = pwr;

      const lm = Math.log1p(Math.sqrt(pwr));
      logMag[shiftedIdx] = lm;
      if (lm < minLog) minLog = lm;
      if (lm > maxLog) maxLog = lm;

      const rad = Math.round(Math.hypot(kx, ky));
      if (rad < FFT_HALF) {
        radialPowerSum[rad]! += pwr;
        radialCounts[rad]! += 1;
        radialBins[rad]!.push(pwr);
      }
    }
  }

  const radialMeanPower = new Float64Array(FFT_HALF);
  const radialMedianPower = new Float64Array(FFT_HALF);
  for (let r = 0; r < FFT_HALF; r += 1) {
    const count = radialCounts[r]!;
    if (count > 0) {
      radialMeanPower[r] = radialPowerSum[r]! / count;
      const arr = radialBins[r]!;
      arr.sort((a, b) => a - b);
      radialMedianPower[r] = quantileSorted(arr, 0.5);
    }
  }

  // Linear regression of log10(radialMeanPower) vs log10(r) over mid-high radii [16, 112]
  let sumX = 0;
  let sumYLog = 0;
  let sumXX = 0;
  let sumXY = 0;
  let regN = 0;
  for (let r = 16; r <= 112; r += 1) {
    const x = Math.log10(r);
    const y = Math.log10(radialMeanPower[r]! + 1e-12);
    sumX += x;
    sumYLog += y;
    sumXX += x * x;
    sumXY += x * y;
    regN += 1;
  }
  const denom = regN * sumXX - sumX * sumX;
  const highFreqSlope =
    patchVariance > 1e-4 && denom > 1e-12 ? (regN * sumXY - sumX * sumYLog) / denom : 0;

  // Mid [16..56] vs High [64..120] radial energy ratio (high / mid)
  let midEnergySum = 0;
  let midCount = 0;
  for (let r = 16; r <= 56; r += 1) {
    midEnergySum += radialMeanPower[r]!;
    midCount += 1;
  }
  let highEnergySum = 0;
  let highCount = 0;
  for (let r = 64; r <= 120; r += 1) {
    highEnergySum += radialMeanPower[r]!;
    highCount += 1;
  }
  const midEnergy = midCount > 0 ? midEnergySum / midCount : 0;
  const highEnergy = highCount > 0 ? highEnergySum / highCount : 0;
  const midHighEnergyRatio = patchVariance > 1e-4 && midEnergy > 1e-12 ? highEnergy / midEnergy : 0;

  // Off-DC periodic spike detection with continuous-ridge suppression
  const highRingVals: number[] = [];
  const allRingVals: number[] = [];
  for (let r = 16; r < FFT_HALF; r += 1) {
    const m = radialMedianPower[r]!;
    allRingVals.push(m);
    if (r >= 96) highRingVals.push(m);
  }
  allRingVals.sort((a, b) => a - b);
  highRingVals.sort((a, b) => a - b);
  const globalRingMedian = quantileSorted(allRingVals, 0.5);
  const highRingMedian = quantileSorted(highRingVals, 0.5);

  // Equivalent to ~0.15 grey levels of coherent sinusoidal energy across the active patch
  const minSignalAmp = 0.15 * ((patchW * patchH) / 8);
  const minPowerFloor = minSignalAmp * minSignalAmp;

  let periodicSpikeRatio = 1;
  if (patchVariance > 1e-4 && patchW >= 32 && patchH >= 32) {
    let maxRatio = 1;
    const mask = FFT_N - 1;
    const step = 4;
    for (let sy = 0; sy < FFT_N; sy += 1) {
      const ky = sy - FFT_HALF;
      const yUp = (sy - step) & mask;
      const yDn = (sy + step) & mask;
      const rowOff = sy * FFT_N;
      const rowUp = yUp * FFT_N;
      const rowDn = yDn * FFT_N;

      for (let sx = 0; sx < FFT_N; sx += 1) {
        const kx = sx - FFT_HALF;
        const rad = Math.hypot(kx, ky);
        if (rad < 12) continue;

        const pwr = power[rowOff + sx]!;
        if (pwr <= minPowerFloor) continue;

        const xLt = (sx - step) & mask;
        const xRt = (sx + step) & mask;

        // Opposite-pair minimums at distance 4 suppress 1D edge/ramp ridges while preserving isolated 2D peaks
        const ridgeH = Math.min(power[rowOff + xLt]!, power[rowOff + xRt]!);
        const ridgeV = Math.min(power[rowUp + sx]!, power[rowDn + sx]!);
        const ridgeD1 = Math.min(power[rowUp + xLt]!, power[rowDn + xRt]!);
        const ridgeD2 = Math.min(power[rowUp + xRt]!, power[rowDn + xLt]!);
        const ridgeBg = Math.max(ridgeH, ridgeV, ridgeD1, ridgeD2);

        const radIdx = Math.round(rad);
        const radialBg = radIdx < FFT_HALF ? radialMedianPower[radIdx]! : highRingMedian;
        const bg = Math.max(radialBg, ridgeBg, globalRingMedian * 0.2, minPowerFloor);
        const ampRatio = Math.sqrt(pwr / bg);
        if (ampRatio > maxRatio) {
          maxRatio = ampRatio;
        }
      }
    }
    periodicSpikeRatio = maxRatio;
  }

  // Render 256x256 log-magnitude FFT spectrum image.
  // Because mean luminance was subtracted before Hann windowing, odd-symmetric scenes can leave a
  // 1px zero pinhole at exact DC (128, 128); blend exact DC from its 4 immediate +/-1 neighbors
  // for visual display only (spectral metrics above use raw unblended power).
  if (patchVariance > 1e-4) {
    const dcIdx = FFT_HALF * FFT_N + FFT_HALF;
    const dcNeighborAvg =
      0.25 *
      (logMag[dcIdx - 1]! + logMag[dcIdx + 1]! + logMag[dcIdx - FFT_N]! + logMag[dcIdx + FFT_N]!);
    if (dcNeighborAvg > logMag[dcIdx]!) {
      logMag[dcIdx] = dcNeighborAvg;
      if (dcNeighborAvg > maxLog) maxLog = dcNeighborAvg;
    }
  }

  const mapData = new Uint8ClampedArray(totalBins * 4);
  const logRange = maxLog - minLog;
  let lowBound = minLog;
  let highBound = maxLog;
  if (logRange > 1e-6) {
    const histBins = 512;
    const lHist = new Uint32Array(histBins);
    const invRange = (histBins - 1) / logRange;
    for (let i = 0; i < totalBins; i += 1) {
      const b = Math.min(histBins - 1, Math.max(0, Math.floor((logMag[i]! - minLog) * invRange)));
      lHist[b]! += 1;
    }
    const qLowBin = histogramQuantile(lHist, totalBins, 0.04);
    const qHighBin = histogramQuantile(lHist, totalBins, 0.996);
    lowBound = minLog + (qLowBin / (histBins - 1)) * logRange;
    highBound = minLog + (qHighBin / (histBins - 1)) * logRange;
  }
  const span = Math.max(highBound - lowBound, 1e-3);

  for (let i = 0; i < totalBins; i += 1) {
    const norm = patchVariance > 1e-4 ? clamp((logMag[i]! - lowBound) / span, 0, 1) : 0;
    const lutIdx = Math.round(norm * 255) * 3;
    const p = i * 4;
    mapData[p] = FFT_LUT[lutIdx]!;
    mapData[p + 1] = FFT_LUT[lutIdx + 1]!;
    mapData[p + 2] = FFT_LUT[lutIdx + 2]!;
    mapData[p + 3] = 255;
  }

  // Periodic spike indicator
  let periodicStatus: PixelSignalStatus;
  let periodicScore = 0;
  let periodicSummary: string;
  if (patchW < 32 || patchH < 32 || patchVariance <= 1e-4) {
    periodicStatus = "inconclusive";
    periodicSummary = "Image patch is too small or uniform for 2D periodic frequency analysis.";
  } else {
    periodicScore = clamp((periodicSpikeRatio - 5.5) / 8.5, 0, 1);
    if (periodicSpikeRatio >= 9.0) {
      periodicStatus = "elevated";
      periodicSummary = `Strong off-center spectral peak detected (${periodicSpikeRatio.toFixed(1)}× local background), consistent with periodic upsampling, resampling, or grid artifacts.`;
    } else {
      periodicStatus = "typical";
      periodicSummary = `No strong isolated off-center periodic spikes detected (${periodicSpikeRatio.toFixed(1)}× local peak ratio).`;
    }
  }

  // Spectral roll-off indicator
  let rolloffStatus: PixelSignalStatus;
  let rolloffScore = 0;
  let rolloffSummary: string;
  if (patchW < 64 || patchH < 64 || patchVariance <= 1e-4) {
    rolloffStatus = "inconclusive";
    rolloffSummary = "Image patch is too small or uniform to measure high-frequency roll-off.";
  } else {
    if (highFreqSlope < -4.2) {
      rolloffScore = clamp((-4.2 - highFreqSlope) / 2.0, 0, 1);
    } else if (highFreqSlope > -0.9 && midHighEnergyRatio > 0.55) {
      rolloffScore = clamp((highFreqSlope + 0.9) / 1.0, 0, 1);
    }

    if (rolloffScore >= 0.55) {
      rolloffStatus = "elevated";
      rolloffSummary =
        highFreqSlope < -4.2
          ? `High-frequency spectrum drops off unusually steeply (slope ${highFreqSlope.toFixed(2)}), typical of heavy smoothing, blur, or upscaling.`
          : `Unusually flat high-frequency energy shelf (slope ${highFreqSlope.toFixed(2)}, high/mid ratio ${midHighEnergyRatio.toFixed(2)}), suggesting strong aliasing or synthetic high-frequency texture.`;
    } else {
      rolloffStatus = "typical";
      rolloffSummary = `Spectral energy decays within typical natural-image bounds (slope ${highFreqSlope.toFixed(2)}, high/mid ratio ${midHighEnergyRatio.toFixed(2)}).`;
    }
  }

  return {
    metrics: {
      highFreqSlope: roundMetric(highFreqSlope, 3),
      periodicSpikeRatio: roundMetric(periodicSpikeRatio, 3),
      midHighEnergyRatio: roundMetric(midHighEnergyRatio, 4),
    },
    periodicIndicator: {
      id: "fft-periodic",
      label: "2D FFT Periodic Peaks",
      status: periodicStatus,
      score: roundMetric(periodicScore, 3),
      summary: periodicSummary,
    },
    rolloffIndicator: {
      id: "fft-rolloff",
      label: "Frequency Roll-Off",
      status: rolloffStatus,
      score: roundMetric(rolloffScore, 3),
      summary: rolloffSummary,
    },
    map: { width: FFT_N, height: FFT_N, data: mapData },
  };
}

/* ==========================================================================
   4. Bayer CFA / Demosaicing Periodicity Check
   ========================================================================== */

export type CfaAnalysisOptions = {
  scaled?: boolean;
  sourceBytes?: number;
  sourceWidth?: number;
  sourceHeight?: number;
  sourceMime?: string;
};

export type CfaAnalysisOutput = {
  metrics: PixelForensicsMetrics["cfa"];
  indicator: PixelSignalIndicator;
  limitation: string | null;
};

export function computeCfaAnalysis(
  buffer: RasterBuffer,
  options: CfaAnalysisOptions = {},
): CfaAnalysisOutput {
  const inapplicable = (reason: string): CfaAnalysisOutput => ({
    metrics: { bayerScore: 0, applicable: false },
    indicator: {
      id: "cfa-demosaic",
      label: "Bayer CFA Demosaicing",
      status: "inconclusive",
      score: 0,
      summary: reason,
    },
    limitation: reason,
  });

  if (!isValidRaster(buffer)) {
    return inapplicable("Pixel buffer unavailable for Bayer CFA periodicity analysis.");
  }

  if (options.scaled) {
    return inapplicable(
      "Bayer CFA periodicity requires unscaled native pixels and was skipped for this resized buffer.",
    );
  }

  const { width, height, data } = buffer;
  if (width < 64 || height < 64) {
    return inapplicable(
      "Image dimensions are too small (< 64 px) for reliable Bayer CFA analysis.",
    );
  }

  if (
    options.sourceBytes !== undefined &&
    options.sourceWidth !== undefined &&
    options.sourceHeight !== undefined &&
    options.sourceWidth > 0 &&
    options.sourceHeight > 0 &&
    options.sourceMime !== undefined &&
    options.sourceMime !== "image/png"
  ) {
    const bytesPerPixel = options.sourceBytes / (options.sourceWidth * options.sourceHeight);
    if (bytesPerPixel < 0.12) {
      return inapplicable(
        "File appears heavily compressed (< 1 bit/pixel); heavy re-encoding destroys 2×2 Bayer CFA periodicity.",
      );
    }
  }

  // Green-channel axial & diagonal interpolation residuals split across the two 2x2 checkerboard sublattices
  let sumAx0 = 0;
  let sumAx1 = 0;
  let sumDiag0 = 0;
  let sumDiag1 = 0;
  let count0 = 0;
  let count1 = 0;
  const maxResidualCap = 32;

  for (let y = 1; y < height - 1; y += 1) {
    const rowPrev = (y - 1) * width;
    const rowCurr = y * width;
    const rowNext = (y + 1) * width;
    for (let x = 1; x < width - 1; x += 1) {
      const gCenter = data[(rowCurr + x) * 4 + 1]!;
      if (gCenter <= 2 || gCenter >= 253) continue;

      const gUp = data[(rowPrev + x) * 4 + 1]!;
      const gDn = data[(rowNext + x) * 4 + 1]!;
      const gLt = data[(rowCurr + x - 1) * 4 + 1]!;
      const gRt = data[(rowCurr + x + 1) * 4 + 1]!;

      const gUL = data[(rowPrev + x - 1) * 4 + 1]!;
      const gUR = data[(rowPrev + x + 1) * 4 + 1]!;
      const gDL = data[(rowNext + x - 1) * 4 + 1]!;
      const gDR = data[(rowNext + x + 1) * 4 + 1]!;

      const eAx = clamp(gCenter - 0.25 * (gUp + gDn + gLt + gRt), -maxResidualCap, maxResidualCap);
      const eDiag = clamp(
        gCenter - 0.25 * (gUL + gUR + gDL + gDR),
        -maxResidualCap,
        maxResidualCap,
      );

      if (((x + y) & 1) === 0) {
        sumAx0 += eAx * eAx;
        sumDiag0 += eDiag * eDiag;
        count0 += 1;
      } else {
        sumAx1 += eAx * eAx;
        sumDiag1 += eDiag * eDiag;
        count1 += 1;
      }
    }
  }

  if (count0 < 256 || count1 < 256) {
    return inapplicable(
      "Too few unclipped mid-tone pixels to evaluate 2×2 Bayer CFA demosaicing cues.",
    );
  }

  const vAx0 = sumAx0 / count0;
  const vAx1 = sumAx1 / count1;
  const vDiag0 = sumDiag0 / count0;
  const vDiag1 = sumDiag1 / count1;

  if (vAx0 + vAx1 < 0.2) {
    return inapplicable(
      "Green channel is too flat to test for 2×2 Bayer CFA demosaicing periodicity.",
    );
  }

  const axAsym = Math.abs(vAx0 - vAx1) / (vAx0 + vAx1);
  const interpIs0 = vAx0 < vAx1;
  const vAxInterp = interpIs0 ? vAx0 : vAx1;
  const vDiagInterp = interpIs0 ? vDiag0 : vDiag1;
  const diagConfidence = vDiagInterp > 1e-6 ? clamp(1 - vAxInterp / vDiagInterp, 0, 1) : 0;
  const bayerScore = clamp(0.7 * axAsym + 0.3 * axAsym * diagConfidence, 0, 1);

  const detected = bayerScore >= 0.2;
  const indicator: PixelSignalIndicator = {
    id: "cfa-demosaic",
    label: "Bayer CFA Demosaicing",
    status: detected ? "typical" : "inconclusive",
    score: roundMetric(bayerScore, 3),
    summary: detected
      ? `2×2 green-channel demosaicing periodicity detected (score ${bayerScore.toFixed(2)}), consistent with a camera Bayer sensor.`
      : `No strong 2×2 Bayer demosaicing pattern found (score ${bayerScore.toFixed(2)}); common in AI renders, graphics, resized photos, and computational phone cameras.`,
  };

  return {
    metrics: {
      bayerScore: roundMetric(bayerScore, 3),
      applicable: true,
    },
    indicator,
    limitation: null,
  };
}

/* ==========================================================================
   Combined Orchestrator
   ========================================================================== */

export function analyzePixelForensics(input: AnalyzePixelForensicsInput): PixelForensicsOutput {
  const started = typeof performance !== "undefined" ? performance.now() : Date.now();
  const { original, recompressed = null, nativeCrop = null } = input;
  const sourceWidth = input.sourceWidth ?? original.width;
  const sourceHeight = input.sourceHeight ?? original.height;
  const wasScaled = original.width < sourceWidth || original.height < sourceHeight;

  const ela = computeElaAnalysis(original, recompressed);
  const noise = computeNoiseAnalysis(original);
  const fft = computeFftAnalysis(original);

  const cfaBuffer = nativeCrop ?? original;
  const cfaScaled = nativeCrop ? false : wasScaled;
  const cfa = computeCfaAnalysis(cfaBuffer, {
    scaled: cfaScaled,
    sourceBytes: input.sourceBytes,
    sourceWidth,
    sourceHeight,
    sourceMime: input.sourceMime,
  });

  const indicators: PixelSignalIndicator[] = [
    ela.indicator,
    noise.indicator,
    fft.periodicIndicator,
    fft.rolloffIndicator,
    cfa.indicator,
  ];

  // Overall anomaly aggregation (never elevates solely from absent CFA)
  const anomalyIndicators = indicators.filter((ind) => ind.id !== "cfa-demosaic");
  const elevated = anomalyIndicators.filter((ind) => ind.status === "elevated");
  const strongPrimary = anomalyIndicators.some(
    (ind) =>
      ind.status === "elevated" &&
      (ind.id === "ela-splice" || ind.id === "noise-inconsistency" || ind.id === "fft-periodic") &&
      ind.score >= 0.72,
  );
  const borderline = anomalyIndicators.some(
    (ind) => ind.status !== "inconclusive" && ind.score >= 0.4,
  );

  let overallAnomalyLevel: PixelForensicsMetrics["overallAnomalyLevel"] = "none";
  if (elevated.length >= 2 || strongPrimary) {
    overallAnomalyLevel = "notable";
  } else if (elevated.length === 1 || borderline) {
    overallAnomalyLevel = "mild";
  }

  const limitations: string[] = [
    "Pixel and frequency forensics assist visual inspection and do not prove AI generation or human authorship on their own.",
  ];
  if (wasScaled) {
    limitations.push(
      `Visual forensic maps were analyzed at ${original.width}×${original.height} (downscaled from ${sourceWidth}×${sourceHeight}) for fast in-browser inspection.`,
    );
  }
  if (input.sourceMime && input.sourceMime !== "image/jpeg") {
    limitations.push(
      "Error Level Analysis (ELA) is most informative on JPEG originals; PNG, WebP, and AVIF sources can show strong edge contrast on first JPEG re-encoding.",
    );
  }
  if (ela.limitation) limitations.push(ela.limitation);
  if (cfa.limitation) limitations.push(cfa.limitation);

  const elapsed = (typeof performance !== "undefined" ? performance.now() : Date.now()) - started;

  return {
    metrics: {
      width: original.width,
      height: original.height,
      ela: ela.metrics,
      noise: noise.metrics,
      fft: fft.metrics,
      cfa: cfa.metrics,
      indicators,
      overallAnomalyLevel,
      durationMs: Math.max(0, Math.round(finite(elapsed, 0))),
      limitations,
    },
    maps: {
      ela: ela.map,
      noise: noise.map,
      fft: fft.map,
    },
  };
}
