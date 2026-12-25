/**
 * Pure, dependency-free browser-side Print / Recapture Forensics & Automatic
 * Poster Quadrilateral Detector.
 *
 * Inspects unscaled native-resolution multi-patch regions (center + 4 quadrants)
 * for physical print/screen recapture indicators:
 *   1. Angled CMYK halftone screen / rosette periodicity in 2D FFT (luma + Cb/Cr),
 *      suppressing JPEG 8x8 DCT block harmonics and 1D edge/stripe ridges.
 *   2. Camera-vs-halftone moire beat peaks & interior chroma-to-luma ripple.
 *   3. Ink-on-paper tonal compression (lifted black floor, soft highlights) and
 *      planar room-illumination ramp (corroborating cue, never standalone proof).
 *   4. Screen-vs-print distinction (axis-aligned RGB pixel grids & blue-channel
 *      subpixel spikes vs multi-angle CMYK rosettes & paper ink floor).
 *
 * Never mutates input buffers, never performs network calls, never emits NaN/Infinity,
 * and never claims recapture detection proves AI or human authorship.
 */

import type { RasterBuffer } from "./pixelForensics.ts";
import {
  fft2dInPlace,
  FULL_FRAME_QUAD,
  orderQuadCorners,
  validatePosterQuad,
  type Point2D,
  type PosterQuad,
} from "./perspectiveRectify.ts";

export { FULL_FRAME_QUAD, type Point2D, type PosterQuad };

export type RecaptureIndicatorId =
  | "halftone-rosette"
  | "chroma-moire"
  | "tonal-illumination"
  | "screen-grid";

export type RecaptureIndicatorStatus = "elevated" | "typical" | "inconclusive";

export type RecaptureIndicator = {
  id: RecaptureIndicatorId;
  label: string;
  status: RecaptureIndicatorStatus;
  score: number;
  summary: string;
};

export type RecaptureLikelihoodTier =
  | "none"
  | "possible-print-or-screen"
  | "likely-print-recapture";

export type RecaptureSurfaceClassification =
  | "none"
  | "likely-print"
  | "likely-screen"
  | "ambiguous-print-or-screen";

export type RecapturePatchName =
  | "center"
  | "top-left"
  | "top-right"
  | "bottom-left"
  | "bottom-right";

export type RecapturePatchSummary = {
  name: RecapturePatchName;
  x: number;
  y: number;
  size: number;
  active: boolean;
  lumaDistinctAngles: number;
  chromaDistinctAngles: number;
  rosetteSecondAxisRatio: number;
  chromaPeakRatio: number;
  axialGridRatio: number;
  jpegAxialRatio: number;
  dominantFrequency: number;
};

export type PrintRecaptureMetrics = {
  width: number;
  height: number;
  patchSize: number;
  activePatches: number;
  halftone: {
    rosetteScore: number;
    lumaPeakRatio: number;
    chromaPeakRatio: number;
    maxDistinctAngles: number;
    patchesWithRosette: number;
    chromaLumaAngleOffsetDeg: number;
    frequencyConsistency: number;
    jpegAxialSuppressionRatio: number;
  };
  moire: {
    score: number;
    chromaBeatPeakRatio: number;
    chromaToLumaRipple: number;
    chromaExcessPeakRatio: number;
  };
  tonalIllumination: {
    score: number;
    blackFloorP02: number;
    highlightCeilingP98: number;
    dynamicRange: number;
    clippedBlackFraction: number;
    clippedWhiteFraction: number;
    planarGradientSpan: number;
    planarFitR2: number;
  };
  screenVsPrint: {
    screenScore: number;
    printScore: number;
    axialGridPeakRatio: number;
    blueSubpixelRatio: number;
    classification: RecaptureSurfaceClassification;
  };
  patches: RecapturePatchSummary[];
  durationMs: number;
};

export type PrintRecaptureReport = {
  likelihoodTier: RecaptureLikelihoodTier;
  surfaceClassification: RecaptureSurfaceClassification;
  screenVsPrintNote: string;
  summary: string;
  metrics: PrintRecaptureMetrics;
  indicators: RecaptureIndicator[];
  limitations: string[];
};

export type PreExtractedNativePatch = {
  name: RecapturePatchName;
  x?: number;
  y?: number;
  buffer: RasterBuffer;
};

export type AnalyzePrintRecaptureOptions = {
  /** Override native FFT patch size (128 or 256). Defaults to 256 when image >= 384 px, else 128. */
  patchSize?: 128 | 256;
  /** Optional normalized region-of-interest quad to focus multi-patch sampling inside a framed poster. */
  regionQuad?: PosterQuad;
  /** Optional unscaled 1:1 native patches pre-cropped from a large ImageBitmap (avoids decoding full 12-40MP frame). */
  nativePatches?: readonly PreExtractedNativePatch[];
};

export type PosterQuadDetection = {
  detected: boolean;
  /** Normalized [0..1] corners ordered clockwise [TL, TR, BR, BL]. Falls back to FULL_FRAME_QUAD. */
  quad: PosterQuad;
  /** Optional inner-artwork normalized quad with outer paper/frame borders and typography banners trimmed. */
  artworkQuad?: PosterQuad | null;
  /** Fraction of outer poster area trimmed to isolate `artworkQuad` (0 when no inner trim was needed). */
  artworkTrimFraction?: number;
  confidence: number;
  areaFraction: number;
  /** Edge support fraction along each side [top, right, bottom, left] in [0..1]. */
  sideSupport: readonly [number, number, number, number];
  fallbackReason: string | null;
};

export type DetectPosterQuadOptions = {
  /** Max working edge length for lightweight edge/Hough detection (default 240). */
  maxWorkingEdge?: number;
  /** Minimum poster area as fraction of total image area (default 0.12). */
  minAreaFraction?: number;
  /** Maximum poster area fraction before treating as full-frame (default 0.93). */
  maxAreaFraction?: number;
  /** Minimum confidence score to accept a detected quad (default 0.56). */
  minConfidence?: number;
};

/** Truncated-RMS correction factor for lower 75% of |N(0,1)| (|Z| <= Phi^-1(0.875) ≈ 1.1503). */
const TRUNCATED_RMS_75_FACTOR = 1.663;
const MIN_PATCH_SIZE = 64;
const PEAK_PROMINENCE_MIN = 4.5;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function finite(value: number, fallback = 0): number {
  return Number.isFinite(value) ? value : fallback;
}

function roundMetric(value: number, decimals = 3): number {
  const safe = finite(value, 0);
  const f = 10 ** decimals;
  return Math.round(safe * f) / f;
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

function quantileSorted(sorted: readonly number[], q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0]!;
  const pos = clamp(q, 0, 1) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

function makeHannWindow(n: number): Float64Array {
  const win = new Float64Array(n);
  if (n <= 1) {
    if (n === 1) win[0] = 1;
    return win;
  }
  const denom = n - 1;
  for (let i = 0; i < n; i += 1) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
  }
  return win;
}

function angularDiffMod180Deg(aDeg: number, bDeg: number): number {
  let diff = Math.abs(aDeg - bDeg) % 180;
  if (diff > 90) diff = 180 - diff;
  return diff;
}

/* ==========================================================================
   1. Multi-Patch Native-Resolution 2D FFT Analysis (Halftone / Moire / Screen)
   ========================================================================== */

type SpectralPeak = {
  kx: number;
  ky: number;
  freq: number;
  angleDeg: number; // [0, 180)
  ampRatio: number;
  power: number;
  isAxial: boolean;
  isJpegGrid: boolean;
};

type ChannelSpectrumStats = {
  variance: number;
  offAxisPeaks: SpectralPeak[];
  axialNonJpegMaxRatio: number;
  jpegAxialMaxRatio: number;
  distinctAngles: number;
  topAxisRatio: number;
  secondAxisRatio: number;
  dominantFreq: number;
  dominantAnglesDeg: number[];
  maxPeakRatio: number;
  powerShifted: Float64Array;
};

type FftWorkspace = {
  n: number;
  win: Float64Array;
  re: Float64Array;
  im: Float64Array;
  scRe: Float64Array;
  scIm: Float64Array;
};

function createFftWorkspace(n: number): FftWorkspace {
  const total = n * n;
  return {
    n,
    win: makeHannWindow(n),
    re: new Float64Array(total),
    im: new Float64Array(total),
    scRe: new Float64Array(total),
    scIm: new Float64Array(total),
  };
}

function isNearJpegHarmonic(coord: number, n: number, period: 8 | 16): boolean {
  const freq = coord / n;
  const scaled = freq * period;
  const nearest = Math.round(scaled);
  if (nearest === 0) return false;
  // Tolerance of +/- 2.0 FFT bins (covers +/-32, +/-64, +/-96 on 256x256 with +/-2 bin guard)
  const binTol = ((n >= 256 ? 2.0 : 1.5) * period) / n;
  return Math.abs(scaled - nearest) <= binTol;
}

function analyzeChannelSpectrum(
  channel: Float64Array,
  ws: FftWorkspace,
  options: { isChroma: boolean; minAmpLevels: number },
): ChannelSpectrumStats {
  const { n, win, re, im, scRe, scIm } = ws;
  const total = n * n;
  const half = n >> 1;
  const mask = n - 1;

  let sum = 0;
  for (let i = 0; i < total; i += 1) {
    sum += channel[i]!;
  }
  const mean = sum / total;

  let sumSq = 0;
  for (let y = 0; y < n; y += 1) {
    const wy = win[y]!;
    const rowOff = y * n;
    for (let x = 0; x < n; x += 1) {
      const c = channel[rowOff + x]! - mean;
      sumSq += c * c;
      re[rowOff + x] = c * wy * win[x]!;
      im[rowOff + x] = 0;
    }
  }
  const variance = sumSq / total;
  const powerShifted = new Float64Array(total);

  if (variance < 0.25) {
    return {
      variance,
      offAxisPeaks: [],
      axialNonJpegMaxRatio: 1,
      jpegAxialMaxRatio: 1,
      distinctAngles: 0,
      topAxisRatio: 1,
      secondAxisRatio: 1,
      dominantFreq: 0,
      dominantAnglesDeg: [],
      maxPeakRatio: 1,
      powerShifted,
    };
  }

  fft2dInPlace(re, im, n, false, scRe, scIm);

  const radialBuckets: number[][] = Array.from({ length: half }, () => []);
  for (let v = 0; v < n; v += 1) {
    const sy = (v + half) & mask;
    const ky = sy - half;
    const srcRow = v * n;
    const dstRow = sy * n;
    for (let u = 0; u < n; u += 1) {
      const sx = (u + half) & mask;
      const kx = sx - half;
      const rVal = re[srcRow + u]!;
      const iVal = im[srcRow + u]!;
      const pwr = rVal * rVal + iVal * iVal;
      powerShifted[dstRow + sx] = pwr;
      const r = Math.round(Math.hypot(kx, ky));
      if (r < half) {
        radialBuckets[r]!.push(pwr);
      }
    }
  }

  const radialMedian = new Float64Array(half);
  const ringMedians: number[] = [];
  const minRadFreq = options.isChroma ? 0.04 : 0.055;
  const minRad = Math.max(options.isChroma ? 6 : 8, Math.round(n * minRadFreq));
  const maxRad = Math.round(n * 0.46);
  for (let r = 0; r < half; r += 1) {
    const arr = radialBuckets[r]!;
    if (arr.length > 0) {
      arr.sort((a, b) => a - b);
      const med = arr[arr.length >> 1]!;
      radialMedian[r] = med;
      if (r >= minRad) ringMedians.push(med);
    }
  }
  ringMedians.sort((a, b) => a - b);
  const globalRingMedian = ringMedians.length > 0 ? ringMedians[ringMedians.length >> 1]! : 0;

  // Minimum coherent sinusoidal amplitude floor
  const minSignalAmp = options.minAmpLevels * ((n * n) / 8);
  const minPowerFloor = minSignalAmp * minSignalAmp;
  const step = n >= 256 ? 4 : 3;

  const rawPeaks: SpectralPeak[] = [];
  let jpegAxialMaxRatio = 1;
  let axialNonJpegMaxRatio = 1;

  for (let sy = 0; sy < n; sy += 1) {
    const ky = sy - half;
    if (ky < 0) continue; // Upper half-plane (avoids conjugate double-counting)
    const rowOff = sy * n;
    const yUp = (sy - step) & mask;
    const yDn = (sy + step) & mask;

    for (let sx = 0; sx < n; sx += 1) {
      const kx = sx - half;
      if (ky === 0 && kx <= 0) continue;

      const rad = Math.hypot(kx, ky);
      if (rad < minRad || rad > maxRad) continue;

      const pwr = powerShifted[rowOff + sx]!;
      if (pwr <= minPowerFloor) continue;

      // Local 3x3 maximum
      let isLocalMax = true;
      for (let dy = -1; dy <= 1 && isLocalMax; dy += 1) {
        const ny = ((sy + dy) & mask) * n;
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          if (powerShifted[ny + ((sx + dx) & mask)]! > pwr) {
            isLocalMax = false;
            break;
          }
        }
      }
      if (!isLocalMax) continue;

      const xLt = (sx - step) & mask;
      const xRt = (sx + step) & mask;
      // Opposite-pair minimum suppresses continuous 1D edge/ramp ridges while preserving isolated 2D peaks
      const ridgeH = Math.min(powerShifted[rowOff + xLt]!, powerShifted[rowOff + xRt]!);
      const ridgeV = Math.min(powerShifted[yUp * n + sx]!, powerShifted[yDn * n + sx]!);
      const ridgeD1 = Math.min(powerShifted[yUp * n + xLt]!, powerShifted[yDn * n + xRt]!);
      const ridgeD2 = Math.min(powerShifted[yUp * n + xRt]!, powerShifted[yDn * n + xLt]!);
      const ridgeBg = Math.max(ridgeH, ridgeV, ridgeD1, ridgeD2);

      const radIdx = Math.min(half - 1, Math.round(rad));
      const bg = Math.max(radialMedian[radIdx]!, ridgeBg, globalRingMedian * 0.25, minPowerFloor);
      const ampRatio = Math.sqrt(pwr / bg);
      if (ampRatio < PEAK_PROMINENCE_MIN) continue;

      const axialTol = Math.max(2, Math.round(n * 0.012));
      const isAxialX = Math.abs(ky) <= axialTol;
      const isAxialY = Math.abs(kx) <= axialTol;
      const isAxial = isAxialX || isAxialY;

      const jpegPeriod: 8 | 16 = options.isChroma ? 16 : 8;
      const nearJpegX =
        isNearJpegHarmonic(kx, n, 8) || (options.isChroma && isNearJpegHarmonic(kx, n, jpegPeriod));
      const nearJpegY =
        isNearJpegHarmonic(ky, n, 8) || (options.isChroma && isNearJpegHarmonic(ky, n, jpegPeriod));
      const isJpegGrid =
        (isAxialX && nearJpegX) || (isAxialY && nearJpegY) || (!isAxial && nearJpegX && nearJpegY);

      if (isAxial) {
        if (isJpegGrid) {
          if (ampRatio > jpegAxialMaxRatio) jpegAxialMaxRatio = ampRatio;
        } else if (ampRatio > axialNonJpegMaxRatio) {
          axialNonJpegMaxRatio = ampRatio;
        }
        continue;
      }

      let angleDeg = (Math.atan2(ky, kx) * 180) / Math.PI;
      if (angleDeg < 0) angleDeg += 180;
      if (angleDeg >= 180) angleDeg -= 180;

      rawPeaks.push({
        kx,
        ky,
        freq: rad / n,
        angleDeg,
        ampRatio,
        power: pwr,
        isAxial: false,
        isJpegGrid,
      });
    }
  }

  // Suppress off-axis JPEG 8x8 cross-harmonics ONLY when strong axial JPEG 8x8 peaks dominate
  const offAxisPeaks = rawPeaks.filter((pk) => {
    if (!pk.isJpegGrid) return true;
    // In real JPEG 8x8 blocks, axial (k/8, 0) / (0, k/8) spikes dominate diagonal (k/8, m/8) cross-terms.
    // A genuine 45-degree halftone has negligible axial energy at (k/8, 0).
    return jpegAxialMaxRatio < pk.ampRatio * 0.72;
  });

  offAxisPeaks.sort((a, b) => b.ampRatio - a.ampRatio);

  // Group off-axis peaks into distinct orientation clusters (+/- 10 deg mod 180)
  // so 1D stripes + their harmonics along one angle always count as 1 orientation!
  const angleClusters: Array<{ angleDeg: number; maxRatio: number; freq: number }> = [];
  for (const pk of offAxisPeaks) {
    const existing = angleClusters.find((c) => angularDiffMod180Deg(c.angleDeg, pk.angleDeg) <= 10);
    if (existing) {
      if (pk.ampRatio > existing.maxRatio) {
        existing.maxRatio = pk.ampRatio;
        existing.angleDeg = pk.angleDeg;
        existing.freq = pk.freq;
      }
    } else {
      angleClusters.push({ angleDeg: pk.angleDeg, maxRatio: pk.ampRatio, freq: pk.freq });
    }
  }

  angleClusters.sort((a, b) => b.maxRatio - a.maxRatio);

  const distinctAngles = angleClusters.length;
  const topAxisRatio = angleClusters[0]?.maxRatio ?? 1;
  const secondAxisRatio = angleClusters[1]?.maxRatio ?? 1;
  const dominantFreq = angleClusters[0]?.freq ?? 0;
  const dominantAnglesDeg = angleClusters.slice(0, 4).map((c) => c.angleDeg);
  const maxPeakRatio = offAxisPeaks[0]?.ampRatio ?? 1;

  return {
    variance,
    offAxisPeaks,
    axialNonJpegMaxRatio,
    jpegAxialMaxRatio,
    distinctAngles,
    topAxisRatio,
    secondAxisRatio,
    dominantFreq,
    dominantAnglesDeg,
    maxPeakRatio,
    powerShifted,
  };
}

type PatchSpec = {
  name: RecapturePatchName;
  x: number;
  y: number;
  size: number;
};

function buildNativePatchSpecs(
  width: number,
  height: number,
  options: AnalyzePrintRecaptureOptions,
): { patchSize: number; specs: PatchSpec[] } {
  // Optional bounding box from a detected/provided poster quad
  let minX = 0;
  let maxX = width;
  let minY = 0;
  let maxY = height;
  if (options.regionQuad) {
    const xs = options.regionQuad.map((p) => clamp(p.x, 0, 1) * width);
    const ys = options.regionQuad.map((p) => clamp(p.y, 0, 1) * height);
    const qMinX = Math.floor(Math.min(...xs));
    const qMaxX = Math.ceil(Math.max(...xs));
    const qMinY = Math.floor(Math.min(...ys));
    const qMaxY = Math.ceil(Math.max(...ys));
    if (qMaxX - qMinX >= 128 && qMaxY - qMinY >= 128) {
      minX = qMinX;
      maxX = qMaxX;
      minY = qMinY;
      maxY = qMaxY;
    }
  }

  const roiW = maxX - minX;
  const roiH = maxY - minY;
  const minSide = Math.min(roiW, roiH);

  let patchSize: number;
  if (options.patchSize === 256 && minSide >= 256) {
    patchSize = 256;
  } else if (options.patchSize === 128 && minSide >= 128) {
    patchSize = 128;
  } else if (minSide >= 384) {
    patchSize = 256;
  } else if (minSide >= 256) {
    // Use 128 so center + 4 quadrants cover genuinely distinct regions on 256-383 px images
    patchSize = 128;
  } else if (minSide >= 128) {
    patchSize = 128;
  } else {
    patchSize = MIN_PATCH_SIZE;
  }

  if (minSide < patchSize) {
    return { patchSize, specs: [] };
  }

  const placeCentered = (cx: number, cy: number): { x: number; y: number } => ({
    x: clamp(Math.round(cx - patchSize / 2), minX, maxX - patchSize),
    y: clamp(Math.round(cy - patchSize / 2), minY, maxY - patchSize),
  });

  const center = placeCentered(minX + roiW * 0.5, minY + roiH * 0.5);
  if (roiW < patchSize * 1.4 || roiH < patchSize * 1.4) {
    return {
      patchSize,
      specs: [{ name: "center", x: center.x, y: center.y, size: patchSize }],
    };
  }

  // Place 4 quadrant patches at 27% / 73% so even framed posters with 15-20% wall margins
  // keep the quadrants inside the printed surface.
  const tl = placeCentered(minX + roiW * 0.27, minY + roiH * 0.27);
  const tr = placeCentered(minX + roiW * 0.73, minY + roiH * 0.27);
  const bl = placeCentered(minX + roiW * 0.27, minY + roiH * 0.73);
  const br = placeCentered(minX + roiW * 0.73, minY + roiH * 0.73);

  return {
    patchSize,
    specs: [
      { name: "center", x: center.x, y: center.y, size: patchSize },
      { name: "top-left", x: tl.x, y: tl.y, size: patchSize },
      { name: "top-right", x: tr.x, y: tr.y, size: patchSize },
      { name: "bottom-left", x: bl.x, y: bl.y, size: patchSize },
      { name: "bottom-right", x: br.x, y: br.y, size: patchSize },
    ],
  };
}

/**
 * Computes O(N) 75%-trimmed 2D isotropic Laplacian high-pass RMS on a native patch
 * via a 512-bin residual histogram. Using the isotropic Laplacian `[0,-1,0; -1,4,-1; 0,-1,0] / sqrt(20)`
 * ensures full sensitivity across ALL orientations (0/90 deg LCD subpixel stripes AND
 * angled 15/45/75 deg CMYK rosettes), while trimming discards sparse sharp text/artwork edges.
 */
function computeTrimmedHighPassRms(plane: Float64Array, n: number): number {
  const interior = (n - 2) * (n - 2);
  if (interior <= 0) return 0;
  const histBins = 512;
  const histScale = 4; // 0.25 grey-level resolution up to 128
  const counts = new Uint32Array(histBins);
  const sumSqBins = new Float64Array(histBins);
  const invNorm = 1 / Math.SQRT2 / Math.sqrt(10); // 1 / sqrt(20)

  for (let y = 1; y < n - 1; y += 1) {
    const rPrev = (y - 1) * n;
    const rCurr = y * n;
    const rNext = (y + 1) * n;
    for (let x = 1; x < n - 1; x += 1) {
      const idx = rCurr + x;
      const res =
        (4 * plane[idx]! -
          plane[rPrev + x]! -
          plane[rNext + x]! -
          plane[rCurr + x - 1]! -
          plane[rCurr + x + 1]!) *
        invNorm;
      const absRes = Math.abs(res);
      const bin = Math.min(histBins - 1, Math.floor(absRes * histScale));
      counts[bin]! += 1;
      sumSqBins[bin]! += res * res;
    }
  }

  const keepTarget = Math.max(1, Math.floor(interior * 0.75));
  let kept = 0;
  let sumSq = 0;
  for (let b = 0; b < histBins && kept < keepTarget; b += 1) {
    const c = counts[b]!;
    if (c === 0) continue;
    const take = Math.min(c, keepTarget - kept);
    sumSq += sumSqBins[b]! * (take / c);
    kept += take;
  }
  return kept > 0 ? Math.sqrt(sumSq / kept) * TRUNCATED_RMS_75_FACTOR : 0;
}

/* ==========================================================================
   2. Ink-on-Paper Tonal Compression & Planar Illumination Profile
   ========================================================================== */

function isPointInQuad(x: number, y: number, quad: PosterQuad): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i]!;
    const b = quad[(i + 1) % 4]!;
    const cross = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
    if (Math.abs(cross) < 1e-9) continue;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) {
      sign = s;
    } else if (s !== sign) {
      return false;
    }
  }
  return true;
}

function analyzeTonalAndIllumination(
  buffer: RasterBuffer,
  regionQuad?: PosterQuad,
): {
  metrics: PrintRecaptureMetrics["tonalIllumination"];
  indicator: RecaptureIndicator;
} {
  const { width, height, data } = buffer;
  if (width < 32 || height < 32) {
    return {
      metrics: {
        score: 0,
        blackFloorP02: 0,
        highlightCeilingP98: 255,
        dynamicRange: 255,
        clippedBlackFraction: 0,
        clippedWhiteFraction: 0,
        planarGradientSpan: 0,
        planarFitR2: 0,
      },
      indicator: {
        id: "tonal-illumination",
        label: "Paper ink & lighting profile",
        status: "inconclusive",
        score: 0,
        summary: "Image is too small (< 32 px) to evaluate tonal floor and planar illumination.",
      },
    };
  }

  // Analyze inside `regionQuad` (slightly inset by 10% toward its centroid to exclude surrounding wall)
  // when supplied and valid; otherwise analyze the central 70% interior.
  let x0 = Math.floor(width * 0.15);
  let x1 = Math.max(x0 + 1, Math.floor(width * 0.85));
  let y0 = Math.floor(height * 0.15);
  let y1 = Math.max(y0 + 1, Math.floor(height * 0.85));
  let insetQuadPx: PosterQuad | null = null;

  if (regionQuad) {
    const quadPx: PosterQuad = [
      {
        x: clamp(regionQuad[0].x, 0, 1) * (width - 1),
        y: clamp(regionQuad[0].y, 0, 1) * (height - 1),
      },
      {
        x: clamp(regionQuad[1].x, 0, 1) * (width - 1),
        y: clamp(regionQuad[1].y, 0, 1) * (height - 1),
      },
      {
        x: clamp(regionQuad[2].x, 0, 1) * (width - 1),
        y: clamp(regionQuad[2].y, 0, 1) * (height - 1),
      },
      {
        x: clamp(regionQuad[3].x, 0, 1) * (width - 1),
        y: clamp(regionQuad[3].y, 0, 1) * (height - 1),
      },
    ];
    const check = validatePosterQuad(quadPx);
    if (check.valid && check.area >= 32 * 32) {
      const cx = 0.25 * (quadPx[0].x + quadPx[1].x + quadPx[2].x + quadPx[3].x);
      const cy = 0.25 * (quadPx[0].y + quadPx[1].y + quadPx[2].y + quadPx[3].y);
      const inset = 0.9;
      insetQuadPx = [
        { x: cx + (quadPx[0].x - cx) * inset, y: cy + (quadPx[0].y - cy) * inset },
        { x: cx + (quadPx[1].x - cx) * inset, y: cy + (quadPx[1].y - cy) * inset },
        { x: cx + (quadPx[2].x - cx) * inset, y: cy + (quadPx[2].y - cy) * inset },
        { x: cx + (quadPx[3].x - cx) * inset, y: cy + (quadPx[3].y - cy) * inset },
      ];
      const qx0 = Math.max(0, Math.floor(Math.min(...insetQuadPx.map((p) => p.x))));
      const qx1 = Math.min(width, Math.ceil(Math.max(...insetQuadPx.map((p) => p.x))) + 1);
      const qy0 = Math.max(0, Math.floor(Math.min(...insetQuadPx.map((p) => p.y))));
      const qy1 = Math.min(height, Math.ceil(Math.max(...insetQuadPx.map((p) => p.y))) + 1);
      if (qx1 - qx0 >= 24 && qy1 - qy0 >= 24) {
        x0 = qx0;
        x1 = qx1;
        y0 = qy0;
        y1 = qy1;
      } else {
        insetQuadPx = null;
      }
    }
  }

  const roiW = x1 - x0;
  const roiH = y1 - y0;

  // Bounded strided histogram (<= ~65,536 samples -> O(1) memory & speed even on 40 MP photos)
  const stride = Math.max(1, Math.floor(Math.sqrt((roiW * roiH) / 65536)));
  const hist = new Uint32Array(256);
  let totalSamples = 0;
  let clippedBlack = 0;
  let clippedWhite = 0;

  for (let y = y0; y < y1; y += stride) {
    const rowOff = y * width;
    for (let x = x0; x < x1; x += stride) {
      if (insetQuadPx && !isPointInQuad(x, y, insetQuadPx)) continue;
      const p = (rowOff + x) * 4;
      const lum = 0.299 * data[p]! + 0.587 * data[p + 1]! + 0.114 * data[p + 2]!;
      const bin = clamp(Math.round(lum), 0, 255);
      hist[bin]! += 1;
      if (bin <= 4) clippedBlack += 1;
      if (bin >= 253) clippedWhite += 1;
      totalSamples += 1;
    }
  }

  const histQuantile = (q: number): number => {
    const target = q * Math.max(0, totalSamples - 1);
    let acc = 0;
    for (let b = 0; b < 256; b += 1) {
      acc += hist[b]!;
      if (acc > target) return b;
    }
    return 255;
  };

  const blackFloorP02 = histQuantile(0.02);
  const highlightCeilingP98 = histQuantile(0.98);
  const dynamicRange = Math.max(0, highlightCeilingP98 - blackFloorP02);
  const clippedBlackFraction = totalSamples > 0 ? clippedBlack / totalSamples : 0;
  const clippedWhiteFraction = totalSamples > 0 ? clippedWhite / totalSamples : 0;

  // Fit 2D plane L(u, v) = c0 + cx*u + cy*v over a 10x10 interior grid using cell 65th-percentile luminance
  const gridN = 10;
  const cellSamples: Array<{ u: number; v: number; lum: number }> = [];
  const cellVals: number[] = [];

  for (let gy = 0; gy < gridN; gy += 1) {
    const cy0 = y0 + Math.floor((gy * roiH) / gridN);
    const cy1 = y0 + Math.floor(((gy + 1) * roiH) / gridN);
    const syStep = Math.max(1, Math.floor((cy1 - cy0) / 8));
    for (let gx = 0; gx < gridN; gx += 1) {
      const cx0 = x0 + Math.floor((gx * roiW) / gridN);
      const cx1 = x0 + Math.floor(((gx + 1) * roiW) / gridN);
      const sxStep = Math.max(1, Math.floor((cx1 - cx0) / 8));
      cellVals.length = 0;
      for (let y = cy0; y < cy1; y += syStep) {
        const rowOff = y * width;
        for (let x = cx0; x < cx1; x += sxStep) {
          if (insetQuadPx && !isPointInQuad(x, y, insetQuadPx)) continue;
          const p = (rowOff + x) * 4;
          cellVals.push(0.299 * data[p]! + 0.587 * data[p + 1]! + 0.114 * data[p + 2]!);
        }
      }
      if (cellVals.length === 0) continue;
      cellVals.sort((a, b) => a - b);
      const lum = cellVals[Math.min(cellVals.length - 1, Math.floor(cellVals.length * 0.65))]!;
      const u = ((gx + 0.5) / gridN) * 2 - 1;
      const v = ((gy + 0.5) / gridN) * 2 - 1;
      cellSamples.push({ u, v, lum });
    }
  }

  let planarGradientSpan = 0;
  let planarFitR2 = 0;
  if (cellSamples.length >= 9) {
    let sumL = 0;
    let sumU2 = 0;
    let sumV2 = 0;
    let sumUL = 0;
    let sumVL = 0;
    for (const s of cellSamples) {
      sumL += s.lum;
      sumU2 += s.u * s.u;
      sumV2 += s.v * s.v;
      sumUL += s.u * s.lum;
      sumVL += s.v * s.lum;
    }
    const c0 = sumL / cellSamples.length;
    const cx = sumU2 > 1e-6 ? sumUL / sumU2 : 0;
    const cy = sumV2 > 1e-6 ? sumVL / sumV2 : 0;
    planarGradientSpan = 2 * Math.hypot(cx, cy);

    let ssTot = 0;
    let ssRes = 0;
    for (const s of cellSamples) {
      const pred = c0 + cx * s.u + cy * s.v;
      ssTot += (s.lum - c0) * (s.lum - c0);
      ssRes += (s.lum - pred) * (s.lum - pred);
    }
    planarFitR2 = ssTot > 4 ? clamp(1 - ssRes / ssTot, 0, 1) : 0;
  }

  // Score print-like ink compression + gentle planar room illumination.
  // Matte/semi-gloss black ink lifts p02 into ~10..44 (higher p02 usually indicates a bright pastel
  // midtone crop with no ink blacks at all) with near-zero hard digital black clipping.
  const liftedBlackScore =
    blackFloorP02 >= 10 && blackFloorP02 <= 44 && clippedBlackFraction < 0.015
      ? clamp((blackFloorP02 - 8) / 14, 0, 1) * clamp((48 - blackFloorP02) / 10, 0, 1)
      : 0;
  // Soft paper white roll-off typically 190..248 with minimal blown highlights
  const softWhiteScore =
    highlightCeilingP98 >= 175 && highlightCeilingP98 <= 249 && clippedWhiteFraction < 0.04
      ? clamp((252 - highlightCeilingP98) / 18, 0, 1)
      : 0;
  const compressedRangeScore =
    dynamicRange >= 110 && dynamicRange <= 228 ? clamp((232 - dynamicRange) / 40, 0, 1) : 0;
  // Gentle room-light gradient across a flat sheet (~10..85 grey levels, not a 150-level dark-to-bright scene ramp)
  const planarScore =
    planarGradientSpan >= 10 && planarGradientSpan <= 90 && planarFitR2 >= 0.45
      ? clamp((planarGradientSpan - 8) / 26, 0, 1) *
        clamp((95 - planarGradientSpan) / 20, 0, 1) *
        clamp((planarFitR2 - 0.35) / 0.45, 0, 1)
      : 0;

  const score = clamp(
    0.4 * liftedBlackScore +
      0.25 * softWhiteScore +
      0.15 * compressedRangeScore +
      0.2 * planarScore,
    0,
    1,
  );

  let status: RecaptureIndicatorStatus;
  let summary: string;
  if (dynamicRange < 12) {
    status = "inconclusive";
    summary = "Image is nearly flat/uniform — cannot evaluate ink tonal range or lighting.";
  } else if (score >= 0.55) {
    status = "elevated";
    summary = `Lifted blacks (p02=${Math.round(blackFloorP02)}), soft highlights (p98=${Math.round(highlightCeilingP98)}), and planar lighting ramp (${planarGradientSpan.toFixed(0)} levels) — consistent with ink on paper under ambient light (corroborating cue only).`;
  } else {
    status = "typical";
    summary = `Broad tonal range (p02=${Math.round(blackFloorP02)} to p98=${Math.round(highlightCeilingP98)}) without a clear print-paper tonal floor.`;
  }

  return {
    metrics: {
      score: roundMetric(score, 3),
      blackFloorP02: roundMetric(blackFloorP02, 1),
      highlightCeilingP98: roundMetric(highlightCeilingP98, 1),
      dynamicRange: roundMetric(dynamicRange, 1),
      clippedBlackFraction: roundMetric(clippedBlackFraction, 4),
      clippedWhiteFraction: roundMetric(clippedWhiteFraction, 4),
      planarGradientSpan: roundMetric(planarGradientSpan, 2),
      planarFitR2: roundMetric(planarFitR2, 3),
    },
    indicator: {
      id: "tonal-illumination",
      label: "Paper ink & lighting profile",
      status,
      score: roundMetric(score, 3),
      summary,
    },
  };
}

/* ==========================================================================
   3. Main Orchestrator: analyzePrintRecapture
   ========================================================================== */

/**
 * Analyzes an unscaled native-resolution decoded RGBA buffer to assess whether
 * it shows physical signatures of photographing a printed surface (or screen)
 * versus a direct 3D camera scene or clean digital image.
 */
export function analyzePrintRecapture(
  buffer: RasterBuffer,
  options: AnalyzePrintRecaptureOptions = {},
): PrintRecaptureReport {
  const started = typeof performance !== "undefined" ? performance.now() : Date.now();

  const limitations: string[] = [
    "Recapture forensics checks for physical print/screen surface cues and never proves whether the artwork itself is AI-generated or human-made.",
    "Fine woven fabrics, meshes, architectural grids, and electronic displays can mimic halftone periodicity; conversely, FM/stochastic inkjet, giclée, dye-sub prints, camera blur, distance, or heavy JPEG compression can lack visible AM halftone dots.",
  ];

  if (!isValidRaster(buffer)) {
    const elapsed = (typeof performance !== "undefined" ? performance.now() : Date.now()) - started;
    return {
      likelihoodTier: "none",
      surfaceClassification: "none",
      screenVsPrintNote: "Image pixel buffer could not be analyzed for recapture cues.",
      summary: "Recapture analysis could not run on this buffer.",
      metrics: {
        width: 0,
        height: 0,
        patchSize: 0,
        activePatches: 0,
        halftone: {
          rosetteScore: 0,
          lumaPeakRatio: 1,
          chromaPeakRatio: 1,
          maxDistinctAngles: 0,
          patchesWithRosette: 0,
          chromaLumaAngleOffsetDeg: 0,
          frequencyConsistency: 0,
          jpegAxialSuppressionRatio: 1,
        },
        moire: {
          score: 0,
          chromaBeatPeakRatio: 1,
          chromaToLumaRipple: 0,
          chromaExcessPeakRatio: 1,
        },
        tonalIllumination: {
          score: 0,
          blackFloorP02: 0,
          highlightCeilingP98: 255,
          dynamicRange: 255,
          clippedBlackFraction: 0,
          clippedWhiteFraction: 0,
          planarGradientSpan: 0,
          planarFitR2: 0,
        },
        screenVsPrint: {
          screenScore: 0,
          printScore: 0,
          axialGridPeakRatio: 1,
          blueSubpixelRatio: 0,
          classification: "none",
        },
        patches: [],
        durationMs: Math.max(0, Math.round(finite(elapsed, 0))),
      },
      indicators: [
        {
          id: "halftone-rosette",
          label: "Halftone screen / rosette (2D FFT)",
          status: "inconclusive",
          score: 0,
          summary: "Pixel buffer unavailable for native-resolution FFT halftone checks.",
        },
        {
          id: "chroma-moire",
          label: "Chroma moire & beat energy",
          status: "inconclusive",
          score: 0,
          summary: "Pixel buffer unavailable for chroma moire checks.",
        },
        {
          id: "tonal-illumination",
          label: "Paper ink & lighting profile",
          status: "inconclusive",
          score: 0,
          summary: "Pixel buffer unavailable for tonal profile checks.",
        },
        {
          id: "screen-grid",
          label: "Display pixel grid (Screen vs Print)",
          status: "inconclusive",
          score: 0,
          summary: "Pixel buffer unavailable for screen pixel-grid checks.",
        },
      ],
      limitations,
    };
  }

  const { width, height } = buffer;
  const tonal = analyzeTonalAndIllumination(buffer, options.regionQuad);

  // Support either pre-cropped native patches (for 12-40MP workers) or direct native cropping from `buffer`
  type PatchSource = {
    name: RecapturePatchName;
    x: number;
    y: number;
    size: number;
    srcBuffer: RasterBuffer;
    srcX: number;
    srcY: number;
  };

  let patchSize: number;
  let patchSources: PatchSource[];
  let usedPreExtractedNativePatches = false;

  if (options.nativePatches && options.nativePatches.length > 0) {
    const validPre = options.nativePatches.filter(
      (p) => isValidRaster(p.buffer) && Math.min(p.buffer.width, p.buffer.height) >= MIN_PATCH_SIZE,
    );
    if (validPre.length > 0) {
      usedPreExtractedNativePatches = true;
      const minPre = Math.min(...validPre.map((p) => Math.min(p.buffer.width, p.buffer.height)));
      patchSize = minPre >= 256 ? 256 : minPre >= 128 ? 128 : MIN_PATCH_SIZE;
      patchSources = validPre.map((p) => ({
        name: p.name,
        x: p.x ?? 0,
        y: p.y ?? 0,
        size: patchSize,
        srcBuffer: p.buffer,
        srcX: Math.floor((p.buffer.width - patchSize) / 2),
        srcY: Math.floor((p.buffer.height - patchSize) / 2),
      }));
    } else {
      const auto = buildNativePatchSpecs(width, height, options);
      patchSize = auto.patchSize;
      patchSources = auto.specs.map((s) => ({
        ...s,
        srcBuffer: buffer,
        srcX: s.x,
        srcY: s.y,
      }));
    }
  } else {
    const auto = buildNativePatchSpecs(width, height, options);
    patchSize = auto.patchSize;
    patchSources = auto.specs.map((s) => ({
      ...s,
      srcBuffer: buffer,
      srcX: s.x,
      srcY: s.y,
    }));
  }

  const patches: RecapturePatchSummary[] = [];
  let activePatches = 0;

  let maxLumaSecondAxis = 1;
  let maxChromaSecondAxis = 1;
  let maxCombinedSecondAxis = 1;
  let maxLumaPeak = 1;
  let maxChromaPeak = 1;
  let maxDistinctAngles = 0;
  let patchesWithRosette = 0;
  let maxChromaLumaAngleOffsetDeg = 0;
  let maxJpegAxialRatio = 1;

  let maxChromaBeatPeak = 1;
  let maxChromaExcessPeak = 1;
  const chromaLumaRipples: number[] = [];

  let maxAxialGridRatio = 1;
  let patchesWithAxialGrid = 0;
  const blueSubpixelRatios: number[] = [];
  const patchRosetteFreqs: number[] = [];

  if (patchSources.length > 0) {
    const ws = createFftWorkspace(patchSize);
    const patchTotal = patchSize * patchSize;
    const yPlane = new Float64Array(patchTotal);
    const cbPlane = new Float64Array(patchTotal);
    const crPlane = new Float64Array(patchTotal);
    const bPlane = new Float64Array(patchTotal);
    const gPlane = new Float64Array(patchTotal);

    for (const spec of patchSources) {
      const srcW = spec.srcBuffer.width;
      const srcData = spec.srcBuffer.data;
      let sumY = 0;
      let sumY2 = 0;
      for (let py = 0; py < patchSize; py += 1) {
        const srcRow = (spec.srcY + py) * srcW + spec.srcX;
        const dstRow = py * patchSize;
        for (let px = 0; px < patchSize; px += 1) {
          const p = (srcRow + px) * 4;
          const r = srcData[p]!;
          const g = srcData[p + 1]!;
          const b = srcData[p + 2]!;
          const yVal = 0.299 * r + 0.587 * g + 0.114 * b;
          const idx = dstRow + px;
          yPlane[idx] = yVal;
          cbPlane[idx] = -0.168736 * r - 0.331264 * g + 0.5 * b;
          crPlane[idx] = 0.5 * r - 0.418688 * g - 0.081312 * b;
          bPlane[idx] = b;
          gPlane[idx] = g;
          sumY += yVal;
          sumY2 += yVal * yVal;
        }
      }

      const meanY = sumY / patchTotal;
      const varY = Math.max(0, sumY2 / patchTotal - meanY * meanY);
      const active = varY >= 4.0;

      if (!active) {
        patches.push({
          name: spec.name,
          x: spec.x,
          y: spec.y,
          size: patchSize,
          active: false,
          lumaDistinctAngles: 0,
          chromaDistinctAngles: 0,
          rosetteSecondAxisRatio: 1,
          chromaPeakRatio: 1,
          axialGridRatio: 1,
          jpegAxialRatio: 1,
          dominantFrequency: 0,
        });
        continue;
      }

      activePatches += 1;
      const lumaSpec = analyzeChannelSpectrum(yPlane, ws, { isChroma: false, minAmpLevels: 0.3 });
      const cbSpec = analyzeChannelSpectrum(cbPlane, ws, { isChroma: true, minAmpLevels: 0.22 });
      const crSpec = analyzeChannelSpectrum(crPlane, ws, { isChroma: true, minAmpLevels: 0.22 });

      // Combine unique orientation clusters across Y, Cb, Cr for full CMYK rosette detection
      const combinedAngleClusters: Array<{
        angleDeg: number;
        maxRatio: number;
        freq: number;
        fromChroma: boolean;
      }> = [];
      const addPeaks = (peaks: readonly SpectralPeak[], fromChroma: boolean) => {
        for (const pk of peaks) {
          const found = combinedAngleClusters.find(
            (c) => angularDiffMod180Deg(c.angleDeg, pk.angleDeg) <= 10,
          );
          if (found) {
            if (pk.ampRatio > found.maxRatio) {
              found.maxRatio = pk.ampRatio;
              found.angleDeg = pk.angleDeg;
              found.freq = pk.freq;
            }
            if (fromChroma) found.fromChroma = true;
          } else {
            combinedAngleClusters.push({
              angleDeg: pk.angleDeg,
              maxRatio: pk.ampRatio,
              freq: pk.freq,
              fromChroma,
            });
          }
        }
      };
      addPeaks(lumaSpec.offAxisPeaks, false);
      addPeaks(cbSpec.offAxisPeaks, true);
      addPeaks(crSpec.offAxisPeaks, true);
      combinedAngleClusters.sort((a, b) => b.maxRatio - a.maxRatio);

      const chromaCombinedClusters: Array<{ angleDeg: number; maxRatio: number }> = [];
      for (const pk of [...cbSpec.offAxisPeaks, ...crSpec.offAxisPeaks]) {
        const found = chromaCombinedClusters.find(
          (c) => angularDiffMod180Deg(c.angleDeg, pk.angleDeg) <= 10,
        );
        if (found) {
          if (pk.ampRatio > found.maxRatio) found.maxRatio = pk.ampRatio;
        } else {
          chromaCombinedClusters.push({ angleDeg: pk.angleDeg, maxRatio: pk.ampRatio });
        }
      }
      chromaCombinedClusters.sort((a, b) => b.maxRatio - a.maxRatio);

      const combinedDistinctAngles = combinedAngleClusters.length;
      const chromaDistinctAngles = chromaCombinedClusters.length;
      const chromaSecondAxis = chromaCombinedClusters[1]?.maxRatio ?? 1;
      const combinedSecondAxis = combinedAngleClusters[1]?.maxRatio ?? 1;
      const patchChromaPeak = Math.max(cbSpec.maxPeakRatio, crSpec.maxPeakRatio);
      const patchJpegAxial = Math.max(
        lumaSpec.jpegAxialMaxRatio,
        cbSpec.jpegAxialMaxRatio,
        crSpec.jpegAxialMaxRatio,
      );
      const patchAxialGrid = Math.max(
        lumaSpec.axialNonJpegMaxRatio,
        cbSpec.axialNonJpegMaxRatio,
        crSpec.axialNonJpegMaxRatio,
      );

      if (lumaSpec.secondAxisRatio > maxLumaSecondAxis) {
        maxLumaSecondAxis = lumaSpec.secondAxisRatio;
      }
      if (chromaSecondAxis > maxChromaSecondAxis) {
        maxChromaSecondAxis = chromaSecondAxis;
      }
      if (combinedSecondAxis > maxCombinedSecondAxis) {
        maxCombinedSecondAxis = combinedSecondAxis;
      }
      if (lumaSpec.maxPeakRatio > maxLumaPeak) maxLumaPeak = lumaSpec.maxPeakRatio;
      if (patchChromaPeak > maxChromaPeak) maxChromaPeak = patchChromaPeak;
      if (combinedDistinctAngles > maxDistinctAngles) maxDistinctAngles = combinedDistinctAngles;
      if (patchJpegAxial > maxJpegAxialRatio) maxJpegAxialRatio = patchJpegAxial;
      if (patchAxialGrid > maxAxialGridRatio) maxAxialGridRatio = patchAxialGrid;
      if (patchAxialGrid >= 6.5) patchesWithAxialGrid += 1;

      // Measure angular offset between strongest chroma peak and luma peaks (CMYK screen offset!)
      let patchChromaLumaOffsetDeg = 0;
      if (lumaSpec.dominantAnglesDeg.length > 0 && chromaCombinedClusters.length > 0) {
        let bestOffset = 0;
        for (const ch of chromaCombinedClusters.slice(0, 3)) {
          let minDistToLuma = 90;
          for (const lAng of lumaSpec.dominantAnglesDeg) {
            const d = angularDiffMod180Deg(ch.angleDeg, lAng);
            if (d < minDistToLuma) minDistToLuma = d;
          }
          if (minDistToLuma > bestOffset) bestOffset = minDistToLuma;
        }
        patchChromaLumaOffsetDeg = bestOffset;
        if (bestOffset > maxChromaLumaAngleOffsetDeg) {
          maxChromaLumaAngleOffsetDeg = bestOffset;
        }
      }

      const patchHasRosette = combinedDistinctAngles >= 2 && combinedSecondAxis >= 4.8;
      if (patchHasRosette) {
        patchesWithRosette += 1;
        const domFreq = combinedAngleClusters[0]?.freq ?? 0;
        if (domFreq > 0) patchRosetteFreqs.push(domFreq);
      }

      // Guard against 1D colored striped textures (e.g. diagonal red/cyan striped shirt):
      // when only a single orientation exists and luma shares that exact stripe angle, do not
      // count the collinear 1D stripe as camera-vs-halftone color moire. Multi-orientation beats
      // and isoluminant chroma moire (where luma lacks the stripe) remain fully detected.
      const is1dCollinearStripe =
        combinedDistinctAngles <= 1 &&
        lumaSpec.distinctAngles >= 1 &&
        patchChromaLumaOffsetDeg < 10 &&
        patchAxialGrid < PEAK_PROMINENCE_MIN;

      if (!is1dCollinearStripe) {
        // Chroma moire beat: check peak prominence AND whether chroma peaks beat luma at same frequency
        const patchChromaBeat = Math.max(
          patchChromaPeak,
          cbSpec.axialNonJpegMaxRatio,
          crSpec.axialNonJpegMaxRatio,
        );
        if (patchChromaBeat > maxChromaBeatPeak) maxChromaBeatPeak = patchChromaBeat;

        // Compute excess chroma peak relative to luma power at each chroma peak bin
        for (const chSpec of [cbSpec, crSpec]) {
          for (const pk of chSpec.offAxisPeaks.slice(0, 4)) {
            const half = patchSize >> 1;
            const idx = (pk.ky + half) * patchSize + (pk.kx + half);
            const chPwr = chSpec.powerShifted[idx]!;
            const yPwr = lumaSpec.powerShifted[idx]!;
            // In natural photos, luma spectral power at any spatial structure is >> chroma power.
            // Strong chroma moire beats can approach or exceed luma power at the beat frequency.
            const relRatio = Math.sqrt(chPwr / Math.max(yPwr, 1e-6)) * (pk.ampRatio / 6);
            if (relRatio > maxChromaExcessPeak) {
              maxChromaExcessPeak = relRatio;
            }
          }
        }

        // High-frequency interior chroma-to-luma ripple (75%-trimmed isotropic Laplacian)
        const hfY = computeTrimmedHighPassRms(yPlane, patchSize);
        const hfCb = computeTrimmedHighPassRms(cbPlane, patchSize);
        const hfCr = computeTrimmedHighPassRms(crPlane, patchSize);
        const hfChroma = Math.sqrt(0.5 * (hfCb * hfCb + hfCr * hfCr));
        if (hfY >= 0.8) {
          chromaLumaRipples.push(hfChroma / hfY);
        }
      }

      // Blue-channel subpixel high-frequency ratio vs green (RGB LCD subpixels often spike B/R relative to G)
      const hfB = computeTrimmedHighPassRms(bPlane, patchSize);
      const hfG = computeTrimmedHighPassRms(gPlane, patchSize);
      if (hfG >= 0.6) {
        blueSubpixelRatios.push(hfB / hfG);
      }

      patches.push({
        name: spec.name,
        x: spec.x,
        y: spec.y,
        size: patchSize,
        active: true,
        lumaDistinctAngles: lumaSpec.distinctAngles,
        chromaDistinctAngles,
        rosetteSecondAxisRatio: roundMetric(combinedSecondAxis, 3),
        chromaPeakRatio: roundMetric(patchChromaPeak, 3),
        axialGridRatio: roundMetric(patchAxialGrid, 3),
        jpegAxialRatio: roundMetric(patchJpegAxial, 3),
        dominantFrequency: roundMetric(combinedAngleClusters[0]?.freq ?? 0, 4),
      });
    }
  }

  // Frequency consistency across patches showing halftone rosettes
  let frequencyConsistency = 0;
  if (patchRosetteFreqs.length >= 2) {
    const sortedFreqs = [...patchRosetteFreqs].sort((a, b) => a - b);
    const medFreq = quantileSorted(sortedFreqs, 0.5);
    const matching = sortedFreqs.filter(
      (f) => Math.abs(f - medFreq) <= Math.max(0.03, medFreq * 0.28),
    ).length;
    frequencyConsistency = matching / sortedFreqs.length;
  } else if (patchRosetteFreqs.length === 1 && activePatches === 1) {
    frequencyConsistency = 0.7;
  }

  // Aggregate Halftone Rosette score (strictly requires >= 2 distinct off-axis orientations!)
  let halftoneScore = 0;
  if (activePatches > 0 && maxDistinctAngles >= 2 && maxCombinedSecondAxis >= 4.8) {
    const secondAxisScore = clamp((maxCombinedSecondAxis - 4.5) / 8.0, 0, 1);
    const angleBonus =
      maxDistinctAngles >= 4
        ? 1.0
        : maxDistinctAngles === 3
          ? 0.85
          : maxChromaSecondAxis >= 4.8 || maxChromaLumaAngleOffsetDeg >= 12
            ? 0.75
            : 0.55;
    const spatialSupport =
      activePatches >= 3 ? clamp(patchesWithRosette / Math.min(3, activePatches), 0.35, 1) : 0.85;
    const chromaRosetteBonus =
      maxChromaSecondAxis >= 4.8 ? 0.18 : maxChromaLumaAngleOffsetDeg >= 12 ? 0.14 : 0;
    const consistencyFactor = patchesWithRosette >= 2 ? 0.7 + 0.3 * frequencyConsistency : 0.85;

    halftoneScore = clamp(
      (0.55 * secondAxisScore + 0.3 * angleBonus + chromaRosetteBonus) *
        spatialSupport *
        consistencyFactor,
      0,
      1,
    );
  }

  // Aggregate Chroma Moire score
  chromaLumaRipples.sort((a, b) => a - b);
  const chromaToLumaRipple =
    chromaLumaRipples.length > 0 ? quantileSorted(chromaLumaRipples, 0.5) : 0;

  let moireScore = 0;
  if (activePatches > 0) {
    const beatPeakScore = clamp((maxChromaBeatPeak - 5.2) / 8.5, 0, 1);
    const excessScore = clamp((maxChromaExcessPeak - 0.85) / 1.4, 0, 1);
    const rippleScore = clamp((chromaToLumaRipple - 0.55) / 0.55, 0, 1);
    // Require either a true periodic chroma peak OR strong chroma ripple + excess beat
    if (maxChromaBeatPeak >= 5.2) {
      moireScore = clamp(0.55 * beatPeakScore + 0.25 * excessScore + 0.2 * rippleScore, 0, 1);
    } else if (chromaToLumaRipple >= 0.68) {
      moireScore = clamp(0.55 * rippleScore + 0.25 * excessScore, 0, 0.72);
    }
  }

  // Screen-vs-Print distinction
  blueSubpixelRatios.sort((a, b) => a - b);
  const blueSubpixelRatio =
    blueSubpixelRatios.length > 0 ? quantileSorted(blueSubpixelRatios, 0.5) : 0;

  let screenScore = 0;
  if (activePatches > 0) {
    const axialScore = clamp((maxAxialGridRatio - 6.0) / 10.0, 0, 1);
    const multiPatchAxial =
      activePatches >= 3
        ? clamp(patchesWithAxialGrid / 2, 0.4, 1)
        : patchesWithAxialGrid > 0
          ? 0.85
          : 0;
    const blueSubpixelBonus = clamp((blueSubpixelRatio - 1.35) / 0.8, 0, 1);
    const emissiveContrastBonus =
      tonal.metrics.blackFloorP02 < 10 && tonal.metrics.highlightCeilingP98 >= 245 ? 0.15 : 0;
    // Screen grids are strongly axis-aligned WITHOUT multi-angle CMYK rosettes
    const nonRosetteFactor = maxDistinctAngles >= 3 ? 0.35 : 1.0;
    if (maxAxialGridRatio >= 6.0) {
      screenScore = clamp(
        (0.68 * axialScore * multiPatchAxial + 0.22 * blueSubpixelBonus + emissiveContrastBonus) *
          nonRosetteFactor,
        0,
        1,
      );
    }
  }

  const printScore = clamp(
    0.58 * halftoneScore +
      0.24 * moireScore +
      0.18 * (halftoneScore >= 0.25 || moireScore >= 0.3 ? tonal.metrics.score : 0),
    0,
    1,
  );

  // Classify surface & likelihood tier.
  // Require multi-patch agreement (when >= 3 active patches) and either a genuine multi-angle
  // CMYK rosette or corroborating chroma/tonal evidence before escalating to `likely-print-recapture`
  // so single-patch textures or monochrome 2-axis woven canvas/fabrics cap at `possible-print-or-screen`.
  let surfaceClassification: RecaptureSurfaceClassification = "none";
  let likelihoodTier: RecaptureLikelihoodTier = "none";

  const hasMultiPatchSupport =
    activePatches >= 3 ? patchesWithRosette >= 2 : patchesWithRosette >= 1;
  const hasCmykChromaRosette =
    maxDistinctAngles >= 3 && (maxChromaPeak >= 4.5 || maxChromaLumaAngleOffsetDeg >= 12);
  // Require genuine multi-angle print separation (3+ rosette orientations OR >=12 deg chroma-vs-luma
  // screen offset) to distinguish offset CMYK prints from 2-axis zero-offset grids such as woven oil
  // canvas, plaid fabric, or tilted matte anti-glare LCD screens (which cap at possible-print-or-screen).
  const hasPrintSurfaceDistinction =
    hasCmykChromaRosette || maxDistinctAngles >= 3 || maxChromaLumaAngleOffsetDeg >= 12;
  const strongPrintRosette =
    hasMultiPatchSupport &&
    halftoneScore >= 0.58 &&
    hasCmykChromaRosette &&
    (screenScore < halftoneScore * 0.9 || maxDistinctAngles >= 3);
  const corroboratedPrint =
    hasMultiPatchSupport &&
    hasPrintSurfaceDistinction &&
    halftoneScore >= 0.4 &&
    (moireScore >= 0.38 ||
      (tonal.metrics.score >= 0.48 && (moireScore >= 0.22 || maxChromaPeak >= 4.5))) &&
    screenScore < 0.65;
  const strongScreen = screenScore >= 0.52 && screenScore > halftoneScore + 0.12;
  const possibleRecapture =
    halftoneScore >= 0.32 ||
    moireScore >= 0.52 ||
    screenScore >= 0.45 ||
    (halftoneScore >= 0.24 && (moireScore >= 0.3 || tonal.metrics.score >= 0.5));

  if (strongPrintRosette || corroboratedPrint) {
    likelihoodTier = "likely-print-recapture";
    surfaceClassification = "likely-print";
  } else if (strongScreen) {
    likelihoodTier = "possible-print-or-screen";
    surfaceClassification = "likely-screen";
  } else if (possibleRecapture) {
    likelihoodTier = "possible-print-or-screen";
    surfaceClassification =
      hasPrintSurfaceDistinction && halftoneScore >= screenScore + 0.15
        ? "likely-print"
        : screenScore >= halftoneScore + 0.15
          ? "likely-screen"
          : "ambiguous-print-or-screen";
  }

  // Plain-English indicators
  const halftoneIndicator: RecaptureIndicator =
    activePatches === 0
      ? {
          id: "halftone-rosette",
          label: "Halftone screen / rosette (2D FFT)",
          status: "inconclusive",
          score: 0,
          summary:
            "Image is too small or uniform to inspect native-resolution halftone frequencies.",
        }
      : halftoneScore >= 0.48
        ? {
            id: "halftone-rosette",
            label: "Halftone screen / rosette (2D FFT)",
            status: "elevated",
            score: roundMetric(halftoneScore, 3),
            summary: `Angled multi-axis periodic screen detected (${maxDistinctAngles} orientations across ${patchesWithRosette}/${activePatches} patches; 2nd-axis ${maxCombinedSecondAxis.toFixed(1)}× bg) — consistent with halftone printing.`,
          }
        : {
            id: "halftone-rosette",
            label: "Halftone screen / rosette (2D FFT)",
            status: "typical",
            score: roundMetric(halftoneScore, 3),
            summary:
              maxDistinctAngles === 1
                ? "Only single-direction periodic stripes found (1D texture, not a 2D halftone rosette)."
                : "No angled 2D halftone rosette detected across native-resolution patches.",
          };

  const moireIndicator: RecaptureIndicator =
    activePatches === 0
      ? {
          id: "chroma-moire",
          label: "Chroma moire & beat energy",
          status: "inconclusive",
          score: 0,
          summary: "Image is too small or uniform to measure chroma moire energy.",
        }
      : moireScore >= 0.45
        ? {
            id: "chroma-moire",
            label: "Chroma moire & beat energy",
            status: "elevated",
            score: roundMetric(moireScore, 3),
            summary: `Elevated chroma beat periodicity (${maxChromaBeatPeak.toFixed(1)}× bg; chroma/luma ripple ${chromaToLumaRipple.toFixed(2)}) — typical of camera-vs-print or display moire.`,
          }
        : {
            id: "chroma-moire",
            label: "Chroma moire & beat energy",
            status: "typical",
            score: roundMetric(moireScore, 3),
            summary: `Normal chroma-to-luma high-frequency balance (ripple ratio ${chromaToLumaRipple.toFixed(2)}).`,
          };

  const screenIndicator: RecaptureIndicator =
    activePatches === 0
      ? {
          id: "screen-grid",
          label: "Display pixel grid (Screen vs Print)",
          status: "inconclusive",
          score: 0,
          summary: "Image is too small or uniform to check for electronic display pixel grids.",
        }
      : screenScore >= 0.48
        ? {
            id: "screen-grid",
            label: "Display pixel grid (Screen vs Print)",
            status: "elevated",
            score: roundMetric(screenScore, 3),
            summary: `Axis-aligned display grid detected (${maxAxialGridRatio.toFixed(1)}× bg; blue/green HF ratio ${blueSubpixelRatio.toFixed(2)}) — points toward a photographed monitor or phone screen.`,
          }
        : {
            id: "screen-grid",
            label: "Display pixel grid (Screen vs Print)",
            status: "typical",
            score: roundMetric(screenScore, 3),
            summary: "No strong axis-aligned LCD/OLED pixel grid detected.",
          };

  let screenVsPrintNote: string;
  if (surfaceClassification === "likely-print") {
    screenVsPrintNote =
      "Angled multi-axis halftone periodicity and ink tonal cues favor a printed paper surface over an axis-aligned RGB electronic display.";
  } else if (surfaceClassification === "likely-screen") {
    screenVsPrintNote =
      "Strong axis-aligned pixel-grid spikes (without a multi-angle CMYK rosette) favor a photographed electronic screen (LCD/OLED) rather than an offset-printed poster.";
  } else if (surfaceClassification === "ambiguous-print-or-screen") {
    screenVsPrintNote =
      "Periodic recapture or chroma moire cues were found, but they do not cleanly separate a printed poster from a photographed display or fine fabric grid.";
  } else {
    screenVsPrintNote =
      "No clear printed-halftone rosette or electronic screen pixel grid stood out in native-resolution patches.";
  }

  let summary: string;
  if (likelihoodTier === "likely-print-recapture") {
    summary =
      "Likely photograph of a printed surface (poster, flyer, or magazine): angled halftone screen periodicity and corroborating print/moire cues were detected across native-resolution patches.";
  } else if (likelihoodTier === "possible-print-or-screen") {
    summary =
      surfaceClassification === "likely-screen"
        ? "Possible photograph of an electronic display: axis-aligned pixel-grid periodicity was detected."
        : "Possible print or screen recapture: moderate halftone or chroma moire cues were detected, though fine textures or displays can also cause them.";
  } else {
    summary =
      "No strong print or screen recapture cues detected. Note that out-of-focus photos, distant shots, or heavily compressed uploads can still erase halftone dots.";
  }

  if (maxJpegAxialRatio >= 6.0) {
    limitations.push(
      "Strong JPEG 8×8 block harmonics were detected and excluded from halftone scoring; heavy JPEG recompression can also mask fine print dots.",
    );
  }
  if (!usedPreExtractedNativePatches && (width < 512 || height < 512)) {
    limitations.push(
      `Analyzed at ${width}×${height} px; downscaled or low-resolution photos often lose camera-resolved halftone dot detail.`,
    );
  }

  const elapsed = (typeof performance !== "undefined" ? performance.now() : Date.now()) - started;

  return {
    likelihoodTier,
    surfaceClassification,
    screenVsPrintNote,
    summary,
    metrics: {
      width,
      height,
      patchSize,
      activePatches,
      halftone: {
        rosetteScore: roundMetric(halftoneScore, 3),
        lumaPeakRatio: roundMetric(maxLumaPeak, 3),
        chromaPeakRatio: roundMetric(maxChromaPeak, 3),
        maxDistinctAngles,
        patchesWithRosette,
        chromaLumaAngleOffsetDeg: roundMetric(maxChromaLumaAngleOffsetDeg, 1),
        frequencyConsistency: roundMetric(frequencyConsistency, 3),
        jpegAxialSuppressionRatio: roundMetric(maxJpegAxialRatio, 3),
      },
      moire: {
        score: roundMetric(moireScore, 3),
        chromaBeatPeakRatio: roundMetric(maxChromaBeatPeak, 3),
        chromaToLumaRipple: roundMetric(chromaToLumaRipple, 3),
        chromaExcessPeakRatio: roundMetric(maxChromaExcessPeak, 3),
      },
      tonalIllumination: tonal.metrics,
      screenVsPrint: {
        screenScore: roundMetric(screenScore, 3),
        printScore: roundMetric(printScore, 3),
        axialGridPeakRatio: roundMetric(maxAxialGridRatio, 3),
        blueSubpixelRatio: roundMetric(blueSubpixelRatio, 3),
        classification: surfaceClassification,
      },
      patches,
      durationMs: Math.max(0, Math.round(finite(elapsed, 0))),
    },
    indicators: [halftoneIndicator, moireIndicator, tonal.indicator, screenIndicator],
    limitations,
  };
}

/* ==========================================================================
   4. Lightweight Automatic Poster Quadrilateral Detector
   ========================================================================== */

type HoughLine = {
  thetaRad: number;
  thetaDeg: number;
  rho: number;
  nx: number;
  ny: number;
  votes: number;
};

function intersectLines(a: HoughLine, b: HoughLine): Point2D | null {
  const det = a.nx * b.ny - a.ny * b.nx;
  if (Math.abs(det) < 1e-6) return null;
  const x = (a.rho * b.ny - a.ny * b.rho) / det;
  const y = (a.nx * b.rho - a.rho * b.nx) / det;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

function downsampleForQuad(
  buffer: RasterBuffer,
  maxEdge: number,
): { w: number; h: number; y: Float32Array; cb: Float32Array; cr: Float32Array } {
  const { width, height, data } = buffer;
  const longest = Math.max(width, height);
  const scale = longest > maxEdge ? maxEdge / longest : 1;
  const w = Math.max(16, Math.round(width * scale));
  const h = Math.max(16, Math.round(height * scale));

  const yOut = new Float32Array(w * h);
  const cbOut = new Float32Array(w * h);
  const crOut = new Float32Array(w * h);

  const sxStep = width / w;
  const syStep = height / h;

  for (let dy = 0; dy < h; dy += 1) {
    const sy0 = Math.floor(dy * syStep);
    const sy1 = Math.max(sy0 + 1, Math.min(height, Math.floor((dy + 1) * syStep)));
    const stepY = Math.max(1, Math.floor((sy1 - sy0) / 4));
    for (let dx = 0; dx < w; dx += 1) {
      const sx0 = Math.floor(dx * sxStep);
      const sx1 = Math.max(sx0 + 1, Math.min(width, Math.floor((dx + 1) * sxStep)));
      const stepX = Math.max(1, Math.floor((sx1 - sx0) / 4));

      let sumY = 0;
      let sumCb = 0;
      let sumCr = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy += stepY) {
        const rowOff = sy * width;
        for (let sx = sx0; sx < sx1; sx += stepX) {
          const p = (rowOff + sx) * 4;
          const r = data[p]!;
          const g = data[p + 1]!;
          const b = data[p + 2]!;
          sumY += 0.299 * r + 0.587 * g + 0.114 * b;
          sumCb += -0.168736 * r - 0.331264 * g + 0.5 * b;
          sumCr += 0.5 * r - 0.418688 * g - 0.081312 * b;
          count += 1;
        }
      }
      const inv = count > 0 ? 1 / count : 0;
      const idx = dy * w + dx;
      yOut[idx] = sumY * inv;
      cbOut[idx] = sumCb * inv;
      crOut[idx] = sumCr * inv;
    }
  }

  return { w, h, y: yOut, cb: cbOut, cr: crOut };
}

function blur3x3(plane: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const yPrev = Math.max(0, y - 1) * w;
    const yCurr = y * w;
    const yNext = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x += 1) {
      const xPrev = Math.max(0, x - 1);
      const xNext = Math.min(w - 1, x + 1);
      out[yCurr + x] =
        (plane[yPrev + xPrev]! +
          2 * plane[yPrev + x]! +
          plane[yPrev + xNext]! +
          2 * plane[yCurr + xPrev]! +
          4 * plane[yCurr + x]! +
          2 * plane[yCurr + xNext]! +
          plane[yNext + xPrev]! +
          2 * plane[yNext + x]! +
          plane[yNext + xNext]!) /
        16;
    }
  }
  return out;
}

/**
 * Evaluates how strongly gradient-aligned edges support segment `a -> b`.
 * Returns fraction in `[0..1]`.
 */
function measureSegmentSupport(
  a: Point2D,
  b: Point2D,
  edgeMag: Float32Array,
  gradX: Float32Array,
  gradY: Float32Array,
  w: number,
  h: number,
  edgeThresh: number,
): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 8) return 0;

  // Segment normal unit vector
  const nx = -dy / len;
  const ny = dx / len;
  const steps = Math.max(16, Math.min(64, Math.round(len)));
  let hits = 0;

  // Skip 6% near corners where corner blur weakens gradients
  for (let i = 1; i < steps; i += 1) {
    const t = 0.05 + (0.9 * i) / steps;
    const px = a.x + dx * t;
    const py = a.y + dy * t;
    let supported = false;

    for (let off = -2; off <= 2; off += 1) {
      const sx = Math.round(px + nx * off);
      const sy = Math.round(py + ny * off);
      if (sx <= 0 || sx >= w - 1 || sy <= 0 || sy >= h - 1) continue;
      const idx = sy * w + sx;
      const m = edgeMag[idx]!;
      if (m < edgeThresh) continue;
      const gx = gradX[idx]!;
      const gy = gradY[idx]!;
      const gLen = Math.hypot(gx, gy);
      if (gLen > 1e-4 && Math.abs((gx * nx + gy * ny) / gLen) >= 0.78) {
        supported = true;
        break;
      }
    }
    if (supported) hits += 1;
  }

  return hits / Math.max(1, steps - 1);
}

/**
 * Sub-pixel weighted PCA line fit along segment `a -> b` using gradient-aligned edge points.
 */
function refineSegmentLine(
  a: Point2D,
  b: Point2D,
  edgeMag: Float32Array,
  gradX: Float32Array,
  gradY: Float32Array,
  w: number,
  h: number,
  edgeThresh: number,
): HoughLine | null {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 10) return null;
  const initNx = -dy / len;
  const initNy = dx / len;

  const ptsX: number[] = [];
  const ptsY: number[] = [];
  const ptsW: number[] = [];
  const steps = Math.max(20, Math.round(len));

  for (let i = 1; i < steps; i += 1) {
    const t = 0.06 + (0.88 * i) / steps;
    const px = a.x + dx * t;
    const py = a.y + dy * t;

    let bestMag = 0;
    let bestX = 0;
    let bestY = 0;
    for (let off = -2; off <= 2; off += 1) {
      const sx = Math.round(px + initNx * off);
      const sy = Math.round(py + initNy * off);
      if (sx <= 0 || sx >= w - 1 || sy <= 0 || sy >= h - 1) continue;
      const idx = sy * w + sx;
      const m = edgeMag[idx]!;
      if (m < edgeThresh || m <= bestMag) continue;
      const gx = gradX[idx]!;
      const gy = gradY[idx]!;
      const gLen = Math.hypot(gx, gy);
      if (gLen > 1e-4 && Math.abs((gx * initNx + gy * initNy) / gLen) >= 0.8) {
        bestMag = m;
        bestX = sx;
        bestY = sy;
      }
    }
    if (bestMag > 0) {
      ptsX.push(bestX);
      ptsY.push(bestY);
      ptsW.push(bestMag);
    }
  }

  if (ptsX.length < 8) return null;

  let sumW = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < ptsX.length; i += 1) {
    const wt = ptsW[i]!;
    sumW += wt;
    mx += wt * ptsX[i]!;
    my += wt * ptsY[i]!;
  }
  mx /= sumW;
  my /= sumW;

  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (let i = 0; i < ptsX.length; i += 1) {
    const wt = ptsW[i]!;
    const ux = ptsX[i]! - mx;
    const uy = ptsY[i]! - my;
    sxx += wt * ux * ux;
    syy += wt * uy * uy;
    sxy += wt * ux * uy;
  }

  // Major eigenvector angle (direction along the line) -> normal is perpendicular
  const phi = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let nx = -Math.sin(phi);
  let ny = Math.cos(phi);
  let rho = nx * mx + ny * my;
  if (rho < 0) {
    nx = -nx;
    ny = -ny;
    rho = -rho;
  }
  let thetaRad = Math.atan2(ny, nx);
  if (thetaRad < 0) thetaRad += Math.PI;
  const thetaDeg = (thetaRad * 180) / Math.PI;

  return { thetaRad, thetaDeg, rho, nx, ny, votes: sumW };
}

/**
 * Lightweight automatic quadrilateral detector for a framed or printed poster
 * inside a photograph. Returns normalized `[0..1]` corners `[TL, TR, BR, BL]`
 * with confidence and `detected: boolean`, cleanly falling back to `FULL_FRAME_QUAD`
 * when the poster already fills the frame or no clean 4-sided quad exists.
 */
export function detectPosterQuad(
  buffer: RasterBuffer,
  options: DetectPosterQuadOptions = {},
): PosterQuadDetection {
  const fallback = (reason: string, confidence = 0): PosterQuadDetection => ({
    detected: false,
    quad: FULL_FRAME_QUAD,
    confidence: roundMetric(clamp(confidence, 0, 1), 3),
    areaFraction: 1,
    sideSupport: [0, 0, 0, 0],
    fallbackReason: reason,
  });

  if (!isValidRaster(buffer) || buffer.width < 48 || buffer.height < 48) {
    return fallback("Image is too small (< 48 px) for automatic poster quadrilateral detection.");
  }

  const maxWorkingEdge = clamp(Math.round(options.maxWorkingEdge ?? 240), 96, 360);
  const minAreaFraction = clamp(options.minAreaFraction ?? 0.12, 0.05, 0.5);
  const maxAreaFraction = clamp(options.maxAreaFraction ?? 0.93, 0.7, 0.98);
  const minConfidence = clamp(options.minConfidence ?? 0.56, 0.3, 0.95);

  const ds = downsampleForQuad(buffer, maxWorkingEdge);
  const { w, h } = ds;
  const ySmooth = blur3x3(ds.y, w, h);
  const cbSmooth = blur3x3(ds.cb, w, h);
  const crSmooth = blur3x3(ds.cr, w, h);

  // Composite color + luma Sobel gradients
  const edgeMag = new Float32Array(w * h);
  const gradX = new Float32Array(w * h);
  const gradY = new Float32Array(w * h);
  const magSamples: number[] = [];

  for (let y = 1; y < h - 1; y += 1) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x += 1) {
      const gxY =
        -ySmooth[r0 + x - 1]! +
        ySmooth[r0 + x + 1]! -
        2 * ySmooth[r1 + x - 1]! +
        2 * ySmooth[r1 + x + 1]! -
        ySmooth[r2 + x - 1]! +
        ySmooth[r2 + x + 1]!;
      const gyY =
        -ySmooth[r0 + x - 1]! -
        2 * ySmooth[r0 + x]! -
        ySmooth[r0 + x + 1]! +
        ySmooth[r2 + x - 1]! +
        2 * ySmooth[r2 + x]! +
        ySmooth[r2 + x + 1]!;

      const gxCb =
        -cbSmooth[r0 + x - 1]! +
        cbSmooth[r0 + x + 1]! -
        2 * cbSmooth[r1 + x - 1]! +
        2 * cbSmooth[r1 + x + 1]! -
        cbSmooth[r2 + x - 1]! +
        cbSmooth[r2 + x + 1]!;
      const gyCb =
        -cbSmooth[r0 + x - 1]! -
        2 * cbSmooth[r0 + x]! -
        cbSmooth[r0 + x + 1]! +
        cbSmooth[r2 + x - 1]! +
        2 * cbSmooth[r2 + x]! +
        cbSmooth[r2 + x + 1]!;

      const gxCr =
        -crSmooth[r0 + x - 1]! +
        crSmooth[r0 + x + 1]! -
        2 * crSmooth[r1 + x - 1]! +
        2 * crSmooth[r1 + x + 1]! -
        crSmooth[r2 + x - 1]! +
        crSmooth[r2 + x + 1]!;
      const gyCr =
        -crSmooth[r0 + x - 1]! -
        2 * crSmooth[r0 + x]! -
        crSmooth[r0 + x + 1]! +
        crSmooth[r2 + x - 1]! +
        2 * crSmooth[r2 + x]! +
        crSmooth[r2 + x + 1]!;

      const mY = Math.hypot(gxY, gyY);
      const mCb = Math.hypot(gxCb, gyCb) * 1.35;
      const mCr = Math.hypot(gxCr, gyCr) * 1.35;

      let gx = gxY;
      let gy = gyY;
      let m = mY;
      if (mCb > m) {
        m = mCb;
        gx = gxCb;
        gy = gyCb;
      }
      if (mCr > m) {
        m = mCr;
        gx = gxCr;
        gy = gyCr;
      }

      const idx = r1 + x;
      edgeMag[idx] = m;
      gradX[idx] = gx;
      gradY[idx] = gy;
      if (m > 0) magSamples.push(m);
    }
  }

  if (magSamples.length < 32) {
    return fallback("Image has too few visible edges to detect a poster boundary.");
  }

  magSamples.sort((a, b) => a - b);
  const p88 = quantileSorted(magSamples, 0.88);
  const p95 = quantileSorted(magSamples, 0.95);

  if (p95 < 20) {
    return fallback("No strong contrast border detected (low-contrast or uniform image).");
  }

  // Precompute trig tables for Gradient-guided Hough Transform (theta in [0..179] deg)
  const maxRho = Math.ceil(Math.hypot(w, h));
  const rhoBins = 2 * maxRho + 1;
  const thetaBins = 180;
  const cosTable = new Float64Array(thetaBins);
  const sinTable = new Float64Array(thetaBins);
  for (let t = 0; t < thetaBins; t += 1) {
    const rad = (t * Math.PI) / 180;
    cosTable[t] = Math.cos(rad);
    sinTable[t] = Math.sin(rad);
  }

  type QuadCandidate = {
    quadWork: PosterQuad;
    score: number;
    areaFraction: number;
    sideSupport: [number, number, number, number];
    supportThresh: number;
  };

  type QuadPassParams = {
    edgeThresh: number;
    supportThresh: number;
    maxLines: number;
    minSideReq: number;
    meanSideReq: number;
    maxExtRatio: number;
    maxHighExtSides: number;
    minStep: number;
    minSignCons: number;
    minScoreReq: number;
  };

  const runQuadPass = (params: QuadPassParams): QuadCandidate | null => {
    const accum = new Float32Array(thetaBins * rhoBins);
    const borderSkip = 2;

    for (let y = borderSkip; y < h - borderSkip; y += 1) {
      const rowOff = y * w;
      for (let x = borderSkip; x < w - borderSkip; x += 1) {
        const idx = rowOff + x;
        const m = edgeMag[idx]!;
        if (m < params.edgeThresh) continue;

        // 1D non-maximum suppression along gradient normal
        const gx = gradX[idx]!;
        const gy = gradY[idx]!;
        const gLen = Math.hypot(gx, gy);
        if (gLen < 1e-4) continue;
        const ux = Math.round(gx / gLen);
        const uy = Math.round(gy / gLen);
        const mPrev = edgeMag[(y - uy) * w + (x - ux)]!;
        const mNext = edgeMag[(y + uy) * w + (x + ux)]!;
        if (m < mPrev || m < mNext) continue;

        let deg = Math.round((Math.atan2(gy, gx) * 180) / Math.PI);
        if (deg < 0) deg += 180;
        if (deg >= 180) deg -= 180;

        // Cap individual pixel weight so high-contrast interior text/glare cannot overpower subtle outer sheet edges
        const vote = Math.min(2.0, m / Math.max(params.edgeThresh, 1));
        for (let d = -4; d <= 4; d += 1) {
          const t = (deg + d + 180) % 180;
          const r = Math.round(x * cosTable[t]! + y * sinTable[t]!) + maxRho;
          if (r >= 0 && r < rhoBins) {
            accum[t * rhoBins + r] = accum[t * rhoBins + r]! + vote;
          }
        }
      }
    }

    const minVotes = Math.max(12, Math.min(w, h) * 0.16);
    const rawLines: HoughLine[] = [];
    for (let t = 0; t < thetaBins; t += 1) {
      const base = t * rhoBins;
      for (let r = 1; r < rhoBins - 1; r += 1) {
        const v = accum[base + r]!;
        if (v < minVotes) continue;
        if (v >= accum[base + r - 1]! && v >= accum[base + r + 1]!) {
          const rho = r - maxRho;
          const rad = (t * Math.PI) / 180;
          rawLines.push({
            thetaRad: rad,
            thetaDeg: t,
            rho,
            nx: cosTable[t]!,
            ny: sinTable[t]!,
            votes: v,
          });
        }
      }
    }

    rawLines.sort((a, b) => b.votes - a.votes);

    const rhoSep = Math.max(7, Math.round(Math.min(w, h) * 0.045));
    const candidateLines: HoughLine[] = [];
    for (const line of rawLines) {
      if (candidateLines.length >= params.maxLines) break;
      const duplicate = candidateLines.some((existing) => {
        const angDiff = angularDiffMod180Deg(existing.thetaDeg, line.thetaDeg);
        if (angDiff > 10) return false;
        const rawDiff = Math.abs(existing.thetaDeg - line.thetaDeg);
        const effectiveRho = rawDiff > 90 ? -line.rho : line.rho;
        return Math.abs(existing.rho - effectiveRho) <= rhoSep;
      });
      if (!duplicate) {
        candidateLines.push(line);
      }
    }

    if (candidateLines.length < 4) return null;

    const imgArea = w * h;
    const marginPx = Math.max(3, Math.round(Math.min(w, h) * 0.02));
    const minEdgePx = Math.min(w, h) * 0.2;
    const probeDist = Math.max(3, Math.round(Math.min(w, h) * 0.028));

    let passBest: QuadCandidate | null = null;
    const nLines = candidateLines.length;

    for (let i = 0; i < nLines; i += 1) {
      const la1 = candidateLines[i]!;
      for (let j = i + 1; j < nLines; j += 1) {
        const la2 = candidateLines[j]!;
        if (angularDiffMod180Deg(la1.thetaDeg, la2.thetaDeg) > 32) continue;

        for (let k = i + 1; k < nLines; k += 1) {
          if (k === j) continue;
          const lb1 = candidateLines[k]!;
          const crossAngle1 = angularDiffMod180Deg(la1.thetaDeg, lb1.thetaDeg);
          if (crossAngle1 < 42 || crossAngle1 > 138) continue;

          for (let m = k + 1; m < nLines; m += 1) {
            if (m === j) continue;
            const lb2 = candidateLines[m]!;
            if (angularDiffMod180Deg(lb1.thetaDeg, lb2.thetaDeg) > 32) continue;
            const crossAngle2 = angularDiffMod180Deg(la2.thetaDeg, lb2.thetaDeg);
            if (crossAngle2 < 42 || crossAngle2 > 138) continue;

            const p0 = intersectLines(la1, lb1);
            const p1 = intersectLines(la1, lb2);
            const p2 = intersectLines(la2, lb2);
            const p3 = intersectLines(la2, lb1);
            if (!p0 || !p1 || !p2 || !p3) continue;

            const rawPts: [Point2D, Point2D, Point2D, Point2D] = [p0, p1, p2, p3];
            if (
              rawPts.some(
                (pt) =>
                  pt.x < -marginPx ||
                  pt.x > w - 1 + marginPx ||
                  pt.y < -marginPx ||
                  pt.y > h - 1 + marginPx,
              )
            ) {
              continue;
            }

            const ordered = orderQuadCorners(rawPts);
            const check = validatePosterQuad(ordered);
            if (!check.valid || check.orientation !== "cw") continue;

            const areaFraction = check.area / imgArea;
            if (areaFraction < minAreaFraction || areaFraction > maxAreaFraction) continue;

            const eTop = Math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y);
            const eRight = Math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y);
            const eBot = Math.hypot(ordered[3].x - ordered[2].x, ordered[3].y - ordered[2].y);
            const eLeft = Math.hypot(ordered[0].x - ordered[3].x, ordered[0].y - ordered[3].y);

            if (Math.min(eTop, eRight, eBot, eLeft) < minEdgePx) continue;
            if (Math.min(eTop, eBot) / Math.max(eTop, eBot) < 0.42) continue;
            if (Math.min(eLeft, eRight) / Math.max(eLeft, eRight) < 0.42) continue;
            const aspect = (eTop + eBot) / Math.max(1, eLeft + eRight);
            if (aspect < 0.25 || aspect > 4.0) continue;

            let badAngle = false;
            for (let c = 0; c < 4; c += 1) {
              const prev = ordered[(c + 3) % 4]!;
              const curr = ordered[c]!;
              const next = ordered[(c + 1) % 4]!;
              const v1x = prev.x - curr.x;
              const v1y = prev.y - curr.y;
              const v2x = next.x - curr.x;
              const v2y = next.y - curr.y;
              const cosA = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y));
              if (!Number.isFinite(cosA) || Math.abs(cosA) > 0.72) {
                badAngle = true;
                break;
              }
            }
            if (badAngle) continue;

            const s0 = measureSegmentSupport(
              ordered[0],
              ordered[1],
              edgeMag,
              gradX,
              gradY,
              w,
              h,
              params.supportThresh,
            );
            const s1 = measureSegmentSupport(
              ordered[1],
              ordered[2],
              edgeMag,
              gradX,
              gradY,
              w,
              h,
              params.supportThresh,
            );
            const s2 = measureSegmentSupport(
              ordered[2],
              ordered[3],
              edgeMag,
              gradX,
              gradY,
              w,
              h,
              params.supportThresh,
            );
            const s3 = measureSegmentSupport(
              ordered[3],
              ordered[0],
              edgeMag,
              gradX,
              gradY,
              w,
              h,
              params.supportThresh,
            );

            const minSide = Math.min(s0, s1, s2, s3);
            const meanSide = 0.25 * (s0 + s1 + s2 + s3);
            if (minSide < params.minSideReq || meanSide < params.meanSideReq) continue;

            // Reject repeating architectural/brick/tile/ceiling grids whose straight lines
            // continue strongly past the 4 corners, and require real sheet-vs-surround contrast.
            const cx = 0.25 * (ordered[0].x + ordered[1].x + ordered[2].x + ordered[3].x);
            const cy = 0.25 * (ordered[0].y + ordered[1].y + ordered[2].y + ordered[3].y);

            let extRatioSum = 0;
            let extRatioCount = 0;
            let highExtSides = 0;
            let stepSum = 0;
            let signConsSum = 0;
            let contrastSides = 0;

            for (let side = 0; side < 4; side += 1) {
              const pa = ordered[side]!;
              const pb = ordered[(side + 1) % 4]!;
              const sdx = pb.x - pa.x;
              const sdy = pb.y - pa.y;
              const slen = Math.hypot(sdx, sdy);
              if (slen < 1) continue;

              let nx = -sdy / slen;
              let ny = sdx / slen;
              const midX = 0.5 * (pa.x + pb.x);
              const midY = 0.5 * (pa.y + pb.y);
              if ((midX - cx) * nx + (midY - cy) * ny < 0) {
                nx = -nx;
                ny = -ny;
              }

              let inY = 0;
              let inCb = 0;
              let inCr = 0;
              let outY = 0;
              let outCb = 0;
              let outCr = 0;
              let pos = 0;
              let neg = 0;
              let cSamples = 0;

              for (let stepK = 1; stepK <= 10; stepK += 1) {
                const t = stepK / 11;
                const bx = pa.x + sdx * t;
                const by = pa.y + sdy * t;
                const ix = Math.round(bx - nx * probeDist);
                const iy = Math.round(by - ny * probeDist);
                const ox = Math.round(bx + nx * probeDist);
                const oy = Math.round(by + ny * probeDist);
                if (
                  ix < 0 ||
                  ix >= w ||
                  iy < 0 ||
                  iy >= h ||
                  ox < 0 ||
                  ox >= w ||
                  oy < 0 ||
                  oy >= h
                ) {
                  continue;
                }
                const iIdx = iy * w + ix;
                const oIdx = oy * w + ox;
                const yI = ySmooth[iIdx]!;
                const cbI = cbSmooth[iIdx]!;
                const crI = crSmooth[iIdx]!;
                const yO = ySmooth[oIdx]!;
                const cbO = cbSmooth[oIdx]!;
                const crO = crSmooth[oIdx]!;
                inY += yI;
                inCb += cbI;
                inCr += crI;
                outY += yO;
                outCb += cbO;
                outCr += crO;
                const dl = yI - yO;
                if (dl > 5) pos += 1;
                else if (dl < -5) neg += 1;
                cSamples += 1;
              }
              if (cSamples >= 3) {
                const dyMean = (inY - outY) / cSamples;
                const dcbMean = ((inCb - outCb) / cSamples) * 1.35;
                const dcrMean = ((inCr - outCr) / cSamples) * 1.35;
                stepSum += Math.hypot(dyMean, dcbMean, dcrMean);
                signConsSum += Math.max(pos, neg) / cSamples;
                contrastSides += 1;
              }

              const alignedPeakGrad = (px: number, py: number): number => {
                let bestG = -1;
                for (let off = -2; off <= 2; off += 1) {
                  const rx = Math.round(px + nx * off);
                  const ry = Math.round(py + ny * off);
                  if (rx < 1 || rx >= w - 1 || ry < 1 || ry >= h - 1) continue;
                  const idx = ry * w + rx;
                  const gm = edgeMag[idx]!;
                  const aligned =
                    gm >= 1e-4 && Math.abs((gradX[idx]! * nx + gradY[idx]! * ny) / gm) >= 0.72
                      ? gm
                      : 0;
                  if (aligned > bestG) bestG = aligned;
                }
                return bestG;
              };

              let segGradSum = 0;
              let segGradN = 0;
              for (let stepK = 1; stepK <= 12; stepK += 1) {
                const gVal = alignedPeakGrad(pa.x + (sdx * stepK) / 13, pa.y + (sdy * stepK) / 13);
                if (gVal >= 0) {
                  segGradSum += gVal;
                  segGradN += 1;
                }
              }
              let extGradSum = 0;
              let extGradN = 0;
              for (const tExt of [-0.26, -0.19, -0.12, -0.06, 1.06, 1.12, 1.19, 1.26]) {
                const gVal = alignedPeakGrad(pa.x + sdx * tExt, pa.y + sdy * tExt);
                if (gVal >= 0) {
                  extGradSum += gVal;
                  extGradN += 1;
                }
              }
              if (segGradN > 0 && extGradN >= 2) {
                const sRatio = extGradSum / extGradN / Math.max(segGradSum / segGradN, 1);
                extRatioSum += sRatio;
                extRatioCount += 1;
                if (sRatio > 0.5) highExtSides += 1;
              }
            }

            const meanExtRatio = extRatioCount > 0 ? extRatioSum / extRatioCount : 0;
            const meanStep = contrastSides > 0 ? stepSum / contrastSides : 0;
            const meanSignCons = contrastSides > 0 ? signConsSum / contrastSides : 0;

            if (meanExtRatio > params.maxExtRatio || highExtSides > params.maxHighExtSides)
              continue;
            if (
              contrastSides >= 3 &&
              (meanStep < params.minStep || (meanStep < 22 && meanSignCons < params.minSignCons))
            ) {
              continue;
            }

            const areaBonus = clamp((areaFraction - 0.12) / 0.55, 0, 1);
            const terminationBonus = clamp((params.maxExtRatio - meanExtRatio) / 0.34, 0, 1);
            const contrastBonus = clamp((meanStep - 8) / 36, 0, 1);
            const score =
              0.44 * meanSide +
              0.28 * minSide +
              0.12 * areaBonus +
              0.1 * terminationBonus +
              0.06 * contrastBonus;

            if (score >= params.minScoreReq && (!passBest || score > passBest.score)) {
              passBest = {
                quadWork: ordered,
                score,
                areaFraction,
                sideSupport: [s0, s1, s2, s3],
                supportThresh: params.supportThresh,
              };
            }
          }
        }
      }
    }

    return passBest;
  };

  // High-contrast edge pass with +/-2px corner-termination & sheet-contrast guards
  const standardEdgeThresh = Math.max(22, p88);
  const best: QuadCandidate | null =
    p95 >= 24
      ? runQuadPass({
          edgeThresh: standardEdgeThresh,
          supportThresh: Math.max(16, standardEdgeThresh * 0.65),
          maxLines: 20,
          minSideReq: 0.42,
          meanSideReq: 0.56,
          maxExtRatio: 0.42,
          maxHighExtSides: 1,
          minStep: 10,
          minSignCons: 0.58,
          minScoreReq: minConfidence,
        })
      : null;

  if (!best || best.score < minConfidence) {
    return fallback(
      "No clean four-sided poster boundary stood out from the scene; using full frame.",
      best?.score ?? 0,
    );
  }

  const supportThresh = best.supportThresh;

  // Sub-pixel weighted least-squares refinement along each of the 4 poster edges
  let finalWorkQuad = best.quadWork;
  const rTop = refineSegmentLine(
    best.quadWork[0],
    best.quadWork[1],
    edgeMag,
    gradX,
    gradY,
    w,
    h,
    supportThresh,
  );
  const rRight = refineSegmentLine(
    best.quadWork[1],
    best.quadWork[2],
    edgeMag,
    gradX,
    gradY,
    w,
    h,
    supportThresh,
  );
  const rBot = refineSegmentLine(
    best.quadWork[2],
    best.quadWork[3],
    edgeMag,
    gradX,
    gradY,
    w,
    h,
    supportThresh,
  );
  const rLeft = refineSegmentLine(
    best.quadWork[3],
    best.quadWork[0],
    edgeMag,
    gradX,
    gradY,
    w,
    h,
    supportThresh,
  );

  if (rTop && rRight && rBot && rLeft) {
    const cTL = intersectLines(rTop, rLeft);
    const cTR = intersectLines(rTop, rRight);
    const cBR = intersectLines(rBot, rRight);
    const cBL = intersectLines(rBot, rLeft);
    if (cTL && cTR && cBR && cBL) {
      const refined = orderQuadCorners([cTL, cTR, cBR, cBL]);
      const refinedCheck = validatePosterQuad(refined);
      if (refinedCheck.valid && refinedCheck.orientation === "cw") {
        // Accept refinement only if every corner stayed close to the coarse Hough corner
        const maxShift = Math.max(w, h) * 0.05;
        const closeEnough = refined.every(
          (pt, idx) =>
            Math.hypot(pt.x - best!.quadWork[idx]!.x, pt.y - best!.quadWork[idx]!.y) <= maxShift,
        );
        if (closeEnough) {
          finalWorkQuad = refined;
        }
      }
    }
  }

  // Convert working-grid pixel coordinates to normalized [0..1]
  const invMaxX = w > 1 ? 1 / (w - 1) : 1;
  const invMaxY = h > 1 ? 1 / (h - 1) : 1;
  const normalizedQuad: PosterQuad = [
    {
      x: roundMetric(clamp(finalWorkQuad[0].x * invMaxX, 0, 1), 4),
      y: roundMetric(clamp(finalWorkQuad[0].y * invMaxY, 0, 1), 4),
    },
    {
      x: roundMetric(clamp(finalWorkQuad[1].x * invMaxX, 0, 1), 4),
      y: roundMetric(clamp(finalWorkQuad[1].y * invMaxY, 0, 1), 4),
    },
    {
      x: roundMetric(clamp(finalWorkQuad[2].x * invMaxX, 0, 1), 4),
      y: roundMetric(clamp(finalWorkQuad[2].y * invMaxY, 0, 1), 4),
    },
    {
      x: roundMetric(clamp(finalWorkQuad[3].x * invMaxX, 0, 1), 4),
      y: roundMetric(clamp(finalWorkQuad[3].y * invMaxY, 0, 1), 4),
    },
  ];

  // If the detected quad essentially matches the full frame, return the clean full-frame fallback
  const nearFullFrame =
    normalizedQuad[0].x <= 0.025 &&
    normalizedQuad[0].y <= 0.025 &&
    normalizedQuad[1].x >= 0.975 &&
    normalizedQuad[1].y <= 0.025 &&
    normalizedQuad[2].x >= 0.975 &&
    normalizedQuad[2].y >= 0.975 &&
    normalizedQuad[3].x <= 0.025 &&
    normalizedQuad[3].y >= 0.975;

  if (nearFullFrame) {
    return fallback("Poster already fills the full frame.", best.score);
  }

  return {
    detected: true,
    quad: normalizedQuad,
    confidence: roundMetric(clamp(best.score, 0, 1), 3),
    areaFraction: roundMetric(best.areaFraction, 3),
    sideSupport: [
      roundMetric(best.sideSupport[0], 3),
      roundMetric(best.sideSupport[1], 3),
      roundMetric(best.sideSupport[2], 3),
      roundMetric(best.sideSupport[3], 3),
    ],
    fallbackReason: null,
  };
}
