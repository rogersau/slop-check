/**
 * Pure, deterministic channel, bit-plane, edge, and histogram forensic analyzers.
 *
 * Operates strictly on bounded derived RGBA pixel buffers — never mutates
 * original container bytes, never makes network requests, and never emits
 * NaN/Infinity.
 */

import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
  type RasterBuffer,
} from "./pixelForensics";

export const CHANNEL_FORENSICS_MAX_EDGE = MAX_ANALYSIS_LONG_EDGE;

export type ColorChannelId = "r" | "g" | "b" | "y" | "cb" | "cr";

export const COLOR_CHANNELS: readonly {
  id: ColorChannelId;
  shortLabel: string;
  label: string;
  hint: string;
}[] = [
  {
    id: "r",
    shortLabel: "R",
    label: "Red channel",
    hint: "Shows red light intensity; skin tones and warm highlights stand out clearly.",
  },
  {
    id: "g",
    shortLabel: "G",
    label: "Green channel",
    hint: "Carries the sharpest luminance detail in most camera sensors; look for blurred patches.",
  },
  {
    id: "b",
    shortLabel: "B",
    label: "Blue channel",
    hint: "Usually shows camera sensor noise and JPEG block seams most strongly.",
  },
  {
    id: "y",
    shortLabel: "Y",
    label: "Luminance (Y)",
    hint: "Pure brightness without colour — makes lighting direction and shadow mismatches obvious.",
  },
  {
    id: "cb",
    shortLabel: "Cb",
    label: "Blue-Yellow chroma (Cb)",
    hint: "Isolates blue/yellow colour information — pasted edits often leave blocky or colour-shifted edges.",
  },
  {
    id: "cr",
    shortLabel: "Cr",
    label: "Red-Green chroma (Cr)",
    hint: "Isolates red/green colour information — useful for spotting retouched skin or chroma fringing.",
  },
];

export type BitPlaneIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;

export const BIT_PLANE_INDICES: readonly BitPlaneIndex[] = [0, 1, 2, 3, 4, 5, 6, 7];

export type BitPlaneChannel = "rgb" | "r" | "g" | "b" | "luma";

export type ChannelPresentation = "grayscale" | "isolated";

export type ExtractChannelOptions = {
  /** `"grayscale"` (default) shows crisp monochrome intensity; `"isolated"` renders true colour/chroma planes. */
  presentation?: ChannelPresentation;
  /** Optional contrast gain around neutral 128 for Cb/Cr chroma channels (default 1; clamped to [1, 6]). */
  chromaGain?: number;
};

export type ChannelHistogramClipping = {
  /** Fraction of pixels with BT.601 luminance === 0 (crushed black). */
  shadowFraction: number;
  /** Fraction of pixels with BT.601 luminance === 255 (blown white). */
  highlightFraction: number;
  /** Fraction of pixels where at least one RGB channel === 0. */
  rgbShadowFraction: number;
  /** Fraction of pixels where at least one RGB channel === 255. */
  rgbHighlightFraction: number;
  /** Number of empty interior luminance bins between the darkest and brightest active bins. */
  interiorCombGaps: number;
  /** Span (maxActiveLuma - minActiveLuma) of active luminance levels in [0, 255]. */
  activeLumaSpan: number;
};

export type ChannelHistogram = {
  totalPixels: number;
  bins: {
    r: Uint32Array;
    g: Uint32Array;
    b: Uint32Array;
    luma: Uint32Array;
  };
  maxCount: {
    r: number;
    g: number;
    b: number;
    luma: number;
    rgb: number;
  };
  mean: {
    r: number;
    g: number;
    b: number;
    luma: number;
  };
  clipping: ChannelHistogramClipping;
};

export type BitPlaneStats = {
  bit: BitPlaneIndex;
  channel: BitPlaneChannel;
  /** Fraction of extracted bits equal to 1 in [0, 1]. */
  onesFraction: number;
  /** Fraction of adjacent horizontal/vertical pixel pairs that flip value in [0, 1]. */
  transitionRate: number;
};

export type SobelEdgeOptions = {
  /** Optional explicit multiplier on Sobel gradient magnitude (overrides adaptive p98 scaling when > 0). */
  gain?: number;
};

export type SobelEdgeResult = {
  raster: RasterBuffer;
  meanMagnitude: number;
  maxMagnitude: number;
  /** Fraction of pixels with strong normalized edge intensity (>= 160 / 255). */
  strongEdgeFraction: number;
};

export type PixelSample = {
  x: number;
  y: number;
  r: number;
  g: number;
  b: number;
  a: number;
  luma: number;
  hex: string;
};

function clampByte(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.round(value);
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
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

/**
 * Computes ITU-R BT.601 full-range luminance in [0, 255].
 */
export function rgbToLuma(r: number, g: number, b: number): number {
  return clampByte(0.299 * r + 0.587 * g + 0.114 * b);
}

/**
 * Computes ITU-R BT.601 full-range JPEG YCbCr values in [0, 255].
 */
export function rgbToYCbCr(r: number, g: number, b: number): { y: number; cb: number; cr: number } {
  const y = clampByte(0.299 * r + 0.587 * g + 0.114 * b);
  const cb = clampByte(128 - 0.168736 * r - 0.331264 * g + 0.5 * b);
  const cr = clampByte(128 + 0.5 * r - 0.418688 * g - 0.081312 * b);
  return { y, cb, cr };
}

/**
 * Formats an RGB triplet as an uppercase `#RRGGBB` hex string.
 */
export function formatRgbHex(r: number, g: number, b: number): string {
  const hr = clampByte(r).toString(16).padStart(2, "0");
  const hg = clampByte(g).toString(16).padStart(2, "0");
  const hb = clampByte(b).toString(16).padStart(2, "0");
  return `#${hr}${hg}${hb}`.toUpperCase();
}

/**
 * Reads a single pixel from a `RasterBuffer` without mutating it.
 * Coordinates are rounded and clamped into `[0, width-1] × [0, height-1]`.
 */
export function sampleRasterPixel(
  raster: RasterBuffer | null | undefined,
  x: number,
  y: number,
): PixelSample | null {
  if (!isValidRaster(raster)) return null;
  const px = clamp(Math.floor(Number.isFinite(x) ? x : 0), 0, raster.width - 1);
  const py = clamp(Math.floor(Number.isFinite(y) ? y : 0), 0, raster.height - 1);
  const offset = (py * raster.width + px) * 4;
  const r = raster.data[offset] ?? 0;
  const g = raster.data[offset + 1] ?? 0;
  const b = raster.data[offset + 2] ?? 0;
  const a = raster.data[offset + 3] ?? 255;
  return {
    x: px,
    y: py,
    r,
    g,
    b,
    a,
    luma: rgbToLuma(r, g, b),
    hex: formatRgbHex(r, g, b),
  };
}

/* ==========================================================================
   1. RGB + Luminance 256-Bin Histogram & Clipping Stats
   ========================================================================== */

export function computeChannelHistogram(raster: RasterBuffer): ChannelHistogram {
  const rBins = new Uint32Array(256);
  const gBins = new Uint32Array(256);
  const bBins = new Uint32Array(256);
  const lumaBins = new Uint32Array(256);

  if (!isValidRaster(raster)) {
    return {
      totalPixels: 0,
      bins: { r: rBins, g: gBins, b: bBins, luma: lumaBins },
      maxCount: { r: 0, g: 0, b: 0, luma: 0, rgb: 0 },
      mean: { r: 0, g: 0, b: 0, luma: 0 },
      clipping: {
        shadowFraction: 0,
        highlightFraction: 0,
        rgbShadowFraction: 0,
        rgbHighlightFraction: 0,
        interiorCombGaps: 0,
        activeLumaSpan: 0,
      },
    };
  }

  const totalPixels = raster.width * raster.height;
  const data = raster.data;

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumLuma = 0;
  let rgbShadowCount = 0;
  let rgbHighlightCount = 0;

  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const r = data[p] ?? 0;
    const g = data[p + 1] ?? 0;
    const b = data[p + 2] ?? 0;
    const luma = clampByte(0.299 * r + 0.587 * g + 0.114 * b);

    rBins[r] = (rBins[r] ?? 0) + 1;
    gBins[g] = (gBins[g] ?? 0) + 1;
    bBins[b] = (bBins[b] ?? 0) + 1;
    lumaBins[luma] = (lumaBins[luma] ?? 0) + 1;

    sumR += r;
    sumG += g;
    sumB += b;
    sumLuma += luma;

    if (r === 0 || g === 0 || b === 0) rgbShadowCount += 1;
    if (r === 255 || g === 255 || b === 255) rgbHighlightCount += 1;
  }

  let maxR = 0;
  let maxG = 0;
  let maxB = 0;
  let maxLuma = 0;
  let minActiveLuma = -1;
  let maxActiveLuma = -1;

  for (let i = 0; i < 256; i += 1) {
    const rc = rBins[i] ?? 0;
    const gc = gBins[i] ?? 0;
    const bc = bBins[i] ?? 0;
    const lc = lumaBins[i] ?? 0;
    if (rc > maxR) maxR = rc;
    if (gc > maxG) maxG = gc;
    if (bc > maxB) maxB = bc;
    if (lc > maxLuma) maxLuma = lc;
    if (lc > 0) {
      if (minActiveLuma === -1) minActiveLuma = i;
      maxActiveLuma = i;
    }
  }

  let interiorCombGaps = 0;
  const activeLumaSpan =
    minActiveLuma >= 0 && maxActiveLuma > minActiveLuma ? maxActiveLuma - minActiveLuma : 0;

  if (activeLumaSpan >= 16) {
    for (let i = minActiveLuma + 1; i < maxActiveLuma; i += 1) {
      if ((lumaBins[i] ?? 0) === 0) {
        interiorCombGaps += 1;
      }
    }
  }

  const shadowFraction = (lumaBins[0] ?? 0) / totalPixels;
  const highlightFraction = (lumaBins[255] ?? 0) / totalPixels;

  return {
    totalPixels,
    bins: { r: rBins, g: gBins, b: bBins, luma: lumaBins },
    maxCount: {
      r: maxR,
      g: maxG,
      b: maxB,
      luma: maxLuma,
      rgb: Math.max(maxR, maxG, maxB),
    },
    mean: {
      r: roundMetric(sumR / totalPixels, 2),
      g: roundMetric(sumG / totalPixels, 2),
      b: roundMetric(sumB / totalPixels, 2),
      luma: roundMetric(sumLuma / totalPixels, 2),
    },
    clipping: {
      shadowFraction: roundMetric(shadowFraction, 4),
      highlightFraction: roundMetric(highlightFraction, 4),
      rgbShadowFraction: roundMetric(rgbShadowCount / totalPixels, 4),
      rgbHighlightFraction: roundMetric(rgbHighlightCount / totalPixels, 4),
      interiorCombGaps,
      activeLumaSpan,
    },
  };
}

/**
 * Generates a single plain-English sentence explaining the image's tone distribution,
 * clipping spikes, or comb-like gaps without overclaiming authenticity or AI origin.
 */
export function buildHistogramCaption(histogram: ChannelHistogram): string {
  if (histogram.totalPixels <= 0) {
    return "Tone distribution is unavailable for this image; spikes at either edge mean clipped detail and comb-like gaps can reflect heavy edits.";
  }

  const { shadowFraction, highlightFraction, interiorCombGaps, activeLumaSpan } =
    histogram.clipping;
  const shadowPct = (shadowFraction * 100).toFixed(1);
  const highlightPct = (highlightFraction * 100).toFixed(1);

  if (shadowFraction >= 0.05 && highlightFraction >= 0.05) {
    return `Both dark shadows (${shadowPct}% at 0) and bright highlights (${highlightPct}% at 255) are clipped — edge spikes show lost detail from harsh lighting, screenshots, or heavy contrast edits.`;
  }
  if (highlightFraction >= 0.05) {
    return `Highlights clip at pure white (${highlightPct}% at 255) — tall spikes at the right edge show blown-out areas from bright backgrounds, screenshots, or pushed exposure.`;
  }
  if (shadowFraction >= 0.05) {
    return `Shadows clip at pure black (${shadowPct}% at 0) — tall spikes at the left edge show crushed dark areas from low light, black borders, or heavy contrast edits.`;
  }
  if (activeLumaSpan >= 32 && interiorCombGaps >= 12) {
    return `There are ${interiorCombGaps} empty tone levels ('combing') across the curve — comb-like gaps often appear after strong brightness stretching, posterization, or repeated re-saving.`;
  }
  return "Tones span without heavy edge clipping or severe gaps — spikes pinned to 0 or 255 mean lost shadow/highlight detail, while comb-like gaps can point to heavy tonal edits.";
}

/* ==========================================================================
   2. Single-Channel Extraction (R, G, B, Y, Cb, Cr)
   ========================================================================== */

export function extractColorChannel(
  raster: RasterBuffer,
  channel: ColorChannelId,
  options: ExtractChannelOptions = {},
): RasterBuffer {
  if (!isValidRaster(raster)) {
    return makeEmptyRaster(1, 1);
  }

  const presentation: ChannelPresentation = options.presentation ?? "grayscale";
  const chromaGain = clamp(options.chromaGain ?? 1, 1, 6);
  const { width, height, data } = raster;
  const totalPixels = width * height;
  const out = new Uint8ClampedArray(totalPixels * 4);

  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const r = data[p] ?? 0;
    const g = data[p + 1] ?? 0;
    const b = data[p + 2] ?? 0;

    if (presentation === "isolated") {
      switch (channel) {
        case "r":
          out[p] = r;
          out[p + 1] = 0;
          out[p + 2] = 0;
          out[p + 3] = 255;
          break;
        case "g":
          out[p] = 0;
          out[p + 1] = g;
          out[p + 2] = 0;
          out[p + 3] = 255;
          break;
        case "b":
          out[p] = 0;
          out[p + 1] = 0;
          out[p + 2] = b;
          out[p + 3] = 255;
          break;
        case "y": {
          const y = rgbToLuma(r, g, b);
          out[p] = y;
          out[p + 1] = y;
          out[p + 2] = y;
          out[p + 3] = 255;
          break;
        }
        case "cb": {
          const rawCb = -0.168736 * r - 0.331264 * g + 0.5 * b;
          const dCb = rawCb * chromaGain;
          out[p] = clampByte(128);
          out[p + 1] = clampByte(128 - 0.344136 * dCb);
          out[p + 2] = clampByte(128 + 1.772 * dCb);
          out[p + 3] = 255;
          break;
        }
        case "cr": {
          const rawCr = 0.5 * r - 0.418688 * g - 0.081312 * b;
          const dCr = rawCr * chromaGain;
          out[p] = clampByte(128 + 1.402 * dCr);
          out[p + 1] = clampByte(128 - 0.714136 * dCr);
          out[p + 2] = clampByte(128);
          out[p + 3] = 255;
          break;
        }
      }
      continue;
    }

    let v = 0;
    switch (channel) {
      case "r":
        v = r;
        break;
      case "g":
        v = g;
        break;
      case "b":
        v = b;
        break;
      case "y":
        v = rgbToLuma(r, g, b);
        break;
      case "cb": {
        const dCb = (-0.168736 * r - 0.331264 * g + 0.5 * b) * chromaGain;
        v = clampByte(128 + dCb);
        break;
      }
      case "cr": {
        const dCr = (0.5 * r - 0.418688 * g - 0.081312 * b) * chromaGain;
        v = clampByte(128 + dCr);
        break;
      }
    }

    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }

  return { width, height, data: out };
}

/* ==========================================================================
   3. Bit-Plane / LSB Extraction (bits 0..7)
   ========================================================================== */

function normalizeBitIndex(bit: number): BitPlaneIndex {
  const clamped = clamp(Math.round(bit), 0, 7);
  return clamped as BitPlaneIndex;
}

export function extractBitPlane(
  raster: RasterBuffer,
  bit: BitPlaneIndex,
  channel: BitPlaneChannel = "rgb",
): RasterBuffer {
  if (!isValidRaster(raster)) {
    return makeEmptyRaster(1, 1);
  }

  const safeBit = normalizeBitIndex(bit);
  const mask = 1 << safeBit;
  const { width, height, data } = raster;
  const totalPixels = width * height;
  const out = new Uint8ClampedArray(totalPixels * 4);

  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const r = data[p] ?? 0;
    const g = data[p + 1] ?? 0;
    const b = data[p + 2] ?? 0;

    if (channel === "rgb") {
      out[p] = (r & mask) !== 0 ? 255 : 0;
      out[p + 1] = (g & mask) !== 0 ? 255 : 0;
      out[p + 2] = (b & mask) !== 0 ? 255 : 0;
      out[p + 3] = 255;
    } else {
      let srcVal = 0;
      if (channel === "r") srcVal = r;
      else if (channel === "g") srcVal = g;
      else if (channel === "b") srcVal = b;
      else srcVal = rgbToLuma(r, g, b);

      const v = (srcVal & mask) !== 0 ? 255 : 0;
      out[p] = v;
      out[p + 1] = v;
      out[p + 2] = v;
      out[p + 3] = 255;
    }
  }

  return { width, height, data: out };
}

export function computeBitPlaneStats(
  raster: RasterBuffer,
  bit: BitPlaneIndex,
  channel: BitPlaneChannel = "luma",
): BitPlaneStats {
  const safeBit = normalizeBitIndex(bit);
  if (!isValidRaster(raster)) {
    return { bit: safeBit, channel, onesFraction: 0, transitionRate: 0 };
  }

  const mask = 1 << safeBit;
  const { width, height, data } = raster;
  const totalPixels = width * height;
  const bits = new Uint8Array(totalPixels);

  let ones = 0;
  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const r = data[p] ?? 0;
    const g = data[p + 1] ?? 0;
    const b = data[p + 2] ?? 0;
    let bitVal = 0;
    if (channel === "r") {
      bitVal = (r & mask) !== 0 ? 1 : 0;
    } else if (channel === "g") {
      bitVal = (g & mask) !== 0 ? 1 : 0;
    } else if (channel === "b") {
      bitVal = (b & mask) !== 0 ? 1 : 0;
    } else if (channel === "rgb") {
      // Combine R/G/B parity into a 3-bit state in [0..7] for transitions; count mean bit density for onesFraction.
      const rb = (r & mask) !== 0 ? 1 : 0;
      const gb = (g & mask) !== 0 ? 1 : 0;
      const bb = (b & mask) !== 0 ? 1 : 0;
      ones += rb + gb + bb;
      bits[i] = rb | (gb << 1) | (bb << 2);
      continue;
    } else {
      bitVal = (rgbToLuma(r, g, b) & mask) !== 0 ? 1 : 0;
    }
    ones += bitVal;
    bits[i] = bitVal;
  }

  let transitions = 0;
  let comparisons = 0;
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const cur = bits[row + x] ?? 0;
      if (x + 1 < width) {
        comparisons += 1;
        if (cur !== (bits[row + x + 1] ?? 0)) transitions += 1;
      }
      if (y + 1 < height) {
        comparisons += 1;
        if (cur !== (bits[row + width + x] ?? 0)) transitions += 1;
      }
    }
  }

  const denomOnes = channel === "rgb" ? totalPixels * 3 : totalPixels;
  return {
    bit: safeBit,
    channel,
    onesFraction: roundMetric(denomOnes > 0 ? ones / denomOnes : 0, 4),
    transitionRate: roundMetric(comparisons > 0 ? transitions / comparisons : 0, 4),
  };
}

/* ==========================================================================
   4. High-Contrast Sobel Edge Map
   ========================================================================== */

export function computeSobelEdges(
  raster: RasterBuffer,
  options: SobelEdgeOptions = {},
): SobelEdgeResult {
  if (!isValidRaster(raster)) {
    return {
      raster: makeEmptyRaster(1, 1),
      meanMagnitude: 0,
      maxMagnitude: 0,
      strongEdgeFraction: 0,
    };
  }

  const { width, height, data } = raster;
  const totalPixels = width * height;
  const out = new Uint8ClampedArray(totalPixels * 4);

  if (width < 3 || height < 3) {
    for (let i = 0; i < totalPixels; i += 1) {
      out[i * 4 + 3] = 255;
    }
    return {
      raster: { width, height, data: out },
      meanMagnitude: 0,
      maxMagnitude: 0,
      strongEdgeFraction: 0,
    };
  }

  const luma = new Float32Array(totalPixels);
  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    luma[i] = 0.299 * (data[p] ?? 0) + 0.587 * (data[p + 1] ?? 0) + 0.114 * (data[p + 2] ?? 0);
  }

  const magnitudes = new Float32Array(totalPixels);
  // Quantized histogram in [0, 1444] for fast O(N) p98 scaling.
  const magHist = new Uint32Array(1446);
  let sumMag = 0;
  let maxMag = 0;
  const innerCount = (width - 2) * (height - 2);

  for (let y = 1; y < height - 1; y += 1) {
    const prevRow = (y - 1) * width;
    const row = y * width;
    const nextRow = (y + 1) * width;

    for (let x = 1; x < width - 1; x += 1) {
      const tl = luma[prevRow + x - 1] ?? 0;
      const tc = luma[prevRow + x] ?? 0;
      const tr = luma[prevRow + x + 1] ?? 0;
      const ml = luma[row + x - 1] ?? 0;
      const mr = luma[row + x + 1] ?? 0;
      const bl = luma[nextRow + x - 1] ?? 0;
      const bc = luma[nextRow + x] ?? 0;
      const br = luma[nextRow + x + 1] ?? 0;

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const mag = Math.hypot(gx, gy);

      magnitudes[row + x] = mag;
      sumMag += mag;
      if (mag > maxMag) maxMag = mag;

      const bin = Math.min(1445, Math.round(mag));
      magHist[bin] = (magHist[bin] ?? 0) + 1;
    }
  }

  // Adaptive high-contrast scaling based on p98 gradient (floored at 64 so flat images stay black).
  let scale = 1;
  if (options.gain !== undefined && Number.isFinite(options.gain) && options.gain > 0) {
    scale = options.gain;
  } else {
    const target = Math.floor(innerCount * 0.98);
    let acc = 0;
    let p98 = 64;
    for (let b = 0; b < magHist.length; b += 1) {
      acc += magHist[b] ?? 0;
      if (acc >= target) {
        p98 = b;
        break;
      }
    }
    const effectiveCeil = Math.max(64, p98);
    scale = 255 / effectiveCeil;
  }

  let strongEdges = 0;
  for (let i = 0; i < totalPixels; i += 1) {
    const mag = magnitudes[i] ?? 0;
    const v = clampByte(mag * scale);
    const p = i * 4;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
    if (v >= 160) strongEdges += 1;
  }

  return {
    raster: { width, height, data: out },
    meanMagnitude: roundMetric(innerCount > 0 ? sumMag / innerCount : 0, 3),
    maxMagnitude: roundMetric(maxMag, 3),
    strongEdgeFraction: roundMetric(totalPixels > 0 ? strongEdges / totalPixels : 0, 4),
  };
}

/* ==========================================================================
   4b. Luminance Gradient Direction & Coherence Map
   ========================================================================== */

function hsvToRgb(hDeg: number, s: number, v: number): readonly [number, number, number] {
  const h = ((hDeg % 360) + 360) % 360;
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (h < 60) {
    r1 = c;
    g1 = x;
  } else if (h < 120) {
    r1 = x;
    g1 = c;
  } else if (h < 180) {
    g1 = c;
    b1 = x;
  } else if (h < 240) {
    g1 = x;
    b1 = c;
  } else if (h < 300) {
    r1 = x;
    b1 = c;
  } else {
    r1 = c;
    b1 = x;
  }
  return [clampByte((r1 + m) * 255), clampByte((g1 + m) * 255), clampByte((b1 + m) * 255)];
}

/**
 * Computes a hue-coded luminance gradient direction + local directional
 * coherence map.
 *
 * Maps `atan2(gy, gx)` to a 360° rainbow hue (0° Red = brightens right,
 * 90° Yellow-Green = brightens down, 180° Cyan = brightens left, 270° Violet =
 * brightens up), weighted by adaptive gradient magnitude and 3×3 directional
 * coherence so mismatched lighting directions stand out while flat areas stay
 * black and chaotic noise is attenuated.
 */
export function computeLuminanceGradient(raster: RasterBuffer): RasterBuffer {
  if (!isValidRaster(raster)) {
    return makeEmptyRaster(1, 1);
  }

  const { width, height, data } = raster;
  const totalPixels = width * height;
  const out = new Uint8ClampedArray(totalPixels * 4);

  if (width < 3 || height < 3) {
    for (let i = 0; i < totalPixels; i += 1) {
      out[i * 4 + 3] = 255;
    }
    return { width, height, data: out };
  }

  const luma = new Float32Array(totalPixels);
  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    luma[i] = 0.299 * (data[p] ?? 0) + 0.587 * (data[p + 1] ?? 0) + 0.114 * (data[p + 2] ?? 0);
  }

  const gxArr = new Float32Array(totalPixels);
  const gyArr = new Float32Array(totalPixels);
  const magArr = new Float32Array(totalPixels);
  const magHist = new Uint32Array(1446);

  for (let y = 0; y < height; y += 1) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < height ? y + 1 : height - 1;
    const prevRow = ym * width;
    const row = y * width;
    const nextRow = yp * width;

    for (let x = 0; x < width; x += 1) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < width ? x + 1 : width - 1;

      const tl = luma[prevRow + xm] ?? 0;
      const tc = luma[prevRow + x] ?? 0;
      const tr = luma[prevRow + xp] ?? 0;
      const ml = luma[row + xm] ?? 0;
      const mr = luma[row + xp] ?? 0;
      const bl = luma[nextRow + xm] ?? 0;
      const bc = luma[nextRow + x] ?? 0;
      const br = luma[nextRow + xp] ?? 0;

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const mag = Math.hypot(gx, gy);

      const idx = row + x;
      gxArr[idx] = gx;
      gyArr[idx] = gy;
      magArr[idx] = mag;

      const bin = Math.min(1445, Math.round(mag));
      magHist[bin] = (magHist[bin] ?? 0) + 1;
    }
  }

  const target = Math.floor(totalPixels * 0.98);
  let acc = 0;
  let p98 = 24;
  for (let b = 0; b < magHist.length; b += 1) {
    acc += magHist[b] ?? 0;
    if (acc >= target) {
      p98 = b;
      break;
    }
  }
  const effectiveCeil = Math.max(24, p98);

  for (let y = 0; y < height; y += 1) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y + 1 < height ? y + 1 : height - 1;
    const row = y * width;

    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      const p = idx * 4;
      const mag = magArr[idx] ?? 0;

      if (mag < 1.5) {
        out[p] = 0;
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 255;
        continue;
      }

      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x + 1 < width ? x + 1 : width - 1;
      let sumGx = 0;
      let sumGy = 0;
      let sumMag = 0;

      for (let ny = y0; ny <= y1; ny += 1) {
        const nRow = ny * width;
        for (let nx = x0; nx <= x1; nx += 1) {
          const nIdx = nRow + nx;
          sumGx += gxArr[nIdx] ?? 0;
          sumGy += gyArr[nIdx] ?? 0;
          sumMag += magArr[nIdx] ?? 0;
        }
      }

      const coherence = sumMag > 1e-6 ? clamp(Math.hypot(sumGx, sumGy) / sumMag, 0, 1) : 0;
      const gx = gxArr[idx] ?? 0;
      const gy = gyArr[idx] ?? 0;
      const hueDeg = ((Math.atan2(gy, gx) * 180) / Math.PI + 360) % 360;
      const normMag = clamp(mag / effectiveCeil, 0, 1);
      const val = clamp(Math.pow(normMag, 0.75) * (0.25 + 0.75 * coherence), 0, 1);
      const sat = clamp(0.35 + 0.65 * coherence, 0, 1);

      const [r, g, b] = hsvToRgb(hueDeg, sat, val);
      out[p] = r;
      out[p + 1] = g;
      out[p + 2] = b;
      out[p + 3] = 255;
    }
  }

  return { width, height, data: out };
}

/* ==========================================================================
   5. Browser Helpers: Lazy Bounded Decode & CSP-Safe Object URL Export
   ========================================================================== */

function makeAbortError(): Error {
  const err = new Error("Channel forensics decode was cancelled.");
  err.name = "AbortError";
  return err;
}

/**
 * Decodes an image `Blob` into a bounded derived `RasterBuffer` (longest edge
 * capped at `maxEdge`, default 1024px) without mutating the original bytes.
 */
export async function decodeBlobToBoundedRaster(
  blob: Blob,
  maxEdge = CHANNEL_FORENSICS_MAX_EDGE,
  signal?: AbortSignal,
): Promise<RasterBuffer> {
  if (signal?.aborted) throw makeAbortError();

  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob);
    try {
      if (signal?.aborted) throw makeAbortError();
      const { width, height } = computeAnalysisDimensions(bitmap.width, bitmap.height, maxEdge);
      const canvas =
        typeof document !== "undefined"
          ? Object.assign(document.createElement("canvas"), { width, height })
          : new OffscreenCanvas(width, height);
      const ctx = canvas.getContext("2d", { willReadFrequently: true }) as
        | CanvasRenderingContext2D
        | OffscreenCanvasRenderingContext2D
        | null;
      if (!ctx) {
        throw new Error("2D canvas rendering is unavailable in this browser.");
      }
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(bitmap, 0, 0, width, height);
      const imageData = ctx.getImageData(0, 0, width, height);
      return { width, height, data: imageData.data };
    } finally {
      bitmap.close();
    }
  }

  if (typeof document === "undefined" || typeof Image === "undefined") {
    throw new Error("Image decoding is unavailable in this environment.");
  }

  const tempUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      const onAbort = () => {
        el.src = "";
        reject(makeAbortError());
      };
      if (signal?.aborted) {
        onAbort();
        return;
      }
      signal?.addEventListener("abort", onAbort, { once: true });
      el.onload = () => {
        signal?.removeEventListener("abort", onAbort);
        resolve(el);
      };
      el.onerror = () => {
        signal?.removeEventListener("abort", onAbort);
        reject(new Error("Could not decode image for local channel inspection."));
      };
      el.src = tempUrl;
    });

    if (signal?.aborted) throw makeAbortError();
    const { width, height } = computeAnalysisDimensions(
      img.naturalWidth || 1,
      img.naturalHeight || 1,
      maxEdge,
    );
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("2D canvas rendering is unavailable in this browser.");
    }
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(img, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    return { width, height, data: imageData.data };
  } finally {
    URL.revokeObjectURL(tempUrl);
  }
}

/**
 * Encodes a derived `RasterBuffer` into a PNG `blob:` object URL via
 * `canvas.toBlob()` + `URL.createObjectURL()` (CSP `connect-src` compliant).
 * Callers MUST revoke the returned URL via `URL.revokeObjectURL(url)`.
 */
export async function rasterToObjectUrl(raster: RasterBuffer): Promise<string> {
  if (!isValidRaster(raster)) {
    throw new Error("Cannot render an empty forensic buffer.");
  }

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

    const pngBlob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Could not encode forensic view image."));
      }, "image/png");
    });
    return URL.createObjectURL(pngBlob);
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
    const pngBlob = await canvas.convertToBlob({ type: "image/png" });
    return URL.createObjectURL(pngBlob);
  }

  throw new Error("Canvas export is unavailable in this environment.");
}
