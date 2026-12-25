/**
 * Pure, deterministic phone screenshot detection and auto-cropping for
 * social-media / mobile UI screenshots (Instagram, X/Twitter, Reddit, TikTok,
 * WhatsApp/iMessage, mobile browsers, and letterboxed fullscreen viewers).
 *
 * Operates strictly on decoded RGBA `RasterBuffer` copies — never mutates
 * caller-supplied buffers or original image bytes, never makes network
 * requests, and never emits NaN/Infinity.
 */

import type { RasterBuffer } from "./pixelForensics.ts";

export type NormalizedCropRect = {
  /** Normalized left edge in [0, 1). */
  x: number;
  /** Normalized top edge in [0, 1). */
  y: number;
  /** Normalized width in (0, 1]. */
  width: number;
  /** Normalized height in (0, 1]. */
  height: number;
};

export type PixelCropRect = {
  x: number;
  y: number;
  width: number;
  height: number;
};

export type ScreenshotLayoutKind = "none" | "letterbox" | "social-feed" | "mixed-chrome";

export type ScreenshotChromeTheme = "dark" | "light" | "mixed" | "none";

export type ScreenshotCropReason =
  | "detected"
  | "camera-exif-present"
  | "print-recapture-detected"
  | "aspect-not-phone"
  | "no-ui-background"
  | "no-media-region"
  | "full-frame-media"
  | "low-confidence"
  | "invalid-input";

export type ScreenshotCropOptions = {
  /** Original full-resolution image width before worker downscaling. */
  sourceWidth?: number;
  /** Original full-resolution image height before worker downscaling. */
  sourceHeight?: number;
  /** True when camera EXIF (make/model/lens/exposure) is present -> suppresses auto-detection. */
  hasCameraExif?: boolean;
  /** Optional structural boost when Display P3 / Retina screenshot metadata profile was seen. */
  hasScreenshotProfile?: boolean;
  /** True when physical print recapture was strongly detected -> avoids misclassifying wall posters. */
  recaptureLikelyPrint?: boolean;
};

export type ScreenshotCropCues = {
  phoneAspect: boolean;
  topBarFraction: number;
  bottomBarFraction: number;
  leftMarginFraction: number;
  rightMarginFraction: number;
  hasTopChrome: boolean;
  hasBottomChrome: boolean;
  hasSharpHorizontalSeam: boolean;
  hasUiTextOrIcons: boolean;
  hasRoundedCardMargins: boolean;
};

export type ScreenshotCropDetection = {
  detected: boolean;
  confidence: number;
  layoutKind: ScreenshotLayoutKind;
  chromeTheme: ScreenshotChromeTheme;
  cropRect: NormalizedCropRect;
  cropPx: PixelCropRect;
  removedAreaFraction: number;
  cues: ScreenshotCropCues;
  reason: ScreenshotCropReason;
  summary: string;
};

export const FULL_FRAME_CROP_RECT: NormalizedCropRect = {
  x: 0,
  y: 0,
  width: 1,
  height: 1,
};

export const MIN_SCREENSHOT_WIDTH = 96;
export const MIN_SCREENSHOT_HEIGHT = 128;
export const MIN_CROP_WIDTH_FRACTION = 0.45;
export const MIN_CROP_HEIGHT_FRACTION = 0.16;
export const MIN_CROP_PIXELS_W = 64;
export const MIN_CROP_PIXELS_H = 64;
export const MIN_REMOVED_AREA_FRACTION = 0.1;

const BG_MATCH_TOL = 12;
const FLAT_DIFF_TOL = 5;
const NEUTRAL_CHROMA_MAX = 28;
const DARK_LUMA_MAX = 96;
const LIGHT_LUMA_MIN = 184;

type UiColor = {
  r: number;
  g: number;
  b: number;
  luma: number;
  polarity: "dark" | "light";
  count: number;
};

type RowProfile = {
  y: number;
  bgFrac: number;
  bgFlatFrac: number;
  flatNeutralFrac: number;
  chromaticFrac: number;
  rowLumaStd: number;
  spanWidthFrac: number;
  internalFillFrac: number;
  edgeTransitions: number;
  isUniformBar: boolean;
  isFlatUiRow: boolean;
  isTextOrIconRow: boolean;
  dominantColorIdx: number;
};

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function roundMetric(value: number, decimals = 4): number {
  if (!Number.isFinite(value)) return 0;
  const f = 10 ** decimals;
  return Math.round(value * f) / f;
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

function pixelLuma(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function pixelChroma(r: number, g: number, b: number): number {
  const maxC = r >= g ? (r >= b ? r : b) : g >= b ? g : b;
  const minC = r <= g ? (r <= b ? r : b) : g <= b ? g : b;
  return maxC - minC;
}

function maxRgbDiff(
  r1: number,
  g1: number,
  b1: number,
  r2: number,
  g2: number,
  b2: number,
): number {
  const dr = Math.abs(r1 - r2);
  const dg = Math.abs(g1 - g2);
  const db = Math.abs(b1 - b2);
  return dr >= dg ? (dr >= db ? dr : db) : dg >= db ? dg : db;
}

function isNeutralUiTone(r: number, g: number, b: number): "dark" | "light" | null {
  if (pixelChroma(r, g, b) > NEUTRAL_CHROMA_MAX) return null;
  const luma = pixelLuma(r, g, b);
  if (luma <= DARK_LUMA_MAX) return "dark";
  if (luma >= LIGHT_LUMA_MIN) return "light";
  return null;
}

/**
 * Validates that a normalized `[0, 1]` crop rectangle has finite coordinates,
 * lies within bounds, and spans a usable non-degenerate area.
 */
export function validateCropRect(
  rect: NormalizedCropRect | null | undefined,
): { valid: true; area: number } | { valid: false; reason: string } {
  if (!rect) {
    return { valid: false, reason: "Crop rectangle is missing." };
  }
  const { x, y, width, height } = rect;
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(width) ||
    !Number.isFinite(height)
  ) {
    return { valid: false, reason: "Crop rectangle contains non-finite coordinates." };
  }
  if (x < -1e-6 || y < -1e-6 || width <= 0 || height <= 0) {
    return { valid: false, reason: "Crop rectangle dimensions must be positive and in bounds." };
  }
  if (x + width > 1 + 1e-6 || y + height > 1 + 1e-6) {
    return { valid: false, reason: "Crop rectangle extends outside image bounds." };
  }
  if (width < 0.05 || height < 0.05) {
    return { valid: false, reason: "Selected crop region is too narrow or short." };
  }
  const area = width * height;
  if (area < 0.01) {
    return { valid: false, reason: "Selected crop area is too small." };
  }
  return { valid: true, area };
}

/**
 * Converts a normalized `[0, 1]` crop rectangle into clamped integer pixel coordinates
 * for an image of size `width x height`.
 */
export function resolvePixelCropRect(
  rect: NormalizedCropRect,
  width: number,
  height: number,
): PixelCropRect {
  const safeW = Math.max(1, Math.floor(Number.isFinite(width) ? width : 1));
  const safeH = Math.max(1, Math.floor(Number.isFinite(height) ? height : 1));

  const x0 = Math.min(safeW - 1, Math.max(0, Math.round(clamp(rect.x, 0, 1) * safeW)));
  const y0 = Math.min(safeH - 1, Math.max(0, Math.round(clamp(rect.y, 0, 1) * safeH)));
  const x1 = Math.min(
    safeW,
    Math.max(x0 + 1, Math.round(clamp(rect.x + rect.width, 0, 1) * safeW)),
  );
  const y1 = Math.min(
    safeH,
    Math.max(y0 + 1, Math.round(clamp(rect.y + rect.height, 0, 1) * safeH)),
  );

  return {
    x: x0,
    y: y0,
    width: Math.max(1, x1 - x0),
    height: Math.max(1, y1 - y0),
  };
}

/**
 * Extracts a fresh RGBA `RasterBuffer` slice corresponding to `cropRect` without
 * mutating the source buffer. Throws `RangeError` if inputs are invalid.
 */
export function cropRasterBuffer(buffer: RasterBuffer, cropRect: NormalizedCropRect): RasterBuffer {
  if (!isValidRaster(buffer)) {
    throw new RangeError("Invalid source RasterBuffer for cropping.");
  }
  const check = validateCropRect(cropRect);
  if (!check.valid) {
    throw new RangeError(`Invalid crop rectangle: ${check.reason}`);
  }

  const px = resolvePixelCropRect(cropRect, buffer.width, buffer.height);
  if (px.width < 2 || px.height < 2) {
    throw new RangeError(`Cropped dimensions are too small (${px.width}x${px.height}).`);
  }

  const out = new Uint8ClampedArray(px.width * px.height * 4);
  const srcStride = buffer.width * 4;
  const dstStride = px.width * 4;

  for (let row = 0; row < px.height; row += 1) {
    const srcStart = (px.y + row) * srcStride + px.x * 4;
    const dstStart = row * dstStride;
    out.set(buffer.data.subarray(srcStart, srcStart + dstStride), dstStart);
  }

  return {
    width: px.width,
    height: px.height,
    data: out,
  };
}

function makeNoDetection(
  width: number,
  height: number,
  reason: ScreenshotCropReason,
  summary: string,
  phoneAspect = false,
): ScreenshotCropDetection {
  const safeW = Math.max(1, Math.floor(Number.isFinite(width) ? width : 1));
  const safeH = Math.max(1, Math.floor(Number.isFinite(height) ? height : 1));
  return {
    detected: false,
    confidence: 0,
    layoutKind: "none",
    chromeTheme: "none",
    cropRect: { ...FULL_FRAME_CROP_RECT },
    cropPx: { x: 0, y: 0, width: safeW, height: safeH },
    removedAreaFraction: 0,
    cues: {
      phoneAspect,
      topBarFraction: 0,
      bottomBarFraction: 0,
      leftMarginFraction: 0,
      rightMarginFraction: 0,
      hasTopChrome: false,
      hasBottomChrome: false,
      hasSharpHorizontalSeam: false,
      hasUiTextOrIcons: false,
      hasRoundedCardMargins: false,
    },
    reason,
    summary,
  };
}

/**
 * Discovers up to 2 dominant flat neutral UI canvas colors (e.g., light `#FFF`
 * and/or dark `#000`/`#15202B` system/app bars) from the screenshot's border bands.
 */
function discoverUiCanvasColors(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  stepX: number,
  stepY: number,
): UiColor[] {
  const bins = new Map<number, { count: number; sumR: number; sumG: number; sumB: number }>();
  const topEnd = Math.max(4, Math.floor(height * 0.16));
  const botStart = Math.min(height - 4, Math.floor(height * 0.84));

  let totalBorderSamples = 0;

  const sampleRow = (y: number, xStart: number, xEnd: number) => {
    const rowOff = y * width;
    for (let x = xStart; x < xEnd; x += stepX) {
      totalBorderSamples += 1;
      const p = (rowOff + x) * 4;
      const r = data[p]!;
      const g = data[p + 1]!;
      const b = data[p + 2]!;
      if (!isNeutralUiTone(r, g, b)) continue;

      const lx = Math.max(0, x - stepX);
      const rx = Math.min(width - 1, x + stepX);
      const lp = (rowOff + lx) * 4;
      const rp = (rowOff + rx) * 4;
      if (
        maxRgbDiff(r, g, b, data[lp]!, data[lp + 1]!, data[lp + 2]!) > FLAT_DIFF_TOL ||
        maxRgbDiff(r, g, b, data[rp]!, data[rp + 1]!, data[rp + 2]!) > FLAT_DIFF_TOL
      ) {
        continue;
      }

      const key = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
      const existing = bins.get(key);
      if (existing) {
        existing.count += 1;
        existing.sumR += r;
        existing.sumG += g;
        existing.sumB += b;
      } else {
        bins.set(key, { count: 1, sumR: r, sumG: g, sumB: b });
      }
    }
  };

  for (let y = 0; y < topEnd; y += stepY) {
    sampleRow(y, 0, width);
  }
  for (let y = botStart; y < height; y += stepY) {
    sampleRow(y, 0, width);
  }

  if (totalBorderSamples === 0 || bins.size === 0) return [];

  const sortedEntries = [...bins.entries()].sort((a, b) => b[1].count - a[1].count);
  const usedKeys = new Set<number>();
  const colors: UiColor[] = [];

  for (const [seedKey] of sortedEntries) {
    if (usedKeys.has(seedKey)) continue;
    const seedR = (seedKey >> 10) & 31;
    const seedG = (seedKey >> 5) & 31;
    const seedB = seedKey & 31;

    let count = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    const clusterKeys: number[] = [];

    for (let dr = -1; dr <= 1; dr += 1) {
      const nr = seedR + dr;
      if (nr < 0 || nr > 31) continue;
      for (let dg = -1; dg <= 1; dg += 1) {
        const ng = seedG + dg;
        if (ng < 0 || ng > 31) continue;
        for (let db = -1; db <= 1; db += 1) {
          const nb = seedB + db;
          if (nb < 0 || nb > 31) continue;
          const k = (nr << 10) | (ng << 5) | nb;
          if (usedKeys.has(k)) continue;
          const entry = bins.get(k);
          if (!entry) continue;
          count += entry.count;
          sumR += entry.sumR;
          sumG += entry.sumG;
          sumB += entry.sumB;
          clusterKeys.push(k);
        }
      }
    }

    if (count === 0) continue;
    const r = Math.round(sumR / count);
    const g = Math.round(sumG / count);
    const b = Math.round(sumB / count);
    const polarity = isNeutralUiTone(r, g, b);
    if (!polarity) continue;

    // Require meaningful border presence: >= 16% for primary, >= 10% for distinct secondary
    const minFraction = colors.length === 0 ? 0.16 : 0.1;
    if (count / totalBorderSamples < minFraction) continue;

    const tooClose = colors.some((c) => maxRgbDiff(r, g, b, c.r, c.g, c.b) < 28);
    if (tooClose) continue;

    for (const k of clusterKeys) usedKeys.add(k);
    colors.push({
      r,
      g,
      b,
      luma: pixelLuma(r, g, b),
      polarity,
      count,
    });
    if (colors.length >= 2) break;
  }

  return colors;
}

/**
 * Profiles a single row at horizontal sampling stride `stepX` to distinguish
 * solid letterbox bars, flat UI chrome (status bar, headers, captions, nav bars,
 * rounded search/reply pills), and dense embedded photographic/artwork rows.
 */
function profileRow(
  data: Uint8ClampedArray,
  width: number,
  y: number,
  sampleCols: Int32Array,
  uiColors: readonly UiColor[],
  isUiColBuf: Uint8Array,
  flatNeutralBuf: Uint8Array,
): RowProfile {
  const n = sampleCols.length;
  const rowOff = y * width;
  const matchCounts = uiColors.length === 2 ? [0, 0] : [0];

  let bgAnyCount = 0;
  let bgFlatCount = 0;
  let flatNeutralCount = 0;
  let chromaticCount = 0;
  let sumLuma = 0;
  let sumLumaSq = 0;

  for (let i = 0; i < n; i += 1) {
    const x = sampleCols[i]!;
    const p = (rowOff + x) * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;

    const luma = pixelLuma(r, g, b);
    sumLuma += luma;
    sumLumaSq += luma * luma;

    const chroma = pixelChroma(r, g, b);
    if (chroma > NEUTRAL_CHROMA_MAX) {
      chromaticCount += 1;
    }

    const lx = i > 0 ? sampleCols[i - 1]! : x;
    const rx = i + 1 < n ? sampleCols[i + 1]! : x;
    const lp = (rowOff + lx) * 4;
    const rp = (rowOff + rx) * 4;
    const isFlat =
      maxRgbDiff(r, g, b, data[lp]!, data[lp + 1]!, data[lp + 2]!) <= FLAT_DIFF_TOL &&
      maxRgbDiff(r, g, b, data[rp]!, data[rp + 1]!, data[rp + 2]!) <= FLAT_DIFF_TOL;

    const neutralTone = isNeutralUiTone(r, g, b);
    const matchesUiPolarityAndTone =
      neutralTone !== null &&
      uiColors.some((uc) => uc.polarity === neutralTone && Math.abs(luma - uc.luma) <= 48);
    const isFlatNeutral = isFlat && matchesUiPolarityAndTone;
    flatNeutralBuf[i] = isFlatNeutral ? 1 : 0;
    if (isFlatNeutral) flatNeutralCount += 1;

    let matchedUi = false;
    for (let c = 0; c < uiColors.length; c += 1) {
      const uc = uiColors[c]!;
      if (maxRgbDiff(r, g, b, uc.r, uc.g, uc.b) <= BG_MATCH_TOL) {
        matchCounts[c]! += 1;
        matchedUi = true;
      }
    }

    if (matchedUi) {
      bgAnyCount += 1;
      if (isFlat) bgFlatCount += 1;
    }
    isUiColBuf[i] = matchedUi ? 1 : 0;
  }

  // Also mark wide contiguous runs of flat neutral tones that match a discovered UI
  // canvas polarity and sit near its tone (e.g. grey URL/search/reply pills like #EFEFEF
  // on #FFF or #262626 on #000) as UI pixels — never opposite-polarity photo regions.
  const minFlatRun = Math.max(6, Math.round(n * 0.045));
  let runStart = -1;
  for (let i = 0; i <= n; i += 1) {
    const fn = i < n ? flatNeutralBuf[i]! === 1 : false;
    if (fn) {
      if (runStart < 0) runStart = i;
    } else if (runStart >= 0) {
      if (i - runStart >= minFlatRun) {
        for (let k = runStart; k < i; k += 1) {
          isUiColBuf[k] = 1;
        }
      }
      runStart = -1;
    }
  }

  // Count crisp UI-vs-ink edge transitions and compute the outer pictorial bounding span
  // (ignoring 1-sample isolated noise specks).
  let edgeTransitions = 0;
  for (let i = 1; i < n; i += 1) {
    if (isUiColBuf[i] !== isUiColBuf[i - 1]) {
      edgeTransitions += 1;
    }
  }

  let firstNonUi = -1;
  let lastNonUi = -1;
  let nonUiCount = 0;
  for (let i = 0; i < n; i += 1) {
    if (isUiColBuf[i] === 0) {
      nonUiCount += 1;
      const hasNeighbor =
        (i > 0 && isUiColBuf[i - 1] === 0) || (i + 1 < n && isUiColBuf[i + 1] === 0);
      if (hasNeighbor) {
        if (firstNonUi < 0) firstNonUi = i;
        lastNonUi = i;
      }
    }
  }

  let spanWidthFrac = 0;
  let internalFillFrac = 0;
  if (firstNonUi >= 0 && lastNonUi >= firstNonUi) {
    const spanLen = lastNonUi - firstNonUi + 1;
    spanWidthFrac = spanLen / n;
    let nonUiInSpan = 0;
    for (let i = firstNonUi; i <= lastNonUi; i += 1) {
      if (isUiColBuf[i] === 0) nonUiInSpan += 1;
    }
    internalFillFrac = nonUiInSpan / spanLen;
  } else if (nonUiCount > 0) {
    spanWidthFrac = nonUiCount / n;
    internalFillFrac = 1;
  }

  const meanLuma = sumLuma / n;
  const variance = Math.max(0, sumLumaSq / n - meanLuma * meanLuma);
  const rowLumaStd = Math.sqrt(variance);

  const bgFrac = bgAnyCount / n;
  const bgFlatFrac = bgFlatCount / n;
  const flatNeutralFrac = flatNeutralCount / n;
  const chromaticFrac = chromaticCount / n;

  const dominantColorIdx = uiColors.length === 2 && matchCounts[1]! > matchCounts[0]! ? 1 : 0;

  // Solid uniform letterbox / UI padding strip
  const isUniformBar =
    (bgFrac >= 0.94 && bgFlatFrac >= 0.86 && rowLumaStd <= 6.0) ||
    (flatNeutralFrac >= 0.95 && rowLumaStd <= 4.0);

  // Dense embedded media row vs flat UI chrome row
  const looksLikeDenseMedia =
    (spanWidthFrac >= 0.44 && internalFillFrac >= 0.5) ||
    (chromaticFrac >= 0.28 && spanWidthFrac >= 0.42 && internalFillFrac >= 0.42);

  const isFlatUiRow =
    isUniformBar ||
    (!looksLikeDenseMedia &&
      ((bgFrac >= 0.52 && bgFlatFrac >= 0.36) ||
        (flatNeutralFrac >= 0.62 && chromaticFrac < 0.14)));

  // Crisp text / icon chrome row (status bar, username, captions, action icons, nav tabs)
  const isTextOrIconRow =
    isFlatUiRow &&
    !isUniformBar &&
    bgFrac >= 0.45 &&
    bgFrac <= 0.96 &&
    Math.max(bgFlatFrac, flatNeutralFrac) >= 0.42 &&
    internalFillFrac < 0.52 &&
    chromaticFrac < 0.22 &&
    edgeTransitions >= 4;

  return {
    y,
    bgFrac,
    bgFlatFrac,
    flatNeutralFrac,
    chromaticFrac,
    rowLumaStd,
    spanWidthFrac,
    internalFillFrac,
    edgeTransitions,
    isUniformBar,
    isFlatUiRow,
    isTextOrIconRow,
    dominantColorIdx,
  };
}

function matchesAnyUiColor(
  r: number,
  g: number,
  b: number,
  uiColors: readonly UiColor[],
  tol = BG_MATCH_TOL,
): boolean {
  for (let c = 0; c < uiColors.length; c += 1) {
    const uc = uiColors[c]!;
    if (maxRgbDiff(r, g, b, uc.r, uc.g, uc.b) <= tol) {
      return true;
    }
  }
  return false;
}

/**
 * Measures the horizontal boundary step strength between rows just outside (`outY`)
 * and rows just inside (`inY`) a candidate crop seam across `[x0, x1]`.
 */
function measureHorizontalSeam(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  seamY: number,
  direction: "top" | "bottom",
  x0: number,
  x1: number,
  uiColors: readonly UiColor[],
): number {
  const padX = Math.max(2, Math.round((x1 - x0) * 0.04));
  const sx0 = Math.min(x1 - 1, Math.max(0, x0 + padX));
  const sx1 = Math.max(sx0 + 1, Math.min(width - 1, x1 - padX));
  const span = sx1 - sx0;
  if (span < 12) return 0;

  const outOffsets = direction === "top" ? [-4, -2] : [2, 4];
  const inOffsets = direction === "top" ? [2, 5] : [-5, -2];
  const stepX = Math.max(1, Math.floor(span / 160));

  let bestScore = 0;
  for (const oo of outOffsets) {
    const outY = seamY + oo;
    if (outY < 0 || outY >= height) continue;
    for (const io of inOffsets) {
      const inY = seamY + io;
      if (inY < 0 || inY >= height) continue;

      let total = 0;
      let outsideUiCount = 0;
      let sharpJumpCount = 0;

      const outRow = outY * width;
      const inRow = inY * width;
      for (let x = sx0; x <= sx1; x += stepX) {
        total += 1;
        const op = (outRow + x) * 4;
        const ip = (inRow + x) * 4;
        const or = data[op]!;
        const og = data[op + 1]!;
        const ob = data[op + 2]!;
        const ir = data[ip]!;
        const ig = data[ip + 1]!;
        const ib = data[ip + 2]!;

        const outIsUi =
          matchesAnyUiColor(or, og, ob, uiColors, BG_MATCH_TOL + 4) ||
          isNeutralUiTone(or, og, ob) !== null;
        if (outIsUi) outsideUiCount += 1;

        const diff = maxRgbDiff(or, og, ob, ir, ig, ib);
        const inIsUi = matchesAnyUiColor(ir, ig, ib, uiColors, BG_MATCH_TOL);
        if (outIsUi && (diff >= 14 || !inIsUi)) {
          sharpJumpCount += 1;
        }
      }

      if (total > 0) {
        const outsideFrac = outsideUiCount / total;
        const jumpFrac = sharpJumpCount / total;
        // Require the outside row to actually be UI canvas, not another textured region
        const score = outsideFrac >= 0.65 ? jumpFrac : jumpFrac * (outsideFrac / 0.65);
        if (score > bestScore) bestScore = score;
      }
    }
  }

  return clamp(bestScore, 0, 1);
}

/**
 * Checks whether a single row right at the crop boundary is a uniform 1px UI card
 * border hairline (e.g., X/Reddit `#CFD9DE` or `#2F3336` outline) that should be
 * trimmed cleanly outside the media.
 */
function isUniformBorderRow(
  data: Uint8ClampedArray,
  width: number,
  y: number,
  x0: number,
  x1: number,
  uiColors: readonly UiColor[],
): boolean {
  const span = x1 - x0;
  if (span < 16) return false;
  const stepX = Math.max(1, Math.floor(span / 120));
  const rowOff = y * width;
  let sumLuma = 0;
  let sumLumaSq = 0;
  let flatCount = 0;
  let uiOrNeutralCount = 0;
  let total = 0;

  for (let x = x0 + 2; x < x1 - 2; x += stepX) {
    total += 1;
    const p = (rowOff + x) * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    const luma = pixelLuma(r, g, b);
    sumLuma += luma;
    sumLumaSq += luma * luma;

    const lp = (rowOff + Math.max(x0, x - stepX)) * 4;
    if (maxRgbDiff(r, g, b, data[lp]!, data[lp + 1]!, data[lp + 2]!) <= 6) {
      flatCount += 1;
    }
    if (
      matchesAnyUiColor(r, g, b, uiColors, BG_MATCH_TOL) ||
      pixelChroma(r, g, b) <= NEUTRAL_CHROMA_MAX
    ) {
      uiOrNeutralCount += 1;
    }
  }
  if (total === 0) return false;
  const mean = sumLuma / total;
  const std = Math.sqrt(Math.max(0, sumLumaSq / total - mean * mean));
  return flatCount / total >= 0.88 && uiOrNeutralCount / total >= 0.88 && std <= 8.5;
}

function isUniformBorderCol(
  data: Uint8ClampedArray,
  width: number,
  x: number,
  y0: number,
  y1: number,
  uiColors: readonly UiColor[],
): boolean {
  const span = y1 - y0;
  if (span < 16) return false;
  const stepY = Math.max(1, Math.floor(span / 120));
  let sumLuma = 0;
  let sumLumaSq = 0;
  let flatCount = 0;
  let uiOrNeutralCount = 0;
  let total = 0;

  for (let y = y0 + 2; y < y1 - 2; y += stepY) {
    total += 1;
    const p = (y * width + x) * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    const luma = pixelLuma(r, g, b);
    sumLuma += luma;
    sumLumaSq += luma * luma;

    const up = (Math.max(y0, y - stepY) * width + x) * 4;
    if (maxRgbDiff(r, g, b, data[up]!, data[up + 1]!, data[up + 2]!) <= 6) {
      flatCount += 1;
    }
    if (
      matchesAnyUiColor(r, g, b, uiColors, BG_MATCH_TOL) ||
      pixelChroma(r, g, b) <= NEUTRAL_CHROMA_MAX
    ) {
      uiOrNeutralCount += 1;
    }
  }
  if (total === 0) return false;
  const mean = sumLuma / total;
  const std = Math.sqrt(Math.max(0, sumLumaSq / total - mean * mean));
  return flatCount / total >= 0.88 && uiOrNeutralCount / total >= 0.88 && std <= 8.5;
}

/**
 * Measures what fraction of pixels in a column inside `[y0, y1]` match the UI
 * background color and are vertically flat.
 */
function measureColBgFlatFraction(
  data: Uint8ClampedArray,
  width: number,
  x: number,
  y0: number,
  y1: number,
  uiColors: readonly UiColor[],
): number {
  const span = y1 - y0;
  if (span < 8) return 0;
  const stepY = Math.max(1, Math.floor(span / 160));
  let total = 0;
  let bgFlat = 0;

  for (let y = y0; y < y1; y += stepY) {
    total += 1;
    const p = (y * width + x) * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    if (!matchesAnyUiColor(r, g, b, uiColors, BG_MATCH_TOL)) continue;

    const uy = Math.max(y0, y - stepY);
    const up = (uy * width + x) * 4;
    if (maxRgbDiff(r, g, b, data[up]!, data[up + 1]!, data[up + 2]!) <= FLAT_DIFF_TOL + 2) {
      bgFlat += 1;
    }
  }
  return total > 0 ? bgFlat / total : 0;
}

/**
 * Checks if the 4 extreme corners of the cropped card still show rounded-corner
 * UI background wedges (common on X/Twitter, Reddit, and iMessage media cards).
 */
function detectRoundedCornerInset(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  uiColors: readonly UiColor[],
): number {
  const cropW = x1 - x0;
  const cropH = y1 - y0;
  const maxProbe = Math.min(18, Math.floor(Math.min(cropW, cropH) * 0.035));
  if (maxProbe < 3) return 0;

  const cornerMatchesUi = (cx: number, cy: number): boolean => {
    if (cx < 0 || cx >= width || cy < 0 || cy >= height) return false;
    const p = (cy * width + cx) * 4;
    return matchesAnyUiColor(data[p]!, data[p + 1]!, data[p + 2]!, uiColors, BG_MATCH_TOL + 4);
  };

  // Require at least 3 of 4 outer corner pixels to match UI background
  const outerCorners = [
    cornerMatchesUi(x0, y0),
    cornerMatchesUi(x1 - 1, y0),
    cornerMatchesUi(x0, y1 - 1),
    cornerMatchesUi(x1 - 1, y1 - 1),
  ].filter(Boolean).length;

  if (outerCorners < 3) return 0;

  // Walk diagonally inward along all 4 corners until UI background disappears
  let inset = 1;
  for (let d = 1; d <= maxProbe; d += 1) {
    const diagHits = [
      cornerMatchesUi(x0 + d, y0 + d),
      cornerMatchesUi(x1 - 1 - d, y0 + d),
      cornerMatchesUi(x0 + d, y1 - 1 - d),
      cornerMatchesUi(x1 - 1 - d, y1 - 1 - d),
    ].filter(Boolean).length;
    if (diagHits >= 2) {
      inset = d + 1;
    } else {
      break;
    }
  }

  return Math.min(maxProbe, inset);
}

/**
 * Measures horizontal span consistency across 5 vertical slices of `[y0, y1]`
 * inside `[x0, x1]`. Embedded rectangular photos keep near-constant width from
 * top to bottom, whereas organic studio portraits/objects on white taper sharply.
 */
function measureSpanRectangularity(
  data: Uint8ClampedArray,
  width: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  uiColors: readonly UiColor[],
): number {
  const cropW = x1 - x0;
  const cropH = y1 - y0;
  if (cropW < 16 || cropH < 16) return 0;

  const fracs = [0.08, 0.25, 0.5, 0.75, 0.92];
  const stepX = Math.max(1, Math.floor(cropW / 140));
  const spanRatios: number[] = [];

  for (const f of fracs) {
    const y = Math.min(y1 - 1, Math.max(y0, Math.round(y0 + f * (cropH - 1))));
    const rowOff = y * width;
    let first = -1;
    let last = -1;
    for (let x = x0; x < x1; x += stepX) {
      const p = (rowOff + x) * 4;
      const isUi = matchesAnyUiColor(data[p]!, data[p + 1]!, data[p + 2]!, uiColors, BG_MATCH_TOL);
      if (!isUi) {
        if (first < 0) first = x;
        last = x;
      }
    }
    const span = first >= 0 && last >= first ? (last - first + stepX) / cropW : 0;
    spanRatios.push(clamp(span, 0, 1));
  }

  spanRatios.sort((a, b) => a - b);
  // 2nd-lowest slice (20th percentile) catches top/bottom tapering while tolerating 1 dark/white edge
  return spanRatios[1] ?? 0;
}

/**
 * Detects whether an uploaded image is a phone screenshot containing UI chrome
 * and/or letterbox bars around an embedded image, and computes a tight normalized
 * crop rectangle for the embedded media.
 *
 * Strictly read-only: never mutates `buffer.data`.
 */
export function detectPhoneScreenshotCrop(
  buffer: RasterBuffer,
  options: ScreenshotCropOptions = {},
): ScreenshotCropDetection {
  if (!isValidRaster(buffer)) {
    return makeNoDetection(1, 1, "invalid-input", "Image buffer is unavailable.");
  }

  const { width, height, data } = buffer;
  const sourceWidth =
    options.sourceWidth && options.sourceWidth > 0 ? Math.round(options.sourceWidth) : width;
  const sourceHeight =
    options.sourceHeight && options.sourceHeight > 0 ? Math.round(options.sourceHeight) : height;

  if (width < MIN_SCREENSHOT_WIDTH || height < MIN_SCREENSHOT_HEIGHT) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "invalid-input",
      "Image is too small for phone screenshot auto-cropping.",
    );
  }

  // Hard anti-FP guard 1: real camera EXIF never belongs to a phone screenshot
  if (options.hasCameraExif) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "camera-exif-present",
      "Camera EXIF metadata is present; skipping phone screenshot auto-crop.",
    );
  }

  // Hard anti-FP guard 2: physical print recapture (wall poster) is not a phone screenshot
  if (options.recaptureLikelyPrint) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "print-recapture-detected",
      "Physical printed surface detected; skipping phone screenshot auto-crop.",
    );
  }

  const aspect = sourceHeight / sourceWidth;
  const phoneAspect = aspect >= 1.65 && aspect <= 2.48;
  // Require tall portrait phone proportions (>= 1.52) unless Retina/Display-P3 screenshot profile is confirmed,
  // preventing 4:3 (1.33), 5:7 (1.40), and 3:2 (1.50) portrait camera photos and archival plates from false-flagging.
  const minAspectAllowed = options.hasScreenshotProfile ? 1.15 : 1.52;
  if (aspect < minAspectAllowed || aspect > 3.2) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "aspect-not-phone",
      "Aspect ratio does not match a portrait phone screenshot.",
      false,
    );
  }

  const stepX = Math.max(1, Math.floor(width / 220));
  const stepY = Math.max(1, Math.floor(height / 480));

  // Stage 1: Discover dominant flat neutral UI canvas colors from screenshot borders
  const uiColors = discoverUiCanvasColors(data, width, height, stepX, stepY);
  if (uiColors.length === 0) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "no-ui-background",
      "No uniform mobile UI background or letterbox canvas detected.",
      phoneAspect,
    );
  }

  // Stage 2: Build sampled horizontal column indices and profile every sampled row
  const sampleColList: number[] = [];
  for (let x = 0; x < width; x += stepX) sampleColList.push(x);
  const sampleCols = Int32Array.from(sampleColList);
  const isUiColBuf = new Uint8Array(sampleCols.length);
  const flatNeutralBuf = new Uint8Array(sampleCols.length);

  const rows: RowProfile[] = [];
  for (let y = 0; y < height; y += stepY) {
    rows.push(profileRow(data, width, y, sampleCols, uiColors, isUiColBuf, flatNeutralBuf));
  }

  const numRows = rows.length;
  if (numRows < 16) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "invalid-input",
      "Insufficient rows to segment screenshot layout.",
      phoneAspect,
    );
  }

  // Stage 3: Smooth media mask (close tiny non-solid internal gaps <= 2.2% height inside photos)
  const isMedia = new Uint8Array(numRows);
  for (let i = 0; i < numRows; i += 1) {
    isMedia[i] = rows[i]!.isFlatUiRow ? 0 : 1;
  }

  const maxCloseGap = Math.max(2, Math.round(numRows * 0.022));
  let idx = 0;
  while (idx < numRows) {
    if (isMedia[idx] === 1) {
      idx += 1;
      continue;
    }
    const gapStart = idx;
    while (idx < numRows && isMedia[idx] === 0) idx += 1;
    const gapEnd = idx;
    const gapLen = gapEnd - gapStart;
    if (gapStart > 0 && gapEnd < numRows && gapLen <= maxCloseGap) {
      // Do not bridge across a pure dead-flat solid UI separator strip (e.g. gap between two feed posts)
      let solidCount = 0;
      for (let g = gapStart; g < gapEnd; g += 1) {
        if (rows[g]!.isUniformBar) solidCount += 1;
      }
      if (solidCount < Math.max(2, Math.ceil(gapLen * 0.75))) {
        for (let g = gapStart; g < gapEnd; g += 1) {
          isMedia[g] = 1;
        }
      }
    }
  }

  // Collect contiguous candidate media intervals
  type MediaCandidate = {
    startIdx: number;
    endIdx: number; // exclusive
    heightFrac: number;
    score: number;
  };
  const candidates: MediaCandidate[] = [];
  let i = 0;
  while (i < numRows) {
    if (isMedia[i] === 0) {
      i += 1;
      continue;
    }
    const startIdx = i;
    while (i < numRows && isMedia[i] === 1) i += 1;
    const endIdx = i;
    const heightFrac = (endIdx - startIdx) / numRows;
    if (heightFrac < MIN_CROP_HEIGHT_FRACTION) continue;

    let fillSum = 0;
    let spanSum = 0;
    for (let r = startIdx; r < endIdx; r += 1) {
      fillSum += rows[r]!.internalFillFrac;
      spanSum += rows[r]!.spanWidthFrac;
    }
    const len = endIdx - startIdx;
    const meanFill = fillSum / len;
    const meanSpan = spanSum / len;
    const centerFrac = (startIdx + endIdx) / (2 * numRows);
    const centerWeight = 1 - 0.14 * Math.abs(centerFrac - 0.47);
    const score = heightFrac * Math.max(0.4, meanFill) * Math.max(0.5, meanSpan) * centerWeight;
    candidates.push({ startIdx, endIdx, heightFrac, score });
  }

  if (candidates.length === 0) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "no-media-region",
      "No prominent embedded image region found inside the screenshot.",
      phoneAspect,
    );
  }

  candidates.sort((a, b) => b.score - a.score);
  const best = candidates[0]!;

  // Map back to full-buffer pixel coordinates and refine exact vertical edges
  let y0 = best.startIdx === 0 ? 0 : rows[best.startIdx]!.y;
  let y1 = best.endIdx >= numRows ? height : Math.min(height, rows[best.endIdx - 1]!.y + stepY);

  // Fine-tune y0 downward / upward within +/- stepY to eliminate residual UI row or border hairline
  if (y0 > 0) {
    const searchStart = Math.max(0, y0 - stepY);
    const searchEnd = Math.min(y1 - 4, y0 + stepY + 3);
    for (let y = searchStart; y <= searchEnd; y += 1) {
      const rp = profileRow(data, width, y, sampleCols, uiColors, isUiColBuf, flatNeutralBuf);
      if (!rp.isFlatUiRow) {
        y0 = y;
        break;
      }
    }
  }
  if (y1 < height) {
    const searchEnd = Math.min(height - 1, y1 + stepY);
    const searchStart = Math.max(y0 + 4, y1 - stepY - 3);
    for (let y = searchEnd; y >= searchStart; y -= 1) {
      const rp = profileRow(data, width, y, sampleCols, uiColors, isUiColBuf, flatNeutralBuf);
      if (!rp.isFlatUiRow) {
        y1 = y + 1;
        break;
      }
    }
  }

  // Stage 4: Horizontal column trimming inside [y0, y1] (X/Twitter gutters, Reddit/iMessage margins)
  const vMargin = Math.max(2, Math.round((y1 - y0) * 0.04));
  const scanY0 = Math.min(y1 - 1, y0 + vMargin);
  const scanY1 = Math.max(scanY0 + 1, y1 - vMargin);
  const maxLeftTrim = Math.floor(width * 0.28);
  const maxRightTrim = Math.floor(width * 0.28);
  const threadLineMaxPx = Math.max(2, Math.round(width * 0.015));

  let x0 = 0;
  while (x0 < maxLeftTrim) {
    const bgFrac = measureColBgFlatFraction(data, width, x0, scanY0, scanY1, uiColors);
    if (bgFrac >= 0.86) {
      x0 += 1;
      continue;
    }
    // Tolerate a thin vertical reply thread connector line (<= 1.5% width) inside an empty left gutter
    let jumpedThreadLine = false;
    for (let skip = 1; skip <= threadLineMaxPx && x0 + skip + 2 < maxLeftTrim; skip += 1) {
      const after1 = measureColBgFlatFraction(data, width, x0 + skip, scanY0, scanY1, uiColors);
      const after2 = measureColBgFlatFraction(data, width, x0 + skip + 1, scanY0, scanY1, uiColors);
      if (after1 >= 0.88 && after2 >= 0.88) {
        x0 += skip;
        jumpedThreadLine = true;
        break;
      }
    }
    if (!jumpedThreadLine) break;
  }

  let x1 = width;
  while (width - x1 < maxRightTrim && x1 > x0 + 16) {
    const bgFrac = measureColBgFlatFraction(data, width, x1 - 1, scanY0, scanY1, uiColors);
    if (bgFrac >= 0.86) {
      x1 -= 1;
    } else {
      break;
    }
  }

  // Trim 1–2px crisp outer UI card border hairlines around [x0, y0, x1, y1]
  for (let pass = 0; pass < 2; pass += 1) {
    if (y0 > 0 && y1 - y0 > 32 && isUniformBorderRow(data, width, y0, x0, x1, uiColors)) {
      y0 += 1;
    }
    if (y1 < height && y1 - y0 > 32 && isUniformBorderRow(data, width, y1 - 1, x0, x1, uiColors)) {
      y1 -= 1;
    }
    if (x0 > 0 && x1 - x0 > 32 && isUniformBorderCol(data, width, x0, y0, y1, uiColors)) {
      x0 += 1;
    }
    if (x1 < width && x1 - x0 > 32 && isUniformBorderCol(data, width, x1 - 1, y0, y1, uiColors)) {
      x1 -= 1;
    }
  }

  // Preserve raw card top/bottom edges before optional rounded-corner trim so seam
  // checks always compare UI chrome just outside the card against media inside it.
  const rawY0 = y0;
  const rawY1 = y1;

  // Detect and trim rounded card corner background wedges when card margins exist
  const leftMarginFracRaw = x0 / width;
  const rightMarginFracRaw = (width - x1) / width;
  const hasCardMargins = leftMarginFracRaw >= 0.012 || rightMarginFracRaw >= 0.012;
  let hasRoundedCardMargins = false;
  let appliedCornerInset = 0;
  if (hasCardMargins) {
    const cornerInset = detectRoundedCornerInset(data, width, height, x0, y0, x1, y1, uiColors);
    if (
      cornerInset >= 2 &&
      y1 - y0 - cornerInset * 2 >= Math.round(height * MIN_CROP_HEIGHT_FRACTION)
    ) {
      y0 += cornerInset;
      y1 -= cornerInset;
      appliedCornerInset = cornerInset;
      hasRoundedCardMargins = true;
    }
  }

  const cropW = x1 - x0;
  const cropH = y1 - y0;
  const cropWidthFrac = cropW / width;
  const cropHeightFrac = cropH / height;
  const removedAreaFraction = clamp(1 - cropWidthFrac * cropHeightFrac, 0, 1);

  if (cropWidthFrac < MIN_CROP_WIDTH_FRACTION || cropHeightFrac < MIN_CROP_HEIGHT_FRACTION) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "no-media-region",
      "Candidate media region was too small to safely auto-crop.",
      phoneAspect,
    );
  }

  if (removedAreaFraction < MIN_REMOVED_AREA_FRACTION) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "full-frame-media",
      "Image already fills nearly the entire frame; no screenshot chrome crop needed.",
      phoneAspect,
    );
  }

  const cropRect: NormalizedCropRect = {
    x: roundMetric(x0 / width, 4),
    y: roundMetric(y0 / height, 4),
    width: roundMetric(cropW / width, 4),
    height: roundMetric(cropH / height, 4),
  };
  const cropPx = resolvePixelCropRect(cropRect, sourceWidth, sourceHeight);
  if (cropPx.width < MIN_CROP_PIXELS_W || cropPx.height < MIN_CROP_PIXELS_H) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "no-media-region",
      "Cropped image dimensions would be too small.",
      phoneAspect,
    );
  }

  // Stage 5: Inspect removed top/bottom bands & horizontal seams for strict anti-FP verification
  const topBarFraction = y0 / height;
  const bottomBarFraction = (height - y1) / height;
  const leftMarginFraction = x0 / width;
  const rightMarginFraction = (width - x1) / width;

  const analyzeRemovedBand = (startRowIdx: number, endRowIdx: number) => {
    const count = Math.max(0, endRowIdx - startRowIdx);
    if (count === 0) {
      return {
        present: false,
        meanFlatUi: 0,
        flatUiRowFrac: 0,
        pureBarFracOfImage: 0,
        maxContiguousPureBarFrac: 0,
        textIconCount: 0,
        darkRows: 0,
        lightRows: 0,
      };
    }
    let flatSum = 0;
    let flatUiRows = 0;
    let pureBarRows = 0;
    let curContiguousPure = 0;
    let maxContiguousPure = 0;
    let textIconCount = 0;
    let darkRows = 0;
    let lightRows = 0;
    for (let r = startRowIdx; r < endRowIdx; r += 1) {
      const rp = rows[r]!;
      flatSum += Math.max(rp.bgFlatFrac, rp.flatNeutralFrac);
      if (rp.isFlatUiRow) flatUiRows += 1;
      if (rp.isUniformBar) {
        pureBarRows += 1;
        curContiguousPure += 1;
        if (curContiguousPure > maxContiguousPure) maxContiguousPure = curContiguousPure;
      } else {
        curContiguousPure = 0;
      }
      if (rp.isTextOrIconRow) textIconCount += 1;
      const col = uiColors[rp.dominantColorIdx];
      if (col?.polarity === "dark") darkRows += 1;
      else if (col?.polarity === "light") lightRows += 1;
    }
    return {
      present: count / numRows >= 0.035,
      meanFlatUi: flatSum / count,
      flatUiRowFrac: flatUiRows / count,
      pureBarFracOfImage: pureBarRows / numRows,
      maxContiguousPureBarFrac: maxContiguousPure / numRows,
      textIconCount,
      darkRows,
      lightRows,
    };
  };

  const topBand = analyzeRemovedBand(0, best.startIdx);
  const botBand = analyzeRemovedBand(best.endIdx, numRows);

  const hasTopChrome =
    topBand.present && topBand.meanFlatUi >= 0.64 && topBand.flatUiRowFrac >= 0.72;
  const hasBottomChrome =
    botBand.present && botBand.meanFlatUi >= 0.64 && botBand.flatUiRowFrac >= 0.72;

  if (!hasTopChrome && !hasBottomChrome) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "low-confidence",
      "Surrounding regions did not look like flat mobile UI chrome or letterbox bars.",
      phoneAspect,
    );
  }

  const totalTextIconRows =
    (hasTopChrome ? topBand.textIconCount : 0) + (hasBottomChrome ? botBand.textIconCount : 0);
  const hasUiTextOrIcons = totalTextIconRows >= 2;
  const hasBothLetterboxBars =
    hasTopChrome &&
    hasBottomChrome &&
    topBand.maxContiguousPureBarFrac >= 0.05 &&
    botBand.maxContiguousPureBarFrac >= 0.05;

  let layoutKind: ScreenshotLayoutKind = "none";
  if (hasUiTextOrIcons) {
    const hasThickSolidBar =
      topBand.maxContiguousPureBarFrac >= 0.14 || botBand.maxContiguousPureBarFrac >= 0.14;
    layoutKind = hasThickSolidBar ? "mixed-chrome" : "social-feed";
  } else if (hasBothLetterboxBars) {
    layoutKind = "letterbox";
  } else {
    // Reject single-side solid bar without UI text/icon chrome (protects skies/floors/studio backdrops)
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "low-confidence",
      "Single uniform border without mobile UI chrome — keeping full image to avoid false crops.",
      phoneAspect,
    );
  }

  const seamX0 = Math.min(x1 - 12, x0 + appliedCornerInset);
  const seamX1 = Math.max(seamX0 + 12, x1 - appliedCornerInset);
  const topSeam = hasTopChrome
    ? measureHorizontalSeam(data, width, height, rawY0, "top", seamX0, seamX1, uiColors)
    : 0;
  const botSeam = hasBottomChrome
    ? measureHorizontalSeam(data, width, height, rawY1 - 1, "bottom", seamX0, seamX1, uiColors)
    : 0;
  const maxSeam = Math.max(topSeam, botSeam);
  const avgActiveSeam =
    hasTopChrome && hasBottomChrome ? 0.5 * (topSeam + botSeam) : hasTopChrome ? topSeam : botSeam;

  const spanConsistency = measureSpanRectangularity(data, width, x0, y0, x1, y1, uiColors);

  // Strict seam + rectangularity anti-FP gates
  const hasSharpHorizontalSeam =
    layoutKind === "letterbox"
      ? topSeam >= 0.42 && botSeam >= 0.42
      : maxSeam >= 0.42 && avgActiveSeam >= 0.34;
  const minSpanReq = layoutKind === "letterbox" ? 0.78 : 0.7;

  if (!hasSharpHorizontalSeam || spanConsistency < minSpanReq) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "low-confidence",
      "No clean rectangular screenshot seam stood out from the scene; keeping full image.",
      phoneAspect,
    );
  }

  // Compute composite confidence score in [0, 1]
  let aspectScore = phoneAspect ? 1.0 : aspect >= 1.45 && aspect <= 2.75 ? 0.72 : 0.42;
  if (options.hasScreenshotProfile) {
    aspectScore = Math.min(1, aspectScore + 0.14);
  }

  const activeBandFlat =
    hasTopChrome && hasBottomChrome
      ? 0.5 * (topBand.meanFlatUi + botBand.meanFlatUi)
      : hasTopChrome
        ? topBand.meanFlatUi
        : botBand.meanFlatUi;
  const chromeScore = clamp(
    0.5 * clamp((activeBandFlat - 0.55) / 0.4, 0, 1) +
      0.25 * (hasTopChrome && hasBottomChrome ? 1 : 0.55) +
      0.25 * (hasUiTextOrIcons || hasBothLetterboxBars ? 1 : 0.3),
    0,
    1,
  );
  const seamScore = clamp((avgActiveSeam - 0.25) / 0.6, 0, 1);
  const rectScore = clamp((spanConsistency - 0.6) / 0.35, 0, 1);

  const confidence = roundMetric(
    clamp(0.24 * aspectScore + 0.34 * chromeScore + 0.26 * seamScore + 0.16 * rectScore, 0, 1),
    3,
  );

  // Partially cropped non-phone-aspect screenshots require stronger UI chrome evidence
  const minConfidence = aspect < 1.45 && !options.hasScreenshotProfile ? 0.68 : 0.58;
  if (
    confidence < minConfidence ||
    (aspect < 1.45 && !hasUiTextOrIcons && !options.hasScreenshotProfile)
  ) {
    return makeNoDetection(
      sourceWidth,
      sourceHeight,
      "low-confidence",
      "Screenshot framing confidence was below auto-crop threshold; keeping full image.",
      phoneAspect,
    );
  }

  const totalDark =
    (hasTopChrome ? topBand.darkRows : 0) + (hasBottomChrome ? botBand.darkRows : 0);
  const totalLight =
    (hasTopChrome ? topBand.lightRows : 0) + (hasBottomChrome ? botBand.lightRows : 0);
  let chromeTheme: ScreenshotChromeTheme = "none";
  if (
    totalDark > 0 &&
    totalLight > 0 &&
    Math.min(totalDark, totalLight) / (totalDark + totalLight) >= 0.18
  ) {
    chromeTheme = "mixed";
  } else if (totalDark >= totalLight && totalDark > 0) {
    chromeTheme = "dark";
  } else if (totalLight > 0) {
    chromeTheme = "light";
  }

  const trimmedPct = Math.round(removedAreaFraction * 100);
  const layoutSummary =
    layoutKind === "letterbox"
      ? `Detected letterbox bars around the image (${trimmedPct}% border area trimmed).`
      : `Detected phone screenshot UI around the image (${trimmedPct}% app bars/chrome trimmed).`;

  return {
    detected: true,
    confidence,
    layoutKind,
    chromeTheme,
    cropRect,
    cropPx,
    removedAreaFraction: roundMetric(removedAreaFraction, 4),
    cues: {
      phoneAspect,
      topBarFraction: roundMetric(topBarFraction, 4),
      bottomBarFraction: roundMetric(bottomBarFraction, 4),
      leftMarginFraction: roundMetric(leftMarginFraction, 4),
      rightMarginFraction: roundMetric(rightMarginFraction, 4),
      hasTopChrome,
      hasBottomChrome,
      hasSharpHorizontalSeam,
      hasUiTextOrIcons,
      hasRoundedCardMargins,
    },
    reason: "detected",
    summary: layoutSummary,
  };
}
