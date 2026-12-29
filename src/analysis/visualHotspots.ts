/**
 * Real Spatial AI Hotspot Map math: 3×3 overlapping crop planning, smooth
 * bilinear RGBA heat overlay rendering, peak-region summarization, and
 * CSP-safe PNG blob URL generation.
 *
 * Every tile score comes from the actual on-device ONNX visual model — never
 * synthetic noise, fake probabilities, or hardcoded masks. Scores are visual
 * clues, not proof of tampering or authorship.
 */

import { rasterToObjectUrl } from "./channelForensics";
import type { RasterBuffer } from "./pixelForensics";
import type { NormalizedCropRect } from "./screenshotCrop";
import type { VisualBackend, VisualCroppedRegion } from "./visualModel";

export const HOTSPOT_GRID_ROWS = 3;
export const HOTSPOT_GRID_COLS = 3;
/** Each tile covers 50% of image width/height so adjacent 3×3 crops overlap smoothly. */
export const HOTSPOT_TILE_FRACTION = 0.5;
/** Maximum long edge for the rendered bilinear RGBA heatmap overlay. */
export const HOTSPOT_HEATMAP_MAX_EDGE = 512;
/** Score spread below which the 3×3 map is described as broadly uniform. */
export const HOTSPOT_UNIFORM_SPREAD = 0.06;

export const HOTSPOT_HONESTY_NOTE =
  "Shows which image regions scored highest in the on-device model — visual clue, not proof of tampering.";

export type HotspotRegionLabel =
  | "Upper-left"
  | "Upper-center"
  | "Upper-right"
  | "Middle-left"
  | "Center"
  | "Middle-right"
  | "Lower-left"
  | "Lower-center"
  | "Lower-right";

export const HOTSPOT_REGION_LABELS: readonly HotspotRegionLabel[] = [
  "Upper-left",
  "Upper-center",
  "Upper-right",
  "Middle-left",
  "Center",
  "Middle-right",
  "Lower-left",
  "Lower-center",
  "Lower-right",
];

export type HotspotGridOptions = {
  rows?: number;
  cols?: number;
  tileFraction?: number;
};

export type HotspotTileRect = {
  /** Zero-based row-major tile index (0..8 for 3×3). */
  index: number;
  row: number;
  col: number;
  regionLabel: HotspotRegionLabel;
  /** Pixel origin (inclusive) and size in source image coordinates. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Normalized [0, 1] bounding rectangle in source image coordinates. */
  rect: NormalizedCropRect;
  /** Normalized [0, 1] center X coordinate of this tile. */
  centerX: number;
  /** Normalized [0, 1] center Y coordinate of this tile. */
  centerY: number;
};

export type HotspotTileScore = HotspotTileRect & {
  /** Real on-device ONNX model score in [0, 1] for this crop. */
  score: number;
  /** Optional raw pre-calibration logit from the model output. */
  rawLogit: number | null;
};

export type HotspotPeakSummary = {
  /** Peak region labels in descending score order (1 or 2 when closely tied). */
  peakRegions: HotspotRegionLabel[];
  /** Plain-English summary, e.g. "Upper-left & center regions scored highest". */
  description: string;
  /** Highest tile score in [0, 1]. */
  maxScore: number;
  /** Lowest tile score in [0, 1]. */
  minScore: number;
  /** Mean tile score in [0, 1]. */
  meanScore: number;
  /** Spread (`maxScore - minScore`) in [0, 1]. */
  spread: number;
  /** True when scores are broadly flat across the grid (`spread < HOTSPOT_UNIFORM_SPREAD`). */
  uniform: boolean;
};

export type VisualHotspotResult = {
  modelId: string;
  modelLabel: string;
  backend: VisualBackend;
  rows: number;
  cols: number;
  imageWidth: number;
  imageHeight: number;
  tiles: HotspotTileScore[];
  peak: HotspotPeakSummary;
  inferenceMs: number;
  loadMs: number;
  croppedRegion?: VisualCroppedRegion;
  inputSha256?: string;
};

export type RenderHotspotHeatmapOptions = {
  maxEdge?: number;
};

type RgbaStop = readonly [number, number, number, number, number];

/**
 * Perceptual cool-to-warm overlay ramp grounded in real [0, 1] model scores:
 * low scores stay cool translucent blue (never falsely red on real photos),
 * while elevated scores shift smoothly through teal, warm gold, coral-orange,
 * and vivid crimson with rising opacity.
 */
const HOTSPOT_COLOR_STOPS: readonly RgbaStop[] = [
  [0.0, 42, 86, 180, 96],
  [0.25, 46, 142, 188, 118],
  [0.45, 98, 184, 136, 144],
  [0.65, 244, 192, 54, 182],
  [0.82, 238, 104, 42, 214],
  [1.0, 220, 32, 48, 240],
];

const HOTSPOT_RGBA_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let s0 = HOTSPOT_COLOR_STOPS[0]!;
    let s1 = HOTSPOT_COLOR_STOPS[HOTSPOT_COLOR_STOPS.length - 1]!;
    for (let k = 0; k < HOTSPOT_COLOR_STOPS.length - 1; k += 1) {
      const a = HOTSPOT_COLOR_STOPS[k]!;
      const b = HOTSPOT_COLOR_STOPS[k + 1]!;
      if (t >= a[0] && t <= b[0]) {
        s0 = a;
        s1 = b;
        break;
      }
    }
    const span = s1[0] - s0[0];
    const u = span > 0 ? (t - s0[0]) / span : 0;
    lut[i * 4] = Math.round(s0[1] + (s1[1] - s0[1]) * u);
    lut[i * 4 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u);
    lut[i * 4 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u);
    lut[i * 4 + 3] = Math.round(s0[4] + (s1[4] - s0[4]) * u);
  }
  return lut;
})();

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function regionLabelForPosition(
  row: number,
  col: number,
  rows: number,
  cols: number,
  centerX: number,
  centerY: number,
): HotspotRegionLabel {
  if (rows === 3 && cols === 3) {
    return HOTSPOT_REGION_LABELS[row * 3 + col] ?? "Center";
  }
  const vIdx = centerY < 1 / 3 ? 0 : centerY > 2 / 3 ? 2 : 1;
  const hIdx = centerX < 1 / 3 ? 0 : centerX > 2 / 3 ? 2 : 1;
  return HOTSPOT_REGION_LABELS[vIdx * 3 + hIdx] ?? "Center";
}

/**
 * Generates an overlapping 3×3 (9-tile) grid of crop rectangles covering the
 * entire image smoothly so the on-device ViT-384 session can score every zone
 * without dropping edge context.
 */
export function buildHotspotGrid(
  width: number,
  height: number,
  options: HotspotGridOptions = {},
): HotspotTileRect[] {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2) {
    throw new RangeError(`Image dimensions must be integers >= 2, got ${width}x${height}`);
  }
  const rows = options.rows ?? HOTSPOT_GRID_ROWS;
  const cols = options.cols ?? HOTSPOT_GRID_COLS;
  const tileFraction = options.tileFraction ?? HOTSPOT_TILE_FRACTION;

  if (!Number.isInteger(rows) || rows < 1 || rows > 5) {
    throw new RangeError(`Hotspot grid rows must be an integer in [1, 5], got ${rows}`);
  }
  if (!Number.isInteger(cols) || cols < 1 || cols > 5) {
    throw new RangeError(`Hotspot grid cols must be an integer in [1, 5], got ${cols}`);
  }
  if (!Number.isFinite(tileFraction) || tileFraction < 0.34 || tileFraction > 0.95) {
    throw new RangeError(`Hotspot tileFraction must be in [0.34, 0.95], got ${tileFraction}`);
  }

  const tileW = Math.max(2, Math.min(width, Math.round(width * tileFraction)));
  const tileH = Math.max(2, Math.min(height, Math.round(height * tileFraction)));
  const maxX = Math.max(0, width - tileW);
  const maxY = Math.max(0, height - tileH);

  const tiles: HotspotTileRect[] = [];
  let index = 0;
  for (let row = 0; row < rows; row += 1) {
    const fy = rows === 1 ? 0.5 : row / (rows - 1);
    const y = Math.round(fy * maxY);
    for (let col = 0; col < cols; col += 1) {
      const fx = cols === 1 ? 0.5 : col / (cols - 1);
      const x = Math.round(fx * maxX);
      const centerX = (x + tileW / 2) / width;
      const centerY = (y + tileH / 2) / height;
      tiles.push({
        index,
        row,
        col,
        regionLabel: regionLabelForPosition(row, col, rows, cols, centerX, centerY),
        x,
        y,
        width: tileW,
        height: tileH,
        rect: {
          x: x / width,
          y: y / height,
          width: tileW / width,
          height: tileH / height,
        },
        centerX,
        centerY,
      });
      index += 1;
    }
  }
  return tiles;
}

/**
 * Slices a dedicated contiguous RGBA copy for a single hotspot tile without
 * mutating or aliasing the caller's source raster buffer.
 */
export function sliceHotspotTile(
  raster: RasterBuffer,
  tile: Pick<HotspotTileRect, "x" | "y" | "width" | "height">,
): RasterBuffer {
  const cw = Math.max(1, Math.min(raster.width, Math.round(tile.width)));
  const ch = Math.max(1, Math.min(raster.height, Math.round(tile.height)));
  const x = Math.max(0, Math.min(raster.width - cw, Math.round(tile.x)));
  const y = Math.max(0, Math.min(raster.height - ch, Math.round(tile.y)));
  const out = new Uint8ClampedArray(cw * ch * 4);
  const rowBytes = cw * 4;
  for (let row = 0; row < ch; row += 1) {
    const srcStart = ((y + row) * raster.width + x) * 4;
    out.set(raster.data.subarray(srcStart, srcStart + rowBytes), row * rowBytes);
  }
  return { width: cw, height: ch, data: out };
}

/**
 * Bilinearly interpolates a `rows × cols` grid of [0, 1] tile scores at
 * normalized image coordinates `(u, v)`. Reproduces exact tile scores at each
 * tile center and clamps smoothly toward the outer image margins.
 */
export function sampleBilinearHotspotScore(
  gridScores: readonly number[],
  rows: number,
  cols: number,
  u: number,
  v: number,
  centerBounds?: { minX: number; maxX: number; minY: number; maxY: number },
): number {
  if (gridScores.length !== rows * cols || rows < 1 || cols < 1) {
    throw new RangeError(
      `Expected ${rows * cols} grid scores for ${rows}x${cols} grid, got ${gridScores.length}`,
    );
  }
  const minX = centerBounds?.minX ?? (cols > 1 ? 0.25 : 0.5);
  const maxX = centerBounds?.maxX ?? (cols > 1 ? 0.75 : 0.5);
  const minY = centerBounds?.minY ?? (rows > 1 ? 0.25 : 0.5);
  const maxY = centerBounds?.maxY ?? (rows > 1 ? 0.75 : 0.5);

  const gx =
    cols <= 1 || maxX <= minX ? 0 : clamp(((u - minX) / (maxX - minX)) * (cols - 1), 0, cols - 1);
  const gy =
    rows <= 1 || maxY <= minY ? 0 : clamp(((v - minY) / (maxY - minY)) * (rows - 1), 0, rows - 1);

  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(cols - 1, x0 + 1);
  const y1 = Math.min(rows - 1, y0 + 1);
  const tx = gx - x0;
  const ty = gy - y0;

  const s00 = clamp(gridScores[y0 * cols + x0] ?? 0, 0, 1);
  const s10 = clamp(gridScores[y0 * cols + x1] ?? 0, 0, 1);
  const s01 = clamp(gridScores[y1 * cols + x0] ?? 0, 0, 1);
  const s11 = clamp(gridScores[y1 * cols + x1] ?? 0, 0, 1);

  const top = s00 + (s10 - s00) * tx;
  const bottom = s01 + (s11 - s01) * tx;
  return clamp(top + (bottom - top) * ty, 0, 1);
}

/** Maps a finite [0, 1] hotspot score to its perceptual [R, G, B, A] overlay color. */
export function scoreToHotspotRgba(score: number): readonly [number, number, number, number] {
  const idx = Math.round(clamp(score, 0, 1) * 255) * 4;
  return [
    HOTSPOT_RGBA_LUT[idx] ?? 0,
    HOTSPOT_RGBA_LUT[idx + 1] ?? 0,
    HOTSPOT_RGBA_LUT[idx + 2] ?? 0,
    HOTSPOT_RGBA_LUT[idx + 3] ?? 0,
  ];
}

/**
 * Computes the peak region summary and plain-English description for a scored
 * hotspot grid, flagging broadly uniform responses honestly instead of
 * exaggerating tiny random variations.
 */
export function summarizeHotspotPeak(tiles: readonly HotspotTileScore[]): HotspotPeakSummary {
  if (tiles.length === 0) {
    throw new RangeError("At least one scored hotspot tile is required.");
  }

  let sum = 0;
  for (const tile of tiles) {
    if (!Number.isFinite(tile.score) || tile.score < 0 || tile.score > 1) {
      throw new RangeError(`Hotspot tile score must be finite in [0, 1], got ${tile.score}`);
    }
    sum += tile.score;
  }

  const sorted = [...tiles].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return a.index - b.index;
  });

  const best = sorted[0]!;
  const worst = sorted[sorted.length - 1]!;
  const maxScore = Number(best.score.toFixed(4));
  const minScore = Number(worst.score.toFixed(4));
  const meanScore = Number((sum / tiles.length).toFixed(4));
  const spread = Number(Math.max(0, best.score - worst.score).toFixed(4));
  const uniform = spread < HOTSPOT_UNIFORM_SPREAD;

  if (uniform) {
    const description =
      maxScore < 0.35
        ? "All image regions scored similarly low across the 3×3 grid"
        : minScore >= 0.78
          ? "All image regions scored similarly high across the 3×3 grid"
          : "Model response was relatively even across all image regions";
    return {
      peakRegions: [best.regionLabel],
      description,
      maxScore,
      minScore,
      meanScore,
      spread,
      uniform: true,
    };
  }

  const second = sorted[1];
  const closeThreshold = Math.max(0.04, spread * 0.18);
  const peakRegions: HotspotRegionLabel[] =
    second && best.score - second.score <= closeThreshold && second.regionLabel !== best.regionLabel
      ? [best.regionLabel, second.regionLabel]
      : [best.regionLabel];

  const basePhrase =
    peakRegions.length === 2
      ? `${peakRegions[0]} & ${peakRegions[1]!.toLowerCase()} regions scored highest`
      : `${peakRegions[0]} region scored highest`;

  const description = maxScore < 0.35 ? `${basePhrase} (all regions stayed low)` : basePhrase;

  return {
    peakRegions,
    description,
    maxScore,
    minScore,
    meanScore,
    spread,
    uniform: false,
  };
}

/**
 * Renders a smooth bilinearly interpolated RGBA heat overlay from real tile
 * scores, preserving the source image's aspect ratio up to `maxEdge`.
 */
export function renderHotspotHeatmapRgba(
  input: Pick<VisualHotspotResult, "tiles" | "rows" | "cols" | "imageWidth" | "imageHeight">,
  options: RenderHotspotHeatmapOptions = {},
): RasterBuffer {
  const { tiles, rows, cols, imageWidth, imageHeight } = input;
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    throw new RangeError(`Invalid hotspot grid dimensions: ${rows}x${cols}`);
  }
  if (tiles.length !== rows * cols) {
    throw new RangeError(`Expected ${rows * cols} hotspot tiles, got ${tiles.length}`);
  }
  if (
    !Number.isFinite(imageWidth) ||
    !Number.isFinite(imageHeight) ||
    imageWidth < 1 ||
    imageHeight < 1
  ) {
    throw new RangeError(`Invalid source image dimensions: ${imageWidth}x${imageHeight}`);
  }

  const maxEdge = Math.max(
    16,
    Math.min(1024, Math.floor(options.maxEdge ?? HOTSPOT_HEATMAP_MAX_EDGE)),
  );
  const longest = Math.max(imageWidth, imageHeight);
  const scale = longest > maxEdge ? maxEdge / longest : 1;
  const outWidth = Math.max(1, Math.round(imageWidth * scale));
  const outHeight = Math.max(1, Math.round(imageHeight * scale));

  const gridScores = new Array<number>(rows * cols).fill(0);
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;

  for (const tile of tiles) {
    if (tile.row < 0 || tile.row >= rows || tile.col < 0 || tile.col >= cols) {
      throw new RangeError(`Hotspot tile (${tile.row}, ${tile.col}) is outside ${rows}x${cols}`);
    }
    if (!Number.isFinite(tile.score) || tile.score < 0 || tile.score > 1) {
      throw new RangeError(`Hotspot tile score must be finite in [0, 1], got ${tile.score}`);
    }
    gridScores[tile.row * cols + tile.col] = tile.score;
    if (tile.centerX < minX) minX = tile.centerX;
    if (tile.centerX > maxX) maxX = tile.centerX;
    if (tile.centerY < minY) minY = tile.centerY;
    if (tile.centerY > maxY) maxY = tile.centerY;
  }

  const centerBounds = { minX, maxX, minY, maxY };
  const data = new Uint8ClampedArray(outWidth * outHeight * 4);

  for (let py = 0; py < outHeight; py += 1) {
    const v = (py + 0.5) / outHeight;
    for (let px = 0; px < outWidth; px += 1) {
      const u = (px + 0.5) / outWidth;
      const score = sampleBilinearHotspotScore(gridScores, rows, cols, u, v, centerBounds);
      const lutIdx = Math.round(score * 255) * 4;
      const outIdx = (py * outWidth + px) * 4;
      data[outIdx] = HOTSPOT_RGBA_LUT[lutIdx]!;
      data[outIdx + 1] = HOTSPOT_RGBA_LUT[lutIdx + 1]!;
      data[outIdx + 2] = HOTSPOT_RGBA_LUT[lutIdx + 2]!;
      data[outIdx + 3] = HOTSPOT_RGBA_LUT[lutIdx + 3]!;
    }
  }

  return { width: outWidth, height: outHeight, data };
}

/**
 * Encodes a rendered hotspot heatmap into a CSP-safe PNG `blob:` object URL via
 * `canvas.toBlob()` + `URL.createObjectURL()`. Callers MUST revoke the URL via
 * `URL.revokeObjectURL(url)` on unmount, hide, or re-run.
 */
export async function renderHotspotHeatmapBlobUrl(
  input: Pick<VisualHotspotResult, "tiles" | "rows" | "cols" | "imageWidth" | "imageHeight">,
  options: RenderHotspotHeatmapOptions = {},
): Promise<string> {
  const raster = renderHotspotHeatmapRgba(input, options);
  return await rasterToObjectUrl(raster);
}
