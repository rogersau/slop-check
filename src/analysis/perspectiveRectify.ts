/**
 * Pure, dependency-free perspective rectification (8-DOF DLT homography +
 * bilinear/bicubic inverse warping) and gentle halftone de-screening for
 * photographed printed posters.
 *
 * Operates strictly on decoded RGBA `RasterBuffer` copies — never mutates
 * caller-supplied buffers or original image bytes, never makes network
 * requests, and never emits NaN/Infinity.
 */

import type { RasterBuffer } from "./pixelForensics.ts";
import type { NormalizedCropRect } from "./screenshotCrop.ts";

export type Point2D = {
  x: number;
  y: number;
};

/** Ordered quad corners in screen coordinates (x right, y down): [TL, TR, BR, BL]. */
export type PosterQuad = readonly [Point2D, Point2D, Point2D, Point2D];

/** Row-major 3x3 projective homography matrix [h0..h8]. */
export type HomographyMatrix = readonly [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

export type HomographyResult = {
  /** Forward 3x3 homography mapping source quad -> destination rectangle/quad. */
  forward: HomographyMatrix;
  /** Inverse 3x3 homography mapping destination rectangle/quad -> source quad. */
  inverse: HomographyMatrix;
  /** Smallest normalized pivot magnitude during Gaussian elimination (larger = better conditioned). */
  minPivot: number;
};

export type QuadValidationResult =
  | {
      valid: true;
      /** Unsigned polygon area in the quad's own coordinate units. */
      area: number;
      /** Screen-space winding orientation ("cw" is canonical [TL, TR, BR, BL]). */
      orientation: "cw" | "ccw";
    }
  | {
      valid: false;
      reason: string;
    };

export type RectifyCoordinateMode = "auto" | "normalized" | "pixels";
export type RectifyInterpolation = "bilinear" | "bicubic";

export type RectifyPosterOptions = {
  /** Output width in pixels. Auto-estimated from quad edges if omitted. */
  outputWidth?: number;
  /** Output height in pixels. Auto-estimated from quad edges if omitted. */
  outputHeight?: number;
  /** Upper bound for auto-estimated output dimensions (default 1280, matching DEFAULT_MAX_RECTIFY_DIMENSION). */
  maxDimension?: number;
  /** How to interpret quad coordinates (default "auto"). */
  coordinateMode?: RectifyCoordinateMode;
  /** Resampling kernel for inverse warp (default "bilinear"). */
  interpolation?: RectifyInterpolation;
  /** Sampling policy outside source image bounds (default "clamp"). */
  outOfBoundsMode?: "clamp" | "fill";
  /** RGBA fill used when `outOfBoundsMode === "fill"` (default opaque black). */
  fillColor?: readonly [number, number, number, number];
};

export type RectifyPosterResult = RasterBuffer & {
  homography: HomographyResult;
  srcQuadPx: PosterQuad;
  interpolation: RectifyInterpolation;
};

export type DescreenMethod = "auto" | "fft-notch" | "lowpass";

export type DescreenHalftoneOptions = {
  /** Filtering strategy: "auto" (adaptive FFT notch + mild chroma polish), "fft-notch", or "lowpass". */
  method?: DescreenMethod;
  /** Notch attenuation depth in [0.1, 0.98] for FFT notch mode (default 0.92). */
  notchDepth?: number;
  /** Gaussian notch width in FFT frequency bins (default 2.0). */
  notchSigmaBins?: number;
  /** Minimum spectral peak prominence threshold to notch (default 3.6 SNR for per-tile FFT notch, 4.2 ratio for lowpass metering). */
  peakThreshold?: number;
  /** Separable Gaussian sigma in pixels when using "lowpass" mode (default 0.9). */
  lowpassSigma?: number;
  /** Apply mild planar illumination flattening to suppress uneven room light (default true). */
  flattenIllumination?: boolean;
  /** Illumination flattening blend strength in [0, 1] (default 0.55). */
  illuminationStrength?: number;
};

export type DescreenHalftoneResult = RasterBuffer & {
  method: DescreenMethod;
  appliedNotches: number;
  lumaNotches: number;
  chromaNotches: number;
  peakAttenuationDb: number;
  illuminationFlattened: boolean;
};

export const FULL_FRAME_QUAD: PosterQuad = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
];

export const DEFAULT_MAX_RECTIFY_DIMENSION = 1280;
export const MAX_SAFE_RECTIFY_DIMENSION = 4096;
export const MAX_SAFE_DESCREEN_DIMENSION = 2048;
export const MAX_SAFE_DESCREEN_PIXELS = 4_194_304;

const MIN_PIVOT_EPS = 1e-9;
const MIN_DET_EPS = 1e-12;
const MIN_EDGE_EPS = 1e-6;
const MIN_TRIANGLE_RATIO = 0.015;
/** Rejects near-collinear/needle corners (< ~10 deg or > ~170 deg). */
const MAX_CORNER_COS_ABS = 0.985;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function clampByte(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.floor(value + 0.5);
}

function roundMetric(value: number, decimals = 3): number {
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

function isFinitePoint(p: Point2D | null | undefined): p is Point2D {
  return p !== null && p !== undefined && Number.isFinite(p.x) && Number.isFinite(p.y);
}

function cross2d(a: Point2D, b: Point2D, c: Point2D): number {
  return (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
}

/**
 * Orders 4 arbitrary corner points into canonical screen-space `[TL, TR, BR, BL]`
 * clockwise order.
 */
export function orderQuadCorners(
  points: readonly [Point2D, Point2D, Point2D, Point2D],
): PosterQuad {
  const cx = 0.25 * (points[0].x + points[1].x + points[2].x + points[3].x);
  const cy = 0.25 * (points[0].y + points[1].y + points[2].y + points[3].y);

  // Sort clockwise around centroid in screen space (x right, y down -> increasing atan2(dy, dx))
  const sorted = [...points].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx),
  );

  // Rotate so top-left (minimum x + y) sits at index 0
  let tlIdx = 0;
  let minSum = Number.POSITIVE_INFINITY;
  for (let i = 0; i < 4; i += 1) {
    const p = sorted[i]!;
    const s = p.x + p.y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }

  return [
    sorted[tlIdx % 4]!,
    sorted[(tlIdx + 1) % 4]!,
    sorted[(tlIdx + 2) % 4]!,
    sorted[(tlIdx + 3) % 4]!,
  ];
}

/**
 * Validates that a 4-point poster quad has finite coordinates, non-zero edges,
 * no collinear triples, and forms a strictly convex simple quadrilateral.
 */
export function validatePosterQuad(quad: PosterQuad): QuadValidationResult {
  if (!Array.isArray(quad) || quad.length !== 4) {
    return { valid: false, reason: "Quad must contain exactly 4 corner points." };
  }

  for (let i = 0; i < 4; i += 1) {
    if (!isFinitePoint(quad[i])) {
      return { valid: false, reason: `Corner ${i} contains non-finite coordinates.` };
    }
  }

  const [p0, p1, p2, p3] = quad;
  const edgeLens = [
    Math.hypot(p1.x - p0.x, p1.y - p0.y),
    Math.hypot(p2.x - p1.x, p2.y - p1.y),
    Math.hypot(p3.x - p2.x, p3.y - p2.y),
    Math.hypot(p0.x - p3.x, p0.y - p3.y),
  ];
  const perimeter = edgeLens[0]! + edgeLens[1]! + edgeLens[2]! + edgeLens[3]!;
  if (perimeter <= MIN_EDGE_EPS * 4) {
    return { valid: false, reason: "Quad perimeter is degenerate (coincident corners)." };
  }
  const minEdge = Math.min(...edgeLens);
  if (minEdge <= Math.max(MIN_EDGE_EPS, perimeter * 1e-4)) {
    return { valid: false, reason: "Quad has a collapsed or coincident edge." };
  }

  const crosses = [
    cross2d(p0, p1, p2),
    cross2d(p1, p2, p3),
    cross2d(p2, p3, p0),
    cross2d(p3, p0, p1),
  ];

  // Signed shoelace area (positive = clockwise in screen coordinates x-right, y-down)
  const signedArea =
    0.5 *
    (p0.x * p1.y -
      p1.x * p0.y +
      (p1.x * p2.y - p2.x * p1.y) +
      (p2.x * p3.y - p3.x * p2.y) +
      (p3.x * p0.y - p0.x * p3.y));
  const area = Math.abs(signedArea);

  // Bounding scale for collinearity guard
  const scaleSq = (perimeter * perimeter) / 16;
  if (area <= Math.max(MIN_DET_EPS, scaleSq * 1e-4)) {
    return { valid: false, reason: "Quad area is near zero (collinear or collapsed)." };
  }

  const allPositive = crosses.every((c) => c > 0);
  const allNegative = crosses.every((c) => c < 0);
  if (!allPositive && !allNegative) {
    return {
      valid: false,
      reason: "Quad is non-convex, self-intersecting, or has collinear vertices.",
    };
  }

  // Every corner triangle must hold a non-trivial fraction of the quad's area
  // and every interior corner angle must stay away from 0 / 180 deg.
  for (let i = 0; i < 4; i += 1) {
    const triArea = 0.5 * Math.abs(crosses[i]!);
    if (triArea < area * MIN_TRIANGLE_RATIO) {
      return { valid: false, reason: "Three quad corners are nearly collinear." };
    }
    const prev = quad[(i + 3) % 4]!;
    const curr = quad[i]!;
    const next = quad[(i + 1) % 4]!;
    const v1x = prev.x - curr.x;
    const v1y = prev.y - curr.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const denom = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
    const cosAngle = denom > MIN_DET_EPS ? (v1x * v2x + v1y * v2y) / denom : 1;
    if (!Number.isFinite(cosAngle) || Math.abs(cosAngle) > MAX_CORNER_COS_ABS) {
      return { valid: false, reason: "Quad contains a degenerate acute/reflex corner angle." };
    }
  }

  return {
    valid: true,
    area,
    orientation: allPositive ? "cw" : "ccw",
  };
}

/* ==========================================================================
   3x3 Homography Math & 8-DOF Normalized DLT Solver
   ========================================================================== */

function multiply3x3(a: HomographyMatrix, b: HomographyMatrix): HomographyMatrix {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

function normalizeHomography(m: HomographyMatrix): HomographyMatrix | null {
  for (let i = 0; i < 9; i += 1) {
    if (!Number.isFinite(m[i]!)) return null;
  }
  const scale =
    Math.abs(m[8]) > 1e-10
      ? m[8]
      : Math.hypot(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
  if (!Number.isFinite(scale) || Math.abs(scale) < MIN_DET_EPS) {
    return null;
  }
  const inv = 1 / scale;
  return [
    m[0] * inv,
    m[1] * inv,
    m[2] * inv,
    m[3] * inv,
    m[4] * inv,
    m[5] * inv,
    m[6] * inv,
    m[7] * inv,
    m[8] * inv,
  ];
}

/**
 * Inverts a 3x3 projective homography matrix via exact adjugate / determinant.
 * Returns `null` if the matrix is singular or non-finite.
 */
export function invertHomography(m: HomographyMatrix): HomographyMatrix | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;
  const c10 = -(b * i - c * h);
  const c11 = a * i - c * g;
  const c12 = -(a * h - b * g);
  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;

  const det = a * c00 + b * c01 + c * c02;
  if (!Number.isFinite(det) || Math.abs(det) < MIN_DET_EPS) {
    return null;
  }

  const invDet = 1 / det;
  // Adjugate is transpose of cofactor matrix
  return normalizeHomography([
    c00 * invDet,
    c10 * invDet,
    c20 * invDet,
    c01 * invDet,
    c11 * invDet,
    c21 * invDet,
    c02 * invDet,
    c12 * invDet,
    c22 * invDet,
  ]);
}

/**
 * Applies a 3x3 projective homography to point `(x, y)`.
 * Returns `null` if the point maps to infinity (`|w| < 1e-12`).
 */
export function applyHomography(matrix: HomographyMatrix, x: number, y: number): Point2D | null {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  const w = matrix[6] * x + matrix[7] * y + matrix[8];
  if (!Number.isFinite(w) || Math.abs(w) < MIN_DET_EPS) return null;
  const px = (matrix[0] * x + matrix[1] * y + matrix[2]) / w;
  const py = (matrix[3] * x + matrix[4] * y + matrix[5]) / w;
  if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
  return { x: px, y: py };
}

type HartleyNormalization = {
  points: [Point2D, Point2D, Point2D, Point2D];
  transform: HomographyMatrix;
  inverse: HomographyMatrix;
  scale: number;
};

function hartleyNormalize(quad: PosterQuad): HartleyNormalization | null {
  const cx = 0.25 * (quad[0].x + quad[1].x + quad[2].x + quad[3].x);
  const cy = 0.25 * (quad[0].y + quad[1].y + quad[2].y + quad[3].y);

  let meanDist = 0;
  for (let i = 0; i < 4; i += 1) {
    meanDist += Math.hypot(quad[i]!.x - cx, quad[i]!.y - cy);
  }
  meanDist *= 0.25;
  if (!Number.isFinite(meanDist) || meanDist < MIN_EDGE_EPS) {
    return null;
  }

  const s = Math.SQRT2 / meanDist;
  const invS = 1 / s;
  const points: [Point2D, Point2D, Point2D, Point2D] = [
    { x: (quad[0].x - cx) * s, y: (quad[0].y - cy) * s },
    { x: (quad[1].x - cx) * s, y: (quad[1].y - cy) * s },
    { x: (quad[2].x - cx) * s, y: (quad[2].y - cy) * s },
    { x: (quad[3].x - cx) * s, y: (quad[3].y - cy) * s },
  ];

  return {
    points,
    transform: [s, 0, -s * cx, 0, s, -s * cy, 0, 0, 1],
    inverse: [invS, 0, cx, 0, invS, cy, 0, 0, 1],
    scale: meanDist,
  };
}

/**
 * Solves an `8 x 8` linear system `A x = b` via Gaussian elimination with partial pivoting.
 */
function solveLinear8x8(aug: Float64Array[]): { solution: Float64Array; minPivot: number } | null {
  const n = 8;
  let minPivot = Number.POSITIVE_INFINITY;

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col]![col]!);
    for (let r = col + 1; r < n; r += 1) {
      const candidate = Math.abs(aug[r]![col]!);
      if (candidate > pivotAbs) {
        pivotAbs = candidate;
        pivotRow = r;
      }
    }

    if (!Number.isFinite(pivotAbs) || pivotAbs < MIN_PIVOT_EPS) {
      return null;
    }
    if (pivotAbs < minPivot) {
      minPivot = pivotAbs;
    }

    if (pivotRow !== col) {
      const tmp = aug[col]!;
      aug[col] = aug[pivotRow]!;
      aug[pivotRow] = tmp;
    }

    const rowCol = aug[col]!;
    const pivotVal = rowCol[col]!;
    for (let r = col + 1; r < n; r += 1) {
      const rowR = aug[r]!;
      const factor = rowR[col]! / pivotVal;
      if (factor === 0) continue;
      rowR[col] = 0;
      for (let c = col + 1; c <= n; c += 1) {
        rowR[c] = rowR[c]! - factor * rowCol[c]!;
      }
    }
  }

  const solution = new Float64Array(n);
  for (let r = n - 1; r >= 0; r -= 1) {
    const rowR = aug[r]!;
    let rhs = rowR[n]!;
    for (let c = r + 1; c < n; c += 1) {
      rhs -= rowR[c]! * solution[c]!;
    }
    const diag = rowR[r]!;
    if (!Number.isFinite(diag) || Math.abs(diag) < MIN_PIVOT_EPS) {
      return null;
    }
    const val = rhs / diag;
    if (!Number.isFinite(val)) return null;
    solution[r] = val;
  }

  return { solution, minPivot };
}

function sameSignProjectiveDenominators(matrix: HomographyMatrix, quad: PosterQuad): boolean {
  let refSign = 0;
  for (let i = 0; i < 4; i += 1) {
    const p = quad[i]!;
    const w = matrix[6] * p.x + matrix[7] * p.y + matrix[8];
    if (!Number.isFinite(w) || Math.abs(w) < 1e-8) return false;
    const sign = w > 0 ? 1 : -1;
    if (refSign === 0) {
      refSign = sign;
    } else if (sign !== refSign) {
      return false;
    }
  }
  return true;
}

/**
 * Computes an 8-DOF projective homography mapping `srcQuad` -> `dstQuad` using
 * Hartley-normalized Direct Linear Transform (DLT) and partial-pivoting Gaussian
 * elimination. Returns `null` if either quad is degenerate, non-convex,
 * reversed-winding relative to the other, or numerically ill-conditioned.
 */
export function computeHomographyBetweenQuads(
  srcQuad: PosterQuad,
  dstQuad: PosterQuad,
): HomographyResult | null {
  const srcCheck = validatePosterQuad(srcQuad);
  if (!srcCheck.valid) return null;
  const dstCheck = validatePosterQuad(dstQuad);
  if (!dstCheck.valid) return null;
  if (srcCheck.orientation !== dstCheck.orientation) {
    return null;
  }

  const srcNorm = hartleyNormalize(srcQuad);
  const dstNorm = hartleyNormalize(dstQuad);
  if (!srcNorm || !dstNorm) return null;

  // Build 8x9 augmented matrix for normalized correspondences (x, y) -> (u, v)
  const aug: Float64Array[] = [];
  for (let i = 0; i < 4; i += 1) {
    const { x, y } = srcNorm.points[i]!;
    const { x: u, y: v } = dstNorm.points[i]!;
    aug.push(new Float64Array([x, y, 1, 0, 0, 0, -u * x, -u * y, u]));
    aug.push(new Float64Array([0, 0, 0, x, y, 1, -v * x, -v * y, v]));
  }

  const solved = solveLinear8x8(aug);
  if (!solved) return null;

  const h = solved.solution;
  const hNorm: HomographyMatrix = [h[0]!, h[1]!, h[2]!, h[3]!, h[4]!, h[5]!, h[6]!, h[7]!, 1];

  // Denormalize: H = T_dst^-1 * H_norm * T_src
  const forwardRaw = multiply3x3(dstNorm.inverse, multiply3x3(hNorm, srcNorm.transform));
  const forward = normalizeHomography(forwardRaw);
  if (!forward) return null;

  const inverse = invertHomography(forward);
  if (!inverse) return null;

  // Horizon line must never intersect either quadrilateral interior
  if (!sameSignProjectiveDenominators(forward, srcQuad)) return null;
  if (!sameSignProjectiveDenominators(inverse, dstQuad)) return null;

  // Confirm round-trip corner residuals stay sub-pixel tight
  const dstTol = Math.max(1e-3, dstNorm.scale * 1e-4);
  const srcTol = Math.max(1e-3, srcNorm.scale * 1e-4);
  for (let i = 0; i < 4; i += 1) {
    const mapped = applyHomography(forward, srcQuad[i]!.x, srcQuad[i]!.y);
    if (!mapped) return null;
    if (Math.hypot(mapped.x - dstQuad[i]!.x, mapped.y - dstQuad[i]!.y) > dstTol) {
      return null;
    }
    const back = applyHomography(inverse, dstQuad[i]!.x, dstQuad[i]!.y);
    if (!back) return null;
    if (Math.hypot(back.x - srcQuad[i]!.x, back.y - srcQuad[i]!.y) > srcTol) {
      return null;
    }
  }

  return {
    forward,
    inverse,
    minPivot: roundMetric(solved.minPivot, 6),
  };
}

/**
 * Computes an 8-DOF projective homography mapping `srcQuad` (ordered `[TL, TR, BR, BL]`
 * clockwise in screen space) onto a front-facing rectangle of size `dstWidth x dstHeight`
 * with pixel-center corners `(0, 0), (dstWidth - 1, 0), (dstWidth - 1, dstHeight - 1), (0, dstHeight - 1)`.
 *
 * Returns `null` on degenerate, non-convex, reversed-winding, or singular quads.
 */
export function computeHomography(
  srcQuad: PosterQuad,
  dstWidth: number,
  dstHeight: number,
): HomographyResult | null {
  if (
    !Number.isInteger(dstWidth) ||
    !Number.isInteger(dstHeight) ||
    dstWidth < 2 ||
    dstHeight < 2
  ) {
    return null;
  }

  const dstQuad: PosterQuad = [
    { x: 0, y: 0 },
    { x: dstWidth - 1, y: 0 },
    { x: dstWidth - 1, y: dstHeight - 1 },
    { x: 0, y: dstHeight - 1 },
  ];

  return computeHomographyBetweenQuads(srcQuad, dstQuad);
}

/* ==========================================================================
   Perspective Rectification (Bilinear & Bicubic Inverse Warping)
   ========================================================================== */

function resolveQuadPixels(
  quad: PosterQuad,
  srcWidth: number,
  srcHeight: number,
  mode: RectifyCoordinateMode,
): PosterQuad {
  let useNormalized: boolean;
  if (mode === "normalized") {
    useNormalized = true;
  } else if (mode === "pixels") {
    useNormalized = false;
  } else {
    // Auto: treat as normalized [0..1] if all coords sit in [-0.05, 1.05] on a non-tiny image
    useNormalized =
      srcWidth > 2 &&
      srcHeight > 2 &&
      quad.every((p) => p.x >= -0.05 && p.x <= 1.05 && p.y >= -0.05 && p.y <= 1.05);
  }

  if (!useNormalized) {
    return [
      { x: quad[0].x, y: quad[0].y },
      { x: quad[1].x, y: quad[1].y },
      { x: quad[2].x, y: quad[2].y },
      { x: quad[3].x, y: quad[3].y },
    ];
  }

  const maxX = Math.max(1, srcWidth - 1);
  const maxY = Math.max(1, srcHeight - 1);
  return [
    { x: quad[0].x * maxX, y: quad[0].y * maxY },
    { x: quad[1].x * maxX, y: quad[1].y * maxY },
    { x: quad[2].x * maxX, y: quad[2].y * maxY },
    { x: quad[3].x * maxX, y: quad[3].y * maxY },
  ];
}

function estimateOutputDimensions(
  quadPx: PosterQuad,
  options: RectifyPosterOptions,
): { width: number; height: number } {
  const explicitMaxDim =
    options.maxDimension !== undefined &&
    Number.isInteger(options.maxDimension) &&
    options.maxDimension >= 2
      ? Math.min(options.maxDimension, MAX_SAFE_RECTIFY_DIMENSION)
      : null;

  if (options.outputWidth !== undefined && options.outputHeight !== undefined) {
    if (
      !Number.isInteger(options.outputWidth) ||
      !Number.isInteger(options.outputHeight) ||
      options.outputWidth < 2 ||
      options.outputHeight < 2 ||
      options.outputWidth > MAX_SAFE_RECTIFY_DIMENSION ||
      options.outputHeight > MAX_SAFE_RECTIFY_DIMENSION
    ) {
      throw new RangeError(
        `outputWidth and outputHeight must be integers in [2, ${MAX_SAFE_RECTIFY_DIMENSION}], got ${options.outputWidth}x${options.outputHeight}`,
      );
    }
    return { width: options.outputWidth, height: options.outputHeight };
  }

  const topW = Math.hypot(quadPx[1].x - quadPx[0].x, quadPx[1].y - quadPx[0].y);
  const botW = Math.hypot(quadPx[2].x - quadPx[3].x, quadPx[2].y - quadPx[3].y);
  const leftH = Math.hypot(quadPx[3].x - quadPx[0].x, quadPx[3].y - quadPx[0].y);
  const rightH = Math.hypot(quadPx[2].x - quadPx[1].x, quadPx[2].y - quadPx[1].y);

  let estW = Math.max(2, Math.round(Math.max(topW, botW)) + 1);
  let estH = Math.max(2, Math.round(Math.max(leftH, rightH)) + 1);

  const hasSingleExplicitAxis =
    options.outputWidth !== undefined || options.outputHeight !== undefined;

  if (options.outputWidth !== undefined) {
    if (
      !Number.isInteger(options.outputWidth) ||
      options.outputWidth < 2 ||
      options.outputWidth > MAX_SAFE_RECTIFY_DIMENSION
    ) {
      throw new RangeError(
        `outputWidth must be an integer in [2, ${MAX_SAFE_RECTIFY_DIMENSION}], got ${options.outputWidth}`,
      );
    }
    estH = Math.max(2, Math.round((estH * options.outputWidth) / estW));
    estW = options.outputWidth;
  } else if (options.outputHeight !== undefined) {
    if (
      !Number.isInteger(options.outputHeight) ||
      options.outputHeight < 2 ||
      options.outputHeight > MAX_SAFE_RECTIFY_DIMENSION
    ) {
      throw new RangeError(
        `outputHeight must be an integer in [2, ${MAX_SAFE_RECTIFY_DIMENSION}], got ${options.outputHeight}`,
      );
    }
    estW = Math.max(2, Math.round((estW * options.outputHeight) / estH));
    estH = options.outputHeight;
  }

  // Honor explicit single-axis dimensions up to MAX_SAFE_RECTIFY_DIMENSION (unless maxDimension was
  // explicitly passed), while capping fully auto-estimated dimensions to DEFAULT_MAX_RECTIFY_DIMENSION.
  const cap =
    explicitMaxDim ??
    (hasSingleExplicitAxis ? MAX_SAFE_RECTIFY_DIMENSION : DEFAULT_MAX_RECTIFY_DIMENSION);
  const longest = Math.max(estW, estH);
  if (longest > cap) {
    const scale = cap / longest;
    estW = Math.max(2, Math.round(estW * scale));
    estH = Math.max(2, Math.round(estH * scale));
  }

  return { width: estW, height: estH };
}

/** Keys cubic kernel (`a = -0.5`, matching Pillow bicubic). */
function cubicWeight(t: number): number {
  const x = Math.abs(t);
  if (x < 1) {
    return (1.5 * x - 2.5) * x * x + 1.0;
  }
  if (x < 2) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0;
}

/**
 * Perspective-unwarps the quadrilateral `quad` from `buffer` into a newly allocated,
 * front-facing `RasterBuffer` using bilinear or bicubic inverse warping.
 * Never mutates `buffer.data`. Throws `RangeError` if `buffer` or `quad` is invalid/degenerate.
 */
export function rectifyPosterRegion(
  buffer: RasterBuffer,
  quad: PosterQuad,
  options: RectifyPosterOptions = {},
): RectifyPosterResult {
  if (!isValidRaster(buffer)) {
    throw new RangeError("Invalid source RasterBuffer for perspective rectification.");
  }

  const coordMode = options.coordinateMode ?? "auto";
  const interpolation = options.interpolation ?? "bilinear";
  const outOfBoundsMode = options.outOfBoundsMode ?? "clamp";
  const fillColor = options.fillColor ?? [0, 0, 0, 255];

  const srcQuadPx = resolveQuadPixels(quad, buffer.width, buffer.height, coordMode);
  const quadCheck = validatePosterQuad(srcQuadPx);
  if (!quadCheck.valid) {
    throw new RangeError(`Degenerate poster quad: ${quadCheck.reason}`);
  }
  if (quadCheck.orientation !== "cw") {
    throw new RangeError(
      "Degenerate poster quad: corners must be ordered clockwise [TL, TR, BR, BL] in screen coordinates.",
    );
  }

  const { width: dstW, height: dstH } = estimateOutputDimensions(srcQuadPx, options);
  const homography = computeHomography(srcQuadPx, dstW, dstH);
  if (!homography) {
    throw new RangeError(
      "Degenerate poster quad: projective homography solver could not find a well-conditioned solution.",
    );
  }

  const srcW = buffer.width;
  const srcH = buffer.height;
  const srcData = buffer.data;
  const dstData = new Uint8ClampedArray(dstW * dstH * 4);
  const inv = homography.inverse;
  const maxSrcX = srcW - 1;
  const maxSrcY = srcH - 1;

  const h0 = inv[0];
  const h1 = inv[1];
  const h2 = inv[2];
  const h3 = inv[3];
  const h4 = inv[4];
  const h5 = inv[5];
  const h6 = inv[6];
  const h7 = inv[7];
  const h8 = inv[8];

  const wx = new Float64Array(4);
  const wy = new Float64Array(4);

  for (let v = 0; v < dstH; v += 1) {
    let nx = h1 * v + h2;
    let ny = h4 * v + h5;
    let nw = h7 * v + h8;
    const dstRow = v * dstW;

    for (let u = 0; u < dstW; u += 1) {
      const dstIdx = (dstRow + u) * 4;
      if (Math.abs(nw) < MIN_DET_EPS) {
        dstData[dstIdx] = fillColor[0];
        dstData[dstIdx + 1] = fillColor[1];
        dstData[dstIdx + 2] = fillColor[2];
        dstData[dstIdx + 3] = fillColor[3];
        nx += h0;
        ny += h3;
        nw += h6;
        continue;
      }

      const rawX = nx / nw;
      const rawY = ny / nw;
      nx += h0;
      ny += h3;
      nw += h6;

      if (
        outOfBoundsMode === "fill" &&
        (rawX < 0 || rawX > maxSrcX || rawY < 0 || rawY > maxSrcY)
      ) {
        dstData[dstIdx] = fillColor[0];
        dstData[dstIdx + 1] = fillColor[1];
        dstData[dstIdx + 2] = fillColor[2];
        dstData[dstIdx + 3] = fillColor[3];
        continue;
      }

      const sx = clamp(rawX, 0, maxSrcX);
      const sy = clamp(rawY, 0, maxSrcY);

      if (interpolation === "bilinear") {
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const x1 = x0 < maxSrcX ? x0 + 1 : maxSrcX;
        const y1 = y0 < maxSrcY ? y0 + 1 : maxSrcY;
        const fx = sx - x0;
        const fy = sy - y0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const p00 = (y0 * srcW + x0) * 4;
        const p10 = (y0 * srcW + x1) * 4;
        const p01 = (y1 * srcW + x0) * 4;
        const p11 = (y1 * srcW + x1) * 4;

        dstData[dstIdx] = clampByte(
          srcData[p00]! * w00 + srcData[p10]! * w10 + srcData[p01]! * w01 + srcData[p11]! * w11,
        );
        dstData[dstIdx + 1] = clampByte(
          srcData[p00 + 1]! * w00 +
            srcData[p10 + 1]! * w10 +
            srcData[p01 + 1]! * w01 +
            srcData[p11 + 1]! * w11,
        );
        dstData[dstIdx + 2] = clampByte(
          srcData[p00 + 2]! * w00 +
            srcData[p10 + 2]! * w10 +
            srcData[p01 + 2]! * w01 +
            srcData[p11 + 2]! * w11,
        );
        dstData[dstIdx + 3] = clampByte(
          srcData[p00 + 3]! * w00 +
            srcData[p10 + 3]! * w10 +
            srcData[p01 + 3]! * w01 +
            srcData[p11 + 3]! * w11,
        );
      } else {
        const ix = Math.floor(sx);
        const iy = Math.floor(sy);
        const fx = sx - ix;
        const fy = sy - iy;
        wx[0] = cubicWeight(fx + 1);
        wx[1] = cubicWeight(fx);
        wx[2] = cubicWeight(1 - fx);
        wx[3] = cubicWeight(2 - fx);
        wy[0] = cubicWeight(fy + 1);
        wy[1] = cubicWeight(fy);
        wy[2] = cubicWeight(1 - fy);
        wy[3] = cubicWeight(2 - fy);

        let rAcc = 0;
        let gAcc = 0;
        let bAcc = 0;
        let aAcc = 0;

        for (let ky = 0; ky < 4; ky += 1) {
          const cy = clamp(iy + ky - 1, 0, maxSrcY);
          const wyVal = wy[ky]!;
          const rowOff = cy * srcW;
          for (let kx = 0; kx < 4; kx += 1) {
            const cx = clamp(ix + kx - 1, 0, maxSrcX);
            const w = wyVal * wx[kx]!;
            const p = (rowOff + cx) * 4;
            rAcc += srcData[p]! * w;
            gAcc += srcData[p + 1]! * w;
            bAcc += srcData[p + 2]! * w;
            aAcc += srcData[p + 3]! * w;
          }
        }

        dstData[dstIdx] = clampByte(rAcc);
        dstData[dstIdx + 1] = clampByte(gAcc);
        dstData[dstIdx + 2] = clampByte(bAcc);
        dstData[dstIdx + 3] = clampByte(aAcc);
      }
    }
  }

  return {
    width: dstW,
    height: dstH,
    data: dstData,
    homography,
    srcQuadPx,
    interpolation,
  };
}

/* ==========================================================================
   Reusable Power-of-2 Radix-2 FFT (Forward & Inverse)
   ========================================================================== */

type FftTables = {
  bitRev: Uint16Array;
  cosFwd: Float64Array;
  sinFwd: Float64Array;
  cosInv: Float64Array;
  sinInv: Float64Array;
};

const FFT_TABLE_CACHE = new Map<number, FftTables>();

function getFftTables(n: number): FftTables {
  const cached = FFT_TABLE_CACHE.get(n);
  if (cached) return cached;

  const bits = Math.round(Math.log2(n));
  const bitRev = new Uint16Array(n);
  for (let i = 0; i < n; i += 1) {
    let rev = 0;
    let x = i;
    for (let b = 0; b < bits; b += 1) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = rev;
  }

  const half = n >> 1;
  const cosFwd = new Float64Array(half);
  const sinFwd = new Float64Array(half);
  const cosInv = new Float64Array(half);
  const sinInv = new Float64Array(half);
  for (let k = 0; k < half; k += 1) {
    const angle = (2 * Math.PI * k) / n;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    cosFwd[k] = c;
    sinFwd[k] = -s;
    cosInv[k] = c;
    sinInv[k] = s;
  }

  const tables: FftTables = { bitRev, cosFwd, sinFwd, cosInv, sinInv };
  FFT_TABLE_CACHE.set(n, tables);
  return tables;
}

/** In-place 1D radix-2 Cooley-Tukey FFT on a contiguous slice of length `n` (power of 2). */
export function fft1dInPlace(
  re: Float64Array,
  im: Float64Array,
  baseOffset: number,
  n: number,
  inverse = false,
): void {
  const { bitRev, cosFwd, sinFwd, cosInv, sinInv } = getFftTables(n);
  const cosTable = inverse ? cosInv : cosFwd;
  const sinTable = inverse ? sinInv : sinFwd;

  for (let i = 0; i < n; i += 1) {
    const j = bitRev[i]!;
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

  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const tableStep = n / size;
    for (let start = 0; start < n; start += size) {
      const startOff = baseOffset + start;
      for (let k = 0; k < halfSize; k += 1) {
        const twIdx = k * tableStep;
        const wr = cosTable[twIdx]!;
        const wi = sinTable[twIdx]!;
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

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i += 1) {
      const idx = baseOffset + i;
      re[idx] = re[idx]! * invN;
      im[idx] = im[idx]! * invN;
    }
  }
}

/** In-place 2D radix-2 FFT (`n x n`, `n` power of 2) using caller-supplied scratch buffers. */
export function fft2dInPlace(
  re: Float64Array,
  im: Float64Array,
  n: number,
  inverse: boolean,
  scratchRe: Float64Array,
  scratchIm: Float64Array,
): void {
  for (let row = 0; row < n; row += 1) {
    fft1dInPlace(re, im, row * n, n, inverse);
  }
  for (let y = 0; y < n; y += 1) {
    const rowOff = y * n;
    for (let x = 0; x < n; x += 1) {
      const dst = x * n + y;
      scratchRe[dst] = re[rowOff + x]!;
      scratchIm[dst] = im[rowOff + x]!;
    }
  }
  for (let col = 0; col < n; col += 1) {
    fft1dInPlace(scratchRe, scratchIm, col * n, n, inverse);
  }
  for (let x = 0; x < n; x += 1) {
    const colOff = x * n;
    for (let y = 0; y < n; y += 1) {
      const dst = y * n + x;
      re[dst] = scratchRe[colOff + y]!;
      im[dst] = scratchIm[colOff + y]!;
    }
  }
}

/* ==========================================================================
   Halftone De-Screening & Gentle Planar Illumination Flattening
   ========================================================================== */

function reflectIndex(i: number, size: number): number {
  if (size <= 1) return 0;
  let idx = i;
  while (idx < 0 || idx >= size) {
    if (idx < 0) idx = -idx;
    if (idx >= size) idx = 2 * size - 2 - idx;
  }
  return clamp(idx, 0, size - 1);
}

/** Half-sample-shifted Hann window for exact 50%-overlap WOLA reconstruction. */
function makeWolaHann(n: number): Float64Array {
  const win = new Float64Array(n);
  for (let k = 0; k < n; k += 1) {
    win[k] = 0.5 * (1 - Math.cos((2 * Math.PI * (k + 0.5)) / n));
  }
  return win;
}

type SpectralNotchPeak = {
  /** Unshifted bin indices `(u, v)` in `[0, N-1]`. */
  u: number;
  v: number;
  /** Signed frequency coordinates `(kx, ky)` in `[-N/2, N/2-1]`. */
  kx: number;
  ky: number;
  ampRatio: number;
  power: number;
};

function isNearJpeg8Harmonic(coord: number, n: number): boolean {
  const scaled = (coord / n) * 8;
  const nearest = Math.round(scaled);
  if (nearest === 0) return false;
  return Math.abs(scaled - nearest) <= ((n >= 256 ? 2.0 : 1.5) * 8) / n;
}

function findSpectralNotchPeaks(
  avgPowerShifted: Float64Array,
  n: number,
  threshold: number,
  maxPeaks = 12,
): SpectralNotchPeak[] {
  const half = n >> 1;
  const mask = n - 1;
  const minRad = Math.max(5, Math.round(n * 0.06));
  const maxRad = Math.round(n * 0.46);
  const step = n >= 128 ? 3 : 2;

  // Radial median power background
  const radialBuckets: number[][] = Array.from({ length: half }, () => []);
  for (let sy = 0; sy < n; sy += 1) {
    const ky = sy - half;
    const rowOff = sy * n;
    for (let sx = 0; sx < n; sx += 1) {
      const kx = sx - half;
      const r = Math.round(Math.hypot(kx, ky));
      if (r < half) {
        radialBuckets[r]!.push(avgPowerShifted[rowOff + sx]!);
      }
    }
  }

  const radialMedian = new Float64Array(half);
  const ringMedians: number[] = [];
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

  // Minimum coherent sinusoidal amplitude (~0.25 grey levels across windowed tile)
  const minAmp = 0.25 * ((n * n) / 8);
  const minFloor = minAmp * minAmp;

  const rawCandidates: Array<SpectralNotchPeak & { isJpegGrid: boolean }> = [];
  let jpegAxialMaxRatio = 1;

  for (let sy = 0; sy < n; sy += 1) {
    const ky = sy - half;
    // Upper half-plane only (conjugate pair added symmetrically)
    if (ky < 0) continue;
    const rowOff = sy * n;
    const yUp = (sy - step) & mask;
    const yDn = (sy + step) & mask;

    for (let sx = 0; sx < n; sx += 1) {
      const kx = sx - half;
      if (ky === 0 && kx <= 0) continue;

      const rad = Math.hypot(kx, ky);
      if (rad < minRad || rad > maxRad) continue;

      const pwr = avgPowerShifted[rowOff + sx]!;
      if (pwr <= minFloor) continue;

      // Local 3x3 maximum check
      let isMax = true;
      for (let dy = -1; dy <= 1 && isMax; dy += 1) {
        const ny = ((sy + dy) & mask) * n;
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          if (avgPowerShifted[ny + ((sx + dx) & mask)]! > pwr) {
            isMax = false;
            break;
          }
        }
      }
      if (!isMax) continue;

      const xLt = (sx - step) & mask;
      const xRt = (sx + step) & mask;
      const ridgeH = Math.min(avgPowerShifted[rowOff + xLt]!, avgPowerShifted[rowOff + xRt]!);
      const ridgeV = Math.min(avgPowerShifted[yUp * n + sx]!, avgPowerShifted[yDn * n + sx]!);
      const ridgeD1 = Math.min(avgPowerShifted[yUp * n + xLt]!, avgPowerShifted[yDn * n + xRt]!);
      const ridgeD2 = Math.min(avgPowerShifted[yUp * n + xRt]!, avgPowerShifted[yDn * n + xLt]!);
      const ridgeBg = Math.max(ridgeH, ridgeV, ridgeD1, ridgeD2);

      const radIdx = Math.min(half - 1, Math.round(rad));
      const bg = Math.max(radialMedian[radIdx]!, ridgeBg, globalRingMedian * 0.25, minFloor);
      const ampRatio = Math.sqrt(pwr / bg);
      if (ampRatio < threshold) continue;

      const isAxialX = Math.abs(ky) <= 2;
      const isAxialY = Math.abs(kx) <= 2;
      const nearJpegX = isNearJpeg8Harmonic(kx, n);
      const nearJpegY = isNearJpeg8Harmonic(ky, n);

      if (isAxialX || isAxialY) {
        if ((isAxialX && nearJpegX) || (isAxialY && nearJpegY)) {
          if (ampRatio > jpegAxialMaxRatio) jpegAxialMaxRatio = ampRatio;
        }
        // Skip strictly axial bins (preserve crisp horizontal/vertical text & borders)
        continue;
      }

      const u = (kx + n) & mask;
      const v = (ky + n) & mask;
      rawCandidates.push({
        u,
        v,
        kx,
        ky,
        ampRatio,
        power: pwr,
        isJpegGrid: nearJpegX && nearJpegY,
      });
    }
  }

  // Avoid notching JPEG 8x8 cross-harmonics when strong axial JPEG block spikes dominate
  const candidates: SpectralNotchPeak[] = rawCandidates.filter(
    (c) => !c.isJpegGrid || jpegAxialMaxRatio < c.ampRatio * 0.72,
  );

  candidates.sort((a, b) => b.ampRatio - a.ampRatio);

  // Deduplicate closely spaced candidate peaks (within 4 bins)
  const selected: SpectralNotchPeak[] = [];
  for (const cand of candidates) {
    if (selected.length >= maxPeaks) break;
    const tooClose = selected.some((s) => Math.hypot(s.kx - cand.kx, s.ky - cand.ky) < 4);
    if (!tooClose) {
      selected.push(cand);
    }
  }
  return selected;
}

type PerTileWolaNotchResult = {
  plane: Float32Array;
  notchesApplied: number;
  preNotchPower: number;
  postNotchPower: number;
};

/**
 * Per-tile 50%-overlap Weighted Overlap-Add (WOLA) selective 2D FFT notch filter
 * on a single Y/Cb/Cr plane.
 *
 * Uses tile-mean subtraction + analysis & synthesis Hann windows (zero border
 * leakage and zero circular ringing), protects DC, low frequencies (`r < 0.109 * N`),
 * horizontal/vertical axes (text/borders), continuous radial ridges, and JPEG 8x8
 * DCT harmonics, and enforces a coherent sinusoidal amplitude floor so clean
 * non-halftone images receive zero notches and remain bit-identical.
 */
function applyPerTileWolaNotch(
  srcPlane: Float32Array,
  width: number,
  height: number,
  tileN: number,
  options: {
    notchDepth: number;
    notchSigmaBins: number;
    snrThreshold: number;
    maxPeaksPerTile: number;
  },
): PerTileWolaNotchResult {
  const nPix = width * height;
  const total = tileN * tileN;
  const half = tileN >> 1;
  const mask = tileN - 1;
  const stride = tileN >> 1;
  const startOff = -(stride >> 1);
  const win = makeWolaHann(tileN);

  const re = new Float64Array(total);
  const im = new Float64Array(total);
  const scRe = new Float64Array(total);
  const scIm = new Float64Array(total);
  const logMag = new Float64Array(total);
  const gain = new Float64Array(total);
  const tileRaw = new Float64Array(total);

  const acc = new Float64Array(nPix);
  const wAcc = new Float64Array(nPix);

  const minRad = Math.max(5, Math.round(tileN * 0.109));
  const maxRad = Math.round(tileN * 0.461);
  const axialTol = tileN >= 256 ? 3 : 2;
  const ringStep = tileN >= 256 ? 4 : 3;
  // Minimum coherent sinusoidal amplitude (~0.75 grey levels across windowed tile)
  // stays well above 8-bit smooth-gradient quantization staircases (~0.32 levels)
  // while catching all visible halftone dot screens.
  const minAmp = 0.75 * (total / 8);
  const minLogMag = Math.log1p(minAmp);

  const inv2s2 = 1 / (2 * options.notchSigmaBins * options.notchSigmaBins);
  const notchRad = Math.ceil(options.notchSigmaBins * 3.0);

  let totalNotches = 0;
  let preNotchPower = 0;
  let postNotchPower = 0;

  // Process strictly interior (unreflected) tiles first so boundary tiles — where
  // mirror padding across image borders splits halftone waves — can inherit consensus
  // interior halftone frequencies cleanly without adding false notches on clean images.
  const interiorTiles: Array<{ tx: number; ty: number }> = [];
  const boundaryTiles: Array<{ tx: number; ty: number }> = [];
  for (let ty = startOff; ty < height; ty += stride) {
    for (let tx = startOff; tx < width; tx += stride) {
      const isInterior = tx >= 0 && ty >= 0 && tx + tileN <= width && ty + tileN <= height;
      if (isInterior) interiorTiles.push({ tx, ty });
      else boundaryTiles.push({ tx, ty });
    }
  }

  const interiorPeakMap = new Map<
    number,
    { u: number; v: number; count: number; maxSnr: number }
  >();

  const processTile = (
    tx: number,
    ty: number,
    isInterior: boolean,
    fallbackPeaks: readonly { u: number; v: number; snr: number }[],
  ): void => {
    let tileMean = 0;
    for (let y = 0; y < tileN; y += 1) {
      const srcRow = reflectIndex(ty + y, height) * width;
      const dstRow = y * tileN;
      for (let x = 0; x < tileN; x += 1) {
        const val = srcPlane[srcRow + reflectIndex(tx + x, width)]!;
        tileRaw[dstRow + x] = val;
        tileMean += val;
      }
    }
    tileMean /= total;

    for (let y = 0; y < tileN; y += 1) {
      const wy = win[y]!;
      const rowOff = y * tileN;
      for (let x = 0; x < tileN; x += 1) {
        re[rowOff + x] = (tileRaw[rowOff + x]! - tileMean) * wy * win[x]!;
        im[rowOff + x] = 0;
      }
    }

    fft2dInPlace(re, im, tileN, false, scRe, scIm);

    for (let i = 0; i < total; i += 1) {
      const rVal = re[i]!;
      const iVal = im[i]!;
      logMag[i] = Math.log1p(Math.sqrt(rVal * rVal + iVal * iVal));
    }

    const peaks: Array<{ u: number; v: number; snr: number }> = [];
    for (let v = 0; v < tileN; v += 1) {
      const sv = v <= half ? v : v - tileN;
      if (sv < 0) continue; // Upper half-plane (conjugate symmetry handled in mask)
      if (Math.abs(sv) <= axialTol) continue; // Protect horizontal axes (text/borders)
      const vRow = v * tileN;

      for (let u = 0; u < tileN; u += 1) {
        const su = u <= half ? u : u - tileN;
        if (sv === 0 && su <= 0) continue;
        if (Math.abs(su) <= axialTol) continue; // Protect vertical axes

        const r = Math.hypot(su, sv);
        if (r < minRad || r > maxRad) continue;

        const val = logMag[vRow + u]!;
        if (val < minLogMag) continue;

        // Protect JPEG 8x8 DCT block cross-harmonics
        if (isNearJpeg8Harmonic(su, tileN) && isNearJpeg8Harmonic(sv, tileN)) continue;

        // Local 3x3 maximum check
        let isMax = true;
        for (let dv = -1; dv <= 1 && isMax; dv += 1) {
          const vv = ((v + dv + tileN) & mask) * tileN;
          for (let du = -1; du <= 1; du += 1) {
            if (dv === 0 && du === 0) continue;
            if (logMag[vv + ((u + du + tileN) & mask)]! > val) {
              isMax = false;
              break;
            }
          }
        }
        if (!isMax) continue;

        // Local excluded ring (Chebyshev radius `ringStep`) mean & std
        let sum = 0;
        let sumSq = 0;
        let cnt = 0;
        const vTop = ((v - ringStep + tileN) & mask) * tileN;
        const vBot = ((v + ringStep + tileN) & mask) * tileN;
        const uLft = (u - ringStep + tileN) & mask;
        const uRgt = (u + ringStep + tileN) & mask;
        for (let d = -ringStep; d <= ringStep; d += 2) {
          const ud = (u + d + tileN) & mask;
          const vdRow = ((v + d + tileN) & mask) * tileN;
          const m0 = logMag[vTop + ud]!;
          const m1 = logMag[vBot + ud]!;
          const m2 = logMag[vdRow + uLft]!;
          const m3 = logMag[vdRow + uRgt]!;
          sum += m0 + m1 + m2 + m3;
          sumSq += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
          cnt += 4;
        }
        const mean = sum / cnt;
        const std = Math.sqrt(Math.max(0, sumSq / cnt - mean * mean));
        const snr = (val - mean) / Math.max(std, 0.25);
        if (snr < options.snrThreshold) continue;

        // Radial-ridge guard: isolated halftone peaks drop along the radial ray; edges stay bright
        const ux = su / r;
        const uy = sv / r;
        const rayStep = tileN >= 256 ? 5 : 4;
        const inVal =
          logMag[
            ((Math.round(v - uy * rayStep) + tileN) & mask) * tileN +
              ((Math.round(u - ux * rayStep) + tileN) & mask)
          ]!;
        const outVal =
          logMag[
            ((Math.round(v + uy * rayStep) + tileN) & mask) * tileN +
              ((Math.round(u + ux * rayStep) + tileN) & mask)
          ]!;
        if (inVal > mean + 2.0 * Math.max(std, 0.25) && outVal > mean + 2.0 * Math.max(std, 0.25)) {
          continue;
        }

        peaks.push({ u, v, snr });
      }
    }

    peaks.sort((a, b) => b.snr - a.snr);
    let topPeaks = peaks.slice(0, options.maxPeaksPerTile);

    if (isInterior) {
      for (const pk of topPeaks) {
        const key = pk.v * tileN + pk.u;
        const prev = interiorPeakMap.get(key);
        if (prev) {
          prev.count += 1;
          if (pk.snr > prev.maxSnr) prev.maxSnr = pk.snr;
        } else {
          interiorPeakMap.set(key, { u: pk.u, v: pk.v, count: 1, maxSnr: pk.snr });
        }
      }
    } else if (fallbackPeaks.length > 0) {
      const merged = [...topPeaks];
      for (const fb of fallbackPeaks) {
        if (merged.length >= options.maxPeaksPerTile) break;
        const dup = merged.some((p) => {
          const du = Math.min(Math.abs(p.u - fb.u), tileN - Math.abs(p.u - fb.u));
          const dv = Math.min(Math.abs(p.v - fb.v), tileN - Math.abs(p.v - fb.v));
          return du * du + dv * dv <= 9;
        });
        if (!dup) merged.push(fb);
      }
      topPeaks = merged;
    }

    if (topPeaks.length > 0) {
      totalNotches += topPeaks.length;
      gain.fill(1);
      for (const pk of topPeaks) {
        const pairs: readonly [number, number][] = [
          [pk.u, pk.v],
          [(tileN - pk.u) & mask, (tileN - pk.v) & mask],
        ];
        for (const [pu, pv] of pairs) {
          for (let dv = -notchRad; dv <= notchRad; dv += 1) {
            const vv = ((pv + dv + tileN) & mask) * tileN;
            for (let du = -notchRad; du <= notchRad; du += 1) {
              const uu = (pu + du + tileN) & mask;
              const g = 1 - options.notchDepth * Math.exp(-(du * du + dv * dv) * inv2s2);
              const idx = vv + uu;
              if (g < gain[idx]!) gain[idx] = g;
            }
          }
        }
        const pkIdx = pk.v * tileN + pk.u;
        const pkPwr = re[pkIdx]! * re[pkIdx]! + im[pkIdx]! * im[pkIdx]!;
        const pkGain = gain[pkIdx]!;
        preNotchPower += pkPwr;
        postNotchPower += pkPwr * pkGain * pkGain;
      }

      for (let i = 0; i < total; i += 1) {
        const g = gain[i]!;
        if (g < 1) {
          re[i] = re[i]! * g;
          im[i] = im[i]! * g;
        }
      }

      fft2dInPlace(re, im, tileN, true, scRe, scIm);

      for (let y = 0; y < tileN; y += 1) {
        const oy = ty + y;
        if (oy < 0 || oy >= height) continue;
        const wy = win[y]!;
        const dstRow = oy * width;
        const srcRow = y * tileN;
        for (let x = 0; x < tileN; x += 1) {
          const ox = tx + x;
          if (ox < 0 || ox >= width) continue;
          const w = wy * win[x]!;
          const w2 = w * w;
          acc[dstRow + ox] = acc[dstRow + ox]! + re[srcRow + x]! * w + tileMean * w2;
          wAcc[dstRow + ox] = wAcc[dstRow + ox]! + w2;
        }
      }
    } else {
      // Fast path: un-notched tile needs no inverse FFT (exact identity contribution)
      for (let y = 0; y < tileN; y += 1) {
        const oy = ty + y;
        if (oy < 0 || oy >= height) continue;
        const wy = win[y]!;
        const dstRow = oy * width;
        const srcRow = y * tileN;
        for (let x = 0; x < tileN; x += 1) {
          const ox = tx + x;
          if (ox < 0 || ox >= width) continue;
          const w = wy * win[x]!;
          const w2 = w * w;
          acc[dstRow + ox] = acc[dstRow + ox]! + tileRaw[srcRow + x]! * w2;
          wAcc[dstRow + ox] = wAcc[dstRow + ox]! + w2;
        }
      }
    }
  };

  for (const tile of interiorTiles) {
    processTile(tile.tx, tile.ty, true, []);
  }

  const minConsensusCount = interiorTiles.length >= 3 ? 2 : 1;
  const interiorFallbackPeaks = [...interiorPeakMap.values()]
    .filter((entry) => entry.count >= minConsensusCount)
    .sort((a, b) => b.count * b.maxSnr - a.count * a.maxSnr)
    .slice(0, options.maxPeaksPerTile)
    .map((entry) => ({ u: entry.u, v: entry.v, snr: entry.maxSnr }));

  for (const tile of boundaryTiles) {
    processTile(tile.tx, tile.ty, false, interiorFallbackPeaks);
  }

  if (totalNotches === 0) {
    return {
      plane: srcPlane,
      notchesApplied: 0,
      preNotchPower: 0,
      postNotchPower: 0,
    };
  }

  const outPlane = new Float32Array(nPix);
  for (let i = 0; i < nPix; i += 1) {
    const w = wAcc[i]!;
    outPlane[i] = w > 1e-9 ? acc[i]! / w : srcPlane[i]!;
  }
  return {
    plane: outPlane,
    notchesApplied: totalNotches,
    preNotchPower,
    postNotchPower,
  };
}

function accumulateAverageTileSpectrum(
  plane: Float32Array,
  width: number,
  height: number,
  tileN: number,
  win1d: Float64Array,
): Float64Array {
  const half = tileN >> 1;
  const mask = tileN - 1;
  const total = tileN * tileN;
  const avgPower = new Float64Array(total);
  const re = new Float64Array(total);
  const im = new Float64Array(total);
  const scRe = new Float64Array(total);
  const scIm = new Float64Array(total);

  // Sample up to 9 evenly distributed tile origins (fast O(1) peak discovery)
  const positions: Array<[number, number]> = [];
  const xs =
    width <= tileN
      ? [Math.floor((width - tileN) / 2)]
      : [0, Math.floor((width - tileN) / 2), width - tileN];
  const ys =
    height <= tileN
      ? [Math.floor((height - tileN) / 2)]
      : [0, Math.floor((height - tileN) / 2), height - tileN];

  for (const ty of ys) {
    for (const tx of xs) {
      positions.push([tx, ty]);
    }
  }

  for (const [tx, ty] of positions) {
    let mean = 0;
    for (let y = 0; y < tileN; y += 1) {
      const sy = reflectIndex(ty + y, height);
      const rowOff = sy * width;
      for (let x = 0; x < tileN; x += 1) {
        mean += plane[rowOff + reflectIndex(tx + x, width)]!;
      }
    }
    mean /= total;

    im.fill(0);
    for (let y = 0; y < tileN; y += 1) {
      const sy = reflectIndex(ty + y, height);
      const wy = win1d[y]!;
      const srcRow = sy * width;
      const dstRow = y * tileN;
      for (let x = 0; x < tileN; x += 1) {
        const val = plane[srcRow + reflectIndex(tx + x, width)]! - mean;
        re[dstRow + x] = val * wy * win1d[x]!;
      }
    }

    fft2dInPlace(re, im, tileN, false, scRe, scIm);

    for (let v = 0; v < tileN; v += 1) {
      const sy = (v + half) & mask;
      const srcRow = v * tileN;
      const dstRow = sy * tileN;
      for (let u = 0; u < tileN; u += 1) {
        const sx = (u + half) & mask;
        const rVal = re[srcRow + u]!;
        const iVal = im[srcRow + u]!;
        avgPower[dstRow + sx] = avgPower[dstRow + sx]! + (rVal * rVal + iVal * iVal);
      }
    }
  }

  const invCount = 1 / Math.max(1, positions.length);
  for (let i = 0; i < total; i += 1) {
    avgPower[i] = avgPower[i]! * invCount;
  }
  return avgPower;
}

function separableGaussianPlane(
  plane: Float32Array,
  width: number,
  height: number,
  sigma: number,
): Float32Array {
  if (sigma <= 0.15) return new Float32Array(plane);
  const radius = Math.min(8, Math.max(1, Math.ceil(sigma * 2.5)));
  const kernel = new Float64Array(radius * 2 + 1);
  let sum = 0;
  for (let k = -radius; k <= radius; k += 1) {
    const w = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + radius] = w;
    sum += w;
  }
  for (let k = 0; k < kernel.length; k += 1) {
    kernel[k] = kernel[k]! / sum;
  }

  const horiz = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width;
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let k = -radius; k <= radius; k += 1) {
        acc += plane[rowOff + reflectIndex(x + k, width)]! * kernel[k + radius]!;
      }
      horiz[rowOff + x] = acc;
    }
  }

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width;
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let k = -radius; k <= radius; k += 1) {
        acc += horiz[reflectIndex(y + k, height) * width + x]! * kernel[k + radius]!;
      }
      out[rowOff + x] = acc;
    }
  }
  return out;
}

/**
 * Fits a smooth 2D planar illumination ramp `L(u, v) = c0 + cx*u + cy*v` via
 * coarse cell medians and applies mild multiplicative gain correction to reduce
 * uneven room light across a photographed poster without flattening artwork contrast.
 */
function flattenPlanarIllumination(
  luma: Float32Array,
  width: number,
  height: number,
  strength: number,
): boolean {
  if (width < 32 || height < 32 || strength <= 0) return false;

  const gridCols = Math.min(12, Math.max(4, Math.floor(width / 16)));
  const gridRows = Math.min(12, Math.max(4, Math.floor(height / 16)));
  const samples: Array<{ u: number; v: number; lum: number }> = [];
  const cellVals: number[] = [];

  for (let gy = 0; gy < gridRows; gy += 1) {
    const y0 = Math.floor((gy * height) / gridRows);
    const y1 = Math.floor(((gy + 1) * height) / gridRows);
    const strideY = Math.max(1, Math.floor((y1 - y0) / 8));
    for (let gx = 0; gx < gridCols; gx += 1) {
      const x0 = Math.floor((gx * width) / gridCols);
      const x1 = Math.floor(((gx + 1) * width) / gridCols);
      const strideX = Math.max(1, Math.floor((x1 - x0) / 8));
      cellVals.length = 0;
      for (let y = y0; y < y1; y += strideY) {
        const rowOff = y * width;
        for (let x = x0; x < x1; x += strideX) {
          cellVals.push(luma[rowOff + x]!);
        }
      }
      if (cellVals.length === 0) continue;
      cellVals.sort((a, b) => a - b);
      // Use 65th percentile so dark ink/text strokes don't bias the paper illumination estimate
      const lum = cellVals[Math.min(cellVals.length - 1, Math.floor(cellVals.length * 0.65))]!;
      const u = ((gx + 0.5) / gridCols) * 2 - 1;
      const v = ((gy + 0.5) / gridRows) * 2 - 1;
      samples.push({ u, v, lum });
    }
  }

  if (samples.length < 9) return false;

  // Least-squares fit for c0 + cx*u + cy*v on symmetric grid (sums of u, v, u*v are ~0)
  let sum1 = 0;
  let sumU2 = 0;
  let sumV2 = 0;
  let sumL = 0;
  let sumUL = 0;
  let sumVL = 0;
  for (const s of samples) {
    sum1 += 1;
    sumU2 += s.u * s.u;
    sumV2 += s.v * s.v;
    sumL += s.lum;
    sumUL += s.u * s.lum;
    sumVL += s.v * s.lum;
  }

  const c0 = sumL / sum1;
  if (c0 < 20) return false;
  const cx = sumU2 > 1e-6 ? sumUL / sumU2 : 0;
  const cy = sumV2 > 1e-6 ? sumVL / sumV2 : 0;
  const gradientSpan = 2 * Math.hypot(cx, cy);

  // Only correct if there is a meaningful illumination ramp (>= 8 grey levels across poster)
  if (gradientSpan < 8) return false;

  const invW = width > 1 ? 2 / (width - 1) : 0;
  const invH = height > 1 ? 2 / (height - 1) : 0;
  const clampedStrength = clamp(strength, 0, 1);

  for (let y = 0; y < height; y += 1) {
    const v = y * invH - 1;
    const rowOff = y * width;
    for (let x = 0; x < width; x += 1) {
      const u = x * invW - 1;
      const localPlane = Math.max(18, c0 + cx * u + cy * v);
      const rawGain = c0 / localPlane;
      const gain = clamp(1 + (rawGain - 1) * clampedStrength, 0.8, 1.25);
      const idx = rowOff + x;
      luma[idx] = clamp(luma[idx]! * gain, 0, 255);
    }
  }
  return true;
}

/**
 * Gentle halftone de-screening and optional planar illumination flattening filter
 * designed to attenuate printer dot periodicity before running the Visual AI Model.
 *
 * Operates on a freshly allocated output `RasterBuffer` and NEVER mutates `buffer.data`.
 */
export function descreenHalftone(
  buffer: RasterBuffer,
  options: DescreenHalftoneOptions = {},
): DescreenHalftoneResult {
  if (!isValidRaster(buffer)) {
    throw new RangeError("Invalid RasterBuffer for halftone de-screening.");
  }

  const { width, height, data } = buffer;
  const pixelCount = width * height;
  if (
    width > MAX_SAFE_DESCREEN_DIMENSION ||
    height > MAX_SAFE_DESCREEN_DIMENSION ||
    pixelCount > MAX_SAFE_DESCREEN_PIXELS
  ) {
    throw new RangeError(
      `Buffer ${width}x${height} exceeds safe descreenHalftone limit (${MAX_SAFE_DESCREEN_DIMENSION}px edge / ${MAX_SAFE_DESCREEN_PIXELS} pixels). Rectify or resize the poster region first.`,
    );
  }
  const method = options.method ?? "auto";
  const notchDepth = clamp(options.notchDepth ?? 0.92, 0.1, 0.98);
  const notchSigmaBins = clamp(options.notchSigmaBins ?? 2.0, 0.8, 6.0);
  const snrThreshold = clamp(options.peakThreshold ?? 3.6, 2.5, 15.0);
  const lowpassPeakThreshold = clamp(options.peakThreshold ?? 4.2, 2.5, 15.0);
  const lowpassSigma = clamp(options.lowpassSigma ?? 0.9, 0.25, 3.0);
  const shouldFlatten = options.flattenIllumination ?? true;
  const illuminationStrength = clamp(options.illuminationStrength ?? 0.55, 0, 1);

  // Separate YCbCr planes (never mutating input buffer)
  let luma: Float32Array = new Float32Array(pixelCount);
  let cb: Float32Array = new Float32Array(pixelCount);
  let cr: Float32Array = new Float32Array(pixelCount);

  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    luma[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b;
    cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b;
  }

  let lumaNotches = 0;
  let chromaNotches = 0;
  let peakAttenuationDb = 0;

  const minSide = Math.min(width, height);
  const tileN = minSide >= 384 ? 256 : minSide >= 128 ? 128 : minSide >= 64 ? 64 : 0;

  if (method === "lowpass" || tileN === 0) {
    // Measure pre-filter halftone peak power if image is large enough
    const lowpassTileN = minSide >= 128 ? 128 : minSide >= 64 ? 64 : 0;
    let prePeakPwr = 0;
    let trackedPeaks: SpectralNotchPeak[] = [];
    const winMeasure = lowpassTileN > 0 ? makeWolaHann(lowpassTileN) : null;
    if (lowpassTileN > 0 && winMeasure) {
      const preSpec = accumulateAverageTileSpectrum(luma, width, height, lowpassTileN, winMeasure);
      trackedPeaks = findSpectralNotchPeaks(preSpec, lowpassTileN, lowpassPeakThreshold, 8);
      for (const pk of trackedPeaks) {
        const sy = (pk.ky + (lowpassTileN >> 1)) & (lowpassTileN - 1);
        const sx = (pk.kx + (lowpassTileN >> 1)) & (lowpassTileN - 1);
        prePeakPwr += preSpec[sy * lowpassTileN + sx]!;
      }
    }

    luma = separableGaussianPlane(luma, width, height, lowpassSigma);
    cb = separableGaussianPlane(cb, width, height, lowpassSigma * 1.25);
    cr = separableGaussianPlane(cr, width, height, lowpassSigma * 1.25);

    if (lowpassTileN > 0 && winMeasure && trackedPeaks.length > 0 && prePeakPwr > 0) {
      const postSpec = accumulateAverageTileSpectrum(luma, width, height, lowpassTileN, winMeasure);
      let postPeakPwr = 0;
      for (const pk of trackedPeaks) {
        const sy = (pk.ky + (lowpassTileN >> 1)) & (lowpassTileN - 1);
        const sx = (pk.kx + (lowpassTileN >> 1)) & (lowpassTileN - 1);
        postPeakPwr += postSpec[sy * lowpassTileN + sx]!;
      }
      peakAttenuationDb = Math.max(0, 10 * Math.log10(prePeakPwr / Math.max(postPeakPwr, 1e-12)));
    }
  } else {
    const notchOpts = {
      notchDepth,
      notchSigmaBins,
      snrThreshold,
      maxPeaksPerTile: 16,
    };
    const lumaRes = applyPerTileWolaNotch(luma, width, height, tileN, notchOpts);
    const cbRes = applyPerTileWolaNotch(cb, width, height, tileN, notchOpts);
    const crRes = applyPerTileWolaNotch(cr, width, height, tileN, notchOpts);

    luma = lumaRes.plane;
    cb = cbRes.plane;
    cr = crRes.plane;
    lumaNotches = lumaRes.notchesApplied;
    chromaNotches = cbRes.notchesApplied + crRes.notchesApplied;

    // In "auto" mode, if halftone peaks were notched, apply a very gentle chroma-only dot polish
    if (method === "auto" && (lumaNotches > 0 || chromaNotches > 0)) {
      cb = separableGaussianPlane(cb, width, height, 0.65);
      cr = separableGaussianPlane(cr, width, height, 0.65);
    }

    const totalPrePwr = lumaRes.preNotchPower + cbRes.preNotchPower + crRes.preNotchPower;
    const totalPostPwr = lumaRes.postNotchPower + cbRes.postNotchPower + crRes.postNotchPower;
    if (totalPrePwr > 0) {
      peakAttenuationDb = Math.max(0, 10 * Math.log10(totalPrePwr / Math.max(totalPostPwr, 1e-12)));
    }
  }

  const illuminationFlattened = shouldFlatten
    ? flattenPlanarIllumination(luma, width, height, illuminationStrength)
    : false;

  // If no notches, chroma polish, or illumination flattening modified any plane, return an exact copy.
  const modified =
    method === "lowpass" ||
    tileN === 0 ||
    lumaNotches > 0 ||
    chromaNotches > 0 ||
    illuminationFlattened;
  if (!modified) {
    return {
      width,
      height,
      data: data.slice(),
      method,
      appliedNotches: 0,
      lumaNotches: 0,
      chromaNotches: 0,
      peakAttenuationDb: 0,
      illuminationFlattened: false,
    };
  }

  // Recombine YCbCr -> RGBA (preserving original alpha channel)
  const outData = new Uint8ClampedArray(pixelCount * 4);
  for (let i = 0; i < pixelCount; i += 1) {
    const yVal = luma[i]!;
    const cbVal = cb[i]!;
    const crVal = cr[i]!;
    const p = i * 4;
    outData[p] = clampByte(yVal + 1.402 * crVal);
    outData[p + 1] = clampByte(yVal - 0.344136 * cbVal - 0.714136 * crVal);
    outData[p + 2] = clampByte(yVal + 1.772 * cbVal);
    outData[p + 3] = data[p + 3]!;
  }

  return {
    width,
    height,
    data: outData,
    method,
    appliedNotches: lumaNotches + chromaNotches,
    lumaNotches,
    chromaNotches,
    peakAttenuationDb: roundMetric(peakAttenuationDb, 2),
    illuminationFlattened,
  };
}

/* ==========================================================================
   Inner-Artwork Poster Border & Typography Banner Stripper
   ========================================================================== */

export type DetectPosterArtworkOptions = {
  /** Optional normalized outer poster quad in the original photo to project the cropped artwork quad back onto. */
  sourceQuad?: PosterQuad;
  /** Maximum fraction to trim from each side during outer paper/frame border stripping (default 0.24). */
  maxBorderTrimFraction?: number;
  /** Maximum fraction to trim from each side when stripping typography/title/footer banners (default 0.36). */
  maxBannerTrimFraction?: number;
};

export type PosterArtworkCropResult = {
  detected: boolean;
  /** Normalized [0, 1] crop rect inside the rectified poster sheet. */
  cropRect: NormalizedCropRect;
  /** Projected normalized [0, 1] inner-artwork quad in the original photo (when `sourceQuad` was supplied). */
  mappedQuad?: PosterQuad;
  removedAreaFraction: number;
  trimmedSides: {
    top: number;
    bottom: number;
    left: number;
    right: number;
  };
  reason: string;
};

/**
 * Projects a normalized `[0, 1]` sub-rectangle inside a rectified front-facing
 * poster back onto the original photo's normalized `[0, 1]` coordinates using
 * the exact 8-DOF projective homography of `sourceQuad`.
 */
export function projectRectIntoQuad(
  sourceQuad: PosterQuad,
  innerRect: NormalizedCropRect,
): PosterQuad | null {
  const unitQuad: PosterQuad = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  const h = computeHomographyBetweenQuads(unitQuad, sourceQuad);
  if (!h) return null;

  const x0 = clamp(innerRect.x, 0, 1);
  const y0 = clamp(innerRect.y, 0, 1);
  const x1 = clamp(innerRect.x + innerRect.width, 0, 1);
  const y1 = clamp(innerRect.y + innerRect.height, 0, 1);
  if (x1 - x0 < 0.1 || y1 - y0 < 0.1) return null;

  const tl = applyHomography(h.forward, x0, y0);
  const tr = applyHomography(h.forward, x1, y0);
  const br = applyHomography(h.forward, x1, y1);
  const bl = applyHomography(h.forward, x0, y1);
  if (!tl || !tr || !br || !bl) return null;

  const mapped: PosterQuad = [
    { x: roundMetric(clamp(tl.x, 0, 1), 4), y: roundMetric(clamp(tl.y, 0, 1), 4) },
    { x: roundMetric(clamp(tr.x, 0, 1), 4), y: roundMetric(clamp(tr.y, 0, 1), 4) },
    { x: roundMetric(clamp(br.x, 0, 1), 4), y: roundMetric(clamp(br.y, 0, 1), 4) },
    { x: roundMetric(clamp(bl.x, 0, 1), 4), y: roundMetric(clamp(bl.y, 0, 1), 4) },
  ];
  const check = validatePosterQuad(mapped);
  if (!check.valid || check.orientation !== "cw") return null;
  return mapped;
}

function rgbMaxDiff(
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

type LineArtworkStats = {
  smoothFrac: number;
  bgMatchFrac: number;
  internalFillFrac: number;
  spanFrac: number;
  meanGrad: number;
  isUniformBorder: boolean;
  isTypographyBanner: boolean;
};

/**
 * Inspects a single horizontal row (or vertical column) inside `[spanStart, spanEnd)`
 * to separate uniform poster paper/frame margins and smooth-background typography
 * headers/footers/side-panels from dense photographic/illustrated artwork.
 */
function analyzePosterSlice(
  data: Uint8ClampedArray,
  width: number,
  orientation: "row" | "col",
  index: number,
  spanStart: number,
  spanEnd: number,
  refColor: readonly [number, number, number] | null,
): LineArtworkStats {
  const length = spanEnd - spanStart;
  const step = Math.max(1, Math.floor(length / 160));
  const samples: number[] = [];
  for (let s = spanStart; s < spanEnd; s += step) samples.push(s);
  const n = samples.length;
  if (n < 8) {
    return {
      smoothFrac: 0,
      bgMatchFrac: 0,
      internalFillFrac: 1,
      spanFrac: 1,
      meanGrad: 0,
      isUniformBorder: false,
      isTypographyBanner: false,
    };
  }

  // Estimate dominant smooth background color on this slice using quantized 16-level bins
  const bins = new Map<number, { count: number; r: number; g: number; b: number }>();
  const isSmoothArr = new Uint8Array(n);
  let smoothCount = 0;
  let gradSum = 0;

  const getOffset = (s: number): number =>
    orientation === "row" ? (index * width + s) * 4 : (s * width + index) * 4;

  for (let i = 0; i < n; i += 1) {
    const s = samples[i]!;
    const p = getOffset(s);
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;

    const sPrev = i > 0 ? samples[i - 1]! : s;
    const sNext = i + 1 < n ? samples[i + 1]! : s;
    const pPrev = getOffset(sPrev);
    const pNext = getOffset(sNext);
    const d1 = rgbMaxDiff(r, g, b, data[pPrev]!, data[pPrev + 1]!, data[pPrev + 2]!);
    const d2 = rgbMaxDiff(r, g, b, data[pNext]!, data[pNext + 1]!, data[pNext + 2]!);
    const localDiff = Math.max(d1, d2);
    gradSum += localDiff;

    if (localDiff <= 7) {
      isSmoothArr[i] = 1;
      smoothCount += 1;
      const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
      const entry = bins.get(key);
      if (entry) {
        entry.count += 1;
        entry.r += r;
        entry.g += g;
        entry.b += b;
      } else {
        bins.set(key, { count: 1, r, g, b });
      }
    }
  }

  let bgR = refColor ? refColor[0] : 0;
  let bgG = refColor ? refColor[1] : 0;
  let bgB = refColor ? refColor[2] : 0;
  let hasBg = refColor !== null;

  if (bins.size > 0) {
    let bestBin: { count: number; r: number; g: number; b: number } | null = null;
    for (const entry of bins.values()) {
      if (!bestBin || entry.count > bestBin.count) bestBin = entry;
    }
    if (bestBin && bestBin.count >= n * 0.25) {
      const mr = bestBin.r / bestBin.count;
      const mg = bestBin.g / bestBin.count;
      const mb = bestBin.b / bestBin.count;
      // Prefer explicit border reference color when it matches; otherwise use slice's own smooth background
      if (!refColor || rgbMaxDiff(mr, mg, mb, refColor[0], refColor[1], refColor[2]) > 26) {
        bgR = mr;
        bgG = mg;
        bgB = mb;
        hasBg = true;
      }
    }
  }

  const isBgArr = new Uint8Array(n);
  let bgMatchCount = 0;
  for (let i = 0; i < n; i += 1) {
    const p = getOffset(samples[i]!);
    const r = data[p]!;
    const g = data[p + 1]!;
    const b = data[p + 2]!;
    const matchesRef =
      refColor !== null && rgbMaxDiff(r, g, b, refColor[0], refColor[1], refColor[2]) <= 24;
    const matchesLocal = hasBg && rgbMaxDiff(r, g, b, bgR, bgG, bgB) <= 28;
    if (matchesRef || matchesLocal) {
      bgMatchCount += 1;
      isBgArr[i] = 1;
    }
  }

  // Also absorb wide smooth gradient runs (>= 12% of slice) so gradient typography headers count as smooth background
  const minSmoothRun = Math.max(5, Math.round(n * 0.12));
  let runStart = -1;
  for (let i = 0; i <= n; i += 1) {
    const sm = i < n && isSmoothArr[i] === 1;
    if (sm) {
      if (runStart < 0) runStart = i;
    } else if (runStart >= 0) {
      if (i - runStart >= minSmoothRun) {
        for (let k = runStart; k < i; k += 1) {
          isBgArr[k] = 1;
        }
      }
      runStart = -1;
    }
  }

  // Measure outer non-background span and internal fill density (text strokes are sparse; artwork is dense)
  let firstNon = -1;
  let lastNon = -1;
  let transitions = 0;
  for (let i = 0; i < n; i += 1) {
    if (i > 0 && isBgArr[i] !== isBgArr[i - 1]) transitions += 1;
    if (isBgArr[i] === 0) {
      const hasNeighbor = (i > 0 && isBgArr[i - 1] === 0) || (i + 1 < n && isBgArr[i + 1] === 0);
      if (hasNeighbor) {
        if (firstNon < 0) firstNon = i;
        lastNon = i;
      }
    }
  }

  let spanFrac = 0;
  let internalFillFrac = 0;
  if (firstNon >= 0 && lastNon >= firstNon) {
    const spanLen = lastNon - firstNon + 1;
    spanFrac = spanLen / n;
    let nonInSpan = 0;
    for (let i = firstNon; i <= lastNon; i += 1) {
      if (isBgArr[i] === 0) nonInSpan += 1;
    }
    internalFillFrac = nonInSpan / spanLen;
  }

  const smoothFrac = smoothCount / n;
  const bgMatchFrac = bgMatchCount / n;
  const meanGrad = gradSum / n;

  const isUniformBorder =
    (bgMatchFrac >= 0.86 && smoothFrac >= 0.72) || (smoothFrac >= 0.92 && meanGrad <= 4.5);

  // Sparse text/logo strokes sitting on a flat or smooth-gradient poster header/footer/side panel
  const isTypographyBanner =
    isUniformBorder ||
    (smoothFrac >= 0.56 &&
      internalFillFrac < 0.48 &&
      (bgMatchFrac >= 0.45 || smoothFrac >= 0.7) &&
      (transitions >= 2 || spanFrac < 0.55));

  return {
    smoothFrac,
    bgMatchFrac,
    internalFillFrac,
    spanFrac,
    meanGrad,
    isUniformBorder,
    isTypographyBanner,
  };
}

function estimateEdgeMedianColor(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  side: "top" | "bottom" | "left" | "right",
): [number, number, number] {
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  const strip = Math.max(2, Math.round(Math.min(width, height) * 0.015));

  if (side === "top" || side === "bottom") {
    const y0 = side === "top" ? 0 : Math.max(0, height - strip);
    const y1 = side === "top" ? Math.min(height, strip) : height;
    const stepX = Math.max(1, Math.floor(width / 64));
    for (let y = y0; y < y1; y += 1) {
      for (let x = 0; x < width; x += stepX) {
        const p = (y * width + x) * 4;
        rs.push(data[p]!);
        gs.push(data[p + 1]!);
        bs.push(data[p + 2]!);
      }
    }
  } else {
    const x0 = side === "left" ? 0 : Math.max(0, width - strip);
    const x1 = side === "left" ? Math.min(width, strip) : width;
    const stepY = Math.max(1, Math.floor(height / 64));
    for (let y = 0; y < height; y += stepY) {
      for (let x = x0; x < x1; x += 1) {
        const p = (y * width + x) * 4;
        rs.push(data[p]!);
        gs.push(data[p + 1]!);
        bs.push(data[p + 2]!);
      }
    }
  }

  if (rs.length === 0) return [240, 240, 240];
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  return [rs[mid]!, gs[mid]!, bs[mid]!];
}

/**
 * Inspects a front-facing rectified poster sheet to automatically strip outer
 * paper/frame borders and smooth-background title/credits typography banners,
 * isolating the inner artwork region (which sharply reduces false positives
 * caused by crisp vector typography on real printed posters).
 *
 * Strictly read-only: never mutates `rectified.data`.
 */
export function detectPosterArtworkCrop(
  rectified: RasterBuffer,
  options: DetectPosterArtworkOptions = {},
): PosterArtworkCropResult {
  const fullRect: NormalizedCropRect = { x: 0, y: 0, width: 1, height: 1 };
  const noCrop = (reason: string): PosterArtworkCropResult => ({
    detected: false,
    cropRect: { ...fullRect },
    ...(options.sourceQuad ? { mappedQuad: options.sourceQuad } : {}),
    removedAreaFraction: 0,
    trimmedSides: { top: 0, bottom: 0, left: 0, right: 0 },
    reason,
  });

  if (!isValidRaster(rectified) || rectified.width < 96 || rectified.height < 96) {
    return noCrop("Rectified poster is too small for automatic inner-artwork border trimming.");
  }

  const { width, height, data } = rectified;
  const maxBorderFrac = clamp(options.maxBorderTrimFraction ?? 0.24, 0.05, 0.35);
  const maxBannerFrac = clamp(options.maxBannerTrimFraction ?? 0.36, 0.1, 0.45);

  const topColor = estimateEdgeMedianColor(data, width, height, "top");
  const botColor = estimateEdgeMedianColor(data, width, height, "bottom");
  const leftColor = estimateEdgeMedianColor(data, width, height, "left");
  const rightColor = estimateEdgeMedianColor(data, width, height, "right");

  const maxBorderY = Math.floor(height * maxBorderFrac);
  const maxBorderX = Math.floor(width * maxBorderFrac);

  // Pass 1: Strip uniform outer paper / mat / frame margins from all 4 sides
  let y0 = 0;
  while (y0 < maxBorderY) {
    const st = analyzePosterSlice(data, width, "row", y0, 0, width, topColor);
    if (st.isUniformBorder) y0 += 1;
    else break;
  }
  let y1 = height;
  while (height - y1 < maxBorderY && y1 > y0 + 64) {
    const st = analyzePosterSlice(data, width, "row", y1 - 1, 0, width, botColor);
    if (st.isUniformBorder) y1 -= 1;
    else break;
  }
  let x0 = 0;
  while (x0 < maxBorderX) {
    const st = analyzePosterSlice(data, width, "col", x0, y0, y1, leftColor);
    if (st.isUniformBorder) x0 += 1;
    else break;
  }
  let x1 = width;
  while (width - x1 < maxBorderX && x1 > x0 + 64) {
    const st = analyzePosterSlice(data, width, "col", x1 - 1, y0, y1, rightColor);
    if (st.isUniformBorder) x1 -= 1;
    else break;
  }

  // Pass 2: Trim smooth-background typography / title / footer / side-panel banners
  // Allow tolerating tiny 1-2% accent lines/dividers inside a banner while stopping at dense artwork.
  const maxBannerY = Math.floor(height * maxBannerFrac);
  const maxBannerX = Math.floor(width * maxBannerFrac);
  const maxLineBridgeY = Math.max(2, Math.round(height * 0.015));
  const maxLineBridgeX = Math.max(2, Math.round(width * 0.015));

  const walkBanner = (
    start: number,
    dir: 1 | -1,
    limit: number,
    orientation: "row" | "col",
    spanStart: number,
    spanEnd: number,
    refCol: [number, number, number],
    maxBridge: number,
  ): { end: number; bannerCount: number; smoothSum: number } => {
    let cur = start;
    let lastValid = start;
    let bridgeRun = 0;
    let bannerCount = 0;
    let smoothSum = 0;

    while (dir === 1 ? cur < limit : cur > limit) {
      const idx = dir === 1 ? cur : cur - 1;
      const st = analyzePosterSlice(data, width, orientation, idx, spanStart, spanEnd, refCol);
      if (st.isTypographyBanner) {
        bannerCount += 1;
        smoothSum += st.smoothFrac;
        bridgeRun = 0;
        lastValid = cur + dir;
      } else {
        bridgeRun += 1;
        if (bridgeRun > maxBridge) break;
      }
      cur += dir;
    }
    return { end: lastValid, bannerCount, smoothSum };
  };

  const topBanner = walkBanner(y0, 1, maxBannerY, "row", x0, x1, topColor, maxLineBridgeY);
  const botBanner = walkBanner(
    y1,
    -1,
    Math.max(topBanner.end + Math.round(height * 0.42), height - maxBannerY),
    "row",
    x0,
    x1,
    botColor,
    maxLineBridgeY,
  );

  // Only adopt top/bottom banner trims if they span at least 4% of height cleanly
  if ((topBanner.end - y0) / height >= 0.04) y0 = topBanner.end;
  if ((y1 - botBanner.end) / height >= 0.04) y1 = botBanner.end;

  const leftBanner = walkBanner(x0, 1, maxBannerX, "col", y0, y1, leftColor, maxLineBridgeX);
  const rightBanner = walkBanner(
    x1,
    -1,
    Math.max(leftBanner.end + Math.round(width * 0.45), width - maxBannerX),
    "col",
    y0,
    y1,
    rightColor,
    maxLineBridgeX,
  );
  if ((leftBanner.end - x0) / width >= 0.05) x0 = leftBanner.end;
  if ((x1 - rightBanner.end) / width >= 0.05) x1 = rightBanner.end;

  const cropW = x1 - x0;
  const cropH = y1 - y0;
  const widthFrac = cropW / width;
  const heightFrac = cropH / height;
  const areaFrac = widthFrac * heightFrac;
  const removedAreaFraction = clamp(1 - areaFrac, 0, 1);

  if (cropW < 96 || cropH < 96 || widthFrac < 0.45 || heightFrac < 0.42 || areaFrac < 0.28) {
    return noCrop("Remaining inner region would be too small; keeping full rectified poster.");
  }

  if (removedAreaFraction < 0.1) {
    return noCrop("Poster artwork already fills nearly the entire sheet; no inner trim needed.");
  }

  // Verify the remaining inner artwork is genuinely richer/denser than the trimmed margins
  let innerSmoothSum = 0;
  let innerSamples = 0;
  const probeStepY = Math.max(1, Math.floor(cropH / 16));
  for (let y = y0 + probeStepY; y < y1 - probeStepY; y += probeStepY) {
    const st = analyzePosterSlice(data, width, "row", y, x0, x1, null);
    innerSmoothSum += st.smoothFrac;
    innerSamples += 1;
  }
  const innerSmooth = innerSamples > 0 ? innerSmoothSum / innerSamples : 1;
  if (innerSmooth > 0.88) {
    return noCrop("Poster interior is mostly flat graphics; keeping full rectified sheet.");
  }

  const cropRect: NormalizedCropRect = {
    x: roundMetric(x0 / width, 4),
    y: roundMetric(y0 / height, 4),
    width: roundMetric(cropW / width, 4),
    height: roundMetric(cropH / height, 4),
  };

  const mappedQuad = options.sourceQuad
    ? (projectRectIntoQuad(options.sourceQuad, cropRect) ?? undefined)
    : undefined;

  const trimmedPct = Math.round(removedAreaFraction * 100);
  return {
    detected: true,
    cropRect,
    ...(mappedQuad ? { mappedQuad } : {}),
    removedAreaFraction: roundMetric(removedAreaFraction, 4),
    trimmedSides: {
      top: roundMetric(y0 / height, 4),
      bottom: roundMetric((height - y1) / height, 4),
      left: roundMetric(x0 / width, 4),
      right: roundMetric((width - x1) / width, 4),
    },
    reason: `Trimmed ${trimmedPct}% outer poster borders/typography to isolate the artwork.`,
  };
}
