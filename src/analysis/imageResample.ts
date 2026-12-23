/**
 * Pure TypeScript Pillow-parity separable image resampling and NCHW tensor
 * preprocessing for in-browser ONNX vision models.
 *
 * Matches Pillow's `libImaging/Resample.c` separable 2-pass 8-bit resampling
 * (`BILINEAR`, `BICUBIC` with Keys a = -0.5, and `LANCZOS` a = 3), ensuring
 * browser inference receives the exact spatial filter kernel used during Python
 * training/evaluation instead of browser-dependent `OffscreenCanvas.drawImage`.
 */

export type ResampleMethod = "bilinear" | "bicubic" | "lanczos";

export type ResizePolicy =
  | { kind: "exact"; width: number; height: number }
  | { kind: "shortest-edge"; shortestEdge: number; cropWidth: number; cropHeight: number };

export type NormalizeOptions = {
  rescaleFactor: number;
  mean: readonly [number, number, number];
  std: readonly [number, number, number];
};

export type PreprocessSpec = {
  resize: ResizePolicy;
  resample: ResampleMethod;
  rescaleFactor: number;
  mean: readonly [number, number, number];
  std: readonly [number, number, number];
};

export type PreprocessedTensor = {
  data: Float32Array;
  dims: [1, 3, number, number];
  resizedWidth: number;
  resizedHeight: number;
  outputWidth: number;
  outputHeight: number;
};

type KernelTable = {
  /** Start source index for each output coordinate `i`. */
  bounds: Int32Array;
  /** Number of taps (`xmax - xmin`) for each output coordinate `i`. */
  lengths: Int32Array;
  /** Offset into `weights` for each output coordinate `i`. */
  offsets: Int32Array;
  /** Normalized filter weights across all output coordinates. */
  weights: Float64Array;
};

const FILTER_SUPPORT: Record<ResampleMethod, number> = {
  bilinear: 1.0,
  bicubic: 2.0,
  lanczos: 3.0,
};

function bilinearFilter(x: number): number {
  const t = Math.abs(x);
  return t < 1.0 ? 1.0 - t : 0.0;
}

/** Pillow's Keys cubic filter (`a = -0.5`). */
function bicubicFilter(x: number): number {
  const t = Math.abs(x);
  const a = -0.5;
  if (t < 1.0) {
    return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
  }
  if (t < 2.0) {
    return ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a;
  }
  return 0.0;
}

function sinc(x: number): number {
  if (x === 0.0) return 1.0;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/** Pillow's Lanczos-3 filter (`support = 3.0`). */
function lanczosFilter(x: number): number {
  const t = Math.abs(x);
  if (t < 3.0) {
    return sinc(t) * sinc(t / 3.0);
  }
  return 0.0;
}

function getFilterFn(method: ResampleMethod): (x: number) => number {
  switch (method) {
    case "bilinear":
      return bilinearFilter;
    case "bicubic":
      return bicubicFilter;
    case "lanczos":
      return lanczosFilter;
  }
}

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new RangeError(`${name} must be a positive integer, got ${value}`);
  }
}

function clampByte(value: number): number {
  if (value <= 0) return 0;
  if (value >= 255) return 255;
  return Math.floor(value + 0.5);
}

/**
 * Precomputes separable 1D resampling coefficients matching Pillow's
 * `precompute_coeffs` in `libImaging/Resample.c`.
 */
function precomputeCoeffs(inSize: number, outSize: number, method: ResampleMethod): KernelTable {
  const filter = getFilterFn(method);
  const scale = inSize / outSize;
  const filterScale = scale < 1.0 ? 1.0 : scale;
  const support = FILTER_SUPPORT[method] * filterScale;
  const invFilterScale = 1.0 / filterScale;
  const maxKsize = Math.ceil(support) * 2 + 1;

  const bounds = new Int32Array(outSize);
  const lengths = new Int32Array(outSize);
  const offsets = new Int32Array(outSize);
  const weights = new Float64Array(outSize * maxKsize);

  let cursor = 0;
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;

    // Guard against empty windows on extreme edge cases by snapping to nearest pixel.
    if (xmax <= xmin) {
      const clamped = Math.min(inSize - 1, Math.max(0, Math.floor(center)));
      bounds[xx] = clamped;
      lengths[xx] = 1;
      offsets[xx] = cursor;
      weights[cursor] = 1.0;
      cursor += 1;
      continue;
    }

    const klen = xmax - xmin;
    bounds[xx] = xmin;
    lengths[xx] = klen;
    offsets[xx] = cursor;

    let weightSum = 0.0;
    for (let x = 0; x < klen; x++) {
      const w = filter((x + xmin - center + 0.5) * invFilterScale);
      weights[cursor + x] = w;
      weightSum += w;
    }

    if (weightSum !== 0.0) {
      const invSum = 1.0 / weightSum;
      for (let x = 0; x < klen; x++) {
        weights[cursor + x] = (weights[cursor + x] ?? 0) * invSum;
      }
    } else {
      weights[cursor] = 1.0;
      lengths[xx] = 1;
    }
    cursor += klen;
  }

  return {
    bounds,
    lengths,
    offsets,
    weights: weights.subarray(0, cursor),
  };
}

/**
 * Computes output dimensions for shortest-edge resizing, matching
 * `torchvision.transforms.Resize(size)` and Hugging Face `CLIPImageProcessor`.
 */
export function computeShortestEdgeDimensions(
  srcWidth: number,
  srcHeight: number,
  shortestEdge: number,
): { width: number; height: number } {
  assertPositiveInt(srcWidth, "srcWidth");
  assertPositiveInt(srcHeight, "srcHeight");
  assertPositiveInt(shortestEdge, "shortestEdge");

  if (srcWidth <= srcHeight) {
    if (srcWidth === shortestEdge) return { width: srcWidth, height: srcHeight };
    const newHeight = Math.max(1, Math.floor((srcHeight * shortestEdge) / srcWidth));
    return { width: shortestEdge, height: newHeight };
  }
  if (srcHeight === shortestEdge) return { width: srcWidth, height: srcHeight };
  const newWidth = Math.max(1, Math.floor((srcWidth * shortestEdge) / srcHeight));
  return { width: newWidth, height: shortestEdge };
}

/**
 * Separable RGBA -> packed RGB resampling matching Pillow's 2-pass 8-bit
 * `Image.resize((dstWidth, dstHeight), resample=...)` on `.convert("RGB")`.
 */
export function resampleRgbaToRgb(
  rgba: Uint8ClampedArray | Uint8Array,
  srcWidth: number,
  srcHeight: number,
  dstWidth: number,
  dstHeight: number,
  method: ResampleMethod = "bilinear",
): Uint8Array {
  assertPositiveInt(srcWidth, "srcWidth");
  assertPositiveInt(srcHeight, "srcHeight");
  assertPositiveInt(dstWidth, "dstWidth");
  assertPositiveInt(dstHeight, "dstHeight");

  const expectedRgba = srcWidth * srcHeight * 4;
  if (rgba.length < expectedRgba) {
    throw new RangeError(
      `RGBA buffer too small: expected at least ${expectedRgba} bytes, got ${rgba.length}`,
    );
  }

  // Pass 1: Horizontal resampling (srcWidth x srcHeight RGBA -> dstWidth x srcHeight RGB).
  const horiz = new Uint8Array(dstWidth * srcHeight * 3);
  if (srcWidth === dstWidth) {
    const totalPixels = srcWidth * srcHeight;
    for (let i = 0; i < totalPixels; i++) {
      const si = i * 4;
      const di = i * 3;
      horiz[di] = rgba[si] ?? 0;
      horiz[di + 1] = rgba[si + 1] ?? 0;
      horiz[di + 2] = rgba[si + 2] ?? 0;
    }
  } else {
    const hTable = precomputeCoeffs(srcWidth, dstWidth, method);
    for (let y = 0; y < srcHeight; y++) {
      const srcRowBase = y * srcWidth * 4;
      const dstRowBase = y * dstWidth * 3;
      for (let x = 0; x < dstWidth; x++) {
        const xmin = hTable.bounds[x] ?? 0;
        const klen = hTable.lengths[x] ?? 0;
        const wOff = hTable.offsets[x] ?? 0;
        let r = 0.0;
        let g = 0.0;
        let b = 0.0;
        for (let k = 0; k < klen; k++) {
          const w = hTable.weights[wOff + k] ?? 0.0;
          const si = srcRowBase + (xmin + k) * 4;
          r += (rgba[si] ?? 0) * w;
          g += (rgba[si + 1] ?? 0) * w;
          b += (rgba[si + 2] ?? 0) * w;
        }
        const di = dstRowBase + x * 3;
        horiz[di] = clampByte(r);
        horiz[di + 1] = clampByte(g);
        horiz[di + 2] = clampByte(b);
      }
    }
  }

  if (srcHeight === dstHeight) {
    return horiz;
  }

  // Pass 2: Vertical resampling (dstWidth x srcHeight RGB -> dstWidth x dstHeight RGB).
  const out = new Uint8Array(dstWidth * dstHeight * 3);
  const vTable = precomputeCoeffs(srcHeight, dstHeight, method);
  const rowStride = dstWidth * 3;

  for (let y = 0; y < dstHeight; y++) {
    const ymin = vTable.bounds[y] ?? 0;
    const klen = vTable.lengths[y] ?? 0;
    const wOff = vTable.offsets[y] ?? 0;
    const dstRowBase = y * rowStride;
    for (let x = 0; x < dstWidth; x++) {
      const colOffset = x * 3;
      let r = 0.0;
      let g = 0.0;
      let b = 0.0;
      for (let k = 0; k < klen; k++) {
        const w = vTable.weights[wOff + k] ?? 0.0;
        const si = (ymin + k) * rowStride + colOffset;
        r += (horiz[si] ?? 0) * w;
        g += (horiz[si + 1] ?? 0) * w;
        b += (horiz[si + 2] ?? 0) * w;
      }
      const di = dstRowBase + colOffset;
      out[di] = clampByte(r);
      out[di + 1] = clampByte(g);
      out[di + 2] = clampByte(b);
    }
  }

  return out;
}

/**
 * Center-crops a packed RGB image buffer, matching `torchvision` / Hugging Face
 * `center_crop` (zero-pads only if the source is smaller than the crop target).
 */
export function centerCropRgb(
  rgb: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  cropWidth: number,
  cropHeight: number,
): Uint8Array {
  assertPositiveInt(srcWidth, "srcWidth");
  assertPositiveInt(srcHeight, "srcHeight");
  assertPositiveInt(cropWidth, "cropWidth");
  assertPositiveInt(cropHeight, "cropHeight");

  const expectedRgb = srcWidth * srcHeight * 3;
  if (rgb.length < expectedRgb) {
    throw new RangeError(
      `RGB buffer too small: expected at least ${expectedRgb} bytes, got ${rgb.length}`,
    );
  }

  if (srcWidth === cropWidth && srcHeight === cropHeight) {
    return rgb.slice(0, expectedRgb);
  }

  const out = new Uint8Array(cropWidth * cropHeight * 3);
  const top = Math.floor((srcHeight - cropHeight) / 2);
  const left = Math.floor((srcWidth - cropWidth) / 2);

  for (let y = 0; y < cropHeight; y++) {
    const sy = y + top;
    if (sy < 0 || sy >= srcHeight) continue;
    const dstRow = y * cropWidth * 3;
    const srcRow = sy * srcWidth * 3;
    for (let x = 0; x < cropWidth; x++) {
      const sx = x + left;
      if (sx < 0 || sx >= srcWidth) continue;
      const si = srcRow + sx * 3;
      const di = dstRow + x * 3;
      out[di] = rgb[si] ?? 0;
      out[di + 1] = rgb[si + 1] ?? 0;
      out[di + 2] = rgb[si + 2] ?? 0;
    }
  }
  return out;
}

/**
 * Converts a packed uint8 RGB buffer to a planar NCHW `[1, 3, H, W]`
 * `Float32Array` with exact rescaling (`x * rescaleFactor`) and per-channel
 * normalization `(scaled - mean[c]) / std[c]`.
 */
export function rgbToNchwFloat32(
  rgb: Uint8Array,
  width: number,
  height: number,
  options: NormalizeOptions,
): Float32Array {
  assertPositiveInt(width, "width");
  assertPositiveInt(height, "height");

  const plane = width * height;
  if (rgb.length < plane * 3) {
    throw new RangeError(
      `RGB buffer too small: expected at least ${plane * 3} bytes, got ${rgb.length}`,
    );
  }

  const { rescaleFactor, mean, std } = options;
  const invStdR = 1.0 / std[0];
  const invStdG = 1.0 / std[1];
  const invStdB = 1.0 / std[2];
  const meanR = mean[0];
  const meanG = mean[1];
  const meanB = mean[2];

  const tensor = new Float32Array(3 * plane);
  const planeG = plane;
  const planeB = 2 * plane;

  for (let i = 0; i < plane; i++) {
    const si = i * 3;
    tensor[i] = ((rgb[si] ?? 0) * rescaleFactor - meanR) * invStdR;
    tensor[planeG + i] = ((rgb[si + 1] ?? 0) * rescaleFactor - meanG) * invStdG;
    tensor[planeB + i] = ((rgb[si + 2] ?? 0) * rescaleFactor - meanB) * invStdB;
  }

  return tensor;
}

/**
 * Full Pillow-parity preprocessing pipeline:
 * RGBA -> separable resize (exact or shortest-edge) -> optional center-crop ->
 * rescale (`1/255`) -> channel normalization -> NCHW `Float32Array`.
 */
export function preprocessRgbaToNchw(
  rgba: Uint8ClampedArray | Uint8Array,
  srcWidth: number,
  srcHeight: number,
  spec: PreprocessSpec,
): PreprocessedTensor {
  let resizedWidth: number;
  let resizedHeight: number;
  let outputWidth: number;
  let outputHeight: number;
  let rgb: Uint8Array;

  if (spec.resize.kind === "exact") {
    resizedWidth = spec.resize.width;
    resizedHeight = spec.resize.height;
    outputWidth = resizedWidth;
    outputHeight = resizedHeight;
    rgb = resampleRgbaToRgb(rgba, srcWidth, srcHeight, resizedWidth, resizedHeight, spec.resample);
  } else {
    const dims = computeShortestEdgeDimensions(srcWidth, srcHeight, spec.resize.shortestEdge);
    resizedWidth = dims.width;
    resizedHeight = dims.height;
    outputWidth = spec.resize.cropWidth;
    outputHeight = spec.resize.cropHeight;
    const resized = resampleRgbaToRgb(
      rgba,
      srcWidth,
      srcHeight,
      resizedWidth,
      resizedHeight,
      spec.resample,
    );
    rgb = centerCropRgb(resized, resizedWidth, resizedHeight, outputWidth, outputHeight);
  }

  const data = rgbToNchwFloat32(rgb, outputWidth, outputHeight, {
    rescaleFactor: spec.rescaleFactor,
    mean: spec.mean,
    std: spec.std,
  });

  return {
    data,
    dims: [1, 3, outputHeight, outputWidth],
    resizedWidth,
    resizedHeight,
    outputWidth,
    outputHeight,
  };
}
