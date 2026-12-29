/**
 * Pure local image-diff generator comparing two derived images/rasters.
 *
 * Strictly operates on derived bounded raster/Canvas copies — never mutates
 * original container bytes, never issues network requests, and exports via
 * `OffscreenCanvas.convertToBlob` / `HTMLCanvasElement.toBlob` (never `fetch(dataUrl)`).
 */

export type PixelDiffSensitivity = "1x" | "5x" | "15x";

export const PIXEL_DIFF_SENSITIVITIES: readonly PixelDiffSensitivity[] = ["1x", "5x", "15x"];

export const MAX_PIXEL_DIFF_LONG_EDGE = 1024;

export type PixelDiffRaster = {
  width: number;
  height: number;
  data: Uint8ClampedArray;
};

export type PixelDiffPreviewRef = {
  previewUrl: string;
  width?: number;
  height?: number;
};

export type PixelDiffSource =
  | Blob
  | ImageData
  | PixelDiffRaster
  | HTMLImageElement
  | PixelDiffPreviewRef;

export type PixelDiffStats = {
  changedPixelsPct: number;
  meanDelta: number;
  maxDelta: number;
  dimensionsMatch: boolean;
  widthA: number;
  heightA: number;
  widthB: number;
  heightB: number;
  comparedWidth: number;
  comparedHeight: number;
  sensitivity: PixelDiffSensitivity;
};

export type PixelDiffRasterResult = PixelDiffStats & {
  diffRaster: PixelDiffRaster;
};

export type PixelDiffResult = PixelDiffStats & {
  diffBlob: Blob;
};

export type ComputePixelDiffOptions = {
  sensitivity?: PixelDiffSensitivity;
  maxLongEdge?: number;
  /** Minimum max-channel absolute difference (0..255) for a pixel to count as changed. Default: 0. */
  changedThreshold?: number;
  originalDimsA?: { width: number; height: number };
  originalDimsB?: { width: number; height: number };
};

export type GeneratePixelDiffOptions = ComputePixelDiffOptions & {
  signal?: AbortSignal;
};

const SENSITIVITY_GAIN: Record<PixelDiffSensitivity, number> = {
  "1x": 1,
  "5x": 5,
  "15x": 15,
};

// Perceptual Inferno-inspired heatmap stops [t, r, g, b] for changed pixels.
const HEATMAP_STOPS: readonly (readonly [number, number, number, number])[] = [
  [0.0, 32, 16, 72],
  [0.25, 114, 28, 122],
  [0.5, 214, 66, 70],
  [0.75, 251, 155, 6],
  [1.0, 252, 255, 164],
];

function makeAbortError(message = "Pixel diff cancelled."): Error {
  const error = new Error(message);
  error.name = "AbortError";
  return error;
}

export function sensitivityToGain(sensitivity: PixelDiffSensitivity): number {
  return SENSITIVITY_GAIN[sensitivity];
}

function validateRaster(raster: PixelDiffRaster, label: string): void {
  if (
    !Number.isInteger(raster.width) ||
    !Number.isInteger(raster.height) ||
    raster.width <= 0 ||
    raster.height <= 0
  ) {
    throw new RangeError(`Invalid ${label} raster dimensions: ${raster.width}x${raster.height}`);
  }
  const required = raster.width * raster.height * 4;
  if (raster.data.length < required) {
    throw new RangeError(
      `Invalid ${label} raster buffer: expected at least ${required} bytes, got ${raster.data.length}`,
    );
  }
}

export function computeBoundedDiffDimensions(
  width: number,
  height: number,
  maxLongEdge = MAX_PIXEL_DIFF_LONG_EDGE,
): { width: number; height: number } {
  const safeMax =
    Number.isFinite(maxLongEdge) && maxLongEdge >= 1
      ? Math.floor(maxLongEdge)
      : MAX_PIXEL_DIFF_LONG_EDGE;
  const longEdge = Math.max(width, height);
  if (longEdge <= safeMax) {
    return { width, height };
  }
  const scale = safeMax / longEdge;
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/** Pure bilinear resampler returning a new derived raster (never mutates `src`). */
export function resampleRasterBilinear(
  src: PixelDiffRaster,
  dstWidth: number,
  dstHeight: number,
): PixelDiffRaster {
  validateRaster(src, "source");
  if (
    !Number.isInteger(dstWidth) ||
    !Number.isInteger(dstHeight) ||
    dstWidth <= 0 ||
    dstHeight <= 0
  ) {
    throw new RangeError(`Invalid target dimensions: ${dstWidth}x${dstHeight}`);
  }
  if (src.width === dstWidth && src.height === dstHeight) {
    return {
      width: dstWidth,
      height: dstHeight,
      data: new Uint8ClampedArray(src.data.subarray(0, dstWidth * dstHeight * 4)),
    };
  }

  const out = new Uint8ClampedArray(dstWidth * dstHeight * 4);
  const srcW = src.width;
  const srcH = src.height;
  const srcData = src.data;
  const scaleX = srcW / dstWidth;
  const scaleY = srcH / dstHeight;

  for (let y = 0; y < dstHeight; y += 1) {
    const sy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const wy0 = 1 - fy;

    for (let x = 0; x < dstWidth; x += 1) {
      const sx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const wx0 = 1 - fx;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = fx * wy0;
      const w01 = wx0 * fy;
      const w11 = fx * fy;

      const dstIdx = (y * dstWidth + x) * 4;
      out[dstIdx] = Math.round(
        srcData[i00]! * w00 + srcData[i10]! * w10 + srcData[i01]! * w01 + srcData[i11]! * w11,
      );
      out[dstIdx + 1] = Math.round(
        srcData[i00 + 1]! * w00 +
          srcData[i10 + 1]! * w10 +
          srcData[i01 + 1]! * w01 +
          srcData[i11 + 1]! * w11,
      );
      out[dstIdx + 2] = Math.round(
        srcData[i00 + 2]! * w00 +
          srcData[i10 + 2]! * w10 +
          srcData[i01 + 2]! * w01 +
          srcData[i11 + 2]! * w11,
      );
      out[dstIdx + 3] = Math.round(
        srcData[i00 + 3]! * w00 +
          srcData[i10 + 3]! * w10 +
          srcData[i01 + 3]! * w01 +
          srcData[i11 + 3]! * w11,
      );
    }
  }

  return { width: dstWidth, height: dstHeight, data: out };
}

function sampleHeatmap(t: number): readonly [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < HEATMAP_STOPS.length - 1; i += 1) {
    const lo = HEATMAP_STOPS[i]!;
    const hi = HEATMAP_STOPS[i + 1]!;
    if (clamped >= lo[0] && clamped <= hi[0]) {
      const span = hi[0] - lo[0];
      const f = span > 0 ? (clamped - lo[0]) / span : 0;
      return [
        Math.round(lo[1] + (hi[1] - lo[1]) * f),
        Math.round(lo[2] + (hi[2] - lo[2]) * f),
        Math.round(lo[3] + (hi[3] - lo[3]) * f),
      ];
    }
  }
  const last = HEATMAP_STOPS[HEATMAP_STOPS.length - 1]!;
  return [last[1], last[2], last[3]];
}

/**
 * Pure, synchronous per-pixel difference analyzer + heatmap raster generator.
 * Never mutates either input buffer.
 */
export function computePixelDiffFromRasters(
  rasterA: PixelDiffRaster,
  rasterB: PixelDiffRaster,
  options: ComputePixelDiffOptions = {},
): PixelDiffRasterResult {
  validateRaster(rasterA, "A");
  validateRaster(rasterB, "B");

  const sensitivity: PixelDiffSensitivity = options.sensitivity ?? "5x";
  const gain = sensitivityToGain(sensitivity);
  const maxLongEdge = options.maxLongEdge ?? MAX_PIXEL_DIFF_LONG_EDGE;
  const changedThreshold = Math.max(0, Math.min(255, Math.floor(options.changedThreshold ?? 0)));

  const widthA = options.originalDimsA?.width ?? rasterA.width;
  const heightA = options.originalDimsA?.height ?? rasterA.height;
  const widthB = options.originalDimsB?.width ?? rasterB.width;
  const heightB = options.originalDimsB?.height ?? rasterB.height;
  const dimensionsMatch = widthA === widthB && heightA === heightB;

  const target = computeBoundedDiffDimensions(rasterA.width, rasterA.height, maxLongEdge);
  const alignedA =
    rasterA.width === target.width && rasterA.height === target.height
      ? rasterA
      : resampleRasterBilinear(rasterA, target.width, target.height);
  const alignedB =
    rasterB.width === target.width && rasterB.height === target.height
      ? rasterB
      : resampleRasterBilinear(rasterB, target.width, target.height);

  const pixelCount = target.width * target.height;
  const diffData = new Uint8ClampedArray(pixelCount * 4);
  const dataA = alignedA.data;
  const dataB = alignedB.data;

  let changedCount = 0;
  let totalDelta = 0;
  let maxDelta = 0;

  for (let i = 0; i < pixelCount; i += 1) {
    const p = i * 4;
    const rA = dataA[p]!;
    const gA = dataA[p + 1]!;
    const bA = dataA[p + 2]!;
    const aA = dataA[p + 3]!;

    const dr = Math.abs(rA - dataB[p]!);
    const dg = Math.abs(gA - dataB[p + 1]!);
    const db = Math.abs(bA - dataB[p + 2]!);
    const da = Math.abs(aA - dataB[p + 3]!);

    const channelMax = Math.max(dr, dg, db, da);
    const rgbMean = (dr + dg + db) / 3;
    const pixelDelta = da > 0 ? Math.max(rgbMean, da) : rgbMean;

    totalDelta += pixelDelta;
    if (channelMax > maxDelta) maxDelta = channelMax;

    if (channelMax > changedThreshold) {
      changedCount += 1;
      const intensity = Math.min(1, (channelMax * gain) / 255);
      const [hr, hg, hb] = sampleHeatmap(intensity);
      diffData[p] = hr;
      diffData[p + 1] = hg;
      diffData[p + 2] = hb;
      diffData[p + 3] = 255;
    } else {
      // Muted luminance ghost of A so unchanged regions remain visually oriented.
      const luma = Math.round((0.299 * rA + 0.587 * gA + 0.114 * bA) * 0.22);
      diffData[p] = luma;
      diffData[p + 1] = luma;
      diffData[p + 2] = luma;
      diffData[p + 3] = 255;
    }
  }

  const changedPixelsPct =
    pixelCount > 0
      ? Number(Math.min(100, Math.max(0, (changedCount / pixelCount) * 100)).toFixed(2))
      : 0;
  const meanDelta = pixelCount > 0 ? Number((totalDelta / pixelCount).toFixed(2)) : 0;

  return {
    diffRaster: { width: target.width, height: target.height, data: diffData },
    changedPixelsPct,
    meanDelta,
    maxDelta,
    dimensionsMatch,
    widthA,
    heightA,
    widthB,
    heightB,
    comparedWidth: target.width,
    comparedHeight: target.height,
    sensitivity,
  };
}

/** Plain-English summary of pixel difference metrics (never claims AI or human authorship). */
export function summarizePixelDiff(stats: PixelDiffStats): string {
  const scalePrefix = stats.dimensionsMatch
    ? ""
    : `Different dimensions (${stats.widthA.toLocaleString()}×${stats.heightA.toLocaleString()} vs ${stats.widthB.toLocaleString()}×${stats.heightB.toLocaleString()}) — B was scaled to match A. `;

  if (stats.changedPixelsPct === 0) {
    return `${scalePrefix}Pixels match identically at this comparison size — no visual differences found.`;
  }

  if (stats.meanDelta < 3 && stats.maxDelta <= 25) {
    return `${scalePrefix}Very subtle pixel differences across ${stats.changedPixelsPct.toFixed(1)}% of pixels (average shift ${stats.meanDelta.toFixed(1)}/255) — typical of JPEG re-saving or light compression.`;
  }

  if (stats.changedPixelsPct < 10 && stats.maxDelta > 25) {
    return `${scalePrefix}Localized visual differences in ${stats.changedPixelsPct.toFixed(1)}% of pixels (peak shift ${stats.maxDelta}/255) — bright areas mark where pixels changed between A and B.`;
  }

  if (stats.meanDelta < 18) {
    return `${scalePrefix}Moderate pixel differences across ${stats.changedPixelsPct.toFixed(1)}% of pixels (average shift ${stats.meanDelta.toFixed(1)}/255, peak ${stats.maxDelta}/255) — consistent with re-encoding, colour adjustment, or edits.`;
  }

  return `${scalePrefix}Substantial visual differences across ${stats.changedPixelsPct.toFixed(1)}% of pixels (average shift ${stats.meanDelta.toFixed(1)}/255) — consistent with heavy editing, cropping, or different scenes.`;
}

function isRasterSource(source: PixelDiffSource): source is PixelDiffRaster | ImageData {
  return (
    typeof source === "object" &&
    source !== null &&
    "width" in source &&
    "height" in source &&
    "data" in source &&
    source.data instanceof Uint8ClampedArray
  );
}

function isPreviewRef(source: PixelDiffSource): source is PixelDiffPreviewRef {
  return typeof source === "object" && source !== null && "previewUrl" in source;
}

function isSafeLocalImageUrl(url: string): boolean {
  return (
    url.startsWith("blob:") ||
    url.startsWith("data:image/") ||
    (url.startsWith("/") && !url.startsWith("//"))
  );
}

function loadLocalImageElement(url: string, signal?: AbortSignal): Promise<HTMLImageElement> {
  if (!isSafeLocalImageUrl(url)) {
    return Promise.reject(new Error("Pixel diff only accepts local decoded images."));
  }
  if (signal?.aborted) {
    return Promise.reject(makeAbortError());
  }
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    let settled = false;

    const cleanup = () => {
      img.onload = null;
      img.onerror = null;
      signal?.removeEventListener("abort", onAbort);
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(makeAbortError());
    };

    signal?.addEventListener("abort", onAbort, { once: true });

    img.onload = () => {
      if (settled) return;
      settled = true;
      cleanup();
      if (img.naturalWidth <= 0 || img.naturalHeight <= 0) {
        reject(new Error("Could not decode image dimensions for pixel diff."));
        return;
      }
      resolve(img);
    };

    img.onerror = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("Could not decode image for pixel diff."));
    };

    img.decoding = "async";
    img.src = url;
  });
}

function drawDrawableToRaster(
  drawable: CanvasImageSource,
  dstWidth: number,
  dstHeight: number,
): PixelDiffRaster {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(dstWidth, dstHeight);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Canvas 2D context unavailable.");
    ctx.clearRect(0, 0, dstWidth, dstHeight);
    ctx.drawImage(drawable, 0, 0, dstWidth, dstHeight);
    const imgData = ctx.getImageData(0, 0, dstWidth, dstHeight);
    return { width: imgData.width, height: imgData.height, data: imgData.data };
  }
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = dstWidth;
    canvas.height = dstHeight;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Canvas 2D context unavailable.");
    ctx.clearRect(0, 0, dstWidth, dstHeight);
    ctx.drawImage(drawable, 0, 0, dstWidth, dstHeight);
    const imgData = ctx.getImageData(0, 0, dstWidth, dstHeight);
    return { width: imgData.width, height: imgData.height, data: imgData.data };
  }
  throw new Error("Canvas is unavailable in this environment.");
}

type DecodedSource = {
  origWidth: number;
  origHeight: number;
  toRaster: (targetWidth: number, targetHeight: number) => PixelDiffRaster;
  dispose: () => void;
};

async function prepareSource(
  source: PixelDiffSource,
  signal?: AbortSignal,
): Promise<DecodedSource> {
  if (signal?.aborted) throw makeAbortError();

  if (isRasterSource(source)) {
    validateRaster(source, "input");
    return {
      origWidth: source.width,
      origHeight: source.height,
      toRaster: (w, h) =>
        source.width === w && source.height === h
          ? { width: source.width, height: source.height, data: source.data }
          : resampleRasterBilinear(source, w, h),
      dispose: () => {},
    };
  }

  if (source instanceof Blob) {
    if (typeof createImageBitmap === "function") {
      try {
        const bitmap = await createImageBitmap(source);
        if (signal?.aborted) {
          bitmap.close();
          throw makeAbortError();
        }
        return {
          origWidth: bitmap.width,
          origHeight: bitmap.height,
          toRaster: (w, h) => drawDrawableToRaster(bitmap, w, h),
          dispose: () => bitmap.close(),
        };
      } catch (err) {
        if (err instanceof Error && err.name === "AbortError") throw err;
        // Fallback to object URL + Image below.
      }
    }
    const tempUrl = URL.createObjectURL(source);
    try {
      const img = await loadLocalImageElement(tempUrl, signal);
      return {
        origWidth: img.naturalWidth,
        origHeight: img.naturalHeight,
        toRaster: (w, h) => drawDrawableToRaster(img, w, h),
        dispose: () => URL.revokeObjectURL(tempUrl),
      };
    } catch (err) {
      URL.revokeObjectURL(tempUrl);
      throw err;
    }
  }

  if (isPreviewRef(source)) {
    const img = await loadLocalImageElement(source.previewUrl, signal);
    return {
      origWidth: source.width && source.width > 0 ? source.width : img.naturalWidth,
      origHeight: source.height && source.height > 0 ? source.height : img.naturalHeight,
      toRaster: (w, h) => drawDrawableToRaster(img, w, h),
      dispose: () => {},
    };
  }

  // HTMLImageElement
  if (source.naturalWidth <= 0 || source.naturalHeight <= 0) {
    throw new Error("Image element is not loaded.");
  }
  return {
    origWidth: source.naturalWidth,
    origHeight: source.naturalHeight,
    toRaster: (w, h) => drawDrawableToRaster(source, w, h),
    dispose: () => {},
  };
}

// ---------- Minimal pure-JS uncompressed PNG fallback (used only when Canvas is absent, e.g. Node) ----------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.byteLength; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.byteLength; i += 1) {
    a = (a + bytes[i]!) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function writeU32BE(out: Uint8Array, offset: number, value: number): void {
  out[offset] = (value >>> 24) & 0xff;
  out[offset + 1] = (value >>> 16) & 0xff;
  out[offset + 2] = (value >>> 8) & 0xff;
  out[offset + 3] = value & 0xff;
}

function makePngChunk(type: string, payload: Uint8Array): Uint8Array {
  const chunk = new Uint8Array(12 + payload.byteLength);
  writeU32BE(chunk, 0, payload.byteLength);
  for (let i = 0; i < 4; i += 1) {
    chunk[4 + i] = type.charCodeAt(i);
  }
  chunk.set(payload, 8);
  const crc = crc32(chunk.subarray(4, 8 + payload.byteLength));
  writeU32BE(chunk, 8 + payload.byteLength, crc);
  return chunk;
}

function encodeUncompressedPngBlob(raster: PixelDiffRaster): Blob {
  const { width, height, data } = raster;
  const rowBytes = width * 4;
  const raw = new Uint8Array((rowBytes + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const dstRow = y * (rowBytes + 1);
    raw[dstRow] = 0; // filter type None
    raw.set(data.subarray(y * rowBytes, (y + 1) * rowBytes), dstRow + 1);
  }

  // Wrap raw scanlines in valid zlib stored DEFLATE blocks (max 65535 bytes/block)
  const blockCount = Math.max(1, Math.ceil(raw.byteLength / 65535));
  const zlib = new Uint8Array(2 + raw.byteLength + blockCount * 5 + 4);
  zlib[0] = 0x78; // CMF: deflate, 32K window
  zlib[1] = 0x01; // FLG: no preset dict, fcheck
  let zOff = 2;
  let rOff = 0;
  for (let b = 0; b < blockCount; b += 1) {
    const remaining = raw.byteLength - rOff;
    const len = Math.min(65535, remaining);
    const isFinal = b === blockCount - 1 ? 1 : 0;
    zlib[zOff++] = isFinal;
    zlib[zOff++] = len & 0xff;
    zlib[zOff++] = (len >>> 8) & 0xff;
    const nlen = ~len & 0xffff;
    zlib[zOff++] = nlen & 0xff;
    zlib[zOff++] = (nlen >>> 8) & 0xff;
    zlib.set(raw.subarray(rOff, rOff + len), zOff);
    zOff += len;
    rOff += len;
  }
  writeU32BE(zlib, zOff, adler32(raw));

  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const cIhdr = makePngChunk("IHDR", ihdr);
  const cIdat = makePngChunk("IDAT", zlib);
  const cIend = makePngChunk("IEND", new Uint8Array(0));

  return new Blob(
    [
      sig.buffer as ArrayBuffer,
      cIhdr.buffer as ArrayBuffer,
      cIdat.buffer as ArrayBuffer,
      cIend.buffer as ArrayBuffer,
    ],
    { type: "image/png" },
  );
}

async function encodeRasterToPngBlob(raster: PixelDiffRaster): Promise<Blob> {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(raster.width, raster.height);
    const ctx = canvas.getContext("2d");
    if (ctx && typeof ImageData !== "undefined") {
      const clamped = new Uint8ClampedArray(raster.data.length);
      clamped.set(raster.data);
      ctx.putImageData(new ImageData(clamped, raster.width, raster.height), 0, 0);
      return canvas.convertToBlob({ type: "image/png" });
    }
  }
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = raster.width;
    canvas.height = raster.height;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      const imgData = ctx.createImageData(raster.width, raster.height);
      imgData.data.set(raster.data);
      ctx.putImageData(imgData, 0, 0);
      return new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error("Could not encode pixel diff PNG."));
        }, "image/png");
      });
    }
  }
  return encodeUncompressedPngBlob(raster);
}

/**
 * Generates a bounded local per-pixel diff heatmap Blob and summary metrics
 * from two decoded images, Blobs, or rasters.
 */
export async function generatePixelDiff(
  sourceA: PixelDiffSource,
  sourceB: PixelDiffSource,
  options: GeneratePixelDiffOptions = {},
): Promise<PixelDiffResult> {
  if (options.signal?.aborted) throw makeAbortError();

  let decodedA: DecodedSource | null = null;
  let decodedB: DecodedSource | null = null;
  try {
    [decodedA, decodedB] = await Promise.all([
      prepareSource(sourceA, options.signal),
      prepareSource(sourceB, options.signal),
    ]);
    if (options.signal?.aborted) throw makeAbortError();

    const maxLongEdge = options.maxLongEdge ?? MAX_PIXEL_DIFF_LONG_EDGE;
    const target = computeBoundedDiffDimensions(
      decodedA.origWidth,
      decodedA.origHeight,
      maxLongEdge,
    );

    const rasterA = decodedA.toRaster(target.width, target.height);
    const rasterB = decodedB.toRaster(target.width, target.height);

    const computed = computePixelDiffFromRasters(rasterA, rasterB, {
      ...options,
      originalDimsA: options.originalDimsA ?? {
        width: decodedA.origWidth,
        height: decodedA.origHeight,
      },
      originalDimsB: options.originalDimsB ?? {
        width: decodedB.origWidth,
        height: decodedB.origHeight,
      },
    });
    if (options.signal?.aborted) throw makeAbortError();

    const diffBlob = await encodeRasterToPngBlob(computed.diffRaster);
    if (options.signal?.aborted) throw makeAbortError();

    return {
      diffBlob,
      changedPixelsPct: computed.changedPixelsPct,
      meanDelta: computed.meanDelta,
      maxDelta: computed.maxDelta,
      dimensionsMatch: computed.dimensionsMatch,
      widthA: computed.widthA,
      heightA: computed.heightA,
      widthB: computed.widthB,
      heightB: computed.heightB,
      comparedWidth: computed.comparedWidth,
      comparedHeight: computed.comparedHeight,
      sensitivity: computed.sensitivity,
    };
  } finally {
    decodedA?.dispose();
    decodedB?.dispose();
  }
}
