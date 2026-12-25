import { detectPosterArtworkCrop, rectifyPosterRegion } from "./perspectiveRectify.ts";
import {
  analyzePixelForensics,
  CFA_NATIVE_CROP_SIZE,
  computeAnalysisDimensions,
  ELA_JPEG_QUALITY,
  MAX_ANALYSIS_LONG_EDGE,
  type PixelForensicsMetrics,
  type RasterBuffer,
} from "./pixelForensics.ts";
import {
  detectPosterQuadHybrid,
  parsePosterQuadWeights,
  POSTER_QUAD_NET_DEFAULT_THRESHOLD,
  toPosterQuadDetection,
  verifyPosterQuadWeightsBuffer,
  type PosterQuadNetWeights,
} from "./posterQuadNet.ts";
import {
  analyzePrintRecapture,
  detectPosterQuad,
  type PosterQuad,
  type PosterQuadDetection,
  type PreExtractedNativePatch,
  type PrintRecaptureReport,
  type RecapturePatchName,
} from "./recaptureForensics.ts";
import { detectPhoneScreenshotCrop, type ScreenshotCropDetection } from "./screenshotCrop.ts";
import posterQuadWeightsUrl from "./weights/poster-quad-v1.bin?url";

let cachedPosterWeightsPromise: Promise<PosterQuadNetWeights | null> | null = null;

function loadPosterQuadWeightsOnce(): Promise<PosterQuadNetWeights | null> {
  if (cachedPosterWeightsPromise) return cachedPosterWeightsPromise;
  cachedPosterWeightsPromise = (async () => {
    if (typeof fetch !== "function" || !posterQuadWeightsUrl) return null;
    try {
      const response = await fetch(posterQuadWeightsUrl, {
        credentials: "omit",
        cache: "force-cache",
      });
      if (!response.ok) return null;
      const buf = await response.arrayBuffer();
      const verified = await verifyPosterQuadWeightsBuffer(buf);
      if (!verified) return null;
      return parsePosterQuadWeights(buf);
    } catch {
      return null;
    }
  })();
  return cachedPosterWeightsPromise;
}

function attachInnerArtworkQuad(
  originalRaster: RasterBuffer,
  base: PosterQuadDetection,
): PosterQuadDetection {
  if (!base.detected) return base;
  try {
    const previewFlat = rectifyPosterRegion(originalRaster, base.quad, {
      maxDimension: 480,
      coordinateMode: "normalized",
      interpolation: "bilinear",
    });
    const inner = detectPosterArtworkCrop(previewFlat, {
      sourceQuad: base.quad,
    });
    if (inner.detected && inner.mappedQuad) {
      return {
        ...base,
        artworkQuad: inner.mappedQuad,
        artworkTrimFraction: inner.removedAreaFraction,
      };
    }
  } catch {
    // Keep outer posterQuad cleanly if inner artwork estimation fails.
  }
  return base;
}

export const RECAPTURE_NATIVE_PATCH_SIZE = 256;

export type NativePatchCropRect = {
  name: RecapturePatchName;
  sx: number;
  sy: number;
  size: number;
};

export type ForensicsWorkerRequest = {
  type: "analyze";
  requestId: number;
  blob: Blob;
};

export type ForensicsWorkerResultMessage = {
  type: "result";
  requestId: number;
  metrics: PixelForensicsMetrics;
  recapture?: PrintRecaptureReport | null;
  posterQuad?: PosterQuadDetection | null;
  screenshotCrop?: ScreenshotCropDetection | null;
  elaBlob: Blob | null;
  noiseBlob: Blob | null;
  fftBlob: Blob | null;
};

export type ForensicsWorkerErrorMessage = {
  type: "error";
  requestId: number;
  code: string;
  message: string;
};

export type ForensicsWorkerResponse = ForensicsWorkerResultMessage | ForensicsWorkerErrorMessage;

type WorkerGlobalScopeLike = {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
};

function respond(message: ForensicsWorkerResponse): void {
  const scope = (typeof self !== "undefined" ? self : undefined) as unknown as
    | WorkerGlobalScopeLike
    | undefined;
  scope?.postMessage(message);
}

function clampInt(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return Math.round(value);
}

/**
 * Plans up to 5 unscaled 1:1 native-resolution square patches (center + 4 inner
 * quadrants at 27%/73% of the ROI) directly in native `ImageBitmap` coordinates.
 * Uses 256x256 when native ROI >= 384px, 128x128 when >= 128px, or 64x64 when >= 64px.
 */
export function planNativeRecapturePatches(
  sourceWidth: number,
  sourceHeight: number,
  regionQuad?: PosterQuad,
): NativePatchCropRect[] {
  if (
    !Number.isInteger(sourceWidth) ||
    !Number.isInteger(sourceHeight) ||
    sourceWidth < 64 ||
    sourceHeight < 64
  ) {
    return [];
  }

  let minX = 0;
  let maxX = sourceWidth;
  let minY = 0;
  let maxY = sourceHeight;

  if (regionQuad) {
    const xs = regionQuad.map((pt) => Math.min(1, Math.max(0, pt.x)) * sourceWidth);
    const ys = regionQuad.map((pt) => Math.min(1, Math.max(0, pt.y)) * sourceHeight);
    const qMinX = Math.max(0, Math.floor(Math.min(...xs)));
    const qMaxX = Math.min(sourceWidth, Math.ceil(Math.max(...xs)));
    const qMinY = Math.max(0, Math.floor(Math.min(...ys)));
    const qMaxY = Math.min(sourceHeight, Math.ceil(Math.max(...ys)));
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
  const patchSize =
    minSide >= 384 ? RECAPTURE_NATIVE_PATCH_SIZE : minSide >= 128 ? 128 : minSide >= 64 ? 64 : 0;

  if (patchSize === 0 || minSide < patchSize) {
    return [];
  }

  const placeCentered = (cx: number, cy: number): { sx: number; sy: number } => ({
    sx: clampInt(cx - patchSize / 2, minX, maxX - patchSize),
    sy: clampInt(cy - patchSize / 2, minY, maxY - patchSize),
  });

  const center = placeCentered(minX + roiW * 0.5, minY + roiH * 0.5);
  if (roiW < patchSize * 1.4 || roiH < patchSize * 1.4) {
    return [{ name: "center", sx: center.sx, sy: center.sy, size: patchSize }];
  }

  const tl = placeCentered(minX + roiW * 0.27, minY + roiH * 0.27);
  const tr = placeCentered(minX + roiW * 0.73, minY + roiH * 0.27);
  const bl = placeCentered(minX + roiW * 0.27, minY + roiH * 0.73);
  const br = placeCentered(minX + roiW * 0.73, minY + roiH * 0.73);

  return [
    { name: "center", sx: center.sx, sy: center.sy, size: patchSize },
    { name: "top-left", sx: tl.sx, sy: tl.sy, size: patchSize },
    { name: "top-right", sx: tr.sx, sy: tr.sy, size: patchSize },
    { name: "bottom-left", sx: bl.sx, sy: bl.sy, size: patchSize },
    { name: "bottom-right", sx: br.sx, sy: br.sy, size: patchSize },
  ];
}

/**
 * Extracts 1:1 unscaled native-resolution patches directly from the full-size
 * `ImageBitmap` (reusing a single bounded patch canvas for O(1) memory even on 40MP photos).
 */
function extractNativeRecapturePatches(
  bitmap: ImageBitmap,
  regionQuad?: PosterQuad,
): PreExtractedNativePatch[] {
  const rects = planNativeRecapturePatches(bitmap.width, bitmap.height, regionQuad);
  if (rects.length === 0) return [];

  const patchSize = rects[0]!.size;
  const canvas = new OffscreenCanvas(patchSize, patchSize);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return [];

  const patches: PreExtractedNativePatch[] = [];
  for (const rect of rects) {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, rect.size, rect.size);
    ctx.drawImage(bitmap, rect.sx, rect.sy, rect.size, rect.size, 0, 0, rect.size, rect.size);
    const imgData = ctx.getImageData(0, 0, rect.size, rect.size);
    patches.push({
      name: rect.name,
      x: rect.sx,
      y: rect.sy,
      buffer: {
        width: rect.size,
        height: rect.size,
        data: imgData.data,
      },
    });
  }
  return patches;
}

async function encodeRasterToPngBlob(raster: RasterBuffer | null): Promise<Blob | null> {
  if (!raster) return null;
  const canvas = new OffscreenCanvas(raster.width, raster.height);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const imageData = ctx.createImageData(raster.width, raster.height);
  imageData.data.set(raster.data);
  ctx.putImageData(imageData, 0, 0);
  return canvas.convertToBlob({ type: "image/png" });
}

function extractNativeCenterCrop(bitmap: ImageBitmap): RasterBuffer | null {
  const cropW = Math.min(bitmap.width, CFA_NATIVE_CROP_SIZE);
  const cropH = Math.min(bitmap.height, CFA_NATIVE_CROP_SIZE);
  if (cropW < 64 || cropH < 64) return null;
  const sx = Math.floor((bitmap.width - cropW) / 2);
  const sy = Math.floor((bitmap.height - cropH) / 2);
  const canvas = new OffscreenCanvas(cropW, cropH);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, cropW, cropH);
  ctx.drawImage(bitmap, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
  const imgData = ctx.getImageData(0, 0, cropW, cropH);
  return { width: cropW, height: cropH, data: imgData.data };
}

async function handleAnalyze(request: ForensicsWorkerRequest): Promise<void> {
  const started = typeof performance !== "undefined" ? performance.now() : Date.now();

  if (typeof OffscreenCanvas === "undefined" || typeof createImageBitmap !== "function") {
    respond({
      type: "error",
      requestId: request.requestId,
      code: "forensics_unsupported",
      message: "This browser does not support off-thread pixel forensics rendering.",
    });
    return;
  }

  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(request.blob);
  } catch {
    respond({
      type: "error",
      requestId: request.requestId,
      code: "decode_failed",
      message: "The image could not be decoded for pixel forensics.",
    });
    return;
  }

  try {
    const sourceWidth = bitmap.width;
    const sourceHeight = bitmap.height;
    const { width, height, scaled } = computeAnalysisDimensions(
      sourceWidth,
      sourceHeight,
      MAX_ANALYSIS_LONG_EDGE,
    );

    const workCanvas = new OffscreenCanvas(width, height);
    const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });
    if (!workCtx) {
      respond({
        type: "error",
        requestId: request.requestId,
        code: "canvas_context_unavailable",
        message: "2D canvas rendering is unavailable in the forensics worker.",
      });
      return;
    }

    // Matte transparent images onto black to match JPEG's alpha-less re-encode baseline.
    workCtx.fillStyle = "#000000";
    workCtx.fillRect(0, 0, width, height);
    workCtx.drawImage(bitmap, 0, 0, width, height);
    const originalImgData = workCtx.getImageData(0, 0, width, height);
    const originalRaster: RasterBuffer = {
      width,
      height,
      data: originalImgData.data,
    };

    // Preserve a 1:1 native-resolution crop for Bayer CFA checks whenever the working buffer was downscaled.
    const nativeCrop = scaled ? extractNativeCenterCrop(bitmap) : null;

    // Detect framed poster boundary via verified pure-TS PosterQuadNet-v1 + sub-pixel
    // edge snapping (gracefully falling back to classical Hough if weights are unavailable),
    // then extract up to 5 unscaled 1:1 native-resolution patches directly from `bitmap`
    // (preserving AM halftone frequencies that vanish after 1024px downscaling).
    const posterWeights = await loadPosterQuadWeightsOnce();
    let posterQuadRaw: PosterQuadDetection;
    let classicalAttempted = false;
    if (posterWeights) {
      const hybrid = detectPosterQuadHybrid(originalRaster, posterWeights, {
        minPresenceProb: POSTER_QUAD_NET_DEFAULT_THRESHOLD,
        minMaskConsistency: 0.52,
        snapToEdges: true,
      });
      if (hybrid.detected) {
        posterQuadRaw = toPosterQuadDetection(hybrid);
      } else if (hybrid.presenceProb >= 0.35 && hybrid.maskConsistency >= 0.65) {
        classicalAttempted = true;
        const classical = detectPosterQuad(originalRaster);
        posterQuadRaw =
          classical.detected && classical.confidence >= 0.84
            ? classical
            : toPosterQuadDetection(hybrid);
      } else {
        posterQuadRaw = toPosterQuadDetection(hybrid);
      }
    } else {
      classicalAttempted = true;
      posterQuadRaw = detectPosterQuad(originalRaster);
    }

    let posterQuad: PosterQuadDetection = attachInnerArtworkQuad(originalRaster, posterQuadRaw);
    const regionQuad = posterQuad.detected ? posterQuad.quad : undefined;
    const nativePatches = extractNativeRecapturePatches(bitmap, regionQuad);
    const recapture = analyzePrintRecapture(originalRaster, {
      nativePatches: nativePatches.length > 0 ? nativePatches : undefined,
      regionQuad,
    });

    // If physical CMYK halftone print recapture IS strongly confirmed but the neural quad net
    // abstained (e.g. minimalist geometric prints), rescue via high-confidence classical quad.
    if (
      !posterQuad.detected &&
      !classicalAttempted &&
      recapture.likelihoodTier === "likely-print-recapture"
    ) {
      const classical = detectPosterQuad(originalRaster);
      if (classical.detected && classical.confidence >= 0.72) {
        posterQuad = attachInnerArtworkQuad(originalRaster, classical);
      }
    }
    const screenshotCrop = detectPhoneScreenshotCrop(originalRaster, {
      sourceWidth,
      sourceHeight,
      recaptureLikelyPrint: recapture.likelihoodTier === "likely-print-recapture",
    });

    // ELA reference: re-encode the working buffer at JPEG quality 0.90 and decode back to RGBA.
    let recompressedRaster: RasterBuffer | null = null;
    try {
      const reencodedBlob = await workCanvas.convertToBlob({
        type: "image/jpeg",
        quality: ELA_JPEG_QUALITY,
      });
      const reBitmap = await createImageBitmap(reencodedBlob);
      try {
        const reCanvas = new OffscreenCanvas(width, height);
        const reCtx = reCanvas.getContext("2d", { willReadFrequently: true });
        if (reCtx) {
          reCtx.fillStyle = "#000000";
          reCtx.fillRect(0, 0, width, height);
          reCtx.drawImage(reBitmap, 0, 0, width, height);
          const reImgData = reCtx.getImageData(0, 0, width, height);
          recompressedRaster = { width, height, data: reImgData.data };
        }
      } finally {
        reBitmap.close();
      }
    } catch {
      recompressedRaster = null;
    }

    const output = analyzePixelForensics({
      original: originalRaster,
      recompressed: recompressedRaster,
      nativeCrop,
      sourceWidth,
      sourceHeight,
      sourceMime: request.blob.type || undefined,
      sourceBytes: request.blob.size,
    });

    const [elaBlob, noiseBlob, fftBlob] = await Promise.all([
      encodeRasterToPngBlob(output.maps.ela).catch(() => null),
      encodeRasterToPngBlob(output.maps.noise).catch(() => null),
      encodeRasterToPngBlob(output.maps.fft).catch(() => null),
    ]);

    const totalMs = Math.max(
      output.metrics.durationMs,
      Math.round((typeof performance !== "undefined" ? performance.now() : Date.now()) - started),
    );

    respond({
      type: "result",
      requestId: request.requestId,
      metrics: { ...output.metrics, durationMs: totalMs, recapture, posterQuad, screenshotCrop },
      recapture,
      posterQuad,
      screenshotCrop,
      elaBlob,
      noiseBlob,
      fftBlob,
    });
  } catch {
    respond({
      type: "error",
      requestId: request.requestId,
      code: "forensics_failed",
      message: "Pixel forensics could not finish on this image.",
    });
  } finally {
    bitmap.close();
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  const scope = self as unknown as WorkerGlobalScopeLike;
  scope.addEventListener("message", (event: MessageEvent<ForensicsWorkerRequest>) => {
    const request = event.data;
    if (request && request.type === "analyze") {
      void handleAnalyze(request);
    }
  });
}
