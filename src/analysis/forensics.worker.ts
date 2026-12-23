import {
  analyzePixelForensics,
  CFA_NATIVE_CROP_SIZE,
  computeAnalysisDimensions,
  ELA_JPEG_QUALITY,
  MAX_ANALYSIS_LONG_EDGE,
  type PixelForensicsMetrics,
  type RasterBuffer,
} from "./pixelForensics";

export type ForensicsWorkerRequest = {
  type: "analyze";
  requestId: number;
  blob: Blob;
};

export type ForensicsWorkerResultMessage = {
  type: "result";
  requestId: number;
  metrics: PixelForensicsMetrics;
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

const workerScope = self as unknown as {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
};

function respond(message: ForensicsWorkerResponse): void {
  workerScope.postMessage(message);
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
      metrics: { ...output.metrics, durationMs: totalMs },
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

workerScope.addEventListener("message", (event: MessageEvent<ForensicsWorkerRequest>) => {
  const request = event.data;
  if (request && request.type === "analyze") {
    void handleAnalyze(request);
  }
});
