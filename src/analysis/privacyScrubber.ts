import { MAX_PIXELS, MAX_SIDE } from "../../shared/imageInfo";
import { inspectForensicContext } from "./forensicContext";
import { parseMetadata } from "./metadata";

export type ScrubOutputFormat = "image/jpeg" | "image/png" | "image/webp";

export type ScrubFormatOption = {
  format: ScrubOutputFormat;
  label: string;
  extension: "jpg" | "png" | "webp";
  description: string;
};

export const SCRUB_OUTPUT_FORMATS: readonly ScrubFormatOption[] = [
  {
    format: "image/jpeg",
    label: "JPEG",
    extension: "jpg",
    description: "Smaller file, great for sharing photos",
  },
  {
    format: "image/png",
    label: "PNG",
    extension: "png",
    description: "Lossless copy, keeps transparency",
  },
  {
    format: "image/webp",
    label: "WebP",
    extension: "webp",
    description: "Modern compact copy",
  },
] as const;

export type CleanImageEncoder = (
  sourceBlob: Blob,
  targetMime: ScrubOutputFormat,
  quality: number,
) => Promise<{ blob: Blob; width: number; height: number }>;

export type ScrubVerificationResult = {
  verifiedClean: boolean;
  gpsRemoved: boolean;
  hasGpsRemaining: boolean;
  metadataEntriesRemaining: number;
  metadataBlocksRemaining: number;
  exifRemaining: boolean;
  xmpRemaining: boolean;
  iptcRemaining: boolean;
  pngTextRemaining: boolean;
  cameraRemaining: boolean;
  softwareRemaining: number;
  redactedFieldsRemaining: number;
  summary: string;
};

export type ScrubOptions = {
  format?: ScrubOutputFormat;
  /** Quality for JPEG / WebP encoding in [0.5, 1.0]. Defaults to 0.92. */
  quality?: number;
  /** Optional encoder override for deterministic tests. */
  encoder?: CleanImageEncoder;
};

export type ScrubResult = {
  blob: Blob;
  format: ScrubOutputFormat;
  filename: string;
  width: number;
  height: number;
  originalBytes: number;
  cleanBytes: number;
  verification: ScrubVerificationResult;
  /** Re-encoding onto a Canvas always drops C2PA Content Credentials from the derived copy. */
  c2paRemoved: boolean;
};

const DEFAULT_QUALITY = 0.92;

export function defaultScrubFormat(sourceMime?: string | null): ScrubOutputFormat {
  if (sourceMime === "image/png") return "image/png";
  if (sourceMime === "image/webp") return "image/webp";
  // JPEG and AVIF default to JPEG for universal sharing compatibility (users can choose PNG/WebP).
  return "image/jpeg";
}

export function buildCleanFilename(format: ScrubOutputFormat): string {
  if (format === "image/png") return "clean-copy.png";
  if (format === "image/webp") return "clean-copy.webp";
  return "clean-copy.jpg";
}

function detectActualScrubMime(bytes: Uint8Array, fallback: ScrubOutputFormat): ScrubOutputFormat {
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    return "image/png";
  }
  if (bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    bytes.byteLength >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return "image/webp";
  }
  return fallback;
}

function clampQuality(quality: number | undefined): number {
  if (typeof quality !== "number" || !Number.isFinite(quality)) return DEFAULT_QUALITY;
  return Math.min(1, Math.max(0.5, quality));
}

function assertSafeDimensions(width: number, height: number): void {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new Error("Could not read valid dimensions while creating a clean copy.");
  }
  if (width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS) {
    throw new Error("This image is too large to re-encode safely in your browser tab.");
  }
}

async function decodeWithHtmlImage(blob: Blob): Promise<HTMLImageElement> {
  if (typeof Image === "undefined" || typeof URL === "undefined") {
    throw new Error("Browser image decoding is unavailable in this environment.");
  }
  const objectUrl = URL.createObjectURL(blob);
  try {
    return await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => resolve(img);
      img.onerror = () =>
        reject(new Error("Your browser could not decode this image to create a clean copy."));
      img.src = objectUrl;
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function encodeDerivedCanvasCopy(
  sourceBlob: Blob,
  targetMime: ScrubOutputFormat,
  quality: number,
): Promise<{ blob: Blob; width: number; height: number }> {
  // Always decode into a brand-new derived Canvas surface; never mutate sourceBlob.
  let bitmap: ImageBitmap | null = null;
  let fallbackImg: HTMLImageElement | null = null;
  let width = 0;
  let height = 0;

  if (typeof createImageBitmap === "function") {
    try {
      bitmap = await createImageBitmap(sourceBlob);
      width = bitmap.width;
      height = bitmap.height;
    } catch {
      bitmap = null;
    }
  }

  if (!bitmap) {
    fallbackImg = await decodeWithHtmlImage(sourceBlob);
    width = fallbackImg.naturalWidth || fallbackImg.width;
    height = fallbackImg.naturalHeight || fallbackImg.height;
  }

  try {
    assertSafeDimensions(width, height);

    const drawSource = bitmap ?? fallbackImg!;

    // Prefer HTMLCanvasElement.toBlob() on the main thread (strictly CSP connect-src compliant; never fetch(dataUrl)).
    if (typeof document !== "undefined") {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        throw new Error("Could not initialise a 2D canvas to create the clean copy.");
      }
      if (targetMime === "image/jpeg") {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, width, height);
      }
      ctx.drawImage(drawSource, 0, 0, width, height);

      try {
        const cleanBlob = await new Promise<Blob>((resolve, reject) => {
          canvas.toBlob(
            (encoded) => {
              if (encoded && encoded.size > 0) resolve(encoded);
              else reject(new Error("Canvas failed to encode the clean copy."));
            },
            targetMime,
            targetMime === "image/png" ? undefined : quality,
          );
        });
        return { blob: cleanBlob, width, height };
      } finally {
        canvas.width = 0;
        canvas.height = 0;
      }
    }

    if (typeof OffscreenCanvas !== "undefined") {
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        throw new Error("Could not initialise an OffscreenCanvas to create the clean copy.");
      }
      if (targetMime === "image/jpeg") {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, width, height);
      }
      ctx.drawImage(drawSource, 0, 0, width, height);
      const cleanBlob = await canvas.convertToBlob({
        type: targetMime,
        quality: targetMime === "image/png" ? undefined : quality,
      });
      if (cleanBlob.size === 0) {
        throw new Error("OffscreenCanvas failed to encode the clean copy.");
      }
      return { blob: cleanBlob, width, height };
    }

    throw new Error("Canvas image encoding is unavailable in this browser.");
  } finally {
    bitmap?.close();
  }
}

export async function verifyScrubbedBytes(
  bytes: ArrayBuffer,
  options: { format: ScrubOutputFormat; width?: number; height?: number },
): Promise<ScrubVerificationResult> {
  const metadata = await parseMetadata(bytes);
  const forensics = inspectForensicContext(bytes, {
    format: options.format,
    width: options.width,
    height: options.height,
    metadata,
    c2pa: null,
  });

  const blocks = forensics.containerBlocks ?? {
    hasExif: false,
    hasXmp: false,
    hasIcc: false,
    hasIptc: false,
    hasPngText: false,
    metadataBlockCount: 0,
  };

  const hasGpsRemaining = forensics.privacy.hasGps;
  const metadataEntriesRemaining = metadata.entries.length;
  const metadataBlocksRemaining = blocks.metadataBlockCount;
  const cameraRemaining = forensics.camera !== null;
  const softwareRemaining = forensics.software.length;
  const redactedFieldsRemaining = forensics.privacy.redactedFieldCount;

  const verifiedClean =
    !hasGpsRemaining &&
    metadataEntriesRemaining === 0 &&
    metadataBlocksRemaining === 0 &&
    !blocks.hasExif &&
    !blocks.hasXmp &&
    !blocks.hasIptc &&
    !blocks.hasPngText &&
    !cameraRemaining &&
    softwareRemaining === 0 &&
    redactedFieldsRemaining === 0;

  let summary: string;
  if (verifiedClean) {
    summary = "Verified clean: 0 GPS tags and 0 metadata blocks remain in this copy.";
  } else {
    const remainingParts: string[] = [];
    if (hasGpsRemaining) remainingParts.push("GPS data");
    if (blocks.hasExif) remainingParts.push("EXIF");
    if (blocks.hasXmp) remainingParts.push("XMP");
    if (blocks.hasIptc) remainingParts.push("IPTC");
    if (blocks.hasPngText) remainingParts.push("PNG text");
    if (metadataEntriesRemaining > 0 && remainingParts.length === 0) {
      remainingParts.push(`${metadataEntriesRemaining} metadata entries`);
    }
    summary = `Post-check found remaining metadata (${remainingParts.join(", ") || "metadata blocks"}). Try exporting as PNG instead.`;
  }

  return {
    verifiedClean,
    gpsRemoved: !hasGpsRemaining,
    hasGpsRemaining,
    metadataEntriesRemaining,
    metadataBlocksRemaining,
    exifRemaining: blocks.hasExif,
    xmpRemaining: blocks.hasXmp,
    iptcRemaining: blocks.hasIptc,
    pngTextRemaining: blocks.hasPngText,
    cameraRemaining,
    softwareRemaining,
    redactedFieldsRemaining,
    summary,
  };
}

export async function scrubImageMetadata(
  originalBlob: Blob,
  options: ScrubOptions = {},
): Promise<ScrubResult> {
  if (!originalBlob || originalBlob.size === 0) {
    throw new Error("Cannot create a clean copy from an empty image.");
  }

  const requestedFormat = options.format ?? defaultScrubFormat(originalBlob.type);
  const quality = clampQuality(options.quality);
  const encoder = options.encoder ?? encodeDerivedCanvasCopy;

  const encoded = await encoder(originalBlob, requestedFormat, quality);
  if (!encoded.blob || encoded.blob.size === 0) {
    throw new Error("The clean copy could not be created.");
  }

  const cleanBuffer = await encoded.blob.arrayBuffer();
  const actualFormat = detectActualScrubMime(new Uint8Array(cleanBuffer), requestedFormat);
  const verification = await verifyScrubbedBytes(cleanBuffer, {
    format: actualFormat,
    width: encoded.width,
    height: encoded.height,
  });

  return {
    blob: encoded.blob,
    format: actualFormat,
    filename: buildCleanFilename(actualFormat),
    width: encoded.width,
    height: encoded.height,
    originalBytes: originalBlob.size,
    cleanBytes: encoded.blob.size,
    verification,
    c2paRemoved: true,
  };
}

/**
 * Triggers a CSP-safe browser file download via URL.createObjectURL(blob) + <a download>.
 * Never uses fetch(dataUrl) or inline styles.
 */
export function downloadCleanBlob(blob: Blob, filename: string): void {
  if (typeof document === "undefined" || typeof URL === "undefined") return;
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1_000);
}
