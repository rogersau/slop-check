/**
 * Bounded, opt-in embedded EXIF IFD1 thumbnail extractor and local browser
 * main-vs-thumbnail perceptual mismatch detector.
 *
 * Security & privacy invariants:
 * - Never runs automatically during the default scan (only invoked on explicit user click).
 * - Preserves original image bytes untouched; copies bounded thumbnail slices (<= 256 KiB).
 * - Strict bounds checking on every container chunk, ISOBMFF box, and TIFF IFD pointer.
 * - Validates JPEG SOI (FF D8) and EOI (FF D9) markers before accepting thumbnail bytes.
 * - Never fetches data: URLs or external URLs; always revokes object URLs and closes bitmaps.
 */

export const MAX_EXIF_THUMBNAIL_BYTES = 256 * 1024;
const MAX_CONTAINER_ITEMS = 4096;
const MAX_BMFF_BOXES = 512;
const MAX_EXIF_SCAN_BYTES = 4 * 1024 * 1024;

const textDecoder = new TextDecoder();
const EXIF_HEADER_PREFIX = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00];

export type EmbeddedThumbnailSource = "jpeg-exif" | "png-exif" | "webp-exif" | "avif-exif";

export type EmbeddedThumbnailExtractionResult =
  | {
      status: "found";
      bytes: Uint8Array;
      byteLength: number;
      width: number | null;
      height: number | null;
      source: EmbeddedThumbnailSource;
      ifd1Offset: number;
      thumbnailOffset: number;
    }
  | {
      status: "not_found";
      reason: string;
    }
  | {
      status: "rejected";
      reason: string;
      byteLength?: number;
    };

export type ThumbnailComparisonVerdict = "matches" | "minor-diff" | "mismatch";

export type ThumbnailComparisonClassification = {
  verdict: ThumbnailComparisonVerdict;
  label: string;
  explanation: string;
  aspectRatioDelta: number;
};

export type ThumbnailComparisonResult = {
  verdict: ThumbnailComparisonVerdict;
  label: string;
  explanation: string;
  mainWidth: number;
  mainHeight: number;
  thumbWidth: number;
  thumbHeight: number;
  aspectRatioDelta: number;
  dHashDistance: number;
  lumaMad: number;
  mainDHashHex: string;
  thumbDHashHex: string;
  orientationAdjusted: boolean;
};

function canRead(data: Uint8Array, offset: number, size: number): boolean {
  return (
    Number.isSafeInteger(offset) && offset >= 0 && size >= 0 && offset <= data.byteLength - size
  );
}

function readU16(data: Uint8Array, offset: number, le: boolean): number | null {
  if (!canRead(data, offset, 2)) return null;
  return le ? data[offset]! | (data[offset + 1]! << 8) : (data[offset]! << 8) | data[offset + 1]!;
}

function readU32(data: Uint8Array, offset: number, le: boolean): number | null {
  if (!canRead(data, offset, 4)) return null;
  if (le) {
    return (
      data[offset]! +
      data[offset + 1]! * 0x100 +
      data[offset + 2]! * 0x10000 +
      data[offset + 3]! * 0x1000000
    );
  }
  return (
    data[offset]! * 0x1000000 +
    data[offset + 1]! * 0x10000 +
    data[offset + 2]! * 0x100 +
    data[offset + 3]!
  );
}

function readUintBE(data: Uint8Array, offset: number, size: number): number | null {
  if (size === 0) return 0;
  if (size < 0 || size > 8 || !canRead(data, offset, size)) return null;
  let value = 0;
  for (let i = 0; i < size; i += 1) {
    value = value * 256 + data[offset + i]!;
    if (!Number.isSafeInteger(value)) return null;
  }
  return value;
}

function matchesBytes(data: Uint8Array, offset: number, expected: number[]): boolean {
  if (!canRead(data, offset, expected.length)) return false;
  for (let i = 0; i < expected.length; i += 1) {
    if (data[offset + i] !== expected[i]) return false;
  }
  return true;
}

function readU16OrU32Scalar(
  tiff: Uint8Array,
  entryOffset: number,
  type: number,
  le: boolean,
): number | null {
  if (type === 4) return readU32(tiff, entryOffset + 8, le);
  if (type === 3) return readU16(tiff, entryOffset + 8, le);
  return null;
}

function isAvifBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 16 || textDecoder.decode(bytes.subarray(4, 8)) !== "ftyp") {
    return false;
  }
  const size = readU32(bytes, 0, false);
  if (size === null || size < 16 || size > bytes.byteLength) return false;
  const major = textDecoder.decode(bytes.subarray(8, 12));
  if (major === "avif" || major === "avis") return true;
  for (let offset = 16; offset + 4 <= size; offset += 4) {
    const brand = textDecoder.decode(bytes.subarray(offset, offset + 4));
    if (brand === "avif" || brand === "avis") return true;
  }
  return false;
}

function readBmffBoxBounds(
  data: Uint8Array,
  offset: number,
  limit: number,
): { type: string; dataStart: number; end: number } | null {
  if (!canRead(data, offset, 8) || offset + 8 > limit) return null;
  const size32 = readU32(data, offset, false);
  if (size32 === null) return null;
  const type = textDecoder.decode(data.subarray(offset + 4, offset + 8));
  if (size32 === 0) return { type, dataStart: offset + 8, end: limit };
  if (size32 === 1) {
    if (!canRead(data, offset, 16) || offset + 16 > limit) return null;
    const size64 = readUintBE(data, offset + 8, 8);
    if (size64 === null || size64 < 16 || offset + size64 > limit) return null;
    return { type, dataStart: offset + 16, end: offset + size64 };
  }
  if (size32 < 8 || offset + size32 > limit) return null;
  return { type, dataStart: offset + 8, end: offset + size32 };
}

type LocatedExifTiff = {
  source: EmbeddedThumbnailSource;
  tiff: Uint8Array;
};

function locateExifTiffsInAvif(bytes: Uint8Array): LocatedExifTiff[] {
  const results: LocatedExifTiff[] = [];
  const exifItemIds = new Set<number>();
  const itemLocations = new Map<
    number,
    { offset: number; length: number; constructionMethod: 0 | 1 }
  >();
  let idatRange: { start: number; end: number } | null = null;

  let cursor = 0;
  let boxesSeen = 0;
  while (cursor < bytes.byteLength && boxesSeen < MAX_BMFF_BOXES) {
    const box = readBmffBoxBounds(bytes, cursor, bytes.byteLength);
    if (!box) break;
    boxesSeen += 1;

    if (box.type === "meta" && box.dataStart + 4 <= box.end) {
      let inner = box.dataStart + 4;
      let innerBoxes = 0;
      while (inner < box.end && innerBoxes < 256 && boxesSeen < MAX_BMFF_BOXES) {
        const child = readBmffBoxBounds(bytes, inner, box.end);
        if (!child) break;
        innerBoxes += 1;
        boxesSeen += 1;

        if (child.type === "idat") {
          idatRange = { start: child.dataStart, end: child.end };
        } else if (child.type === "iinf" && child.dataStart + 6 <= child.end) {
          const version = bytes[child.dataStart]!;
          const countOffset = child.dataStart + 4;
          const entryCount =
            version === 0 ? readU16(bytes, countOffset, false) : readU32(bytes, countOffset, false);
          let infeCursor = countOffset + (version === 0 ? 2 : 4);
          const maxEntries = Math.min(entryCount ?? 0, 256);
          for (let i = 0; i < maxEntries && infeCursor < child.end; i += 1) {
            const infe = readBmffBoxBounds(bytes, infeCursor, child.end);
            if (!infe) break;
            infeCursor = infe.end;
            if (infe.type !== "infe" || infe.dataStart + 8 > infe.end) continue;
            const infeVersion = bytes[infe.dataStart]!;
            if (infeVersion !== 2 && infeVersion !== 3) continue;
            const idSize = infeVersion === 2 ? 2 : 4;
            const itemId = readUintBE(bytes, infe.dataStart + 4, idSize);
            const typeOffset = infe.dataStart + 4 + idSize + 2;
            if (itemId === null || typeOffset + 4 > infe.end) continue;
            if (textDecoder.decode(bytes.subarray(typeOffset, typeOffset + 4)) === "Exif") {
              exifItemIds.add(itemId);
            }
          }
        } else if (child.type === "iloc" && child.dataStart + 8 <= child.end) {
          const version = bytes[child.dataStart]!;
          if (version <= 2) {
            const sizes0 = bytes[child.dataStart + 4]!;
            const sizes1 = bytes[child.dataStart + 5]!;
            const offsetSize = (sizes0 >> 4) & 0x0f;
            const lengthSize = sizes0 & 0x0f;
            const baseOffsetSize = (sizes1 >> 4) & 0x0f;
            const indexSize = version === 1 || version === 2 ? sizes1 & 0x0f : 0;
            const countOffset = child.dataStart + 6;
            const itemCount =
              version < 2 ? readU16(bytes, countOffset, false) : readU32(bytes, countOffset, false);
            let pos = countOffset + (version < 2 ? 2 : 4);
            const maxItems = Math.min(itemCount ?? 0, 256);
            for (let i = 0; i < maxItems && pos < child.end; i += 1) {
              const idSize = version < 2 ? 2 : 4;
              const itemId = readUintBE(bytes, pos, idSize);
              if (itemId === null) break;
              pos += idSize;
              let constructionMethod = 0;
              if (version === 1 || version === 2) {
                if (pos + 2 > child.end) break;
                constructionMethod = bytes[pos + 1]! & 0x0f;
                pos += 2;
              }
              if (pos + 2 > child.end) break;
              pos += 2; // data_reference_index
              const baseOffset = readUintBE(bytes, pos, baseOffsetSize);
              if (baseOffset === null) break;
              pos += baseOffsetSize;
              const extentCount = readU16(bytes, pos, false);
              if (extentCount === null || extentCount > 64) break;
              pos += 2;
              let singleStart: number | null = null;
              let singleLength: number | null = null;
              for (let e = 0; e < extentCount; e += 1) {
                if (indexSize > 0) {
                  if (pos + indexSize > child.end) {
                    pos = child.end;
                    break;
                  }
                  pos += indexSize;
                }
                const extOffset = readUintBE(bytes, pos, offsetSize);
                if (extOffset === null) {
                  pos = child.end;
                  break;
                }
                pos += offsetSize;
                const extLength = readUintBE(bytes, pos, lengthSize);
                if (extLength === null) {
                  pos = child.end;
                  break;
                }
                pos += lengthSize;
                if (
                  e === 0 &&
                  extentCount === 1 &&
                  (constructionMethod === 0 || constructionMethod === 1)
                ) {
                  singleStart = baseOffset + extOffset;
                  singleLength = extLength;
                }
              }
              if (
                singleStart !== null &&
                singleLength !== null &&
                singleLength > 0 &&
                (constructionMethod === 0 || constructionMethod === 1)
              ) {
                itemLocations.set(itemId, {
                  offset: singleStart,
                  length: singleLength,
                  constructionMethod,
                });
              }
            }
          }
        }
        inner = child.end;
      }
    }
    cursor = box.end;
  }

  for (const itemId of exifItemIds) {
    const loc = itemLocations.get(itemId);
    if (!loc || loc.length > MAX_EXIF_SCAN_BYTES) continue;
    let absOffset = loc.offset;
    let maxEnd = bytes.byteLength;
    if (loc.constructionMethod === 1) {
      if (!idatRange) continue;
      absOffset = idatRange.start + loc.offset;
      maxEnd = idatRange.end;
    }
    if (!canRead(bytes, absOffset, loc.length) || absOffset + loc.length > maxEnd) continue;
    const slice = bytes.subarray(absOffset, absOffset + loc.length);
    if (slice.byteLength >= 12) {
      const tiffOffset = readU32(slice, 0, false);
      if (tiffOffset !== null && 4 + tiffOffset < slice.byteLength) {
        results.push({ source: "avif-exif", tiff: slice.subarray(4 + tiffOffset) });
      } else if (matchesBytes(slice, 0, EXIF_HEADER_PREFIX)) {
        results.push({ source: "avif-exif", tiff: slice.subarray(6) });
      }
    }
  }

  return results;
}

function locateExifTiffs(bytes: Uint8Array): LocatedExifTiff[] {
  const results: LocatedExifTiff[] = [];

  // JPEG
  if (bytes.byteLength >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    let offset = 2;
    let segments = 0;
    while (offset + 2 < bytes.byteLength && segments < MAX_CONTAINER_ITEMS) {
      segments += 1;
      if (bytes[offset] !== 0xff) break;
      while (offset < bytes.byteLength && bytes[offset] === 0xff) offset += 1;
      if (offset >= bytes.byteLength) break;
      const marker = bytes[offset]!;
      offset += 1;
      if (marker === 0xd9 || marker === 0xda) break;
      if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
      const segLen = readU16(bytes, offset, false);
      if (segLen === null || segLen < 2 || !canRead(bytes, offset, segLen)) break;
      const seg = bytes.subarray(offset + 2, offset + segLen);
      if (marker === 0xe1 && seg.byteLength >= 14 && matchesBytes(seg, 0, EXIF_HEADER_PREFIX)) {
        results.push({ source: "jpeg-exif", tiff: seg.subarray(6) });
      }
      offset += segLen;
    }
    return results;
  }

  // PNG
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    let offset = 8;
    let chunks = 0;
    while (offset + 12 <= bytes.byteLength && chunks < MAX_CONTAINER_ITEMS) {
      chunks += 1;
      const len = readU32(bytes, offset, false);
      if (len === null || !canRead(bytes, offset + 8, len + 4)) break;
      const type = textDecoder.decode(bytes.subarray(offset + 4, offset + 8));
      if (type === "eXIf" && len <= MAX_EXIF_SCAN_BYTES) {
        results.push({
          source: "png-exif",
          tiff: bytes.subarray(offset + 8, offset + 8 + len),
        });
      } else if (type === "IEND") {
        break;
      }
      offset += 12 + len;
    }
    return results;
  }

  // WebP
  if (
    bytes.byteLength >= 12 &&
    textDecoder.decode(bytes.subarray(0, 4)) === "RIFF" &&
    textDecoder.decode(bytes.subarray(8, 12)) === "WEBP"
  ) {
    const riffSize = readU32(bytes, 4, true) ?? 0;
    const riffEnd = Math.min(bytes.byteLength, 8 + riffSize);
    let offset = 12;
    let chunks = 0;
    while (offset + 8 <= riffEnd && chunks < MAX_CONTAINER_ITEMS) {
      chunks += 1;
      const chunkLen = readU32(bytes, offset + 4, true);
      if (chunkLen === null || offset + 8 + chunkLen > riffEnd) break;
      const type = textDecoder.decode(bytes.subarray(offset, offset + 4));
      if (type === "EXIF" && chunkLen <= MAX_EXIF_SCAN_BYTES) {
        const payload = bytes.subarray(offset + 8, offset + 8 + chunkLen);
        const tiff = matchesBytes(payload, 0, EXIF_HEADER_PREFIX) ? payload.subarray(6) : payload;
        results.push({ source: "webp-exif", tiff });
      }
      offset += 8 + chunkLen + (chunkLen % 2);
    }
    return results;
  }

  // AVIF
  if (isAvifBytes(bytes)) {
    return locateExifTiffsInAvif(bytes);
  }

  return results;
}

function readJpegDimensions(jpeg: Uint8Array): { width: number | null; height: number | null } {
  if (jpeg.byteLength < 4 || jpeg[0] !== 0xff || jpeg[1] !== 0xd8) {
    return { width: null, height: null };
  }
  let offset = 2;
  let segments = 0;
  while (offset + 2 < jpeg.byteLength && segments < 512) {
    segments += 1;
    if (jpeg[offset] !== 0xff) break;
    while (offset < jpeg.byteLength && jpeg[offset] === 0xff) offset += 1;
    if (offset >= jpeg.byteLength) break;
    const marker = jpeg[offset]!;
    offset += 1;
    if (marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    const segLen = readU16(jpeg, offset, false);
    if (segLen === null || segLen < 2 || !canRead(jpeg, offset, segLen)) break;
    const isSof =
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf);
    if (isSof && segLen >= 7) {
      const height = readU16(jpeg, offset + 3, false);
      const width = readU16(jpeg, offset + 5, false);
      if (width && height) return { width, height };
    }
    offset += segLen;
  }
  return { width: null, height: null };
}

function extractThumbnailFromTiff(
  tiff: Uint8Array,
  source: EmbeddedThumbnailSource,
): EmbeddedThumbnailExtractionResult {
  if (tiff.byteLength < 8) {
    return { status: "not_found", reason: "EXIF TIFF header is too short." };
  }
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) {
    return { status: "not_found", reason: "EXIF TIFF byte order marker is invalid." };
  }
  const magic = readU16(tiff, 2, le);
  const ifd0 = readU32(tiff, 4, le);
  if (magic !== 42 || ifd0 === null || !canRead(tiff, ifd0, 2)) {
    return { status: "not_found", reason: "EXIF TIFF header or IFD0 offset is invalid." };
  }

  const count0 = readU16(tiff, ifd0, le);
  if (count0 === null || count0 > 256) {
    return { status: "not_found", reason: "EXIF IFD0 entry count is missing or out of bounds." };
  }
  const nextIfdPtrOffset = ifd0 + 2 + count0 * 12;
  if (!canRead(tiff, nextIfdPtrOffset, 4)) {
    return { status: "not_found", reason: "No EXIF IFD1 pointer found after IFD0." };
  }
  const ifd1Offset = readU32(tiff, nextIfdPtrOffset, le);
  if (ifd1Offset === null || ifd1Offset === 0) {
    return { status: "not_found", reason: "No embedded EXIF IFD1 thumbnail directory present." };
  }
  if (ifd1Offset === ifd0 || !canRead(tiff, ifd1Offset, 2)) {
    return { status: "rejected", reason: "EXIF IFD1 pointer is cyclic or out of bounds." };
  }

  const count1 = readU16(tiff, ifd1Offset, le);
  if (count1 === null || count1 === 0) {
    return { status: "not_found", reason: "EXIF IFD1 directory contains no entries." };
  }
  const start1 = ifd1Offset + 2;
  const max1 = Math.min(count1, Math.floor((tiff.byteLength - start1) / 12), 256);

  let thumbOffset: number | null = null;
  let thumbLength: number | null = null;
  for (let i = 0; i < max1; i += 1) {
    const entry = start1 + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === null || type === null || count < 1) continue;
    if (tag === 0x0201) {
      thumbOffset = readU16OrU32Scalar(tiff, entry, type, le);
    } else if (tag === 0x0202) {
      thumbLength = readU16OrU32Scalar(tiff, entry, type, le);
    }
  }

  if (thumbOffset === null || thumbLength === null || thumbLength === 0) {
    return {
      status: "not_found",
      reason: "EXIF IFD1 does not declare JPEG thumbnail offset and length tags.",
    };
  }

  if (thumbLength > MAX_EXIF_THUMBNAIL_BYTES) {
    return {
      status: "rejected",
      reason: "Embedded EXIF thumbnail exceeds the 256 KiB safety limit.",
      byteLength: thumbLength,
    };
  }

  if (!canRead(tiff, thumbOffset, thumbLength)) {
    return {
      status: "rejected",
      reason: "Embedded EXIF thumbnail offset or length points outside the EXIF block.",
      byteLength: thumbLength,
    };
  }

  const rawSlice = tiff.subarray(thumbOffset, thumbOffset + thumbLength);
  // Allow up to 2 trailing NUL alignment padding bytes after FF D9, common in TIFF encoders.
  let effectiveEnd = rawSlice.byteLength;
  let trimmedPadding = 0;
  while (effectiveEnd > 4 && rawSlice[effectiveEnd - 1] === 0x00 && trimmedPadding < 2) {
    effectiveEnd -= 1;
    trimmedPadding += 1;
  }

  const validJpegSig =
    effectiveEnd >= 4 &&
    rawSlice[0] === 0xff &&
    rawSlice[1] === 0xd8 &&
    rawSlice[effectiveEnd - 2] === 0xff &&
    rawSlice[effectiveEnd - 1] === 0xd9;

  if (!validJpegSig) {
    return {
      status: "rejected",
      reason: "Embedded EXIF thumbnail does not have a valid JPEG (FF D8 .. FF D9) signature.",
      byteLength: thumbLength,
    };
  }

  // Copy bounded bytes so callers don't retain the entire source image ArrayBuffer.
  const copy = rawSlice.slice(0, effectiveEnd);
  const dims = readJpegDimensions(copy);

  return {
    status: "found",
    bytes: copy,
    byteLength: copy.byteLength,
    width: dims.width,
    height: dims.height,
    source,
    ifd1Offset,
    thumbnailOffset: thumbOffset,
  };
}

/**
 * Pure bounded parser extracting an embedded JPEG EXIF thumbnail from JPEG, PNG,
 * WebP, or AVIF files via TIFF IFD0 -> IFD1 -> 0x0201 + 0x0202.
 */
export function extractEmbeddedExifThumbnail(
  buffer: ArrayBuffer,
): EmbeddedThumbnailExtractionResult {
  const bytes = new Uint8Array(buffer);
  const tiffs = locateExifTiffs(bytes);
  if (tiffs.length === 0) {
    return { status: "not_found", reason: "No EXIF metadata segment was found in this image." };
  }

  let firstRejection: EmbeddedThumbnailExtractionResult | null = null;
  for (const item of tiffs) {
    const result = extractThumbnailFromTiff(item.tiff, item.source);
    if (result.status === "found") return result;
    if (result.status === "rejected" && firstRejection === null) {
      firstRejection = result;
    }
  }

  return (
    firstRejection ?? {
      status: "not_found",
      reason: "EXIF metadata is present, but no embedded JPEG thumbnail was found in IFD1.",
    }
  );
}

/**
 * Reads EXIF IFD0 Orientation code (1..8) from the main image container, if present.
 * Used to align an unrotated sensor thumbnail with an EXIF-oriented main image.
 */
function readMainExifOrientation(buffer: ArrayBuffer): number {
  const tiffs = locateExifTiffs(new Uint8Array(buffer));
  for (const { tiff } of tiffs) {
    if (tiff.byteLength < 8) continue;
    const le = tiff[0] === 0x49 && tiff[1] === 0x49;
    const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
    if (!le && !be) continue;
    if (readU16(tiff, 2, le) !== 42) continue;
    const ifd0 = readU32(tiff, 4, le);
    if (ifd0 === null || !canRead(tiff, ifd0, 2)) continue;
    const count0 = readU16(tiff, ifd0, le) ?? 0;
    const start0 = ifd0 + 2;
    const max0 = Math.min(count0, Math.floor((tiff.byteLength - start0) / 12), 256);
    for (let i = 0; i < max0; i += 1) {
      const entry = start0 + i * 12;
      const tag = readU16(tiff, entry, le);
      const type = readU16(tiff, entry + 2, le);
      if (tag === 0x0112 && type === 3) {
        const val = readU16(tiff, entry + 8, le);
        if (val !== null && val >= 1 && val <= 8) return val;
      }
    }
  }
  return 1;
}

/**
 * Computes a 64-bit horizontal difference hash (dHash) from a 9×8 grayscale luma grid
 * (72 values in row-major order).
 */
export function computeDHash64(luma9x8: ArrayLike<number>): bigint {
  if (luma9x8.length < 72) {
    throw new RangeError("computeDHash64 requires at least 72 luma samples (9×8 grid).");
  }
  let hash = 0n;
  for (let y = 0; y < 8; y += 1) {
    const rowOffset = y * 9;
    for (let x = 0; x < 8; x += 1) {
      hash <<= 1n;
      if ((luma9x8[rowOffset + x] ?? 0) > (luma9x8[rowOffset + x + 1] ?? 0)) {
        hash |= 1n;
      }
    }
  }
  return hash;
}

export function formatDHashHex(hash: bigint): string {
  return hash.toString(16).padStart(16, "0");
}

/** Hamming distance (0..64) between two 64-bit hashes. */
export function hammingDistance64(a: bigint, b: bigint): number {
  let diff = (a ^ b) & 0xffff_ffff_ffff_ffffn;
  let dist = 0;
  while (diff !== 0n) {
    diff &= diff - 1n;
    dist += 1;
  }
  return dist;
}

/**
 * Computes mean absolute luma difference in [0, 1] between two 8×8 normalized luma grids
 * (64 values each, expected in [0, 1] or [0, 255] — auto-normalized if values > 1).
 */
export function computeLumaGridMad(a8x8: ArrayLike<number>, b8x8: ArrayLike<number>): number {
  const len = Math.min(a8x8.length, b8x8.length, 64);
  if (len === 0) return 1;
  let maxVal = 1;
  for (let i = 0; i < len; i += 1) {
    const va = a8x8[i] ?? 0;
    const vb = b8x8[i] ?? 0;
    if (va > maxVal) maxVal = va;
    if (vb > maxVal) maxVal = vb;
  }
  const scale = maxVal > 1 ? 255 : 1;
  let sum = 0;
  for (let i = 0; i < len; i += 1) {
    sum += Math.abs(((a8x8[i] ?? 0) - (b8x8[i] ?? 0)) / scale);
  }
  return Number((sum / len).toFixed(4));
}

/**
 * Pure classification rule turning aspect ratio delta, 64-bit dHash Hamming distance,
 * and 8×8 luma-grid MAD into an honest verdict + plain-English explanation.
 */
export function classifyThumbnailComparison(metrics: {
  mainWidth: number;
  mainHeight: number;
  thumbWidth: number;
  thumbHeight: number;
  dHashDistance: number;
  lumaMad: number;
  orientationAdjusted?: boolean;
}): ThumbnailComparisonClassification {
  const mainAspect = metrics.mainHeight > 0 ? metrics.mainWidth / metrics.mainHeight : 1;
  const thumbAspect = metrics.thumbHeight > 0 ? metrics.thumbWidth / metrics.thumbHeight : 1;
  const denom = Math.max(mainAspect, thumbAspect, 0.0001);
  const aspectRatioDelta = Number((Math.abs(mainAspect - thumbAspect) / denom).toFixed(4));

  const { dHashDistance, lumaMad } = metrics;
  const isMismatch =
    dHashDistance >= 18 ||
    lumaMad >= 0.22 ||
    aspectRatioDelta >= 0.25 ||
    (aspectRatioDelta >= 0.18 && (dHashDistance >= 12 || lumaMad >= 0.14));

  if (isMismatch) {
    return {
      verdict: "mismatch",
      label: "Thumbnail mismatch",
      explanation:
        "Embedded preview differs significantly — the main image may have been cropped or edited after the thumbnail was saved.",
      aspectRatioDelta,
    };
  }

  const isMinorDiff = dHashDistance >= 9 || lumaMad >= 0.1 || aspectRatioDelta >= 0.12;
  if (isMinorDiff) {
    return {
      verdict: "minor-diff",
      label: "Minor differences",
      explanation:
        "Embedded preview shows minor differences from the main image — this often happens after light cropping, aspect-ratio padding, or brightness and colour adjustments.",
      aspectRatioDelta,
    };
  }

  return {
    verdict: "matches",
    label: "Matches main image",
    explanation: metrics.orientationAdjusted
      ? "Embedded EXIF thumbnail closely matches the main image after aligning for the file's EXIF orientation tag."
      : "Embedded EXIF thumbnail closely matches the main image in framing and overall tone.",
    aspectRatioDelta,
  };
}

type DecodedDrawable = {
  source: CanvasImageSource;
  width: number;
  height: number;
  cleanup: () => void;
};

async function decodeBlobForCanvas(blob: Blob): Promise<DecodedDrawable> {
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob);
    return {
      source: bitmap,
      width: bitmap.width,
      height: bitmap.height,
      cleanup: () => {
        bitmap.close();
      },
    };
  }

  if (typeof Image === "undefined" || typeof URL === "undefined") {
    throw new Error("Image decoding APIs are unavailable in this environment.");
  }

  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image preview locally."));
      el.src = objectUrl;
    });
    return {
      source: img,
      width: img.naturalWidth,
      height: img.naturalHeight,
      cleanup: () => {
        URL.revokeObjectURL(objectUrl);
      },
    };
  } catch (error) {
    URL.revokeObjectURL(objectUrl);
    throw error;
  }
}

function sampleLumaGrid(
  drawable: DecodedDrawable,
  gridW: number,
  gridH: number,
  exifOrientation = 1,
): Float32Array {
  if (typeof document === "undefined") {
    throw new Error("Canvas sampling requires a browser document context.");
  }
  const canvas = document.createElement("canvas");
  canvas.width = gridW;
  canvas.height = gridH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("2D canvas context is unavailable.");
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";

  ctx.save();
  switch (exifOrientation) {
    case 2:
      ctx.transform(-1, 0, 0, 1, gridW, 0);
      ctx.drawImage(drawable.source, 0, 0, gridW, gridH);
      break;
    case 3:
      ctx.transform(-1, 0, 0, -1, gridW, gridH);
      ctx.drawImage(drawable.source, 0, 0, gridW, gridH);
      break;
    case 4:
      ctx.transform(1, 0, 0, -1, 0, gridH);
      ctx.drawImage(drawable.source, 0, 0, gridW, gridH);
      break;
    case 5:
      ctx.transform(0, 1, 1, 0, 0, 0);
      ctx.drawImage(drawable.source, 0, 0, gridH, gridW);
      break;
    case 6:
      ctx.transform(0, 1, -1, 0, gridW, 0);
      ctx.drawImage(drawable.source, 0, 0, gridH, gridW);
      break;
    case 7:
      ctx.transform(0, -1, -1, 0, gridW, gridH);
      ctx.drawImage(drawable.source, 0, 0, gridH, gridW);
      break;
    case 8:
      ctx.transform(0, -1, 1, 0, 0, gridH);
      ctx.drawImage(drawable.source, 0, 0, gridH, gridW);
      break;
    default:
      ctx.drawImage(drawable.source, 0, 0, gridW, gridH);
      break;
  }
  ctx.restore();

  const rgba = ctx.getImageData(0, 0, gridW, gridH).data;
  const out = new Float32Array(gridW * gridH);
  for (let i = 0; i < out.length; i += 1) {
    const base = i * 4;
    const r = rgba[base] ?? 0;
    const g = rgba[base + 1] ?? 0;
    const b = rgba[base + 2] ?? 0;
    out[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  }
  return out;
}

/**
 * Browser comparison helper comparing the original image Blob against an
 * extracted embedded EXIF thumbnail via aspect-ratio delta, 64-bit dHash
 * Hamming distance, and 8×8 luma-grid mean absolute difference.
 */
export async function compareEmbeddedThumbnailToMain(
  mainBlob: Blob,
  thumbBytes: Uint8Array,
): Promise<ThumbnailComparisonResult> {
  const thumbCopy = thumbBytes.slice();
  const thumbBlob = new Blob([thumbCopy], { type: "image/jpeg" });

  let mainOrientation = 1;
  try {
    mainOrientation = readMainExifOrientation(await mainBlob.arrayBuffer());
  } catch {
    mainOrientation = 1;
  }

  let mainDrawable: DecodedDrawable | null = null;
  let thumbDrawable: DecodedDrawable | null = null;
  try {
    [mainDrawable, thumbDrawable] = await Promise.all([
      decodeBlobForCanvas(mainBlob),
      decodeBlobForCanvas(thumbBlob),
    ]);

    const main9x8 = sampleLumaGrid(mainDrawable, 9, 8, 1);
    const main8x8 = sampleLumaGrid(mainDrawable, 8, 8, 1);
    const mainHash = computeDHash64(main9x8);

    const evaluateOrientation = (orient: number) => {
      const swapsAxes = orient >= 5 && orient <= 8;
      const effThumbW = swapsAxes ? thumbDrawable!.height : thumbDrawable!.width;
      const effThumbH = swapsAxes ? thumbDrawable!.width : thumbDrawable!.height;
      const thumb9x8 = sampleLumaGrid(thumbDrawable!, 9, 8, orient);
      const thumb8x8 = sampleLumaGrid(thumbDrawable!, 8, 8, orient);
      const thumbHash = computeDHash64(thumb9x8);
      const dHashDistance = hammingDistance64(mainHash, thumbHash);
      const lumaMad = computeLumaGridMad(main8x8, thumb8x8);
      const classification = classifyThumbnailComparison({
        mainWidth: mainDrawable!.width,
        mainHeight: mainDrawable!.height,
        thumbWidth: effThumbW,
        thumbHeight: effThumbH,
        dHashDistance,
        lumaMad,
        orientationAdjusted: orient !== 1,
      });
      return {
        ...classification,
        mainWidth: mainDrawable!.width,
        mainHeight: mainDrawable!.height,
        thumbWidth: effThumbW,
        thumbHeight: effThumbH,
        dHashDistance,
        lumaMad,
        mainDHashHex: formatDHashHex(mainHash),
        thumbDHashHex: formatDHashHex(thumbHash),
        orientationAdjusted: orient !== 1,
      };
    };

    const direct = evaluateOrientation(1);
    if (mainOrientation > 1) {
      const oriented = evaluateOrientation(mainOrientation);
      const directScore = direct.dHashDistance / 64 + direct.lumaMad + direct.aspectRatioDelta;
      const orientedScore =
        oriented.dHashDistance / 64 + oriented.lumaMad + oriented.aspectRatioDelta;
      if (orientedScore < directScore) {
        return oriented;
      }
    }
    return direct;
  } finally {
    mainDrawable?.cleanup();
    thumbDrawable?.cleanup();
  }
}
