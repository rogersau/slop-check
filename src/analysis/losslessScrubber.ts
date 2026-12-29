/**
 * Pure lossless binary container metadata stripper for JPEG, PNG, and WebP.
 *
 * Filters metadata segments/chunks at the container level without decoding or
 * re-encoding a single pixel, preserving exact image bitstreams byte-for-byte.
 * Never mutates the caller's input ArrayBuffer.
 */

import {
  verifyScrubbedBytes,
  type ScrubOutputFormat,
  type ScrubVerificationResult,
} from "./privacyScrubber";

export type RemovedMetadataBlock = {
  name: string;
  bytes: number;
};

export type LosslessScrubOptions = {
  /** Preserve embedded ICC / colour profile blocks when true. Defaults to false. */
  keepColorProfile?: boolean;
};

export type LosslessScrubResult = {
  bytes: Uint8Array;
  blob: Blob;
  filename: string;
  mime: ScrubOutputFormat;
  originalBytes: number;
  cleanBytes: number;
  removedBlocks: RemovedMetadataBlock[];
  keptColorProfile: boolean;
  c2paRemoved: boolean;
  verification: ScrubVerificationResult;
};

const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const textDecoder = new TextDecoder();

const PNG_COLOR_CHUNKS = new Set(["iCCP", "sRGB", "gAMA", "cHRM", "cICP", "mDCV", "cLLI"]);
const PNG_KEEP_ANCILLARY_CHUNKS = new Set(["tRNS", "bKGD", "pHYs", "sBIT", "hIST", "sPLT"]);
const PNG_CRITICAL_CHUNKS = new Set(["IHDR", "PLTE", "IDAT", "IEND"]);

const WEBP_METADATA_CHUNKS = new Set(["EXIF", "XMP ", "C2PA", "JUMB", "JUMD"]);

export function supportsLosslessScrub(mime?: string | null): mime is ScrubOutputFormat {
  return mime === "image/jpeg" || mime === "image/png" || mime === "image/webp";
}

export function buildLosslessCleanFilename(mime: ScrubOutputFormat): string {
  if (mime === "image/png") return "clean-copy-lossless.png";
  if (mime === "image/webp") return "clean-copy-lossless.webp";
  return "clean-copy-lossless.jpg";
}

function detectContainerMime(bytes: Uint8Array): ScrubOutputFormat | "image/avif" | null {
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return "image/png";
  }
  if (bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    bytes.byteLength >= 12 &&
    textDecoder.decode(bytes.subarray(0, 4)) === "RIFF" &&
    textDecoder.decode(bytes.subarray(8, 12)) === "WEBP"
  ) {
    return "image/webp";
  }
  if (bytes.byteLength >= 16 && textDecoder.decode(bytes.subarray(4, 8)) === "ftyp") {
    const ftypHeader = textDecoder.decode(bytes.subarray(8, Math.min(bytes.byteLength, 32)));
    if (ftypHeader.includes("avif") || ftypHeader.includes("avis")) {
      return "image/avif";
    }
  }
  return null;
}

function readU16BE(data: Uint8Array, offset: number): number {
  return (data[offset]! << 8) | data[offset + 1]!;
}

function readU32BE(data: Uint8Array, offset: number): number {
  return (
    data[offset]! * 0x1000000 +
    data[offset + 1]! * 0x10000 +
    data[offset + 2]! * 0x100 +
    data[offset + 3]!
  );
}

function readU32LE(data: Uint8Array, offset: number): number {
  return (
    data[offset]! +
    data[offset + 1]! * 0x100 +
    data[offset + 2]! * 0x10000 +
    data[offset + 3]! * 0x1000000
  );
}

function writeU32LE(data: Uint8Array, offset: number, value: number): void {
  data[offset] = value & 0xff;
  data[offset + 1] = (value >>> 8) & 0xff;
  data[offset + 2] = (value >>> 16) & 0xff;
  data[offset + 3] = (value >>> 24) & 0xff;
}

function startsWithAscii(data: Uint8Array, prefix: string): boolean {
  if (data.byteLength < prefix.length) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    if (data[i] !== prefix.charCodeAt(i)) return false;
  }
  return true;
}

function concatParts(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const part of parts) total += part.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

class RemovedBlockLedger {
  private readonly totals = new Map<string, number>();

  add(name: string, bytes: number): void {
    if (bytes <= 0) return;
    this.totals.set(name, (this.totals.get(name) ?? 0) + bytes);
  }

  toArray(): RemovedMetadataBlock[] {
    const out: RemovedMetadataBlock[] = [];
    for (const [name, bytes] of this.totals.entries()) {
      out.push({ name, bytes });
    }
    return out;
  }
}

type RawStripResult = {
  bytes: Uint8Array;
  removedBlocks: RemovedMetadataBlock[];
  keptColorProfile: boolean;
  c2paRemoved: boolean;
};

function classifyJpegApp1(payload: Uint8Array): string {
  if (startsWithAscii(payload, "Exif\0\0")) return "EXIF (APP1)";
  if (
    startsWithAscii(payload, "http://ns.adobe.com/xap/1.0/\0") ||
    startsWithAscii(payload, "http://ns.adobe.com/xmp/extension/\0")
  ) {
    return "XMP (APP1)";
  }
  return "APP1 metadata";
}

function stripJpegLossless(src: Uint8Array, keepColorProfile: boolean): RawStripResult {
  if (src.byteLength < 4 || src[0] !== 0xff || src[1] !== 0xd8) {
    throw new Error("Invalid JPEG header — could not strip metadata losslessly.");
  }

  const kept: Uint8Array[] = [Uint8Array.of(0xff, 0xd8)];
  const ledger = new RemovedBlockLedger();
  let keptColorProfile = false;
  let c2paRemoved = false;
  let seenEoi = false;

  let offset = 2;
  let segments = 0;

  while (offset < src.byteLength) {
    if (segments >= 16_384) {
      throw new Error("JPEG structure exceeds safe marker limits.");
    }
    segments += 1;

    if (src[offset] !== 0xff) {
      throw new Error("Malformed JPEG marker boundary — could not strip losslessly.");
    }

    const markerStart = offset;
    while (offset < src.byteLength && src[offset] === 0xff) {
      offset += 1;
    }
    if (offset >= src.byteLength) {
      throw new Error("Truncated JPEG marker — could not strip losslessly.");
    }

    const marker = src[offset]!;
    offset += 1;

    if (marker === 0x00) {
      throw new Error("Unexpected stuffed JPEG marker outside scan data.");
    }

    if (marker === 0xd9) {
      kept.push(Uint8Array.of(0xff, 0xd9));
      seenEoi = true;
      if (offset < src.byteLength) {
        ledger.add("Trailing data after EOI", src.byteLength - offset);
      }
      break;
    }

    // Standalone markers with no length field (TEM, RST0..RST7)
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      kept.push(Uint8Array.of(0xff, marker));
      continue;
    }

    if (offset + 2 > src.byteLength) {
      throw new Error("Truncated JPEG segment length — could not strip losslessly.");
    }
    const segLen = readU16BE(src, offset);
    if (segLen < 2 || offset + segLen > src.byteLength) {
      throw new Error("Truncated JPEG segment payload — could not strip losslessly.");
    }

    const segEnd = offset + segLen;
    const payload = src.subarray(offset + 2, segEnd);
    const totalSegmentBytes = segEnd - markerStart;

    if (marker === 0xda) {
      // SOS (Start of Scan): preserve header + exact entropy-coded scan data verbatim
      let pos = segEnd;
      while (pos < src.byteLength) {
        if (src[pos] !== 0xff) {
          pos += 1;
          continue;
        }
        if (pos + 1 >= src.byteLength) {
          pos = src.byteLength;
          break;
        }
        const next = src[pos + 1]!;
        if (next === 0x00 || (next >= 0xd0 && next <= 0xd7)) {
          // Byte-stuffed 0xFF or inline restart marker inside entropy stream
          pos += 2;
          continue;
        }
        if (next === 0xff) {
          // Fill bytes before a marker (or before stuffed 0x00 / RST)
          let k = pos + 1;
          while (k < src.byteLength && src[k] === 0xff) k += 1;
          if (k >= src.byteLength) {
            pos = src.byteLength;
            break;
          }
          const resolved = src[k]!;
          if (resolved === 0x00 || (resolved >= 0xd0 && resolved <= 0xd7)) {
            pos = k + 1;
            continue;
          }
          break;
        }
        // Found next real marker (EOI, next DHT/DRI/SOS in progressive JPEG, etc.)
        break;
      }

      // Copy 0xFF 0xDA + SOS header + exact entropy-coded bytes verbatim
      kept.push(Uint8Array.of(0xff, 0xda));
      kept.push(src.subarray(offset, pos));
      offset = pos;
      continue;
    }

    // Decide whether to strip or preserve this marker segment
    if (marker === 0xe1) {
      ledger.add(classifyJpegApp1(payload), totalSegmentBytes);
    } else if (marker === 0xe2) {
      const isIcc = startsWithAscii(payload, "ICC_PROFILE\0");
      if (isIcc && keepColorProfile) {
        kept.push(Uint8Array.of(0xff, marker));
        kept.push(src.subarray(offset, segEnd));
        keptColorProfile = true;
      } else {
        ledger.add(isIcc ? "ICC color profile (APP2)" : "APP2 metadata", totalSegmentBytes);
      }
    } else if (marker === 0xeb) {
      ledger.add("C2PA / JUMBF (APP11)", totalSegmentBytes);
      c2paRemoved = true;
    } else if (marker === 0xec) {
      ledger.add("APP12 metadata", totalSegmentBytes);
    } else if (marker === 0xed) {
      ledger.add("IPTC / Photoshop (APP13)", totalSegmentBytes);
    } else if (marker === 0xfe) {
      ledger.add("Comment (COM)", totalSegmentBytes);
    } else if (marker >= 0xe3 && marker <= 0xef && marker !== 0xee) {
      // Other proprietary APP3..APP10, APP15 metadata markers (keep APP0=0xE0 and APP14=0xEE Adobe transform)
      ledger.add(`APP${marker - 0xe0} metadata`, totalSegmentBytes);
    } else {
      // Keep APP0, APP14, DQT, DHT, DAC, DRI, DNL, SOF*, etc. byte-for-byte
      kept.push(Uint8Array.of(0xff, marker));
      kept.push(src.subarray(offset, segEnd));
    }

    offset = segEnd;
  }

  if (!seenEoi) {
    throw new Error("JPEG image is missing its end-of-image marker (EOI).");
  }

  return {
    bytes: concatParts(kept),
    removedBlocks: ledger.toArray(),
    keptColorProfile,
    c2paRemoved,
  };
}

function classifyPngRemovedChunk(type: string, data: Uint8Array): string {
  if (type === "eXIf") return "EXIF (eXIf)";
  if (type === "tIME") return "Timestamp (tIME)";
  if (type === "caBX") return "C2PA / JUMBF (caBX)";
  if (type === "iCCP") return "ICC color profile (iCCP)";
  if (type === "sRGB") return "Color space (sRGB)";
  if (type === "gAMA") return "Gamma (gAMA)";
  if (type === "cHRM") return "Chromaticity (cHRM)";
  if (type === "cICP" || type === "mDCV" || type === "cLLI") return `Color profile (${type})`;
  if (type === "iTXt") {
    const sep = data.indexOf(0);
    if (sep > 0 && sep <= 80 && textDecoder.decode(data.subarray(0, sep)) === "XML:com.adobe.xmp") {
      return "XMP (iTXt)";
    }
    return "PNG text (iTXt)";
  }
  if (type === "tEXt") return "PNG text (tEXt)";
  if (type === "zTXt") return "PNG compressed text (zTXt)";
  return `PNG ${type}`;
}

function stripPngLossless(src: Uint8Array, keepColorProfile: boolean): RawStripResult {
  if (src.byteLength < 8) {
    throw new Error("Invalid PNG header — could not strip metadata losslessly.");
  }
  for (let i = 0; i < 8; i += 1) {
    if (src[i] !== PNG_SIG[i]) {
      throw new Error("Invalid PNG signature — could not strip metadata losslessly.");
    }
  }

  const kept: Uint8Array[] = [PNG_SIG];
  const ledger = new RemovedBlockLedger();
  let keptColorProfile = false;
  let c2paRemoved = false;
  let seenIhdr = false;
  let seenIend = false;

  let offset = 8;
  let chunks = 0;

  while (offset < src.byteLength) {
    if (chunks >= 65_536) {
      throw new Error("PNG chunk count exceeds safe limits.");
    }
    chunks += 1;

    if (offset + 12 > src.byteLength) {
      throw new Error("Truncated PNG chunk header — could not strip losslessly.");
    }

    const length = readU32BE(src, offset);
    const totalChunkBytes = 12 + length;
    if (offset + totalChunkBytes > src.byteLength) {
      throw new Error("Truncated PNG chunk payload — could not strip losslessly.");
    }

    const type = textDecoder.decode(src.subarray(offset + 4, offset + 8));
    const chunkSlice = src.subarray(offset, offset + totalChunkBytes);
    const data = src.subarray(offset + 8, offset + 8 + length);

    const isCritical = PNG_CRITICAL_CHUNKS.has(type) || (type.charCodeAt(0) & 0x20) === 0;

    if (type === "IHDR") seenIhdr = true;

    if (isCritical || PNG_KEEP_ANCILLARY_CHUNKS.has(type)) {
      kept.push(chunkSlice);
    } else if (PNG_COLOR_CHUNKS.has(type)) {
      if (keepColorProfile) {
        kept.push(chunkSlice);
        keptColorProfile = true;
      } else {
        ledger.add(classifyPngRemovedChunk(type, data), totalChunkBytes);
      }
    } else {
      if (type === "caBX") c2paRemoved = true;
      ledger.add(classifyPngRemovedChunk(type, data), totalChunkBytes);
    }

    offset += totalChunkBytes;

    if (type === "IEND") {
      seenIend = true;
      if (offset < src.byteLength) {
        ledger.add("Trailing data after IEND", src.byteLength - offset);
      }
      break;
    }
  }

  if (!seenIhdr || !seenIend) {
    throw new Error("PNG image is missing required IHDR or IEND chunks.");
  }

  return {
    bytes: concatParts(kept),
    removedBlocks: ledger.toArray(),
    keptColorProfile,
    c2paRemoved,
  };
}

function classifyWebpRemovedChunk(type: string): string {
  if (type === "EXIF") return "EXIF (WebP)";
  if (type === "XMP ") return "XMP (WebP)";
  if (type === "C2PA") return "C2PA (WebP)";
  if (type === "JUMB" || type === "JUMD") return "C2PA / JUMBF (WebP)";
  if (type === "ICCP") return "ICC color profile (ICCP)";
  return `WebP ${type.trim()}`;
}

function stripWebpLossless(src: Uint8Array, keepColorProfile: boolean): RawStripResult {
  if (
    src.byteLength < 12 ||
    textDecoder.decode(src.subarray(0, 4)) !== "RIFF" ||
    textDecoder.decode(src.subarray(8, 12)) !== "WEBP"
  ) {
    throw new Error("Invalid WebP header — could not strip metadata losslessly.");
  }

  const declaredSize = readU32LE(src, 4);
  const riffEnd = 8 + declaredSize;
  if (declaredSize < 4 || riffEnd > src.byteLength) {
    throw new Error("Truncated WebP RIFF container — could not strip losslessly.");
  }

  const ledger = new RemovedBlockLedger();
  const keptChunks: { type: string; bytes: Uint8Array }[] = [];
  let keptColorProfile = false;
  let c2paRemoved = false;
  let hasImageBitstream = false;

  let offset = 12;
  let chunks = 0;

  while (offset < riffEnd) {
    if (chunks >= 16_384) {
      throw new Error("WebP chunk count exceeds safe limits.");
    }
    chunks += 1;

    if (offset + 8 > riffEnd) {
      throw new Error("Truncated WebP chunk header — could not strip losslessly.");
    }

    const type = textDecoder.decode(src.subarray(offset, offset + 4));
    const chunkLen = readU32LE(src, offset + 4);
    const pad = chunkLen % 2;
    const chunkDataEnd = offset + 8 + chunkLen;
    if (chunkDataEnd > riffEnd) {
      throw new Error("Truncated WebP chunk payload — could not strip losslessly.");
    }
    const nextOffset = Math.min(riffEnd, chunkDataEnd + pad);
    const removedFootprint = nextOffset - offset;

    if (WEBP_METADATA_CHUNKS.has(type)) {
      if (type === "C2PA" || type === "JUMB" || type === "JUMD") c2paRemoved = true;
      ledger.add(classifyWebpRemovedChunk(type), removedFootprint);
    } else if (type === "ICCP") {
      if (keepColorProfile) {
        const chunkCopy = new Uint8Array(8 + chunkLen + pad);
        chunkCopy.set(src.subarray(offset, chunkDataEnd), 0);
        keptChunks.push({ type, bytes: chunkCopy });
        keptColorProfile = true;
      } else {
        ledger.add(classifyWebpRemovedChunk(type), removedFootprint);
      }
    } else {
      if (type === "VP8 " || type === "VP8L") hasImageBitstream = true;
      const chunkCopy = new Uint8Array(8 + chunkLen + pad);
      chunkCopy.set(src.subarray(offset, chunkDataEnd), 0);
      keptChunks.push({ type, bytes: chunkCopy });
    }

    offset = nextOffset;
  }

  if (riffEnd < src.byteLength) {
    ledger.add("Trailing data after RIFF", src.byteLength - riffEnd);
  }

  if (!hasImageBitstream) {
    throw new Error("WebP image is missing its image bitstream (VP8/VP8L).");
  }

  // Update VP8X bitmask flags cleanly on our private copy (never mutating caller input)
  for (const chunk of keptChunks) {
    if (chunk.type === "VP8X" && chunk.bytes.byteLength >= 18) {
      let flags = chunk.bytes[8]!;
      // Clear EXIF (bit 3 = 0x08) and XMP (bit 2 = 0x04)
      flags &= ~(0x08 | 0x04);
      // Sync ICC flag (bit 5 = 0x20) with whether an ICCP chunk was retained
      if (keptColorProfile) {
        flags |= 0x20;
      } else {
        flags &= ~0x20;
      }
      chunk.bytes[8] = flags;
    }
  }

  let bodyBytes = 4; // "WEBP"
  for (const chunk of keptChunks) {
    bodyBytes += chunk.bytes.byteLength;
  }

  const out = new Uint8Array(8 + bodyBytes);
  // "RIFF"
  out[0] = 0x52;
  out[1] = 0x49;
  out[2] = 0x46;
  out[3] = 0x46;
  writeU32LE(out, 4, bodyBytes);
  // "WEBP"
  out[8] = 0x57;
  out[9] = 0x45;
  out[10] = 0x42;
  out[11] = 0x50;

  let cursor = 12;
  for (const chunk of keptChunks) {
    out.set(chunk.bytes, cursor);
    cursor += chunk.bytes.byteLength;
  }

  return {
    bytes: out,
    removedBlocks: ledger.toArray(),
    keptColorProfile,
    c2paRemoved,
  };
}

/**
 * Losslessly strips embedded metadata blocks from a JPEG, PNG, or WebP container
 * without re-encoding image pixels, then post-verifies the result using
 * `verifyScrubbedBytes`.
 */
export async function stripMetadataLossless(
  buffer: ArrayBuffer,
  mime: string,
  options: LosslessScrubOptions = {},
): Promise<LosslessScrubResult> {
  if (!buffer || buffer.byteLength === 0) {
    throw new Error("Cannot strip metadata from an empty image.");
  }

  const src = new Uint8Array(buffer);
  const detected = detectContainerMime(src);
  if (detected === "image/avif" || mime === "image/avif") {
    throw new Error(
      "Lossless binary metadata stripping is available for JPEG, PNG, and WebP. For AVIF images, use Re-encode clean copy instead.",
    );
  }

  const resolvedMime: ScrubOutputFormat | null =
    detected ?? (supportsLosslessScrub(mime) ? mime : null);
  if (!resolvedMime) {
    throw new Error(
      "Lossless binary metadata stripping supports JPEG, PNG, and WebP containers only.",
    );
  }

  const keepColorProfile = options.keepColorProfile === true;
  let stripped: RawStripResult;
  if (resolvedMime === "image/jpeg") {
    stripped = stripJpegLossless(src, keepColorProfile);
  } else if (resolvedMime === "image/png") {
    stripped = stripPngLossless(src, keepColorProfile);
  } else {
    stripped = stripWebpLossless(src, keepColorProfile);
  }

  const cleanBuffer = stripped.bytes.buffer.slice(
    stripped.bytes.byteOffset,
    stripped.bytes.byteOffset + stripped.bytes.byteLength,
  ) as ArrayBuffer;

  const verification = await verifyScrubbedBytes(cleanBuffer, {
    format: resolvedMime,
  });

  const blob = new Blob([cleanBuffer], { type: resolvedMime });

  return {
    bytes: stripped.bytes,
    blob,
    filename: buildLosslessCleanFilename(resolvedMime),
    mime: resolvedMime,
    originalBytes: src.byteLength,
    cleanBytes: stripped.bytes.byteLength,
    removedBlocks: stripped.removedBlocks,
    keptColorProfile: stripped.keptColorProfile,
    c2paRemoved: stripped.c2paRemoved,
    verification,
  };
}
