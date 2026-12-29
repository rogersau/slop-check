export type ContainerFormat = "jpeg" | "png" | "webp" | "avif" | "unknown";

export type ContainerSegmentKind =
  | "header"
  | "marker"
  | "metadata"
  | "credentials"
  | "image"
  | "trailer"
  | "unknown";

export type ContainerSegment = {
  /** 0-based byte offset from the start of the file. */
  offset: number;
  /** Uppercase hex offset label (e.g. "0x000000"). */
  offsetHex: string;
  /** Structural marker, chunk, or box identifier (e.g. "APP1", "IHDR", "VP8X", "meta"). */
  type: string;
  /** Optional subtype / classification label (e.g. "EXIF", "XMP", "ICC", "IPTC", "JUMBF/C2PA"). */
  subtype: string | null;
  /** Byte span occupied by this entry in the container (grouped entries sum all grouped spans). */
  size: number;
  /** Plain-English explanation of the entry's role in the container. */
  role: string;
  /** Coarse category used for visual grouping and prioritization. */
  kind: ContainerSegmentKind;
  /** Nesting depth (0 for top-level markers/chunks/boxes; 1+ for nested ISOBMFF boxes). */
  depth: number;
  /** Number of consecutive items grouped into this entry (e.g. grouped PNG IDAT chunks). */
  count?: number;
};

export type ContainerStructureOptions = {
  /** Maximum number of segment entries returned in `segments` (default 200, clamped 1..500). */
  maxSegments?: number;
};

export type ContainerStructureReport = {
  format: ContainerFormat;
  totalBytes: number;
  /** Byte offset where the logical image container ends, or null if not cleanly established. */
  containerEndOffset: number | null;
  segments: ContainerSegment[];
  /** True when the segment list was capped at `maxSegments` or a traversal safety cap was hit. */
  truncated: boolean;
  /** Number of extra bytes present after the logical end-of-image marker or container end. */
  trailingBytes: number;
  /** Byte offset where trailing bytes begin, or null when `trailingBytes === 0`. */
  trailingOffset: number | null;
  /** Best-effort signature classification for trailing bytes, or null when `trailingBytes === 0`. */
  trailingPreviewSignature: string | null;
  /** Non-fatal structural notes or container anomalies observed while parsing. */
  notes: string[];
};

export type PrintableStringsOptions = {
  /** Minimum printable character run length (default 6, clamped 3..64). */
  minLength?: number;
  /** Maximum number of strings returned (default 200, clamped 1..1000). */
  maxStrings?: number;
  /** Maximum total bytes scanned across the buffer (default 2 MiB, clamped 1..4 MiB). */
  maxScanBytes?: number;
  /** Maximum characters kept per extracted string item (default 240, clamped 32..1024). */
  maxStringLength?: number;
  /** Whether to also scan metadata/trailing zones for UTF-16LE/BE ASCII runs (default true). */
  includeUtf16InMetadata?: boolean;
};

export type PrintableStringEncoding = "ascii" | "utf-16le" | "utf-16be";

export type PrintableStringItem = {
  offset: number;
  offsetHex: string;
  length: number;
  text: string;
  encoding: PrintableStringEncoding;
};

export type PrintableStringsReport = {
  items: PrintableStringItem[];
  totalScannedBytes: number;
  truncated: boolean;
};

type ByteRange = {
  start: number;
  end: number;
};

const DEFAULT_MAX_SEGMENTS = 200;
const HARD_MAX_SEGMENTS = 500;
const HARD_TRAVERSAL_LIMIT = 10_000;

const DEFAULT_MIN_STRING_LENGTH = 6;
const DEFAULT_MAX_STRINGS = 200;
const DEFAULT_MAX_SCAN_BYTES = 2 * 1024 * 1024;
const HARD_MAX_SCAN_BYTES = 4 * 1024 * 1024;
const DEFAULT_MAX_STRING_LENGTH = 320;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const EXIF_HEADER = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00]; // "Exif\0\0"
const XMP_HEADER = [
  0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x73, 0x2e, 0x61, 0x64, 0x6f, 0x62, 0x65, 0x2e,
  0x63, 0x6f, 0x6d, 0x2f, 0x78, 0x61, 0x70, 0x2f, 0x31, 0x2e, 0x30, 0x2f, 0x00,
]; // "http://ns.adobe.com/xap/1.0/\0"
const EXTENDED_XMP_HEADER = [
  0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x73, 0x2e, 0x61, 0x64, 0x6f, 0x62, 0x65, 0x2e,
  0x63, 0x6f, 0x6d, 0x2f, 0x78, 0x6d, 0x70, 0x2f, 0x65, 0x78, 0x74, 0x65, 0x6e, 0x73, 0x69, 0x6f,
  0x6e, 0x2f, 0x00,
]; // "http://ns.adobe.com/xmp/extension/\0"
const ICC_PROFILE_HEADER = [0x49, 0x43, 0x43, 0x5f, 0x50, 0x52, 0x4f, 0x46, 0x49, 0x4c, 0x45, 0x00]; // "ICC_PROFILE\0"
const PHOTOSHOP_3_HEADER = [
  0x50, 0x68, 0x6f, 0x74, 0x6f, 0x73, 0x68, 0x6f, 0x70, 0x20, 0x33, 0x2e, 0x30, 0x00,
]; // "Photoshop 3.0\0"
const JFIF_HEADER = [0x4a, 0x46, 0x49, 0x46, 0x00]; // "JFIF\0"
const JFXX_HEADER = [0x4a, 0x46, 0x58, 0x58, 0x00]; // "JFXX\0"
const MPF_HEADER = [0x4d, 0x50, 0x46, 0x00]; // "MPF\0"
const ADOBE_HEADER = [0x41, 0x64, 0x6f, 0x62, 0x65]; // "Adobe"
const DUCKY_HEADER = [0x44, 0x75, 0x63, 0x6b, 0x79, 0x00]; // "Ducky\0"
const C2PA_ISOBMFF_UUID = [
  0xd8, 0xfe, 0xc3, 0xd6, 0x1b, 0x0e, 0x48, 0x3c, 0x92, 0x97, 0x58, 0x28, 0x87, 0x7e, 0xc4, 0x81,
];
const XMP_ISOBMFF_UUID = [
  0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

const KNOWN_BMFF_TOP_BOXES = new Set([
  "ftyp",
  "meta",
  "mdat",
  "moov",
  "moof",
  "free",
  "skip",
  "wide",
  "uuid",
  "jumb",
  "pdin",
  "styp",
  "sidx",
]);

export function formatOffsetHex(offset: number): string {
  const safe = Number.isFinite(offset) && offset >= 0 ? Math.floor(offset) : 0;
  return `0x${safe.toString(16).toUpperCase().padStart(6, "0")}`;
}

function clampInt(value: number | undefined, fallback: number, min: number, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, Math.floor(value)));
}

function canRead(data: Uint8Array, offset: number, size: number): boolean {
  return (
    Number.isSafeInteger(offset) && offset >= 0 && size >= 0 && offset <= data.byteLength - size
  );
}

function startsWithBytes(data: Uint8Array, prefix: readonly number[], offset = 0): boolean {
  if (!canRead(data, offset, prefix.length)) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    if (data[offset + i] !== prefix[i]) return false;
  }
  return true;
}

function readU16BE(data: Uint8Array, offset: number): number | null {
  if (!canRead(data, offset, 2)) return null;
  return (data[offset]! << 8) | data[offset + 1]!;
}

function readU32BE(data: Uint8Array, offset: number): number | null {
  if (!canRead(data, offset, 4)) return null;
  return (
    data[offset]! * 0x1000000 +
    data[offset + 1]! * 0x10000 +
    data[offset + 2]! * 0x100 +
    data[offset + 3]!
  );
}

function readU32LE(data: Uint8Array, offset: number): number | null {
  if (!canRead(data, offset, 4)) return null;
  return (
    data[offset]! +
    data[offset + 1]! * 0x100 +
    data[offset + 2]! * 0x10000 +
    data[offset + 3]! * 0x1000000
  );
}

function readU64BE(data: Uint8Array, offset: number): number | null {
  if (!canRead(data, offset, 8)) return null;
  const hi = readU32BE(data, offset);
  const lo = readU32BE(data, offset + 4);
  if (hi === null || lo === null) return null;
  const combined = hi * 0x1_0000_0000 + lo;
  return Number.isSafeInteger(combined) ? combined : null;
}

function readAscii(data: Uint8Array, offset: number, length: number): string {
  if (!canRead(data, offset, length)) return "";
  let out = "";
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(data[offset + i]!);
  }
  return out;
}

function sanitizeAsciiLabel(data: Uint8Array, offset: number, maxLen: number): string {
  const limit = Math.min(data.byteLength, offset + maxLen);
  let out = "";
  for (let i = offset; i < limit; i += 1) {
    const b = data[i]!;
    if (b === 0x00) break;
    if (b >= 0x20 && b <= 0x7e) {
      out += String.fromCharCode(b);
    }
  }
  return out.trim();
}

function isPrintableFourCC(data: Uint8Array, offset: number): boolean {
  if (!canRead(data, offset, 4)) return false;
  for (let i = 0; i < 4; i += 1) {
    const b = data[offset + i]!;
    if (b < 0x20 || b > 0x7e) return false;
  }
  return true;
}

function containsAsciiToken(data: Uint8Array, token: string, maxInspect = 96): boolean {
  const limit = Math.min(data.byteLength, maxInspect);
  if (limit < token.length) return false;
  for (let i = 0; i <= limit - token.length; i += 1) {
    let matched = true;
    for (let j = 0; j < token.length; j += 1) {
      if (data[i + j] !== token.charCodeAt(j)) {
        matched = false;
        break;
      }
    }
    if (matched) return true;
  }
  return false;
}

function formatByteCountCompact(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Classifies bytes appended after the end-of-image marker using known file magic signatures.
 */
export function identifyTrailingSignature(slice: Uint8Array): string {
  if (slice.byteLength === 0) return "Unknown binary data";

  // ZIP / DOCX / APK / JAR
  if (
    startsWithBytes(slice, [0x50, 0x4b, 0x03, 0x04]) ||
    startsWithBytes(slice, [0x50, 0x4b, 0x05, 0x06]) ||
    startsWithBytes(slice, [0x50, 0x4b, 0x07, 0x08])
  ) {
    return "ZIP archive (PK\\x03\\x04)";
  }
  // Embedded JPEG
  if (startsWithBytes(slice, [0xff, 0xd8])) {
    return "Embedded JPEG (FF D8)";
  }
  // Embedded PNG
  if (startsWithBytes(slice, PNG_SIGNATURE)) {
    return "Embedded PNG image";
  }
  // PDF document
  if (startsWithBytes(slice, [0x25, 0x50, 0x44, 0x46])) {
    return "PDF document (%PDF)";
  }
  // GIF image
  if (
    startsWithBytes(slice, [0x47, 0x49, 0x46, 0x38, 0x37, 0x61]) ||
    startsWithBytes(slice, [0x47, 0x49, 0x46, 0x38, 0x39, 0x61])
  ) {
    return "Embedded GIF image";
  }
  // WebP / RIFF
  if (
    slice.byteLength >= 12 &&
    readAscii(slice, 0, 4) === "RIFF" &&
    readAscii(slice, 8, 4) === "WEBP"
  ) {
    return "Embedded WebP image";
  }
  // MP4 / ISOBMFF (common in Android Motion Photos / Live Photos)
  if (slice.byteLength >= 12 && readAscii(slice, 4, 4) === "ftyp") {
    return "Embedded MP4/ISOBMFF video (ftyp)";
  }
  // 7-Zip
  if (startsWithBytes(slice, [0x37, 0x7a, 0xbc, 0xaf, 0x27, 0x1c])) {
    return "7-Zip archive";
  }
  // RAR
  if (startsWithBytes(slice, [0x52, 0x61, 0x72, 0x21, 0x1a, 0x07])) {
    return "RAR archive";
  }
  // GZIP
  if (startsWithBytes(slice, [0x1f, 0x8b, 0x08])) {
    return "GZIP compressed data";
  }
  // Zlib stream
  if (
    startsWithBytes(slice, [0x78, 0x01]) ||
    startsWithBytes(slice, [0x78, 0x5e]) ||
    startsWithBytes(slice, [0x78, 0x9c]) ||
    startsWithBytes(slice, [0x78, 0xda])
  ) {
    return "Zlib compressed data";
  }
  // TAR archive (ustar magic at byte 257)
  if (slice.byteLength >= 262 && readAscii(slice, 257, 5) === "ustar") {
    return "TAR archive";
  }

  // Zero-byte padding check (bounded to first 4 KiB)
  const zeroCheckLen = Math.min(slice.byteLength, 4096);
  let allZero = true;
  for (let i = 0; i < zeroCheckLen; i += 1) {
    if (slice[i] !== 0x00) {
      allZero = false;
      break;
    }
  }
  if (allZero) {
    return "Zero-byte padding (0x00)";
  }

  // Printable ASCII text check (first 64 bytes)
  const textCheckLen = Math.min(slice.byteLength, 64);
  if (textCheckLen >= 4) {
    let printable = true;
    let nonSpaceCount = 0;
    for (let i = 0; i < textCheckLen; i += 1) {
      const b = slice[i]!;
      const isOk = (b >= 0x20 && b <= 0x7e) || b === 0x09 || b === 0x0a || b === 0x0d;
      if (!isOk) {
        printable = false;
        break;
      }
      if (b > 0x20) nonSpaceCount += 1;
    }
    if (printable && nonSpaceCount >= 3) {
      const prefix = readAscii(slice, 0, textCheckLen).trimStart();
      if (prefix.startsWith("<?xml") || prefix.startsWith("<x:xmpmeta")) {
        return "Plain text / XML";
      }
      if (prefix.startsWith("{") || prefix.startsWith("[")) {
        return "Plain text / JSON-like";
      }
      return "Plain ASCII text";
    }
  }

  return "Unknown binary data";
}

function makeSegment(
  offset: number,
  type: string,
  subtype: string | null,
  size: number,
  role: string,
  kind: ContainerSegmentKind,
  depth = 0,
  count?: number,
): ContainerSegment {
  const seg: ContainerSegment = {
    offset,
    offsetHex: formatOffsetHex(offset),
    type,
    subtype,
    size,
    role,
    kind,
    depth,
  };
  if (count !== undefined) {
    seg.count = count;
  }
  return seg;
}

function pushSegment(
  segments: ContainerSegment[],
  maxSegments: number,
  segment: ContainerSegment,
  state: { truncated: boolean },
): void {
  if (segments.length < maxSegments) {
    segments.push(segment);
  } else {
    state.truncated = true;
  }
}

function addNote(notes: string[], message: string): void {
  if (!notes.includes(message)) {
    notes.push(message);
  }
}

function classifyJpegAppSegment(
  marker: number,
  payload: Uint8Array,
  c2paInstances: Set<number>,
): { type: string; subtype: string | null; role: string; kind: ContainerSegmentKind } {
  const appNum = marker - 0xe0;
  const type = `APP${appNum}`;

  if (marker === 0xe0) {
    if (startsWithBytes(payload, JFIF_HEADER)) {
      return {
        type,
        subtype: "JFIF",
        role: "JFIF application header (resolution & aspect ratio)",
        kind: "header",
      };
    }
    if (startsWithBytes(payload, JFXX_HEADER)) {
      return {
        type,
        subtype: "JFXX",
        role: "JFIF extension (embedded thumbnail)",
        kind: "metadata",
      };
    }
  } else if (marker === 0xe1) {
    if (startsWithBytes(payload, EXIF_HEADER)) {
      return {
        type,
        subtype: "EXIF",
        role: "EXIF camera & shooting metadata",
        kind: "metadata",
      };
    }
    if (startsWithBytes(payload, XMP_HEADER)) {
      return {
        type,
        subtype: "XMP",
        role: "XMP metadata packet (editing, IPTC & AI tags)",
        kind: "metadata",
      };
    }
    if (startsWithBytes(payload, EXTENDED_XMP_HEADER)) {
      return {
        type,
        subtype: "Extended XMP",
        role: "Extended XMP metadata continuation chunk",
        kind: "metadata",
      };
    }
    if (containsAsciiToken(payload, "http://ns.adobe.com/hdr-gain-map/", 48)) {
      return {
        type,
        subtype: "HDR Gain Map",
        role: "HDR gain map metadata",
        kind: "metadata",
      };
    }
  } else if (marker === 0xe2) {
    if (startsWithBytes(payload, ICC_PROFILE_HEADER)) {
      return {
        type,
        subtype: "ICC",
        role: "ICC color profile chunk",
        kind: "metadata",
      };
    }
    if (startsWithBytes(payload, MPF_HEADER)) {
      return {
        type,
        subtype: "MPF",
        role: "Multi-Picture Format index (embedded images / gain maps)",
        kind: "metadata",
      };
    }
  } else if (marker === 0xeb) {
    // JPEG XT / ISO 19566-5 JUMBF (used by C2PA Content Credentials)
    const isJpBox = payload.byteLength >= 8 && payload[0] === 0x4a && payload[1] === 0x50; // "JP"
    const enInstance = isJpBox ? readU16BE(payload, 2) : null;
    const hasJumbfToken =
      containsAsciiToken(payload, "jumb", 64) || containsAsciiToken(payload, "c2pa", 96);
    if (hasJumbfToken || (enInstance !== null && c2paInstances.has(enInstance))) {
      if (enInstance !== null) c2paInstances.add(enInstance);
      return {
        type,
        subtype: "JUMBF/C2PA",
        role: "Content Credentials / JUMBF superbox (C2PA)",
        kind: "credentials",
      };
    }
    if (isJpBox) {
      return {
        type,
        subtype: "JPEG XT",
        role: "JPEG XT box payload",
        kind: "metadata",
      };
    }
  } else if (marker === 0xec) {
    if (startsWithBytes(payload, DUCKY_HEADER)) {
      return {
        type,
        subtype: "Ducky",
        role: "Photoshop Save-for-Web quality & metadata",
        kind: "metadata",
      };
    }
  } else if (marker === 0xed) {
    if (startsWithBytes(payload, PHOTOSHOP_3_HEADER)) {
      return {
        type,
        subtype: "IPTC",
        role: "Photoshop IRB / IPTC-IIM metadata",
        kind: "metadata",
      };
    }
  } else if (marker === 0xee) {
    if (startsWithBytes(payload, ADOBE_HEADER)) {
      return {
        type,
        subtype: "Adobe",
        role: "Adobe color transform header",
        kind: "metadata",
      };
    }
  }

  return {
    type,
    subtype: null,
    role: `Application-specific metadata segment (${type})`,
    kind: "metadata",
  };
}

function classifyJpegSof(marker: number): { type: string; subtype: string; role: string } {
  const sofIndex = marker - 0xc0;
  const type = `SOF${sofIndex}`;
  switch (marker) {
    case 0xc0:
      return {
        type,
        subtype: "Baseline DCT",
        role: "Start of Frame — Baseline DCT dimensions & subsampling",
      };
    case 0xc1:
      return {
        type,
        subtype: "Extended DCT",
        role: "Start of Frame — Extended sequential DCT",
      };
    case 0xc2:
      return {
        type,
        subtype: "Progressive DCT",
        role: "Start of Frame — Progressive DCT dimensions & subsampling",
      };
    case 0xc3:
      return {
        type,
        subtype: "Lossless",
        role: "Start of Frame — Lossless sequential",
      };
    default:
      return {
        type,
        subtype: `Mode ${sofIndex}`,
        role: `Start of Frame (${type})`,
      };
  }
}

function findNextJpegMarkerAfterScan(data: Uint8Array, scanStart: number): number {
  let pos = scanStart;
  while (pos < data.byteLength) {
    if (data[pos] !== 0xff) {
      pos += 1;
      continue;
    }
    const ffStart = pos;
    while (pos < data.byteLength && data[pos] === 0xff) {
      pos += 1;
    }
    if (pos >= data.byteLength) {
      return data.byteLength;
    }
    const next = data[pos]!;
    // 0xFF 0x00 is byte-stuffed literal 0xFF; 0xFF 0xD0..0xD7 are RST0..RST7 inside entropy data.
    if (next === 0x00 || (next >= 0xd0 && next <= 0xd7)) {
      pos += 1;
      continue;
    }
    return ffStart;
  }
  return data.byteLength;
}

function inspectJpeg(data: Uint8Array, maxSegments: number): ContainerStructureReport {
  const segments: ContainerSegment[] = [];
  const notes: string[] = [];
  const state = { truncated: false };
  const c2paInstances = new Set<number>();

  pushSegment(
    segments,
    maxSegments,
    makeSegment(0, "SOI", null, 2, "Start of Image marker", "header", 0),
    state,
  );

  let offset = 2;
  let steps = 0;
  let containerEndOffset: number | null = null;

  while (offset < data.byteLength) {
    if (steps >= HARD_TRAVERSAL_LIMIT) {
      state.truncated = true;
      addNote(notes, "Stopped after maximum JPEG marker traversal cap.");
      break;
    }
    steps += 1;

    if (data[offset] !== 0xff) {
      addNote(notes, `Malformed JPEG marker byte at ${formatOffsetHex(offset)}.`);
      break;
    }

    const markerStart = offset;
    while (offset < data.byteLength && data[offset] === 0xff) {
      offset += 1;
    }
    if (offset >= data.byteLength) {
      addNote(notes, "Truncated JPEG marker at end of file.");
      break;
    }

    const marker = data[offset]!;
    offset += 1;

    if (marker === 0x00) {
      addNote(
        notes,
        `Unexpected stuffed byte (0xFF 0x00) outside scan at ${formatOffsetHex(markerStart)}.`,
      );
      break;
    }

    // Standalone markers without a length prefix
    if (marker === 0xd9) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "EOI",
          null,
          offset - markerStart,
          "End of Image marker",
          "trailer",
          0,
        ),
        state,
      );
      containerEndOffset = offset;
      break;
    }

    if (marker === 0xd8) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "SOI",
          null,
          offset - markerStart,
          "Repeated Start of Image marker",
          "marker",
          0,
        ),
        state,
      );
      continue;
    }

    if (marker === 0x01) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "TEM",
          null,
          offset - markerStart,
          "Temporary private marker",
          "marker",
          0,
        ),
        state,
      );
      continue;
    }

    if (marker >= 0xd0 && marker <= 0xd7) {
      const rstNum = marker - 0xd0;
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          `RST${rstNum}`,
          null,
          offset - markerStart,
          "Restart marker",
          "marker",
          0,
        ),
        state,
      );
      continue;
    }

    // Length-prefixed marker segment
    const segLen = readU16BE(data, offset);
    if (segLen === null || segLen < 2 || !canRead(data, offset, segLen)) {
      addNote(
        notes,
        `Truncated JPEG segment (0xFF${marker.toString(16).toUpperCase().padStart(2, "0")}) at ${formatOffsetHex(markerStart)}.`,
      );
      break;
    }

    const headerSpan = offset - markerStart + segLen;
    const payload = data.subarray(offset + 2, offset + segLen);
    const segmentEnd = offset + segLen;

    if (marker === 0xda) {
      // SOS + entropy-coded scan payload
      const scanEnd = findNextJpegMarkerAfterScan(data, segmentEnd);
      const scanPayloadLen = Math.max(0, scanEnd - segmentEnd);
      const totalSpan = scanEnd - markerStart;
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "SOS",
          `${formatByteCountCompact(scanPayloadLen)} scan payload`,
          totalSpan,
          `Start of Scan (${headerSpan} B header + ${scanPayloadLen.toLocaleString()} B compressed scan data)`,
          "image",
          0,
        ),
        state,
      );
      offset = scanEnd;
      continue;
    }

    if (marker >= 0xe0 && marker <= 0xef) {
      const app = classifyJpegAppSegment(marker, payload, c2paInstances);
      pushSegment(
        segments,
        maxSegments,
        makeSegment(markerStart, app.type, app.subtype, headerSpan, app.role, app.kind, 0),
        state,
      );
    } else if (marker === 0xdb) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "DQT",
          null,
          headerSpan,
          "Quantization table(s) (compression matrix)",
          "image",
          0,
        ),
        state,
      );
    } else if (marker === 0xc4) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(markerStart, "DHT", null, headerSpan, "Huffman coding table(s)", "image", 0),
        state,
      );
    } else if (marker === 0xcc) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "DAC",
          null,
          headerSpan,
          "Arithmetic coding conditioning",
          "image",
          0,
        ),
        state,
      );
    } else if (marker === 0xdd) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(markerStart, "DRI", null, headerSpan, "Define Restart Interval", "image", 0),
        state,
      );
    } else if (marker === 0xfe) {
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          "COM",
          "Comment",
          headerSpan,
          "Embedded JPEG comment segment",
          "metadata",
          0,
        ),
        state,
      );
    } else if (
      marker >= 0xc0 &&
      marker <= 0xcf &&
      marker !== 0xc4 &&
      marker !== 0xc8 &&
      marker !== 0xcc
    ) {
      const sof = classifyJpegSof(marker);
      pushSegment(
        segments,
        maxSegments,
        makeSegment(markerStart, sof.type, sof.subtype, headerSpan, sof.role, "image", 0),
        state,
      );
    } else {
      const hex = marker.toString(16).toUpperCase().padStart(2, "0");
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          markerStart,
          `0xFF${hex}`,
          null,
          headerSpan,
          "JPEG marker segment",
          "marker",
          0,
        ),
        state,
      );
    }

    offset = segmentEnd;
  }

  if (containerEndOffset === null) {
    addNote(notes, "End-of-Image (EOI) marker not found.");
  }

  const trailingBytes =
    containerEndOffset !== null && containerEndOffset < data.byteLength
      ? data.byteLength - containerEndOffset
      : 0;
  const trailingOffset = trailingBytes > 0 ? containerEndOffset : null;
  const trailingPreviewSignature =
    trailingOffset !== null ? identifyTrailingSignature(data.subarray(trailingOffset)) : null;

  return {
    format: "jpeg",
    totalBytes: data.byteLength,
    containerEndOffset,
    segments,
    truncated: state.truncated,
    trailingBytes,
    trailingOffset,
    trailingPreviewSignature,
    notes,
  };
}

function classifyPngChunk(
  type: string,
  payload: Uint8Array,
): { subtype: string | null; role: string; kind: ContainerSegmentKind } {
  switch (type) {
    case "IHDR": {
      let subtype: string | null = null;
      if (payload.byteLength >= 8) {
        const w = readU32BE(payload, 0);
        const h = readU32BE(payload, 4);
        if (w !== null && h !== null && w > 0 && h > 0) {
          subtype = `${w}×${h}`;
        }
      }
      return {
        subtype,
        role: "Image header (dimensions, bit depth & color type)",
        kind: "header",
      };
    }
    case "PLTE":
      return { subtype: null, role: "Indexed color palette", kind: "image" };
    case "IEND":
      return { subtype: null, role: "End of PNG image stream", kind: "trailer" };
    case "tEXt": {
      const keyword = sanitizeAsciiLabel(payload, 0, 40) || null;
      return {
        subtype: keyword,
        role: "Uncompressed text metadata chunk",
        kind: "metadata",
      };
    }
    case "zTXt": {
      const keyword = sanitizeAsciiLabel(payload, 0, 40) || null;
      return {
        subtype: keyword,
        role: "Compressed text metadata chunk (zlib)",
        kind: "metadata",
      };
    }
    case "iTXt": {
      const keyword = sanitizeAsciiLabel(payload, 0, 40) || null;
      if (keyword === "XML:com.adobe.xmp") {
        return {
          subtype: "XMP",
          role: "XMP metadata packet (international text)",
          kind: "metadata",
        };
      }
      return {
        subtype: keyword,
        role: "International text metadata chunk (UTF-8)",
        kind: "metadata",
      };
    }
    case "eXIf":
      return { subtype: "EXIF", role: "EXIF camera & shooting metadata", kind: "metadata" };
    case "caBX":
      return {
        subtype: "JUMBF/C2PA",
        role: "Content Credentials / JUMBF box (C2PA)",
        kind: "credentials",
      };
    case "iCCP":
      return { subtype: "ICC", role: "Embedded ICC color profile", kind: "metadata" };
    case "sRGB":
      return { subtype: null, role: "Standard sRGB rendering intent", kind: "metadata" };
    case "gAMA":
      return { subtype: null, role: "Image gamma curve", kind: "metadata" };
    case "cHRM":
      return { subtype: null, role: "Primary chromaticities & white point", kind: "metadata" };
    case "cICP":
      return {
        subtype: null,
        role: "Coding-independent color code points (HDR)",
        kind: "metadata",
      };
    case "pHYs":
      return { subtype: null, role: "Physical pixel dimensions (DPI)", kind: "metadata" };
    case "tIME":
      return { subtype: null, role: "Last-modification timestamp", kind: "metadata" };
    case "tRNS":
      return { subtype: null, role: "Transparency data", kind: "image" };
    case "bKGD":
      return { subtype: null, role: "Default background color", kind: "image" };
    case "sBIT":
      return { subtype: null, role: "Significant bits per channel", kind: "image" };
    case "acTL":
      return { subtype: "APNG", role: "APNG animation control", kind: "image" };
    case "fcTL":
      return { subtype: "APNG", role: "APNG animation frame header", kind: "image" };
    case "fdAT":
      return { subtype: "APNG", role: "APNG animation frame data", kind: "image" };
    default: {
      const isAncillary = type.length === 4 && type.charCodeAt(0) >= 97;
      const isPrivate = type.length === 4 && type.charCodeAt(1) >= 97;
      if (isAncillary && isPrivate) {
        return { subtype: "Private", role: "Ancillary private PNG chunk", kind: "unknown" };
      }
      return {
        subtype: null,
        role: isAncillary ? "Ancillary PNG chunk" : "Critical PNG chunk",
        kind: "unknown",
      };
    }
  }
}

function inspectPng(data: Uint8Array, maxSegments: number): ContainerStructureReport {
  const segments: ContainerSegment[] = [];
  const notes: string[] = [];
  const state = { truncated: false };

  pushSegment(
    segments,
    maxSegments,
    makeSegment(0, "PNG", "Signature", 8, "PNG 8-byte file signature", "header", 0),
    state,
  );

  let offset = 8;
  let chunksVisited = 0;
  let containerEndOffset: number | null = null;
  let idatGroup: { offset: number; totalSize: number; payloadBytes: number; count: number } | null =
    null;

  const flushIdatGroup = (): void => {
    if (!idatGroup) return;
    const { offset: groupOffset, totalSize, count } = idatGroup;
    pushSegment(
      segments,
      maxSegments,
      makeSegment(
        groupOffset,
        "IDAT",
        count > 1 ? `×${count} chunks` : null,
        totalSize,
        count > 1
          ? `Compressed image pixel data (${count} consecutive IDAT chunks)`
          : "Compressed image pixel data",
        "image",
        0,
        count,
      ),
      state,
    );
    idatGroup = null;
  };

  while (offset < data.byteLength) {
    if (chunksVisited >= HARD_TRAVERSAL_LIMIT) {
      flushIdatGroup();
      state.truncated = true;
      addNote(notes, "Stopped after maximum PNG chunk traversal cap.");
      break;
    }
    chunksVisited += 1;

    if (!canRead(data, offset, 12)) {
      flushIdatGroup();
      addNote(notes, `Truncated PNG chunk header at ${formatOffsetHex(offset)}.`);
      break;
    }

    const length = readU32BE(data, offset);
    if (length === null || !canRead(data, offset, 12 + length)) {
      flushIdatGroup();
      addNote(notes, `Truncated PNG chunk payload at ${formatOffsetHex(offset)}.`);
      break;
    }

    const rawType = readAscii(data, offset + 4, 4);
    const chunkType = isPrintableFourCC(data, offset + 4) ? rawType : "????";
    const totalChunkSize = 12 + length;

    if (chunkType === "IDAT") {
      if (idatGroup === null) {
        idatGroup = {
          offset,
          totalSize: totalChunkSize,
          payloadBytes: length,
          count: 1,
        };
      } else {
        idatGroup.totalSize += totalChunkSize;
        idatGroup.payloadBytes += length;
        idatGroup.count += 1;
      }
      offset += totalChunkSize;
      continue;
    }

    flushIdatGroup();

    const payload = data.subarray(offset + 8, offset + 8 + length);
    const info = classifyPngChunk(chunkType, payload);
    pushSegment(
      segments,
      maxSegments,
      makeSegment(offset, chunkType, info.subtype, totalChunkSize, info.role, info.kind, 0),
      state,
    );

    offset += totalChunkSize;

    if (chunkType === "IEND") {
      containerEndOffset = offset;
      break;
    }
  }

  flushIdatGroup();

  if (containerEndOffset === null) {
    addNote(notes, "End-of-Image (IEND) chunk not found.");
  }

  const trailingBytes =
    containerEndOffset !== null && containerEndOffset < data.byteLength
      ? data.byteLength - containerEndOffset
      : 0;
  const trailingOffset = trailingBytes > 0 ? containerEndOffset : null;
  const trailingPreviewSignature =
    trailingOffset !== null ? identifyTrailingSignature(data.subarray(trailingOffset)) : null;

  return {
    format: "png",
    totalBytes: data.byteLength,
    containerEndOffset,
    segments,
    truncated: state.truncated,
    trailingBytes,
    trailingOffset,
    trailingPreviewSignature,
    notes,
  };
}

function classifyWebpChunk(type: string): {
  subtype: string | null;
  role: string;
  kind: ContainerSegmentKind;
} {
  switch (type) {
    case "VP8X":
      return {
        subtype: "Extended",
        role: "Extended WebP feature flags & canvas dimensions",
        kind: "header",
      };
    case "VP8 ":
      return { subtype: "Lossy", role: "Lossy VP8 compressed image bitstream", kind: "image" };
    case "VP8L":
      return {
        subtype: "Lossless",
        role: "Lossless VP8L compressed image bitstream",
        kind: "image",
      };
    case "ALPH":
      return { subtype: null, role: "Alpha transparency channel", kind: "image" };
    case "ICCP":
      return { subtype: "ICC", role: "Embedded ICC color profile", kind: "metadata" };
    case "EXIF":
      return { subtype: "EXIF", role: "EXIF camera & shooting metadata", kind: "metadata" };
    case "XMP ":
      return { subtype: "XMP", role: "XMP metadata packet", kind: "metadata" };
    case "C2PA":
      return {
        subtype: "JUMBF/C2PA",
        role: "Content Credentials chunk (C2PA)",
        kind: "credentials",
      };
    case "ANIM":
      return { subtype: "Animation", role: "WebP animation global parameters", kind: "image" };
    case "ANMF":
      return { subtype: "Animation", role: "WebP animation frame payload", kind: "image" };
    default:
      return { subtype: null, role: "Additional RIFF/WebP chunk", kind: "unknown" };
  }
}

function inspectWebp(data: Uint8Array, maxSegments: number): ContainerStructureReport {
  const segments: ContainerSegment[] = [];
  const notes: string[] = [];
  const state = { truncated: false };

  const riffSize = readU32LE(data, 4);
  pushSegment(
    segments,
    maxSegments,
    makeSegment(0, "RIFF", "WEBP", 12, "RIFF/WebP container header", "header", 0),
    state,
  );

  let containerEndOffset: number | null = null;
  let parseLimit = data.byteLength;

  if (riffSize === null || riffSize < 4) {
    addNote(notes, "Invalid WebP RIFF container size.");
  } else if (8 + riffSize > data.byteLength) {
    addNote(notes, "Declared WebP RIFF size exceeds actual file length.");
  } else {
    containerEndOffset = 8 + riffSize;
    parseLimit = containerEndOffset;
  }

  let offset = 12;
  let chunksVisited = 0;

  while (offset < parseLimit) {
    if (chunksVisited >= HARD_TRAVERSAL_LIMIT) {
      state.truncated = true;
      addNote(notes, "Stopped after maximum WebP chunk traversal cap.");
      break;
    }
    chunksVisited += 1;

    if (offset + 8 > parseLimit) {
      addNote(notes, `Truncated WebP chunk header at ${formatOffsetHex(offset)}.`);
      break;
    }

    const rawType = readAscii(data, offset, 4);
    const chunkType = isPrintableFourCC(data, offset) ? rawType : "????";
    const chunkSize = readU32LE(data, offset + 4);
    if (chunkSize === null || chunkSize > parseLimit - offset - 8) {
      addNote(notes, `Truncated WebP chunk (${chunkType.trim()}) at ${formatOffsetHex(offset)}.`);
      break;
    }

    const pad = chunkSize % 2;
    const rawSpan = 8 + chunkSize;
    const nextOffset =
      offset + rawSpan + pad <= parseLimit ? offset + rawSpan + pad : offset + rawSpan;
    const span = nextOffset - offset;
    const info = classifyWebpChunk(chunkType);

    pushSegment(
      segments,
      maxSegments,
      makeSegment(
        offset,
        chunkType.trim() || chunkType,
        info.subtype,
        span,
        info.role,
        info.kind,
        0,
      ),
      state,
    );

    offset = nextOffset;
  }

  const trailingBytes =
    containerEndOffset !== null && containerEndOffset < data.byteLength
      ? data.byteLength - containerEndOffset
      : 0;
  const trailingOffset = trailingBytes > 0 ? containerEndOffset : null;
  const trailingPreviewSignature =
    trailingOffset !== null ? identifyTrailingSignature(data.subarray(trailingOffset)) : null;

  return {
    format: "webp",
    totalBytes: data.byteLength,
    containerEndOffset,
    segments,
    truncated: state.truncated,
    trailingBytes,
    trailingOffset,
    trailingPreviewSignature,
    notes,
  };
}

type BmffBox = {
  offset: number;
  type: string;
  dataStart: number;
  end: number;
  extendedToEnd: boolean;
};

function readBmffBox(data: Uint8Array, offset: number, limit: number): BmffBox | null {
  if (offset < 0 || limit > data.byteLength || offset + 8 > limit) return null;
  if (!isPrintableFourCC(data, offset + 4)) return null;
  const size32 = readU32BE(data, offset);
  if (size32 === null) return null;
  const type = readAscii(data, offset + 4, 4);

  if (size32 === 0) {
    return { offset, type, dataStart: offset + 8, end: limit, extendedToEnd: true };
  }
  if (size32 === 1) {
    if (offset + 16 > limit) return null;
    const size64 = readU64BE(data, offset + 8);
    if (size64 === null || size64 < 16 || offset + size64 > limit) return null;
    return { offset, type, dataStart: offset + 16, end: offset + size64, extendedToEnd: false };
  }
  if (size32 < 8 || offset + size32 > limit) return null;
  return { offset, type, dataStart: offset + 8, end: offset + size32, extendedToEnd: false };
}

function isAvifContainer(data: Uint8Array): boolean {
  if (data.byteLength < 16 || readAscii(data, 4, 4) !== "ftyp") return false;
  const ftyp = readBmffBox(data, 0, data.byteLength);
  if (!ftyp || ftyp.end - ftyp.dataStart < 8) return false;
  const major = readAscii(data, ftyp.dataStart, 4);
  if (major === "avif" || major === "avis") return true;
  for (let cursor = ftyp.dataStart + 8; cursor + 4 <= ftyp.end; cursor += 4) {
    const brand = readAscii(data, cursor, 4);
    if (brand === "avif" || brand === "avis") return true;
  }
  return false;
}

function classifyBmffBox(
  data: Uint8Array,
  box: BmffBox,
): { subtype: string | null; role: string; kind: ContainerSegmentKind } {
  const payload = data.subarray(box.dataStart, box.end);
  switch (box.type) {
    case "ftyp": {
      const major = payload.byteLength >= 4 ? sanitizeAsciiLabel(payload, 0, 4) : null;
      return {
        subtype: major || "avif",
        role: "File type & compatible ISOBMFF brands",
        kind: "header",
      };
    }
    case "meta":
      return {
        subtype: null,
        role: "Metadata & item directory container",
        kind: "metadata",
      };
    case "hdlr":
      return { subtype: null, role: "Metadata handler declaration", kind: "header" };
    case "pitm":
      return { subtype: null, role: "Primary image item ID", kind: "header" };
    case "iloc":
      return { subtype: null, role: "Item byte location index", kind: "header" };
    case "iinf":
      return {
        subtype: null,
        role: "Item info directory (AV1, EXIF & XMP items)",
        kind: "metadata",
      };
    case "iref":
      return { subtype: null, role: "Item relationship references", kind: "metadata" };
    case "idat":
      return { subtype: null, role: "Inline item data", kind: "metadata" };
    case "iprp":
      return { subtype: null, role: "Item properties container", kind: "header" };
    case "ipco":
      return { subtype: null, role: "Item property definitions", kind: "header" };
    case "ipma":
      return { subtype: null, role: "Item-to-property associations", kind: "header" };
    case "ispe": {
      let subtype: string | null = null;
      if (payload.byteLength >= 12) {
        const w = readU32BE(payload, 4);
        const h = readU32BE(payload, 8);
        if (w !== null && h !== null && w > 0 && h > 0) {
          subtype = `${w}×${h}`;
        }
      }
      return { subtype, role: "Image spatial extents (dimensions)", kind: "header" };
    }
    case "av1C":
      return { subtype: "AV1", role: "AV1 codec configuration record", kind: "image" };
    case "colr":
      return { subtype: "Color", role: "Color space / ICC profile information", kind: "metadata" };
    case "pixi":
      return { subtype: null, role: "Pixel bit-depth information", kind: "header" };
    case "irot":
      return { subtype: null, role: "Image rotation transform", kind: "header" };
    case "imir":
      return { subtype: null, role: "Image mirror transform", kind: "header" };
    case "clap":
      return { subtype: null, role: "Clean aperture crop transform", kind: "header" };
    case "mdat":
      return { subtype: "AV1", role: "Compressed AV1 media data payload", kind: "image" };
    case "moov":
      return { subtype: "Sequence", role: "Movie / animation container", kind: "image" };
    case "free":
    case "skip":
      return { subtype: null, role: "Free / padding box", kind: "unknown" };
    case "jumb":
      return {
        subtype: "JUMBF/C2PA",
        role: "Content Credentials / JUMBF superbox (C2PA)",
        kind: "credentials",
      };
    case "uuid": {
      if (startsWithBytes(payload, C2PA_ISOBMFF_UUID)) {
        return {
          subtype: "JUMBF/C2PA",
          role: "Content Credentials UUID box (C2PA)",
          kind: "credentials",
        };
      }
      if (startsWithBytes(payload, XMP_ISOBMFF_UUID)) {
        return {
          subtype: "XMP",
          role: "XMP metadata UUID box",
          kind: "metadata",
        };
      }
      return { subtype: "UUID", role: "Vendor-specific extended UUID box", kind: "metadata" };
    }
    default:
      return { subtype: null, role: "ISOBMFF container box", kind: "unknown" };
  }
}

function inspectAvif(data: Uint8Array, maxSegments: number): ContainerStructureReport {
  const segments: ContainerSegment[] = [];
  const notes: string[] = [];
  const state = { truncated: false };
  let boxesVisited = 0;

  const walkNested = (start: number, end: number, depth: number): void => {
    if (depth > 3) return;
    let cursor = start;
    while (cursor < end) {
      if (boxesVisited >= HARD_TRAVERSAL_LIMIT) {
        state.truncated = true;
        addNote(notes, "Stopped after maximum AVIF box traversal cap.");
        return;
      }
      const box = readBmffBox(data, cursor, end);
      if (!box) {
        addNote(notes, `Truncated nested AVIF box inside container at ${formatOffsetHex(cursor)}.`);
        return;
      }
      boxesVisited += 1;

      const info = classifyBmffBox(data, box);
      pushSegment(
        segments,
        maxSegments,
        makeSegment(
          box.offset,
          box.type,
          info.subtype,
          box.end - box.offset,
          info.role,
          info.kind,
          depth,
        ),
        state,
      );

      if (box.type === "meta" && box.dataStart + 4 <= box.end) {
        walkNested(box.dataStart + 4, box.end, depth + 1);
      } else if (box.type === "iprp" || box.type === "ipco") {
        walkNested(box.dataStart, box.end, depth + 1);
      }

      cursor = box.end;
    }
  };

  let cursor = 0;
  let sawCoreStructure = false;
  let containerEndOffset: number | null = null;
  let truncatedKnownBox = false;

  while (cursor < data.byteLength) {
    if (boxesVisited >= HARD_TRAVERSAL_LIMIT) {
      state.truncated = true;
      addNote(notes, "Stopped after maximum AVIF box traversal cap.");
      break;
    }

    const box = readBmffBox(data, cursor, data.byteLength);
    if (!box) {
      // Distinguish a truncated known ISOBMFF box from appended non-ISOBMFF trailing bytes.
      const maybeKnownType =
        canRead(data, cursor, 8) && KNOWN_BMFF_TOP_BOXES.has(readAscii(data, cursor + 4, 4));
      const maybeSize = readU32BE(data, cursor);
      const looksLikeTruncatedKnownBox =
        maybeKnownType &&
        maybeSize !== null &&
        maybeSize >= 8 &&
        cursor + maybeSize > data.byteLength;

      if (sawCoreStructure && !looksLikeTruncatedKnownBox) {
        containerEndOffset = cursor;
      } else {
        truncatedKnownBox = true;
        addNote(notes, `Truncated AVIF box at ${formatOffsetHex(cursor)}.`);
      }
      break;
    }

    boxesVisited += 1;
    if (box.type === "meta" || box.type === "mdat") {
      sawCoreStructure = true;
    }

    const info = classifyBmffBox(data, box);
    pushSegment(
      segments,
      maxSegments,
      makeSegment(
        box.offset,
        box.type,
        info.subtype,
        box.end - box.offset,
        info.role,
        info.kind,
        0,
      ),
      state,
    );

    if (box.type === "meta" && box.dataStart + 4 <= box.end) {
      walkNested(box.dataStart + 4, box.end, 1);
    }

    cursor = box.end;
  }

  if (cursor === data.byteLength && !truncatedKnownBox) {
    containerEndOffset = data.byteLength;
  }

  const trailingBytes =
    containerEndOffset !== null && containerEndOffset < data.byteLength
      ? data.byteLength - containerEndOffset
      : 0;
  const trailingOffset = trailingBytes > 0 ? containerEndOffset : null;
  const trailingPreviewSignature =
    trailingOffset !== null ? identifyTrailingSignature(data.subarray(trailingOffset)) : null;

  return {
    format: "avif",
    totalBytes: data.byteLength,
    containerEndOffset,
    segments,
    truncated: state.truncated,
    trailingBytes,
    trailingOffset,
    trailingPreviewSignature,
    notes,
  };
}

/**
 * Pure, strictly bounded structural container parser for JPEG, PNG, WebP, and AVIF files.
 * Never mutates the input ArrayBuffer and never throws on malformed or truncated inputs.
 */
export function inspectContainerStructure(
  buffer: ArrayBuffer,
  options?: ContainerStructureOptions,
): ContainerStructureReport {
  const maxSegments = clampInt(options?.maxSegments, DEFAULT_MAX_SEGMENTS, 1, HARD_MAX_SEGMENTS);
  const data = new Uint8Array(buffer);

  if (data.byteLength === 0) {
    return {
      format: "unknown",
      totalBytes: 0,
      containerEndOffset: null,
      segments: [],
      truncated: false,
      trailingBytes: 0,
      trailingOffset: null,
      trailingPreviewSignature: null,
      notes: ["File is empty."],
    };
  }

  if (data.byteLength >= 2 && data[0] === 0xff && data[1] === 0xd8) {
    return inspectJpeg(data, maxSegments);
  }
  if (startsWithBytes(data, PNG_SIGNATURE)) {
    return inspectPng(data, maxSegments);
  }
  if (
    data.byteLength >= 12 &&
    readAscii(data, 0, 4) === "RIFF" &&
    readAscii(data, 8, 4) === "WEBP"
  ) {
    return inspectWebp(data, maxSegments);
  }
  if (isAvifContainer(data)) {
    return inspectAvif(data, maxSegments);
  }

  return {
    format: "unknown",
    totalBytes: data.byteLength,
    containerEndOffset: null,
    segments: [],
    truncated: false,
    trailingBytes: 0,
    trailingOffset: null,
    trailingPreviewSignature: null,
    notes: ["Unrecognized image container format (expected JPEG, PNG, WebP, or AVIF)."],
  };
}

function mergeRanges(ranges: ByteRange[]): ByteRange[] {
  if (ranges.length <= 1) return ranges;
  const sorted = [...ranges].sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: ByteRange[] = [];
  for (const r of sorted) {
    if (r.end <= r.start) continue;
    const prev = merged[merged.length - 1];
    if (!prev || r.start > prev.end) {
      merged.push({ start: r.start, end: r.end });
    } else if (r.end > prev.end) {
      prev.end = r.end;
    }
  }
  return merged;
}

function subtractRanges(totalLength: number, exclude: ByteRange[]): ByteRange[] {
  const merged = mergeRanges(exclude);
  const out: ByteRange[] = [];
  let cursor = 0;
  for (const r of merged) {
    if (r.start > cursor) {
      out.push({ start: cursor, end: Math.min(r.start, totalLength) });
    }
    cursor = Math.max(cursor, r.end);
  }
  if (cursor < totalLength) {
    out.push({ start: cursor, end: totalLength });
  }
  return out;
}

function partitionStringScanZones(buffer: ArrayBuffer): {
  priorityZones: ByteRange[];
  secondaryZones: ByteRange[];
} {
  const total = buffer.byteLength;
  if (total === 0) {
    return { priorityZones: [], secondaryZones: [] };
  }

  const structure = inspectContainerStructure(buffer, { maxSegments: HARD_MAX_SEGMENTS });
  if (structure.format === "unknown" || structure.segments.length === 0) {
    return {
      priorityZones: [{ start: 0, end: total }],
      secondaryZones: [],
    };
  }

  const priorityRaw: ByteRange[] = [];
  for (const seg of structure.segments) {
    // Only top-level non-image segments (metadata, credentials, comments, headers, unknown chunks)
    // go into priorityZones so nested AVIF boxes do not double-count parent ranges.
    if (seg.depth !== 0) continue;
    if (seg.kind === "image") continue;
    const start = Math.max(0, Math.min(total, seg.offset));
    const end = Math.max(start, Math.min(total, seg.offset + seg.size));
    if (end > start) {
      priorityRaw.push({ start, end });
    }
  }

  // Always prioritize trailing bytes appended after end-of-image!
  if (structure.trailingOffset !== null && structure.trailingBytes > 0) {
    priorityRaw.push({
      start: structure.trailingOffset,
      end: Math.min(total, structure.trailingOffset + structure.trailingBytes),
    });
  }

  const priorityZones = mergeRanges(priorityRaw);
  const secondaryZones = subtractRanges(total, priorityZones);
  return { priorityZones, secondaryZones };
}

function isPrintableAsciiByte(b: number): boolean {
  return b >= 0x20 && b <= 0x7e;
}

function trimPrintableAsciiRun(
  data: Uint8Array,
  runStart: number,
  runEnd: number,
): { start: number; end: number } | null {
  let start = runStart;
  let end = runEnd;
  while (start < end && data[start] === 0x20) start += 1;
  while (end > start && data[end - 1] === 0x20) end -= 1;
  return end > start ? { start, end } : null;
}

function scanAsciiInRange(
  data: Uint8Array,
  start: number,
  end: number,
  minLength: number,
  maxStringLength: number,
  remainingSlots: number,
): { items: PrintableStringItem[]; hitCap: boolean } {
  const items: PrintableStringItem[] = [];
  let hitCap = false;
  let pos = start;

  while (pos < end) {
    if (!isPrintableAsciiByte(data[pos]!)) {
      pos += 1;
      continue;
    }

    const runStart = pos;
    while (pos < end && isPrintableAsciiByte(data[pos]!)) {
      pos += 1;
    }

    const trimmed = trimPrintableAsciiRun(data, runStart, pos);
    if (!trimmed) continue;

    const fullLen = trimmed.end - trimmed.start;
    if (fullLen < minLength) continue;

    if (items.length >= remainingSlots) {
      hitCap = true;
      break;
    }

    const cappedLen = Math.min(fullLen, maxStringLength);
    const text = readAscii(data, trimmed.start, cappedLen);
    items.push({
      offset: trimmed.start,
      offsetHex: formatOffsetHex(trimmed.start),
      length: text.length,
      text,
      encoding: "ascii",
    });
  }

  return { items, hitCap };
}

type Utf16Candidate = {
  startByte: number;
  endByte: number;
  text: string;
  encoding: "utf-16le" | "utf-16be";
};

function scanUtf16CandidatesInRange(
  data: Uint8Array,
  start: number,
  end: number,
  encoding: "utf-16le" | "utf-16be",
  minLength: number,
  maxStringLength: number,
): Utf16Candidate[] {
  const candidates: Utf16Candidate[] = [];
  const isLe = encoding === "utf-16le";

  for (let parity = 0; parity <= 1; parity += 1) {
    let pos = start + parity;
    while (pos + 1 < end) {
      const charByte = isLe ? data[pos]! : data[pos + 1]!;
      const zeroByte = isLe ? data[pos + 1]! : data[pos]!;
      if (zeroByte !== 0x00 || !isPrintableAsciiByte(charByte)) {
        pos += 2;
        continue;
      }

      const runStart = pos;
      let chars = "";
      let totalChars = 0;
      while (pos + 1 < end) {
        const c = isLe ? data[pos]! : data[pos + 1]!;
        const z = isLe ? data[pos + 1]! : data[pos]!;
        if (z !== 0x00 || !isPrintableAsciiByte(c)) break;
        if (chars.length < maxStringLength) {
          chars += String.fromCharCode(c);
        }
        totalChars += 1;
        pos += 2;
      }

      const runEnd = pos;
      // Trim leading/trailing spaces while adjusting byte offset accurately.
      let leadSpaces = 0;
      while (leadSpaces < chars.length && chars[leadSpaces] === " ") {
        leadSpaces += 1;
      }
      let trimmed = chars.slice(leadSpaces);
      if (totalChars <= maxStringLength) {
        trimmed = trimmed.trimEnd();
      }
      if (trimmed.length < minLength) continue;

      const trimmedStart = runStart + leadSpaces * 2;
      candidates.push({
        startByte: trimmedStart,
        endByte: runEnd,
        text: trimmed,
        encoding,
      });
    }
  }

  return candidates;
}

function scoreUtf16Candidate(data: Uint8Array, cand: Utf16Candidate): number {
  let score = 0;
  if (cand.encoding === "utf-16le") {
    // Explicit UTF-16LE BOM (FF FE) immediately preceding the run
    if (
      cand.startByte >= 2 &&
      data[cand.startByte - 2] === 0xff &&
      data[cand.startByte - 1] === 0xfe
    ) {
      score += 100;
    }
    // Non-zero byte (or EOF) immediately after the final 0x00 high byte strongly implies LE
    if (cand.endByte >= data.byteLength || data[cand.endByte] !== 0x00) {
      score += 20;
    }
    // Preceded by a non-zero byte (or start of buffer) means this starts cleanly on a char byte
    if (cand.startByte === 0 || data[cand.startByte - 1] !== 0x00) {
      score += 10;
    }
  } else {
    // Explicit UTF-16BE BOM (FE FF) immediately preceding the run
    if (
      cand.startByte >= 2 &&
      data[cand.startByte - 2] === 0xfe &&
      data[cand.startByte - 1] === 0xff
    ) {
      score += 100;
    }
    // Non-zero byte (or start of buffer) immediately before the initial 0x00 high byte strongly implies BE
    if (cand.startByte === 0 || data[cand.startByte - 1] !== 0x00) {
      score += 20;
    }
    // Followed by a non-zero byte (or EOF) means this ends cleanly on a char byte
    if (cand.endByte >= data.byteLength || data[cand.endByte] !== 0x00) {
      score += 10;
    }
  }
  // 2-byte aligned offset is standard in TIFF/EXIF/ICC/ISOBMFF containers
  if (cand.startByte % 2 === 0) {
    score += 2;
  }
  return score;
}

function scanUtf16InRange(
  data: Uint8Array,
  start: number,
  end: number,
  minLength: number,
  maxStringLength: number,
  remainingSlots: number,
): { items: PrintableStringItem[]; hitCap: boolean } {
  const all = [
    ...scanUtf16CandidatesInRange(data, start, end, "utf-16le", minLength, maxStringLength),
    ...scanUtf16CandidatesInRange(data, start, end, "utf-16be", minLength, maxStringLength),
  ];

  // Prefer longer runs first, then BOM/boundary alignment cues, then UTF-16LE, then offset.
  all.sort(
    (a, b) =>
      b.text.length - a.text.length ||
      scoreUtf16Candidate(data, b) - scoreUtf16Candidate(data, a) ||
      (a.encoding === b.encoding ? 0 : a.encoding === "utf-16le" ? -1 : 1) ||
      a.startByte - b.startByte,
  );

  const accepted: Utf16Candidate[] = [];
  for (const cand of all) {
    const overlaps = accepted.some(
      (prev) => cand.startByte < prev.endByte && cand.endByte > prev.startByte,
    );
    if (!overlaps) {
      accepted.push(cand);
    }
  }

  accepted.sort((a, b) => a.startByte - b.startByte);

  const hitCap = accepted.length > remainingSlots;
  const sliced = accepted.slice(0, remainingSlots);
  const items: PrintableStringItem[] = sliced.map((c) => ({
    offset: c.startByte,
    offsetHex: formatOffsetHex(c.startByte),
    length: c.text.length,
    text: c.text,
    encoding: c.encoding,
  }));

  return { items, hitCap };
}

/**
 * Pure, opt-in, strictly bounded printable string extractor.
 * Scans metadata and trailing-byte zones before compressed pixel payloads so hidden text
 * is not crowded out by random entropy runs, strips all control characters, and optionally
 * extracts UTF-16LE/BE runs in metadata zones. Never mutates input bytes.
 */
export function extractPrintableStrings(
  buffer: ArrayBuffer,
  options?: PrintableStringsOptions,
): PrintableStringsReport {
  const minLength = clampInt(options?.minLength, DEFAULT_MIN_STRING_LENGTH, 3, 64);
  const maxStrings = clampInt(options?.maxStrings, DEFAULT_MAX_STRINGS, 1, 1000);
  const maxScanBytes = clampInt(
    options?.maxScanBytes,
    DEFAULT_MAX_SCAN_BYTES,
    1,
    HARD_MAX_SCAN_BYTES,
  );
  const maxStringLength = clampInt(options?.maxStringLength, DEFAULT_MAX_STRING_LENGTH, 32, 1024);
  const includeUtf16 = options?.includeUtf16InMetadata ?? true;

  const data = new Uint8Array(buffer);
  if (data.byteLength === 0) {
    return { items: [], totalScannedBytes: 0, truncated: false };
  }

  const { priorityZones, secondaryZones } = partitionStringScanZones(buffer);
  const items: PrintableStringItem[] = [];
  let totalScannedBytes = 0;
  let truncated = false;

  const scanZones = (zones: ByteRange[], allowUtf16: boolean): void => {
    for (const zone of zones) {
      if (items.length >= maxStrings && truncated) {
        break;
      }
      if (totalScannedBytes >= maxScanBytes) {
        truncated = true;
        break;
      }

      const budget = maxScanBytes - totalScannedBytes;
      const zoneLen = zone.end - zone.start;
      const scanEnd = zone.start + Math.min(zoneLen, budget);
      if (scanEnd < zone.end) {
        truncated = true;
      }

      totalScannedBytes += scanEnd - zone.start;

      const remainingAfterStart = maxStrings - items.length;
      if (remainingAfterStart <= 0) {
        // Check if this zone actually has another string to set `truncated` accurately.
        const probe = scanAsciiInRange(data, zone.start, scanEnd, minLength, maxStringLength, 0);
        if (probe.hitCap) {
          truncated = true;
        }
        continue;
      }

      const asciiRes = scanAsciiInRange(
        data,
        zone.start,
        scanEnd,
        minLength,
        maxStringLength,
        remainingAfterStart,
      );
      items.push(...asciiRes.items);
      if (asciiRes.hitCap) {
        truncated = true;
      }

      if (allowUtf16) {
        const remainingForUtf16 = maxStrings - items.length;
        const utf16Res = scanUtf16InRange(
          data,
          zone.start,
          scanEnd,
          minLength,
          maxStringLength,
          Math.max(0, remainingForUtf16),
        );
        items.push(...utf16Res.items);
        if (utf16Res.hitCap) {
          truncated = true;
        }
      }
    }
  };

  scanZones(priorityZones, includeUtf16);
  scanZones(secondaryZones, false);

  if (totalScannedBytes < data.byteLength) {
    truncated = true;
  }

  items.sort((a, b) => a.offset - b.offset);

  return {
    items,
    totalScannedBytes,
    truncated,
  };
}
