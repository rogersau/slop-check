import type { MetadataReport } from "./metadata";
import type { C2paReport } from "./c2paReport";
import { inspectJpegFingerprint, type JpegFingerprint } from "./jpegFingerprint.ts";

export const REDACTED_VALUE = "[Redacted for privacy]" as const;
export const MAX_SAFE_METADATA_ENTRIES = 80;

export type SafeMetadataCategory =
  | "file"
  | "camera"
  | "software"
  | "iptc"
  | "xmp"
  | "png"
  | "container";

export type SafeMetadataRedactionKind = "gps" | "prompt" | "pii" | "sensitive";

export type SafeMetadataEntry = {
  id: string;
  category: SafeMetadataCategory;
  source: string;
  key: string;
  label: string;
  value: string;
  redacted: boolean;
  redactionKind?: SafeMetadataRedactionKind;
  bytes?: number;
};

export type ForensicContainerBlocks = {
  hasExif: boolean;
  hasXmp: boolean;
  hasIcc: boolean;
  hasIptc: boolean;
  hasPngText: boolean;
  metadataBlockCount: number;
};

export type ForensicCamera = {
  make: string | null;
  model: string | null;
  lens: string | null;
  capturedAt: string | null;
  exposure: string | null;
  focalLengthMm?: number | null;
  focalLength35mm?: number | null;
  apertureFNumber?: number | null;
  shutterSeconds?: number | null;
  iso?: number | null;
  flash?: string | null;
  whiteBalance?: string | null;
  exposureBias?: string | null;
  meteringMode?: string | null;
  modifiedAt?: string | null;
};

export type ForensicDigitalSource = {
  code: string;
  label: string;
  category: "ai" | "ai-edit" | "capture" | "other";
};

export type ForensicDeliveryClue = {
  id: "retina-screenshot" | "stripped-reencode";
  title: string;
  detail: string;
};

export type ForensicContext = {
  camera: ForensicCamera | null;
  software: string[];
  digitalSourceType: ForensicDigitalSource | null;
  privacy: {
    hasGps: boolean;
    redactedFieldCount: number;
    piiFieldCount?: number;
    hasTimestamps?: boolean;
  };
  colorProfile: string | null;
  dpi: number | null;
  deliveryClues: ForensicDeliveryClue[];
  jpegFingerprint?: JpegFingerprint | null;
  containerBlocks?: ForensicContainerBlocks;
  metadataInventory?: SafeMetadataEntry[];
  hasEmbeddedThumbnail?: boolean;
};

const textDecoder = new TextDecoder();
const MAX_FIELD_LEN = 120;
const MAX_XMP_SCAN_BYTES = 1024 * 1024;
const MAX_BMFF_BOXES = 512;
const PLATFORM_LONG_EDGES = new Set([960, 1080, 1200, 1280, 1440, 1600, 2048]);

// Adobe standard XMP UUID in ISO BMFF (BE7ACFCB-97A9-42E8-9C71-999491E3AFAC)
const ADOBE_XMP_UUID = [
  0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

const ORIENTATION_LABELS: Record<number, string> = {
  1: "Normal (1)",
  2: "Flipped horizontally (2)",
  3: "Rotated 180° (3)",
  4: "Flipped vertically (4)",
  5: "Rotated 90° CCW & flipped (5)",
  6: "Rotated 90° CW (6)",
  7: "Rotated 90° CW & flipped (7)",
  8: "Rotated 90° CCW (8)",
};

const EXIF_PII_TAGS: Record<number, { key: string; label: string }> = {
  0x013b: { key: "EXIF:Artist", label: "Artist / author" },
  0x013c: { key: "EXIF:HostComputer", label: "Host computer / device" },
  0x8298: { key: "EXIF:Copyright", label: "Copyright notice" },
  0x9c9c: { key: "EXIF:XPComment", label: "Windows comment" },
  0x9c9d: { key: "EXIF:XPAuthor", label: "Windows author" },
  0xa420: { key: "EXIF:ImageUniqueID", label: "Image unique ID" },
  0xa430: { key: "EXIF:CameraOwnerName", label: "Camera owner name" },
  0xa431: { key: "EXIF:BodySerialNumber", label: "Camera serial number" },
  0xa435: { key: "EXIF:LensSerialNumber", label: "Lens serial number" },
};

const AI_PROMPT_FIELDS = new Set([
  "parameters",
  "workflow",
  "prompt",
  "prompt:comfyui-graph",
  "comment:novelai-params",
  "description:midjourney-job",
  "usercomment:ai-parameters",
  "invokeai_metadata",
  "invokeai_graph",
  "sd-metadata",
  "dream",
  "sui_image_params",
  "generation_data",
  "novelai_metadata",
  "comfyui",
]);

function cleanString(value: string): string | null {
  let out = "";
  let count = 0;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) continue;
    out += ch;
    count += 1;
    if (count >= MAX_FIELD_LEN) break;
  }
  const trimmed = out.trim();
  return trimmed.length === 0 ? null : trimmed;
}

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

function findByte(
  data: Uint8Array,
  target: number,
  start: number,
  limit = data.byteLength,
): number {
  const end = Math.min(limit, data.byteLength);
  for (let index = start; index < end; index += 1) {
    if (data[index] === target) return index;
  }
  return -1;
}

function matchesBytes(data: Uint8Array, offset: number, expected: number[]): boolean {
  if (!canRead(data, offset, expected.length)) return false;
  for (let i = 0; i < expected.length; i += 1) {
    if (data[offset + i] !== expected[i]) return false;
  }
  return true;
}

function readAsciiTag(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
  count: number,
): string | null {
  if (count === 0 || count > 2048) return null;
  let bytes: Uint8Array;
  if (count <= 4) {
    bytes = tiff.subarray(entryOffset + 8, entryOffset + 8 + count);
  } else {
    const valOffset = readU32(tiff, entryOffset + 8, le);
    if (valOffset === null || !canRead(tiff, valOffset, count)) return null;
    bytes = tiff.subarray(valOffset, valOffset + count);
  }
  return cleanString(textDecoder.decode(bytes));
}

function readRational(tiff: Uint8Array, entryOffset: number, le: boolean): [number, number] | null {
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null || !canRead(tiff, valOffset, 8)) return null;
  const num = readU32(tiff, valOffset, le);
  const den = readU32(tiff, valOffset + 4, le);
  if (num === null || den === null || den === 0) return null;
  return [num, den];
}

function readI32(data: Uint8Array, offset: number, le: boolean): number | null {
  const u = readU32(data, offset, le);
  if (u === null) return null;
  return u > 0x7fffffff ? u - 0x100000000 : u;
}

function readSRational(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
): [number, number] | null {
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null || !canRead(tiff, valOffset, 8)) return null;
  const num = readI32(tiff, valOffset, le);
  const den = readI32(tiff, valOffset + 4, le);
  if (num === null || den === null || den === 0) return null;
  return [num, den];
}

function readFirstShort(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
  count: number,
): number | null {
  if (count < 1) return null;
  if (count <= 2) return readU16(tiff, entryOffset + 8, le);
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null) return null;
  return readU16(tiff, valOffset, le);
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

function decodeFlashMode(code: number): string {
  if ((code & 0x20) !== 0) return "No flash function";
  const fired = (code & 0x01) !== 0;
  const mode = (code >> 3) & 0x03;
  const redEye = (code & 0x40) !== 0;
  if (fired) {
    if (redEye) return "Fired (red-eye reduction)";
    if (mode === 3) return "Fired (auto)";
    if (mode === 1) return "Fired (forced)";
    return "Fired";
  }
  if (mode === 3) return "Did not fire (auto)";
  if (mode === 2) return "Did not fire (off)";
  return "Did not fire";
}

function decodeWhiteBalance(code: number): string | null {
  if (code === 0) return "Auto";
  if (code === 1) return "Manual";
  return null;
}

function formatExposureBias(val: [number, number]): string | null {
  const ev = val[0] / val[1];
  if (!Number.isFinite(ev) || ev < -20 || ev > 20) return null;
  if (Math.abs(ev) < 0.005) return "0 EV";
  const rounded = Number(ev.toFixed(2));
  return `${rounded > 0 ? "+" : ""}${rounded} EV`;
}

const METERING_MODE_LABELS: Record<number, string> = {
  1: "Average",
  2: "Center-weighted",
  3: "Spot",
  4: "Multi-spot",
  5: "Multi-segment (pattern)",
  6: "Partial",
  255: "Other",
};

function decodeMeteringMode(code: number): string | null {
  return METERING_MODE_LABELS[code] ?? null;
}

function hasIfd1JpegThumbnail(tiff: Uint8Array, ifd1Offset: number, le: boolean): boolean {
  const count1 = readU16(tiff, ifd1Offset, le);
  if (count1 === null || count1 === 0) return false;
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

  return (
    thumbOffset !== null &&
    thumbLength !== null &&
    thumbLength > 0 &&
    canRead(tiff, thumbOffset, thumbLength)
  );
}

function formatExifDate(raw: string): string | null {
  const m = /^(\d{4}):(\d{2}):(\d{2})(?:\s+(\d{2}):(\d{2}))?/.exec(raw.trim());
  if (!m) return null;
  const [, y, mo, d, hh, mm] = m;
  const year = Number(y);
  const month = Number(mo);
  const day = Number(d);
  if (year < 1900 || month < 1 || month > 12 || day < 1 || day > 31) return null;
  if (hh !== undefined && mm !== undefined) {
    const hour = Number(hh);
    const minute = Number(mm);
    if (hour > 23 || minute > 59) return null;
    return `${y}-${mo}-${d} ${hh}:${mm}`;
  }
  return `${y}-${mo}-${d}`;
}

function formatExposure(parts: {
  shutterSeconds: number | null;
  apertureFNumber: number | null;
  iso: number | null;
  focalLengthMm: number | null;
}): string | null {
  const out: string[] = [];
  if (parts.shutterSeconds !== null) {
    const secs = parts.shutterSeconds;
    if (secs > 0 && secs < 0.5) {
      out.push(`1/${Math.round(1 / secs)} s`);
    } else if (secs >= 0.5 && secs <= 300) {
      out.push(`${Number(secs.toFixed(1))} s`);
    }
  }
  if (parts.apertureFNumber !== null && parts.apertureFNumber > 0 && parts.apertureFNumber < 128) {
    out.push(`f/${Number(parts.apertureFNumber.toFixed(1))}`);
  }
  if (parts.iso !== null && parts.iso > 0 && parts.iso < 1_000_000) {
    out.push(`ISO ${parts.iso}`);
  }
  if (parts.focalLengthMm !== null && parts.focalLengthMm > 0 && parts.focalLengthMm < 5000) {
    out.push(`${Math.round(parts.focalLengthMm)} mm`);
  }
  return out.length > 0 ? out.join(" · ") : null;
}

type RedactedExifTag = {
  key: string;
  label: string;
  kind: SafeMetadataRedactionKind;
  bytes?: number;
};

type TiffScan = {
  camera: ForensicCamera | null;
  hasGps: boolean;
  orientation: string | null;
  software: string | null;
  hasDateTime: boolean;
  hasEmbeddedThumbnail: boolean;
  redactedTags: RedactedExifTag[];
};

function tiffTypeUnitSize(type: number): number {
  if (type === 1 || type === 2 || type === 6 || type === 7) return 1;
  if (type === 3 || type === 8) return 2;
  if (type === 4 || type === 9 || type === 11) return 4;
  if (type === 5 || type === 10 || type === 12) return 8;
  return 1;
}

function scanTiff(tiff: Uint8Array): TiffScan {
  const empty: TiffScan = {
    camera: null,
    hasGps: false,
    orientation: null,
    software: null,
    hasDateTime: false,
    hasEmbeddedThumbnail: false,
    redactedTags: [],
  };
  if (tiff.byteLength < 8) return empty;
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return empty;
  const magic = readU16(tiff, 2, le);
  const ifd0 = readU32(tiff, 4, le);
  if (magic !== 42 || ifd0 === null || !canRead(tiff, ifd0, 2)) {
    return empty;
  }
  const count0 = readU16(tiff, ifd0, le) ?? 0;
  const start0 = ifd0 + 2;
  const max0 = Math.min(count0, Math.floor((tiff.byteLength - start0) / 12), 256);

  let make: string | null = null;
  let model: string | null = null;
  let lens: string | null = null;
  let capturedAt: string | null = null;
  let modifiedAt: string | null = null;
  let exposureTime: [number, number] | null = null;
  let shutterApex: [number, number] | null = null;
  let fNumber: [number, number] | null = null;
  let apertureApex: [number, number] | null = null;
  let iso: number | null = null;
  let isoSpeedFallback: number | null = null;
  let focalLength: [number, number] | null = null;
  let focalLength35mm: number | null = null;
  let flash: string | null = null;
  let whiteBalance: string | null = null;
  let exposureBias: string | null = null;
  let meteringMode: string | null = null;
  let orientation: string | null = null;
  let software: string | null = null;
  let hasDateTime = false;
  let exifIfdOffset: number | null = null;
  let hasGps = false;
  let hasEmbeddedThumbnail = false;
  const redactedTags: RedactedExifTag[] = [];
  const seenRedacted = new Set<string>();

  const recordRedacted = (tagInfo: RedactedExifTag) => {
    if (seenRedacted.has(tagInfo.key) || redactedTags.length >= 24) return;
    seenRedacted.add(tagInfo.key);
    redactedTags.push(tagInfo);
  };

  for (let i = 0; i < max0; i += 1) {
    const entry = start0 + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === null || type === null) continue;

    if (tag === 0x010f && type === 2) {
      make = readAsciiTag(tiff, entry, le, count);
    } else if (tag === 0x0110 && type === 2) {
      model = readAsciiTag(tiff, entry, le, count);
    } else if (tag === 0x0112 && type === 3 && count >= 1) {
      const orientCode = readFirstShort(tiff, entry, le, count);
      if (orientCode !== null && ORIENTATION_LABELS[orientCode]) {
        orientation = ORIENTATION_LABELS[orientCode]!;
      }
    } else if (tag === 0x0131 && type === 2) {
      software = readAsciiTag(tiff, entry, le, count);
    } else if (tag === 0x0132 && type === 2 && count > 0) {
      hasDateTime = true;
      const rawModified = readAsciiTag(tiff, entry, le, count);
      if (rawModified) {
        modifiedAt = formatExifDate(rawModified);
      }
    } else if (tag === 0x010e && count > 0) {
      recordRedacted({
        key: "EXIF:ImageDescription",
        label: "Image description",
        kind: "sensitive",
        bytes: Math.min(count * tiffTypeUnitSize(type), MAX_XMP_SCAN_BYTES),
      });
    } else if (tag in EXIF_PII_TAGS && count > 0) {
      const piiDef = EXIF_PII_TAGS[tag]!;
      recordRedacted({
        key: piiDef.key,
        label: piiDef.label,
        kind: "pii",
        bytes: Math.min(count * tiffTypeUnitSize(type), MAX_XMP_SCAN_BYTES),
      });
    } else if (tag === 0x8769 && type === 4 && count === 1) {
      const ptr = readU32(tiff, entry + 8, le);
      if (ptr !== null && ptr !== ifd0 && canRead(tiff, ptr, 2)) exifIfdOffset = ptr;
    } else if (tag === 0x8825 && type === 4 && count === 1) {
      const gpsPtr = readU32(tiff, entry + 8, le);
      if (gpsPtr !== null && canRead(tiff, gpsPtr, 2)) {
        const gpsEntries = readU16(tiff, gpsPtr, le) ?? 0;
        // Require at least 2 GPS tags (e.g. lat/lon ref + coords) so empty GPS version headers don't false-alarm.
        if (gpsEntries >= 2) hasGps = true;
      }
    }
  }

  // Check IFD0 next-IFD pointer for IFD1 embedded JPEG thumbnail presence without decoding bytes.
  const nextIfdPtrOffset = start0 + count0 * 12;
  if (count0 <= 256 && canRead(tiff, nextIfdPtrOffset, 4)) {
    const ifd1Offset = readU32(tiff, nextIfdPtrOffset, le);
    if (
      ifd1Offset !== null &&
      ifd1Offset !== 0 &&
      ifd1Offset !== ifd0 &&
      ifd1Offset !== exifIfdOffset &&
      canRead(tiff, ifd1Offset, 2)
    ) {
      hasEmbeddedThumbnail = hasIfd1JpegThumbnail(tiff, ifd1Offset, le);
    }
  }

  if (exifIfdOffset !== null) {
    const countExif = readU16(tiff, exifIfdOffset, le) ?? 0;
    const startExif = exifIfdOffset + 2;
    const maxExif = Math.min(countExif, Math.floor((tiff.byteLength - startExif) / 12), 256);
    for (let i = 0; i < maxExif; i += 1) {
      const entry = startExif + i * 12;
      const tag = readU16(tiff, entry, le);
      const type = readU16(tiff, entry + 2, le);
      const count = readU32(tiff, entry + 4, le) ?? 0;
      if (tag === null || type === null) continue;

      if (tag === 0x9003 && type === 2) {
        const rawDate = readAsciiTag(tiff, entry, le, count);
        if (rawDate) {
          capturedAt = formatExifDate(rawDate);
          hasDateTime = true;
        }
      } else if (tag === 0x9004 && type === 2 && count > 0) {
        hasDateTime = true;
      } else if (tag === 0xa434 && type === 2) {
        lens = readAsciiTag(tiff, entry, le, count);
      } else if (tag === 0x829a && type === 5 && count === 1) {
        exposureTime = readRational(tiff, entry, le);
      } else if (tag === 0x9201 && type === 10 && count === 1) {
        shutterApex = readSRational(tiff, entry, le);
      } else if (tag === 0x829d && type === 5 && count === 1) {
        fNumber = readRational(tiff, entry, le);
      } else if (tag === 0x9202 && type === 5 && count === 1) {
        apertureApex = readRational(tiff, entry, le);
      } else if (tag === 0x8827 && (type === 3 || type === 4) && count >= 1) {
        const parsedIso =
          type === 3
            ? readFirstShort(tiff, entry, le, count)
            : count === 1
              ? readU32(tiff, entry + 8, le)
              : null;
        if (parsedIso !== null && parsedIso > 0 && parsedIso < 1_000_000) {
          iso = parsedIso;
        }
      } else if (tag === 0x8833 && type === 4 && count === 1) {
        const parsedSpeed = readU32(tiff, entry + 8, le);
        if (parsedSpeed !== null && parsedSpeed > 0 && parsedSpeed < 1_000_000) {
          isoSpeedFallback = parsedSpeed;
        }
      } else if (tag === 0x920a && type === 5 && count === 1) {
        focalLength = readRational(tiff, entry, le);
      } else if (tag === 0xa405 && type === 3 && count >= 1) {
        const fl35 = readFirstShort(tiff, entry, le, count);
        if (fl35 !== null && fl35 > 0 && fl35 < 5000) {
          focalLength35mm = fl35;
        }
      } else if (tag === 0x9209 && type === 3 && count >= 1) {
        const flashCode = readFirstShort(tiff, entry, le, count);
        if (flashCode !== null) {
          flash = decodeFlashMode(flashCode);
        }
      } else if (tag === 0xa403 && type === 3 && count >= 1) {
        const wbCode = readFirstShort(tiff, entry, le, count);
        if (wbCode !== null) {
          whiteBalance = decodeWhiteBalance(wbCode);
        }
      } else if (tag === 0x9204 && type === 10 && count === 1) {
        const bias = readSRational(tiff, entry, le);
        if (bias) {
          exposureBias = formatExposureBias(bias);
        }
      } else if (tag === 0x9207 && type === 3 && count >= 1) {
        const meterCode = readFirstShort(tiff, entry, le, count);
        if (meterCode !== null) {
          meteringMode = decodeMeteringMode(meterCode);
        }
      } else if (tag === 0x9286 && count > 0) {
        recordRedacted({
          key: "EXIF:UserComment",
          label: "User comment",
          kind: "sensitive",
          bytes: Math.min(count * tiffTypeUnitSize(type), MAX_XMP_SCAN_BYTES),
        });
      } else if (tag in EXIF_PII_TAGS && count > 0) {
        const piiDef = EXIF_PII_TAGS[tag]!;
        recordRedacted({
          key: piiDef.key,
          label: piiDef.label,
          kind: "pii",
          bytes: Math.min(count * tiffTypeUnitSize(type), MAX_XMP_SCAN_BYTES),
        });
      }
    }
  }

  let shutterSeconds: number | null = null;
  if (exposureTime) {
    const secs = exposureTime[0] / exposureTime[1];
    if (Number.isFinite(secs) && secs > 0 && secs <= 3600) {
      shutterSeconds = secs;
    }
  } else if (shutterApex) {
    const apex = shutterApex[0] / shutterApex[1];
    if (Number.isFinite(apex) && apex >= -12 && apex <= 20) {
      const secs = Math.pow(2, -apex);
      if (secs > 0 && secs <= 3600) shutterSeconds = secs;
    }
  }

  let apertureFNumber: number | null = null;
  if (fNumber) {
    const f = fNumber[0] / fNumber[1];
    if (Number.isFinite(f) && f > 0 && f < 128) {
      apertureFNumber = Math.round(f * 100) / 100;
    }
  } else if (apertureApex) {
    const apex = apertureApex[0] / apertureApex[1];
    if (Number.isFinite(apex) && apex >= -2 && apex <= 14) {
      const f = Math.pow(2, apex / 2);
      if (f > 0 && f < 128) apertureFNumber = Math.round(f * 100) / 100;
    }
  }

  const effectiveIso = iso ?? isoSpeedFallback;

  let focalLengthMm: number | null = null;
  if (focalLength) {
    const mm = focalLength[0] / focalLength[1];
    if (Number.isFinite(mm) && mm > 0 && mm < 5000) {
      focalLengthMm = Math.round(mm * 100) / 100;
    }
  }

  const exposure = formatExposure({
    shutterSeconds,
    apertureFNumber,
    iso: effectiveIso,
    focalLengthMm,
  });

  const hasCameraSignal = Boolean(
    make ||
    model ||
    lens ||
    capturedAt ||
    exposure ||
    focalLength35mm !== null ||
    flash !== null ||
    whiteBalance !== null ||
    exposureBias !== null ||
    meteringMode !== null,
  );

  const camera: ForensicCamera | null = hasCameraSignal
    ? {
        make,
        model,
        lens,
        capturedAt,
        exposure,
        focalLengthMm,
        focalLength35mm,
        apertureFNumber,
        shutterSeconds,
        iso: effectiveIso,
        flash,
        whiteBalance,
        exposureBias,
        meteringMode,
        modifiedAt,
      }
    : null;

  return {
    camera,
    hasGps,
    orientation,
    software,
    hasDateTime,
    hasEmbeddedThumbnail,
    redactedTags,
  };
}

function readIccProfileDescription(icc: Uint8Array): string | null {
  if (icc.byteLength < 132) return null;
  const tagCount = readU32(icc, 128, false);
  if (tagCount === null) return null;
  const maxTags = Math.min(tagCount, 128);
  for (let i = 0; i < maxTags; i += 1) {
    const entry = 132 + i * 12;
    if (!canRead(icc, entry, 12)) break;
    const sig = textDecoder.decode(icc.subarray(entry, entry + 4));
    if (sig !== "desc") continue;
    const tagOffset = readU32(icc, entry + 4, false);
    const tagSize = readU32(icc, entry + 8, false);
    if (
      tagOffset === null ||
      tagSize === null ||
      tagSize < 12 ||
      !canRead(icc, tagOffset, tagSize)
    ) {
      return null;
    }
    const typeSig = textDecoder.decode(icc.subarray(tagOffset, tagOffset + 4));
    if (typeSig === "desc" && tagSize >= 12) {
      const asciiLen = readU32(icc, tagOffset + 8, false) ?? 0;
      if (asciiLen > 1 && canRead(icc, tagOffset + 12, asciiLen)) {
        return cleanString(
          textDecoder.decode(icc.subarray(tagOffset + 12, tagOffset + 12 + asciiLen)),
        );
      }
    } else if (typeSig === "mluc" && tagSize >= 28) {
      const recCount = readU32(icc, tagOffset + 8, false) ?? 0;
      if (recCount >= 1) {
        const strLen = readU32(icc, tagOffset + 20, false) ?? 0;
        const strOff = readU32(icc, tagOffset + 24, false) ?? 0;
        if (strLen >= 2 && strLen <= 256 && canRead(icc, tagOffset + strOff, strLen)) {
          try {
            return cleanString(
              new TextDecoder("utf-16be").decode(
                icc.subarray(tagOffset + strOff, tagOffset + strOff + strLen),
              ),
            );
          } catch {
            return null;
          }
        }
      }
    }
  }
  return null;
}

function decodeNclxColorProfile(primaries: number | null, transfer: number | null): string | null {
  if (primaries === 12) return "Display P3";
  if (primaries === 9) {
    if (transfer === 16) return "Rec. 2020 (PQ)";
    if (transfer === 18) return "Rec. 2020 (HLG)";
    return "Rec. 2020";
  }
  if (primaries === 1) {
    return transfer === 13 ? "sRGB" : "Rec. 709";
  }
  return null;
}

function scanXmpFlags(packet: Uint8Array): { hasGps: boolean; hasPii: boolean } {
  if (packet.byteLength === 0 || packet.byteLength > MAX_XMP_SCAN_BYTES) {
    return { hasGps: false, hasPii: false };
  }
  const text = textDecoder.decode(packet);
  const hasGps =
    (/\b(?:[a-z0-9_-]+:)?GPSLatitude\b/i.test(text) &&
      /\b(?:[a-z0-9_-]+:)?GPSLongitude\b/i.test(text)) ||
    /\b(?:[a-z0-9_-]+:)?GPSPosition\b/i.test(text);
  const hasPii =
    /\b(?:dc:creator|xmpRights:Owner|Iptc4xmpCore:CreatorContactInfo|photoshop:AuthorsPosition|tiff:Artist)\b/i.test(
      text,
    );
  return { hasGps, hasPii };
}

function decodeDigitalSourceType(raw: string): ForensicDigitalSource {
  const code = raw.includes("/") ? raw.slice(raw.lastIndexOf("/") + 1) : raw;
  const lower = code.toLowerCase();
  if (lower === "trainedalgorithmicmedia") {
    return { code, label: "AI-generated media (IPTC)", category: "ai" };
  }
  if (lower === "compositewithtrainedalgorithmicmedia" || lower === "algorithmicallyenhanced") {
    return { code, label: "AI-assisted edit (IPTC)", category: "ai-edit" };
  }
  if (lower === "digitalcapture") {
    return { code, label: "Digital camera capture (IPTC)", category: "capture" };
  }
  if (lower === "computationalcapture" || lower === "compositecapture") {
    return { code, label: "Computational capture (IPTC)", category: "capture" };
  }
  return { code, label: `${code} (IPTC)`, category: "other" };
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

type ContainerDetails = {
  containerKind: "png" | "jpeg" | "webp" | "avif" | "unknown";
  camera: ForensicCamera | null;
  orientation: string | null;
  exifSoftware: string | null;
  hasDateTime: boolean;
  hasEmbeddedThumbnail: boolean;
  hasGps: boolean;
  hasExifGps: boolean;
  hasXmpGps: boolean;
  hasXmpPii: boolean;
  colorProfile: string | null;
  dpi: number | null;
  hasExifSegment: boolean;
  hasXmpSegment: boolean;
  hasIccProfile: boolean;
  hasIptcSegment: boolean;
  hasPngText: boolean;
  jpegCommentBytes: number | null;
  metadataBlockCount: number;
  exifRedactedTags: RedactedExifTag[];
  extraPngTextChunks: { keyword: string; bytes: number }[];
};

function createEmptyContainerDetails(): ContainerDetails {
  return {
    containerKind: "unknown",
    camera: null,
    orientation: null,
    exifSoftware: null,
    hasDateTime: false,
    hasEmbeddedThumbnail: false,
    hasGps: false,
    hasExifGps: false,
    hasXmpGps: false,
    hasXmpPii: false,
    colorProfile: null,
    dpi: null,
    hasExifSegment: false,
    hasXmpSegment: false,
    hasIccProfile: false,
    hasIptcSegment: false,
    hasPngText: false,
    jpegCommentBytes: null,
    metadataBlockCount: 0,
    exifRedactedTags: [],
    extraPngTextChunks: [],
  };
}

function applyTiffScan(details: ContainerDetails, tiff: Uint8Array): void {
  const scan = scanTiff(tiff);
  if (scan.camera && !details.camera) details.camera = scan.camera;
  if (scan.orientation && !details.orientation) details.orientation = scan.orientation;
  if (scan.software && !details.exifSoftware) details.exifSoftware = scan.software;
  if (scan.hasDateTime) details.hasDateTime = true;
  if (scan.hasEmbeddedThumbnail) details.hasEmbeddedThumbnail = true;
  if (scan.hasGps) {
    details.hasGps = true;
    details.hasExifGps = true;
  }
  for (const tag of scan.redactedTags) {
    if (
      details.exifRedactedTags.length < 24 &&
      !details.exifRedactedTags.some((existing) => existing.key === tag.key)
    ) {
      details.exifRedactedTags.push(tag);
    }
  }
}

function applyXmpScan(details: ContainerDetails, packet: Uint8Array): void {
  const flags = scanXmpFlags(packet);
  if (flags.hasGps) {
    details.hasGps = true;
    details.hasXmpGps = true;
  }
  if (flags.hasPii) {
    details.hasXmpPii = true;
  }
}

function inspectAvifContainer(bytes: Uint8Array, details: ContainerDetails): void {
  details.containerKind = "avif";
  const itemKinds = new Map<number, "exif" | "xmp">();
  const itemLocations = new Map<
    number,
    { offset: number; length: number; constructionMethod: 0 | 1 }
  >();
  let idatRange: { start: number; end: number } | null = null;
  let iccProfile: string | null = null;
  let nclxProfile: string | null = null;

  let cursor = 0;
  let boxesSeen = 0;

  while (cursor < bytes.byteLength && boxesSeen < MAX_BMFF_BOXES) {
    const box = readBmffBoxBounds(bytes, cursor, bytes.byteLength);
    if (!box) break;
    boxesSeen += 1;

    if (box.type === "uuid" && box.end - box.dataStart > 16) {
      if (matchesBytes(bytes, box.dataStart, ADOBE_XMP_UUID)) {
        details.hasXmpSegment = true;
        details.metadataBlockCount += 1;
        applyXmpScan(details, bytes.subarray(box.dataStart + 16, box.end));
      }
    } else if (box.type === "meta" && box.dataStart + 4 <= box.end) {
      let inner = box.dataStart + 4;
      let innerBoxes = 0;
      while (inner < box.end && innerBoxes < 256 && boxesSeen < MAX_BMFF_BOXES) {
        const child = readBmffBoxBounds(bytes, inner, box.end);
        if (!child) break;
        innerBoxes += 1;
        boxesSeen += 1;

        if (child.type === "uuid" && child.end - child.dataStart > 16) {
          if (matchesBytes(bytes, child.dataStart, ADOBE_XMP_UUID)) {
            details.hasXmpSegment = true;
            details.metadataBlockCount += 1;
            applyXmpScan(details, bytes.subarray(child.dataStart + 16, child.end));
          }
        } else if (child.type === "idat") {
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
            const itemType = textDecoder.decode(bytes.subarray(typeOffset, typeOffset + 4));
            if (itemType === "Exif") {
              itemKinds.set(itemId, "exif");
            } else if (itemType === "mime") {
              const nameEnd = findByte(bytes, 0, typeOffset + 4, infe.end);
              if (nameEnd >= 0 && nameEnd + 1 < infe.end) {
                const mimeEnd = findByte(bytes, 0, nameEnd + 1, infe.end);
                const mimeSlice = bytes.subarray(
                  nameEnd + 1,
                  mimeEnd >= 0 && mimeEnd < infe.end ? mimeEnd : infe.end,
                );
                const mime = textDecoder.decode(mimeSlice).toLowerCase();
                if (mime === "application/rdf+xml") {
                  itemKinds.set(itemId, "xmp");
                }
              }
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
        } else if (child.type === "iprp") {
          let iprpCursor = child.dataStart;
          let iprpBoxes = 0;
          while (iprpCursor < child.end && iprpBoxes < 64 && boxesSeen < MAX_BMFF_BOXES) {
            const propContainer = readBmffBoxBounds(bytes, iprpCursor, child.end);
            if (!propContainer) break;
            iprpBoxes += 1;
            boxesSeen += 1;
            if (propContainer.type === "ipco") {
              let ipcoCursor = propContainer.dataStart;
              let ipcoBoxes = 0;
              while (
                ipcoCursor < propContainer.end &&
                ipcoBoxes < 128 &&
                boxesSeen < MAX_BMFF_BOXES
              ) {
                const prop = readBmffBoxBounds(bytes, ipcoCursor, propContainer.end);
                if (!prop) break;
                ipcoBoxes += 1;
                boxesSeen += 1;
                if (prop.type === "colr" && prop.end - prop.dataStart >= 4) {
                  const colourType = textDecoder.decode(
                    bytes.subarray(prop.dataStart, prop.dataStart + 4),
                  );
                  if (colourType === "rICC" || colourType === "prof") {
                    details.hasIccProfile = true;
                    const iccPayload = bytes.subarray(prop.dataStart + 4, prop.end);
                    const desc = readIccProfileDescription(iccPayload);
                    iccProfile ??= desc ?? "Embedded ICC profile";
                  } else if (colourType === "nclx" && prop.end - prop.dataStart >= 11) {
                    const primaries = readU16(bytes, prop.dataStart + 4, false);
                    const transfer = readU16(bytes, prop.dataStart + 6, false);
                    nclxProfile ??= decodeNclxColorProfile(primaries, transfer);
                  }
                }
                ipcoCursor = prop.end;
              }
            }
            iprpCursor = propContainer.end;
          }
        }

        inner = child.end;
      }
    }

    cursor = box.end;
  }

  for (const [itemId, kind] of itemKinds.entries()) {
    const loc = itemLocations.get(itemId);
    if (!loc || loc.length > MAX_XMP_SCAN_BYTES) continue;
    let absOffset = loc.offset;
    let maxEnd = bytes.byteLength;
    if (loc.constructionMethod === 1) {
      if (!idatRange) continue;
      absOffset = idatRange.start + loc.offset;
      maxEnd = idatRange.end;
    }
    if (!canRead(bytes, absOffset, loc.length) || absOffset + loc.length > maxEnd) continue;
    const slice = bytes.subarray(absOffset, absOffset + loc.length);

    if (kind === "exif") {
      details.hasExifSegment = true;
      details.metadataBlockCount += 1;
      if (slice.byteLength >= 12) {
        const tiffOffset = readU32(slice, 0, false);
        if (tiffOffset !== null && 4 + tiffOffset < slice.byteLength) {
          applyTiffScan(details, slice.subarray(4 + tiffOffset));
        } else if (matchesBytes(slice, 0, [0x45, 0x78, 0x69, 0x66, 0, 0])) {
          applyTiffScan(details, slice.subarray(6));
        }
      }
    } else if (kind === "xmp") {
      details.hasXmpSegment = true;
      details.metadataBlockCount += 1;
      applyXmpScan(details, slice);
    }
  }

  if (!details.colorProfile) {
    details.colorProfile = iccProfile ?? nclxProfile;
  }
}

function inspectContainerDetails(bytes: Uint8Array): ContainerDetails {
  const details = createEmptyContainerDetails();

  // PNG
  if (
    bytes.byteLength >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    details.containerKind = "png";
    let offset = 8;
    let chunks = 0;
    while (offset + 12 <= bytes.byteLength && chunks < 4096) {
      chunks += 1;
      const len = readU32(bytes, offset, false);
      if (len === null || !canRead(bytes, offset + 8, len + 4)) break;
      const type = textDecoder.decode(bytes.subarray(offset + 4, offset + 8));
      const data = bytes.subarray(offset + 8, offset + 8 + len);

      if (type === "eXIf") {
        details.hasExifSegment = true;
        details.metadataBlockCount += 1;
        applyTiffScan(details, data);
      } else if (type === "iCCP") {
        details.hasIccProfile = true;
        if (!details.colorProfile) {
          const sep = data.indexOf(0);
          if (sep > 0 && sep <= 80) {
            details.colorProfile = cleanString(textDecoder.decode(data.subarray(0, sep)));
          }
        }
      } else if (type === "sRGB" && !details.colorProfile) {
        details.colorProfile = "sRGB";
      } else if (type === "pHYs" && len >= 9 && data[8] === 1) {
        const ppmX = readU32(data, 0, false);
        if (ppmX && ppmX > 0) details.dpi = Math.round(ppmX * 0.0254);
      } else if (type === "iTXt") {
        const sep = data.indexOf(0);
        const keyword = sep > 0 && sep <= 80 ? textDecoder.decode(data.subarray(0, sep)) : null;
        if (keyword === "XML:com.adobe.xmp") {
          details.hasXmpSegment = true;
          details.metadataBlockCount += 1;
          if (sep + 5 <= data.byteLength && data[sep + 1] === 0) {
            applyXmpScan(details, data.subarray(sep + 5));
          }
        } else if (keyword) {
          details.hasPngText = true;
          details.metadataBlockCount += 1;
          const cleanKw = cleanString(keyword);
          if (cleanKw && details.extraPngTextChunks.length < 32) {
            details.extraPngTextChunks.push({
              keyword: cleanKw,
              bytes: Math.max(0, data.byteLength - sep - 1),
            });
          }
        }
      } else if (type === "tEXt" || type === "zTXt") {
        details.hasPngText = true;
        details.metadataBlockCount += 1;
        const sep = data.indexOf(0);
        if (sep > 0 && sep <= 80) {
          const cleanKw = cleanString(textDecoder.decode(data.subarray(0, sep)));
          if (cleanKw && details.extraPngTextChunks.length < 32) {
            details.extraPngTextChunks.push({
              keyword: cleanKw,
              bytes: Math.max(0, data.byteLength - sep - 1),
            });
          }
        }
      } else if (type === "IEND") {
        break;
      }
      offset += 12 + len;
    }
  } else if (bytes.byteLength >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    // JPEG
    details.containerKind = "jpeg";
    let offset = 2;
    let segments = 0;
    while (offset + 2 < bytes.byteLength && segments < 4096) {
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

      if (
        marker === 0xe0 &&
        seg.byteLength >= 12 &&
        textDecoder.decode(seg.subarray(0, 5)) === "JFIF\0"
      ) {
        const unit = seg[7]!;
        const xDens = readU16(seg, 8, false) ?? 0;
        if (unit === 1 && xDens > 0) details.dpi = xDens;
        else if (unit === 2 && xDens > 0) details.dpi = Math.round(xDens * 2.54);
      } else if (marker === 0xe1) {
        if (seg.byteLength >= 14 && textDecoder.decode(seg.subarray(0, 6)) === "Exif\0\0") {
          details.hasExifSegment = true;
          details.metadataBlockCount += 1;
          applyTiffScan(details, seg.subarray(6));
        } else if (
          seg.byteLength > 29 &&
          textDecoder.decode(seg.subarray(0, 29)) === "http://ns.adobe.com/xap/1.0/\0"
        ) {
          details.hasXmpSegment = true;
          details.metadataBlockCount += 1;
          applyXmpScan(details, seg.subarray(29));
        }
      } else if (
        marker === 0xe2 &&
        seg.byteLength > 14 &&
        textDecoder.decode(seg.subarray(0, 12)) === "ICC_PROFILE\0"
      ) {
        details.hasIccProfile = true;
        // First chunk (seq == 1) contains the ICC header and usually the desc tag.
        if (!details.colorProfile && seg[12] === 1) {
          details.colorProfile = readIccProfileDescription(seg.subarray(14));
        }
      } else if (
        marker === 0xed &&
        seg.byteLength >= 14 &&
        textDecoder.decode(seg.subarray(0, 14)) === "Photoshop 3.0\0"
      ) {
        details.hasIptcSegment = true;
        details.metadataBlockCount += 1;
      } else if (marker === 0xfe && seg.byteLength > 0) {
        details.metadataBlockCount += 1;
        details.jpegCommentBytes = (details.jpegCommentBytes ?? 0) + seg.byteLength;
      }
      offset += segLen;
    }
  } else if (
    bytes.byteLength >= 12 &&
    textDecoder.decode(bytes.subarray(0, 4)) === "RIFF" &&
    textDecoder.decode(bytes.subarray(8, 12)) === "WEBP"
  ) {
    // WebP
    details.containerKind = "webp";
    const riffSize = readU32(bytes, 4, true) ?? 0;
    const riffEnd = Math.min(bytes.byteLength, 8 + riffSize);
    let offset = 12;
    let chunks = 0;
    while (offset + 8 <= riffEnd && chunks < 4096) {
      chunks += 1;
      const chunkLen = readU32(bytes, offset + 4, true);
      if (chunkLen === null || offset + 8 + chunkLen > riffEnd) break;
      const type = textDecoder.decode(bytes.subarray(offset, offset + 4));
      const payload = bytes.subarray(offset + 8, offset + 8 + chunkLen);
      if (type === "EXIF") {
        details.hasExifSegment = true;
        details.metadataBlockCount += 1;
        const tiffPayload = matchesBytes(payload, 0, [0x45, 0x78, 0x69, 0x66, 0, 0])
          ? payload.subarray(6)
          : payload;
        applyTiffScan(details, tiffPayload);
      } else if (type === "XMP ") {
        details.hasXmpSegment = true;
        details.metadataBlockCount += 1;
        applyXmpScan(details, payload);
      } else if (type === "ICCP") {
        details.hasIccProfile = true;
        if (!details.colorProfile) {
          details.colorProfile = readIccProfileDescription(payload);
        }
      }
      offset += 8 + chunkLen + (chunkLen % 2);
    }
  } else if (isAvifBytes(bytes)) {
    // AVIF (ISOBMFF)
    inspectAvifContainer(bytes, details);
  }

  return details;
}

function formatByteSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatMimeLabel(mime: string): string {
  if (mime === "image/jpeg") return "JPEG (image/jpeg)";
  if (mime === "image/png") return "PNG (image/png)";
  if (mime === "image/webp") return "WebP (image/webp)";
  if (mime === "image/avif") return "AVIF (image/avif)";
  return cleanString(mime) ?? "Unknown";
}

function redactKindForField(field: string): SafeMetadataRedactionKind {
  const lower = field.toLowerCase();
  const local = lower.slice(lower.lastIndexOf(":") + 1);
  if (AI_PROMPT_FIELDS.has(lower) || AI_PROMPT_FIELDS.has(local)) return "prompt";
  if (local === "datetime") return "sensitive";
  return "sensitive";
}

function friendlyMetadataFieldLabel(field: string): string {
  const lower = field.toLowerCase();
  if (lower === "software") return "Software";
  if (lower === "xmp:creatortool" || lower === "creatortool") return "Creator tool";
  if (lower === "generator") return "Generator";
  if (lower === "iptcext:digitalsourcetype" || lower === "digitalsourcetype") {
    return "IPTC digital source type";
  }
  if (lower === "iptc:credit") return "IPTC credit";
  if (lower === "iptc:source") return "IPTC source";
  if (lower === "parameters") return "AI generation parameters";
  if (lower === "workflow") return "AI workflow graph";
  if (lower === "prompt" || lower === "prompt:comfyui-graph") return "AI prompt / graph";
  if (lower === "comment:novelai-params") return "NovelAI generation parameters";
  if (lower === "description:midjourney-job") return "Midjourney job description";
  if (lower === "usercomment:ai-parameters") return "EXIF AI generation parameters";
  if (lower === "datetime") return "File timestamp (EXIF DateTime)";
  if (lower === "comment") return "Embedded comment";
  if (lower === "description") return "Embedded description";
  const cleaned = cleanString(field);
  return cleaned ?? "Metadata field";
}

function buildMetadataInventory(params: {
  details: ContainerDetails;
  format: string;
  width?: number;
  height?: number;
  fileBytes?: number;
  metadata: MetadataReport | null;
  c2pa: C2paReport | null;
  digitalSourceType: ForensicDigitalSource | null;
  jpegFingerprint: JpegFingerprint | null;
}): SafeMetadataEntry[] {
  const items: SafeMetadataEntry[] = [];
  const seenKeys = new Set<string>();

  const push = (entry: Omit<SafeMetadataEntry, "id">) => {
    if (items.length >= MAX_SAFE_METADATA_ENTRIES) return;
    const dedupeKey = `${entry.category}|${entry.source}|${entry.key.toLowerCase()}|${entry.redacted ? "R" : entry.value.toLowerCase()}`;
    if (seenKeys.has(dedupeKey)) return;
    seenKeys.add(dedupeKey);
    const safeValue = entry.redacted ? REDACTED_VALUE : (cleanString(entry.value) ?? "");
    if (!entry.redacted && safeValue.length === 0) return;
    items.push({
      ...entry,
      id: `meta-${items.length + 1}`,
      key: cleanString(entry.key) ?? "field",
      label: cleanString(entry.label) ?? "Metadata field",
      value: safeValue,
    });
  };

  // 1. File overview
  push({
    category: "file",
    source: "file",
    key: "File:Format",
    label: "Image format",
    value: formatMimeLabel(params.format),
    redacted: false,
  });
  if (
    typeof params.width === "number" &&
    typeof params.height === "number" &&
    params.width > 0 &&
    params.height > 0
  ) {
    push({
      category: "file",
      source: "file",
      key: "File:Dimensions",
      label: "Dimensions",
      value: `${params.width.toLocaleString()} × ${params.height.toLocaleString()} px`,
      redacted: false,
    });
  }
  if (typeof params.fileBytes === "number" && params.fileBytes > 0) {
    push({
      category: "file",
      source: "file",
      key: "File:Size",
      label: "File size",
      value: `${formatByteSize(params.fileBytes)} (${params.fileBytes.toLocaleString()} bytes)`,
      redacted: false,
    });
  }

  // 2. Camera & EXIF
  const exifSource =
    params.details.containerKind === "unknown" ? "exif" : `${params.details.containerKind}-exif`;
  if (params.details.camera) {
    const cam = params.details.camera;
    if (cam.make) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:Make",
        label: "Camera make",
        value: cam.make,
        redacted: false,
      });
    }
    if (cam.model) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:Model",
        label: "Camera model",
        value: cam.model,
        redacted: false,
      });
    }
    if (cam.lens) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:LensModel",
        label: "Lens model",
        value: cam.lens,
        redacted: false,
      });
    }
    if (cam.capturedAt) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:DateTimeOriginal",
        label: "Captured timestamp",
        value: cam.capturedAt,
        redacted: false,
      });
    }
    if (cam.exposure) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:Exposure",
        label: "Exposure settings",
        value: cam.exposure,
        redacted: false,
      });
    }
    if (cam.focalLength35mm !== undefined && cam.focalLength35mm !== null) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:FocalLengthIn35mmFilm",
        label: "35mm equivalent focal length",
        value: `${cam.focalLength35mm} mm`,
        redacted: false,
      });
    }
    if (cam.flash) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:Flash",
        label: "Flash",
        value: cam.flash,
        redacted: false,
      });
    }
    if (cam.whiteBalance) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:WhiteBalance",
        label: "White balance",
        value: cam.whiteBalance,
        redacted: false,
      });
    }
    if (cam.exposureBias) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:ExposureBiasValue",
        label: "Exposure bias",
        value: cam.exposureBias,
        redacted: false,
      });
    }
    if (cam.meteringMode) {
      push({
        category: "camera",
        source: exifSource,
        key: "EXIF:MeteringMode",
        label: "Metering mode",
        value: cam.meteringMode,
        redacted: false,
      });
    }
  }
  if (params.details.hasEmbeddedThumbnail) {
    push({
      category: "camera",
      source: exifSource,
      key: "EXIF:EmbeddedThumbnail",
      label: "Embedded EXIF thumbnail",
      value: "Present (hidden until revealed)",
      redacted: false,
    });
  }
  if (params.details.orientation) {
    push({
      category: "camera",
      source: exifSource,
      key: "EXIF:Orientation",
      label: "Orientation",
      value: params.details.orientation,
      redacted: false,
    });
  }
  if (params.details.hasExifGps) {
    push({
      category: "camera",
      source: exifSource,
      key: "EXIF:GPSInfo",
      label: "GPS coordinates",
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: "gps",
    });
  }
  const hasMidjourneyExifDesc = (params.metadata?.entries ?? []).some(
    (entry) => entry.field.toLowerCase() === "description:midjourney-job",
  );
  const hasAiUserComment = (params.metadata?.entries ?? []).some(
    (entry) => entry.field.toLowerCase() === "usercomment:ai-parameters",
  );
  for (const tag of params.details.exifRedactedTags) {
    if (tag.key === "EXIF:ImageDescription" && hasMidjourneyExifDesc) continue;
    if (tag.key === "EXIF:UserComment" && hasAiUserComment) continue;
    push({
      category: "camera",
      source: exifSource,
      key: tag.key,
      label: tag.label,
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: tag.kind,
      bytes: tag.bytes,
    });
  }

  // 3. MetadataReport entries (Software, IPTC, XMP, PNG, EXIF redacted)
  const seenPngKeywords = new Set<string>();
  for (const entry of params.metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if (entry.source === "png-text") {
      seenPngKeywords.add(entry.field.toLowerCase());
      const baseKw = entry.field.split(":")[0]?.toLowerCase();
      if (baseKw) seenPngKeywords.add(baseKw);
    }

    if (entry.value === null) {
      const cat: SafeMetadataCategory =
        entry.source === "png-text"
          ? "png"
          : entry.source.endsWith("-xmp")
            ? "xmp"
            : entry.source === "jpeg-iptc"
              ? "iptc"
              : "camera";
      push({
        category: cat,
        source: entry.source,
        key: entry.field,
        label: friendlyMetadataFieldLabel(entry.field),
        value: REDACTED_VALUE,
        redacted: true,
        redactionKind: redactKindForField(entry.field),
        bytes: entry.bytes,
      });
      continue;
    }

    if (local === "digitalsourcetype") {
      const decoded = params.digitalSourceType ?? decodeDigitalSourceType(entry.value);
      push({
        category: "iptc",
        source: entry.source,
        key: entry.field,
        label: "IPTC digital source type",
        value: `${decoded.label} (${decoded.code})`,
        redacted: false,
        bytes: entry.bytes,
      });
    } else if (entry.source === "jpeg-iptc") {
      push({
        category: "iptc",
        source: entry.source,
        key: entry.field,
        label: friendlyMetadataFieldLabel(entry.field),
        value: entry.value,
        redacted: false,
        bytes: entry.bytes,
      });
    } else if (local === "software" || local === "creatortool" || local === "generator") {
      push({
        category: entry.source.endsWith("-xmp") ? "xmp" : "software",
        source: entry.source,
        key: entry.field,
        label: friendlyMetadataFieldLabel(entry.field),
        value: entry.value,
        redacted: false,
        bytes: entry.bytes,
      });
    } else if (entry.source === "png-text") {
      push({
        category: "png",
        source: entry.source,
        key: entry.field,
        label: friendlyMetadataFieldLabel(entry.field),
        value: entry.value,
        redacted: false,
        bytes: entry.bytes,
      });
    }
  }

  // Include EXIF Software discovered in container if not already captured via MetadataReport
  if (
    params.details.exifSoftware &&
    !items.some(
      (item) =>
        item.category === "software" &&
        item.value.toLowerCase() === params.details.exifSoftware!.toLowerCase(),
    )
  ) {
    push({
      category: "software",
      source: exifSource,
      key: "EXIF:Software",
      label: "Software",
      value: params.details.exifSoftware,
      redacted: false,
    });
  }

  // Include C2PA claim generators as software entries
  for (const gen of params.c2pa?.claimGenerator ?? []) {
    const cleaned = cleanString(gen);
    if (cleaned) {
      push({
        category: "software",
        source: "c2pa",
        key: "C2PA:ClaimGenerator",
        label: "C2PA claim generator",
        value: cleaned,
        redacted: false,
      });
    }
  }

  // Surface any additional unclassified PNG text chunks strictly redacted (never expose raw values)
  for (const chunk of params.details.extraPngTextChunks) {
    if (seenPngKeywords.has(chunk.keyword.toLowerCase())) continue;
    push({
      category: "png",
      source: "png-text",
      key: `PNG:${chunk.keyword}`,
      label: `PNG text chunk (${chunk.keyword})`,
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: redactKindForField(chunk.keyword),
      bytes: chunk.bytes,
    });
  }

  // 4. XMP privacy/presence entries
  const xmpSource =
    params.details.containerKind === "unknown" ? "xmp" : `${params.details.containerKind}-xmp`;
  if (params.details.hasXmpGps) {
    push({
      category: "xmp",
      source: xmpSource,
      key: "XMP:GPSCoordinates",
      label: "XMP GPS location",
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: "gps",
    });
  }
  if (params.details.hasXmpPii) {
    push({
      category: "xmp",
      source: xmpSource,
      key: "XMP:CreatorPII",
      label: "XMP author / owner details",
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: "pii",
    });
  }
  if (params.details.hasXmpSegment && !items.some((i) => i.category === "xmp")) {
    push({
      category: "xmp",
      source: xmpSource,
      key: "XMP:Packet",
      label: "Embedded XMP packet",
      value: "Present in container",
      redacted: false,
    });
  }

  // 5. Container & colour profile & JPEG/C2PA structure
  if (params.details.colorProfile) {
    push({
      category: "container",
      source: "container",
      key: "Container:ColorProfile",
      label: "Colour profile",
      value: params.details.colorProfile,
      redacted: false,
    });
  }
  if (params.details.dpi !== null) {
    push({
      category: "container",
      source: "container",
      key: "Container:DPI",
      label: "Declared resolution",
      value: `${params.details.dpi} DPI`,
      redacted: false,
    });
  }
  if (params.details.jpegCommentBytes !== null && params.details.jpegCommentBytes > 0) {
    push({
      category: "container",
      source: "jpeg-com",
      key: "JPEG:COM",
      label: "JPEG comment segment",
      value: REDACTED_VALUE,
      redacted: true,
      redactionKind: "sensitive",
      bytes: params.details.jpegCommentBytes,
    });
  }
  if (params.jpegFingerprint && params.jpegFingerprint.dqtTableCount > 0) {
    const fp = params.jpegFingerprint;
    const parts: string[] = [];
    if (fp.estimatedQuality !== null) parts.push(`~Q${fp.estimatedQuality}`);
    if (fp.subsampling !== "unknown") parts.push(fp.subsampling);
    parts.push(fp.progressive ? "Progressive" : "Baseline");
    parts.push(fp.matchesStandardAnnexK ? "Standard Annex-K DQT" : "Custom DQT");
    if (fp.doubleCompressionSuspected) parts.push("Re-encoding suspected");
    push({
      category: "container",
      source: "jpeg-dqt",
      key: "JPEG:Encoding",
      label: "JPEG encoding structure",
      value: parts.join(" · "),
      redacted: false,
    });
  }

  const detectedBlocks: string[] = [];
  if (params.details.hasExifSegment) detectedBlocks.push("EXIF");
  if (params.details.hasXmpSegment) detectedBlocks.push("XMP");
  if (params.details.hasIptcSegment) detectedBlocks.push("IPTC");
  if (params.details.hasIccProfile) detectedBlocks.push("ICC profile");
  if (params.details.hasPngText) detectedBlocks.push("PNG text");
  if (params.c2pa?.manifestPresent) detectedBlocks.push("C2PA");

  push({
    category: "container",
    source: "container",
    key: "Container:Blocks",
    label: "Embedded metadata blocks",
    value: detectedBlocks.length > 0 ? detectedBlocks.join(", ") : "None detected",
    redacted: false,
  });

  if (params.c2pa?.manifestPresent) {
    const stateLabel =
      params.c2pa.validationState === "Trusted"
        ? "Verified signature & trusted signer"
        : params.c2pa.validationState === "Valid"
          ? "Valid signature (untrusted signer)"
          : params.c2pa.validationState === "Invalid"
            ? "Failed verification"
            : "Incomplete verification";
    push({
      category: "container",
      source: "c2pa",
      key: "C2PA:Validation",
      label: "Content Credentials status",
      value: stateLabel,
      redacted: false,
    });
    if (params.c2pa.signature?.issuer) {
      push({
        category: "container",
        source: "c2pa",
        key: "C2PA:Issuer",
        label: "Credential issuer",
        value: params.c2pa.signature.issuer,
        redacted: false,
      });
    }
  }

  return items;
}

export function extractSafeMetadataInventory(
  bytes: ArrayBuffer,
  options: {
    format: string;
    width?: number;
    height?: number;
    fileBytes?: number;
    metadata: MetadataReport | null;
    c2pa: C2paReport | null;
  },
): SafeMetadataEntry[] {
  const data = new Uint8Array(bytes);
  const details = inspectContainerDetails(data);
  let digitalSourceType: ForensicDigitalSource | null = null;
  for (const entry of options.metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if (local === "digitalsourcetype" && entry.value) {
      digitalSourceType = decodeDigitalSourceType(entry.value);
      break;
    }
  }
  const jpegFingerprint =
    options.format === "image/jpeg" ||
    (data.byteLength >= 3 && data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff)
      ? inspectJpegFingerprint(data)
      : null;

  return buildMetadataInventory({
    details,
    format: options.format,
    width: options.width,
    height: options.height,
    fileBytes: options.fileBytes ?? data.byteLength,
    metadata: options.metadata,
    c2pa: options.c2pa,
    digitalSourceType,
    jpegFingerprint,
  });
}

export function inspectForensicContext(
  bytes: ArrayBuffer,
  options: {
    format: string;
    width?: number;
    height?: number;
    metadata: MetadataReport | null;
    c2pa: C2paReport | null;
  },
): ForensicContext {
  const data = new Uint8Array(bytes);
  const details = inspectContainerDetails(data);

  const softwareSet = new Set<string>();
  let digitalSourceType: ForensicDigitalSource | null = null;
  let redactedFieldCount = 0;
  let hasMetadataTimestamp = false;

  for (const entry of options.metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if (local === "digitalsourcetype" && entry.value) {
      digitalSourceType ??= decodeDigitalSourceType(entry.value);
    } else if (
      (local === "software" || local === "creatortool" || local === "generator") &&
      entry.value
    ) {
      const cleaned = cleanString(entry.value);
      if (cleaned) softwareSet.add(cleaned);
    } else if (entry.value === null) {
      redactedFieldCount += 1;
      if (local === "datetime") hasMetadataTimestamp = true;
    }
  }

  // Also lift EXIF Software discovered directly from container if not already present
  if (details.exifSoftware) {
    softwareSet.add(details.exifSoftware);
  }

  // Also lift C2PA claimGenerator if present and not redundant
  for (const gen of options.c2pa?.claimGenerator ?? []) {
    const cleaned = cleanString(gen);
    if (cleaned) softwareSet.add(cleaned);
  }

  const deliveryClues: ForensicDeliveryClue[] = [];
  const hasC2pa = options.c2pa?.manifestPresent === true;
  const hasCamera = details.camera !== null;
  const hasMetadataEntries = (options.metadata?.entries.length ?? 0) > 0;

  // Honest structural clue 1: Retina / Display P3 screenshot markers on PNG without camera EXIF
  const isDisplayP3OrScreenshotProfile =
    details.colorProfile !== null &&
    /display\s*p3|apple\s*wide\s*color|screenshot|color\s*lcd/i.test(details.colorProfile);
  const isRetinaDpi = details.dpi === 144 || details.dpi === 216 || details.dpi === 288;

  if (
    options.format === "image/png" &&
    !hasC2pa &&
    !hasCamera &&
    (isDisplayP3OrScreenshotProfile || isRetinaDpi)
  ) {
    const markers = [
      details.colorProfile ? `“${details.colorProfile}” color profile` : null,
      isRetinaDpi && details.dpi ? `${details.dpi} DPI Retina scaling` : null,
    ]
      .filter(Boolean)
      .join(" and ");
    deliveryClues.push({
      id: "retina-screenshot",
      title: "Matches a screen capture profile",
      detail: `This PNG carries ${markers} with no camera EXIF. Screenshots drop embedded Content Credentials and original camera details.`,
    });
  } else if (
    !hasC2pa &&
    !hasCamera &&
    !hasMetadataEntries &&
    !details.hasExifSegment &&
    !details.hasXmpSegment &&
    (options.format === "image/jpeg" ||
      options.format === "image/webp" ||
      options.format === "image/avif")
  ) {
    const longEdge =
      options.width && options.height ? Math.max(options.width, options.height) : null;
    const resizedNote =
      longEdge && PLATFORM_LONG_EDGES.has(longEdge)
        ? ` Its ${longEdge}px long edge also matches common messaging and social-platform resize presets.`
        : "";
    deliveryClues.push({
      id: "stripped-reencode",
      title: "Metadata appears stripped or re-saved",
      detail: `No EXIF, XMP or Content Credentials blocks remain in this ${options.format.replace("image/", "").toUpperCase()} file.${resizedNote} Messaging apps, social platforms and browser re-saves routinely strip provenance.`,
    });
  }

  const jpegFingerprint =
    options.format === "image/jpeg" ||
    (data.byteLength >= 3 && data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff)
      ? inspectJpegFingerprint(data)
      : null;

  const piiFieldCount =
    details.exifRedactedTags.filter((tag) => tag.kind === "pii").length +
    (details.hasXmpPii ? 1 : 0);

  const containerBlocks: ForensicContainerBlocks = {
    hasExif: details.hasExifSegment,
    hasXmp: details.hasXmpSegment,
    hasIcc: details.hasIccProfile,
    hasIptc: details.hasIptcSegment,
    hasPngText: details.hasPngText,
    metadataBlockCount: details.metadataBlockCount + (hasC2pa ? 1 : 0),
  };

  const metadataInventory = buildMetadataInventory({
    details,
    format: options.format,
    width: options.width,
    height: options.height,
    fileBytes: data.byteLength,
    metadata: options.metadata,
    c2pa: options.c2pa,
    digitalSourceType,
    jpegFingerprint,
  });

  return {
    camera: details.camera,
    software: [...softwareSet].slice(0, 6),
    digitalSourceType,
    privacy: {
      hasGps: details.hasGps,
      redactedFieldCount,
      piiFieldCount,
      hasTimestamps:
        details.hasDateTime || hasMetadataTimestamp || Boolean(details.camera?.capturedAt),
    },
    colorProfile: details.colorProfile,
    dpi: details.dpi,
    deliveryClues,
    jpegFingerprint,
    containerBlocks,
    metadataInventory,
    hasEmbeddedThumbnail: details.hasEmbeddedThumbnail,
  };
}
