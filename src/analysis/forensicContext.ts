import type { MetadataReport } from "./metadata";
import type { C2paReport } from "./c2paReport";
import { inspectJpegFingerprint, type JpegFingerprint } from "./jpegFingerprint.ts";

export type ForensicCamera = {
  make: string | null;
  model: string | null;
  lens: string | null;
  capturedAt: string | null;
  exposure: string | null;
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
  };
  colorProfile: string | null;
  dpi: number | null;
  deliveryClues: ForensicDeliveryClue[];
  jpegFingerprint?: JpegFingerprint | null;
};

const textDecoder = new TextDecoder();
const MAX_FIELD_LEN = 120;
const PLATFORM_LONG_EDGES = new Set([960, 1080, 1200, 1280, 1440, 1600, 2048]);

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

function formatExifDate(raw: string): string | null {
  const m = /^(\d{4}):(\d{2}):(\d{2})(?:\s+(\d{2}):(\d{2}))?/.exec(raw.trim());
  if (!m) return null;
  const [, y, mo, d, hh, mm] = m;
  return hh && mm ? `${y}-${mo}-${d} ${hh}:${mm}` : `${y}-${mo}-${d}`;
}

function formatExposure(parts: {
  exposureTime: [number, number] | null;
  fNumber: [number, number] | null;
  iso: number | null;
  focalLength: [number, number] | null;
}): string | null {
  const out: string[] = [];
  if (parts.exposureTime) {
    const [n, d] = parts.exposureTime;
    const secs = n / d;
    if (secs > 0 && secs < 0.5) {
      out.push(`1/${Math.round(1 / secs)} s`);
    } else if (secs >= 0.5 && secs <= 300) {
      out.push(`${Number(secs.toFixed(1))} s`);
    }
  }
  if (parts.fNumber) {
    const f = parts.fNumber[0] / parts.fNumber[1];
    if (f > 0 && f < 128) out.push(`f/${Number(f.toFixed(1))}`);
  }
  if (parts.iso !== null && parts.iso > 0 && parts.iso < 1_000_000) {
    out.push(`ISO ${parts.iso}`);
  }
  if (parts.focalLength) {
    const mm = parts.focalLength[0] / parts.focalLength[1];
    if (mm > 0 && mm < 5000) out.push(`${Math.round(mm)} mm`);
  }
  return out.length > 0 ? out.join(" · ") : null;
}

type TiffScan = {
  camera: ForensicCamera | null;
  hasGps: boolean;
};

function scanTiff(tiff: Uint8Array): TiffScan {
  if (tiff.byteLength < 8) return { camera: null, hasGps: false };
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return { camera: null, hasGps: false };
  const magic = readU16(tiff, 2, le);
  const ifd0 = readU32(tiff, 4, le);
  if (magic !== 42 || ifd0 === null || !canRead(tiff, ifd0, 2)) {
    return { camera: null, hasGps: false };
  }
  const count0 = readU16(tiff, ifd0, le) ?? 0;
  const start0 = ifd0 + 2;
  const max0 = Math.min(count0, Math.floor((tiff.byteLength - start0) / 12), 256);

  let make: string | null = null;
  let model: string | null = null;
  let lens: string | null = null;
  let capturedAt: string | null = null;
  let exposureTime: [number, number] | null = null;
  let fNumber: [number, number] | null = null;
  let iso: number | null = null;
  let focalLength: [number, number] | null = null;
  let exifIfdOffset: number | null = null;
  let hasGps = false;

  for (let i = 0; i < max0; i += 1) {
    const entry = start0 + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === 0x010f && type === 2) make = readAsciiTag(tiff, entry, le, count);
    else if (tag === 0x0110 && type === 2) model = readAsciiTag(tiff, entry, le, count);
    else if (tag === 0x8769 && type === 4 && count === 1) {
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

  if (exifIfdOffset !== null) {
    const countExif = readU16(tiff, exifIfdOffset, le) ?? 0;
    const startExif = exifIfdOffset + 2;
    const maxExif = Math.min(countExif, Math.floor((tiff.byteLength - startExif) / 12), 256);
    for (let i = 0; i < maxExif; i += 1) {
      const entry = startExif + i * 12;
      const tag = readU16(tiff, entry, le);
      const type = readU16(tiff, entry + 2, le);
      const count = readU32(tiff, entry + 4, le) ?? 0;
      if (tag === 0x9003 && type === 2) {
        const rawDate = readAsciiTag(tiff, entry, le, count);
        if (rawDate) capturedAt = formatExifDate(rawDate);
      } else if (tag === 0xa434 && type === 2) {
        lens = readAsciiTag(tiff, entry, le, count);
      } else if (tag === 0x829a && type === 5 && count === 1) {
        exposureTime = readRational(tiff, entry, le);
      } else if (tag === 0x829d && type === 5 && count === 1) {
        fNumber = readRational(tiff, entry, le);
      } else if (tag === 0x8827 && type === 3 && count >= 1) {
        iso = readU16(tiff, entry + 8, le);
      } else if (tag === 0x920a && type === 5 && count === 1) {
        focalLength = readRational(tiff, entry, le);
      }
    }
  }

  const exposure = formatExposure({ exposureTime, fNumber, iso, focalLength });
  const camera =
    make || model || lens || capturedAt || exposure
      ? { make, model, lens, capturedAt, exposure }
      : null;

  return { camera, hasGps };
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

function hasXmpGps(packet: Uint8Array): boolean {
  if (packet.byteLength > 1024 * 1024) return false;
  const text = textDecoder.decode(packet);
  return /\bexif:GPSLatitude\b/i.test(text) && /\bexif:GPSLongitude\b/i.test(text);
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

function inspectContainerDetails(bytes: Uint8Array): {
  camera: ForensicCamera | null;
  hasGps: boolean;
  colorProfile: string | null;
  dpi: number | null;
  hasExifSegment: boolean;
  hasXmpSegment: boolean;
} {
  let camera: ForensicCamera | null = null;
  let hasGps = false;
  let colorProfile: string | null = null;
  let dpi: number | null = null;
  let hasExifSegment = false;
  let hasXmpSegment = false;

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
    while (offset + 12 <= bytes.byteLength && chunks < 4096) {
      chunks += 1;
      const len = readU32(bytes, offset, false);
      if (len === null || !canRead(bytes, offset + 8, len + 4)) break;
      const type = textDecoder.decode(bytes.subarray(offset + 4, offset + 8));
      const data = bytes.subarray(offset + 8, offset + 8 + len);

      if (type === "eXIf") {
        hasExifSegment = true;
        const scan = scanTiff(data);
        if (scan.camera && !camera) camera = scan.camera;
        if (scan.hasGps) hasGps = true;
      } else if (type === "iCCP" && !colorProfile) {
        const sep = data.indexOf(0);
        if (sep > 0 && sep <= 80) {
          colorProfile = cleanString(textDecoder.decode(data.subarray(0, sep)));
        }
      } else if (type === "sRGB" && !colorProfile) {
        colorProfile = "sRGB";
      } else if (type === "pHYs" && len >= 9 && data[8] === 1) {
        const ppmX = readU32(data, 0, false);
        if (ppmX && ppmX > 0) dpi = Math.round(ppmX * 0.0254);
      } else if (type === "iTXt") {
        const sep = data.indexOf(0);
        if (sep > 0 && textDecoder.decode(data.subarray(0, sep)) === "XML:com.adobe.xmp") {
          hasXmpSegment = true;
          if (data[sep + 1] === 0 && hasXmpGps(data.subarray(sep + 5))) hasGps = true;
        }
      } else if (type === "IEND") {
        break;
      }
      offset += 12 + len;
    }
  } else if (bytes.byteLength >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    // JPEG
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
        if (unit === 1 && xDens > 0) dpi = xDens;
        else if (unit === 2 && xDens > 0) dpi = Math.round(xDens * 2.54);
      } else if (marker === 0xe1) {
        if (seg.byteLength >= 14 && textDecoder.decode(seg.subarray(0, 6)) === "Exif\0\0") {
          hasExifSegment = true;
          const scan = scanTiff(seg.subarray(6));
          if (scan.camera && !camera) camera = scan.camera;
          if (scan.hasGps) hasGps = true;
        } else if (
          seg.byteLength > 29 &&
          textDecoder.decode(seg.subarray(0, 29)) === "http://ns.adobe.com/xap/1.0/\0"
        ) {
          hasXmpSegment = true;
          if (hasXmpGps(seg.subarray(29))) hasGps = true;
        }
      } else if (
        marker === 0xe2 &&
        !colorProfile &&
        seg.byteLength > 14 &&
        textDecoder.decode(seg.subarray(0, 12)) === "ICC_PROFILE\0"
      ) {
        // First chunk (seq == 1) contains the ICC header and usually the desc tag.
        if (seg[12] === 1) {
          colorProfile = readIccProfileDescription(seg.subarray(14));
        }
      }
      offset += segLen;
    }
  } else if (
    bytes.byteLength >= 12 &&
    textDecoder.decode(bytes.subarray(0, 4)) === "RIFF" &&
    textDecoder.decode(bytes.subarray(8, 12)) === "WEBP"
  ) {
    // WebP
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
        hasExifSegment = true;
        const scan = scanTiff(payload);
        if (scan.camera && !camera) camera = scan.camera;
        if (scan.hasGps) hasGps = true;
      } else if (type === "XMP ") {
        hasXmpSegment = true;
        if (hasXmpGps(payload)) hasGps = true;
      } else if (type === "ICCP" && !colorProfile) {
        colorProfile = readIccProfileDescription(payload);
      }
      offset += 8 + chunkLen + (chunkLen % 2);
    }
  }

  return { camera, hasGps, colorProfile, dpi, hasExifSegment, hasXmpSegment };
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
    }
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

  return {
    camera: details.camera,
    software: [...softwareSet].slice(0, 6),
    digitalSourceType,
    privacy: {
      hasGps: details.hasGps,
      redactedFieldCount,
    },
    colorProfile: details.colorProfile,
    dpi: details.dpi,
    deliveryClues,
    jpegFingerprint,
  };
}
