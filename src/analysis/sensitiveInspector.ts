/**
 * On-demand local-only decoder for sensitive image metadata (GPS coordinates
 * and embedded AI prompt / workflow text).
 *
 * Privacy boundary:
 * - NEVER called during default scans or report exports.
 * - Called ONLY when the user explicitly clicks "Reveal" in the local browser UI.
 * - Reads directly from the immutable Blob/ArrayBuffer in memory without mutating
 *   original bytes or making any network requests.
 */

export type LocalGpsLocation = {
  latitude: number;
  longitude: number;
  decimalText: string;
  dmsText: string;
  altitudeMeters: number | null;
  timestampUtc: string | null;
  directionDegrees: number | null;
  source: "exif" | "xmp";
  osmUrl: string;
  googleMapsUrl: string;
};

export type LocalSensitivePrompt = {
  id: string;
  source: string;
  label: string;
  key: string;
  text: string;
  isJson: boolean;
  truncated: boolean;
  byteLength: number;
};

export type LocalSensitiveDetails = {
  gps: LocalGpsLocation | null;
  prompts: LocalSensitivePrompt[];
};

const textDecoder = new TextDecoder();
const MAX_CHUNK_BYTES = 1024 * 1024;
const MAX_DECOMPRESSED_BYTES = 1024 * 1024;
const MAX_DISPLAY_CHARS = 24_000;
const MAX_PROMPT_ITEMS = 16;
const MAX_BMFF_BOXES = 512;

const ADOBE_XMP_UUID = [
  0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

const PROMPT_KEYWORDS = new Set([
  "parameters",
  "prompt",
  "workflow",
  "comment",
  "description",
  "invokeai_metadata",
  "invokeai_graph",
  "sd-metadata",
  "dream",
  "sui_image_params",
  "generation_data",
  "novelai_metadata",
  "comfyui",
  "generation",
]);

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

function findByte(
  data: Uint8Array,
  target: number,
  start: number,
  limit = data.byteLength,
): number {
  const end = Math.min(limit, data.byteLength);
  for (let i = start; i < end; i += 1) {
    if (data[i] === target) return i;
  }
  return -1;
}

function sanitiseMultiline(raw: string): string {
  let out = "";
  for (const ch of raw) {
    const code = ch.codePointAt(0) ?? 0;
    if (code === 0x09 || code === 0x0a) {
      out += ch;
    } else if (code === 0x0d) {
      continue;
    } else if (code >= 0x20 && code !== 0x7f) {
      out += ch;
    }
  }
  return out.trim();
}

function formatCoordinateDms(value: number, posHemisphere: string, negHemisphere: string): string {
  const hemi = value < 0 ? negHemisphere : posHemisphere;
  const abs = Math.abs(value);
  let deg = Math.floor(abs);
  const minFloat = (abs - deg) * 60;
  let min = Math.floor(minFloat);
  let sec = Number(((minFloat - min) * 60).toFixed(1));
  if (sec >= 60) {
    sec = 0;
    min += 1;
  }
  if (min >= 60) {
    min = 0;
    deg += 1;
  }
  return `${deg}°${String(min).padStart(2, "0")}'${sec.toFixed(1).padStart(4, "0")}"${hemi}`;
}

function buildGpsLocation(params: {
  latitude: number;
  longitude: number;
  altitudeMeters: number | null;
  timestampUtc: string | null;
  directionDegrees: number | null;
  source: "exif" | "xmp";
}): LocalGpsLocation | null {
  const { latitude, longitude, altitudeMeters, timestampUtc, directionDegrees, source } = params;
  if (
    !Number.isFinite(latitude) ||
    !Number.isFinite(longitude) ||
    Math.abs(latitude) > 90 ||
    Math.abs(longitude) > 180
  ) {
    return null;
  }
  const latFixed = latitude.toFixed(6);
  const lonFixed = longitude.toFixed(6);
  const decimalText = `${latFixed}, ${lonFixed}`;
  const dmsText = `${formatCoordinateDms(latitude, "N", "S")}, ${formatCoordinateDms(longitude, "E", "W")}`;
  const osmUrl = `https://www.openstreetmap.org/?mlat=${encodeURIComponent(latFixed)}&mlon=${encodeURIComponent(lonFixed)}#map=16/${encodeURIComponent(latFixed)}/${encodeURIComponent(lonFixed)}`;
  const googleMapsUrl = `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(`${latFixed},${lonFixed}`)}`;

  return {
    latitude,
    longitude,
    decimalText,
    dmsText,
    altitudeMeters:
      altitudeMeters !== null && Number.isFinite(altitudeMeters)
        ? Number(altitudeMeters.toFixed(1))
        : null,
    timestampUtc,
    directionDegrees:
      directionDegrees !== null &&
      Number.isFinite(directionDegrees) &&
      directionDegrees >= 0 &&
      directionDegrees <= 360
        ? Math.round(directionDegrees)
        : null,
    source,
    osmUrl,
    googleMapsUrl,
  };
}

function readTagBytes(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
  byteLength: number,
): Uint8Array | null {
  if (byteLength <= 0 || byteLength > MAX_CHUNK_BYTES) return null;
  if (byteLength <= 4) {
    return tiff.subarray(entryOffset + 8, entryOffset + 8 + byteLength);
  }
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null || !canRead(tiff, valOffset, byteLength)) return null;
  return tiff.subarray(valOffset, valOffset + byteLength);
}

function readRationalAt(tiff: Uint8Array, offset: number, le: boolean): number | null {
  if (!canRead(tiff, offset, 8)) return null;
  const num = readU32(tiff, offset, le);
  const den = readU32(tiff, offset + 4, le);
  if (num === null || den === null || den === 0) return null;
  return num / den;
}

function readSignedRationalAt(tiff: Uint8Array, offset: number, le: boolean): number | null {
  if (!canRead(tiff, offset, 8)) return null;
  const view = new DataView(tiff.buffer, tiff.byteOffset + offset, 8);
  const num = view.getInt32(0, le);
  const den = view.getInt32(4, le);
  if (den === 0) return null;
  return num / den;
}

function readRationalTriple(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
  type: number,
): [number, number, number] | null {
  if (type !== 5 && type !== 10) return null;
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null || !canRead(tiff, valOffset, 24)) return null;
  const reader = type === 10 ? readSignedRationalAt : readRationalAt;
  const a = reader(tiff, valOffset, le);
  const b = reader(tiff, valOffset + 8, le);
  const c = reader(tiff, valOffset + 16, le);
  if (a === null || b === null || c === null) return null;
  return [a, b, c];
}

function readSingleRational(
  tiff: Uint8Array,
  entryOffset: number,
  le: boolean,
  type: number,
): number | null {
  if (type !== 5 && type !== 10) return null;
  const valOffset = readU32(tiff, entryOffset + 8, le);
  if (valOffset === null || !canRead(tiff, valOffset, 8)) return null;
  return type === 10
    ? readSignedRationalAt(tiff, valOffset, le)
    : readRationalAt(tiff, valOffset, le);
}

function decodeGpsFromTiff(tiff: Uint8Array): LocalGpsLocation | null {
  if (tiff.byteLength < 8) return null;
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return null;
  if (readU16(tiff, 2, le) !== 42) return null;
  const ifd0 = readU32(tiff, 4, le);
  if (ifd0 === null || !canRead(tiff, ifd0, 2)) return null;

  const count0 = readU16(tiff, ifd0, le) ?? 0;
  const start0 = ifd0 + 2;
  const max0 = Math.min(count0, Math.floor((tiff.byteLength - start0) / 12), 256);

  let gpsPtr: number | null = null;
  for (let i = 0; i < max0; i += 1) {
    const entry = start0 + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === 0x8825 && type === 4 && count === 1) {
      const ptr = readU32(tiff, entry + 8, le);
      if (ptr !== null && ptr !== ifd0 && canRead(tiff, ptr, 2)) {
        gpsPtr = ptr;
        break;
      }
    }
  }
  if (gpsPtr === null) return null;

  const gpsCount = readU16(tiff, gpsPtr, le) ?? 0;
  const gpsStart = gpsPtr + 2;
  const maxGps = Math.min(gpsCount, Math.floor((tiff.byteLength - gpsStart) / 12), 128);

  let latRef: string | null = null;
  let lonRef: string | null = null;
  let latTriple: [number, number, number] | null = null;
  let lonTriple: [number, number, number] | null = null;
  let altRef = 0;
  let altVal: number | null = null;
  let gpsTime: [number, number, number] | null = null;
  let gpsDate: string | null = null;
  let directionDegrees: number | null = null;

  for (let i = 0; i < maxGps; i += 1) {
    const entry = gpsStart + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === null || type === null) continue;

    if (tag === 0x0001 && type === 2 && count >= 1) {
      const raw = readTagBytes(tiff, entry, le, Math.min(count, 8));
      if (raw) latRef = sanitiseMultiline(textDecoder.decode(raw)).toUpperCase();
    } else if (tag === 0x0002 && count >= 3) {
      latTriple = readRationalTriple(tiff, entry, le, type);
    } else if (tag === 0x0003 && type === 2 && count >= 1) {
      const raw = readTagBytes(tiff, entry, le, Math.min(count, 8));
      if (raw) lonRef = sanitiseMultiline(textDecoder.decode(raw)).toUpperCase();
    } else if (tag === 0x0004 && count >= 3) {
      lonTriple = readRationalTriple(tiff, entry, le, type);
    } else if (tag === 0x0005 && (type === 1 || type === 3) && count >= 1) {
      altRef = type === 1 ? (tiff[entry + 8] ?? 0) : (readU16(tiff, entry + 8, le) ?? 0);
    } else if (tag === 0x0006 && count >= 1) {
      altVal = readSingleRational(tiff, entry, le, type);
    } else if (tag === 0x0007 && count >= 3) {
      gpsTime = readRationalTriple(tiff, entry, le, type);
    } else if (tag === 0x0011 && count >= 1) {
      directionDegrees = readSingleRational(tiff, entry, le, type);
    } else if (tag === 0x001d && type === 2 && count >= 10) {
      const raw = readTagBytes(tiff, entry, le, Math.min(count, 24));
      if (raw) {
        const match = /^(\d{4}):(\d{2}):(\d{2})/.exec(sanitiseMultiline(textDecoder.decode(raw)));
        if (match) gpsDate = `${match[1]}-${match[2]}-${match[3]}`;
      }
    }
  }

  if (!latTriple || !lonTriple) return null;

  let latitude = Math.abs(latTriple[0]) + latTriple[1] / 60 + latTriple[2] / 3600;
  let longitude = Math.abs(lonTriple[0]) + lonTriple[1] / 60 + lonTriple[2] / 3600;
  if (latRef === "S" || latTriple[0] < 0) latitude = -Math.abs(latitude);
  if (lonRef === "W" || lonTriple[0] < 0) longitude = -Math.abs(longitude);

  let altitudeMeters: number | null = null;
  if (altVal !== null && Number.isFinite(altVal)) {
    altitudeMeters = altRef === 1 ? -Math.abs(altVal) : altVal;
  }

  let timestampUtc: string | null = null;
  if (gpsTime) {
    const hh = String(Math.max(0, Math.min(23, Math.floor(gpsTime[0])))).padStart(2, "0");
    const mm = String(Math.max(0, Math.min(59, Math.floor(gpsTime[1])))).padStart(2, "0");
    const ss = String(Math.max(0, Math.min(59, Math.floor(gpsTime[2])))).padStart(2, "0");
    timestampUtc = gpsDate ? `${gpsDate} ${hh}:${mm}:${ss} UTC` : `${hh}:${mm}:${ss} UTC`;
  } else if (gpsDate) {
    timestampUtc = `${gpsDate} (UTC)`;
  }

  return buildGpsLocation({
    latitude,
    longitude,
    altitudeMeters,
    timestampUtc,
    directionDegrees,
    source: "exif",
  });
}

function parseXmpCoordinate(raw: string): number | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;

  // XMP DMS format: "33,52.1S" or "33,52,6.5S"
  const dms =
    /^(-?\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*(\d+(?:\.\d+)?))?\s*([NSEW])?$/i.exec(
      cleaned,
    );
  if (dms) {
    const deg = Number(dms[1]);
    const min = Number(dms[2]);
    const sec = dms[3] ? Number(dms[3]) : 0;
    const hemi = dms[4]?.toUpperCase() ?? null;
    if (!Number.isFinite(deg) || !Number.isFinite(min) || !Number.isFinite(sec)) return null;
    let dec = Math.abs(deg) + min / 60 + sec / 3600;
    if (hemi === "S" || hemi === "W" || deg < 0) dec = -Math.abs(dec);
    return dec;
  }

  // Plain decimal with optional hemisphere suffix: "-33.8688" or "33.8688S"
  const decMatch = /^(-?\d+(?:\.\d+)?)\s*°?\s*([NSEW])?$/i.exec(cleaned);
  if (decMatch) {
    let val = Number(decMatch[1]);
    const hemi = decMatch[2]?.toUpperCase() ?? null;
    if (!Number.isFinite(val)) return null;
    if (hemi === "S" || hemi === "W") val = -Math.abs(val);
    return val;
  }

  return null;
}

function readXmpTagValue(xml: string, localName: string): string | null {
  const attrRe = new RegExp(
    `\\b(?:[a-z0-9_-]+:)?${localName}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`,
    "i",
  );
  const attr = attrRe.exec(xml);
  if (attr) {
    const value = (attr[1] ?? attr[2] ?? "").trim();
    if (value) return value;
  }
  const elemRe = new RegExp(
    `<(?:[a-z0-9_-]+:)?${localName}(?:\\s[^>]*)?>([^<]+)<\\/(?:[a-z0-9_-]+:)?${localName}>`,
    "i",
  );
  const elem = elemRe.exec(xml);
  if (elem && elem[1]) {
    const value = elem[1].trim();
    if (value) return value;
  }
  return null;
}

function decodeGpsFromXmp(packet: Uint8Array): LocalGpsLocation | null {
  if (packet.byteLength === 0 || packet.byteLength > MAX_CHUNK_BYTES) return null;
  const xml = textDecoder.decode(packet);

  let rawLat = readXmpTagValue(xml, "GPSLatitude");
  let rawLon = readXmpTagValue(xml, "GPSLongitude");
  if (!rawLat || !rawLon) {
    const pos = readXmpTagValue(xml, "GPSPosition");
    if (pos) {
      const parts = pos.split(/\s+/);
      if (parts.length >= 2) {
        rawLat = parts[0]!;
        rawLon = parts[1]!;
      }
    }
  }
  if (!rawLat || !rawLon) return null;

  const latitude = parseXmpCoordinate(rawLat);
  const longitude = parseXmpCoordinate(rawLon);
  if (latitude === null || longitude === null) return null;

  let altitudeMeters: number | null = null;
  const rawAlt = readXmpTagValue(xml, "GPSAltitude");
  if (rawAlt) {
    const frac = /^(\d+)\s*\/\s*(\d+)$/.exec(rawAlt);
    const parsedAlt = frac
      ? Number(frac[2]) > 0
        ? Number(frac[1]) / Number(frac[2])
        : null
      : Number(rawAlt);
    if (parsedAlt !== null && Number.isFinite(parsedAlt)) {
      const altRef = readXmpTagValue(xml, "GPSAltitudeRef");
      altitudeMeters = altRef === "1" ? -Math.abs(parsedAlt) : parsedAlt;
    }
  }

  const rawTime = readXmpTagValue(xml, "GPSTimeStamp");
  const timestampUtc = rawTime ? sanitiseMultiline(rawTime) : null;

  return buildGpsLocation({
    latitude,
    longitude,
    altitudeMeters,
    timestampUtc,
    directionDegrees: null,
    source: "xmp",
  });
}

function decodeUserCommentBytes(raw: Uint8Array): string | null {
  if (raw.byteLength === 0) return null;
  if (raw.byteLength >= 8) {
    const prefix = textDecoder.decode(raw.subarray(0, 8));
    const body = raw.subarray(8);
    if (prefix === "ASCII\0\0\0") {
      return sanitiseMultiline(textDecoder.decode(body));
    }
    if (prefix === "UNICODE\0") {
      try {
        // Detect UTF-16LE vs UTF-16BE heuristically from null byte cadence
        let evenNulls = 0;
        let oddNulls = 0;
        const sampleLen = Math.min(body.byteLength, 64);
        for (let i = 0; i < sampleLen; i += 1) {
          if (body[i] === 0) {
            if (i % 2 === 0) evenNulls += 1;
            else oddNulls += 1;
          }
        }
        const encoding = evenNulls > oddNulls ? "utf-16be" : "utf-16le";
        return sanitiseMultiline(new TextDecoder(encoding).decode(body));
      } catch {
        return sanitiseMultiline(textDecoder.decode(body));
      }
    }
  }
  return sanitiseMultiline(textDecoder.decode(raw));
}

function extractPromptsFromTiff(
  tiff: Uint8Array,
  source: string,
  out: LocalSensitivePrompt[],
): void {
  if (tiff.byteLength < 8 || out.length >= MAX_PROMPT_ITEMS) return;
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return;
  if (readU16(tiff, 2, le) !== 42) return;
  const ifd0 = readU32(tiff, 4, le);
  if (ifd0 === null || !canRead(tiff, ifd0, 2)) return;

  const count0 = readU16(tiff, ifd0, le) ?? 0;
  const start0 = ifd0 + 2;
  const max0 = Math.min(count0, Math.floor((tiff.byteLength - start0) / 12), 256);

  let exifIfdOffset: number | null = null;
  for (let i = 0; i < max0; i += 1) {
    const entry = start0 + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === 0x8769 && type === 4 && count === 1) {
      const ptr = readU32(tiff, entry + 8, le);
      if (ptr !== null && ptr !== ifd0 && canRead(tiff, ptr, 2)) exifIfdOffset = ptr;
    } else if (tag === 0x010e && type === 2 && count > 1) {
      const raw = readTagBytes(tiff, entry, le, Math.min(count, MAX_CHUNK_BYTES));
      if (raw) {
        const text = sanitiseMultiline(textDecoder.decode(raw));
        if (text)
          pushPromptItem(
            out,
            source,
            "EXIF:ImageDescription",
            "Image description",
            text,
            raw.byteLength,
          );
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
      const count = readU32(tiff, entry + 4, le) ?? 0;
      if (tag === 0x9286 && count > 0) {
        const raw = readTagBytes(tiff, entry, le, Math.min(count, MAX_CHUNK_BYTES));
        if (raw) {
          const text = decodeUserCommentBytes(raw);
          if (text)
            pushPromptItem(
              out,
              source,
              "EXIF:UserComment",
              "User comment / AI parameters",
              text,
              raw.byteLength,
            );
        }
      }
    }
  }
}

function pushPromptItem(
  out: LocalSensitivePrompt[],
  source: string,
  key: string,
  label: string,
  rawText: string,
  byteLength: number,
): void {
  if (out.length >= MAX_PROMPT_ITEMS) return;
  const cleaned = sanitiseMultiline(rawText);
  if (!cleaned) return;
  let formatted = cleaned;
  let isJson = false;
  if (
    (cleaned.startsWith("{") && cleaned.endsWith("}")) ||
    (cleaned.startsWith("[") && cleaned.endsWith("]"))
  ) {
    try {
      const parsed: unknown = JSON.parse(cleaned);
      formatted = JSON.stringify(parsed, null, 2);
      isJson = true;
    } catch {
      // keep raw text
    }
  }
  const truncated = formatted.length > MAX_DISPLAY_CHARS;
  const text = truncated ? `${formatted.slice(0, MAX_DISPLAY_CHARS)}\n… [truncated]` : formatted;
  out.push({
    id: `${source}:${key}:${out.length}`,
    source,
    key,
    label,
    text,
    isJson,
    truncated,
    byteLength,
  });
}

async function inflateBounded(compressed: Uint8Array): Promise<Uint8Array | null> {
  if (typeof DecompressionStream !== "function") return null;
  try {
    const stream = new Blob([new Uint8Array(compressed)])
      .stream()
      .pipeThrough(new DecompressionStream("deflate"));
    const reader = stream.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value) continue;
      if (total + value.byteLength > MAX_DECOMPRESSED_BYTES) {
        await reader.cancel();
        return null;
      }
      chunks.push(value);
      total += value.byteLength;
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return merged;
  } catch {
    return null;
  }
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

function isAvifBytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 16 || textDecoder.decode(bytes.subarray(4, 8)) !== "ftyp") return false;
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

type ExtractedBlocks = {
  tiffs: { source: string; data: Uint8Array }[];
  xmps: { source: string; data: Uint8Array }[];
  pngTexts: { keyword: string; compressed: boolean; data: Uint8Array }[];
  jpegComments: Uint8Array[];
};

function collectContainerBlocks(bytes: Uint8Array): ExtractedBlocks {
  const out: ExtractedBlocks = { tiffs: [], xmps: [], pngTexts: [], jpegComments: [] };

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
        out.tiffs.push({ source: "PNG EXIF", data });
      } else if (type === "tEXt") {
        const sep = data.indexOf(0);
        if (sep > 0 && sep <= 80) {
          const keyword = textDecoder.decode(data.subarray(0, sep));
          out.pngTexts.push({ keyword, compressed: false, data: data.subarray(sep + 1) });
        }
      } else if (type === "zTXt") {
        const sep = data.indexOf(0);
        if (sep > 0 && sep <= 80 && sep + 2 <= data.byteLength && data[sep + 1] === 0) {
          const keyword = textDecoder.decode(data.subarray(0, sep));
          out.pngTexts.push({ keyword, compressed: true, data: data.subarray(sep + 2) });
        }
      } else if (type === "iTXt") {
        const sep = data.indexOf(0);
        if (sep > 0 && sep <= 80 && sep + 3 <= data.byteLength) {
          const keyword = textDecoder.decode(data.subarray(0, sep));
          const compFlag = data[sep + 1]!;
          const compMethod = data[sep + 2]!;
          const langEnd = findByte(data, 0, sep + 3);
          const transEnd = langEnd >= 0 ? findByte(data, 0, langEnd + 1) : -1;
          if (transEnd >= 0 && transEnd + 1 <= data.byteLength) {
            const payload = data.subarray(transEnd + 1);
            if (keyword === "XML:com.adobe.xmp" && compFlag === 0) {
              out.xmps.push({ source: "PNG XMP", data: payload });
            } else if (compFlag === 0 || (compFlag === 1 && compMethod === 0)) {
              out.pngTexts.push({ keyword, compressed: compFlag === 1, data: payload });
            }
          }
        }
      } else if (type === "IEND") {
        break;
      }
      offset += 12 + len;
    }
    return out;
  }

  // JPEG
  if (bytes.byteLength >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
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

      if (marker === 0xe1) {
        if (seg.byteLength >= 14 && textDecoder.decode(seg.subarray(0, 6)) === "Exif\0\0") {
          out.tiffs.push({ source: "JPEG EXIF", data: seg.subarray(6) });
        } else if (
          seg.byteLength > 29 &&
          textDecoder.decode(seg.subarray(0, 29)) === "http://ns.adobe.com/xap/1.0/\0"
        ) {
          out.xmps.push({ source: "JPEG XMP", data: seg.subarray(29) });
        }
      } else if (marker === 0xfe && seg.byteLength > 0) {
        out.jpegComments.push(seg);
      }
      offset += segLen;
    }
    return out;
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
    while (offset + 8 <= riffEnd && chunks < 4096) {
      chunks += 1;
      const chunkLen = readU32(bytes, offset + 4, true);
      if (chunkLen === null || offset + 8 + chunkLen > riffEnd) break;
      const type = textDecoder.decode(bytes.subarray(offset, offset + 4));
      const payload = bytes.subarray(offset + 8, offset + 8 + chunkLen);
      if (type === "EXIF") {
        const tiffPayload = matchesBytes(payload, 0, [0x45, 0x78, 0x69, 0x66, 0, 0])
          ? payload.subarray(6)
          : payload;
        out.tiffs.push({ source: "WebP EXIF", data: tiffPayload });
      } else if (type === "XMP ") {
        out.xmps.push({ source: "WebP XMP", data: payload });
      }
      offset += 8 + chunkLen + (chunkLen % 2);
    }
    return out;
  }

  // AVIF (ISOBMFF)
  if (isAvifBytes(bytes)) {
    const itemKinds = new Map<number, "exif" | "xmp">();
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

      if (box.type === "uuid" && box.end - box.dataStart > 16) {
        if (matchesBytes(bytes, box.dataStart, ADOBE_XMP_UUID)) {
          out.xmps.push({ source: "AVIF XMP", data: bytes.subarray(box.dataStart + 16, box.end) });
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
              out.xmps.push({
                source: "AVIF XMP",
                data: bytes.subarray(child.dataStart + 16, child.end),
              });
            }
          } else if (child.type === "idat") {
            idatRange = { start: child.dataStart, end: child.end };
          } else if (child.type === "iinf" && child.dataStart + 6 <= child.end) {
            const version = bytes[child.dataStart]!;
            const countOffset = child.dataStart + 4;
            const entryCount =
              version === 0
                ? readU16(bytes, countOffset, false)
                : readU32(bytes, countOffset, false);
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
                  if (textDecoder.decode(mimeSlice).toLowerCase() === "application/rdf+xml") {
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
                version < 2
                  ? readU16(bytes, countOffset, false)
                  : readU32(bytes, countOffset, false);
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
                pos += 2;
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

    for (const [itemId, kind] of itemKinds.entries()) {
      const loc = itemLocations.get(itemId);
      if (!loc || loc.length > MAX_CHUNK_BYTES) continue;
      let absOffset = loc.offset;
      let maxEnd = bytes.byteLength;
      if (loc.constructionMethod === 1) {
        if (!idatRange) continue;
        absOffset = idatRange.start + loc.offset;
        maxEnd = idatRange.end;
      }
      if (!canRead(bytes, absOffset, loc.length) || absOffset + loc.length > maxEnd) continue;
      const slice = bytes.subarray(absOffset, absOffset + loc.length);
      if (kind === "exif" && slice.byteLength >= 12) {
        const tiffOffset = readU32(slice, 0, false);
        if (tiffOffset !== null && 4 + tiffOffset < slice.byteLength) {
          out.tiffs.push({ source: "AVIF EXIF", data: slice.subarray(4 + tiffOffset) });
        } else if (matchesBytes(slice, 0, [0x45, 0x78, 0x69, 0x66, 0, 0])) {
          out.tiffs.push({ source: "AVIF EXIF", data: slice.subarray(6) });
        }
      } else if (kind === "xmp") {
        out.xmps.push({ source: "AVIF XMP", data: slice });
      }
    }
  }

  return out;
}

export function extractLocalGpsFromBytes(buffer: ArrayBuffer): LocalGpsLocation | null {
  const blocks = collectContainerBlocks(new Uint8Array(buffer));
  for (const tiff of blocks.tiffs) {
    const gps = decodeGpsFromTiff(tiff.data);
    if (gps) return gps;
  }
  for (const xmp of blocks.xmps) {
    const gps = decodeGpsFromXmp(xmp.data);
    if (gps) return gps;
  }
  return null;
}

export async function extractLocalPromptsFromBytes(
  buffer: ArrayBuffer,
): Promise<LocalSensitivePrompt[]> {
  const blocks = collectContainerBlocks(new Uint8Array(buffer));
  const out: LocalSensitivePrompt[] = [];

  for (const chunk of blocks.pngTexts) {
    if (out.length >= MAX_PROMPT_ITEMS) break;
    if (!PROMPT_KEYWORDS.has(chunk.keyword.trim().toLowerCase())) continue;
    let payload: Uint8Array | null = chunk.data;
    if (chunk.compressed) {
      payload = await inflateBounded(chunk.data);
    }
    if (!payload || payload.byteLength === 0 || payload.byteLength > MAX_CHUNK_BYTES) continue;
    const text = textDecoder.decode(payload);
    pushPromptItem(
      out,
      "PNG text",
      `PNG:${chunk.keyword}`,
      chunk.keyword,
      text,
      payload.byteLength,
    );
  }

  for (const tiff of blocks.tiffs) {
    extractPromptsFromTiff(tiff.data, tiff.source, out);
  }

  for (const comment of blocks.jpegComments) {
    if (out.length >= MAX_PROMPT_ITEMS) break;
    if (comment.byteLength > MAX_CHUNK_BYTES) continue;
    const text = textDecoder.decode(comment);
    pushPromptItem(out, "JPEG comment", "JPEG:COM", "JPEG comment", text, comment.byteLength);
  }

  return out;
}

export async function inspectSensitiveLocalDetails(blob: Blob): Promise<LocalSensitiveDetails> {
  const buffer = await blob.arrayBuffer();
  const gps = extractLocalGpsFromBytes(buffer);
  const prompts = await extractLocalPromptsFromBytes(buffer);
  return { gps, prompts };
}
