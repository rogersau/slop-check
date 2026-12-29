/**
 * Pure zero-dependency ES module for instant local binary image inspection.
 *
 * Guardrails:
 * - Never mutates caller bytes.
 * - Never makes network requests or fetches remote manifests/certificates.
 * - Never claims C2PA cryptographic verification (presence detection only).
 * - Never decodes or exposes raw GPS coordinates (presence flag only).
 * - Never exposes raw AI prompt/workflow payloads by default.
 * - Never outputs fake percentages or "100% human/authentic" claims.
 */

export const MAX_BYTES = 10 * 1024 * 1024;
export const MAX_PIXELS = 40_000_000;
export const MAX_SIDE = 16_384;
export const FULL_LAB_URL = "https://slop.maybalco.com";

export const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";

export const C2PA_DETECTED_LABEL =
  "Content Credentials detected (signature check requires full Slop Check app)";

const FIELD_LIMIT = 1024 * 1024;
const TOTAL_METADATA_LIMIT = 4 * 1024 * 1024;
const MAX_CONTAINER_ITEMS = 4096;
const MAX_BMFF_BOXES = 512;
const MAX_XMP_DEPTH = 128;
const MAX_XMP_ELEMENTS = 4096;
const MAX_CLUES = 24;
const MAX_FIELD_LEN = 120;
const STRUCTURAL_SNIPPET_LIMIT = 64 * 1024;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const EXIF_HEADER = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00];
const XMP_JPEG_HEADER = [
  0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x73, 0x2e, 0x61, 0x64, 0x6f, 0x62, 0x65, 0x2e,
  0x63, 0x6f, 0x6d, 0x2f, 0x78, 0x61, 0x70, 0x2f, 0x31, 0x2e, 0x30, 0x2f, 0x00,
];
const PHOTOSHOP_3_HEADER = [
  0x50, 0x68, 0x6f, 0x74, 0x6f, 0x73, 0x68, 0x6f, 0x70, 0x20, 0x33, 0x2e, 0x30, 0x00,
];
const EIGHT_BIM_SIGNATURE = [0x38, 0x42, 0x49, 0x4d];
// Official C2PA JUMBF UUID in ISO BMFF / AVIF (d8fec3d6-1b0e-483c-9297-5828877ec481)
const C2PA_JUMBF_UUID = [
  0xd8, 0xfe, 0xc3, 0xd6, 0x1b, 0x0e, 0x48, 0x3c, 0x92, 0x97, 0x58, 0x28, 0x87, 0x7e, 0xc4, 0x81,
];
// C2PA manifest store JUMBF type UUID (63327061-0011-0010-8000-00aa00389b71)
const C2PA_STORE_UUID = [
  0x63, 0x32, 0x70, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// Adobe XMP UUID in ISO BMFF (be7acfcb-97a9-42e8-9c71-999491e3afac)
const ADOBE_XMP_UUID = [
  0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

const PNG_XMP_KEYWORD = "XML:com.adobe.xmp";
const XMP_NAMESPACE = "http://ns.adobe.com/xap/1.0/";
const RDF_NAMESPACE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const XMP_META_NAMESPACE = "adobe:ns:meta/";
const IPTC_EXT_NAMESPACE = "http://iptc.org/std/Iptc4xmpExt/2008-02-29/";

const HEIC_BRANDS = new Set([
  "heic",
  "heix",
  "hevc",
  "hevx",
  "heim",
  "heis",
  "hevm",
  "hevs",
  "mif1",
  "msf1",
]);

const MP4_VIDEO_BRANDS = new Set([
  "isom",
  "iso2",
  "iso3",
  "iso4",
  "iso5",
  "iso6",
  "mp41",
  "mp42",
  "mp71",
  "avc1",
  "M4V ",
  "M4P ",
  "M4B ",
  "3gp4",
  "3gp5",
  "3gp6",
  "3gp7",
  "3g2a",
  "f4v ",
  "dash",
  "MSNV",
]);

const VALID_BMP_DIB_SIZES = new Set([12, 40, 52, 56, 64, 108, 124]);

const AI_TOOL_RE =
  /\b(?:dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|sdxl|comfyui|invokeai|automatic1111|novelai|adobe[\s_-]+firefly|firefly[\s._-]+(?:image|ai|gen(?:erative)?|model|v?[1-9]\d?(?:\.\d+)?)|google[\s_-]+imagen|imagen[\s._-]*(?:[1-9]\d?(?:\.\d+)?|fast|ultra)|google[\s_-]+gemini|gemini[\s._-]+(?:ai|pro|flash|ultra|nano|image|imagen|exp|live|advanced|[1-9]\d?\.\d+|[1-9]\d?[\s._-]+(?:pro|flash|ultra|nano|image|exp|live|thinking))|xai[\s_-]+grok|grok[\s._-]+(?:ai|imagine|image|aurora|[1-9]\d?(?:\.\d+)?)|leonardo[\s._-]+(?:ai|phoenix|diffusion|kino|vision)|ideogram|flux(?:[._-][1-9]\d?(?:\.\d+)*|[\s_-]+(?:[1-9]\d?(?:\.\d+)*|dev|schnell|pro|kontext|ultra|fill|canny|depth|redux|ai))|black[\s_-]+forest[\s_-]+labs|gpt[-_\s]*image|openai|recraft|playground[\s_-]*ai|krea[\s._-]+(?:ai|realtime|image|video|flux)|bria[\s._-]+(?:ai|fibo|image|diffusion)|luma[\s._-]+(?:ai|labs|dream[\s_-]+machine|photon|ray)|runway[\s._-]*(?:ml|ai|gen[-_\s]*\d+)|sora[\s._-]+(?:ai|video|image|[1-9]\d?(?:\.\d+)?)|dreamstudio|fooocus|swarmui|draw[\s_-]+things|civitai|seedream|qwen[-_\s]*image|nano[-_\s]+banana|bing[\s_-]+image[\s_-]+creator)\b/i;

const EDIT_TOOL_RE =
  /\b(?:adobe|photoshop|lightroom|capture[\s_-]+one|gimp|affinity|pixelmator|photomator|darktable|rawtherapee|canva|figma|snapseed|vsco|procreate)\b/i;

const IPTC_AI_EDIT_RE =
  /\b(?:(?:edited|modified|enhanced|retouched)\s+(?:with|by|using)\s+(?:[\w-]+\s+){0,2}(?:generative\s+)?ai|ai[-\s]+(?:edited|modified|enhanced)|compositeWithTrainedAlgorithmicMedia|algorithmicallyEnhanced)\b/i;

const IPTC_AI_GEN_RE =
  /\b(?:(?:made|generated|created|produced|synthesi[sz]ed|imagined)\s+(?:with|by|using)\s+(?:[\w-]+\s+){0,2}(?:generative\s+)?ai|ai[-\s]+generated|generative\s+ai|trainedAlgorithmicMedia|(?:made|generated|created)\s+(?:with|by|using)\s+(?:adobe\s+firefly|midjourney|dall[-·\s]?e|stable[-_\s]+diffusion|google\s+(?:imagen|gemini)|bing\s+image\s+creator|meta\s+ai)|adobe[\s_-]+firefly|firefly[\s._-]+(?:ai|image|gen(?:erative)?|v?[1-9]\d?(?:\.\d+)?)|google[\s_-]+(?:ai|imagen|gemini)|meta[\s_-]+ai|dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|comfyui|invokeai|automatic1111|novelai|ideogram|gpt[-_\s]*image|bing[\s_-]+image[\s_-]+creator|grok[\s._-]+imagine|black[\s_-]+forest[\s_-]+labs)\b/i;

const MIDJOURNEY_JOB_ID_RE =
  /\bJob ID:\s*[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;

const PNG_AI_CHUNK_LABELS = {
  parameters: "AI generation parameters (PNG parameters chunk — contents redacted)",
  workflow: "AI workflow graph (PNG workflow chunk — contents redacted)",
  sui_image_params: "SwarmUI AI generation parameters (contents redacted)",
  invokeai_metadata: "InvokeAI generation metadata (contents redacted)",
  invokeai_graph: "InvokeAI workflow graph (contents redacted)",
  "sd-metadata": "Stable Diffusion metadata (contents redacted)",
  dream: "AI dream generation chunk (contents redacted)",
  generation_data: "AI generation data chunk (contents redacted)",
  novelai_metadata: "NovelAI generation metadata (contents redacted)",
  comfyui: "ComfyUI generation metadata (contents redacted)",
};

const textDecoder = new TextDecoder();

function canRead(data, offset, size) {
  return (
    Number.isSafeInteger(offset) && offset >= 0 && size >= 0 && offset <= data.byteLength - size
  );
}

function readU16(data, offset, littleEndian) {
  if (!canRead(data, offset, 2)) return null;
  return littleEndian
    ? data[offset] | (data[offset + 1] << 8)
    : (data[offset] << 8) | data[offset + 1];
}

function readU32(data, offset, littleEndian) {
  if (!canRead(data, offset, 4)) return null;
  if (littleEndian) {
    return (
      data[offset] +
      data[offset + 1] * 0x100 +
      data[offset + 2] * 0x10000 +
      data[offset + 3] * 0x1000000
    );
  }
  return (
    data[offset] * 0x1000000 +
    data[offset + 1] * 0x10000 +
    data[offset + 2] * 0x100 +
    data[offset + 3]
  );
}

function readUintBE(data, offset, size) {
  if (size === 0) return 0;
  if (size < 0 || size > 8 || !canRead(data, offset, size)) return null;
  let value = 0;
  for (let i = 0; i < size; i += 1) {
    value = value * 256 + data[offset + i];
    if (!Number.isSafeInteger(value)) return null;
  }
  return value;
}

function asciiAt(data, offset, length) {
  if (!canRead(data, offset, length)) return "";
  let out = "";
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(data[offset + i]);
  }
  return out;
}

function matchesBytes(data, offset, expected) {
  if (!canRead(data, offset, expected.length)) return false;
  for (let i = 0; i < expected.length; i += 1) {
    if (data[offset + i] !== expected[i]) return false;
  }
  return true;
}

function findByte(data, target, start, limit = data.byteLength) {
  const end = Math.min(limit, data.byteLength);
  for (let i = start; i < end; i += 1) {
    if (data[i] === target) return i;
  }
  return -1;
}

function findSubsequence(data, pattern, start = 0, limit = data.byteLength) {
  const end = Math.min(limit, data.byteLength) - pattern.length;
  if (pattern.length === 0 || start > end) return -1;
  outer: for (let i = start; i <= end; i += 1) {
    for (let j = 0; j < pattern.length; j += 1) {
      if (data[i + j] !== pattern[j]) continue outer;
    }
    return i;
  }
  return -1;
}

function sanitizeText(raw, maxLen = MAX_FIELD_LEN) {
  if (typeof raw !== "string") return null;
  let out = "";
  let count = 0;
  for (const ch of raw) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) continue;
    out += ch;
    count += 1;
    if (count >= maxLen) break;
  }
  const trimmed = out.trim();
  return trimmed.length > 0 ? trimmed : null;
}

export function formatByteSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function toUint8Array(input) {
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  return null;
}

// ---------------------------------------------------------------------------
// Container magic bytes & dimension checks
// ---------------------------------------------------------------------------

function readBmffBox(data, offset, limit) {
  if (offset + 8 > limit) return null;
  const size32 = readU32(data, offset, false);
  if (size32 === null) return null;
  const type = asciiAt(data, offset + 4, 4);
  if (size32 === 0) {
    return { type, dataStart: offset + 8, end: limit };
  }
  if (size32 === 1) {
    if (offset + 16 > limit) return null;
    const size64 = readUintBE(data, offset + 8, 8);
    if (size64 === null || size64 < 16 || offset + size64 > limit) return null;
    return { type, dataStart: offset + 16, end: offset + size64 };
  }
  if (size32 < 8 || offset + size32 > limit) return null;
  return { type, dataStart: offset + 8, end: offset + size32 };
}

function isAvifFtyp(data) {
  if (data.byteLength < 16 || asciiAt(data, 4, 4) !== "ftyp") {
    return { match: false, animated: false };
  }
  const ftyp = readBmffBox(data, 0, data.byteLength);
  if (!ftyp || ftyp.end - ftyp.dataStart < 8) {
    return { match: false, animated: false };
  }
  const major = asciiAt(data, ftyp.dataStart, 4);
  let hasAvif = major === "avif";
  let hasAvis = major === "avis";
  for (let cursor = ftyp.dataStart + 8; cursor + 4 <= ftyp.end; cursor += 4) {
    const brand = asciiAt(data, cursor, 4);
    if (brand === "avif") hasAvif = true;
    if (brand === "avis") hasAvis = true;
  }
  return { match: hasAvif || hasAvis, animated: hasAvis };
}

function parsePngDimensions(data) {
  if (data.byteLength < 33 || asciiAt(data, 12, 4) !== "IHDR") {
    return { code: "malformed", message: "That PNG file looks incomplete or damaged." };
  }
  const width = readU32(data, 16, false);
  const height = readU32(data, 20, false);
  if (width === null || height === null) {
    return { code: "malformed", message: "Could not read PNG dimensions." };
  }
  let offset = 8;
  let animated = false;
  let chunks = 0;
  while (offset + 12 <= data.byteLength && chunks < MAX_CONTAINER_ITEMS) {
    const length = readU32(data, offset, false);
    if (length === null || length > data.byteLength - offset - 12) {
      return { code: "malformed", message: "That PNG file looks truncated or damaged." };
    }
    const type = asciiAt(data, offset + 4, 4);
    if (type === "acTL") animated = true;
    if (type === "IDAT" || type === "IEND") break;
    offset += 12 + length;
    chunks += 1;
  }
  return { width, height, animated };
}

function parseJpegDimensions(data) {
  let offset = 2;
  let steps = 0;
  while (offset + 4 <= data.byteLength && steps < MAX_CONTAINER_ITEMS) {
    if (data[offset] !== 0xff) {
      return { code: "malformed", message: "That JPEG file looks damaged." };
    }
    let marker = data[offset + 1];
    while (marker === 0xff && offset + 2 < data.byteLength) {
      offset += 1;
      marker = data[offset + 1];
    }
    if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      offset += 2;
      steps += 1;
      continue;
    }
    if (marker === 0xd9 || marker === 0xda) break;
    if (offset + 4 > data.byteLength) break;
    const segmentLength = readU16(data, offset + 2, false);
    if (segmentLength === null || segmentLength < 2) {
      return { code: "malformed", message: "That JPEG file looks damaged." };
    }
    const isSof =
      marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSof) {
      if (offset + 9 > data.byteLength) {
        return { code: "malformed", message: "That JPEG file looks incomplete." };
      }
      const height = readU16(data, offset + 5, false);
      const width = readU16(data, offset + 7, false);
      if (width === null || height === null) {
        return { code: "malformed", message: "Could not read JPEG dimensions." };
      }
      return { width, height, animated: false };
    }
    if (offset + 2 + segmentLength > data.byteLength) {
      return { code: "malformed", message: "That JPEG file looks truncated or damaged." };
    }
    offset += 2 + segmentLength;
    steps += 1;
  }
  return { code: "malformed", message: "Could not read JPEG dimensions." };
}

function parseWebpDimensions(data) {
  if (data.byteLength < 30) {
    return { code: "malformed", message: "That WebP file looks incomplete." };
  }
  const declaredSize = readU32(data, 4, true);
  if (declaredSize === null || declaredSize + 8 > data.byteLength + 1) {
    return { code: "malformed", message: "That WebP file looks truncated or damaged." };
  }
  let offset = 12;
  let animated = false;
  let width = 0;
  let height = 0;
  let chunks = 0;
  while (offset + 8 <= data.byteLength && chunks < 64) {
    const type = asciiAt(data, offset, 4);
    const size = readU32(data, offset + 4, true);
    if (size === null || size > data.byteLength - offset - 8) {
      return { code: "malformed", message: "That WebP file looks damaged." };
    }
    const body = offset + 8;
    if (type === "VP8X" && size >= 10) {
      animated = (data[body] & 0x02) !== 0;
      width = 1 + (data[body + 4] | (data[body + 5] << 8) | (data[body + 6] << 16));
      height = 1 + (data[body + 7] | (data[body + 8] << 8) | (data[body + 9] << 16));
    } else if (type === "ANIM") {
      animated = true;
    } else if (type === "VP8 " && size >= 10) {
      if (data[body + 3] === 0x9d && data[body + 4] === 0x01 && data[body + 5] === 0x2a) {
        const w = readU16(data, body + 6, true);
        const h = readU16(data, body + 8, true);
        if (w !== null && h !== null) {
          width = w & 0x3fff;
          height = h & 0x3fff;
        }
      }
    } else if (type === "VP8L" && size >= 5) {
      const b0 = data[body + 1];
      const b1 = data[body + 2];
      const b2 = data[body + 3];
      const b3 = data[body + 4];
      width = 1 + (((b1 & 0x3f) << 8) | b0);
      height = 1 + (((b3 & 0x0f) << 10) | (b2 << 2) | ((b1 & 0xc0) >> 6));
    }
    if (type === "VP8 " || type === "VP8L") break;
    offset += 8 + size + (size % 2);
    chunks += 1;
  }
  if (width === 0 || height === 0) {
    return { code: "malformed", message: "Could not read WebP dimensions." };
  }
  return { width, height, animated };
}

function parseAvifDimensions(data, animatedFromBrand) {
  let width = 0;
  let height = 0;
  let rotated90 = false;
  let animated = animatedFromBrand;
  let boxesSeen = 0;

  function scanBoxes(start, end, depth) {
    if (depth > 8) return true;
    let cursor = start;
    while (cursor < end && boxesSeen < MAX_BMFF_BOXES) {
      const box = readBmffBox(data, cursor, end);
      if (!box) return false;
      boxesSeen += 1;
      if (box.type === "moov") {
        animated = true;
      } else if (box.type === "meta") {
        if (box.dataStart + 4 > box.end) return false;
        if (!scanBoxes(box.dataStart + 4, box.end, depth + 1)) return false;
      } else if (box.type === "iprp" || box.type === "ipco") {
        if (!scanBoxes(box.dataStart, box.end, depth + 1)) return false;
      } else if (box.type === "ispe") {
        if (box.dataStart + 12 > box.end) return false;
        const w = readU32(data, box.dataStart + 4, false) ?? 0;
        const h = readU32(data, box.dataStart + 8, false) ?? 0;
        if (w * h > width * height) {
          width = w;
          height = h;
        }
      } else if (box.type === "irot" && box.dataStart + 1 <= box.end) {
        const angle = data[box.dataStart] & 0x03;
        if (angle === 1 || angle === 3) rotated90 = true;
      }
      cursor = box.end;
    }
    return true;
  }

  if (!scanBoxes(0, data.byteLength, 0)) {
    return { code: "malformed", message: "That AVIF file looks damaged." };
  }
  if (width === 0 || height === 0) {
    return { code: "malformed", message: "Could not read AVIF dimensions." };
  }
  return rotated90 ? { width: height, height: width, animated } : { width, height, animated };
}

function isSvgPrefix(data) {
  let start = 0;
  if (data.byteLength >= 3 && data[0] === 0xef && data[1] === 0xbb && data[2] === 0xbf) {
    start = 3;
  }
  const end = Math.min(data.byteLength, start + 512);
  if (start >= end) return false;
  let text = "";
  for (let i = start; i < end; i += 1) {
    const byte = data[i];
    if (byte === 0x00) return false;
    text += String.fromCharCode(byte);
  }
  const trimmed = text.trimStart().toLowerCase();
  if (!trimmed.startsWith("<")) return false;
  if (trimmed.startsWith("<html") || trimmed.startsWith("<!doctype html")) return false;
  if (/^<svg(?:[\s>/]|$)/.test(trimmed) || trimmed.startsWith("<!doctype svg")) return true;
  if (
    trimmed.startsWith("<?xml") ||
    trimmed.startsWith("<!doctype") ||
    trimmed.startsWith("<!--")
  ) {
    return (
      /<svg(?:[\s>/]|$)/.test(trimmed) ||
      trimmed.includes("<!doctype svg") ||
      trimmed.includes("image/svg+xml")
    );
  }
  return false;
}

function detectUnsupportedFormat(data) {
  const first6 = asciiAt(data, 0, 6);
  if (first6 === "GIF87a" || first6 === "GIF89a") {
    return {
      format: "gif",
      label: "GIF",
      message:
        "GIF images aren't supported. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
      tip: "Save a single frame as PNG or JPEG to inspect it.",
    };
  }
  if (asciiAt(data, 0, 5) === "%PDF-") {
    return {
      format: "pdf",
      label: "PDF",
      message:
        "PDF documents aren't supported. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
      tip: "Export the image from the PDF as PNG or JPEG first.",
    };
  }
  if (matchesBytes(data, 0, [0x1a, 0x45, 0xdf, 0xa3])) {
    return {
      format: "video",
      label: "Video",
      message:
        "Video files aren't supported. Quick inspect only checks still JPEG, PNG, WebP, and AVIF images.",
      tip: "Save a still frame as PNG or JPEG to inspect it.",
    };
  }
  if (data.byteLength >= 12 && asciiAt(data, 4, 4) === "ftyp") {
    const ftyp = readBmffBox(data, 0, data.byteLength);
    const dataStart = ftyp ? ftyp.dataStart : 8;
    const scanEnd = ftyp
      ? Math.min(ftyp.end, ftyp.dataStart + 256)
      : Math.min(data.byteLength, 264);
    if (scanEnd - dataStart >= 4) {
      const brands = [asciiAt(data, dataStart, 4)];
      for (let cursor = dataStart + 8; cursor + 4 <= scanEnd; cursor += 4) {
        brands.push(asciiAt(data, cursor, 4));
      }
      if (!brands.some((b) => b === "avif" || b === "avis")) {
        if (brands.some((b) => HEIC_BRANDS.has(b))) {
          return {
            format: "heic",
            label: "HEIC/HEIF",
            message:
              "Apple HEIC/HEIF photos aren't supported here yet. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
            tip: "Export as JPEG or PNG without re-editing if possible, or check on the device.",
          };
        }
        if (brands.some((b) => b === "qt  " || MP4_VIDEO_BRANDS.has(b))) {
          return {
            format: "video",
            label: "Video",
            message:
              "Video files aren't supported. Quick inspect only checks still JPEG, PNG, WebP, and AVIF images.",
            tip: "Save a still frame as PNG or JPEG to inspect it.",
          };
        }
      }
    }
  }
  if (
    matchesBytes(data, 0, [0x49, 0x49, 0x2a, 0x00]) ||
    matchesBytes(data, 0, [0x4d, 0x4d, 0x00, 0x2a]) ||
    matchesBytes(data, 0, [0x49, 0x49, 0x2b, 0x00]) ||
    matchesBytes(data, 0, [0x4d, 0x4d, 0x00, 0x2b])
  ) {
    return {
      format: "tiff",
      label: "TIFF",
      message:
        "TIFF images aren't supported. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
      tip: "Export a copy as PNG or JPEG to inspect it.",
    };
  }
  if (
    data.byteLength >= 18 &&
    asciiAt(data, 0, 2) === "BM" &&
    VALID_BMP_DIB_SIZES.has(readU32(data, 14, true))
  ) {
    return {
      format: "bmp",
      label: "BMP",
      message:
        "BMP images aren't supported. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
      tip: "Save a copy as PNG or JPEG to inspect it.",
    };
  }
  if (isSvgPrefix(data)) {
    return {
      format: "svg",
      label: "SVG",
      message:
        "SVG vector graphics aren't supported. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
      tip: "SVG files are vector drawings rather than raster photos.",
    };
  }
  return null;
}

function validateContainer(data) {
  if (data.byteLength === 0) {
    return {
      ok: false,
      error: { code: "empty", message: "That file is empty.", detectedFormat: null, tip: null },
    };
  }
  if (data.byteLength > MAX_BYTES) {
    return {
      ok: false,
      error: {
        code: "too_large",
        message: "That image exceeds the 10 MB quick-inspect limit.",
        detectedFormat: null,
        tip: "Use a smaller file or check it in the full Slop Check web app.",
      },
    };
  }

  let parsed;
  let format;
  let mime;

  if (matchesBytes(data, 0, PNG_SIGNATURE)) {
    parsed = parsePngDimensions(data);
    format = "png";
    mime = "image/png";
  } else if (matchesBytes(data, 0, [0xff, 0xd8, 0xff])) {
    parsed = parseJpegDimensions(data);
    format = "jpeg";
    mime = "image/jpeg";
  } else if (asciiAt(data, 0, 4) === "RIFF" && asciiAt(data, 8, 4) === "WEBP") {
    parsed = parseWebpDimensions(data);
    format = "webp";
    mime = "image/webp";
  } else {
    const avifCheck = isAvifFtyp(data);
    if (avifCheck.match) {
      parsed = parseAvifDimensions(data, avifCheck.animated);
      format = "avif";
      mime = "image/avif";
    } else {
      const unsupported = detectUnsupportedFormat(data);
      if (unsupported) {
        return {
          ok: false,
          error: {
            code: "unsupported",
            message: unsupported.message,
            detectedFormat: unsupported.format,
            formatLabel: unsupported.label,
            tip: unsupported.tip,
          },
        };
      }
      return {
        ok: false,
        error: {
          code: "unsupported",
          message:
            "Unsupported file type. Quick inspect supports still JPEG, PNG, WebP, and AVIF images.",
          detectedFormat: null,
          formatLabel: null,
          tip: null,
        },
      };
    }
  }

  if ("code" in parsed) {
    return {
      ok: false,
      error: { code: parsed.code, message: parsed.message, detectedFormat: null, tip: null },
    };
  }
  if (parsed.animated) {
    return {
      ok: false,
      error: {
        code: "animation",
        message: "Animated images aren't supported yet. Quick inspect checks still images only.",
        detectedFormat: null,
        tip: null,
      },
    };
  }
  if (
    !Number.isInteger(parsed.width) ||
    !Number.isInteger(parsed.height) ||
    parsed.width <= 0 ||
    parsed.height <= 0
  ) {
    return {
      ok: false,
      error: {
        code: "malformed",
        message: "Could not read valid image dimensions.",
        detectedFormat: null,
        tip: null,
      },
    };
  }
  if (parsed.width > MAX_SIDE || parsed.height > MAX_SIDE) {
    return {
      ok: false,
      error: {
        code: "dimensions",
        message: "That image exceeds the 16,384 px side limit.",
        detectedFormat: null,
        tip: null,
      },
    };
  }
  if (parsed.width * parsed.height > MAX_PIXELS) {
    return {
      ok: false,
      error: {
        code: "dimensions",
        message: "That image exceeds the 40 million pixel limit.",
        detectedFormat: null,
        tip: null,
      },
    };
  }
  return {
    ok: true,
    info: { format, mime, width: parsed.width, height: parsed.height, bytes: data.byteLength },
  };
}

// ---------------------------------------------------------------------------
// Bounded decompression helper (PNG zTXt / compressed iTXt)
// ---------------------------------------------------------------------------

async function inflateBounded(compressed, maxBytes) {
  if (typeof DecompressionStream !== "function" || typeof Response !== "function") {
    return { data: null, exceeded: false, failed: true };
  }
  try {
    const copy = new Uint8Array(compressed.byteLength);
    copy.set(compressed);
    const body = new Response(copy.buffer).body;
    if (!body) return { data: null, exceeded: false, failed: true };
    const reader = body.pipeThrough(new DecompressionStream("deflate")).getReader();
    const chunks = [];
    let total = 0;
    try {
      while (true) {
        const next = await reader.read();
        if (next.done) break;
        const chunk = next.value;
        if (total + chunk.byteLength > maxBytes) {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancellation noise when hitting limit.
          }
          return { data: null, exceeded: true, failed: false };
        }
        chunks.push(chunk);
        total += chunk.byteLength;
      }
    } finally {
      reader.releaseLock();
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { data: merged, exceeded: false, failed: false };
  } catch {
    return { data: null, exceeded: false, failed: true };
  }
}

// ---------------------------------------------------------------------------
// Signal extraction state & classification helpers
// ---------------------------------------------------------------------------

/**
 * @typedef {{
 *   id: string;
 *   kind: "c2pa" | "ai-metadata" | "iptc" | "camera" | "software" | "privacy" | "format";
 *   tone: "ai" | "caution" | "neutral" | "info";
 *   label: string;
 *   detail: string;
 *   field: string | null;
 * }} QuickInspectClue
 *
 * @typedef {{
 *   code: string;
 *   category: "ai-generation" | "ai-edit" | "capture" | "other";
 *   label: string;
 * }} QuickInspectDigitalSource
 *
 * @typedef {{
 *   c2paContainer: string | null;
 *   cameraMake: string | null;
 *   cameraModel: string | null;
 *   software: string[];
 *   softwareSeen: Set<string>;
 *   digitalSourceType: QuickInspectDigitalSource | null;
 *   gpsPresent: boolean;
 *   redactedFieldCount: number;
 *   hasAiClue: boolean;
 *   hasEditOrCameraClue: boolean;
 *   clues: QuickInspectClue[];
 *   clueIds: Set<string>;
 *   limitations: string[];
 *   cumulativeMetadataBytes: number;
 * }} QuickInspectContext
 */

/** @returns {QuickInspectContext} */
function createContext() {
  return {
    c2paContainer: null,
    cameraMake: null,
    cameraModel: null,
    software: [],
    softwareSeen: new Set(),
    digitalSourceType: null,
    gpsPresent: false,
    redactedFieldCount: 0,
    hasAiClue: false,
    hasEditOrCameraClue: false,
    clues: [],
    clueIds: new Set(),
    limitations: [],
    cumulativeMetadataBytes: 0,
  };
}

function addLimitation(ctx, message) {
  if (!ctx.limitations.includes(message)) {
    ctx.limitations.push(message);
  }
}

function accountMetadataBytes(ctx, byteLength) {
  if (byteLength > FIELD_LIMIT) {
    addLimitation(ctx, "A metadata field exceeded the 1 MiB safety limit and was skipped.");
    return false;
  }
  if (ctx.cumulativeMetadataBytes + byteLength > TOTAL_METADATA_LIMIT) {
    addLimitation(
      ctx,
      "Cumulative metadata exceeded the 4 MiB safety limit; remaining fields were skipped.",
    );
    return false;
  }
  ctx.cumulativeMetadataBytes += byteLength;
  return true;
}

function addClue(ctx, clue) {
  if (ctx.clues.length >= MAX_CLUES || ctx.clueIds.has(clue.id)) return;
  ctx.clueIds.add(clue.id);
  ctx.clues.push(clue);
}

function recordC2pa(ctx, container) {
  if (ctx.c2paContainer === null) {
    ctx.c2paContainer = container;
  }
}

function recordGpsPresence(ctx, field) {
  if (!ctx.gpsPresent) {
    ctx.gpsPresent = true;
    ctx.redactedFieldCount += 1;
    addClue(ctx, {
      id: "privacy-gps",
      kind: "privacy",
      tone: "info",
      label: "GPS location metadata present",
      detail: "Location tags are embedded in this image (coordinates redacted for privacy).",
      field,
    });
  }
}

function classifyToolString(ctx, sourceField, rawValue) {
  const value = sanitizeText(rawValue);
  if (!value) return;
  const key = value.toLowerCase();
  if (!ctx.softwareSeen.has(key)) {
    ctx.softwareSeen.add(key);
    ctx.software.push(value);
  }
  if (AI_TOOL_RE.test(value)) {
    ctx.hasAiClue = true;
    addClue(ctx, {
      id: `ai-tool:${key}`,
      kind: "ai-metadata",
      tone: "ai",
      label: `AI tool mentioned: ${value}`,
      detail:
        "Unsigned file metadata names an AI image generator. Metadata is easy to edit — treat as a clue, not proof.",
      field: sourceField,
    });
  } else if (EDIT_TOOL_RE.test(value)) {
    ctx.hasEditOrCameraClue = true;
    addClue(ctx, {
      id: `edit-tool:${key}`,
      kind: "software",
      tone: "neutral",
      label: `Editing software: ${value}`,
      detail:
        "Unsigned metadata mentions an editing app. Editing alone does not indicate AI generation.",
      field: sourceField,
    });
  } else {
    addClue(ctx, {
      id: `software:${key}`,
      kind: "software",
      tone: "neutral",
      label: `Software tag: ${value}`,
      detail: "Unsigned software name found in file metadata.",
      field: sourceField,
    });
  }
}

function classifyDigitalSourceType(ctx, sourceField, rawValue) {
  const value = sanitizeText(rawValue, 200);
  if (!value) return;
  const code = value.includes("/") ? value.slice(value.lastIndexOf("/") + 1) : value;
  if (/\btrainedAlgorithmicMedia\b/i.test(value)) {
    ctx.hasAiClue = true;
    ctx.digitalSourceType = {
      code,
      category: "ai-generation",
      label: "IPTC DigitalSourceType: AI-generated (trainedAlgorithmicMedia)",
    };
    addClue(ctx, {
      id: "iptc-dst-ai-gen",
      kind: "iptc",
      tone: "ai",
      label: "IPTC tag declares AI generation",
      detail:
        "Unsigned IPTC DigitalSourceType is set to trainedAlgorithmicMedia. Editable clue, not cryptographic proof.",
      field: sourceField,
    });
  } else if (/\b(?:compositeWithTrainedAlgorithmicMedia|algorithmicallyEnhanced)\b/i.test(value)) {
    ctx.hasAiClue = true;
    ctx.digitalSourceType = {
      code,
      category: "ai-edit",
      label: `IPTC DigitalSourceType: AI-assisted edit (${code})`,
    };
    addClue(ctx, {
      id: "iptc-dst-ai-edit",
      kind: "iptc",
      tone: "ai",
      label: "IPTC tag declares AI-assisted editing",
      detail: `Unsigned IPTC DigitalSourceType (${code}) indicates AI-assisted editing. Editable clue, not proof.`,
      field: sourceField,
    });
  } else if (/\b(?:digitalCapture|computationalCapture|compositeCapture)\b/i.test(value)) {
    ctx.hasEditOrCameraClue = true;
    ctx.digitalSourceType = {
      code,
      category: "capture",
      label: `IPTC DigitalSourceType: Camera/device capture (${code})`,
    };
    addClue(ctx, {
      id: "iptc-dst-capture",
      kind: "iptc",
      tone: "neutral",
      label: "IPTC tag declares camera capture",
      detail: `Unsigned IPTC DigitalSourceType (${code}) declares camera/device capture. Editable metadata, not cryptographic proof.`,
      field: sourceField,
    });
  }
}

function classifyIptcCreditOrSource(ctx, sourceField, rawValue) {
  const value = sanitizeText(rawValue, 200);
  if (!value) return;
  if (IPTC_AI_EDIT_RE.test(value)) {
    ctx.hasAiClue = true;
    addClue(ctx, {
      id: `iptc-credit-edit:${sourceField}`,
      kind: "iptc",
      tone: "ai",
      label: "IPTC Credit/Source notes AI editing",
      detail: `Unsigned ${sourceField} mentions AI-assisted editing. Editable clue, not proof.`,
      field: sourceField,
    });
  } else if (IPTC_AI_GEN_RE.test(value)) {
    ctx.hasAiClue = true;
    addClue(ctx, {
      id: `iptc-credit-gen:${sourceField}`,
      kind: "iptc",
      tone: "ai",
      label: "IPTC Credit/Source notes AI generation",
      detail: `Unsigned ${sourceField} declares AI generation. Editable clue, not proof.`,
      field: sourceField,
    });
  }
}

// ---------------------------------------------------------------------------
// Heuristic structure detectors for prompt-bearing fields (values redacted)
// ---------------------------------------------------------------------------

function looksLikeComfyUiGraph(rawBytes) {
  const sample = textDecoder.decode(
    rawBytes.subarray(0, Math.min(rawBytes.byteLength, STRUCTURAL_SNIPPET_LIMIT)),
  );
  return /^\s*\{/.test(sample) && /"class_type"\s*:/.test(sample) && /"inputs"\s*:/.test(sample);
}

function looksLikeNovelAiComment(rawBytes) {
  const sample = textDecoder.decode(
    rawBytes.subarray(0, Math.min(rawBytes.byteLength, STRUCTURAL_SNIPPET_LIMIT)),
  );
  return (
    /^\s*\{/.test(sample) &&
    /"uc"\s*:/.test(sample) &&
    /"steps"\s*:/.test(sample) &&
    /"sampler"\s*:/.test(sample) &&
    /"scale"\s*:/.test(sample)
  );
}

function looksLikeMidjourneyDescription(rawBytes) {
  const slice =
    rawBytes.byteLength <= STRUCTURAL_SNIPPET_LIMIT
      ? rawBytes
      : rawBytes.subarray(rawBytes.byteLength - STRUCTURAL_SNIPPET_LIMIT);
  return MIDJOURNEY_JOB_ID_RE.test(textDecoder.decode(slice));
}

function decodeUserCommentSnippet(raw, littleEndian) {
  const sample = raw.subarray(0, Math.min(raw.byteLength, 16 * 1024));
  if (sample.byteLength >= 8) {
    const header = asciiAt(sample, 0, 8);
    if (header.startsWith("ASCII")) {
      return textDecoder.decode(sample.subarray(8));
    }
    if (header.startsWith("UNICODE")) {
      const payload = sample.subarray(8);
      let evenZeros = 0;
      let oddZeros = 0;
      const pairs = Math.min(Math.floor(payload.byteLength / 2), 64);
      for (let i = 0; i < pairs; i += 1) {
        if (payload[i * 2] === 0) evenZeros += 1;
        if (payload[i * 2 + 1] === 0) oddZeros += 1;
      }
      const utf16Be = evenZeros > oddZeros || (!littleEndian && evenZeros === oddZeros);
      try {
        return new TextDecoder(utf16Be ? "utf-16be" : "utf-16le").decode(payload);
      } catch {
        return textDecoder.decode(payload);
      }
    }
  }
  return textDecoder.decode(sample);
}

function looksLikeAiUserComment(raw, littleEndian) {
  const text = decodeUserCommentSnippet(raw, littleEndian);
  const a1111 =
    /\bSteps:\s*\d+/i.test(text) &&
    /\b(?:Sampler|CFG scale|Schedule type|Seed|Model hash):/i.test(text);
  const comfy = /"class_type"\s*:/.test(text) && /"inputs"\s*:/.test(text);
  return a1111 || comfy;
}

// ---------------------------------------------------------------------------
// EXIF TIFF scanner (Make, Model, Software, AI UserComment/Desc, GPS presence ONLY)
// ---------------------------------------------------------------------------

function readExifAscii(tiff, entryOffset, le, count) {
  if (count === 0 || count > 2048) return null;
  let slice;
  if (count <= 4) {
    slice = tiff.subarray(entryOffset + 8, entryOffset + 8 + count);
  } else {
    const valOffset = readU32(tiff, entryOffset + 8, le);
    if (valOffset === null || !canRead(tiff, valOffset, count)) return null;
    slice = tiff.subarray(valOffset, valOffset + count);
  }
  return sanitizeText(textDecoder.decode(slice));
}

function scanExifSubIfd(ctx, sourcePrefix, tiff, exifIfdOffset, le) {
  if (!canRead(tiff, exifIfdOffset, 2)) return;
  const count = readU16(tiff, exifIfdOffset, le) ?? 0;
  const start = exifIfdOffset + 2;
  const maxEntries = Math.min(count, Math.floor((tiff.byteLength - start) / 12), 256);
  for (let i = 0; i < maxEntries; i += 1) {
    const entry = start + i * 12;
    const tag = readU16(tiff, entry, le);
    if (tag !== 0x9286) continue; // UserComment
    const type = readU16(tiff, entry + 2, le);
    const byteCount = readU32(tiff, entry + 4, le);
    if ((type !== 7 && type !== 2) || byteCount === null || byteCount < 16) continue;
    if (byteCount > FIELD_LIMIT) {
      addLimitation(ctx, "An EXIF UserComment exceeded 1 MiB and was skipped.");
      continue;
    }
    const valOffset = readU32(tiff, entry + 8, le);
    if (valOffset === null || !canRead(tiff, valOffset, byteCount)) continue;
    const raw = tiff.subarray(valOffset, valOffset + byteCount);
    if (looksLikeAiUserComment(raw, le)) {
      ctx.hasAiClue = true;
      ctx.redactedFieldCount += 1;
      addClue(ctx, {
        id: `${sourcePrefix}:usercomment-ai`,
        kind: "ai-metadata",
        tone: "ai",
        label: "AI generation parameters in EXIF UserComment",
        detail:
          "EXIF UserComment matches AI generator settings (contents redacted). Unsigned clue, not proof.",
        field: `${sourcePrefix}:UserComment`,
      });
    }
  }
}

function scanTiffExif(ctx, sourcePrefix, tiff) {
  if (tiff.byteLength < 8) return;
  const le = tiff[0] === 0x49 && tiff[1] === 0x49;
  const be = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!le && !be) return;
  if (readU16(tiff, 2, le) !== 42) return;
  const ifd0 = readU32(tiff, 4, le);
  if (ifd0 === null || !canRead(tiff, ifd0, 2)) return;

  const entryCount = readU16(tiff, ifd0, le) ?? 0;
  const start = ifd0 + 2;
  const maxEntries = Math.min(entryCount, Math.floor((tiff.byteLength - start) / 12), 256);
  let exifSubIfdOffset = null;

  for (let i = 0; i < maxEntries; i += 1) {
    const entry = start + i * 12;
    const tag = readU16(tiff, entry, le);
    const type = readU16(tiff, entry + 2, le);
    const count = readU32(tiff, entry + 4, le) ?? 0;
    if (tag === null || type === null) continue;

    if (tag === 0x010f && type === 2) {
      const make = readExifAscii(tiff, entry, le, count);
      if (make && !ctx.cameraMake) ctx.cameraMake = make;
    } else if (tag === 0x0110 && type === 2) {
      const model = readExifAscii(tiff, entry, le, count);
      if (model && !ctx.cameraModel) ctx.cameraModel = model;
    } else if (tag === 0x0131 && type === 2) {
      const sw = readExifAscii(tiff, entry, le, count);
      if (sw) classifyToolString(ctx, `${sourcePrefix}:Software`, sw);
    } else if (tag === 0x010e && type === 2 && count > 0) {
      if (count <= FIELD_LIMIT) {
        let rawDesc = null;
        if (count <= 4) {
          rawDesc = tiff.subarray(entry + 8, entry + 8 + count);
        } else {
          const valOffset = readU32(tiff, entry + 8, le);
          if (valOffset !== null && canRead(tiff, valOffset, count)) {
            rawDesc = tiff.subarray(valOffset, valOffset + count);
          }
        }
        if (rawDesc && looksLikeMidjourneyDescription(rawDesc)) {
          ctx.hasAiClue = true;
          ctx.redactedFieldCount += 1;
          addClue(ctx, {
            id: `${sourcePrefix}:midjourney-desc`,
            kind: "ai-metadata",
            tone: "ai",
            label: "Midjourney job metadata in EXIF Description",
            detail:
              "EXIF ImageDescription matches a Midjourney Job ID pattern (prompt redacted). Editable clue, not proof.",
            field: `${sourcePrefix}:ImageDescription`,
          });
        }
      }
    } else if (tag === 0x8769 && type === 4 && count === 1) {
      const ptr = readU32(tiff, entry + 8, le);
      if (ptr !== null && ptr !== ifd0 && canRead(tiff, ptr, 2)) {
        exifSubIfdOffset = ptr;
      }
    } else if (tag === 0x8825 && type === 4 && count === 1) {
      // PRIVACY BOUNDARY: Detect GPS IFD presence ONLY — never read coordinate values!
      const gpsPtr = readU32(tiff, entry + 8, le);
      if (gpsPtr !== null && gpsPtr !== ifd0 && canRead(tiff, gpsPtr, 2)) {
        const gpsEntries = readU16(tiff, gpsPtr, le) ?? 0;
        if (gpsEntries >= 2) {
          recordGpsPresence(ctx, `${sourcePrefix}:GPSInfoIFD`);
        }
      }
    }
  }

  if (exifSubIfdOffset !== null) {
    scanExifSubIfd(ctx, sourcePrefix, tiff, exifSubIfdOffset, le);
  }
}

// ---------------------------------------------------------------------------
// Bounded XMP scanner (CreatorTool, IPTC DigitalSourceType, GPS presence ONLY)
// ---------------------------------------------------------------------------

function isXmpNameStart(ch) {
  const code = ch.charCodeAt(0);
  return ch === "_" || (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isXmpNameChar(ch) {
  const code = ch.charCodeAt(0);
  return isXmpNameStart(ch) || (code >= 0x30 && code <= 0x39) || ch === "." || ch === "-";
}

function isXmpWs(ch) {
  return ch === " " || ch === "\t" || ch === "\r" || ch === "\n";
}

function parseXmpName(str, start, end) {
  if (start >= end || !isXmpNameStart(str[start])) return null;
  let cursor = start + 1;
  while (cursor < end && isXmpNameChar(str[cursor])) cursor += 1;
  if (str[cursor] !== ":") return { name: str.slice(start, cursor), end: cursor };
  cursor += 1;
  if (cursor >= end || !isXmpNameStart(str[cursor])) return null;
  cursor += 1;
  while (cursor < end && isXmpNameChar(str[cursor])) cursor += 1;
  if (str[cursor] === ":") return null;
  return { name: str.slice(start, cursor), end: cursor };
}

function findXmpTagEnd(str, start) {
  let quote = null;
  for (let i = start + 1; i < str.length; i += 1) {
    const ch = str[i];
    if (quote !== null) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ">") {
      return i;
    }
  }
  return -1;
}

function parseXmpStartTag(str, start) {
  const end = findXmpTagEnd(str, start);
  if (end < 0) return null;
  const parsedName = parseXmpName(str, start + 1, end);
  if (!parsedName) return null;
  let cursor = parsedName.end;
  const attributes = new Map();
  let selfClosing = false;

  while (cursor < end) {
    while (cursor < end && isXmpWs(str[cursor])) cursor += 1;
    if (cursor === end) break;
    if (str[cursor] === "/") {
      if (cursor !== end - 1) return null;
      selfClosing = true;
      break;
    }
    const attrName = parseXmpName(str, cursor, end);
    if (!attrName) return null;
    cursor = attrName.end;
    while (cursor < end && isXmpWs(str[cursor])) cursor += 1;
    if (str[cursor] !== "=") return null;
    cursor += 1;
    while (cursor < end && isXmpWs(str[cursor])) cursor += 1;
    const quote = str[cursor];
    if (quote !== '"' && quote !== "'") return null;
    const valStart = cursor + 1;
    const valEnd = str.indexOf(quote, valStart);
    if (valEnd < 0 || valEnd > end) return null;
    attributes.set(attrName.name, str.slice(valStart, valEnd));
    cursor = valEnd + 1;
  }

  return { name: parsedName.name, attributes, selfClosing, end: end + 1 };
}

function parseXmpEndTag(str, start) {
  const end = findXmpTagEnd(str, start);
  if (end < 0) return null;
  const parsedName = parseXmpName(str, start + 2, end);
  if (!parsedName) return null;
  return { name: parsedName.name, end: end + 1 };
}

function scanXmpPacket(ctx, sourcePrefix, packetBytes) {
  if (!accountMetadataBytes(ctx, packetBytes.byteLength)) return;
  const packet = textDecoder.decode(packetBytes);
  const scopes = [];
  let cursor = 0;
  let elements = 0;

  while (cursor < packet.length) {
    const tagStart = packet.indexOf("<", cursor);
    if (tagStart < 0) break;

    if (packet.startsWith("<!--", tagStart)) {
      const end = packet.indexOf("-->", tagStart + 4);
      if (end < 0) return;
      cursor = end + 3;
      continue;
    }
    if (packet.startsWith("<![CDATA[", tagStart)) {
      const end = packet.indexOf("]]>", tagStart + 9);
      if (end < 0) return;
      cursor = end + 3;
      continue;
    }
    if (packet.startsWith("<?", tagStart)) {
      const end = packet.indexOf("?>", tagStart + 2);
      if (end < 0) return;
      cursor = end + 2;
      continue;
    }
    if (packet.startsWith("<!", tagStart)) {
      return;
    }
    if (packet.startsWith("</", tagStart)) {
      const endTag = parseXmpEndTag(packet, tagStart);
      if (!endTag) return;
      const top = scopes.pop();
      if (!top || top.name !== endTag.name) return;
      cursor = endTag.end;
      continue;
    }

    const startTag = parseXmpStartTag(packet, tagStart);
    if (!startTag) return;
    if (elements >= MAX_XMP_ELEMENTS || scopes.length >= MAX_XMP_DEPTH) {
      addLimitation(ctx, "XMP metadata hit structural scan limit.");
      return;
    }
    elements += 1;

    const parent = scopes[scopes.length - 1];
    const xmpNs =
      startTag.attributes.get("xmlns:xmp") === XMP_NAMESPACE ||
      (startTag.attributes.get("xmlns:xmp") === undefined && (parent?.xmpNs ?? false));
    const rdfNs =
      startTag.attributes.get("xmlns:rdf") === RDF_NAMESPACE ||
      (startTag.attributes.get("xmlns:rdf") === undefined && (parent?.rdfNs ?? false));
    const iptcPrefixes = new Set(parent?.iptcPrefixes ?? []);
    for (const [k, v] of startTag.attributes.entries()) {
      if (!k.startsWith("xmlns:")) continue;
      const prefix = k.slice(6);
      if (v === IPTC_EXT_NAMESPACE) iptcPrefixes.add(prefix);
      else iptcPrefixes.delete(prefix);
    }

    const isXmpMetaRoot =
      startTag.name === "x:xmpmeta" &&
      scopes.length === 0 &&
      startTag.attributes.get("xmlns:x") === XMP_META_NAMESPACE;
    const isRdfRoot =
      startTag.name === "rdf:RDF" &&
      rdfNs &&
      (scopes.length === 0 || (scopes.length === 1 && parent?.isXmpMetaRoot === true));
    const isDescription = startTag.name === "rdf:Description" && rdfNs;
    const about = startTag.attributes.get("rdf:about");
    const hasResourceId =
      (about !== undefined && about !== "") ||
      startTag.attributes.has("rdf:nodeID") ||
      startTag.attributes.has("rdf:ID");
    const isMainDescription = isDescription && parent?.isRdfRoot === true && !hasResourceId;

    const isIptcDstName = (name) => {
      const colon = name.indexOf(":");
      if (colon <= 0) return false;
      return (
        name.slice(colon + 1) === "DigitalSourceType" && iptcPrefixes.has(name.slice(0, colon))
      );
    };

    // Detect XMP GPS presence ONLY — never read coordinate attribute/element values!
    for (const attrName of startTag.attributes.keys()) {
      if (attrName === "exif:GPSLatitude" || attrName === "exif:GPSLongitude") {
        recordGpsPresence(ctx, `${sourcePrefix}:GPS`);
      }
    }
    if (startTag.name === "exif:GPSLatitude" || startTag.name === "exif:GPSLongitude") {
      recordGpsPresence(ctx, `${sourcePrefix}:GPS`);
    }

    if (isMainDescription && xmpNs && startTag.attributes.has("xmp:CreatorTool")) {
      const val = startTag.attributes.get("xmp:CreatorTool");
      if (val && !val.includes("&")) {
        classifyToolString(ctx, `${sourcePrefix}:xmp:CreatorTool`, val);
      }
    }

    if (isMainDescription && iptcPrefixes.size > 0) {
      for (const [attrName, attrVal] of startTag.attributes.entries()) {
        if (isIptcDstName(attrName) && attrVal && !attrVal.includes("&")) {
          classifyDigitalSourceType(ctx, `${sourcePrefix}:iptcExt:DigitalSourceType`, attrVal);
        }
      }
    }

    if (
      startTag.name === "xmp:CreatorTool" &&
      xmpNs &&
      parent?.isMainDescription &&
      !startTag.selfClosing
    ) {
      const contentEnd = packet.indexOf("<", startTag.end);
      if (contentEnd >= 0) {
        const endTag = parseXmpEndTag(packet, contentEnd);
        if (endTag && endTag.name === "xmp:CreatorTool") {
          const text = packet.slice(startTag.end, contentEnd);
          if (text && !text.includes("&")) {
            classifyToolString(ctx, `${sourcePrefix}:xmp:CreatorTool`, text);
          }
          cursor = endTag.end;
          continue;
        }
      }
    }

    if (parent?.isMainDescription && isIptcDstName(startTag.name)) {
      if (startTag.selfClosing) {
        const res = startTag.attributes.get("rdf:resource");
        if (res && !res.includes("&")) {
          classifyDigitalSourceType(ctx, `${sourcePrefix}:iptcExt:DigitalSourceType`, res);
        }
        cursor = startTag.end;
        continue;
      }
      const contentEnd = packet.indexOf("<", startTag.end);
      if (contentEnd >= 0) {
        const endTag = parseXmpEndTag(packet, contentEnd);
        if (endTag && endTag.name === startTag.name) {
          const text = packet.slice(startTag.end, contentEnd).trim();
          if (text && !text.includes("&")) {
            classifyDigitalSourceType(ctx, `${sourcePrefix}:iptcExt:DigitalSourceType`, text);
          }
          cursor = endTag.end;
          continue;
        }
      }
    }

    if (!startTag.selfClosing) {
      scopes.push({
        name: startTag.name,
        xmpNs,
        rdfNs,
        iptcPrefixes,
        isXmpMetaRoot,
        isRdfRoot,
        isMainDescription,
      });
    }
    cursor = startTag.end;
  }
}

// ---------------------------------------------------------------------------
// Container-specific metadata & C2PA presence scanners
// ---------------------------------------------------------------------------

function handlePngTextField(ctx, keyword, valueBytes) {
  if (!keyword) return;
  const lower = keyword.toLowerCase();
  if (lower === "software" || lower === "generator") {
    if (!accountMetadataBytes(ctx, valueBytes.byteLength)) return;
    classifyToolString(ctx, `png-text:${keyword}`, textDecoder.decode(valueBytes));
    return;
  }
  if (lower in PNG_AI_CHUNK_LABELS) {
    if (!accountMetadataBytes(ctx, valueBytes.byteLength)) return;
    ctx.hasAiClue = true;
    ctx.redactedFieldCount += 1;
    addClue(ctx, {
      id: `png-ai-chunk:${lower}`,
      kind: "ai-metadata",
      tone: "ai",
      label: `PNG ${keyword} chunk detected`,
      detail: `${PNG_AI_CHUNK_LABELS[lower]}. Unsigned metadata can be edited — treat as a clue, not proof.`,
      field: `png-text:${keyword}`,
    });
    return;
  }
  if (lower === "prompt") {
    if (!accountMetadataBytes(ctx, valueBytes.byteLength)) return;
    ctx.hasAiClue = true;
    ctx.redactedFieldCount += 1;
    const isComfy = looksLikeComfyUiGraph(valueBytes);
    addClue(ctx, {
      id: "png-ai-chunk:prompt",
      kind: "ai-metadata",
      tone: "ai",
      label: isComfy ? "ComfyUI prompt graph in PNG metadata" : "PNG prompt chunk detected",
      detail: isComfy
        ? "File contains a ComfyUI-style prompt graph (contents redacted). Unsigned clue, not proof."
        : "File contains a PNG prompt text chunk (contents redacted). Unsigned clue, not proof.",
      field: "png-text:prompt",
    });
    return;
  }
  if (lower === "comment") {
    if (!accountMetadataBytes(ctx, valueBytes.byteLength)) return;
    if (looksLikeNovelAiComment(valueBytes)) {
      ctx.hasAiClue = true;
      ctx.redactedFieldCount += 1;
      addClue(ctx, {
        id: "png-ai-chunk:comment-novelai",
        kind: "ai-metadata",
        tone: "ai",
        label: "NovelAI generation parameters in PNG Comment",
        detail:
          "PNG Comment chunk matches NovelAI generation JSON (contents redacted). Unsigned clue, not proof.",
        field: "png-text:Comment",
      });
    } else if (valueBytes.byteLength > 0) {
      ctx.redactedFieldCount += 1;
    }
    return;
  }
  if (lower === "description") {
    if (!accountMetadataBytes(ctx, valueBytes.byteLength)) return;
    if (looksLikeMidjourneyDescription(valueBytes)) {
      ctx.hasAiClue = true;
      ctx.redactedFieldCount += 1;
      addClue(ctx, {
        id: "png-ai-chunk:description-mj",
        kind: "ai-metadata",
        tone: "ai",
        label: "Midjourney job metadata in PNG Description",
        detail:
          "PNG Description chunk matches a Midjourney Job ID pattern (prompt redacted). Unsigned clue, not proof.",
        field: "png-text:Description",
      });
    }
  }
}

function isInterestingPngKeyword(keyword) {
  if (!keyword) return false;
  if (keyword === PNG_XMP_KEYWORD) return true;
  const lower = keyword.toLowerCase();
  return (
    lower === "software" ||
    lower === "generator" ||
    lower === "prompt" ||
    lower === "comment" ||
    lower === "description" ||
    lower in PNG_AI_CHUNK_LABELS
  );
}

async function inspectPng(ctx, data) {
  let offset = 8;
  let chunks = 0;
  while (offset + 12 <= data.byteLength && chunks < MAX_CONTAINER_ITEMS) {
    const length = readU32(data, offset, false);
    if (length === null || length > data.byteLength - offset - 12) break;
    const type = asciiAt(data, offset + 4, 4);
    const body = data.subarray(offset + 8, offset + 8 + length);

    if (type === "caBX" && body.byteLength > 0) {
      recordC2pa(ctx, "png:caBX");
    } else if (type === "eXIf") {
      scanTiffExif(ctx, "png-exif", body);
    } else if (type === "tEXt") {
      const sep = findByte(body, 0, 0);
      if (sep > 0 && sep <= 1024) {
        const keyword = textDecoder.decode(body.subarray(0, sep));
        if (isInterestingPngKeyword(keyword)) {
          handlePngTextField(ctx, keyword, body.subarray(sep + 1));
        }
      }
    } else if (type === "zTXt") {
      const sep = findByte(body, 0, 0);
      if (sep > 0 && sep <= 1024 && sep + 2 <= body.byteLength && body[sep + 1] === 0) {
        const keyword = textDecoder.decode(body.subarray(0, sep));
        if (isInterestingPngKeyword(keyword)) {
          const remaining = Math.min(
            FIELD_LIMIT,
            TOTAL_METADATA_LIMIT - ctx.cumulativeMetadataBytes,
          );
          if (remaining > 0) {
            const inflated = await inflateBounded(body.subarray(sep + 2), remaining);
            if (inflated.data) handlePngTextField(ctx, keyword, inflated.data);
            else if (inflated.exceeded)
              addLimitation(ctx, "A compressed PNG text chunk exceeded safety limits.");
          }
        }
      }
    } else if (type === "iTXt") {
      const kwEnd = findByte(body, 0, 0);
      if (kwEnd > 0 && kwEnd <= 1024 && kwEnd + 3 <= body.byteLength) {
        const keyword = textDecoder.decode(body.subarray(0, kwEnd));
        const compFlag = body[kwEnd + 1];
        const compMethod = body[kwEnd + 2];
        const langEnd = findByte(body, 0, kwEnd + 3);
        const transEnd = langEnd >= 0 ? findByte(body, 0, langEnd + 1) : -1;
        if (transEnd >= 0 && isInterestingPngKeyword(keyword) && compMethod === 0) {
          let payload = body.subarray(transEnd + 1);
          if (compFlag === 1) {
            const remaining = Math.min(
              FIELD_LIMIT,
              TOTAL_METADATA_LIMIT - ctx.cumulativeMetadataBytes,
            );
            if (remaining > 0) {
              const inflated = await inflateBounded(payload, remaining);
              payload = inflated.data;
              if (inflated.exceeded)
                addLimitation(ctx, "A compressed PNG iTXt chunk exceeded safety limits.");
            } else {
              payload = null;
            }
          }
          if (payload) {
            if (keyword === PNG_XMP_KEYWORD) {
              scanXmpPacket(ctx, "png-xmp", payload);
            } else {
              handlePngTextField(ctx, keyword, payload);
            }
          }
        }
      }
    }

    offset += 12 + length;
    chunks += 1;
    if (type === "IEND") break;
  }
}

function hasJumbfC2paMarker(segment) {
  const jumbBytes = [0x6a, 0x75, 0x6d, 0x62]; // "jumb"
  const c2paBytes = [0x63, 0x32, 0x70, 0x61]; // "c2pa"
  const jumdBytes = [0x6a, 0x75, 0x6d, 0x64]; // "jumd"
  const hasJumb =
    findSubsequence(segment, jumbBytes) >= 0 || findSubsequence(segment, jumdBytes) >= 0;
  const hasC2pa =
    findSubsequence(segment, c2paBytes) >= 0 ||
    findSubsequence(segment, C2PA_JUMBF_UUID) >= 0 ||
    findSubsequence(segment, C2PA_STORE_UUID) >= 0;
  return hasJumb && hasC2pa;
}

function parseJpegApp13Iptc(ctx, segment) {
  let cursor = 0;
  let blocks = 0;
  while (cursor + 4 <= segment.byteLength && blocks < 256) {
    if (!matchesBytes(segment, cursor, EIGHT_BIM_SIGNATURE)) break;
    blocks += 1;
    if (!canRead(segment, cursor, 8)) break;
    const resourceId = readU16(segment, cursor + 4, false);
    const nameLen = segment[cursor + 6];
    const nameFieldLen = (nameLen + 2) & ~1;
    const sizeOffset = cursor + 6 + nameFieldLen;
    const resourceSize = readU32(segment, sizeOffset, false);
    const dataOffset = sizeOffset + 4;
    if (resourceSize === null || !canRead(segment, dataOffset, resourceSize)) break;
    if (resourceId === 0x0404) {
      const block = segment.subarray(dataOffset, dataOffset + resourceSize);
      if (accountMetadataBytes(ctx, block.byteLength)) {
        let pos = 0;
        let datasets = 0;
        while (pos + 5 <= block.byteLength && datasets < 512) {
          if (block[pos] !== 0x1c) break;
          datasets += 1;
          const record = block[pos + 1];
          const dataset = block[pos + 2];
          const sizeField = readU16(block, pos + 3, false);
          if (sizeField === null) break;
          pos += 5;
          let dataLen;
          if ((sizeField & 0x8000) === 0) {
            dataLen = sizeField;
          } else {
            const extBytes = sizeField & 0x7fff;
            if (extBytes === 0 || extBytes > 4 || !canRead(block, pos, extBytes)) break;
            dataLen = readUintBE(block, pos, extBytes);
            pos += extBytes;
          }
          if (dataLen === null || !canRead(block, pos, dataLen)) break;
          const payload = block.subarray(pos, pos + dataLen);
          pos += dataLen;
          if (record === 2 && (dataset === 110 || dataset === 115)) {
            const field = dataset === 110 ? "jpeg-iptc:Credit" : "jpeg-iptc:Source";
            classifyIptcCreditOrSource(ctx, field, textDecoder.decode(payload));
          }
        }
      }
    }
    cursor = dataOffset + resourceSize + (resourceSize & 1);
  }
}

function inspectJpeg(ctx, data) {
  let offset = 2;
  let segments = 0;
  while (offset < data.byteLength && segments < MAX_CONTAINER_ITEMS) {
    segments += 1;
    if (data[offset] !== 0xff) break;
    while (offset < data.byteLength && data[offset] === 0xff) offset += 1;
    if (offset >= data.byteLength) break;
    const marker = data[offset];
    offset += 1;
    if (marker === 0x00 || marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    const segmentLength = readU16(data, offset, false);
    if (segmentLength === null || segmentLength < 2 || !canRead(data, offset, segmentLength)) break;
    const body = data.subarray(offset + 2, offset + segmentLength);

    if (marker === 0xe1) {
      if (matchesBytes(body, 0, EXIF_HEADER) && body.byteLength >= 14) {
        scanTiffExif(ctx, "jpeg-exif", body.subarray(6));
      } else if (matchesBytes(body, 0, XMP_JPEG_HEADER)) {
        scanXmpPacket(ctx, "jpeg-xmp", body.subarray(XMP_JPEG_HEADER.length));
      }
    } else if (marker === 0xeb) {
      // APP11 — JUMBF / C2PA Content Credentials
      if (hasJumbfC2paMarker(body)) {
        recordC2pa(ctx, "jpeg:APP11-JUMBF");
      }
    } else if (marker === 0xed && matchesBytes(body, 0, PHOTOSHOP_3_HEADER)) {
      parseJpegApp13Iptc(ctx, body.subarray(PHOTOSHOP_3_HEADER.length));
    }

    offset += segmentLength;
  }
}

function inspectWebp(ctx, data) {
  const riffSize = readU32(data, 4, true);
  if (riffSize === null || riffSize < 4 || riffSize > data.byteLength - 8) return;
  const riffEnd = 8 + riffSize;
  let offset = 12;
  let chunks = 0;
  while (offset + 8 <= riffEnd && chunks < MAX_CONTAINER_ITEMS) {
    chunks += 1;
    const chunkType = asciiAt(data, offset, 4);
    const chunkLength = readU32(data, offset + 4, true);
    if (chunkLength === null || chunkLength > riffEnd - offset - 8) break;
    const body = data.subarray(offset + 8, offset + 8 + chunkLength);

    if (chunkType === "C2PA" && body.byteLength > 0) {
      recordC2pa(ctx, "webp:C2PA");
    } else if (chunkType === "JUMB" && hasJumbfC2paMarker(body)) {
      recordC2pa(ctx, "webp:JUMB");
    } else if (chunkType === "EXIF") {
      // Some WebP writers prepend "Exif\0\0" inside the EXIF chunk; handle both cleanly.
      const tiff = matchesBytes(body, 0, EXIF_HEADER) ? body.subarray(6) : body;
      scanTiffExif(ctx, "webp-exif", tiff);
    } else if (chunkType === "XMP ") {
      scanXmpPacket(ctx, "webp-xmp", body);
    }

    const nextOffset = offset + 8 + chunkLength + (chunkLength % 2);
    if (nextOffset > riffEnd) break;
    offset = nextOffset;
  }
}

function inspectAvif(ctx, data) {
  const itemKinds = new Map();
  const itemLocations = new Map();
  let cursor = 0;
  let boxes = 0;

  while (cursor < data.byteLength && boxes < MAX_BMFF_BOXES) {
    const box = readBmffBox(data, cursor, data.byteLength);
    if (!box) break;
    boxes += 1;

    if (box.type === "uuid" && box.dataStart + 16 <= box.end) {
      if (
        matchesBytes(data, box.dataStart, C2PA_JUMBF_UUID) ||
        matchesBytes(data, box.dataStart, C2PA_STORE_UUID)
      ) {
        recordC2pa(ctx, "avif:uuid");
      } else if (matchesBytes(data, box.dataStart, ADOBE_XMP_UUID)) {
        scanXmpPacket(ctx, "avif-xmp", data.subarray(box.dataStart + 16, box.end));
      }
    } else if (box.type === "jumb" && hasJumbfC2paMarker(data.subarray(box.dataStart, box.end))) {
      recordC2pa(ctx, "avif:jumb");
    } else if (box.type === "meta" && box.dataStart + 4 <= box.end) {
      let inner = box.dataStart + 4;
      let innerBoxes = 0;
      while (inner < box.end && innerBoxes < 256) {
        const child = readBmffBox(data, inner, box.end);
        if (!child) break;
        innerBoxes += 1;

        if (child.type === "uuid" && child.dataStart + 16 <= child.end) {
          if (
            matchesBytes(data, child.dataStart, C2PA_JUMBF_UUID) ||
            matchesBytes(data, child.dataStart, C2PA_STORE_UUID)
          ) {
            recordC2pa(ctx, "avif:uuid");
          } else if (matchesBytes(data, child.dataStart, ADOBE_XMP_UUID)) {
            scanXmpPacket(ctx, "avif-xmp", data.subarray(child.dataStart + 16, child.end));
          }
        } else if (
          child.type === "jumb" &&
          hasJumbfC2paMarker(data.subarray(child.dataStart, child.end))
        ) {
          recordC2pa(ctx, "avif:jumb");
        } else if (child.type === "iinf" && child.dataStart + 6 <= child.end) {
          const version = data[child.dataStart];
          const countOffset = child.dataStart + 4;
          const entryCount =
            version === 0 ? readU16(data, countOffset, false) : readU32(data, countOffset, false);
          let infeCursor = countOffset + (version === 0 ? 2 : 4);
          const maxEntries = Math.min(entryCount ?? 0, 256);
          for (let i = 0; i < maxEntries && infeCursor < child.end; i += 1) {
            const infe = readBmffBox(data, infeCursor, child.end);
            if (!infe) break;
            infeCursor = infe.end;
            if (infe.type !== "infe" || infe.dataStart + 8 > infe.end) continue;
            const infeVersion = data[infe.dataStart];
            if (infeVersion !== 2 && infeVersion !== 3) continue;
            const idSize = infeVersion === 2 ? 2 : 4;
            const itemId = readUintBE(data, infe.dataStart + 4, idSize);
            const typeOffset = infe.dataStart + 4 + idSize + 2;
            if (itemId === null || typeOffset + 4 > infe.end) continue;
            const itemType = asciiAt(data, typeOffset, 4);
            if (itemType === "Exif") {
              itemKinds.set(itemId, "exif");
            } else if (itemType === "c2pa" || itemType === "jumb") {
              recordC2pa(ctx, "avif:iinf");
            } else if (itemType === "mime") {
              const nameEnd = findByte(data, 0, typeOffset + 4, infe.end);
              if (nameEnd >= 0 && nameEnd + 1 < infe.end) {
                const mimeEnd = findByte(data, 0, nameEnd + 1, infe.end);
                const mimeSlice = data.subarray(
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
          const version = data[child.dataStart];
          if (version <= 2) {
            const sizes0 = data[child.dataStart + 4];
            const sizes1 = data[child.dataStart + 5];
            const offsetSize = (sizes0 >> 4) & 0x0f;
            const lengthSize = sizes0 & 0x0f;
            const baseOffsetSize = (sizes1 >> 4) & 0x0f;
            const indexSize = version === 1 || version === 2 ? sizes1 & 0x0f : 0;
            const countOffset = child.dataStart + 6;
            const itemCount =
              version < 2 ? readU16(data, countOffset, false) : readU32(data, countOffset, false);
            let pos = countOffset + (version < 2 ? 2 : 4);
            const maxItems = Math.min(itemCount ?? 0, 256);
            for (let i = 0; i < maxItems && pos < child.end; i += 1) {
              const idSize = version < 2 ? 2 : 4;
              const itemId = readUintBE(data, pos, idSize);
              if (itemId === null) break;
              pos += idSize;
              let constructionMethod = 0;
              if (version === 1 || version === 2) {
                if (pos + 2 > child.end) break;
                constructionMethod = data[pos + 1] & 0x0f;
                pos += 2;
              }
              if (pos + 2 > child.end) break;
              pos += 2;
              const baseOffset = readUintBE(data, pos, baseOffsetSize);
              if (baseOffset === null) break;
              pos += baseOffsetSize;
              const extentCount = readU16(data, pos, false);
              if (extentCount === null) break;
              pos += 2;
              let singleStart = null;
              let singleLength = null;
              for (let e = 0; e < extentCount; e += 1) {
                if (indexSize > 0) pos += indexSize;
                const extOffset = readUintBE(data, pos, offsetSize);
                if (extOffset === null) {
                  pos = child.end;
                  break;
                }
                pos += offsetSize;
                const extLength = readUintBE(data, pos, lengthSize);
                if (extLength === null) {
                  pos = child.end;
                  break;
                }
                pos += lengthSize;
                if (e === 0 && extentCount === 1 && constructionMethod === 0) {
                  singleStart = baseOffset + extOffset;
                  singleLength = extLength;
                }
              }
              if (singleStart !== null && singleLength !== null && singleLength > 0) {
                itemLocations.set(itemId, { offset: singleStart, length: singleLength });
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
    if (!loc || loc.length > FIELD_LIMIT || !canRead(data, loc.offset, loc.length)) continue;
    const slice = data.subarray(loc.offset, loc.offset + loc.length);
    if (kind === "exif" && slice.byteLength >= 12) {
      const tiffOffset = readU32(slice, 0, false);
      if (tiffOffset !== null && 4 + tiffOffset < slice.byteLength) {
        scanTiffExif(ctx, "avif-exif", slice.subarray(4 + tiffOffset));
      }
    } else if (kind === "xmp") {
      scanXmpPacket(ctx, "avif-xmp", slice);
    }
  }
}

// ---------------------------------------------------------------------------
// Final verdict derivation & storage sanitizer
// ---------------------------------------------------------------------------

function buildCameraSummary(make, model) {
  if (!make && !model) return null;
  let displayName;
  if (make && model) {
    displayName = model.toLowerCase().startsWith(make.toLowerCase()) ? model : `${make} ${model}`;
  } else {
    displayName = model ?? make;
  }
  return { make, model, displayName };
}

function deriveVerdict(ctx, camera) {
  const hasC2pa = ctx.c2paContainer !== null;

  if (ctx.hasAiClue && hasC2pa) {
    return {
      kind: "ai-clues",
      tone: "ai",
      headline: "AI metadata clues & Content Credentials detected",
      summary:
        "Unsigned AI metadata was found, and Content Credentials are attached (signature check requires the full Slop Check app).",
    };
  }
  if (ctx.hasAiClue) {
    return {
      kind: "ai-clues",
      tone: "ai",
      headline: "AI-related metadata clues found",
      summary:
        "Unsigned file metadata mentions an AI generator or generation settings. Metadata is easy to edit — treat as a clue, not proof.",
    };
  }
  if (hasC2pa) {
    return {
      kind: "c2pa-present",
      tone: "caution",
      headline: "Content Credentials detected",
      summary:
        "Content Credentials detected (signature check requires full Slop Check app). Open the full lab to verify the signature and signer.",
    };
  }
  if (camera || ctx.hasEditOrCameraClue || ctx.software.length > 0) {
    return {
      kind: "camera-or-edit",
      tone: "neutral",
      headline: "No AI clues or Content Credentials found",
      summary:
        "Camera or editing metadata is present, with no Content Credentials or AI tags detected. Metadata can be edited and does not prove authenticity.",
    };
  }
  return {
    kind: "no-signals",
    tone: "neutral",
    headline: "No provenance signals found",
    summary: "No Content Credentials, AI tool tags, or camera metadata were found in this image.",
  };
}

/**
 * Inspects raw image bytes locally without mutating them or making network requests.
 * @param {ArrayBuffer | ArrayBufferView} input
 * @returns {Promise<{
 *   ok: boolean;
 *   error: { code: string; message: string; detectedFormat: string | null; tip: string | null } | null;
 *   format: "jpeg" | "png" | "webp" | "avif" | null;
 *   mime: string | null;
 *   width: number | null;
 *   height: number | null;
 *   bytes: number;
 *   verdict: { kind: string; tone: string; headline: string; summary: string };
 *   c2pa: { present: boolean; verified: false; container: string | null; label: string | null };
 *   camera: { make: string | null; model: string | null; displayName: string | null } | null;
 *   software: string[];
 *   digitalSourceType: QuickInspectDigitalSource | null;
 *   privacy: { gpsPresent: boolean; redactedFieldCount: number };
 *   clues: QuickInspectClue[];
 *   limitations: string[];
 *   caveat: string;
 * }>}
 */
export async function quickInspect(input) {
  const data = toUint8Array(input);
  if (!data) {
    return {
      ok: false,
      error: {
        code: "malformed",
        message: "Invalid image buffer.",
        detectedFormat: null,
        tip: null,
      },
      format: null,
      mime: null,
      width: null,
      height: null,
      bytes: 0,
      verdict: {
        kind: "error",
        tone: "warn",
        headline: "Could not inspect image",
        summary: "The input did not contain readable image bytes.",
      },
      c2pa: { present: false, verified: false, container: null, label: null },
      camera: null,
      software: [],
      digitalSourceType: null,
      privacy: { gpsPresent: false, redactedFieldCount: 0 },
      clues: [],
      limitations: [],
      caveat: NEGATIVE_CAVEAT,
    };
  }

  const validation = validateContainer(data);
  if (!validation.ok) {
    const err = validation.error;
    const isUnsupported = err.code === "unsupported" || err.code === "animation";
    const headline = err.formatLabel
      ? `Unsupported format (${err.formatLabel})`
      : isUnsupported
        ? "Unsupported image format"
        : "Could not inspect image";
    return {
      ok: false,
      error: {
        code: err.code,
        message: err.message,
        detectedFormat: err.detectedFormat ?? null,
        tip: err.tip ?? null,
      },
      format: null,
      mime: null,
      width: null,
      height: null,
      bytes: data.byteLength,
      verdict: {
        kind: isUnsupported ? "unsupported" : "error",
        tone: isUnsupported ? "caution" : "warn",
        headline,
        summary: err.tip ? `${err.message} ${err.tip}` : err.message,
      },
      c2pa: { present: false, verified: false, container: null, label: null },
      camera: null,
      software: [],
      digitalSourceType: null,
      privacy: { gpsPresent: false, redactedFieldCount: 0 },
      clues: [],
      limitations: [],
      caveat: NEGATIVE_CAVEAT,
    };
  }

  const { info } = validation;
  const ctx = createContext();

  try {
    if (info.format === "png") {
      await inspectPng(ctx, data);
    } else if (info.format === "jpeg") {
      inspectJpeg(ctx, data);
    } else if (info.format === "webp") {
      inspectWebp(ctx, data);
    } else if (info.format === "avif") {
      inspectAvif(ctx, data);
    }
  } catch {
    addLimitation(ctx, "Some metadata could not be parsed cleanly.");
  }

  const camera = buildCameraSummary(ctx.cameraMake, ctx.cameraModel);
  if (camera) {
    ctx.hasEditOrCameraClue = true;
    addClue(ctx, {
      id: "camera-exif",
      kind: "camera",
      tone: "neutral",
      label: `Camera metadata: ${camera.displayName}`,
      detail:
        "Unsigned EXIF camera Make/Model found. Camera details can be copied or edited, so this is not proof of authenticity.",
      field: `${info.format}-exif:Make/Model`,
    });
  }

  if (ctx.c2paContainer !== null) {
    // Place Content Credentials notice near the top of the clues list.
    ctx.clues.unshift({
      id: "c2pa-present",
      kind: "c2pa",
      tone: "caution",
      label: C2PA_DETECTED_LABEL,
      detail: `Manifest container detected (${ctx.c2paContainer}). Quick inspect only detects presence; cryptographic signature and trust checks run in the full Slop Check app.`,
      field: ctx.c2paContainer,
    });
  }

  const verdict = deriveVerdict(ctx, camera);

  return {
    ok: true,
    error: null,
    format: info.format,
    mime: info.mime,
    width: info.width,
    height: info.height,
    bytes: info.bytes,
    verdict,
    c2pa: {
      present: ctx.c2paContainer !== null,
      verified: false,
      container: ctx.c2paContainer,
      label: ctx.c2paContainer !== null ? C2PA_DETECTED_LABEL : null,
    },
    camera,
    software: ctx.software.slice(0, 8),
    digitalSourceType: ctx.digitalSourceType,
    privacy: {
      gpsPresent: ctx.gpsPresent,
      redactedFieldCount: ctx.redactedFieldCount,
    },
    clues: ctx.clues.slice(0, MAX_CLUES),
    limitations: ctx.limitations.slice(0, 8),
    caveat: NEGATIVE_CAVEAT,
  };
}

/**
 * Produces a strictly sanitized text-only snapshot safe for chrome.storage.session.
 * Never persists raw image bytes, raw URLs with query strings, prompts, or GPS coordinates.
 */
export function sanitizeResultForStorage(result, sourceMeta = {}) {
  const safeClues = Array.isArray(result?.clues)
    ? result.clues.slice(0, MAX_CLUES).map((clue) => ({
        id: sanitizeText(String(clue.id ?? ""), 64) ?? "clue",
        kind: sanitizeText(String(clue.kind ?? "info"), 32) ?? "info",
        tone: sanitizeText(String(clue.tone ?? "neutral"), 16) ?? "neutral",
        label: sanitizeText(String(clue.label ?? ""), 160) ?? "",
        detail: sanitizeText(String(clue.detail ?? ""), 280) ?? "",
        field: clue.field ? sanitizeText(String(clue.field), 80) : null,
      }))
    : [];

  return {
    ok: Boolean(result?.ok),
    format: result?.format ? sanitizeText(String(result.format), 16) : null,
    width: Number.isInteger(result?.width) ? result.width : null,
    height: Number.isInteger(result?.height) ? result.height : null,
    bytes: Number.isFinite(result?.bytes) ? Math.max(0, Math.floor(result.bytes)) : 0,
    verdict: {
      kind: sanitizeText(String(result?.verdict?.kind ?? "error"), 32) ?? "error",
      tone: sanitizeText(String(result?.verdict?.tone ?? "neutral"), 16) ?? "neutral",
      headline:
        sanitizeText(String(result?.verdict?.headline ?? "Quick check complete"), 120) ??
        "Quick check complete",
      summary: sanitizeText(String(result?.verdict?.summary ?? ""), 320) ?? "",
    },
    c2pa: {
      present: Boolean(result?.c2pa?.present),
      verified: false,
      container: result?.c2pa?.container ? sanitizeText(String(result.c2pa.container), 40) : null,
      label: result?.c2pa?.present ? C2PA_DETECTED_LABEL : null,
    },
    camera: result?.camera
      ? {
          make: result.camera.make ? sanitizeText(String(result.camera.make), 80) : null,
          model: result.camera.model ? sanitizeText(String(result.camera.model), 80) : null,
          displayName: result.camera.displayName
            ? sanitizeText(String(result.camera.displayName), 120)
            : null,
        }
      : null,
    software: Array.isArray(result?.software)
      ? result.software
          .slice(0, 8)
          .map((s) => sanitizeText(String(s), 80))
          .filter(Boolean)
      : [],
    privacy: {
      gpsPresent: Boolean(result?.privacy?.gpsPresent),
      redactedFieldCount: Number.isInteger(result?.privacy?.redactedFieldCount)
        ? Math.max(0, result.privacy.redactedFieldCount)
        : 0,
    },
    clues: safeClues,
    limitations: Array.isArray(result?.limitations)
      ? result.limitations
          .slice(0, 6)
          .map((l) => sanitizeText(String(l), 180))
          .filter(Boolean)
      : [],
    caveat: NEGATIVE_CAVEAT,
    sourceLabel: sanitizeText(String(sourceMeta.sourceLabel ?? "Image"), 80) ?? "Image",
    sourceKind: sanitizeText(String(sourceMeta.sourceKind ?? "web"), 24) ?? "web",
    checkedAt: sanitizeText(String(sourceMeta.checkedAt ?? new Date().toISOString()), 40) ?? "",
    clipboardWarning: Boolean(sourceMeta.clipboardWarning),
  };
}
