export type ImageFormat = "jpeg" | "png" | "webp" | "avif";

export type ImageInfo = {
  format: ImageFormat;
  mime: "image/jpeg" | "image/png" | "image/webp" | "image/avif";
  width: number;
  height: number;
  animated: boolean;
  bytes: number;
};

export type ImageRejectionCode =
  | "empty"
  | "too_large"
  | "unsupported"
  | "animation"
  | "dimensions"
  | "malformed"
  | "read_failed";

export type ImageRejection = {
  code: ImageRejectionCode;
  message: string;
};

export type ImageValidation = { ok: true; info: ImageInfo } | { ok: false; error: ImageRejection };

export const MAX_BYTES = 10 * 1024 * 1024;
export const MAX_PIXELS = 40_000_000;
export const MAX_SIDE = 16_384;
export const PREVIEW_PIXEL_LIMIT = 16_000_000;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const KNOWN_TYPES = new Set(["image/jpeg", "image/png", "image/webp", "image/avif"]);

function hasBytes(view: DataView, signature: number[], offset = 0): boolean {
  if (view.byteLength < offset + signature.length) return false;
  return signature.every((byte, index) => view.getUint8(offset + index) === byte);
}

function ascii(view: DataView, offset: number, length: number): string {
  if (view.byteLength < offset + length) return "";
  let text = "";
  for (let i = 0; i < length; i++) text += String.fromCharCode(view.getUint8(offset + i));
  return text;
}

function dimensionsRejection(info: { width: number; height: number }): ImageRejection | null {
  if (!Number.isInteger(info.width) || !Number.isInteger(info.height)) {
    return {
      code: "malformed",
      message: "We couldn't read that image's size. The file may be damaged.",
    };
  }
  if (info.width <= 0 || info.height <= 0) {
    return {
      code: "malformed",
      message: "That image's size doesn't make sense. The file may be damaged.",
    };
  }
  if (info.width > MAX_SIDE || info.height > MAX_SIDE) {
    return {
      code: "dimensions",
      message:
        "That image is too wide or too tall (over 16,384 pixels). Please use a smaller image.",
    };
  }
  if (info.width * info.height > MAX_PIXELS) {
    return {
      code: "dimensions",
      message: "That image has too many pixels (over 40 million). Please use a smaller image.",
    };
  }
  return null;
}

type PngResult = { width: number; height: number; animated: boolean } | ImageRejection;

function parsePng(view: DataView): PngResult {
  if (view.byteLength < 33) {
    return { code: "malformed", message: "That image file looks incomplete." };
  }
  const chunkType = ascii(view, 12, 4);
  if (chunkType !== "IHDR") {
    return { code: "malformed", message: "That image file looks damaged." };
  }
  const width = view.getUint32(16);
  const height = view.getUint32(20);

  let offset = 8;
  let animated = false;
  let chunks = 0;
  while (offset + 12 <= view.byteLength && chunks < 4096) {
    const length = view.getUint32(offset);
    if (length > view.byteLength - offset - 12) {
      return { code: "malformed", message: "That image file looks damaged." };
    }
    const type = ascii(view, offset + 4, 4);
    if (type === "acTL") animated = true;
    if (type === "IDAT" || type === "IEND") break;
    offset += 12 + length;
    chunks += 1;
  }

  return { width, height, animated };
}

type WebpResult = { width: number; height: number; animated: boolean } | ImageRejection;

function parseWebp(view: DataView): WebpResult {
  if (view.byteLength < 30) {
    return { code: "malformed", message: "That image file looks incomplete." };
  }
  const declaredSize = view.getUint32(4, true);
  if (declaredSize + 8 > view.byteLength + 1) {
    return { code: "malformed", message: "That image file looks damaged." };
  }

  let offset = 12;
  let animated = false;
  let width = 0;
  let height = 0;
  let chunks = 0;

  while (offset + 8 <= view.byteLength && chunks < 64) {
    const type = ascii(view, offset, 4);
    const size = view.getUint32(offset + 4, true);
    if (size > view.byteLength - offset - 8) {
      return { code: "malformed", message: "That image file looks damaged." };
    }
    const data = offset + 8;

    if (type === "VP8X" && size >= 10) {
      const flags = view.getUint8(data);
      animated = (flags & 0x02) !== 0;
      width =
        1 +
        (view.getUint8(data + 4) |
          (view.getUint8(data + 5) << 8) |
          (view.getUint8(data + 6) << 16));
      height =
        1 +
        (view.getUint8(data + 7) |
          (view.getUint8(data + 8) << 8) |
          (view.getUint8(data + 9) << 16));
    } else if (type === "ANIM") {
      animated = true;
    } else if (type === "VP8 " && size >= 10) {
      if (
        view.getUint8(data + 3) === 0x9d &&
        view.getUint8(data + 4) === 0x01 &&
        view.getUint8(data + 5) === 0x2a
      ) {
        width = view.getUint16(data + 6, true) & 0x3fff;
        height = view.getUint16(data + 8, true) & 0x3fff;
      }
    } else if (type === "VP8L" && size >= 5) {
      const b0 = view.getUint8(data + 1);
      const b1 = view.getUint8(data + 2);
      const b2 = view.getUint8(data + 3);
      const b3 = view.getUint8(data + 4);
      width = 1 + (((b1 & 0x3f) << 8) | b0);
      height = 1 + (((b3 & 0x0f) << 10) | (b2 << 2) | ((b1 & 0xc0) >> 6));
    }

    if (type === "VP8 " || type === "VP8L") break;
    offset += 8 + size + (size % 2);
    chunks += 1;
  }

  if (width === 0 || height === 0) {
    return {
      code: "malformed",
      message: "We couldn't read that image's size. The file may be damaged.",
    };
  }
  return { width, height, animated };
}

type JpegResult = { width: number; height: number; animated: boolean } | ImageRejection;

function parseJpeg(view: DataView): JpegResult {
  let offset = 2;
  let steps = 0;

  while (offset + 4 <= view.byteLength && steps < 4096) {
    if (view.getUint8(offset) !== 0xff) {
      return { code: "malformed", message: "That image file looks damaged." };
    }
    let marker = view.getUint8(offset + 1);
    while (marker === 0xff && offset + 2 < view.byteLength) {
      offset += 1;
      marker = view.getUint8(offset + 1);
    }

    if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      offset += 2;
      steps += 1;
      continue;
    }
    if (marker === 0xd9 || marker === 0xda) break;
    if (offset + 4 > view.byteLength) break;

    const segmentLength = view.getUint16(offset + 2);
    if (segmentLength < 2) {
      return { code: "malformed", message: "That image file looks damaged." };
    }
    const isSof =
      marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSof) {
      if (offset + 9 > view.byteLength) {
        return { code: "malformed", message: "That image file looks incomplete." };
      }
      const height = view.getUint16(offset + 5);
      const width = view.getUint16(offset + 7);
      return { width, height, animated: false };
    }
    if (offset + 2 + segmentLength > view.byteLength) {
      return { code: "malformed", message: "That image file looks damaged." };
    }
    offset += 2 + segmentLength;
    steps += 1;
  }

  return {
    code: "malformed",
    message: "We couldn't read that image's size. The file may be damaged.",
  };
}

type BmffBox = {
  type: string;
  dataStart: number;
  end: number;
};

function readBmffBox(view: DataView, offset: number, limit: number): BmffBox | null {
  if (offset + 8 > limit) return null;
  const size32 = view.getUint32(offset);
  const type = ascii(view, offset + 4, 4);
  if (size32 === 0) {
    return { type, dataStart: offset + 8, end: limit };
  }
  if (size32 === 1) {
    if (offset + 16 > limit) return null;
    const high = view.getUint32(offset + 8);
    const low = view.getUint32(offset + 12);
    const size64 = high * 0x1_0000_0000 + low;
    if (!Number.isSafeInteger(size64) || size64 < 16 || offset + size64 > limit) return null;
    return { type, dataStart: offset + 16, end: offset + size64 };
  }
  if (size32 < 8 || offset + size32 > limit) return null;
  return { type, dataStart: offset + 8, end: offset + size32 };
}

function isAvifFtyp(view: DataView): { match: boolean; animated: boolean } {
  if (view.byteLength < 16 || ascii(view, 4, 4) !== "ftyp") {
    return { match: false, animated: false };
  }
  const ftyp = readBmffBox(view, 0, view.byteLength);
  if (!ftyp || ftyp.end - ftyp.dataStart < 8) {
    return { match: false, animated: false };
  }
  const major = ascii(view, ftyp.dataStart, 4);
  let hasAvif = major === "avif";
  let hasAvis = major === "avis";
  for (let cursor = ftyp.dataStart + 8; cursor + 4 <= ftyp.end; cursor += 4) {
    const brand = ascii(view, cursor, 4);
    if (brand === "avif") hasAvif = true;
    if (brand === "avis") hasAvis = true;
  }
  return { match: hasAvif || hasAvis, animated: hasAvis };
}

type AvifResult = { width: number; height: number; animated: boolean } | ImageRejection;

function parseAvif(view: DataView, animatedFromBrand: boolean): AvifResult {
  let width = 0;
  let height = 0;
  let rotated90 = false;
  let animated = animatedFromBrand;
  let boxesSeen = 0;

  function scanBoxes(start: number, end: number, depth: number): boolean {
    if (depth > 8) return true;
    let cursor = start;
    while (cursor < end && boxesSeen < 512) {
      const box = readBmffBox(view, cursor, end);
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
        const w = view.getUint32(box.dataStart + 4);
        const h = view.getUint32(box.dataStart + 8);
        if (w * h > width * height) {
          width = w;
          height = h;
        }
      } else if (box.type === "irot" && box.dataStart + 1 <= box.end) {
        const angle = view.getUint8(box.dataStart) & 0x03;
        if (angle === 1 || angle === 3) rotated90 = true;
      }

      cursor = box.end;
    }
    return true;
  }

  if (!scanBoxes(0, view.byteLength, 0)) {
    return { code: "malformed", message: "That image file looks damaged." };
  }
  if (width === 0 || height === 0) {
    return {
      code: "malformed",
      message: "We couldn't read that image's size. The file may be damaged.",
    };
  }
  return rotated90 ? { width: height, height: width, animated } : { width, height, animated };
}

export function validateImageBytes(bytes: ArrayBuffer, declaredType?: string): ImageValidation {
  if (bytes.byteLength === 0) {
    return { ok: false, error: { code: "empty", message: "That file is empty." } };
  }
  if (bytes.byteLength > MAX_BYTES) {
    return {
      ok: false,
      error: {
        code: "too_large",
        message: "That file is too big. Please use an image under 10 MB.",
      },
    };
  }
  if (declaredType && !KNOWN_TYPES.has(declaredType) && declaredType !== "") {
    // Declared types are hints only; the container signature below is authoritative.
  }

  const view = new DataView(bytes);
  let parsed: {
    width: number;
    height: number;
    animated: boolean;
    format: ImageFormat;
    mime: ImageInfo["mime"];
  };

  if (hasBytes(view, PNG_SIGNATURE)) {
    const png = parsePng(view);
    if ("code" in png) return { ok: false, error: png };
    parsed = { ...png, format: "png", mime: "image/png" };
  } else if (hasBytes(view, [0xff, 0xd8, 0xff])) {
    const jpeg = parseJpeg(view);
    if ("code" in jpeg) return { ok: false, error: jpeg };
    parsed = { ...jpeg, format: "jpeg", mime: "image/jpeg" };
  } else if (ascii(view, 0, 4) === "RIFF" && ascii(view, 8, 4) === "WEBP") {
    const webp = parseWebp(view);
    if ("code" in webp) return { ok: false, error: webp };
    parsed = { ...webp, format: "webp", mime: "image/webp" };
  } else {
    const avifCheck = isAvifFtyp(view);
    if (avifCheck.match) {
      const avif = parseAvif(view, avifCheck.animated);
      if ("code" in avif) return { ok: false, error: avif };
      parsed = { ...avif, format: "avif", mime: "image/avif" };
    } else {
      return {
        ok: false,
        error: {
          code: "unsupported",
          message: "That file type isn't supported. Please use a JPEG, PNG, WebP or AVIF image.",
        },
      };
    }
  }

  if (parsed.animated) {
    return {
      ok: false,
      error: {
        code: "animation",
        message: "Animated images aren't supported yet. Please use a still image.",
      },
    };
  }

  const dimensionError = dimensionsRejection(parsed);
  if (dimensionError) return { ok: false, error: dimensionError };

  return {
    ok: true,
    info: {
      format: parsed.format,
      mime: parsed.mime,
      width: parsed.width,
      height: parsed.height,
      animated: parsed.animated,
      bytes: bytes.byteLength,
    },
  };
}

export async function validateImageBlob(blob: Blob): Promise<ImageValidation> {
  try {
    const bytes = await blob.arrayBuffer();
    return validateImageBytes(bytes, blob.type);
  } catch {
    return {
      ok: false,
      error: {
        code: "read_failed",
        message: "We couldn't read that file. Please try another image.",
      },
    };
  }
}
