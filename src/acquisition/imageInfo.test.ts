import { describe, expect, it } from "vite-plus/test";
import {
  detectUnsupportedFormat,
  MAX_BYTES,
  MAX_PIXELS,
  MAX_SIDE,
  validateImageBytes,
} from "./imageInfo";

function crc32(buf: Uint8Array): number {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const len = new Uint8Array(4);
  new DataView(len.buffer).setUint32(0, data.length);
  const typed = new TextEncoder().encode(type);
  const crc = new Uint8Array(4);
  new DataView(crc.buffer).setUint32(0, crc32(new Uint8Array([...typed, ...data])));
  return new Uint8Array([...len, ...typed, ...data, ...crc]);
}

function makePng(width: number, height: number, options: { animated?: boolean } = {}): ArrayBuffer {
  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const parts = [
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
  ];
  if (options.animated) parts.push(chunk("acTL", new Uint8Array(8)));
  parts.push(chunk("IDAT", new Uint8Array([0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])));
  parts.push(chunk("IEND", new Uint8Array(0)));
  const total = parts.reduce((sum, part) => sum + part.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out.buffer;
}

function makeJpeg(width: number, height: number): ArrayBuffer {
  const sof = new Uint8Array(19);
  const view = new DataView(sof.buffer);
  view.setUint8(0, 0xff);
  view.setUint8(1, 0xc0);
  view.setUint16(2, 17);
  view.setUint8(4, 8);
  view.setUint16(5, height);
  view.setUint16(7, width);
  sof[9] = 3;
  const out = new Uint8Array(2 + sof.length + 2);
  out.set([0xff, 0xd8]);
  out.set(sof, 2);
  out.set([0xff, 0xd9], 2 + sof.length);
  return out.buffer;
}

function makeWebp(width: number, height: number, animated: boolean): ArrayBuffer {
  function riffChunk(type: string, data: Uint8Array): Uint8Array {
    const len = new Uint8Array(4);
    new DataView(len.buffer).setUint32(0, data.length, true);
    const typed = new TextEncoder().encode(type);
    return new Uint8Array([...typed, ...len, ...data]);
  }
  const vp8x = new Uint8Array(10);
  vp8x[0] = animated ? 0x02 : 0x00;
  vp8x[4] = (width - 1) & 0xff;
  vp8x[5] = ((width - 1) >> 8) & 0xff;
  vp8x[6] = ((width - 1) >> 16) & 0xff;
  vp8x[7] = (height - 1) & 0xff;
  vp8x[8] = ((height - 1) >> 8) & 0xff;
  vp8x[9] = ((height - 1) >> 16) & 0xff;
  const parts = [
    new Uint8Array([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50]),
    riffChunk("VP8X", vp8x),
  ];
  if (animated) parts.push(riffChunk("ANIM", new Uint8Array(6)));
  const size = parts.reduce((sum, part) => sum + part.length, 0) - 8;
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  new DataView(out.buffer).setUint32(4, size, true);
  return out.buffer;
}

function makeBytes(length: number, seed = 0): ArrayBuffer {
  const out = new Uint8Array(length);
  out.fill(seed % 256);
  return out.buffer;
}

function makeBmffBox(type: string, payload: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + payload.byteLength);
  new DataView(out.buffer).setUint32(0, out.byteLength);
  out.set(new TextEncoder().encode(type), 4);
  out.set(payload, 8);
  return out;
}

function makeAvif(
  width: number,
  height: number,
  options: { animated?: boolean } = {},
): ArrayBuffer {
  const brand = options.animated ? "avis" : "avif";
  const ftyp = makeBmffBox("ftyp", new TextEncoder().encode(`${brand}\0\0\0\0mif1${brand}`));
  const ispePayload = new Uint8Array(12);
  const ispeView = new DataView(ispePayload.buffer);
  ispeView.setUint32(4, width);
  ispeView.setUint32(8, height);
  const ispe = makeBmffBox("ispe", ispePayload);
  const ipco = makeBmffBox("ipco", ispe);
  const iprp = makeBmffBox("iprp", ipco);
  const metaPayload = new Uint8Array(4 + iprp.byteLength);
  metaPayload.set(iprp, 4);
  const meta = makeBmffBox("meta", metaPayload);
  const out = new Uint8Array(ftyp.byteLength + meta.byteLength);
  out.set(ftyp, 0);
  out.set(meta, ftyp.byteLength);
  return out.buffer;
}

describe("validateImageBytes", () => {
  it("accepts PNG, JPEG, WebP and AVIF containers with bounded dimensions", () => {
    const png = validateImageBytes(makePng(640, 480));
    expect(png).toMatchObject({ ok: true, info: { format: "png", width: 640, height: 480 } });

    const jpeg = validateImageBytes(makeJpeg(320, 200), "image/jpeg");
    expect(jpeg).toMatchObject({ ok: true, info: { format: "jpeg", width: 320, height: 200 } });

    const webp = validateImageBytes(makeWebp(800, 600, false), "image/webp");
    expect(webp).toMatchObject({ ok: true, info: { format: "webp", width: 800, height: 600 } });

    const avif = validateImageBytes(makeAvif(1024, 768), "image/avif");
    expect(avif).toMatchObject({
      ok: true,
      info: { format: "avif", mime: "image/avif", width: 1024, height: 768 },
    });
  });

  it("rejects animated AVIF (avis)", () => {
    expect(validateImageBytes(makeAvif(64, 64, { animated: true }))).toMatchObject({
      ok: false,
      error: { code: "animation" },
    });
  });

  it("rejects empty files", () => {
    const result = validateImageBytes(new ArrayBuffer(0));
    expect(result).toMatchObject({ ok: false, error: { code: "empty" } });
  });

  it("rejects files over the byte limit before parsing", () => {
    const result = validateImageBytes(makeBytes(MAX_BYTES + 1));
    expect(result).toMatchObject({ ok: false, error: { code: "too_large" } });
  });

  it("rejects unsupported containers even when the declared type claims an image", () => {
    const text = new TextEncoder().encode("This is not an image").buffer as ArrayBuffer;
    const result = validateImageBytes(text, "image/png");
    expect(result).toMatchObject({ ok: false, error: { code: "unsupported" } });

    const gif = new TextEncoder().encode("GIF89a....").buffer as ArrayBuffer;
    expect(validateImageBytes(gif, "image/gif")).toMatchObject({
      ok: false,
      error: { code: "unsupported" },
    });
  });

  it("rejects animated PNG and WebP", () => {
    expect(validateImageBytes(makePng(64, 64, { animated: true }))).toMatchObject({
      ok: false,
      error: { code: "animation" },
    });
    expect(validateImageBytes(makeWebp(64, 64, true))).toMatchObject({
      ok: false,
      error: { code: "animation" },
    });
  });

  it("rejects images that exceed the side and pixel limits", () => {
    expect(validateImageBytes(makePng(MAX_SIDE + 1, 10))).toMatchObject({
      ok: false,
      error: { code: "dimensions" },
    });
    const side = Math.ceil(Math.sqrt(MAX_PIXELS)) + 1;
    expect(validateImageBytes(makePng(side, side))).toMatchObject({
      ok: false,
      error: { code: "dimensions" },
    });
  });

  it("rejects truncated and structurally malformed containers", () => {
    expect(validateImageBytes(makePng(64, 64).slice(0, 20))).toMatchObject({
      ok: false,
      error: { code: "malformed" },
    });

    const brokenChunk = new Uint8Array([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x08, 0x49, 0x48, 0x44,
      0x52, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    ]);
    expect(validateImageBytes(brokenChunk.buffer)).toMatchObject({
      ok: false,
      error: { code: "malformed" },
    });
  });

  it("rejects JPEG data without a readable frame header", () => {
    const withoutSof = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]);
    expect(validateImageBytes(withoutSof.buffer)).toMatchObject({
      ok: false,
      error: { code: "malformed" },
    });
  });

  it("provides plain-English conversion guidance for Apple HEIC/HEIF brands while keeping AVIF intact", () => {
    const brands = ["heic", "heix", "hevc", "hevx", "mif1", "msf1"] as const;
    for (const brand of brands) {
      const ftyp = makeBmffBox("ftyp", new TextEncoder().encode(`${brand}\0\0\0\0${brand}`));
      const result = validateImageBytes(ftyp.buffer.slice(0) as ArrayBuffer, "image/heic");
      expect(result, brand).toMatchObject({
        ok: false,
        error: {
          code: "unsupported",
          detectedFormat: "heic",
        },
      });
      if (!result.ok) {
        expect(result.error.message).toContain(
          "isn't supported. Please use a JPEG, PNG, WebP or AVIF",
        );
        expect(result.error.message).toMatch(/iPhone/i);
        expect(result.error.message).toMatch(/Mac/i);
        expect(result.error.message).toMatch(/JPEG/i);
      }
    }

    // Compatible brand placement (major = iso2, compatible = heic)
    const compatHeic = makeBmffBox("ftyp", new TextEncoder().encode("iso2\0\0\0\0heic"));
    expect(validateImageBytes(compatHeic.buffer.slice(0) as ArrayBuffer)).toMatchObject({
      ok: false,
      error: { code: "unsupported", detectedFormat: "heic" },
    });

    // Valid AVIF listing mif1 must still succeed as AVIF
    const avif = validateImageBytes(makeAvif(320, 240));
    expect(avif).toMatchObject({ ok: true, info: { format: "avif" } });

    // Truncated AVIF listing mif1 must NOT be misclassified as HEIC
    const truncatedAvif = makeAvif(320, 240).slice(0, 20);
    expect(detectUnsupportedFormat(truncatedAvif)).toBeNull();
  });

  it("detects GIF, SVG, Video (MP4/MOV/WebM), PDF, BMP and TIFF with E2E-safe messages", () => {
    const enc = new TextEncoder();
    const toBuf = (bytes: Uint8Array): ArrayBuffer =>
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;

    const makeBmp = (dibSize: number): ArrayBuffer => {
      const buf = new Uint8Array(14 + dibSize);
      buf[0] = 0x42; // B
      buf[1] = 0x4d; // M
      const view = new DataView(buf.buffer);
      view.setUint32(2, buf.byteLength, true);
      view.setUint32(10, 14 + dibSize, true);
      view.setUint32(14, dibSize, true);
      return buf.buffer;
    };

    const cases: { name: string; bytes: ArrayBuffer; format: string; hint: RegExp }[] = [
      {
        name: "GIF87a",
        bytes: toBuf(enc.encode("GIF87a\x01\x00\x01\x00")),
        format: "gif",
        hint: /GIF/i,
      },
      {
        name: "GIF89a",
        bytes: toBuf(enc.encode("GIF89a\x01\x00\x01\x00")),
        format: "gif",
        hint: /GIF/i,
      },
      {
        name: "SVG bare",
        bytes: toBuf(enc.encode('<svg xmlns="http://www.w3.org/2000/svg"></svg>')),
        format: "svg",
        hint: /SVG/i,
      },
      {
        name: "SVG with XML prolog",
        bytes: toBuf(
          enc.encode('<?xml version="1.0" encoding="UTF-8"?>\n<svg viewBox="0 0 1 1"/>'),
        ),
        format: "svg",
        hint: /SVG/i,
      },
      {
        name: "SVG with UTF-8 BOM",
        bytes: toBuf(new Uint8Array([0xef, 0xbb, 0xbf, ...enc.encode("  <svg></svg>")])),
        format: "svg",
        hint: /SVG/i,
      },
      {
        name: "SVG XML media type hint",
        bytes: toBuf(enc.encode('<?xml version="1.0"?><!DOCTYPE svg PUBLIC "image/svg+xml">')),
        format: "svg",
        hint: /SVG/i,
      },
      {
        name: "MP4 video",
        bytes: toBuf(makeBmffBox("ftyp", enc.encode("isom\0\0\x02\0isomiso2avc1mp41"))),
        format: "video",
        hint: /MP4 video/i,
      },
      {
        name: "MOV video",
        bytes: toBuf(makeBmffBox("ftyp", enc.encode("qt  \0\0\x02\0qt  "))),
        format: "video",
        hint: /MOV video/i,
      },
      {
        name: "WebM video",
        bytes: toBuf(
          new Uint8Array([0x1a, 0x45, 0xdf, 0xa3, 0x42, 0x82, 0x84, ...enc.encode("webm")]),
        ),
        format: "video",
        hint: /WebM video/i,
      },
      {
        name: "PDF document",
        bytes: toBuf(enc.encode("%PDF-1.7\n%....")),
        format: "pdf",
        hint: /PDF/i,
      },
      {
        name: "BMP Windows DIB",
        bytes: makeBmp(40),
        format: "bmp",
        hint: /BMP/i,
      },
      {
        name: "BMP OS/2 DIB",
        bytes: makeBmp(12),
        format: "bmp",
        hint: /BMP/i,
      },
      {
        name: "TIFF little-endian",
        bytes: toBuf(new Uint8Array([0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00])),
        format: "tiff",
        hint: /TIFF/i,
      },
      {
        name: "TIFF big-endian",
        bytes: toBuf(new Uint8Array([0x4d, 0x4d, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08])),
        format: "tiff",
        hint: /TIFF/i,
      },
    ];

    for (const item of cases) {
      const result = validateImageBytes(item.bytes);
      expect(result, item.name).toMatchObject({
        ok: false,
        error: { code: "unsupported", detectedFormat: item.format },
      });
      if (!result.ok) {
        expect(result.error.message, item.name).toContain(
          "isn't supported. Please use a JPEG, PNG, WebP or AVIF",
        );
        expect(result.error.message, item.name).toMatch(item.hint);
        expect(result.error.tip, item.name).toBeTruthy();
      }
    }
  });

  it("does not misclassify HTML pages or plain text starting with BM as SVG or BMP", () => {
    const enc = new TextEncoder();
    const htmlWithSvg = enc.encode("<!DOCTYPE html><html><body><svg></svg></body></html>")
      .buffer as ArrayBuffer;
    const htmlResult = validateImageBytes(htmlWithSvg);
    expect(htmlResult).toMatchObject({ ok: false, error: { code: "unsupported" } });
    if (!htmlResult.ok) {
      expect(htmlResult.error.detectedFormat).toBeUndefined();
      expect(htmlResult.error.message).toContain(
        "isn't supported. Please use a JPEG, PNG, WebP or AVIF",
      );
    }

    const bmText = enc.encode("BM is plain text and definitely not a bitmap image")
      .buffer as ArrayBuffer;
    const bmResult = validateImageBytes(bmText);
    expect(bmResult).toMatchObject({ ok: false, error: { code: "unsupported" } });
    if (!bmResult.ok) {
      expect(bmResult.error.detectedFormat).toBeUndefined();
    }
  });
});
