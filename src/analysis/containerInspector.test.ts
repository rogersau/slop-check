import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vite-plus/test";
import {
  extractPrintableStrings,
  formatOffsetHex,
  identifyTrailingSignature,
  inspectContainerStructure,
} from "./containerInspector";

const FIXTURES = join(import.meta.dirname, "..", "..", "tests", "fixtures", "images");
const enc = new TextEncoder();

function readFixture(name: string): ArrayBuffer {
  const buf = readFileSync(join(FIXTURES, name));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function u16be(v: number): Uint8Array {
  return new Uint8Array([(v >> 8) & 0xff, v & 0xff]);
}

function u32be(v: number): Uint8Array {
  return new Uint8Array([(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff]);
}

function u32le(v: number): Uint8Array {
  return new Uint8Array([v & 0xff, (v >>> 8) & 0xff, (v >>> 16) & 0xff, (v >>> 24) & 0xff]);
}

function joinBytes(...parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(new ArrayBuffer(total));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function jpegSegment(markerByte: number, payload: Uint8Array): Uint8Array {
  return joinBytes(new Uint8Array([0xff, markerByte]), u16be(payload.byteLength + 2), payload);
}

function pngChunk(type: string, payload: Uint8Array): Uint8Array {
  return joinBytes(u32be(payload.byteLength), enc.encode(type), payload, u32be(0));
}

function webpChunk(type: string, payload: Uint8Array): Uint8Array {
  const pad = payload.byteLength % 2 === 1 ? new Uint8Array([0]) : new Uint8Array(0);
  return joinBytes(enc.encode(type), u32le(payload.byteLength), payload, pad);
}

function bmffBox(type: string, payload: Uint8Array): Uint8Array {
  return joinBytes(u32be(payload.byteLength + 8), enc.encode(type), payload);
}

function utf16le(text: string): Uint8Array {
  const out = new Uint8Array(text.length * 2);
  for (let i = 0; i < text.length; i += 1) {
    out[i * 2] = text.charCodeAt(i) & 0xff;
    out[i * 2 + 1] = 0;
  }
  return out;
}

function utf16be(text: string): Uint8Array {
  const out = new Uint8Array(text.length * 2);
  for (let i = 0; i < text.length; i += 1) {
    out[i * 2] = 0;
    out[i * 2 + 1] = text.charCodeAt(i) & 0xff;
  }
  return out;
}

describe("inspectContainerStructure — JPEG", () => {
  it("parses SOI, APP subtypes, DQT, SOF0, DHT, COM, SOS scan payload, and EOI cleanly", () => {
    // APP1 EXIF deliberately includes an embedded JPEG thumbnail (FF D8 ... FF D9)
    // to verify the parser does NOT misread thumbnail EOI as end-of-file.
    const exifWithThumb = joinBytes(
      enc.encode("Exif\0\0"),
      new Uint8Array([0x4d, 0x4d, 0x00, 0x2a, 0xff, 0xd8, 0x11, 0x22, 0xff, 0xd9]),
    );
    const xmpPayload = joinBytes(
      enc.encode("http://ns.adobe.com/xap/1.0/\0"),
      enc.encode("<x:xmpmeta/>"),
    );
    const iccPayload = joinBytes(enc.encode("ICC_PROFILE\0"), new Uint8Array([1, 1, 0, 0]));
    const jumbfPacket1 = joinBytes(
      enc.encode("JP"),
      u16be(1),
      u32be(1),
      u32be(16),
      enc.encode("jumb"),
      enc.encode("c2pa"),
    );
    const jumbfPacket2 = joinBytes(enc.encode("JP"), u16be(1), u32be(2), new Uint8Array([1, 2, 3]));
    const iptcPayload = joinBytes(enc.encode("Photoshop 3.0\0"), enc.encode("8BIM"));
    const jfifPayload = joinBytes(
      enc.encode("JFIF\0"),
      new Uint8Array([1, 1, 0, 0, 1, 0, 1, 0, 0]),
    );
    // Entropy scan containing byte-stuffed 0xFF 0x00 and RST0 (0xFF 0xD0)
    const scanPayload = new Uint8Array([0xaa, 0xff, 0x00, 0xbb, 0xff, 0xd0, 0xcc, 0xdd]);
    const sosHeaderPayload = new Uint8Array([1, 1, 0, 0, 63, 0]);

    const jpeg = joinBytes(
      new Uint8Array([0xff, 0xd8]), // SOI
      jpegSegment(0xe0, jfifPayload), // APP0 JFIF
      jpegSegment(0xe1, exifWithThumb), // APP1 EXIF
      jpegSegment(0xe1, xmpPayload), // APP1 XMP
      jpegSegment(0xe2, iccPayload), // APP2 ICC
      jpegSegment(0xeb, jumbfPacket1), // APP11 JUMBF/C2PA packet 1
      jpegSegment(0xeb, jumbfPacket2), // APP11 JUMBF/C2PA continuation
      jpegSegment(0xed, iptcPayload), // APP13 IPTC
      jpegSegment(0xdb, new Uint8Array(65)), // DQT
      jpegSegment(0xc0, new Uint8Array([8, 0, 16, 0, 16, 1, 1, 0x11, 0])), // SOF0
      jpegSegment(0xc4, new Uint8Array(20)), // DHT
      jpegSegment(0xfe, enc.encode("Camera comment")), // COM
      jpegSegment(0xda, sosHeaderPayload), // SOS header
      scanPayload, // entropy-coded scan payload
      new Uint8Array([0xff, 0xd9]), // EOI
    );

    const report = inspectContainerStructure(jpeg.buffer);
    expect(report.format).toBe("jpeg");
    expect(report.totalBytes).toBe(jpeg.byteLength);
    expect(report.containerEndOffset).toBe(jpeg.byteLength);
    expect(report.trailingBytes).toBe(0);
    expect(report.trailingOffset).toBeNull();
    expect(report.trailingPreviewSignature).toBeNull();
    expect(report.truncated).toBe(false);
    expect(report.notes).toEqual([]);

    const types = report.segments.map((s) => `${s.type}${s.subtype ? `:${s.subtype}` : ""}`);
    expect(types).toEqual([
      "SOI",
      "APP0:JFIF",
      "APP1:EXIF",
      "APP1:XMP",
      "APP2:ICC",
      "APP11:JUMBF/C2PA",
      "APP11:JUMBF/C2PA",
      "APP13:IPTC",
      "DQT",
      "SOF0:Baseline DCT",
      "DHT",
      "COM:Comment",
      "SOS:8 B scan payload",
      "EOI",
    ]);

    const sos = report.segments.find((s) => s.type === "SOS")!;
    expect(sos.size).toBe(2 + 2 + sosHeaderPayload.byteLength + scanPayload.byteLength);
    expect(sos.role).toContain("8 B compressed scan data");

    const c2paSegs = report.segments.filter((s) => s.subtype === "JUMBF/C2PA");
    expect(c2paSegs).toHaveLength(2);
    expect(c2paSegs.every((s) => s.kind === "credentials")).toBe(true);
  });

  it("handles progressive JPEGs with multiple SOS scans and detects trailing bytes after EOI", () => {
    const zipTail = joinBytes(new Uint8Array([0x50, 0x4b, 0x03, 0x04]), enc.encode("secret.txt"));
    const baseJpeg = joinBytes(
      new Uint8Array([0xff, 0xd8]),
      jpegSegment(0xc2, new Uint8Array([8, 0, 8, 0, 8, 1, 1, 0x11, 0])), // SOF2 progressive
      jpegSegment(0xda, new Uint8Array([1, 1, 0, 0, 0, 0])),
      new Uint8Array([0x12, 0x34, 0xff, 0x00, 0x56]),
      jpegSegment(0xc4, new Uint8Array(10)),
      jpegSegment(0xda, new Uint8Array([1, 1, 0, 1, 63, 0])),
      new Uint8Array([0x78, 0x9a]),
      new Uint8Array([0xff, 0xd9]),
    );
    const withTrailing = joinBytes(baseJpeg, zipTail);

    const report = inspectContainerStructure(withTrailing.buffer);
    expect(report.format).toBe("jpeg");
    expect(report.segments.filter((s) => s.type === "SOS")).toHaveLength(2);
    expect(report.containerEndOffset).toBe(baseJpeg.byteLength);
    expect(report.trailingBytes).toBe(zipTail.byteLength);
    expect(report.trailingOffset).toBe(baseJpeg.byteLength);
    expect(report.trailingPreviewSignature).toContain("ZIP");
    expect(report.trailingPreviewSignature).toContain("PK\\x03\\x04");
  });

  it("classifies embedded JPEG, PDF, MP4/Motion Photo, and unknown binary trailing bytes", () => {
    const base = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]);

    const withJpeg = joinBytes(base, new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 2]));
    expect(inspectContainerStructure(withJpeg.buffer).trailingPreviewSignature).toContain("FF D8");

    const withPdf = joinBytes(base, enc.encode("%PDF-1.7\n%binary"));
    expect(inspectContainerStructure(withPdf.buffer).trailingPreviewSignature).toContain("%PDF");

    const withMp4 = joinBytes(base, u32be(16), enc.encode("ftypmp42"), u32be(0));
    expect(inspectContainerStructure(withMp4.buffer).trailingPreviewSignature).toContain("MP4");

    const withUnknown = joinBytes(base, new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x01, 0x02]));
    expect(inspectContainerStructure(withUnknown.buffer).trailingPreviewSignature).toBe(
      "Unknown binary data",
    );
  });

  it("parses JPEG fill 0xFF bytes before markers and EOI accurately", () => {
    const jpeg = joinBytes(
      new Uint8Array([0xff, 0xd8]),
      new Uint8Array([0xff, 0xff, 0xfe]),
      u16be(6),
      enc.encode("hi!!"),
      new Uint8Array([0xff, 0xff, 0xd9]),
      enc.encode("after-fill-eoi"),
    );
    const report = inspectContainerStructure(jpeg.buffer);
    expect(report.format).toBe("jpeg");
    expect(report.segments.map((s) => s.type)).toEqual(["SOI", "COM", "EOI"]);
    expect(report.trailingBytes).toBe("after-fill-eoi".length);
    expect(report.trailingPreviewSignature).toBe("Plain ASCII text");
  });

  it("parses real repository JPEG fixtures cleanly with zero trailing bytes", () => {
    for (const name of [
      "jpeg-camera-leica-gps.jpg",
      "jpeg-exif-comfyui-unicode.jpg",
      "jpeg-iptc-ai.jpg",
      "jpeg-stripped-1080.jpg",
    ]) {
      const report = inspectContainerStructure(readFixture(name));
      expect(report.format).toBe("jpeg");
      expect(report.segments[0]?.type).toBe("SOI");
      expect(report.segments.at(-1)?.type).toBe("EOI");
      expect(report.trailingBytes).toBe(0);
    }
  });
});

describe("inspectContainerStructure — PNG", () => {
  it("groups consecutive IDAT chunks, labels metadata/C2PA chunks, and detects trailing bytes after IEND", () => {
    const ihdr = joinBytes(u32be(64), u32be(48), new Uint8Array([8, 2, 0, 0, 0]));
    const basePng = joinBytes(
      new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      pngChunk("IHDR", ihdr),
      pngChunk("tEXt", enc.encode("parameters\0Steps: 20")),
      pngChunk("iTXt", enc.encode("XML:com.adobe.xmp\0\0\0\0\0<x:xmpmeta/>")),
      pngChunk("caBX", enc.encode("jumbc2pa")),
      pngChunk("IDAT", new Uint8Array(10)),
      pngChunk("IDAT", new Uint8Array(15)),
      pngChunk("IDAT", new Uint8Array(20)),
      pngChunk("IEND", new Uint8Array(0)),
    );
    const pdfTail = enc.encode("%PDF-1.4\n%%EOF");
    const pngWithTail = joinBytes(basePng, pdfTail);

    const report = inspectContainerStructure(pngWithTail.buffer);
    expect(report.format).toBe("png");
    expect(report.containerEndOffset).toBe(basePng.byteLength);
    expect(report.trailingBytes).toBe(pdfTail.byteLength);
    expect(report.trailingOffset).toBe(basePng.byteLength);
    expect(report.trailingPreviewSignature).toContain("%PDF");

    const idatSegs = report.segments.filter((s) => s.type === "IDAT");
    expect(idatSegs).toHaveLength(1);
    expect(idatSegs[0]?.count).toBe(3);
    expect(idatSegs[0]?.subtype).toBe("×3 chunks");
    expect(idatSegs[0]?.size).toBe(12 + 10 + (12 + 15) + (12 + 20));

    expect(report.segments.find((s) => s.type === "IHDR")?.subtype).toBe("64×48");
    expect(report.segments.find((s) => s.type === "tEXt")?.subtype).toBe("parameters");
    expect(report.segments.find((s) => s.type === "iTXt")?.subtype).toBe("XMP");
    expect(report.segments.find((s) => s.type === "caBX")?.kind).toBe("credentials");
  });

  it("does not merge non-consecutive IDAT chunks across intervening chunks", () => {
    const png = joinBytes(
      new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      pngChunk("IHDR", new Uint8Array(13)),
      pngChunk("IDAT", new Uint8Array(4)),
      pngChunk("IDAT", new Uint8Array(4)),
      pngChunk("tEXt", enc.encode("Software\0Test")),
      pngChunk("IDAT", new Uint8Array(6)),
      pngChunk("IEND", new Uint8Array(0)),
    );

    const report = inspectContainerStructure(png.buffer);
    const idats = report.segments.filter((s) => s.type === "IDAT");
    expect(idats).toHaveLength(2);
    expect(idats[0]?.count).toBe(2);
    expect(idats[1]?.count).toBe(1);
  });

  it("parses real PNG fixtures including C2PA caBX and multi-IDAT screenshots", () => {
    const c2paReport = inspectContainerStructure(readFixture("ai-claim-test-root.png"));
    expect(c2paReport.format).toBe("png");
    expect(c2paReport.segments.some((s) => s.type === "caBX" && s.kind === "credentials")).toBe(
      true,
    );
    expect(c2paReport.trailingBytes).toBe(0);

    const paramsReport = inspectContainerStructure(readFixture("metadata-params.png"));
    expect(paramsReport.segments.some((s) => s.type === "tEXt" && s.subtype === "parameters")).toBe(
      true,
    );

    const retinaReport = inspectContainerStructure(readFixture("png-retina-screenshot.png"));
    expect(retinaReport.format).toBe("png");
    expect(retinaReport.segments.filter((s) => s.type === "IDAT")).toHaveLength(1);
    expect(retinaReport.trailingBytes).toBe(0);
  });
});

describe("inspectContainerStructure — WebP", () => {
  it("parses RIFF header, chunks with odd-byte padding, C2PA, and trailing bytes", () => {
    const body = joinBytes(
      enc.encode("WEBP"),
      webpChunk("VP8X", new Uint8Array(10)),
      webpChunk("VP8 ", new Uint8Array([1, 2, 3, 4, 5])), // odd length -> padded
      webpChunk("EXIF", new Uint8Array([0x49, 0x49, 0x2a, 0x00])),
      webpChunk("XMP ", enc.encode("<x:xmpmeta/>")),
      webpChunk("C2PA", enc.encode("jumb")),
    );
    const baseWebp = joinBytes(enc.encode("RIFF"), u32le(body.byteLength), body);
    const tail = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00]);
    const withTail = joinBytes(baseWebp, tail);

    const report = inspectContainerStructure(withTail.buffer);
    expect(report.format).toBe("webp");
    expect(report.containerEndOffset).toBe(baseWebp.byteLength);
    expect(report.trailingBytes).toBe(tail.byteLength);
    expect(report.trailingOffset).toBe(baseWebp.byteLength);
    expect(report.trailingPreviewSignature).toContain("ZIP");

    expect(report.segments.map((s) => s.type)).toEqual([
      "RIFF",
      "VP8X",
      "VP8",
      "EXIF",
      "XMP",
      "C2PA",
    ]);
    expect(report.segments.find((s) => s.type === "C2PA")?.kind).toBe("credentials");
  });

  it("parses real WebP fixtures cleanly", () => {
    const exifWebp = inspectContainerStructure(readFixture("webp-exif-flux.webp"));
    expect(exifWebp.format).toBe("webp");
    expect(exifWebp.segments.some((s) => s.type === "EXIF")).toBe(true);
    expect(exifWebp.trailingBytes).toBe(0);

    const xmpWebp = inspectContainerStructure(readFixture("webp-xmp-iptc-ai-edit.webp"));
    expect(xmpWebp.format).toBe("webp");
    expect(xmpWebp.segments.some((s) => s.type === "XMP")).toBe(true);
    expect(xmpWebp.trailingBytes).toBe(0);
  });
});

describe("inspectContainerStructure — AVIF", () => {
  it("parses top-level and nested meta/iprp/ipco boxes, C2PA uuid, and trailing bytes", () => {
    const ftyp = bmffBox("ftyp", joinBytes(enc.encode("avif"), u32be(0), enc.encode("mif1avif")));
    const ispe = bmffBox("ispe", joinBytes(u32be(0), u32be(320), u32be(240)));
    const ipco = bmffBox("ipco", ispe);
    const iprp = bmffBox("iprp", ipco);
    const hdlr = bmffBox("hdlr", new Uint8Array(12));
    const meta = bmffBox("meta", joinBytes(u32be(0), hdlr, iprp));
    const c2paUuid = bmffBox(
      "uuid",
      new Uint8Array([
        0xd8, 0xfe, 0xc3, 0xd6, 0x1b, 0x0e, 0x48, 0x3c, 0x92, 0x97, 0x58, 0x28, 0x87, 0x7e, 0xc4,
        0x81, 0x00, 0x01,
      ]),
    );
    const mdat = bmffBox("mdat", new Uint8Array([1, 2, 3, 4]));
    const baseAvif = joinBytes(ftyp, meta, c2paUuid, mdat);
    const jpegTail = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x02, 0xff, 0xd9]);
    const withTail = joinBytes(baseAvif, jpegTail);

    const report = inspectContainerStructure(withTail.buffer);
    expect(report.format).toBe("avif");
    expect(report.containerEndOffset).toBe(baseAvif.byteLength);
    expect(report.trailingBytes).toBe(jpegTail.byteLength);
    expect(report.trailingOffset).toBe(baseAvif.byteLength);
    expect(report.trailingPreviewSignature).toContain("FF D8");

    expect(report.segments.map((s) => `${s.depth}:${s.type}`)).toEqual([
      "0:ftyp",
      "0:meta",
      "1:hdlr",
      "1:iprp",
      "2:ipco",
      "3:ispe",
      "0:uuid",
      "0:mdat",
    ]);
    expect(report.segments.find((s) => s.type === "ispe")?.subtype).toBe("320×240");
    expect(report.segments.find((s) => s.type === "uuid")?.subtype).toBe("JUMBF/C2PA");
  });

  it("distinguishes a truncated known AVIF mdat box from appended trailing bytes", () => {
    const ftyp = bmffBox("ftyp", joinBytes(enc.encode("avif"), u32be(0), enc.encode("mif1avif")));
    const meta = bmffBox("meta", u32be(0));
    // Truncated mdat declaring 500 bytes when only 12 exist
    const truncatedMdat = joinBytes(u32be(500), enc.encode("mdat"), new Uint8Array([1, 2, 3, 4]));
    const avif = joinBytes(ftyp, meta, truncatedMdat);

    const report = inspectContainerStructure(avif.buffer);
    expect(report.format).toBe("avif");
    expect(report.trailingBytes).toBe(0);
    expect(report.notes.some((n) => n.includes("Truncated AVIF box"))).toBe(true);
  });

  it("supports AVIF 64-bit extended boxes, XMP uuid boxes, and size-0 EOF mdat boxes", () => {
    const ftyp = bmffBox("ftyp", joinBytes(enc.encode("avif"), u32be(0), enc.encode("mif1avif")));
    const meta = bmffBox("meta", u32be(0));
    const xmpUuid = bmffBox(
      "uuid",
      new Uint8Array([
        0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf,
        0xac, 0x3c, 0x78, 0x2f, 0x3e,
      ]),
    );
    // 64-bit extended free box (size32 = 1, size64 = 20)
    const free64 = joinBytes(
      u32be(1),
      enc.encode("free"),
      u32be(0),
      u32be(20),
      new Uint8Array([0, 0, 0, 0]),
    );
    // size32 = 0 mdat extends cleanly to EOF
    const mdatEof = joinBytes(u32be(0), enc.encode("mdat"), new Uint8Array([1, 2, 3, 4, 5, 6]));
    const avif = joinBytes(ftyp, meta, xmpUuid, free64, mdatEof);

    const report = inspectContainerStructure(avif.buffer);
    expect(report.format).toBe("avif");
    expect(report.trailingBytes).toBe(0);
    expect(report.containerEndOffset).toBe(avif.byteLength);
    expect(report.segments.find((s) => s.type === "uuid")?.subtype).toBe("XMP");
    expect(report.segments.find((s) => s.type === "free")?.size).toBe(20);
    expect(report.segments.find((s) => s.type === "mdat")?.size).toBe(mdatEof.byteLength);
  });

  it("parses real repository AVIF fixtures cleanly", () => {
    for (const name of ["avif-exif-midjourney.avif", "avif-xmp-iptc-ai.avif"]) {
      const report = inspectContainerStructure(readFixture(name));
      expect(report.format).toBe("avif");
      expect(report.segments.some((s) => s.type === "ftyp")).toBe(true);
      expect(report.segments.some((s) => s.type === "meta")).toBe(true);
      expect(report.segments.some((s) => s.depth >= 1)).toBe(true);
      expect(report.trailingBytes).toBe(0);
    }
  });
});

describe("inspectContainerStructure — safety bounds & edge cases", () => {
  it("caps segment list at maxSegments while still detecting trailing bytes beyond the cap", () => {
    const parts: Uint8Array[] = [new Uint8Array([0xff, 0xd8])];
    for (let i = 0; i < 230; i += 1) {
      parts.push(jpegSegment(0xfe, enc.encode(`comment-${i}`)));
    }
    parts.push(new Uint8Array([0xff, 0xd9]));
    const hiddenTail = enc.encode("PK\x03\x04hidden-archive");
    parts.push(hiddenTail);
    const jpeg = joinBytes(...parts);

    const report = inspectContainerStructure(jpeg.buffer);
    expect(report.segments).toHaveLength(200);
    expect(report.truncated).toBe(true);
    expect(report.trailingBytes).toBe(hiddenTail.byteLength);
    expect(report.trailingPreviewSignature).toContain("ZIP");
  });

  it("never throws on empty, unknown, or malformed/truncated buffers", () => {
    expect(inspectContainerStructure(new ArrayBuffer(0)).format).toBe("unknown");
    expect(inspectContainerStructure(enc.encode("not an image").buffer).format).toBe("unknown");

    // Malformed JPEG with segment length < 2
    const badJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0x00, 0x01]);
    const badJpegReport = inspectContainerStructure(badJpeg.buffer);
    expect(badJpegReport.format).toBe("jpeg");
    expect(badJpegReport.trailingBytes).toBe(0);
    expect(badJpegReport.notes.length).toBeGreaterThan(0);

    // Truncated PNG chunk
    const badPng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 99]);
    const badPngReport = inspectContainerStructure(badPng.buffer);
    expect(badPngReport.format).toBe("png");
    expect(badPngReport.trailingBytes).toBe(0);
    expect(badPngReport.notes.length).toBeGreaterThan(0);
  });

  it("never mutates the original ArrayBuffer", () => {
    const original = new Uint8Array(readFixture("jpeg-camera-leica-gps.jpg"));
    const snapshot = original.slice();

    inspectContainerStructure(original.buffer);
    extractPrintableStrings(original.buffer);

    expect(Array.from(original)).toEqual(Array.from(snapshot));
  });

  it("formats hex offsets and classifies trailing signatures deterministically", () => {
    expect(formatOffsetHex(0)).toBe("0x000000");
    expect(formatOffsetHex(255)).toBe("0x0000FF");
    expect(identifyTrailingSignature(new Uint8Array([0, 0, 0, 0]))).toContain("Zero-byte");
    expect(identifyTrailingSignature(enc.encode("secret plain text payload"))).toBe(
      "Plain ASCII text",
    );
  });
});

describe("extractPrintableStrings", () => {
  it("extracts printable ASCII >= 6 chars, strips control chars, skips whitespace padding, and preserves hostile text unescaped-only-at-UI", () => {
    const payload = joinBytes(
      new Uint8Array([0x00, 0x01, 0x07]),
      enc.encode("short"), // 5 chars -> excluded at default minLength=6
      new Uint8Array([0x00]),
      enc.encode("        "), // spaces only -> excluded
      new Uint8Array([0x0a]),
      enc.encode("  <script>alert(1)</script>  "),
      new Uint8Array([0x00, 0x1b]),
      enc.encode("https://example.invalid/do-not-fetch"),
      new Uint8Array([0x7f]),
    );

    const report = extractPrintableStrings(payload.buffer);
    expect(report.truncated).toBe(false);
    expect(report.totalScannedBytes).toBe(payload.byteLength);
    expect(report.items.map((i) => i.text)).toEqual([
      "<script>alert(1)</script>",
      "https://example.invalid/do-not-fetch",
    ]);

    for (const item of report.items) {
      expect(item.length).toBe(item.text.length);
      expect(item.offsetHex).toBe(formatOffsetHex(item.offset));
      // Verify zero ASCII control characters in output
      expect(
        Array.from(item.text).some((ch) => {
          const code = ch.charCodeAt(0);
          return code < 0x20 || code === 0x7f;
        }),
      ).toBe(false);
    }
  });

  it("respects custom minLength and maxStrings cap with truncated flag", () => {
    const parts: Uint8Array[] = [];
    for (let i = 0; i < 15; i += 1) {
      parts.push(enc.encode(`item_${String(i).padStart(2, "0")}`), new Uint8Array([0]));
    }
    const buf = joinBytes(...parts);

    const report = extractPrintableStrings(buf.buffer, { minLength: 4, maxStrings: 5 });
    expect(report.items).toHaveLength(5);
    expect(report.truncated).toBe(true);
    expect(report.items[0]?.text).toBe("item_00");
  });

  it("prioritizes metadata and trailing bytes so strings after EOI are not drowned out by large scan payloads", () => {
    // Construct a JPEG whose entropy scan contains hundreds of printable runs,
    // plus a secret string in trailing bytes after EOI.
    const noisyScanParts: Uint8Array[] = [];
    for (let i = 0; i < 60; i += 1) {
      noisyScanParts.push(
        enc.encode(`noise_${String(i).padStart(3, "0")}`),
        new Uint8Array([0x80]),
      );
    }
    const jpeg = joinBytes(
      new Uint8Array([0xff, 0xd8]),
      jpegSegment(0xfe, enc.encode("HeaderCommentToken")),
      jpegSegment(0xda, new Uint8Array([1, 1, 0, 0, 63, 0])),
      joinBytes(...noisyScanParts),
      new Uint8Array([0xff, 0xd9]),
      enc.encode("TrailingSecretFlag"),
    );

    const report = extractPrintableStrings(jpeg.buffer, { maxStrings: 10 });
    const texts = report.items.map((i) => i.text);
    expect(texts).toContain("HeaderCommentToken");
    expect(texts).toContain("TrailingSecretFlag");
    expect(report.truncated).toBe(true);
    // Items remain sorted by ascending offset
    for (let i = 1; i < report.items.length; i += 1) {
      expect(report.items[i]!.offset).toBeGreaterThanOrEqual(report.items[i - 1]!.offset);
    }
  });

  it("extracts UTF-16LE and UTF-16BE runs in metadata zones without duplicate shadow matches", () => {
    const jpeg = joinBytes(
      new Uint8Array([0xff, 0xd8]),
      jpegSegment(
        0xe1,
        joinBytes(
          enc.encode("Exif\0\0"),
          new Uint8Array([0x00, 0x00]),
          utf16le("WindowsXPComment"),
          new Uint8Array([0x00, 0x00, 0xff, 0xfe]),
          utf16be("BigEndianProfile"),
          new Uint8Array([0x00, 0x00]),
        ),
      ),
      new Uint8Array([0xff, 0xd9]),
    );

    const report = extractPrintableStrings(jpeg.buffer);
    const leMatches = report.items.filter((i) => i.text.includes("WindowsXPComment"));
    const beMatches = report.items.filter((i) => i.text.includes("BigEndianProfile"));
    expect(leMatches).toHaveLength(1);
    expect(leMatches[0]?.encoding).toBe("utf-16le");
    expect(beMatches).toHaveLength(1);
    expect(beMatches[0]?.encoding).toBe("utf-16be");
  });

  it("respects maxScanBytes truncation bound", () => {
    const big = new Uint8Array(4096);
    big.set(enc.encode("EarlyMarker"), 0);
    big.set(enc.encode("LateMarker"), 3000);
    const report = extractPrintableStrings(big.buffer, { maxScanBytes: 1024 });
    expect(report.totalScannedBytes).toBe(1024);
    expect(report.truncated).toBe(true);
    expect(report.items.map((i) => i.text)).toEqual(["EarlyMarker"]);
  });

  it("decodes UTF-16 UNICODE UserComment strings from real fixture jpeg-exif-comfyui-unicode.jpg", () => {
    const report = extractPrintableStrings(readFixture("jpeg-exif-comfyui-unicode.jpg"));
    expect(report.items.some((i) => i.text.includes("class_type"))).toBe(true);
  });
});
