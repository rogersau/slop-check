import { readFileSync } from "node:fs";
import { join } from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vite-plus/test";
import { validateImageBytes } from "../../shared/imageInfo";
import { PrivacyScrubberCard } from "../app/PrivacyScrubberCard";
import {
  buildLosslessCleanFilename,
  stripMetadataLossless,
  supportsLosslessScrub,
} from "./losslessScrubber";

const FIXTURES = join(import.meta.dirname, "..", "..", "tests", "fixtures", "images");
const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const enc = new TextEncoder();

function joinBytes(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, p) => sum + p.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function u16be(v: number): Uint8Array {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, false);
  return b;
}

function u32be(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, false);
  return b;
}

function u32le(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, true);
  return b;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function jpegSegment(marker: number, payload: Uint8Array): Uint8Array {
  return joinBytes(Uint8Array.of(0xff, marker), u16be(payload.byteLength + 2), payload);
}

function makeExifTiffWithGpsAndCamera(): Uint8Array {
  const makeBytes = enc.encode("Leica\0");
  const softBytes = enc.encode("Adobe Photoshop 26.0\0");
  const ifd0Start = 8;
  const ifd0Count = 3; // Make + Software + GPS pointer
  const gpsStart = ifd0Start + 2 + ifd0Count * 12 + 4;
  const gpsSize = 2 + 2 * 12 + 4;
  const makeOff = gpsStart + gpsSize;
  const softOff = makeOff + makeBytes.byteLength;
  const tiff = new Uint8Array(softOff + softBytes.byteLength);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, ifd0Start, false);
  view.setUint16(ifd0Start, ifd0Count, false);
  // Make
  view.setUint16(ifd0Start + 2, 0x010f, false);
  view.setUint16(ifd0Start + 4, 2, false);
  view.setUint32(ifd0Start + 6, makeBytes.byteLength, false);
  view.setUint32(ifd0Start + 10, makeOff, false);
  // Software
  view.setUint16(ifd0Start + 14, 0x0131, false);
  view.setUint16(ifd0Start + 16, 2, false);
  view.setUint32(ifd0Start + 18, softBytes.byteLength, false);
  view.setUint32(ifd0Start + 22, softOff, false);
  // GPS IFD pointer
  view.setUint16(ifd0Start + 26, 0x8825, false);
  view.setUint16(ifd0Start + 28, 4, false);
  view.setUint32(ifd0Start + 30, 1, false);
  view.setUint32(ifd0Start + 34, gpsStart, false);
  view.setUint16(gpsStart, 2, false);
  tiff.set(makeBytes, makeOff);
  tiff.set(softBytes, softOff);
  return tiff;
}

function makeRichJpegFixture(): {
  bytes: Uint8Array;
  scanPayload: Uint8Array;
  dqtPayload: Uint8Array;
  sofPayload: Uint8Array;
  iccPayload: Uint8Array;
} {
  const jfif = joinBytes(enc.encode("JFIF\0"), Uint8Array.of(1, 1, 1, 0, 72, 0, 72, 0, 0));
  const exif = joinBytes(enc.encode("Exif\0\0"), makeExifTiffWithGpsAndCamera());
  const xmpXml = `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="SecretEditor"/></rdf:RDF></x:xmpmeta>`;
  const xmp = joinBytes(enc.encode("http://ns.adobe.com/xap/1.0/\0"), enc.encode(xmpXml));
  const iccPayload = joinBytes(
    enc.encode("ICC_PROFILE\0"),
    Uint8Array.of(1, 1),
    new Uint8Array(32),
  );
  const app11C2pa = joinBytes(enc.encode("JP\0\0jumbc2pa-manifest-bytes"));
  const app12 = enc.encode("Ducky\0\x01");
  const app13 = joinBytes(enc.encode("Photoshop 3.0\0"), enc.encode("8BIM\x04\x04\0\0\0\0\0\0"));
  const com = enc.encode("Private comment note");
  const dqtPayload = new Uint8Array(65).fill(16);
  dqtPayload[0] = 0;
  const sofPayload = Uint8Array.of(8, 0, 16, 0, 24, 1, 1, 0x11, 0); // 24x16
  const dhtPayload = Uint8Array.of(0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  const driPayload = u16be(4);
  // Entropy scan including byte-stuffed 0xFF 0x00 and restart marker 0xFF 0xD0!
  const sosHeader = Uint8Array.of(1, 1, 0, 0, 63, 0);
  const entropyData = Uint8Array.of(
    0x12,
    0x34,
    0xff,
    0x00,
    0x56,
    0xff,
    0xd0,
    0x78,
    0x9a,
    0xff,
    0x00,
    0xbc,
  );
  const scanPayload = joinBytes(
    Uint8Array.of(0xff, 0xda),
    u16be(sosHeader.byteLength + 2),
    sosHeader,
    entropyData,
  );

  const bytes = joinBytes(
    Uint8Array.of(0xff, 0xd8),
    jpegSegment(0xe0, jfif),
    jpegSegment(0xe1, exif),
    jpegSegment(0xe1, xmp),
    jpegSegment(0xe2, iccPayload),
    jpegSegment(0xeb, app11C2pa),
    jpegSegment(0xec, app12),
    jpegSegment(0xed, app13),
    jpegSegment(0xfe, com),
    jpegSegment(0xdb, dqtPayload),
    jpegSegment(0xc0, sofPayload),
    jpegSegment(0xc4, dhtPayload),
    jpegSegment(0xdd, driPayload),
    scanPayload,
    Uint8Array.of(0xff, 0xd9),
  );

  return { bytes, scanPayload, dqtPayload, sofPayload, iccPayload };
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return joinBytes(u32be(data.byteLength), enc.encode(type), data, Uint8Array.of(1, 2, 3, 4));
}

function makeRichPngFixture(): {
  bytes: Uint8Array;
  ihdrChunk: Uint8Array;
  plteChunk: Uint8Array;
  trnsChunk: Uint8Array;
  idatChunk: Uint8Array;
  iendChunk: Uint8Array;
} {
  const ihdrChunk = pngChunk("IHDR", joinBytes(u32be(16), u32be(16), Uint8Array.of(8, 3, 0, 0, 0)));
  const plteChunk = pngChunk("PLTE", Uint8Array.of(255, 0, 0, 0, 255, 0, 0, 0, 255));
  const trnsChunk = pngChunk("tRNS", Uint8Array.of(255, 128, 0));
  const iccpChunk = pngChunk("iCCP", joinBytes(enc.encode("Display P3\0"), Uint8Array.of(0, 1, 2)));
  const srgbChunk = pngChunk("sRGB", Uint8Array.of(0));
  const gamaChunk = pngChunk("gAMA", u32be(45455));
  const chrmChunk = pngChunk("cHRM", new Uint8Array(32));
  const exifChunk = pngChunk("eXIf", makeExifTiffWithGpsAndCamera());
  const textChunk = pngChunk(
    "tEXt",
    joinBytes(enc.encode("parameters"), Uint8Array.of(0), enc.encode("secret prompt Steps: 20")),
  );
  const ztxtChunk = pngChunk(
    "zTXt",
    joinBytes(
      enc.encode("workflow"),
      Uint8Array.of(0, 0, 0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01),
    ),
  );
  const itxtXmpChunk = pngChunk(
    "iTXt",
    joinBytes(
      enc.encode("XML:com.adobe.xmp"),
      Uint8Array.of(0, 0, 0, 0, 0),
      enc.encode(
        `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description/></rdf:RDF></x:xmpmeta>`,
      ),
    ),
  );
  const timeChunk = pngChunk("tIME", Uint8Array.of(0x07, 0xea, 12, 25, 10, 30, 0));
  const cabxChunk = pngChunk("caBX", enc.encode("jumb-c2pa-manifest-block"));
  const idatChunk = pngChunk(
    "IDAT",
    Uint8Array.of(0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01),
  );
  const iendChunk = pngChunk("IEND", new Uint8Array());

  const bytes = joinBytes(
    PNG_SIG,
    ihdrChunk,
    plteChunk,
    trnsChunk,
    iccpChunk,
    srgbChunk,
    gamaChunk,
    chrmChunk,
    exifChunk,
    textChunk,
    ztxtChunk,
    itxtXmpChunk,
    timeChunk,
    cabxChunk,
    idatChunk,
    iendChunk,
  );

  return { bytes, ihdrChunk, plteChunk, trnsChunk, idatChunk, iendChunk };
}

function riffChunk(type: string, payload: Uint8Array): Uint8Array {
  const pad = payload.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
  return joinBytes(enc.encode(type), u32le(payload.byteLength), payload, pad);
}

function makeRichWebpFixture(): { bytes: Uint8Array; vp8Payload: Uint8Array } {
  // VP8X flags: ICC (0x20) | Alpha (0x10) | EXIF (0x08) | XMP (0x04) = 0x3C
  const vp8xPayload = Uint8Array.of(
    0x3c,
    0,
    0,
    0,
    15,
    0,
    0, // width = 16
    15,
    0,
    0, // height = 16
  );
  const iccpPayload = Uint8Array.of(1, 2, 3, 4, 5); // odd length to exercise RIFF padding!
  const alphPayload = Uint8Array.of(0, 0xff, 0xff, 0xff);
  const vp8Payload = Uint8Array.of(0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 16, 0, 16, 0, 0xaa, 0xbb);
  const exifPayload = makeExifTiffWithGpsAndCamera();
  const xmpPayload = enc.encode(
    `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="WebPTool"/></rdf:RDF></x:xmpmeta>`,
  );
  const c2paPayload = enc.encode("c2pa-webp-manifest-data");

  const body = joinBytes(
    enc.encode("WEBP"),
    riffChunk("VP8X", vp8xPayload),
    riffChunk("ICCP", iccpPayload),
    riffChunk("ALPH", alphPayload),
    riffChunk("VP8 ", vp8Payload),
    riffChunk("EXIF", exifPayload),
    riffChunk("XMP ", xmpPayload),
    riffChunk("C2PA", c2paPayload),
  );

  return {
    bytes: joinBytes(enc.encode("RIFF"), u32le(body.byteLength), body),
    vp8Payload,
  };
}

function containsSubarray(haystack: Uint8Array, needle: Uint8Array): boolean {
  if (needle.byteLength === 0 || needle.byteLength > haystack.byteLength) return false;
  outer: for (let i = 0; i <= haystack.byteLength - needle.byteLength; i += 1) {
    for (let j = 0; j < needle.byteLength; j += 1) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return true;
  }
  return false;
}

describe("losslessScrubber", () => {
  it("reports supported lossless formats and safe filenames", () => {
    expect(supportsLosslessScrub("image/jpeg")).toBe(true);
    expect(supportsLosslessScrub("image/png")).toBe(true);
    expect(supportsLosslessScrub("image/webp")).toBe(true);
    expect(supportsLosslessScrub("image/avif")).toBe(false);
    expect(supportsLosslessScrub(null)).toBe(false);

    expect(buildLosslessCleanFilename("image/jpeg")).toBe("clean-copy-lossless.jpg");
    expect(buildLosslessCleanFilename("image/png")).toBe("clean-copy-lossless.png");
    expect(buildLosslessCleanFilename("image/webp")).toBe("clean-copy-lossless.webp");
  });

  it("strips JPEG APP1/APP2/APP11/APP12/APP13/COM losslessly while preserving exact scan bytes and leaving input untouched", async () => {
    const fixture = makeRichJpegFixture();
    const origBuffer = toArrayBuffer(fixture.bytes);
    const snapshot = new Uint8Array(fixture.bytes);

    const stripped = await stripMetadataLossless(origBuffer, "image/jpeg");

    // Input buffer strictly immutable
    expect(new Uint8Array(origBuffer)).toEqual(snapshot);

    expect(stripped.mime).toBe("image/jpeg");
    expect(stripped.filename).toBe("clean-copy-lossless.jpg");
    expect(stripped.keptColorProfile).toBe(false);
    expect(stripped.c2paRemoved).toBe(true);
    expect(stripped.cleanBytes).toBeLessThan(stripped.originalBytes);
    expect(stripped.verification.verifiedClean).toBe(true);
    expect(stripped.verification.hasGpsRemaining).toBe(false);
    expect(stripped.verification.metadataBlocksRemaining).toBe(0);

    // Exact scan payload, DQT, SOF, and EOI preserved byte-for-byte
    expect(containsSubarray(stripped.bytes, fixture.scanPayload)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.dqtPayload)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.sofPayload)).toBe(true);
    expect(stripped.bytes[stripped.bytes.byteLength - 2]).toBe(0xff);
    expect(stripped.bytes[stripped.bytes.byteLength - 1]).toBe(0xd9);

    // Removed blocks manifest lists all stripped metadata
    const names = stripped.removedBlocks.map((b) => b.name);
    expect(names).toContain("EXIF (APP1)");
    expect(names).toContain("XMP (APP1)");
    expect(names).toContain("ICC color profile (APP2)");
    expect(names).toContain("C2PA / JUMBF (APP11)");
    expect(names).toContain("APP12 metadata");
    expect(names).toContain("IPTC / Photoshop (APP13)");
    expect(names).toContain("Comment (COM)");

    // Still passes container validation
    const valid = validateImageBytes(toArrayBuffer(stripped.bytes), "image/jpeg");
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.info.width).toBe(24);
      expect(valid.info.height).toBe(16);
    }

    // Keeping ICC color profile preserves APP2 ICC while still removing all metadata
    const keptIcc = await stripMetadataLossless(origBuffer, "image/jpeg", {
      keepColorProfile: true,
    });
    expect(keptIcc.keptColorProfile).toBe(true);
    expect(keptIcc.verification.verifiedClean).toBe(true);
    expect(containsSubarray(keptIcc.bytes, fixture.iccPayload)).toBe(true);
    expect(keptIcc.removedBlocks.map((b) => b.name)).not.toContain("ICC color profile (APP2)");
  });

  it("strips PNG metadata chunks losslessly while preserving exact IHDR/PLTE/tRNS/IDAT/IEND", async () => {
    const fixture = makeRichPngFixture();
    const origBuffer = toArrayBuffer(fixture.bytes);
    const snapshot = new Uint8Array(fixture.bytes);

    const stripped = await stripMetadataLossless(origBuffer, "image/png");

    expect(new Uint8Array(origBuffer)).toEqual(snapshot);
    expect(stripped.mime).toBe("image/png");
    expect(stripped.keptColorProfile).toBe(false);
    expect(stripped.c2paRemoved).toBe(true);
    expect(stripped.verification.verifiedClean).toBe(true);
    expect(stripped.verification.metadataEntriesRemaining).toBe(0);
    expect(stripped.verification.metadataBlocksRemaining).toBe(0);

    // Exact image chunks preserved byte-for-byte
    expect(containsSubarray(stripped.bytes, fixture.ihdrChunk)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.plteChunk)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.trnsChunk)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.idatChunk)).toBe(true);
    expect(containsSubarray(stripped.bytes, fixture.iendChunk)).toBe(true);

    const names = stripped.removedBlocks.map((b) => b.name);
    expect(names).toContain("EXIF (eXIf)");
    expect(names).toContain("PNG text (tEXt)");
    expect(names).toContain("PNG compressed text (zTXt)");
    expect(names).toContain("XMP (iTXt)");
    expect(names).toContain("Timestamp (tIME)");
    expect(names).toContain("C2PA / JUMBF (caBX)");
    expect(names).toContain("ICC color profile (iCCP)");
    expect(names).toContain("Color space (sRGB)");
    expect(names).toContain("Gamma (gAMA)");
    expect(names).toContain("Chromaticity (cHRM)");

    // With keepColorProfile: true, iCCP/sRGB/gAMA/cHRM are kept while metadata is still verified clean
    const keptIcc = await stripMetadataLossless(origBuffer, "image/png", {
      keepColorProfile: true,
    });
    expect(keptIcc.keptColorProfile).toBe(true);
    expect(keptIcc.verification.verifiedClean).toBe(true);
    const keptNames = keptIcc.removedBlocks.map((b) => b.name);
    expect(keptNames).not.toContain("ICC color profile (iCCP)");
    expect(keptNames).not.toContain("Color space (sRGB)");
    expect(keptNames).toContain("EXIF (eXIf)");
    expect(keptNames).toContain("C2PA / JUMBF (caBX)");
  });

  it("strips WebP EXIF/XMP/C2PA/ICCP losslessly, updates VP8X flags and RIFF size cleanly", async () => {
    const fixture = makeRichWebpFixture();
    const origBuffer = toArrayBuffer(fixture.bytes);
    const snapshot = new Uint8Array(fixture.bytes);

    const stripped = await stripMetadataLossless(origBuffer, "image/webp");

    // Input buffer strictly immutable (including original VP8X flags byte!)
    expect(new Uint8Array(origBuffer)).toEqual(snapshot);

    expect(stripped.mime).toBe("image/webp");
    expect(stripped.keptColorProfile).toBe(false);
    expect(stripped.c2paRemoved).toBe(true);
    expect(stripped.verification.verifiedClean).toBe(true);
    expect(stripped.verification.metadataBlocksRemaining).toBe(0);

    // RIFF file size header matches output.byteLength - 8
    const view = new DataView(
      stripped.bytes.buffer,
      stripped.bytes.byteOffset,
      stripped.bytes.byteLength,
    );
    expect(view.getUint32(4, true)).toBe(stripped.bytes.byteLength - 8);

    // VP8X flags cleared EXIF (0x08), XMP (0x04), ICC (0x20), preserved Alpha (0x10)
    expect(new TextDecoder().decode(stripped.bytes.subarray(12, 16))).toBe("VP8X");
    expect(stripped.bytes[20]).toBe(0x10);

    // Exact VP8 image bitstream preserved byte-for-byte
    expect(containsSubarray(stripped.bytes, fixture.vp8Payload)).toBe(true);

    const names = stripped.removedBlocks.map((b) => b.name);
    expect(names).toContain("EXIF (WebP)");
    expect(names).toContain("XMP (WebP)");
    expect(names).toContain("C2PA (WebP)");
    expect(names).toContain("ICC color profile (ICCP)");

    // Still passes container validation
    const valid = validateImageBytes(toArrayBuffer(stripped.bytes), "image/webp");
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.info.width).toBe(16);
      expect(valid.info.height).toBe(16);
    }

    // With keepColorProfile: true, ICCP is kept and VP8X retains ICC (0x20) + Alpha (0x10) = 0x30
    const keptIcc = await stripMetadataLossless(origBuffer, "image/webp", {
      keepColorProfile: true,
    });
    expect(keptIcc.keptColorProfile).toBe(true);
    expect(keptIcc.verification.verifiedClean).toBe(true);
    expect(keptIcc.bytes[20]).toBe(0x30);
    expect(keptIcc.removedBlocks.map((b) => b.name)).not.toContain("ICC color profile (ICCP)");
  });

  it("cleanly strips real repository JPEG, PNG (C2PA + prompt), and WebP fixtures and rejects AVIF", async () => {
    const cases: { file: string; mime: "image/jpeg" | "image/png" | "image/webp" }[] = [
      { file: "jpeg-camera-leica-gps.jpg", mime: "image/jpeg" },
      { file: "jpeg-iptc-ai-credit.jpg", mime: "image/jpeg" },
      { file: "ai-claim-test-root.png", mime: "image/png" },
      { file: "metadata-params.png", mime: "image/png" },
      { file: "webp-exif-flux.webp", mime: "image/webp" },
      { file: "webp-xmp-iptc-ai-edit.webp", mime: "image/webp" },
    ];

    for (const item of cases) {
      const raw = readFileSync(join(FIXTURES, item.file));
      const buf = toArrayBuffer(raw);
      const res = await stripMetadataLossless(buf, item.mime);
      expect(res.verification.verifiedClean, item.file).toBe(true);
      expect(res.verification.hasGpsRemaining, item.file).toBe(false);
      expect(res.removedBlocks.length, item.file).toBeGreaterThan(0);
      expect(res.cleanBytes, item.file).toBeLessThan(res.originalBytes);
      const check = validateImageBytes(toArrayBuffer(res.bytes), item.mime);
      expect(check.ok, item.file).toBe(true);
    }

    const avif = readFileSync(join(FIXTURES, "avif-exif-midjourney.avif"));
    await expect(stripMetadataLossless(toArrayBuffer(avif), "image/avif")).rejects.toThrow(/AVIF/i);
  });

  it("preserves progressive multi-scan JPEGs byte-for-byte across multiple SOS scans and strips trailing EOI data", async () => {
    const sof2 = Uint8Array.of(8, 0, 8, 0, 8, 1, 1, 0x11, 0);
    const sosHeader = Uint8Array.of(1, 1, 0, 0, 0, 0);
    const scan1 = joinBytes(
      Uint8Array.of(0xff, 0xda),
      u16be(sosHeader.byteLength + 2),
      sosHeader,
      Uint8Array.of(0xab, 0xff, 0x00, 0xcd),
    );
    const dht2 = Uint8Array.of(0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const scan2 = joinBytes(
      Uint8Array.of(0xff, 0xda),
      u16be(sosHeader.byteLength + 2),
      sosHeader,
      Uint8Array.of(0xef, 0xff, 0xd1, 0x11, 0x22),
    );
    const trailing = enc.encode("hidden-trailer-payload");
    const progJpeg = joinBytes(
      Uint8Array.of(0xff, 0xd8),
      jpegSegment(0xe1, joinBytes(enc.encode("Exif\0\0"), makeExifTiffWithGpsAndCamera())),
      jpegSegment(0xc2, sof2),
      scan1,
      jpegSegment(0xc4, dht2),
      jpegSegment(0xfe, enc.encode("mid-scan comment")),
      scan2,
      Uint8Array.of(0xff, 0xd9),
      trailing,
    );

    const stripped = await stripMetadataLossless(toArrayBuffer(progJpeg), "image/jpeg");
    expect(stripped.verification.verifiedClean).toBe(true);
    expect(containsSubarray(stripped.bytes, scan1)).toBe(true);
    expect(containsSubarray(stripped.bytes, scan2)).toBe(true);
    expect(containsSubarray(stripped.bytes, trailing)).toBe(false);
    expect(stripped.removedBlocks.map((b) => b.name)).toContain("Trailing data after EOI");
    expect(stripped.removedBlocks.map((b) => b.name)).toContain("Comment (COM)");
    expect(validateImageBytes(toArrayBuffer(stripped.bytes), "image/jpeg").ok).toBe(true);
  });

  it("rejects empty or truncated containers with clear errors", async () => {
    await expect(stripMetadataLossless(new ArrayBuffer(0), "image/jpeg")).rejects.toThrow(
      /empty image/i,
    );
    await expect(
      stripMetadataLossless(
        toArrayBuffer(Uint8Array.of(0xff, 0xd8, 0xff, 0xe1, 0x00, 0x20)),
        "image/jpeg",
      ),
    ).rejects.toThrow(/truncated/i);
    await expect(
      stripMetadataLossless(
        toArrayBuffer(joinBytes(PNG_SIG, pngChunk("IHDR", new Uint8Array(13)))),
        "image/png",
      ),
    ).rejects.toThrow(/missing required/i);
  });

  it("renders PrivacyScrubberCard with lossless mode toggle, keep-ICC option, AVIF note, and intact GPS/prompt reveal buttons", () => {
    const fakeBlob = new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: "image/jpeg" });
    const forensics = {
      camera: { make: "Apple", model: "iPhone 16", lens: null, capturedAt: null, exposure: null },
      software: ["Photoshop"],
      digitalSourceType: null,
      privacy: { hasGps: true, redactedFieldCount: 1 },
      colorProfile: "Display P3",
      dpi: 72,
      deliveryClues: [],
    };
    const metadata = {
      entries: [{ source: "png-text" as const, field: "parameters", value: null, bytes: 120 }],
      limitsHit: [],
      skippedReason: null,
    };

    const jpegHtml = renderToStaticMarkup(
      createElement(PrivacyScrubberCard, {
        blob: fakeBlob,
        sourceMime: "image/jpeg",
        forensics,
        metadata,
        c2pa: null,
      }),
    );

    expect(jpegHtml).toContain("Lossless strip (keep exact pixels)");
    expect(jpegHtml).toContain("Re-encode clean copy (strongest)");
    expect(jpegHtml).toContain("Keep color profile (ICC)");
    expect(jpegHtml).toContain("wide-gamut");
    expect(jpegHtml).toContain("Save lossless clean JPEG copy");
    // On-demand local GPS & prompt reveal UI remains 100% intact
    expect(jpegHtml).toContain("Reveal GPS coordinates (local only)");
    expect(jpegHtml).toContain("Reveal prompt / workflow (local only)");
    // CSP check: zero inline styles or <style> tags
    expect(jpegHtml).not.toMatch(/\sstyle=/i);
    expect(jpegHtml).not.toMatch(/<style\b/i);

    const avifHtml = renderToStaticMarkup(
      createElement(PrivacyScrubberCard, {
        blob: fakeBlob,
        sourceMime: "image/avif",
        forensics,
        metadata: null,
        c2pa: null,
      }),
    );
    expect(avifHtml).toContain("AVIF exports as a re-encoded");
    expect(avifHtml).toContain("Save clean JPEG copy");
  });
});
