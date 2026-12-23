import { describe, expect, it } from "vite-plus/test";
import { inspectForensicContext } from "./forensicContext";
import { buildStandardQuantTable, JPEG_ZIGZAG_TO_NATURAL } from "./jpegFingerprint";
import type { MetadataReport } from "./metadata";

const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const enc = new TextEncoder();

function join(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, p) => sum + p.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function u32be(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, false);
  return b;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32be(data.byteLength), enc.encode(type), data, new Uint8Array(4));
}

function makeCameraJpeg(options: { withGps?: boolean } = {}): ArrayBuffer {
  // Build a minimal valid big-endian TIFF with IFD0 (Make, Model, ExifIFD, optional GPS IFD)
  // + ExifIFD (DateTimeOriginal, LensModel, ISO)
  const makeBytes = enc.encode("Leica Camera AG\0");
  const modelBytes = enc.encode("LEICA M11-P\0");
  const dateBytes = enc.encode("2026:12:20 14:22:00\0");
  const lensBytes = enc.encode("Summilux-M 35mm f/1.4\0");

  const ifd0Count = options.withGps ? 4 : 3;
  const ifd0Start = 8;
  const ifd0Size = 2 + ifd0Count * 12 + 4;
  const exifStart = ifd0Start + ifd0Size;
  const exifCount = 3;
  const exifSize = 2 + exifCount * 12 + 4;
  const gpsStart = exifStart + exifSize;
  const gpsSize = options.withGps ? 2 + 2 * 12 + 4 : 0;
  const dataStart = gpsStart + gpsSize;

  const makeOff = dataStart;
  const modelOff = makeOff + makeBytes.byteLength;
  const dateOff = modelOff + modelBytes.byteLength;
  const lensOff = dateOff + dateBytes.byteLength;
  const totalTiff = lensOff + lensBytes.byteLength;

  const tiff = new Uint8Array(totalTiff);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, ifd0Start, false);

  let pos = ifd0Start;
  view.setUint16(pos, ifd0Count, false);
  pos += 2;
  // Make
  view.setUint16(pos, 0x010f, false);
  view.setUint16(pos + 2, 2, false);
  view.setUint32(pos + 4, makeBytes.byteLength, false);
  view.setUint32(pos + 8, makeOff, false);
  pos += 12;
  // Model
  view.setUint16(pos, 0x0110, false);
  view.setUint16(pos + 2, 2, false);
  view.setUint32(pos + 4, modelBytes.byteLength, false);
  view.setUint32(pos + 8, modelOff, false);
  pos += 12;
  // ExifIFD
  view.setUint16(pos, 0x8769, false);
  view.setUint16(pos + 2, 4, false);
  view.setUint32(pos + 4, 1, false);
  view.setUint32(pos + 8, exifStart, false);
  pos += 12;
  if (options.withGps) {
    view.setUint16(pos, 0x8825, false);
    view.setUint16(pos + 2, 4, false);
    view.setUint32(pos + 4, 1, false);
    view.setUint32(pos + 8, gpsStart, false);
    pos += 12;
  }

  // ExifIFD
  pos = exifStart;
  view.setUint16(pos, exifCount, false);
  pos += 2;
  // DateTimeOriginal
  view.setUint16(pos, 0x9003, false);
  view.setUint16(pos + 2, 2, false);
  view.setUint32(pos + 4, dateBytes.byteLength, false);
  view.setUint32(pos + 8, dateOff, false);
  pos += 12;
  // ISO
  view.setUint16(pos, 0x8827, false);
  view.setUint16(pos + 2, 3, false);
  view.setUint32(pos + 4, 1, false);
  view.setUint16(pos + 8, 200, false);
  pos += 12;
  // LensModel
  view.setUint16(pos, 0xa434, false);
  view.setUint16(pos + 2, 2, false);
  view.setUint32(pos + 4, lensBytes.byteLength, false);
  view.setUint32(pos + 8, lensOff, false);

  if (options.withGps) {
    view.setUint16(gpsStart, 2, false); // 2 GPS tags present (no coordinates ever read)
  }

  tiff.set(makeBytes, makeOff);
  tiff.set(modelBytes, modelOff);
  tiff.set(dateBytes, dateOff);
  tiff.set(lensBytes, lensOff);

  const exifPayload = join(enc.encode("Exif\0\0"), tiff);
  const segLen = new Uint8Array(2);
  new DataView(segLen.buffer).setUint16(0, exifPayload.byteLength + 2, false);
  return join(
    Uint8Array.of(0xff, 0xd8),
    Uint8Array.of(0xff, 0xe1),
    segLen,
    exifPayload,
    Uint8Array.of(0xff, 0xd9),
  ).buffer as ArrayBuffer;
}

describe("inspectForensicContext", () => {
  it("extracts safe camera hardware EXIF and GPS presence without coordinates", () => {
    const buf = makeCameraJpeg({ withGps: true });
    const ctx = inspectForensicContext(buf, {
      format: "image/jpeg",
      width: 4000,
      height: 3000,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });

    expect(ctx.camera).toEqual({
      make: "Leica Camera AG",
      model: "LEICA M11-P",
      lens: "Summilux-M 35mm f/1.4",
      capturedAt: "2026-12-20 14:22",
      exposure: "ISO 200",
    });
    expect(ctx.privacy.hasGps).toBe(true);
    expect(ctx.deliveryClues).toEqual([]);
  });

  it("identifies Display P3 Retina PNG screenshot markers honestly", () => {
    const iccp = join(enc.encode("Display P3"), Uint8Array.of(0, 0, 0x78, 0x9c));
    const phys = new Uint8Array(9);
    const view = new DataView(phys.buffer);
    view.setUint32(0, 5669, false); // 144 DPI
    view.setUint32(4, 5669, false);
    phys[8] = 1;
    const png = join(
      PNG_SIG,
      pngChunk("iCCP", iccp),
      pngChunk("pHYs", phys),
      pngChunk("IEND", new Uint8Array()),
    );

    const ctx = inspectForensicContext(png.buffer as ArrayBuffer, {
      format: "image/png",
      width: 1170,
      height: 2532,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });

    expect(ctx.colorProfile).toBe("Display P3");
    expect(ctx.dpi).toBe(144);
    expect(ctx.deliveryClues.some((c) => c.id === "retina-screenshot")).toBe(true);
  });

  it("flags stripped re-encoded JPEG copies with common platform dimensions", () => {
    const bareJpeg = Uint8Array.of(0xff, 0xd8, 0xff, 0xd9).buffer as ArrayBuffer;
    const ctx = inspectForensicContext(bareJpeg, {
      format: "image/jpeg",
      width: 1600,
      height: 1200,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });

    expect(ctx.deliveryClues).toHaveLength(1);
    expect(ctx.deliveryClues[0]?.id).toBe("stripped-reencode");
    expect(ctx.deliveryClues[0]?.detail).toContain("1600px");
  });

  it("surfaces matched software names, IPTC source type and redacted field counts", () => {
    const metadata: MetadataReport = {
      entries: [
        { source: "png-text", field: "Software", value: "ComfyUI 0.3", bytes: 11 },
        {
          source: "png-xmp",
          field: "iptcExt:DigitalSourceType",
          value: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
          bytes: 69,
        },
        { source: "png-text", field: "workflow", value: null, bytes: 420 },
      ],
      limitsHit: [],
      skippedReason: null,
    };
    const ctx = inspectForensicContext(new ArrayBuffer(0), {
      format: "image/png",
      metadata,
      c2pa: null,
    });

    expect(ctx.software).toEqual(["ComfyUI 0.3"]);
    expect(ctx.digitalSourceType).toEqual({
      code: "trainedAlgorithmicMedia",
      label: "AI-generated media (IPTC)",
      category: "ai",
    });
    expect(ctx.privacy.redactedFieldCount).toBe(1);
  });

  it("does not false-alarm GPS for an empty single-tag GPS IFD and never leaks XMP GPS coordinates", () => {
    // Minimal JPEG with a 1-tag GPS IFD (e.g. GPSVersionID only, no coordinates)
    const gpsTiff = new Uint8Array(48);
    const gView = new DataView(gpsTiff.buffer);
    gpsTiff.set(enc.encode("MM"), 0);
    gView.setUint16(2, 42, false);
    gView.setUint32(4, 8, false);
    gView.setUint16(8, 1, false); // 1 IFD0 entry
    gView.setUint16(10, 0x8825, false); // GPSInfoIFDPointer
    gView.setUint16(12, 4, false);
    gView.setUint32(14, 1, false);
    gView.setUint32(18, 26, false);
    gView.setUint16(26, 1, false); // only 1 GPS tag (< 2 required)
    const gpsExif = join(enc.encode("Exif\0\0"), gpsTiff);
    const segLen = new Uint8Array(2);
    new DataView(segLen.buffer).setUint16(0, gpsExif.byteLength + 2, false);
    const singleTagGpsJpeg = join(
      Uint8Array.of(0xff, 0xd8, 0xff, 0xe1),
      segLen,
      gpsExif,
      Uint8Array.of(0xff, 0xd9),
    );
    const singleTagCtx = inspectForensicContext(singleTagGpsJpeg.buffer as ArrayBuffer, {
      format: "image/jpeg",
      width: 1200,
      height: 800,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });
    expect(singleTagCtx.privacy.hasGps).toBe(false);

    const xmp = enc.encode(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:GPSLatitude="33,52.1S" exif:GPSLongitude="151,12.5E"/></rdf:RDF></x:xmpmeta>',
    );
    const webpXmpChunk = join(
      enc.encode("XMP "),
      (() => {
        const b = new Uint8Array(4);
        new DataView(b.buffer).setUint32(0, xmp.byteLength, true);
        return b;
      })(),
      xmp,
      xmp.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array(),
    );
    const riffLen = new Uint8Array(4);
    new DataView(riffLen.buffer).setUint32(0, 4 + webpXmpChunk.byteLength, true);
    const webpBytes = join(enc.encode("RIFF"), riffLen, enc.encode("WEBP"), webpXmpChunk);

    const ctx = inspectForensicContext(webpBytes.buffer as ArrayBuffer, {
      format: "image/webp",
      width: 1200,
      height: 800,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });

    expect(ctx.privacy.hasGps).toBe(true);
    expect(JSON.stringify(ctx)).not.toContain("33,52.1S");
    expect(JSON.stringify(ctx)).not.toContain("151,12.5E");
    expect(ctx.deliveryClues).toEqual([]);
  });

  it("strips control characters and bounds field lengths in software strings", () => {
    const longHostile = `\x00\x07\x1b${"A".repeat(160)}\x7f`;
    const ctx = inspectForensicContext(new ArrayBuffer(0), {
      format: "image/avif",
      width: 1080,
      height: 1080,
      metadata: {
        entries: [{ source: "avif-exif", field: "Software", value: longHostile, bytes: 164 }],
        limitsHit: [],
        skippedReason: null,
      },
      c2pa: null,
    });

    expect(ctx.software).toEqual(["A".repeat(120)]);
    // Metadata entry present -> not treated as stripped re-encode
    expect(ctx.deliveryClues).toEqual([]);
  });

  it("flags stripped AVIF files and decodes all IPTC digitalSourceType categories", () => {
    const strippedAvif = inspectForensicContext(new ArrayBuffer(0), {
      format: "image/avif",
      width: 1080,
      height: 1080,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });
    expect(strippedAvif.deliveryClues).toHaveLength(1);
    expect(strippedAvif.deliveryClues[0]?.id).toBe("stripped-reencode");
    expect(strippedAvif.deliveryClues[0]?.detail).toContain("AVIF");
    expect(strippedAvif.deliveryClues[0]?.detail).toContain("1080px");

    const categories: { uri: string; category: "ai" | "ai-edit" | "capture" | "other" }[] = [
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        category: "ai",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
        category: "ai-edit",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture",
        category: "capture",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/humanEdits",
        category: "other",
      },
    ];
    for (const item of categories) {
      const ctx = inspectForensicContext(new ArrayBuffer(0), {
        format: "image/png",
        metadata: {
          entries: [
            {
              source: "png-xmp",
              field: "iptcExt:DigitalSourceType",
              value: item.uri,
              bytes: item.uri.length,
            },
          ],
          limitsHit: [],
          skippedReason: null,
        },
        c2pa: null,
      });
      expect(ctx.digitalSourceType?.category).toBe(item.category);
    }
  });

  it("attaches jpegFingerprint for JPEG images and null for non-JPEG formats", () => {
    const luma = buildStandardQuantTable("luminance", 95);
    const chroma = buildStandardQuantTable("chrominance", 95);
    const packTable = (id: number, natural: Uint16Array) => {
      const out = new Uint8Array(65);
      out[0] = id;
      for (let k = 0; k < 64; k += 1) {
        out[1 + k] = natural[JPEG_ZIGZAG_TO_NATURAL[k]!]!;
      }
      return out;
    };
    const dqtPayload = join(packTable(0, luma), packTable(1, chroma));
    const dqtLen = new Uint8Array(2);
    new DataView(dqtLen.buffer).setUint16(0, dqtPayload.byteLength + 2, false);
    const sofPayload = Uint8Array.of(8, 2, 0, 2, 0, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1);
    const sofLen = new Uint8Array(2);
    new DataView(sofLen.buffer).setUint16(0, sofPayload.byteLength + 2, false);
    const jpg = join(
      Uint8Array.of(0xff, 0xd8),
      Uint8Array.of(0xff, 0xdb),
      dqtLen,
      dqtPayload,
      Uint8Array.of(0xff, 0xc0),
      sofLen,
      sofPayload,
      Uint8Array.of(0xff, 0xd9),
    );

    const jpgCtx = inspectForensicContext(jpg.buffer as ArrayBuffer, {
      format: "image/jpeg",
      width: 512,
      height: 512,
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: null,
    });
    expect(jpgCtx.jpegFingerprint).toMatchObject({
      estimatedQuality: 95,
      subsampling: "4:4:4",
      progressive: false,
      dqtTableCount: 2,
      matchesStandardAnnexK: true,
      encoderHint: "software-libjpeg-pillow",
      doubleCompressionSuspected: false,
    });

    const pngCtx = inspectForensicContext(
      join(PNG_SIG, pngChunk("IEND", new Uint8Array())).buffer as ArrayBuffer,
      {
        format: "image/png",
        width: 512,
        height: 512,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      },
    );
    expect(pngCtx.jpegFingerprint).toBeNull();
  });
});
