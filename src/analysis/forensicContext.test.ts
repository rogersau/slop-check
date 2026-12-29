import { describe, expect, it } from "vite-plus/test";
import { buildC2paReport, type C2paReport } from "./c2paReport";
import {
  extractSafeMetadataInventory,
  inspectForensicContext,
  MAX_SAFE_METADATA_ENTRIES,
  REDACTED_VALUE,
} from "./forensicContext";
import { buildStandardQuantTable, JPEG_ZIGZAG_TO_NATURAL } from "./jpegFingerprint";
import type { MetadataReport } from "./metadata";

const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const ADOBE_XMP_UUID = Uint8Array.from([
  0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
]);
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

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32be(data.byteLength), enc.encode(type), data, new Uint8Array(4));
}

function bmffBox(type: string, payload: Uint8Array): Uint8Array {
  return join(u32be(8 + payload.byteLength), enc.encode(type), payload);
}

function bmffFullBox(
  type: string,
  version: number,
  flags: number,
  payload: Uint8Array,
): Uint8Array {
  const header = Uint8Array.of(version, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff);
  return bmffBox(type, join(header, payload));
}

function makeIccProfile(desc: string): Uint8Array {
  const descAscii = enc.encode(`${desc}\0`);
  const tagPayload = join(enc.encode("desc"), u32be(0), u32be(descAscii.byteLength), descAscii);
  const tagOffset = 128 + 4 + 12;
  const header = new Uint8Array(128);
  return join(
    header,
    u32be(1), // 1 tag
    enc.encode("desc"),
    u32be(tagOffset),
    u32be(tagPayload.byteLength),
    tagPayload,
  );
}

function makeRichCameraTiff(
  options: {
    make?: string;
    model?: string;
    lens?: string;
    dateTimeOriginal?: string;
    software?: string;
    artist?: string;
    cameraOwner?: string;
    withGps?: boolean;
  } = {},
): Uint8Array {
  const makeBytes = enc.encode(`${options.make ?? "Leica Camera AG"}\0`);
  const modelBytes = enc.encode(`${options.model ?? "LEICA M11-P"}\0`);
  const dateBytes = enc.encode(`${options.dateTimeOriginal ?? "2026:12:20 14:22:00"}\0`);
  const lensBytes = enc.encode(`${options.lens ?? "Summilux-M 35mm f/1.4"}\0`);
  const softwareBytes = options.software ? enc.encode(`${options.software}\0`) : null;
  const artistBytes = options.artist ? enc.encode(`${options.artist}\0`) : null;
  const ownerBytes = options.cameraOwner ? enc.encode(`${options.cameraOwner}\0`) : null;

  const ifd0Count = 3 + (options.withGps ? 1 : 0) + (softwareBytes ? 1 : 0) + (artistBytes ? 1 : 0);
  const ifd0Start = 8;
  const ifd0Size = 2 + ifd0Count * 12 + 4;
  const exifStart = ifd0Start + ifd0Size;
  const exifCount = 3 + (ownerBytes ? 1 : 0);
  const exifSize = 2 + exifCount * 12 + 4;
  const gpsStart = exifStart + exifSize;
  const gpsSize = options.withGps ? 2 + 2 * 12 + 4 : 0;
  let dataCursor = gpsStart + gpsSize;

  const alloc = (bytes: Uint8Array | null) => {
    if (!bytes) return 0;
    const off = dataCursor;
    dataCursor += bytes.byteLength;
    return off;
  };

  const makeOff = alloc(makeBytes);
  const modelOff = alloc(modelBytes);
  const dateOff = alloc(dateBytes);
  const lensOff = alloc(lensBytes);
  const softwareOff = alloc(softwareBytes);
  const artistOff = alloc(artistBytes);
  const ownerOff = alloc(ownerBytes);

  const tiff = new Uint8Array(dataCursor);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, ifd0Start, false);

  let pos = ifd0Start;
  view.setUint16(pos, ifd0Count, false);
  pos += 2;
  const writeEntry = (tag: number, type: number, count: number, valOrOff: number) => {
    view.setUint16(pos, tag, false);
    view.setUint16(pos + 2, type, false);
    view.setUint32(pos + 4, count, false);
    if (type === 3 && count === 1) view.setUint16(pos + 8, valOrOff, false);
    else view.setUint32(pos + 8, valOrOff, false);
    pos += 12;
  };

  writeEntry(0x010f, 2, makeBytes.byteLength, makeOff);
  writeEntry(0x0110, 2, modelBytes.byteLength, modelOff);
  if (softwareBytes) writeEntry(0x0131, 2, softwareBytes.byteLength, softwareOff);
  if (artistBytes) writeEntry(0x013b, 2, artistBytes.byteLength, artistOff);
  writeEntry(0x8769, 4, 1, exifStart);
  if (options.withGps) writeEntry(0x8825, 4, 1, gpsStart);

  pos = exifStart;
  view.setUint16(pos, exifCount, false);
  pos += 2;
  writeEntry(0x9003, 2, dateBytes.byteLength, dateOff);
  writeEntry(0x8827, 3, 1, 200);
  writeEntry(0xa434, 2, lensBytes.byteLength, lensOff);
  if (ownerBytes) writeEntry(0xa430, 2, ownerBytes.byteLength, ownerOff);

  if (options.withGps) {
    view.setUint16(gpsStart, 2, false); // 2 GPS tags present (no coordinates ever read)
  }

  tiff.set(makeBytes, makeOff);
  tiff.set(modelBytes, modelOff);
  tiff.set(dateBytes, dateOff);
  tiff.set(lensBytes, lensOff);
  if (softwareBytes) tiff.set(softwareBytes, softwareOff);
  if (artistBytes) tiff.set(artistBytes, artistOff);
  if (ownerBytes) tiff.set(ownerBytes, ownerOff);

  return tiff;
}

function makeCameraJpeg(
  options: {
    withGps?: boolean;
    artist?: string;
    cameraOwner?: string;
    comment?: string;
  } = {},
): ArrayBuffer {
  const tiff = makeRichCameraTiff(options);
  const exifPayload = join(enc.encode("Exif\0\0"), tiff);
  const segLen = u16be(exifPayload.byteLength + 2);
  const parts: Uint8Array[] = [
    Uint8Array.of(0xff, 0xd8),
    Uint8Array.of(0xff, 0xe1),
    segLen,
    exifPayload,
  ];
  if (options.comment) {
    const comBytes = enc.encode(options.comment);
    parts.push(Uint8Array.of(0xff, 0xfe), u16be(comBytes.byteLength + 2), comBytes);
  }
  parts.push(Uint8Array.of(0xff, 0xd9));
  return join(...parts).buffer as ArrayBuffer;
}

function makeAvifFixture(
  options: {
    items?: { id: number; kind: "Exif" | "xmp"; payload: Uint8Array; inIdat?: boolean }[];
    colrBox?: Uint8Array;
    uuidXmp?: Uint8Array;
    uuidInsideMeta?: boolean;
  } = {},
): ArrayBuffer {
  const ftyp = bmffBox(
    "ftyp",
    join(enc.encode("avif"), u32be(0), enc.encode("mif1"), enc.encode("avif")),
  );
  const items = options.items ?? [];
  const fileItems = items.filter((item) => !item.inIdat);
  const idatItems = items.filter((item) => item.inIdat);

  const buildMeta = (mdatDataStart: number) => {
    const metaChildren: Uint8Array[] = [];

    if (items.length > 0) {
      const infeBoxes = items.map((item) => {
        if (item.kind === "Exif") {
          return bmffFullBox(
            "infe",
            2,
            0,
            join(u16be(item.id), u16be(0), enc.encode("Exif"), Uint8Array.of(0)),
          );
        }
        return bmffFullBox(
          "infe",
          2,
          0,
          join(
            u16be(item.id),
            u16be(0),
            enc.encode("mime"),
            Uint8Array.of(0),
            enc.encode("application/rdf+xml\0"),
          ),
        );
      });
      metaChildren.push(bmffFullBox("iinf", 0, 0, join(u16be(items.length), ...infeBoxes)));

      let mdatCursor = mdatDataStart;
      let idatCursor = 0;
      const ilocEntries: Uint8Array[] = [];
      for (const item of items) {
        const cm = item.inIdat ? 1 : 0;
        const offset = item.inIdat ? idatCursor : mdatCursor;
        if (item.inIdat) idatCursor += item.payload.byteLength;
        else mdatCursor += item.payload.byteLength;

        ilocEntries.push(
          join(
            u16be(item.id),
            u16be(cm), // construction_method
            u16be(0), // data_reference_index
            u16be(1), // extent_count
            u32be(offset),
            u32be(item.payload.byteLength),
          ),
        );
      }
      // iloc version 1, offsetSize=4, lengthSize=4, baseOffsetSize=0, indexSize=0
      metaChildren.push(
        bmffFullBox(
          "iloc",
          1,
          0,
          join(Uint8Array.of(0x44, 0x00), u16be(items.length), ...ilocEntries),
        ),
      );
    }

    if (options.colrBox) {
      const ipco = bmffBox("ipco", options.colrBox);
      metaChildren.push(bmffBox("iprp", ipco));
    }

    if (options.uuidXmp && options.uuidInsideMeta) {
      metaChildren.push(bmffBox("uuid", join(ADOBE_XMP_UUID, options.uuidXmp)));
    }

    if (idatItems.length > 0) {
      metaChildren.push(bmffBox("idat", join(...idatItems.map((item) => item.payload))));
    }

    return bmffFullBox("meta", 0, 0, join(...metaChildren));
  };

  const dummyMeta = buildMeta(0);
  const mdatDataStart = ftyp.byteLength + dummyMeta.byteLength + 8;
  const realMeta = buildMeta(mdatDataStart);
  const parts: Uint8Array[] = [ftyp, realMeta];
  if (fileItems.length > 0) {
    parts.push(bmffBox("mdat", join(...fileItems.map((item) => item.payload))));
  }
  if (options.uuidXmp && !options.uuidInsideMeta) {
    parts.push(bmffBox("uuid", join(ADOBE_XMP_UUID, options.uuidXmp)));
  }
  return join(...parts).buffer as ArrayBuffer;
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
      focalLengthMm: null,
      focalLength35mm: null,
      apertureFNumber: null,
      shutterSeconds: null,
      iso: 200,
      flash: null,
      whiteBalance: null,
      exposureBias: null,
      meteringMode: null,
      modifiedAt: null,
    });
    expect(ctx.hasEmbeddedThumbnail).toBe(false);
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
    const segLen = u16be(gpsExif.byteLength + 2);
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
    const dqtLen = u16be(dqtPayload.byteLength + 2);
    const sofPayload = Uint8Array.of(8, 2, 0, 2, 0, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1);
    const sofLen = u16be(sofPayload.byteLength + 2);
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

  describe("AVIF ISOBMFF metadata, GPS, ICC colr, and stripped-reencode fix", () => {
    it("reads AVIF Exif camera, GPS presence, redacted PII, and ICC colr without triggering stripped-reencode", () => {
      const secretArtist = "PRIVATE_ARTIST_NAME_9941";
      const secretOwner = "PRIVATE_OWNER_SERIAL_9941";
      const tiff = makeRichCameraTiff({
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: "iPhone 16 Pro back camera 6.765mm f/1.78",
        software: "iOS 19.1",
        artist: secretArtist,
        cameraOwner: secretOwner,
        withGps: true,
      });
      // AVIF Exif item: 4-byte exif_tiff_header_offset (=6 to skip "Exif\0\0")
      const exifPayload = join(u32be(6), enc.encode("Exif\0\0"), tiff);
      const icc = makeIccProfile("Display P3");
      const colr = bmffBox("colr", join(enc.encode("prof"), icc));

      const avif = makeAvifFixture({
        items: [{ id: 1, kind: "Exif", payload: exifPayload }],
        colrBox: colr,
      });

      const ctx = inspectForensicContext(avif, {
        format: "image/avif",
        width: 1080,
        height: 1080,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });

      expect(ctx.camera).toEqual({
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: "iPhone 16 Pro back camera 6.765mm f/1.78",
        capturedAt: "2026-12-20 14:22",
        exposure: "ISO 200",
        focalLengthMm: null,
        focalLength35mm: null,
        apertureFNumber: null,
        shutterSeconds: null,
        iso: 200,
        flash: null,
        whiteBalance: null,
        exposureBias: null,
        meteringMode: null,
        modifiedAt: null,
      });
      expect(ctx.hasEmbeddedThumbnail).toBe(false);
      expect(ctx.software).toContain("iOS 19.1");
      expect(ctx.privacy.hasGps).toBe(true);
      expect(ctx.privacy.piiFieldCount).toBe(2);
      expect(ctx.colorProfile).toBe("Display P3");
      expect(ctx.containerBlocks).toMatchObject({
        hasExif: true,
        hasIcc: true,
        hasXmp: false,
      });
      // Must NOT falsely trigger stripped-reencode on an AVIF with Exif!
      expect(ctx.deliveryClues).toEqual([]);
      // Must NEVER leak PII values
      const serialized = JSON.stringify(ctx);
      expect(serialized).not.toContain(secretArtist);
      expect(serialized).not.toContain(secretOwner);
    });

    it("detects GPS and PII in AVIF XMP mime item (including idat) and XMP uuid box without leaking coordinates", () => {
      const secretLat = "37,46.49N";
      const secretLon = "122,25.16W";
      const secretAuthor = "SECRET_XMP_AUTHOR_7721";
      const xmpPacket = enc.encode(
        `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" exif:GPSLatitude="${secretLat}" exif:GPSLongitude="${secretLon}"><dc:creator>${secretAuthor}</dc:creator></rdf:Description></rdf:RDF></x:xmpmeta>`,
      );

      // 1) XMP via mime item stored in idat (constructionMethod=1)
      const avifMime = makeAvifFixture({
        items: [{ id: 2, kind: "xmp", payload: xmpPacket, inIdat: true }],
      });
      const mimeCtx = inspectForensicContext(avifMime, {
        format: "image/avif",
        width: 1200,
        height: 800,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });
      expect(mimeCtx.privacy.hasGps).toBe(true);
      expect(mimeCtx.privacy.piiFieldCount).toBe(1);
      expect(mimeCtx.containerBlocks?.hasXmp).toBe(true);
      expect(mimeCtx.deliveryClues).toEqual([]);
      expect(JSON.stringify(mimeCtx)).not.toContain(secretLat);
      expect(JSON.stringify(mimeCtx)).not.toContain(secretLon);
      expect(JSON.stringify(mimeCtx)).not.toContain(secretAuthor);

      // 2) XMP via top-level ISOBMFF uuid box
      const avifUuid = makeAvifFixture({
        uuidXmp: xmpPacket,
      });
      const uuidCtx = inspectForensicContext(avifUuid, {
        format: "image/avif",
        width: 1200,
        height: 800,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });
      expect(uuidCtx.privacy.hasGps).toBe(true);
      expect(uuidCtx.containerBlocks?.hasXmp).toBe(true);
      expect(uuidCtx.deliveryClues).toEqual([]);
      expect(JSON.stringify(uuidCtx)).not.toContain(secretLat);
    });

    it("decodes AVIF nclx color profiles and still flags genuinely stripped AVIF files", () => {
      // nclx: primaries=9 (BT.2020), transfer=16 (PQ), matrix=9, fullRange=1
      const nclxColr = bmffBox(
        "colr",
        join(enc.encode("nclx"), u16be(9), u16be(16), u16be(9), Uint8Array.of(0x80)),
      );
      const strippedAvifWithColr = makeAvifFixture({ colrBox: nclxColr });

      const ctx = inspectForensicContext(strippedAvifWithColr, {
        format: "image/avif",
        width: 1080,
        height: 1080,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });

      expect(ctx.colorProfile).toBe("Rec. 2020 (PQ)");
      expect(ctx.privacy.hasGps).toBe(false);
      expect(ctx.containerBlocks?.metadataBlockCount).toBe(0);
      expect(ctx.deliveryClues).toHaveLength(1);
      expect(ctx.deliveryClues[0]?.id).toBe("stripped-reencode");
    });

    it("reads AVIF rICC colr profiles and suppresses stripped-reencode when minimal EXIF exists without camera fields", () => {
      // Minimal valid big-endian TIFF with 0 IFD0 entries (no camera fields)
      const minimalTiff = new Uint8Array(16);
      const view = new DataView(minimalTiff.buffer);
      minimalTiff.set(enc.encode("MM"), 0);
      view.setUint16(2, 42, false);
      view.setUint32(4, 8, false);
      view.setUint16(8, 0, false);

      const exifPayload = join(u32be(0), minimalTiff);
      const rIccColr = bmffBox(
        "colr",
        join(enc.encode("rICC"), makeIccProfile("sRGB IEC61966-2.1")),
      );

      const avif = makeAvifFixture({
        items: [{ id: 1, kind: "Exif", payload: exifPayload }],
        colrBox: rIccColr,
      });

      const ctx = inspectForensicContext(avif, {
        format: "image/avif",
        width: 1080,
        height: 1080,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });

      expect(ctx.camera).toBeNull();
      expect(ctx.colorProfile).toBe("sRGB IEC61966-2.1");
      expect(ctx.containerBlocks?.hasExif).toBe(true);
      expect(ctx.containerBlocks?.hasIcc).toBe(true);
      expect(ctx.deliveryClues).toEqual([]);
    });
  });

  describe("extractSafeMetadataInventory", () => {
    it("produces categorized safe entries with explicit redaction badges for GPS, prompts, PII, and comments", () => {
      const secretArtist = "SECRET_ARTIST_CANARY_1122";
      const secretComment = "SECRET_JPEG_COM_CANARY_1122";
      const jpg = makeCameraJpeg({
        withGps: true,
        artist: secretArtist,
        comment: secretComment,
      });

      const metadata: MetadataReport = {
        entries: [
          { source: "jpeg-exif", field: "Software", value: "Adobe Lightroom 7", bytes: 17 },
          { source: "jpeg-iptc", field: "iptc:Credit", value: "Editorial Studio", bytes: 16 },
          {
            source: "jpeg-xmp",
            field: "iptcExt:DigitalSourceType",
            value: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
            bytes: 61,
          },
          { source: "png-text", field: "parameters", value: null, bytes: 512 },
        ],
        limitsHit: [],
        skippedReason: null,
      };

      const c2pa: C2paReport = {
        ...buildC2paReport(null),
        manifestPresent: true,
        activeLabel: "urn:uuid:test",
        validationState: "Trusted",
        signature: { issuer: "Example Trust CA", commonName: "Signer", time: null, alg: "es256" },
        claimGenerator: ["CameraApp/1.0"],
      };

      const inventory = extractSafeMetadataInventory(jpg, {
        format: "image/jpeg",
        width: 4000,
        height: 3000,
        metadata,
        c2pa,
      });

      expect(inventory.length).toBeLessThanOrEqual(MAX_SAFE_METADATA_ENTRIES);
      expect(inventory.some((e) => e.category === "file" && e.key === "File:Format")).toBe(true);
      expect(inventory.some((e) => e.category === "camera" && e.key === "EXIF:Make")).toBe(true);
      expect(
        inventory.some((e) => e.category === "software" && e.value === "Adobe Lightroom 7"),
      ).toBe(true);
      expect(inventory.some((e) => e.category === "iptc" && e.key === "iptc:Credit")).toBe(true);
      expect(inventory.some((e) => e.category === "container" && e.key === "C2PA:Validation")).toBe(
        true,
      );

      const gpsEntry = inventory.find((e) => e.key === "EXIF:GPSInfo");
      expect(gpsEntry).toMatchObject({
        redacted: true,
        redactionKind: "gps",
        value: REDACTED_VALUE,
      });

      const artistEntry = inventory.find((e) => e.key === "EXIF:Artist");
      expect(artistEntry).toMatchObject({
        redacted: true,
        redactionKind: "pii",
        value: REDACTED_VALUE,
      });

      const promptEntry = inventory.find((e) => e.key === "parameters");
      expect(promptEntry).toMatchObject({
        category: "png",
        redacted: true,
        redactionKind: "prompt",
        value: REDACTED_VALUE,
        bytes: 512,
      });

      const comEntry = inventory.find((e) => e.key === "JPEG:COM");
      expect(comEntry).toMatchObject({
        category: "container",
        redacted: true,
        value: REDACTED_VALUE,
      });

      const serialized = JSON.stringify(inventory);
      expect(serialized).not.toContain(secretArtist);
      expect(serialized).not.toContain(secretComment);
    });

    it("redacts unknown PNG text chunks and strictly bounds inventory length", () => {
      const secretText = "SECRET_CUSTOM_PNG_NOTE_8831";
      const chunks: Uint8Array[] = [PNG_SIG];
      for (let i = 0; i < 40; i += 1) {
        chunks.push(
          pngChunk(
            "tEXt",
            join(enc.encode(`CustomNote${i}`), Uint8Array.of(0), enc.encode(secretText)),
          ),
        );
      }
      chunks.push(pngChunk("IEND", new Uint8Array()));
      const png = join(...chunks);

      const manyMetadataEntries: MetadataReport = {
        entries: Array.from({ length: 64 }, (_, i) => ({
          source: "png-text" as const,
          field: `prompt_${i}`,
          value: null,
          bytes: 100,
        })),
        limitsHit: [],
        skippedReason: null,
      };

      const inventory = extractSafeMetadataInventory(png.buffer as ArrayBuffer, {
        format: "image/png",
        width: 512,
        height: 512,
        metadata: manyMetadataEntries,
        c2pa: null,
      });

      expect(inventory.length).toBeLessThanOrEqual(MAX_SAFE_METADATA_ENTRIES);
      expect(JSON.stringify(inventory)).not.toContain(secretText);
      const customChunk = inventory.find((e) => e.key === "PNG:CustomNote0");
      expect(customChunk).toMatchObject({
        category: "png",
        redacted: true,
        value: REDACTED_VALUE,
      });
    });
  });

  describe("extended safe camera EXIF and IFD1 thumbnail presence", () => {
    function buildExtendedCameraTiff(
      options: {
        littleEndian?: boolean;
        dateTime?: string;
        dateTimeOriginal?: string;
        withThumbnail?: boolean;
        thumbnailLengthOverride?: number;
        cyclicIfd1?: boolean;
      } = {},
    ): Uint8Array {
      const le = options.littleEndian ?? false;
      const makeBytes = enc.encode("Apple\0");
      const modelBytes = enc.encode("iPhone 16 Pro\0");
      const lensBytes = enc.encode("iPhone 16 Pro back triple camera 6.765mm f/1.78\0");
      const origDateBytes = enc.encode(`${options.dateTimeOriginal ?? "2026:12:20 14:22:00"}\0`);
      const modDateBytes = enc.encode(`${options.dateTime ?? "2026:12:20 15:10:00"}\0`);
      const fakeThumbBytes = Uint8Array.of(0xff, 0xd8, 0xff, 0xe0, 0x00, 0x02, 0xff, 0xd9);

      const ifd0Count = 4; // Make, Model, DateTime, ExifIFD
      const ifd0Start = 8;
      const ifd0Size = 2 + ifd0Count * 12 + 4;
      const exifStart = ifd0Start + ifd0Size;
      const exifCount = 11;
      const exifSize = 2 + exifCount * 12 + 4;
      const ifd1Start = exifStart + exifSize;
      const ifd1Size = options.withThumbnail ? 2 + 2 * 12 + 4 : 0;
      let dataCursor = ifd1Start + ifd1Size;

      const alloc = (len: number) => {
        const off = dataCursor;
        dataCursor += len;
        return off;
      };

      const makeOff = alloc(makeBytes.byteLength);
      const modelOff = alloc(modelBytes.byteLength);
      const modDateOff = alloc(modDateBytes.byteLength);
      const origDateOff = alloc(origDateBytes.byteLength);
      const lensOff = alloc(lensBytes.byteLength);
      const shutterOff = alloc(8);
      const fnumOff = alloc(8);
      const focalOff = alloc(8);
      const biasOff = alloc(8);
      const thumbOff = options.withThumbnail ? alloc(fakeThumbBytes.byteLength) : 0;

      const tiff = new Uint8Array(dataCursor);
      const view = new DataView(tiff.buffer);
      tiff.set(enc.encode(le ? "II" : "MM"), 0);
      view.setUint16(2, 42, le);
      view.setUint32(4, ifd0Start, le);

      let pos = ifd0Start;
      view.setUint16(pos, ifd0Count, le);
      pos += 2;
      const writeEntry = (tag: number, type: number, count: number, valOrOff: number) => {
        view.setUint16(pos, tag, le);
        view.setUint16(pos + 2, type, le);
        view.setUint32(pos + 4, count, le);
        if (type === 3 && count === 1) view.setUint16(pos + 8, valOrOff, le);
        else view.setUint32(pos + 8, valOrOff, le);
        pos += 12;
      };

      writeEntry(0x010f, 2, makeBytes.byteLength, makeOff);
      writeEntry(0x0110, 2, modelBytes.byteLength, modelOff);
      writeEntry(0x0132, 2, modDateBytes.byteLength, modDateOff);
      writeEntry(0x8769, 4, 1, exifStart);
      // IFD0 next-IFD pointer -> IFD1 (or cycle / 0)
      view.setUint32(
        pos,
        options.cyclicIfd1 ? ifd0Start : options.withThumbnail ? ifd1Start : 0,
        le,
      );

      pos = exifStart;
      view.setUint16(pos, exifCount, le);
      pos += 2;
      writeEntry(0x9003, 2, origDateBytes.byteLength, origDateOff);
      writeEntry(0xa434, 2, lensBytes.byteLength, lensOff);
      writeEntry(0x829a, 5, 1, shutterOff); // ExposureTime 1/1000
      writeEntry(0x829d, 5, 1, fnumOff); // FNumber 178/100 = f/1.78
      writeEntry(0x8827, 3, 1, 80); // ISO 80
      writeEntry(0x920a, 5, 1, focalOff); // FocalLength 6765/1000 = 6.77 mm
      writeEntry(0xa405, 3, 1, 24); // FocalLengthIn35mmFilm = 24
      writeEntry(0x9209, 3, 1, 0x18); // Flash: Did not fire (auto)
      writeEntry(0xa403, 3, 1, 0); // WhiteBalance: Auto
      writeEntry(0x9204, 10, 1, biasOff); // ExposureBiasValue: -7/10 = -0.7 EV
      writeEntry(0x9207, 3, 1, 5); // MeteringMode: Multi-segment (pattern)
      view.setUint32(pos, 0, le);

      if (options.withThumbnail) {
        pos = ifd1Start;
        view.setUint16(pos, 2, le);
        pos += 2;
        writeEntry(0x0201, 4, 1, thumbOff);
        writeEntry(0x0202, 4, 1, options.thumbnailLengthOverride ?? fakeThumbBytes.byteLength);
        view.setUint32(pos, 0, le);
        tiff.set(fakeThumbBytes, thumbOff);
      }

      tiff.set(makeBytes, makeOff);
      tiff.set(modelBytes, modelOff);
      tiff.set(modDateBytes, modDateOff);
      tiff.set(origDateBytes, origDateOff);
      tiff.set(lensBytes, lensOff);
      view.setUint32(shutterOff, 1, le);
      view.setUint32(shutterOff + 4, 1000, le);
      view.setUint32(fnumOff, 178, le);
      view.setUint32(fnumOff + 4, 100, le);
      view.setUint32(focalOff, 6765, le);
      view.setUint32(focalOff + 4, 1000, le);
      view.setInt32(biasOff, -7, le);
      view.setInt32(biasOff + 4, 10, le);

      return tiff;
    }

    it("extracts extended safe camera fields and IFD1 thumbnail presence without decoding bytes", () => {
      const tiff = buildExtendedCameraTiff({ littleEndian: true, withThumbnail: true });
      const exifPayload = join(enc.encode("Exif\0\0"), tiff);
      const jpg = join(
        Uint8Array.of(0xff, 0xd8, 0xff, 0xe1),
        u16be(exifPayload.byteLength + 2),
        exifPayload,
        Uint8Array.of(0xff, 0xd9),
      );

      const ctx = inspectForensicContext(jpg.buffer as ArrayBuffer, {
        format: "image/jpeg",
        width: 4032,
        height: 3024,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });

      expect(ctx.camera).toEqual({
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: "iPhone 16 Pro back triple camera 6.765mm f/1.78",
        capturedAt: "2026-12-20 14:22",
        exposure: "1/1000 s · f/1.8 · ISO 80 · 7 mm",
        focalLengthMm: 6.77,
        focalLength35mm: 24,
        apertureFNumber: 1.78,
        shutterSeconds: 0.001,
        iso: 80,
        flash: "Did not fire (auto)",
        whiteBalance: "Auto",
        exposureBias: "-0.7 EV",
        meteringMode: "Multi-segment (pattern)",
        modifiedAt: "2026-12-20 15:10",
      });
      expect(ctx.hasEmbeddedThumbnail).toBe(true);
      expect(
        ctx.metadataInventory?.some(
          (entry) =>
            entry.key === "EXIF:EmbeddedThumbnail" &&
            entry.value === "Present (hidden until revealed)",
        ),
      ).toBe(true);
      // Never stores raw thumbnail bytes inside ForensicContext
      expect(JSON.stringify(ctx)).not.toContain("255,216,255");
    });

    it("ignores cyclic IFD1 pointers, zero-length thumbnails, and non-date DateTime payloads safely", () => {
      const zeroThumbTiff = buildExtendedCameraTiff({
        withThumbnail: true,
        thumbnailLengthOverride: 0,
        dateTime: "SECRET_NOT_A_DATE_9911",
      });
      const png = join(
        PNG_SIG,
        pngChunk("eXIf", zeroThumbTiff),
        pngChunk("IEND", new Uint8Array()),
      );
      const ctx = inspectForensicContext(png.buffer as ArrayBuffer, {
        format: "image/png",
        width: 800,
        height: 600,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });
      expect(ctx.hasEmbeddedThumbnail).toBe(false);
      expect(ctx.camera?.modifiedAt).toBeNull();
      expect(JSON.stringify(ctx)).not.toContain("SECRET_NOT_A_DATE_9911");

      const cyclicTiff = buildExtendedCameraTiff({ cyclicIfd1: true });
      const cyclicPng = join(
        PNG_SIG,
        pngChunk("eXIf", cyclicTiff),
        pngChunk("IEND", new Uint8Array()),
      );
      const cyclicCtx = inspectForensicContext(cyclicPng.buffer as ArrayBuffer, {
        format: "image/png",
        width: 800,
        height: 600,
        metadata: { entries: [], limitsHit: [], skippedReason: null },
        c2pa: null,
      });
      expect(cyclicCtx.hasEmbeddedThumbnail).toBe(false);
    });
  });
});
