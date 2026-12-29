import { afterEach, describe, expect, it, vi } from "vite-plus/test";
import {
  classifyThumbnailComparison,
  compareEmbeddedThumbnailToMain,
  computeDHash64,
  computeLumaGridMad,
  extractEmbeddedExifThumbnail,
  formatDHashHex,
  hammingDistance64,
  MAX_EXIF_THUMBNAIL_BYTES,
} from "./exifThumbnail";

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

function u16(v: number, le = false): Uint8Array {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v, le);
  return b;
}

function u32(v: number, le = false): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v, le);
  return b;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32(data.byteLength, false), enc.encode(type), data, new Uint8Array(4));
}

function webpChunk(type: string, data: Uint8Array): Uint8Array {
  const pad = data.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
  return join(enc.encode(type), u32(data.byteLength, true), data, pad);
}

function bmffBox(type: string, payload: Uint8Array): Uint8Array {
  return join(u32(8 + payload.byteLength, false), enc.encode(type), payload);
}

function bmffFullBox(type: string, version: number, payload: Uint8Array): Uint8Array {
  return bmffBox(type, join(Uint8Array.of(version, 0, 0, 0), payload));
}

function makeMinimalJpegThumbnail(width = 160, height = 120): Uint8Array {
  // Valid JPEG SOI + SOF0 (with exact width/height) + EOI
  const sofPayload = join(
    Uint8Array.of(8),
    u16(height, false),
    u16(width, false),
    Uint8Array.of(3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1),
  );
  return join(
    Uint8Array.of(0xff, 0xd8),
    Uint8Array.of(0xff, 0xc0),
    u16(sofPayload.byteLength + 2, false),
    sofPayload,
    Uint8Array.of(0xff, 0xd9),
  );
}

function buildTiffWithIfd1Thumbnail(options: {
  littleEndian?: boolean;
  thumbBytes: Uint8Array;
  declaredLength?: number;
  declaredOffset?: number;
  orientation?: number;
  cyclicIfd1?: boolean;
  omitIfd1?: boolean;
}): Uint8Array {
  const le = options.littleEndian ?? false;
  const ifd0Count = options.orientation !== undefined ? 1 : 0;
  const ifd0Start = 8;
  const ifd0Size = 2 + ifd0Count * 12 + 4;
  const ifd1Start = ifd0Start + ifd0Size;
  const ifd1Size = options.omitIfd1 ? 0 : 2 + 2 * 12 + 4;
  const thumbStart = ifd1Start + ifd1Size;

  const tiff = new Uint8Array(thumbStart + options.thumbBytes.byteLength);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode(le ? "II" : "MM"), 0);
  view.setUint16(2, 42, le);
  view.setUint32(4, ifd0Start, le);

  let pos = ifd0Start;
  view.setUint16(pos, ifd0Count, le);
  pos += 2;
  if (options.orientation !== undefined) {
    view.setUint16(pos, 0x0112, le);
    view.setUint16(pos + 2, 3, le);
    view.setUint32(pos + 4, 1, le);
    view.setUint16(pos + 8, options.orientation, le);
    pos += 12;
  }

  view.setUint32(pos, options.cyclicIfd1 ? ifd0Start : options.omitIfd1 ? 0 : ifd1Start, le);

  if (!options.omitIfd1) {
    pos = ifd1Start;
    view.setUint16(pos, 2, le);
    pos += 2;
    // 0x0201 JPEGInterchangeFormat
    view.setUint16(pos, 0x0201, le);
    view.setUint16(pos + 2, 4, le);
    view.setUint32(pos + 4, 1, le);
    view.setUint32(pos + 8, options.declaredOffset ?? thumbStart, le);
    pos += 12;
    // 0x0202 JPEGInterchangeFormatLength
    view.setUint16(pos, 0x0202, le);
    view.setUint16(pos + 2, 4, le);
    view.setUint32(pos + 4, 1, le);
    view.setUint32(pos + 8, options.declaredLength ?? options.thumbBytes.byteLength, le);
    pos += 12;
    view.setUint32(pos, 0, le);
  }

  tiff.set(options.thumbBytes, thumbStart);
  return tiff;
}

function wrapJpegExif(tiff: Uint8Array): ArrayBuffer {
  const exif = join(enc.encode("Exif\0\0"), tiff);
  return join(
    Uint8Array.of(0xff, 0xd8, 0xff, 0xe1),
    u16(exif.byteLength + 2, false),
    exif,
    Uint8Array.of(0xff, 0xd9),
  ).buffer as ArrayBuffer;
}

function wrapPngExif(tiff: Uint8Array): ArrayBuffer {
  return join(PNG_SIG, pngChunk("eXIf", tiff), pngChunk("IEND", new Uint8Array()))
    .buffer as ArrayBuffer;
}

function wrapWebpExif(tiff: Uint8Array, withPrefix = false): ArrayBuffer {
  const payload = withPrefix ? join(enc.encode("Exif\0\0"), tiff) : tiff;
  const chunk = webpChunk("EXIF", payload);
  return join(enc.encode("RIFF"), u32(4 + chunk.byteLength, true), enc.encode("WEBP"), chunk)
    .buffer as ArrayBuffer;
}

function wrapAvifExif(tiff: Uint8Array, inIdat = false): ArrayBuffer {
  const ftyp = bmffBox(
    "ftyp",
    join(enc.encode("avif"), u32(0, false), enc.encode("mif1"), enc.encode("avif")),
  );
  const exifPayload = join(u32(6, false), enc.encode("Exif\0\0"), tiff);

  const buildMeta = (mdatDataStart: number) => {
    const infe = bmffFullBox("infe", 2, join(u16(1, false), u16(0, false), enc.encode("Exif\0")));
    const iinf = bmffFullBox("iinf", 0, join(u16(1, false), infe));
    const iloc = bmffFullBox(
      "iloc",
      1,
      join(
        Uint8Array.of(0x44, 0x00),
        u16(1, false),
        u16(1, false),
        u16(inIdat ? 1 : 0, false),
        u16(0, false),
        u16(1, false),
        u32(inIdat ? 0 : mdatDataStart, false),
        u32(exifPayload.byteLength, false),
      ),
    );
    const children = inIdat ? [iinf, iloc, bmffBox("idat", exifPayload)] : [iinf, iloc];
    return bmffFullBox("meta", 0, join(...children));
  };

  if (inIdat) {
    return join(ftyp, buildMeta(0)).buffer as ArrayBuffer;
  }
  const dummyMeta = buildMeta(0);
  const mdatDataStart = ftyp.byteLength + dummyMeta.byteLength + 8;
  return join(ftyp, buildMeta(mdatDataStart), bmffBox("mdat", exifPayload)).buffer as ArrayBuffer;
}

describe("extractEmbeddedExifThumbnail", () => {
  it("extracts valid JPEG EXIF thumbnails across JPEG (MM/II), PNG, WebP, and AVIF containers", () => {
    const thumb = makeMinimalJpegThumbnail(160, 120);

    const cases: { name: string; buffer: ArrayBuffer; expectedSource: string }[] = [
      {
        name: "JPEG big-endian",
        buffer: wrapJpegExif(
          buildTiffWithIfd1Thumbnail({ littleEndian: false, thumbBytes: thumb }),
        ),
        expectedSource: "jpeg-exif",
      },
      {
        name: "JPEG little-endian",
        buffer: wrapJpegExif(buildTiffWithIfd1Thumbnail({ littleEndian: true, thumbBytes: thumb })),
        expectedSource: "jpeg-exif",
      },
      {
        name: "PNG eXIf",
        buffer: wrapPngExif(buildTiffWithIfd1Thumbnail({ littleEndian: true, thumbBytes: thumb })),
        expectedSource: "png-exif",
      },
      {
        name: "WebP raw EXIF",
        buffer: wrapWebpExif(
          buildTiffWithIfd1Thumbnail({ littleEndian: false, thumbBytes: thumb }),
        ),
        expectedSource: "webp-exif",
      },
      {
        name: "WebP prefixed EXIF",
        buffer: wrapWebpExif(
          buildTiffWithIfd1Thumbnail({ littleEndian: true, thumbBytes: thumb }),
          true,
        ),
        expectedSource: "webp-exif",
      },
      {
        name: "AVIF mdat Exif",
        buffer: wrapAvifExif(
          buildTiffWithIfd1Thumbnail({ littleEndian: false, thumbBytes: thumb }),
          false,
        ),
        expectedSource: "avif-exif",
      },
      {
        name: "AVIF idat Exif",
        buffer: wrapAvifExif(
          buildTiffWithIfd1Thumbnail({ littleEndian: true, thumbBytes: thumb }),
          true,
        ),
        expectedSource: "avif-exif",
      },
    ];

    for (const tc of cases) {
      const before = new Uint8Array(tc.buffer).slice();
      const result = extractEmbeddedExifThumbnail(tc.buffer);
      expect(result.status, tc.name).toBe("found");
      if (result.status === "found") {
        expect(result.source, tc.name).toBe(tc.expectedSource);
        expect(result.width, tc.name).toBe(160);
        expect(result.height, tc.name).toBe(120);
        expect(result.bytes).toEqual(thumb);
        expect(result.byteLength).toBe(thumb.byteLength);
      }
      // Original buffer remains untouched
      expect(new Uint8Array(tc.buffer)).toEqual(before);
    }
  });

  it("trims single NUL even-byte TIFF alignment padding after FF D9 and rejects invalid signatures", () => {
    const paddedThumb = join(makeMinimalJpegThumbnail(120, 90), Uint8Array.of(0x00));
    const paddedRes = extractEmbeddedExifThumbnail(
      wrapJpegExif(buildTiffWithIfd1Thumbnail({ thumbBytes: paddedThumb })),
    );
    expect(paddedRes.status).toBe("found");
    if (paddedRes.status === "found") {
      expect(paddedRes.bytes[paddedRes.bytes.byteLength - 2]).toBe(0xff);
      expect(paddedRes.bytes[paddedRes.bytes.byteLength - 1]).toBe(0xd9);
    }

    // Missing EOI (FF D9)
    const badEoi = Uint8Array.of(0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0xaa, 0xbb);
    const badEoiRes = extractEmbeddedExifThumbnail(
      wrapJpegExif(buildTiffWithIfd1Thumbnail({ thumbBytes: badEoi })),
    );
    expect(badEoiRes.status).toBe("rejected");

    // Missing SOI (FF D8)
    const badSoi = Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0xff, 0xd9);
    const badSoiRes = extractEmbeddedExifThumbnail(
      wrapJpegExif(buildTiffWithIfd1Thumbnail({ thumbBytes: badSoi })),
    );
    expect(badSoiRes.status).toBe("rejected");
  });

  it("enforces the 256 KiB bound, out-of-bounds offset checks, and cyclic IFD1 protection", () => {
    const thumb = makeMinimalJpegThumbnail(160, 120);

    // Oversized declared length (> 256 KiB)
    const oversizedRes = extractEmbeddedExifThumbnail(
      wrapPngExif(
        buildTiffWithIfd1Thumbnail({
          thumbBytes: thumb,
          declaredLength: MAX_EXIF_THUMBNAIL_BYTES + 1,
        }),
      ),
    );
    expect(oversizedRes.status).toBe("rejected");
    if (oversizedRes.status === "rejected") {
      expect(oversizedRes.reason).toContain("256 KiB");
    }

    // Out-of-bounds offset
    const oobRes = extractEmbeddedExifThumbnail(
      wrapJpegExif(
        buildTiffWithIfd1Thumbnail({
          thumbBytes: thumb,
          declaredOffset: 99999,
        }),
      ),
    );
    expect(oobRes.status).toBe("rejected");

    // Cyclic IFD1 pointer pointing back to IFD0
    const cyclicRes = extractEmbeddedExifThumbnail(
      wrapJpegExif(
        buildTiffWithIfd1Thumbnail({
          thumbBytes: thumb,
          cyclicIfd1: true,
        }),
      ),
    );
    expect(cyclicRes.status).toBe("rejected");

    // No IFD1 present -> not_found
    const noIfd1Res = extractEmbeddedExifThumbnail(
      wrapJpegExif(
        buildTiffWithIfd1Thumbnail({
          thumbBytes: new Uint8Array(),
          omitIfd1: true,
        }),
      ),
    );
    expect(noIfd1Res.status).toBe("not_found");
  });
});

describe("perceptual thumbnail comparison helpers", () => {
  it("computes deterministic 64-bit dHash, Hamming distances, and 8×8 luma MAD", () => {
    // Monotonically increasing gradient across every row -> every left < right -> 0x0000000000000000
    const asc = new Float32Array(72);
    const desc = new Float32Array(72);
    for (let y = 0; y < 8; y += 1) {
      for (let x = 0; x < 9; x += 1) {
        asc[y * 9 + x] = x / 8;
        desc[y * 9 + x] = (8 - x) / 8;
      }
    }
    const hAsc = computeDHash64(asc);
    const hDesc = computeDHash64(desc);
    expect(formatDHashHex(hAsc)).toBe("0000000000000000");
    expect(formatDHashHex(hDesc)).toBe("ffffffffffffffff");
    expect(hammingDistance64(hAsc, hAsc)).toBe(0);
    expect(hammingDistance64(hAsc, hDesc)).toBe(64);

    // 8x8 luma MAD handles both [0..1] and [0..255] grids
    const black = new Float32Array(64).fill(0);
    const white01 = new Float32Array(64).fill(1);
    const white255 = new Float32Array(64).fill(255);
    expect(computeLumaGridMad(black, black)).toBe(0);
    expect(computeLumaGridMad(black, white01)).toBe(1);
    expect(computeLumaGridMad(black, white255)).toBe(1);
  });

  it("classifies matches, minor-diff, and mismatch honestly", () => {
    const matchRes = classifyThumbnailComparison({
      mainWidth: 4000,
      mainHeight: 3000,
      thumbWidth: 160,
      thumbHeight: 120,
      dHashDistance: 3,
      lumaMad: 0.04,
    });
    expect(matchRes.verdict).toBe("matches");
    expect(matchRes.aspectRatioDelta).toBe(0);

    const minorRes = classifyThumbnailComparison({
      mainWidth: 4000,
      mainHeight: 3000,
      thumbWidth: 160,
      thumbHeight: 120,
      dHashDistance: 12,
      lumaMad: 0.08,
    });
    expect(minorRes.verdict).toBe("minor-diff");

    const cropMismatch = classifyThumbnailComparison({
      mainWidth: 1200,
      mainHeight: 1200, // square crop
      thumbWidth: 160,
      thumbHeight: 106, // original 3:2 landscape
      dHashDistance: 24,
      lumaMad: 0.25,
    });
    expect(cropMismatch.verdict).toBe("mismatch");
    expect(cropMismatch.explanation).toMatch(/cropped or edited/i);
    expect(cropMismatch.aspectRatioDelta).toBeGreaterThan(0.3);

    // Solid black vs solid white (dHash=0, lumaMad=1) still caught as mismatch
    const toneSwapMismatch = classifyThumbnailComparison({
      mainWidth: 800,
      mainHeight: 600,
      thumbWidth: 160,
      thumbHeight: 120,
      dHashDistance: 0,
      lumaMad: 0.95,
    });
    expect(toneSwapMismatch.verdict).toBe("mismatch");
  });

  describe("compareEmbeddedThumbnailToMain browser pipeline", () => {
    afterEach(() => {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    });

    it("compares main vs thumbnail bitmaps locally, closes bitmaps, and aligns EXIF orientation", async () => {
      const closeMain = vi.fn();
      const closeThumb = vi.fn();

      // Main image (portrait 300x400 with bright top half, dark bottom half)
      const mainBitmap = {
        width: 300,
        height: 400,
        close: closeMain,
        tag: "main",
      };
      // Unrotated sensor thumbnail (landscape 160x120; left half bright, right half dark -> matches main when rotated 90 deg CW for Orientation=6)
      const thumbBitmap = {
        width: 160,
        height: 120,
        close: closeThumb,
        tag: "thumb",
      };

      let callIndex = 0;
      vi.stubGlobal(
        "createImageBitmap",
        vi.fn(async () => {
          callIndex += 1;
          return callIndex === 1 ? mainBitmap : thumbBitmap;
        }),
      );

      vi.stubGlobal("document", {
        createElement: () => {
          let w = 0;
          let h = 0;
          let lastTag = "";
          let rotatedCw = false;
          return {
            get width() {
              return w;
            },
            set width(val: number) {
              w = val;
            },
            get height() {
              return h;
            },
            set height(val: number) {
              h = val;
            },
            getContext: () => ({
              imageSmoothingEnabled: true,
              imageSmoothingQuality: "medium",
              save() {
                rotatedCw = false;
              },
              restore() {},
              transform(a: number, b: number, c: number) {
                if (a === 0 && b === 1 && c === -1) rotatedCw = true;
              },
              drawImage(src: { tag: string }) {
                lastTag = src.tag;
              },
              getImageData(_x: number, _y: number, gw: number, gh: number) {
                const data = new Uint8ClampedArray(gw * gh * 4);
                for (let y = 0; y < gh; y += 1) {
                  for (let x = 0; x < gw; x += 1) {
                    let bright: boolean;
                    if (lastTag === "main" || rotatedCw) {
                      bright = y < gh / 2;
                    } else {
                      bright = x < gw / 2;
                    }
                    const v = bright ? 240 : 20;
                    const idx = (y * gw + x) * 4;
                    data[idx] = v;
                    data[idx + 1] = v;
                    data[idx + 2] = v;
                    data[idx + 3] = 255;
                  }
                }
                return { data };
              },
            }),
          };
        },
      });

      const thumbBytes = makeMinimalJpegThumbnail(160, 120);
      const tiffWithOrientation6 = buildTiffWithIfd1Thumbnail({
        thumbBytes,
        orientation: 6,
      });
      const mainJpegBytes = new Uint8Array(wrapJpegExif(tiffWithOrientation6));
      const mainBlob = new Blob([mainJpegBytes], { type: "image/jpeg" });

      const comparison = await compareEmbeddedThumbnailToMain(mainBlob, thumbBytes);
      expect(comparison.verdict).toBe("matches");
      expect(comparison.orientationAdjusted).toBe(true);
      expect(comparison.thumbWidth).toBe(120);
      expect(comparison.thumbHeight).toBe(160);
      expect(comparison.dHashDistance).toBe(0);
      expect(comparison.lumaMad).toBe(0);
      expect(closeMain).toHaveBeenCalledTimes(1);
      expect(closeThumb).toHaveBeenCalledTimes(1);
    });
  });
});
