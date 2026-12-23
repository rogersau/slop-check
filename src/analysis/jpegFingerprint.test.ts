import { describe, expect, it } from "vite-plus/test";
import {
  buildStandardQuantTable,
  inspectJpegFingerprint,
  JPEG_ZIGZAG_TO_NATURAL,
} from "./jpegFingerprint";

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

function u16be(value: number): Uint8Array {
  const out = new Uint8Array(2);
  new DataView(out.buffer).setUint16(0, value, false);
  return out;
}

function jpegSegment(marker: number, payload: Uint8Array): Uint8Array {
  return join(Uint8Array.of(0xff, marker), u16be(payload.byteLength + 2), payload);
}

function encodeDqtTable(tableId: number, naturalValues: Uint16Array, precision: 8 | 16 = 8) {
  const pq = precision === 16 ? 1 : 0;
  const header = Uint8Array.of((pq << 4) | (tableId & 0x0f));
  if (precision === 8) {
    const body = new Uint8Array(64);
    for (let k = 0; k < 64; k += 1) {
      body[k] = Math.min(255, naturalValues[JPEG_ZIGZAG_TO_NATURAL[k]!]!);
    }
    return join(header, body);
  }
  const body = new Uint8Array(128);
  const view = new DataView(body.buffer);
  for (let k = 0; k < 64; k += 1) {
    view.setUint16(k * 2, naturalValues[JPEG_ZIGZAG_TO_NATURAL[k]!]!, false);
  }
  return join(header, body);
}

function makeSof(
  subsampling: "4:4:4" | "4:2:2" | "4:2:0" | "grayscale",
  options: { progressive?: boolean; width?: number; height?: number } = {},
): Uint8Array {
  const marker = options.progressive ? 0xc2 : 0xc0;
  const width = options.width ?? 1024;
  const height = options.height ?? 1024;
  const components =
    subsampling === "grayscale"
      ? Uint8Array.of(1, 1, 0x11, 0)
      : subsampling === "4:4:4"
        ? Uint8Array.of(3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1)
        : subsampling === "4:2:2"
          ? Uint8Array.of(3, 1, 0x21, 0, 2, 0x11, 1, 3, 0x11, 1)
          : Uint8Array.of(3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1);
  return jpegSegment(marker, join(Uint8Array.of(8), u16be(height), u16be(width), components));
}

function buildJpeg(...segments: Uint8Array[]): Uint8Array {
  return join(Uint8Array.of(0xff, 0xd8), ...segments, Uint8Array.of(0xff, 0xd9));
}

describe("inspectJpegFingerprint", () => {
  it("returns null for non-JPEG inputs", () => {
    expect(inspectJpegFingerprint(new Uint8Array())).toBeNull();
    expect(
      inspectJpegFingerprint(Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])),
    ).toBeNull();
    expect(inspectJpegFingerprint(enc.encode("RIFF\x10\x00\x00\x00WEBP"))).toBeNull();
  });

  it.each([100, 95, 90, 85, 75, 60, 50, 30])(
    "estimates exact IJG/Annex-K quality Q=%i across standard luminance and chrominance tables",
    (quality) => {
      const luma = buildStandardQuantTable("luminance", quality);
      const chroma = buildStandardQuantTable("chrominance", quality);
      // Pack both tables in a single DQT segment (common in libjpeg/Pillow)
      const dqt = jpegSegment(0xdb, join(encodeDqtTable(0, luma), encodeDqtTable(1, chroma)));
      const jpg = buildJpeg(dqt, makeSof("4:2:0"));

      const fp = inspectJpegFingerprint(jpg);
      expect(fp).not.toBeNull();
      expect(fp).toMatchObject({
        estimatedQuality: quality,
        subsampling: "4:2:0",
        progressive: false,
        dqtTableCount: 2,
        matchesStandardAnnexK: true,
        encoderHint: quality <= 70 ? "recompressed-low-quality" : "software-libjpeg-pillow",
        doubleCompressionSuspected: false,
      });
    },
  );

  it("parses 16-bit DQT tables (Pq=1) and detects progressive SOF2 and all subsampling modes", () => {
    const luma16 = buildStandardQuantTable("luminance", 25, false);
    const chroma16 = buildStandardQuantTable("chrominance", 25, false);
    const dqt0 = jpegSegment(0xdb, encodeDqtTable(0, luma16, 16));
    const dqt1 = jpegSegment(0xdb, encodeDqtTable(1, chroma16, 16));

    const progressive422 = inspectJpegFingerprint(
      buildJpeg(dqt0, dqt1, makeSof("4:2:2", { progressive: true })),
    );
    expect(progressive422).toMatchObject({
      estimatedQuality: 25,
      subsampling: "4:2:2",
      progressive: true,
      dqtTableCount: 2,
      matchesStandardAnnexK: true,
      encoderHint: "recompressed-low-quality",
    });
    expect(progressive422?.notes.some((n) => /progressive/i.test(n))).toBe(true);

    const gray = inspectJpegFingerprint(
      buildJpeg(
        jpegSegment(0xdb, encodeDqtTable(0, buildStandardQuantTable("luminance", 90))),
        makeSof("grayscale"),
      ),
    );
    expect(gray).toMatchObject({
      estimatedQuality: 90,
      subsampling: "grayscale",
      dqtTableCount: 1,
      matchesStandardAnnexK: true,
      encoderHint: "software-libjpeg-pillow",
    });
  });

  it("flags 4:4:4 standard software/AI saves with an explanatory note", () => {
    const dqt = jpegSegment(
      0xdb,
      join(
        encodeDqtTable(0, buildStandardQuantTable("luminance", 95)),
        encodeDqtTable(1, buildStandardQuantTable("chrominance", 95)),
      ),
    );
    const fp = inspectJpegFingerprint(buildJpeg(dqt, makeSof("4:4:4")));
    expect(fp).toMatchObject({
      estimatedQuality: 95,
      subsampling: "4:4:4",
      matchesStandardAnnexK: true,
      encoderHint: "software-libjpeg-pillow",
      doubleCompressionSuspected: false,
    });
    expect(fp?.notes.some((n) => n.includes("4:4:4"))).toBe(true);
  });

  it("distinguishes custom hardware camera quantization tables from standard Annex-K tables", () => {
    // Representative custom high-quality camera matrix (flat low steps, distinct shape from Annex-K)
    const customLuma = Uint16Array.from([
      2, 2, 2, 3, 4, 5, 6, 8, 2, 2, 2, 3, 4, 6, 8, 10, 2, 2, 3, 4, 5, 8, 10, 12, 3, 3, 4, 5, 7, 10,
      12, 15, 4, 4, 5, 7, 10, 13, 16, 18, 5, 6, 8, 10, 13, 16, 19, 22, 6, 8, 10, 12, 16, 19, 22, 25,
      8, 10, 12, 15, 18, 22, 25, 28,
    ]);
    const customChroma = Uint16Array.from([
      3, 3, 4, 6, 10, 14, 18, 20, 3, 4, 5, 8, 12, 16, 20, 22, 4, 5, 7, 10, 14, 18, 22, 24, 6, 8, 10,
      14, 18, 22, 24, 26, 10, 12, 14, 18, 22, 24, 26, 28, 14, 16, 18, 22, 24, 26, 28, 30, 18, 20,
      22, 24, 26, 28, 30, 32, 20, 22, 24, 26, 28, 30, 32, 34,
    ]);
    const dqt = jpegSegment(
      0xdb,
      join(encodeDqtTable(0, customLuma), encodeDqtTable(1, customChroma)),
    );
    const fp = inspectJpegFingerprint(buildJpeg(dqt, makeSof("4:2:2")));

    expect(fp).toMatchObject({
      subsampling: "4:2:2",
      dqtTableCount: 2,
      matchesStandardAnnexK: false,
      encoderHint: "hardware-camera-custom",
      doubleCompressionSuspected: false,
    });
    expect(fp?.estimatedQuality).not.toBeNull();
    expect(fp?.estimatedQuality ?? 0).toBeGreaterThanOrEqual(80);
    expect(fp?.estimatedQuality ?? 100).toBeLessThanOrEqual(99);
  });

  it("suspects double compression for mismatched luma/chroma qualities, EXIF + low-Q Annex-K, redefined DQT, and non-monotonic tables", () => {
    // 1. Mismatched luma (Q90) vs chroma (Q55)
    const mismatched = inspectJpegFingerprint(
      buildJpeg(
        jpegSegment(
          0xdb,
          join(
            encodeDqtTable(0, buildStandardQuantTable("luminance", 90)),
            encodeDqtTable(1, buildStandardQuantTable("chrominance", 55)),
          ),
        ),
        makeSof("4:2:0"),
      ),
    );
    expect(mismatched?.doubleCompressionSuspected).toBe(true);
    expect(mismatched?.matchesStandardAnnexK).toBe(false);

    // 2. EXIF segment paired with low-quality standard software table (Q65)
    const fakeExif = jpegSegment(0xe1, join(enc.encode("Exif\0\0"), new Uint8Array(12)));
    const reencodedWithExif = inspectJpegFingerprint(
      buildJpeg(
        fakeExif,
        jpegSegment(
          0xdb,
          join(
            encodeDqtTable(0, buildStandardQuantTable("luminance", 65)),
            encodeDqtTable(1, buildStandardQuantTable("chrominance", 65)),
          ),
        ),
        makeSof("4:2:0"),
      ),
    );
    expect(reencodedWithExif?.doubleCompressionSuspected).toBe(true);
    expect(reencodedWithExif?.encoderHint).toBe("recompressed-low-quality");

    // 3. Redefined DQT slot 0
    const redefined = inspectJpegFingerprint(
      buildJpeg(
        jpegSegment(0xdb, encodeDqtTable(0, buildStandardQuantTable("luminance", 90))),
        jpegSegment(0xdb, encodeDqtTable(0, buildStandardQuantTable("luminance", 85))),
        makeSof("grayscale"),
      ),
    );
    expect(redefined?.doubleCompressionSuspected).toBe(true);

    // 4. Non-monotonic frequency inversion (high frequencies smaller than DC/low frequencies)
    const inverted = new Uint16Array(64).fill(5);
    inverted[0] = 40;
    inverted[1] = 30;
    inverted[8] = 30;
    const invertedFp = inspectJpegFingerprint(
      buildJpeg(jpegSegment(0xdb, encodeDqtTable(0, inverted)), makeSof("grayscale")),
    );
    expect(invertedFp?.doubleCompressionSuspected).toBe(true);
  });

  it("handles bare, malformed, or truncated JPEG segments safely without throwing", () => {
    const bare = inspectJpegFingerprint(Uint8Array.of(0xff, 0xd8, 0xff, 0xd9));
    expect(bare).toEqual({
      estimatedQuality: null,
      subsampling: "unknown",
      progressive: false,
      dqtTableCount: 0,
      matchesStandardAnnexK: false,
      encoderHint: "unknown",
      doubleCompressionSuspected: false,
      notes: [],
    });

    const truncatedDqt = Uint8Array.of(0xff, 0xd8, 0xff, 0xdb, 0x00, 0x20, 0x00, 16, 11, 10);
    expect(inspectJpegFingerprint(truncatedDqt)?.dqtTableCount).toBe(0);
  });
});
