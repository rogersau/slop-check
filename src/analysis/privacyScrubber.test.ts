import { describe, expect, it } from "vite-plus/test";
import {
  buildCleanFilename,
  defaultScrubFormat,
  scrubImageMetadata,
  verifyScrubbedBytes,
  type CleanImageEncoder,
} from "./privacyScrubber";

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

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32be(data.byteLength), enc.encode(type), data, new Uint8Array(4));
}

function makeCleanJpegBytes(): Uint8Array {
  // Minimal JFIF JPEG (SOI + APP0 JFIF + EOI), zero EXIF/XMP/IPTC/COM
  const jfif = join(enc.encode("JFIF\0"), Uint8Array.of(1, 1, 1, 0, 72, 0, 72, 0, 0));
  return join(
    Uint8Array.of(0xff, 0xd8),
    Uint8Array.of(0xff, 0xe0),
    u16be(jfif.byteLength + 2),
    jfif,
    Uint8Array.of(0xff, 0xd9),
  );
}

function makeCleanPngBytes(): Uint8Array {
  // Valid minimal PNG with IHDR + sRGB + IDAT + IEND (no eXIf, no tEXt/iTXt/zTXt)
  const ihdr = join(u32be(4), u32be(4), Uint8Array.of(8, 2, 0, 0, 0));
  return join(
    PNG_SIG,
    pngChunk("IHDR", ihdr),
    pngChunk("sRGB", Uint8Array.of(0)),
    pngChunk("IDAT", Uint8Array.of(0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01)),
    pngChunk("IEND", new Uint8Array()),
  );
}

function makeCleanWebpBytes(): Uint8Array {
  const vp8 = join(enc.encode("VP8 "), u32le(10), new Uint8Array(10));
  return join(enc.encode("RIFF"), u32le(4 + vp8.byteLength), enc.encode("WEBP"), vp8);
}

function makeDirtyJpegWithGpsAndSoftware(): Uint8Array {
  const softBytes = enc.encode("CameraApp 2.0\0");
  const ifd0Start = 8;
  const ifd0Count = 2; // Software + GPS pointer
  const gpsStart = ifd0Start + 2 + ifd0Count * 12 + 4;
  const gpsSize = 2 + 2 * 12 + 4;
  const softOff = gpsStart + gpsSize;
  const tiff = new Uint8Array(softOff + softBytes.byteLength);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, ifd0Start, false);
  view.setUint16(ifd0Start, ifd0Count, false);
  // Software
  view.setUint16(ifd0Start + 2, 0x0131, false);
  view.setUint16(ifd0Start + 4, 2, false);
  view.setUint32(ifd0Start + 6, softBytes.byteLength, false);
  view.setUint32(ifd0Start + 10, softOff, false);
  // GPS IFD pointer
  view.setUint16(ifd0Start + 14, 0x8825, false);
  view.setUint16(ifd0Start + 16, 4, false);
  view.setUint32(ifd0Start + 18, 1, false);
  view.setUint32(ifd0Start + 22, gpsStart, false);
  view.setUint16(gpsStart, 2, false);
  tiff.set(softBytes, softOff);

  const exifPayload = join(enc.encode("Exif\0\0"), tiff);
  return join(
    Uint8Array.of(0xff, 0xd8),
    Uint8Array.of(0xff, 0xe1),
    u16be(exifPayload.byteLength + 2),
    exifPayload,
    Uint8Array.of(0xff, 0xd9),
  );
}

describe("privacyScrubber", () => {
  it("picks sensible default scrub formats and privacy-safe filenames", () => {
    expect(defaultScrubFormat("image/jpeg")).toBe("image/jpeg");
    expect(defaultScrubFormat("image/png")).toBe("image/png");
    expect(defaultScrubFormat("image/webp")).toBe("image/webp");
    expect(defaultScrubFormat("image/avif")).toBe("image/jpeg");
    expect(defaultScrubFormat(null)).toBe("image/jpeg");

    expect(buildCleanFilename("image/jpeg")).toBe("clean-copy.jpg");
    expect(buildCleanFilename("image/png")).toBe("clean-copy.png");
    expect(buildCleanFilename("image/webp")).toBe("clean-copy.webp");
  });

  it("verifies clean JPEG, PNG (with sRGB), and WebP files as 0 GPS and 0 metadata blocks", async () => {
    const cases = [
      { format: "image/jpeg" as const, bytes: makeCleanJpegBytes() },
      { format: "image/png" as const, bytes: makeCleanPngBytes() },
      { format: "image/webp" as const, bytes: makeCleanWebpBytes() },
    ];

    for (const item of cases) {
      const check = await verifyScrubbedBytes(item.bytes.buffer as ArrayBuffer, {
        format: item.format,
        width: 4,
        height: 4,
      });
      expect(check.verifiedClean, item.format).toBe(true);
      expect(check.gpsRemoved).toBe(true);
      expect(check.hasGpsRemaining).toBe(false);
      expect(check.metadataEntriesRemaining).toBe(0);
      expect(check.metadataBlocksRemaining).toBe(0);
      expect(check.cameraRemaining).toBe(false);
      expect(check.softwareRemaining).toBe(0);
    }
  });

  it("fails post-verification when GPS, EXIF, or PNG prompt text remains", async () => {
    const dirtyJpeg = makeDirtyJpegWithGpsAndSoftware();
    const jpegCheck = await verifyScrubbedBytes(dirtyJpeg.buffer as ArrayBuffer, {
      format: "image/jpeg",
      width: 640,
      height: 480,
    });
    expect(jpegCheck.verifiedClean).toBe(false);
    expect(jpegCheck.hasGpsRemaining).toBe(true);
    expect(jpegCheck.gpsRemoved).toBe(false);
    expect(jpegCheck.exifRemaining).toBe(true);
    expect(jpegCheck.metadataBlocksRemaining).toBeGreaterThan(0);

    const dirtyPng = join(
      PNG_SIG,
      pngChunk(
        "tEXt",
        join(enc.encode("parameters"), Uint8Array.of(0), enc.encode("secret prompt")),
      ),
      pngChunk("IEND", new Uint8Array()),
    );
    const pngCheck = await verifyScrubbedBytes(dirtyPng.buffer as ArrayBuffer, {
      format: "image/png",
      width: 512,
      height: 512,
    });
    expect(pngCheck.verifiedClean).toBe(false);
    expect(pngCheck.pngTextRemaining).toBe(true);
    expect(pngCheck.metadataEntriesRemaining).toBe(1);
    expect(pngCheck.redactedFieldsRemaining).toBe(1);
  });

  it("scrubs into a derived clean Blob, auto-verifies cleanliness, and leaves original Blob bytes untouched", async () => {
    const originalBytes = makeDirtyJpegWithGpsAndSoftware();
    const snapshotBefore = new Uint8Array(originalBytes);
    const originalBlob = new Blob([originalBytes as BlobPart], { type: "image/jpeg" });

    const cleanEncoder: CleanImageEncoder = async (_src, targetMime) => {
      const outBytes =
        targetMime === "image/png"
          ? makeCleanPngBytes()
          : targetMime === "image/webp"
            ? makeCleanWebpBytes()
            : makeCleanJpegBytes();
      return {
        blob: new Blob([outBytes as BlobPart], { type: targetMime }),
        width: 800,
        height: 600,
      };
    };

    const result = await scrubImageMetadata(originalBlob, {
      format: "image/jpeg",
      quality: 0.9,
      encoder: cleanEncoder,
    });

    expect(result.format).toBe("image/jpeg");
    expect(result.filename).toBe("clean-copy.jpg");
    expect(result.c2paRemoved).toBe(true);
    expect(result.verification.verifiedClean).toBe(true);
    expect(result.verification.hasGpsRemaining).toBe(false);
    expect(result.verification.metadataBlocksRemaining).toBe(0);
    expect(result.originalBytes).toBe(originalBlob.size);
    expect(result.blob).not.toBe(originalBlob);

    // Original Blob must be byte-for-byte unchanged
    const afterOriginal = new Uint8Array(await originalBlob.arrayBuffer());
    expect(afterOriginal).toEqual(snapshotBefore);
  });

  it("detects actual output format via magic bytes if browser falls back from WebP to PNG", async () => {
    const originalBlob = new Blob([makeDirtyJpegWithGpsAndSoftware() as BlobPart], {
      type: "image/jpeg",
    });

    const fallbackPngEncoder: CleanImageEncoder = async () => ({
      blob: new Blob([makeCleanPngBytes() as BlobPart], { type: "image/png" }),
      width: 4,
      height: 4,
    });

    const result = await scrubImageMetadata(originalBlob, {
      format: "image/webp",
      encoder: fallbackPngEncoder,
    });

    expect(result.format).toBe("image/png");
    expect(result.filename).toBe("clean-copy.png");
    expect(result.verification.verifiedClean).toBe(true);
  });

  it("reports verifiedClean: false if an encoder fails to strip metadata", async () => {
    const dirtyBytes = makeDirtyJpegWithGpsAndSoftware();
    const originalBlob = new Blob([dirtyBytes as BlobPart], { type: "image/jpeg" });

    const passthroughEncoder: CleanImageEncoder = async (src) => ({
      blob: new Blob([await src.arrayBuffer()], { type: "image/jpeg" }),
      width: 640,
      height: 480,
    });

    const result = await scrubImageMetadata(originalBlob, {
      format: "image/jpeg",
      encoder: passthroughEncoder,
    });

    expect(result.verification.verifiedClean).toBe(false);
    expect(result.verification.hasGpsRemaining).toBe(true);
    expect(result.verification.gpsRemoved).toBe(false);
    expect(result.verification.exifRemaining).toBe(true);
    expect(result.verification.summary).toMatch(/remaining metadata/i);
  });

  it("rejects empty Blobs cleanly", async () => {
    await expect(scrubImageMetadata(new Blob([]))).rejects.toThrow(/empty image/i);
  });
});
