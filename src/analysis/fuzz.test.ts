import { describe, expect, it } from "vite-plus/test";
import { validateImageBytes } from "../../shared/imageInfo";
import { inspectForensicContext } from "./forensicContext";
import { parseMetadata } from "./metadata";
import { metadataFindings } from "./metadataRules";

const enc = new TextEncoder();
const PNG_SIG = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function join(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.slice().buffer as ArrayBuffer;
}

function u16(value: number, littleEndian: boolean): Uint8Array {
  const out = new Uint8Array(2);
  new DataView(out.buffer).setUint16(0, value, littleEndian);
  return out;
}

function u32(value: number, littleEndian: boolean): Uint8Array {
  const out = new Uint8Array(4);
  new DataView(out.buffer).setUint32(0, value, littleEndian);
  return out;
}

function createRng(seed: number) {
  let state = seed >>> 0;
  function nextU32(): number {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  }
  return {
    nextU32,
    nextByte(): number {
      return nextU32() & 0xff;
    },
    int(min: number, maxExclusive: number): number {
      return min + (nextU32() % (maxExclusive - min));
    },
    bytes(length: number): Uint8Array {
      const out = new Uint8Array(length);
      for (let i = 0; i < length; i += 1) {
        out[i] = nextU32() & 0xff;
      }
      return out;
    },
    mutate(source: Uint8Array): Uint8Array {
      const copy = source.slice();
      if (copy.byteLength === 0) return copy;
      const mode = this.int(0, 5);
      if (mode === 0) {
        // Flip 1..4 random bytes
        const flips = this.int(1, 5);
        for (let i = 0; i < flips; i += 1) {
          copy[this.int(0, copy.byteLength)] = this.nextByte();
        }
        return copy;
      }
      if (mode === 1) {
        // Corrupt a 32-bit length/offset field
        if (copy.byteLength >= 12) {
          const at = this.int(0, copy.byteLength - 4);
          const nasty = [0, 1, 0x7fffffff, 0xffffffff, 0x00100001][this.int(0, 5)]!;
          new DataView(copy.buffer).setUint32(at, nasty, this.int(0, 2) === 0);
        }
        return copy;
      }
      if (mode === 2) {
        // Truncate at random offset
        return copy.subarray(0, this.int(0, copy.byteLength));
      }
      if (mode === 3) {
        // Splice random bytes into the middle
        const at = this.int(0, copy.byteLength);
        const extra = this.bytes(this.int(1, 16));
        return join(copy.subarray(0, at), extra, copy.subarray(at));
      }
      // Bit-flip single bit inside header or payload
      const pos = this.int(0, copy.byteLength);
      copy[pos] = copy[pos]! ^ (1 << this.int(0, 8));
      return copy;
    },
  };
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32(data.byteLength, false), enc.encode(type), data, new Uint8Array(4));
}

function buildValidPngSeed(): Uint8Array {
  const ihdr = new Uint8Array(13);
  const view = new DataView(ihdr.buffer);
  view.setUint32(0, 32, false);
  view.setUint32(4, 32, false);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const xmp = enc.encode(
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="SeedTool"/></rdf:RDF></x:xmpmeta>',
  );
  const itxt = join(enc.encode("XML:com.adobe.xmp"), Uint8Array.of(0, 0, 0, 0, 0), xmp);
  return join(
    PNG_SIG,
    pngChunk("IHDR", ihdr),
    pngChunk("tEXt", join(enc.encode("Software"), Uint8Array.of(0), enc.encode("SeedApp"))),
    pngChunk("iTXt", itxt),
    pngChunk("IEND", new Uint8Array()),
  );
}

function buildMinimalTiff(software = "SeedCam\0"): Uint8Array {
  const value = enc.encode(software);
  const tiff = new Uint8Array(8 + 2 + 12 + 4 + value.byteLength);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, 8, false);
  view.setUint16(8, 1, false);
  view.setUint16(10, 0x0131, false);
  view.setUint16(12, 2, false);
  view.setUint32(14, value.byteLength, false);
  view.setUint32(18, 26, false);
  tiff.set(value, 26);
  return tiff;
}

function buildValidJpegSeed(): Uint8Array {
  const exif = join(enc.encode("Exif\0\0"), buildMinimalTiff());
  const app1 = join(Uint8Array.of(0xff, 0xe1), u16(exif.byteLength + 2, false), exif);
  // SOF0: precision=8, height=32, width=32, 1 component
  const sofPayload = Uint8Array.of(8, 0, 32, 0, 32, 1, 1, 0x11, 0);
  const sof0 = join(Uint8Array.of(0xff, 0xc0), u16(sofPayload.byteLength + 2, false), sofPayload);
  return join(Uint8Array.of(0xff, 0xd8), app1, sof0, Uint8Array.of(0xff, 0xd9));
}

function webpChunk(type: string, data: Uint8Array): Uint8Array {
  const pad = data.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
  return join(enc.encode(type), u32(data.byteLength, true), data, pad);
}

function buildValidWebpSeed(): Uint8Array {
  const vp8x = new Uint8Array(10);
  // width-1 = 31, height-1 = 31
  vp8x[4] = 31;
  vp8x[7] = 31;
  const exif = buildMinimalTiff();
  const payload = join(webpChunk("VP8X", vp8x), webpChunk("EXIF", exif));
  return join(enc.encode("RIFF"), u32(payload.byteLength + 4, true), enc.encode("WEBP"), payload);
}

function bmffBox(type: string, payload: Uint8Array): Uint8Array {
  return join(u32(8 + payload.byteLength, false), enc.encode(type), payload);
}

function bmffFullBox(type: string, version: number, payload: Uint8Array): Uint8Array {
  return bmffBox(type, join(Uint8Array.of(version, 0, 0, 0), payload));
}

function buildValidAvifSeed(): Uint8Array {
  const ftyp = bmffBox(
    "ftyp",
    join(enc.encode("avif"), u32(0, false), enc.encode("mif1"), enc.encode("avif")),
  );
  const ispe = bmffFullBox("ispe", 0, join(u32(32, false), u32(32, false)));
  const iprp = bmffBox("iprp", bmffBox("ipco", ispe));
  const infe = bmffFullBox("infe", 2, join(u16(1, false), u16(0, false), enc.encode("Exif")));
  const iinf = bmffFullBox("iinf", 0, join(u16(1, false), infe));
  const exifPayload = join(u32(0, false), buildMinimalTiff());

  const makeMeta = (offset: number) => {
    const iloc = bmffFullBox(
      "iloc",
      0,
      join(
        Uint8Array.of(0x44, 0x00),
        u16(1, false),
        u16(1, false),
        u16(0, false),
        u16(1, false),
        u32(offset, false),
        u32(exifPayload.byteLength, false),
      ),
    );
    return bmffFullBox("meta", 0, join(iprp, iinf, iloc));
  };

  const dummyMeta = makeMeta(0);
  const mdatDataStart = ftyp.byteLength + dummyMeta.byteLength + 8;
  return join(ftyp, makeMeta(mdatDataStart), bmffBox("mdat", exifPayload));
}

async function deflateBytes(data: Uint8Array): Promise<Uint8Array> {
  const body = new Response(toArrayBuffer(data)).body;
  if (body === null) throw new Error("test runtime has no response body");
  const compressed = body.pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(compressed).arrayBuffer());
}

describe("deterministic parser fuzz and adversarial property tests", () => {
  const seeds = [
    { name: "png", format: "image/png", bytes: buildValidPngSeed() },
    { name: "jpeg", format: "image/jpeg", bytes: buildValidJpegSeed() },
    { name: "webp", format: "image/webp", bytes: buildValidWebpSeed() },
    { name: "avif", format: "image/avif", bytes: buildValidAvifSeed() },
  ] as const;

  it("validates all 4 synthetic fuzz seeds before mutation", () => {
    for (const seed of seeds) {
      const validation = validateImageBytes(toArrayBuffer(seed.bytes));
      expect(validation.ok, seed.name).toBe(true);
    }
  });

  it("survives deterministic PRNG mutations across PNG, JPEG, WebP, AVIF, and random buffers within bounded runtime", async () => {
    const startedAt = performance.now();
    const rng = createRng(0x5eed_cafe);

    for (const seed of seeds) {
      for (let i = 0; i < 60; i += 1) {
        const mutated = rng.mutate(seed.bytes);
        const buf = toArrayBuffer(mutated);
        const validation = validateImageBytes(buf);
        expect(typeof validation.ok).toBe("boolean");

        const metadata = await parseMetadata(buf);
        expect(Array.isArray(metadata.entries)).toBe(true);
        expect(metadata.entries.length).toBeLessThanOrEqual(64);
        for (const item of metadata.entries) {
          expect(item.bytes).toBeLessThanOrEqual(1024 * 1024);
          if (item.value !== null) {
            expect(Array.from(item.value).length).toBeLessThanOrEqual(200);
          }
        }

        const forensic = inspectForensicContext(buf, {
          format: seed.format,
          width: 32,
          height: 32,
          metadata,
          c2pa: null,
        });
        expect(typeof forensic.privacy.hasGps).toBe("boolean");
        expect(forensic.software.length).toBeLessThanOrEqual(6);
      }
    }

    // Pure random buffers of varied lengths
    for (let i = 0; i < 40; i += 1) {
      const raw = rng.bytes(rng.int(0, 1024));
      const buf = toArrayBuffer(raw);
      validateImageBytes(buf);
      const metadata = await parseMetadata(buf);
      inspectForensicContext(buf, { format: "image/png", metadata, c2pa: null });
    }

    expect(performance.now() - startedAt).toBeLessThan(2000);
  });

  it("handles truncation at every byte boundary for PNG, JPEG, WebP, and AVIF without throwing", async () => {
    const startedAt = performance.now();
    for (const seed of seeds) {
      for (let len = 0; len < seed.bytes.byteLength; len += 1) {
        const slice = seed.bytes.subarray(0, len);
        const buf = toArrayBuffer(slice);
        const validation = validateImageBytes(buf);
        expect(typeof validation.ok).toBe("boolean");

        const metadata = await parseMetadata(buf);
        expect(Array.isArray(metadata.entries)).toBe(true);
        expect(Array.isArray(metadata.limitsHit)).toBe(true);

        const forensic = inspectForensicContext(buf, {
          format: seed.format,
          metadata,
          c2pa: null,
        });
        expect(forensic.privacy.redactedFieldCount).toBeGreaterThanOrEqual(0);
      }
    }
    expect(performance.now() - startedAt).toBeLessThan(2000);
  });

  it("rejects oversized chunk and box length headers honestly", async () => {
    const hugePng = join(PNG_SIG, u32(0x7fff_ffff, false), enc.encode("tEXt"), Uint8Array.of(1, 2));
    expect(validateImageBytes(toArrayBuffer(hugePng)).ok).toBe(false);
    const pngRes = await parseMetadata(toArrayBuffer(hugePng));
    expect(pngRes.entries).toEqual([]);
    expect(pngRes.skippedReason).toMatch(/truncated/i);

    const hugeJpeg = Uint8Array.of(0xff, 0xd8, 0xff, 0xe1, 0xff, 0xff, 0x45, 0x78);
    expect(validateImageBytes(toArrayBuffer(hugeJpeg)).ok).toBe(false);
    const jpegRes = await parseMetadata(toArrayBuffer(hugeJpeg));
    expect(jpegRes.entries).toEqual([]);
    expect(jpegRes.skippedReason).toMatch(/truncated/i);

    const hugeWebp = join(
      enc.encode("RIFF"),
      u32(0xffff_ffff, true),
      enc.encode("WEBP"),
      enc.encode("EXIF"),
      u32(0xffff_ffff, true),
    );
    expect(validateImageBytes(toArrayBuffer(hugeWebp)).ok).toBe(false);
    const webpRes = await parseMetadata(toArrayBuffer(hugeWebp));
    expect(webpRes.entries).toEqual([]);
    expect(webpRes.skippedReason).toMatch(/truncated/i);

    const hugeAvif = join(
      bmffBox("ftyp", join(enc.encode("avif"), u32(0, false), enc.encode("avif"))),
      u32(1, false),
      enc.encode("meta"),
      u32(0x0010_0000, false),
      u32(0x0000_0000, false),
    );
    expect(validateImageBytes(toArrayBuffer(hugeAvif)).ok).toBe(false);
    const avifRes = await parseMetadata(toArrayBuffer(hugeAvif));
    expect(avifRes.entries).toEqual([]);
    inspectForensicContext(toArrayBuffer(hugeAvif), {
      format: "image/avif",
      metadata: avifRes,
      c2pa: null,
    });
  });

  it("stops PNG zTXt and iTXt zip bombs exceeding 1 MiB and cumulative 4 MiB limits", async () => {
    const startedAt = performance.now();
    const bombPlain = new Uint8Array(1024 * 1024 + 4096);
    const bombDeflated = await deflateBytes(bombPlain);

    // zTXt Software zip bomb
    const ztxtBomb = join(
      PNG_SIG,
      pngChunk("zTXt", join(enc.encode("Software"), Uint8Array.of(0, 0), bombDeflated)),
      pngChunk("IEND", new Uint8Array()),
    );
    const ztxtRes = await parseMetadata(toArrayBuffer(ztxtBomb));
    expect(ztxtRes.entries).toEqual([]);
    expect(ztxtRes.limitsHit).toContain("field exceeds 1 MiB");

    // Compressed iTXt parameters zip bomb
    const itxtParamsBomb = join(
      PNG_SIG,
      pngChunk("iTXt", join(enc.encode("parameters"), Uint8Array.of(0, 1, 0, 0, 0), bombDeflated)),
      pngChunk("IEND", new Uint8Array()),
    );
    const itxtParamsRes = await parseMetadata(toArrayBuffer(itxtParamsBomb));
    expect(itxtParamsRes.entries).toEqual([]);
    expect(itxtParamsRes.limitsHit).toContain("field exceeds 1 MiB");

    // Compressed iTXt XMP zip bomb
    const itxtXmpBomb = join(
      PNG_SIG,
      pngChunk(
        "iTXt",
        join(enc.encode("XML:com.adobe.xmp"), Uint8Array.of(0, 1, 0, 0, 0), bombDeflated),
      ),
      pngChunk("IEND", new Uint8Array()),
    );
    const itxtXmpRes = await parseMetadata(toArrayBuffer(itxtXmpBomb));
    expect(itxtXmpRes.entries).toEqual([]);
    expect(itxtXmpRes.limitsHit).toContain("field exceeds 1 MiB");

    // Cumulative 4 MiB limit across multiple valid < 1 MiB zTXt chunks
    const chunk900k = await deflateBytes(new Uint8Array(900 * 1024));
    const cumulativePng = join(
      PNG_SIG,
      ...Array.from({ length: 5 }, () =>
        pngChunk("zTXt", join(enc.encode("parameters"), Uint8Array.of(0, 0), chunk900k)),
      ),
      pngChunk("IEND", new Uint8Array()),
    );
    const cumulativeRes = await parseMetadata(toArrayBuffer(cumulativePng));
    expect(cumulativeRes.entries.length).toBe(4);
    expect(cumulativeRes.limitsHit).toContain("cumulative metadata exceeds 4 MiB");

    expect(performance.now() - startedAt).toBeLessThan(2000);
  });

  it("enforces deep XMP nesting (> 128 levels) and massive XMP element count (> 4096) limits", async () => {
    const depth = 135;
    const open = Array.from({ length: depth }, (_, i) => `<d${i}>`).join("");
    const close = Array.from({ length: depth }, (_, i) => `</d${depth - i - 1}>`).join("");
    const deepXmp = enc.encode(
      `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/">${open}<xmp:CreatorTool>Midjourney</xmp:CreatorTool>${close}</rdf:Description></rdf:RDF></x:xmpmeta>`,
    );

    const deepJpeg = join(
      Uint8Array.of(0xff, 0xd8),
      Uint8Array.of(0xff, 0xe1),
      u16(29 + deepXmp.byteLength + 2, false),
      enc.encode("http://ns.adobe.com/xap/1.0/\0"),
      deepXmp,
      Uint8Array.of(0xff, 0xd9),
    );
    const deepRes = await parseMetadata(toArrayBuffer(deepJpeg));
    expect(deepRes.entries).toEqual([]);
    expect(deepRes.limitsHit).toContain("XMP depth limit reached");

    const manyElements = Array.from({ length: 4200 }, () => "<x/>").join("");
    const wideXmp = enc.encode(
      `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/">${manyElements}<xmp:CreatorTool>Midjourney</xmp:CreatorTool></rdf:Description></rdf:RDF></x:xmpmeta>`,
    );
    const wideWebp = join(
      enc.encode("RIFF"),
      u32(4 + webpChunk("XMP ", wideXmp).byteLength, true),
      enc.encode("WEBP"),
      webpChunk("XMP ", wideXmp),
    );
    const wideRes = await parseMetadata(toArrayBuffer(wideWebp));
    expect(wideRes.entries).toEqual([]);
    expect(wideRes.limitsHit).toContain("XMP element limit reached");
  });

  it("handles cyclic and invalid TIFF IFD pointers without infinite loops or crashes", async () => {
    // Cyclic ExifIFD (0x8769 points back to IFD0 offset 8) + huge GPS IFD pointer + oversized Software count
    const cyclicTiff = new Uint8Array(64);
    const view = new DataView(cyclicTiff.buffer);
    cyclicTiff.set(enc.encode("II"), 0);
    view.setUint16(2, 42, true);
    view.setUint32(4, 8, true); // IFD0 at 8
    view.setUint16(8, 3, true); // 3 entries
    // Entry 0: ExifIFD pointer -> 8 (self-cycle!)
    view.setUint16(10, 0x8769, true);
    view.setUint16(12, 4, true);
    view.setUint32(14, 1, true);
    view.setUint32(18, 8, true);
    // Entry 1: GPS IFD pointer -> 0xffffff00 (out-of-bounds)
    view.setUint16(22, 0x8825, true);
    view.setUint16(24, 4, true);
    view.setUint32(26, 1, true);
    view.setUint32(30, 0xffff_ff00, true);
    // Entry 2: Software with count > 1 MiB
    view.setUint16(34, 0x0131, true);
    view.setUint16(36, 2, true);
    view.setUint32(38, 1024 * 1024 + 50, true);
    view.setUint32(42, 48, true);

    const pngWithCyclicExif = join(
      PNG_SIG,
      pngChunk("eXIf", cyclicTiff),
      pngChunk("IEND", new Uint8Array()),
    );
    const meta = await parseMetadata(toArrayBuffer(pngWithCyclicExif));
    expect(meta.entries).toEqual([]);
    expect(meta.limitsHit).toContain("field exceeds 1 MiB");

    const forensic = inspectForensicContext(toArrayBuffer(pngWithCyclicExif), {
      format: "image/png",
      metadata: meta,
      c2pa: null,
    });
    expect(forensic.camera).toBeNull();
    expect(forensic.privacy.hasGps).toBe(false);

    // Invalid TIFF header magic and byte order
    const badTiff = enc.encode("XX\x00\x99\x00\x00\x00\x08");
    const badRes = await parseMetadata(
      toArrayBuffer(join(PNG_SIG, pngChunk("eXIf", badTiff), pngChunk("IEND", new Uint8Array()))),
    );
    expect(badRes.entries).toEqual([]);
    expect(badRes.skippedReason).toMatch(/malformed Exif/i);
  });

  it("never leaks prompt secrets or GPS coordinates from hostile XSS/prompt adversarial inputs", async () => {
    const promptCanary = "ADVERSARIAL_PROMPT_CANARY_88421";
    const xssCanary = '<img src=x onerror="alert(88421)"><script>steal()</script>';
    const hostilePrompt = `${promptCanary} ${xssCanary} Steps: 40, Sampler: Euler a, CFG scale: 7`;

    const png = join(
      PNG_SIG,
      pngChunk("tEXt", join(enc.encode("parameters"), Uint8Array.of(0), enc.encode(hostilePrompt))),
      pngChunk("tEXt", join(enc.encode("workflow"), Uint8Array.of(0), enc.encode(hostilePrompt))),
      pngChunk("tEXt", join(enc.encode("prompt"), Uint8Array.of(0), enc.encode(hostilePrompt))),
      pngChunk(
        "tEXt",
        join(enc.encode("sui_image_params"), Uint8Array.of(0), enc.encode(hostilePrompt)),
      ),
      pngChunk("IEND", new Uint8Array()),
    );

    const metadata = await parseMetadata(toArrayBuffer(png));
    const findings = metadataFindings(metadata);
    const forensic = inspectForensicContext(toArrayBuffer(png), {
      format: "image/png",
      metadata,
      c2pa: null,
    });

    expect(metadata.entries).toHaveLength(4);
    expect(metadata.entries.every((e) => e.value === null)).toBe(true);
    expect(forensic.privacy.redactedFieldCount).toBe(4);

    const combinedOutput = JSON.stringify({ metadata, findings, forensic });
    expect(combinedOutput).not.toContain(promptCanary);
    expect(combinedOutput).not.toContain("onerror=");
    expect(combinedOutput).not.toContain("<script>");
  });
});
