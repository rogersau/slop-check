// eslint-disable-next-line vite-plus/prefer-vite-plus-imports
import { describe, expect, it } from "vitest";
import { parseMetadata } from "./metadata";

const PNG_SIGNATURE = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function join(...parts: Uint8Array[]): Uint8Array {
  const result = new Uint8Array(parts.reduce((size, part) => size + part.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    result.set(part, offset);
    offset += part.byteLength;
  }
  return result;
}

function ascii(value: string): Uint8Array {
  return new TextEncoder().encode(value);
}

function arrayBuffer(data: Uint8Array): ArrayBuffer {
  return data.slice().buffer as ArrayBuffer;
}

function u32(value: number, littleEndian: boolean): Uint8Array {
  const result = new Uint8Array(4);
  new DataView(result.buffer).setUint32(0, value, littleEndian);
  return result;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  return join(u32(data.byteLength, false), ascii(type), data, new Uint8Array(4));
}

function pngText(keyword: string, value: Uint8Array): Uint8Array {
  return join(
    PNG_SIGNATURE,
    pngChunk("tEXt", join(ascii(keyword), Uint8Array.of(0), value)),
    pngChunk("IEND", new Uint8Array()),
  );
}

function jpegSegment(marker: number, data: Uint8Array): Uint8Array {
  return join(Uint8Array.of(0xff, marker), u32(data.byteLength + 2, false).subarray(2), data);
}

function jpeg(data: Uint8Array): Uint8Array {
  return join(Uint8Array.of(0xff, 0xd8), data, Uint8Array.of(0xff, 0xd9));
}

function makeExif(littleEndian: boolean): Uint8Array {
  const value = ascii("Fixture Tool\0");
  const result = new Uint8Array(6 + 8 + 2 + 12 + 4 + value.byteLength);
  result.set(ascii("Exif\0\0"));
  const view = new DataView(result.buffer);
  const start = 6;
  result.set(ascii(littleEndian ? "II" : "MM"), start);
  view.setUint16(start + 2, 42, littleEndian);
  view.setUint32(start + 4, 8, littleEndian);
  view.setUint16(start + 8, 1, littleEndian);
  view.setUint16(start + 10, 0x0131, littleEndian);
  view.setUint16(start + 12, 2, littleEndian);
  view.setUint32(start + 14, value.byteLength, littleEndian);
  view.setUint32(start + 18, 26, littleEndian);
  view.setUint32(start + 22, 0, littleEndian);
  result.set(value, start + 26);
  return result;
}

function webpChunk(type: string, data: Uint8Array): Uint8Array {
  const padding = data.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
  return join(ascii(type), u32(data.byteLength, true), data, padding);
}

function webp(data: Uint8Array): Uint8Array {
  return join(ascii("RIFF"), u32(data.byteLength + 4, true), ascii("WEBP"), data);
}

async function deflate(data: Uint8Array): Promise<Uint8Array> {
  const body = new Response(data.slice().buffer as ArrayBuffer).body;
  if (body === null) {
    throw new Error("test runtime has no response body");
  }
  const compressed = body.pipeThrough(new CompressionStream("deflate"));
  return new Uint8Array(await new Response(compressed).arrayBuffer());
}

describe("parseMetadata", () => {
  it("extracts and truncates PNG tEXt Software", async () => {
    const value = ascii("T".repeat(250));
    const result = await parseMetadata(arrayBuffer(pngText("Software", value)));

    expect(result.entries).toEqual([
      { source: "png-text", field: "Software", value: "T".repeat(200), bytes: 250 },
    ]);
  });

  it("records PNG prompt-bearing fields without retaining their value", async () => {
    const value = ascii('{"prompt":"secret"}');
    const result = await parseMetadata(pngText("parameters", value).buffer as ArrayBuffer);

    expect(result.entries).toEqual([
      { source: "png-text", field: "parameters", value: null, bytes: value.byteLength },
    ]);
  });

  it("decompresses PNG zTXt Software", async () => {
    const compressed = await deflate(ascii("Compressed Tool"));
    const chunk = join(ascii("Software"), Uint8Array.of(0, 0), compressed);
    const result = await parseMetadata(
      arrayBuffer(join(PNG_SIGNATURE, pngChunk("zTXt", chunk), pngChunk("IEND", new Uint8Array()))),
    );

    expect(result.entries).toContainEqual({
      source: "png-text",
      field: "Software",
      value: "Compressed Tool",
      bytes: 15,
    });
  });

  it("returns a reason for malformed PNG chunks without throwing", async () => {
    const malformed = join(PNG_SIGNATURE, u32(20, false), ascii("tEXt"), Uint8Array.of(0));
    const result = await parseMetadata(arrayBuffer(malformed));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/truncated/i);
  });

  it.each([true, false])("extracts JPEG EXIF Software for %s-endian TIFF", async (littleEndian) => {
    const result = await parseMetadata(
      arrayBuffer(jpeg(jpegSegment(0xe1, makeExif(littleEndian)))),
    );

    expect(result.entries).toContainEqual({
      source: "jpeg-exif",
      field: "Software",
      value: "Fixture Tool",
      bytes: 12,
    });
  });

  it("extracts JPEG XMP CreatorTool", async () => {
    const xmp = join(
      ascii("http://ns.adobe.com/xap/1.0/\0"),
      ascii("<xmp:CreatorTool>Example Tool</xmp:CreatorTool>"),
    );
    const result = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xe1, xmp))));

    expect(result.entries).toContainEqual({
      source: "jpeg-xmp",
      field: "xmp:CreatorTool",
      value: "Example Tool",
      bytes: 12,
    });
  });

  it("returns a reason for malformed JPEG segments without throwing", async () => {
    const malformed = Uint8Array.of(0xff, 0xd8, 0xff, 0xe1, 0x00, 0x20, 0x45);
    const result = await parseMetadata(arrayBuffer(malformed));

    expect(result.skippedReason).toMatch(/truncated/i);
  });

  it("extracts WebP XMP CreatorTool", async () => {
    const xmp = ascii("<xmp:CreatorTool>WebP Tool</xmp:CreatorTool>");
    const result = await parseMetadata(arrayBuffer(webp(webpChunk("XMP ", xmp))));

    expect(result.entries).toContainEqual({
      source: "webp-xmp",
      field: "xmp:CreatorTool",
      value: "WebP Tool",
      bytes: 9,
    });
  });

  it("returns unsupported container for unknown bytes", async () => {
    const result = await parseMetadata(arrayBuffer(ascii("not an image")));

    expect(result).toEqual({ entries: [], limitsHit: [], skippedReason: "unsupported container" });
  });

  it("returns hostile text as plain text", async () => {
    const value = "<script>alert(1)</script>";
    const result = await parseMetadata(arrayBuffer(pngText("Software", ascii(value))));

    expect(result.entries[0]?.value).toBe(value);
  });

  it("skips a PNG field larger than 1 MiB", async () => {
    const value = new Uint8Array(1024 * 1024 + 1);
    const result = await parseMetadata(arrayBuffer(pngText("Software", value)));

    expect(result.entries).toEqual([]);
    expect(result.limitsHit).toContain("field exceeds 1 MiB");
  });
});
