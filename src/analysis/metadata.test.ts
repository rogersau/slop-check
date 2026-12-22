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

function pngItxt(
  keyword: string,
  text: Uint8Array,
  compressionFlag = 0,
  language = "",
  translatedKeyword = "",
): Uint8Array {
  const chunk = join(
    ascii(keyword),
    Uint8Array.of(0, compressionFlag, 0),
    ascii(language),
    Uint8Array.of(0),
    ascii(translatedKeyword),
    Uint8Array.of(0),
    text,
  );
  return join(PNG_SIGNATURE, pngChunk("iTXt", chunk), pngChunk("IEND", new Uint8Array()));
}

function jpegSegment(marker: number, data: Uint8Array): Uint8Array {
  return join(Uint8Array.of(0xff, marker), u32(data.byteLength + 2, false).subarray(2), data);
}

function jpeg(data: Uint8Array): Uint8Array {
  return join(Uint8Array.of(0xff, 0xd8), data, Uint8Array.of(0xff, 0xd9));
}

function makeTiff(littleEndian: boolean, tag = 0x0131, text = "Fixture Tool\0"): Uint8Array {
  const value = ascii(text);
  const result = new Uint8Array(8 + 2 + 12 + 4 + value.byteLength);
  const view = new DataView(result.buffer);
  const start = 0;
  result.set(ascii(littleEndian ? "II" : "MM"), start);
  view.setUint16(start + 2, 42, littleEndian);
  view.setUint32(start + 4, 8, littleEndian);
  view.setUint16(start + 8, 1, littleEndian);
  view.setUint16(start + 10, tag, littleEndian);
  view.setUint16(start + 12, 2, littleEndian);
  view.setUint32(start + 14, value.byteLength, littleEndian);
  view.setUint32(start + 18, 26, littleEndian);
  view.setUint32(start + 22, 0, littleEndian);
  result.set(value, start + 26);
  return result;
}

function makeExif(littleEndian: boolean, tag = 0x0131, text = "Fixture Tool\0"): Uint8Array {
  return join(ascii("Exif\0\0"), makeTiff(littleEndian, tag, text));
}

function webpChunk(type: string, data: Uint8Array): Uint8Array {
  const padding = data.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
  return join(ascii(type), u32(data.byteLength, true), data, padding);
}

function webp(data: Uint8Array): Uint8Array {
  return join(ascii("RIFF"), u32(data.byteLength + 4, true), ascii("WEBP"), data);
}

function xmpPacket(content: string, descriptionAttributes = ""): Uint8Array {
  return ascii(
    `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"${descriptionAttributes}>${content}</rdf:Description></rdf:RDF></x:xmpmeta>`,
  );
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

  it("extracts PNG XMP CreatorTool from the standard uncompressed iTXt layout", async () => {
    const packet = xmpPacket(
      "<xmp:CreatorTool>Midjourney</xmp:CreatorTool><xmp:Prompt>secret prompt</xmp:Prompt>",
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toContainEqual({
      source: "png-xmp",
      field: "xmp:CreatorTool",
      value: "Midjourney",
      bytes: 10,
    });
    expect(JSON.stringify(result)).not.toContain("secret prompt");
  });

  it("extracts PNG XMP CreatorTool from compact RDF attribute form", async () => {
    const packet = xmpPacket("", ' xmp:CreatorTool="Stable Diffusion"');
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toContainEqual({
      source: "png-xmp",
      field: "xmp:CreatorTool",
      value: "Stable Diffusion",
      bytes: 16,
    });
  });

  it("decompresses a PNG XMP iTXt packet within the existing bound", async () => {
    const compressed = await deflate(
      xmpPacket("<xmp:CreatorTool>Compressed Tool</xmp:CreatorTool>"),
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", compressed, 1)));

    expect(result.entries).toContainEqual({
      source: "png-xmp",
      field: "xmp:CreatorTool",
      value: "Compressed Tool",
      bytes: 15,
    });
  });

  it("reports malformed PNG XMP CreatorTool markup instead of treating it as absent", async () => {
    const packet = xmpPacket("", ' xmp:CreatorTool="unfinished');
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed XMP/i);
  });

  it("does not read CreatorTool text hidden in comments, CDATA, or wrong namespaces", async () => {
    const packet = ascii(
      '<!-- <xmp:CreatorTool>comment fake</xmp:CreatorTool> --><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Prompt><xmp:CreatorTool>nested fake</xmp:CreatorTool></xmp:Prompt><xmp:Note><![CDATA[<xmp:CreatorTool>CDATA fake</xmp:CreatorTool>]]></xmp:Note></rdf:Description><rdf:Description xmlns:xmp="https://example.invalid/wrong-xmp" xmp:CreatorTool="wrong namespace"/></rdf:RDF>',
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toBeNull();
  });

  it("only reads CreatorTool from the top-level image description", async () => {
    const nestedResource = xmpPacket(
      '<rdf:Description rdf:about="other"><xmp:CreatorTool>Nested resource</xmp:CreatorTool></rdf:Description>',
    );
    const nestedResult = await parseMetadata(
      arrayBuffer(pngItxt("XML:com.adobe.xmp", nestedResource)),
    );
    expect(nestedResult.entries).toEqual([]);
    expect(nestedResult.skippedReason).toBeNull();
    expect(nestedResult.limitsHit).toContain("XMP resource scope not established");

    for (const identity of [' rdf:about="other"', ' rdf:nodeID="node-1"', ' rdf:ID="id-1"']) {
      const otherImage = xmpPacket("<xmp:CreatorTool>Other resource</xmp:CreatorTool>", identity);
      const otherResult = await parseMetadata(
        arrayBuffer(pngItxt("XML:com.adobe.xmp", otherImage)),
      );
      expect(otherResult.entries).toEqual([]);
      expect(otherResult.skippedReason).toBeNull();
      expect(otherResult.limitsHit).toContain("XMP resource scope not established");
    }
  });

  it("does not treat RDF nested under an unrelated root as the image description", async () => {
    const packet = ascii(
      '<dc:container xmlns:dc="https://example.invalid/container"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:CreatorTool>Unrelated</xmp:CreatorTool></rdf:Description></rdf:RDF></dc:container>',
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toBeNull();
    expect(result.limitsHit).toEqual([]);
  });

  it.each(["<9bad/>", "<xmp::CreatorTool>fake</xmp::CreatorTool>"])(
    "rejects malformed XMP names: %s",
    async (content) => {
      const result = await parseMetadata(
        arrayBuffer(pngItxt("XML:com.adobe.xmp", xmpPacket(content))),
      );

      expect(result.entries).toEqual([]);
      expect(result.skippedReason).toMatch(/malformed XMP/i);
    },
  );

  it("requires whitespace between XMP attributes", async () => {
    const packet = ascii(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"xmp:CreatorTool="fake"/></rdf:RDF></x:xmpmeta>',
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed XMP/i);
  });

  it("accepts only XML whitespace between XMP attributes", async () => {
    const packet = ascii(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"\u00a0xmp:CreatorTool="fake"/></rdf:RDF></x:xmpmeta>',
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed XMP/i);
  });

  it("rejects text outside the single XMP root", async () => {
    const packet = join(xmpPacket("<xmp:CreatorTool>fake</xmp:CreatorTool>"), ascii(" trailing"));
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/outside root/i);

    const twoRoots = join(
      xmpPacket("<xmp:CreatorTool>first</xmp:CreatorTool>"),
      xmpPacket("<xmp:CreatorTool>second</xmp:CreatorTool>"),
    );
    const twoRootResult = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", twoRoots)));
    expect(twoRootResult.entries).toEqual([]);
    expect(twoRootResult.skippedReason).toMatch(/multiple roots/i);
  });

  it("stops on excessive XMP nesting without accepting a partial positive", async () => {
    const depth = 130;
    const opening = Array.from({ length: depth }, (_, index) => `<n${index}>`).join("");
    const closing = Array.from({ length: depth }, (_, index) => `</n${depth - index - 1}>`).join(
      "",
    );
    const packet = xmpPacket(`${opening}<xmp:CreatorTool>Too deep</xmp:CreatorTool>${closing}`);
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.limitsHit).toContain("XMP depth limit reached");
    expect(result.skippedReason).toBeNull();
  });

  it("stops after a bounded number of XMP elements", async () => {
    const elements = Array.from({ length: 4097 }, () => "<n/>").join("");
    const result = await parseMetadata(
      arrayBuffer(pngItxt("XML:com.adobe.xmp", xmpPacket(elements))),
    );

    expect(result.entries).toEqual([]);
    expect(result.limitsHit).toContain("XMP element limit reached");
    expect(result.skippedReason).toBeNull();
  });

  it("rejects a CreatorTool-looking value inside an unrelated attribute", async () => {
    const packet = ascii(
      '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Note data="<xmp:CreatorTool>attribute fake</xmp:CreatorTool>"/></rdf:Description></rdf:RDF>',
    );
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed XMP/i);
  });

  it("does not resolve XMP entity references in CreatorTool values", async () => {
    const packet = xmpPacket("<xmp:CreatorTool>Midjourney&amp;Tool</xmp:CreatorTool>");
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/entity reference/i);
  });

  it("reports nonstandard PNG XMP iTXt language fields", async () => {
    const result = await parseMetadata(
      arrayBuffer(
        pngItxt("XML:com.adobe.xmp", xmpPacket("<xmp:CreatorTool>Tool</xmp:CreatorTool>"), 0, "en"),
      ),
    );

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/unsupported PNG XMP iTXt layout/i);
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

  it.each([true, false])("extracts PNG eXIf Software for %s-endian TIFF", async (littleEndian) => {
    const result = await parseMetadata(
      arrayBuffer(
        join(
          PNG_SIGNATURE,
          pngChunk("eXIf", makeTiff(littleEndian)),
          pngChunk("IEND", new Uint8Array()),
        ),
      ),
    );

    expect(result.entries).toContainEqual({
      source: "png-exif",
      field: "Software",
      value: "Fixture Tool",
      bytes: 12,
    });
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

  it("records JPEG EXIF DateTime presence without retaining its value", async () => {
    const value = "2026:09:18 12:34:56\0";
    const result = await parseMetadata(
      arrayBuffer(jpeg(jpegSegment(0xe1, makeExif(false, 0x0132, value)))),
    );

    expect(result.entries).toContainEqual({
      source: "jpeg-exif",
      field: "DateTime",
      value: null,
      bytes: value.length - 1,
    });
  });

  it("extracts JPEG XMP CreatorTool", async () => {
    const xmp = join(
      ascii("http://ns.adobe.com/xap/1.0/\0"),
      xmpPacket("<xmp:CreatorTool>Example Tool</xmp:CreatorTool>"),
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

  it("reports a malformed XMP CreatorTool field instead of treating it as absent", async () => {
    const xmp = join(
      ascii("http://ns.adobe.com/xap/1.0/\0"),
      xmpPacket("<xmp:CreatorTool>unfinished"),
    );
    const result = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xe1, xmp))));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed XMP/i);
  });

  it("extracts WebP XMP CreatorTool", async () => {
    const xmp = xmpPacket("<xmp:CreatorTool>WebP Tool</xmp:CreatorTool>");
    const result = await parseMetadata(arrayBuffer(webp(webpChunk("XMP ", xmp))));

    expect(result.entries).toContainEqual({
      source: "webp-xmp",
      field: "xmp:CreatorTool",
      value: "WebP Tool",
      bytes: 9,
    });
  });

  it.each([true, false])("extracts WebP EXIF Software for %s-endian TIFF", async (littleEndian) => {
    const result = await parseMetadata(
      arrayBuffer(webp(webpChunk("EXIF", makeTiff(littleEndian)))),
    );

    expect(result.entries).toContainEqual({
      source: "webp-exif",
      field: "Software",
      value: "Fixture Tool",
      bytes: 12,
    });
  });

  it("reports a malformed PNG eXIf value offset without reading outside the chunk", async () => {
    const tiff = makeTiff(false);
    new DataView(tiff.buffer).setUint32(18, 0xfffffff0, false);
    const result = await parseMetadata(
      arrayBuffer(join(PNG_SIGNATURE, pngChunk("eXIf", tiff), pngChunk("IEND", new Uint8Array()))),
    );

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed Exif value offset/i);
  });

  it("reports a malformed WebP EXIF value offset without reading outside the chunk", async () => {
    const tiff = makeTiff(false);
    new DataView(tiff.buffer).setUint32(18, 0xfffffff0, false);
    const result = await parseMetadata(arrayBuffer(webp(webpChunk("EXIF", tiff))));

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/malformed Exif value offset/i);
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

  it("skips a PNG XMP packet larger than 1 MiB before decoding it", async () => {
    const packet = xmpPacket(`<xmp:CreatorTool>${"X".repeat(1024 * 1024)}</xmp:CreatorTool>`);
    const result = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", packet)));

    expect(result.entries).toEqual([]);
    expect(result.limitsHit).toContain("field exceeds 1 MiB");
  });

  it("reports unsupported PNG zTXt compression for relevant fields", async () => {
    const chunk = join(ascii("Software"), Uint8Array.of(0, 1), ascii("compressed"));
    const result = await parseMetadata(
      arrayBuffer(join(PNG_SIGNATURE, pngChunk("zTXt", chunk), pngChunk("IEND", new Uint8Array()))),
    );

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/unsupported PNG zTXt compression/i);
  });

  it("reports unsupported PNG iTXt compression for relevant fields", async () => {
    const chunk = join(
      ascii("Software"),
      Uint8Array.of(0),
      Uint8Array.of(1, 1),
      Uint8Array.of(0),
      Uint8Array.of(0),
      ascii("compressed"),
    );
    const result = await parseMetadata(
      arrayBuffer(join(PNG_SIGNATURE, pngChunk("iTXt", chunk), pngChunk("IEND", new Uint8Array()))),
    );

    expect(result.entries).toEqual([]);
    expect(result.skippedReason).toMatch(/unsupported PNG iTXt compression/i);
  });

  it("stops after a bounded number of PNG chunks and reports partial metadata", async () => {
    const chunks = Array.from({ length: 4097 }, () =>
      pngChunk("tEXt", join(ascii("x"), Uint8Array.of(0))),
    );
    const result = await parseMetadata(
      arrayBuffer(join(PNG_SIGNATURE, ...chunks, pngChunk("IEND", new Uint8Array()))),
    );

    expect(result.limitsHit).toContain("metadata chunk limit reached");
    expect(result.skippedReason).toBeNull();
  });

  it("extracts IPTC DigitalSourceType from XMP attribute and element forms", async () => {
    const attrPacket = ascii(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>',
    );
    const attrRes = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", attrPacket)));
    expect(attrRes.entries).toContainEqual({
      source: "png-xmp",
      field: "iptcExt:DigitalSourceType",
      value: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      bytes: 70,
    });

    const elPacket = ascii(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"><Iptc4xmpExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture</Iptc4xmpExt:DigitalSourceType></rdf:Description></rdf:RDF></x:xmpmeta>',
    );
    const elRes = await parseMetadata(arrayBuffer(webp(webpChunk("XMP ", elPacket))));
    expect(elRes.entries).toContainEqual({
      source: "webp-xmp",
      field: "iptcExt:DigitalSourceType",
      value: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
      bytes: 61,
    });
  });

  it("detects Automatic1111 parameters in EXIF UserComment without retaining the prompt text", async () => {
    const comment = ascii(
      "ASCII\0\0\0a secret private prompt\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 42",
    );
    const ifd0Start = 8;
    const exifStart = 8 + 2 + 12 + 4;
    const dataStart = exifStart + 2 + 12 + 4;
    const tiff = new Uint8Array(dataStart + comment.byteLength);
    const view = new DataView(tiff.buffer);
    tiff.set(ascii("MM"), 0);
    view.setUint16(2, 42, false);
    view.setUint32(4, ifd0Start, false);
    view.setUint16(ifd0Start, 1, false);
    view.setUint16(ifd0Start + 2, 0x8769, false);
    view.setUint16(ifd0Start + 4, 4, false);
    view.setUint32(ifd0Start + 6, 1, false);
    view.setUint32(ifd0Start + 10, exifStart, false);
    view.setUint16(exifStart, 1, false);
    view.setUint16(exifStart + 2, 0x9286, false);
    view.setUint16(exifStart + 4, 7, false);
    view.setUint32(exifStart + 6, comment.byteLength, false);
    view.setUint32(exifStart + 10, dataStart, false);
    tiff.set(comment, dataStart);

    const exifSeg = join(ascii("Exif\0\0"), tiff);
    const result = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xe1, exifSeg))));
    expect(result.entries).toContainEqual({
      source: "jpeg-exif",
      field: "UserComment:ai-parameters",
      value: null,
      bytes: comment.byteLength,
    });
    expect(JSON.stringify(result)).not.toContain("secret private prompt");
  });

  it("records InvokeAI chunk presence without retaining prompt data", async () => {
    const raw = ascii('{"prompt":"hidden invoke prompt"}');
    const result = await parseMetadata(arrayBuffer(pngText("invokeai_metadata", raw)));
    expect(result.entries).toEqual([
      { source: "png-text", field: "invokeai_metadata", value: null, bytes: raw.byteLength },
    ]);
    expect(JSON.stringify(result)).not.toContain("hidden invoke prompt");
  });
});
