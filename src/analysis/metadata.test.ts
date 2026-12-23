import { describe, expect, it } from "vite-plus/test";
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

  describe("AVIF BMFF Exif and XMP extraction", () => {
    function u16be(value: number): Uint8Array {
      const out = new Uint8Array(2);
      new DataView(out.buffer).setUint16(0, value, false);
      return out;
    }

    function bmffBox(type: string, payload: Uint8Array): Uint8Array {
      return join(u32(8 + payload.byteLength, false), ascii(type), payload);
    }

    function bmffFullBox(
      type: string,
      version: number,
      flags: number,
      payload: Uint8Array,
    ): Uint8Array {
      return bmffBox(
        type,
        join(
          Uint8Array.of(version, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff),
          payload,
        ),
      );
    }

    function encodeUtf16(text: string, littleEndian: boolean): Uint8Array {
      const out = new Uint8Array(text.length * 2);
      const view = new DataView(out.buffer);
      for (let i = 0; i < text.length; i += 1) {
        view.setUint16(i * 2, text.charCodeAt(i), littleEndian);
      }
      return out;
    }

    function makeRichTiff(
      littleEndian: boolean,
      opts: {
        software?: string;
        dateTime?: string;
        userComment?: Uint8Array;
        withGps?: boolean;
      },
    ): Uint8Array {
      const ifd0Tags: {
        tag: number;
        type: number;
        count: number;
        value?: Uint8Array;
        inlineU32?: number;
      }[] = [];
      if (opts.software !== undefined) {
        const bytes = ascii(`${opts.software}\0`);
        ifd0Tags.push({ tag: 0x0131, type: 2, count: bytes.byteLength, value: bytes });
      }
      if (opts.dateTime !== undefined) {
        const bytes = ascii(`${opts.dateTime}\0`);
        ifd0Tags.push({ tag: 0x0132, type: 2, count: bytes.byteLength, value: bytes });
      }
      if (opts.userComment !== undefined) {
        ifd0Tags.push({ tag: 0x8769, type: 4, count: 1, inlineU32: 0 });
      }
      if (opts.withGps) {
        ifd0Tags.push({ tag: 0x8825, type: 4, count: 1, inlineU32: 0 });
      }

      const ifd0Start = 8;
      const ifd0Size = 2 + ifd0Tags.length * 12 + 4;
      const exifStart = ifd0Start + ifd0Size;
      const exifSize = opts.userComment !== undefined ? 2 + 12 + 4 : 0;
      const gpsStart = exifStart + exifSize;
      const gpsSize = opts.withGps ? 2 + 2 * 12 + 4 : 0;
      let dataCursor = gpsStart + gpsSize;

      const valueChunks: { offset: number; bytes: Uint8Array }[] = [];
      for (const entry of ifd0Tags) {
        if (entry.tag === 0x8769) {
          entry.inlineU32 = exifStart;
        } else if (entry.tag === 0x8825) {
          entry.inlineU32 = gpsStart;
        } else if (entry.value && entry.value.byteLength > 4) {
          entry.inlineU32 = dataCursor;
          valueChunks.push({ offset: dataCursor, bytes: entry.value });
          dataCursor += entry.value.byteLength;
        }
      }

      let userCommentOffset = 0;
      if (opts.userComment !== undefined) {
        userCommentOffset = dataCursor;
        valueChunks.push({ offset: dataCursor, bytes: opts.userComment });
        dataCursor += opts.userComment.byteLength;
      }

      const tiff = new Uint8Array(dataCursor);
      const view = new DataView(tiff.buffer);
      tiff.set(ascii(littleEndian ? "II" : "MM"), 0);
      view.setUint16(2, 42, littleEndian);
      view.setUint32(4, ifd0Start, littleEndian);

      view.setUint16(ifd0Start, ifd0Tags.length, littleEndian);
      let pos = ifd0Start + 2;
      for (const entry of ifd0Tags) {
        view.setUint16(pos, entry.tag, littleEndian);
        view.setUint16(pos + 2, entry.type, littleEndian);
        view.setUint32(pos + 4, entry.count, littleEndian);
        if (entry.value && entry.value.byteLength <= 4) {
          tiff.set(entry.value, pos + 8);
        } else {
          view.setUint32(pos + 8, entry.inlineU32 ?? 0, littleEndian);
        }
        pos += 12;
      }

      if (opts.userComment !== undefined) {
        view.setUint16(exifStart, 1, littleEndian);
        view.setUint16(exifStart + 2, 0x9286, littleEndian);
        view.setUint16(exifStart + 4, 7, littleEndian);
        view.setUint32(exifStart + 6, opts.userComment.byteLength, littleEndian);
        view.setUint32(exifStart + 10, userCommentOffset, littleEndian);
      }

      if (opts.withGps) {
        view.setUint16(gpsStart, 2, littleEndian);
        view.setUint16(gpsStart + 2, 0x0001, littleEndian);
        view.setUint16(gpsStart + 4, 2, littleEndian);
        view.setUint32(gpsStart + 6, 2, littleEndian);
        tiff.set(ascii("N\0"), gpsStart + 10);
        view.setUint16(gpsStart + 14, 0x0003, littleEndian);
        view.setUint16(gpsStart + 16, 2, littleEndian);
        view.setUint32(gpsStart + 18, 2, littleEndian);
        tiff.set(ascii("W\0"), gpsStart + 22);
      }

      for (const chunk of valueChunks) {
        tiff.set(chunk.bytes, chunk.offset);
      }
      return tiff;
    }

    type AvifItemSpec = {
      id: number;
      kind: "Exif" | "xmp" | "other";
      payload: Uint8Array;
      constructionMethod?: number;
      multiExtent?: boolean;
      overrideOffset?: number;
      overrideLength?: number;
    };

    function makeAvif(options: {
      major?: string;
      compat?: string[];
      ilocVersion?: 0 | 1 | 2;
      iinfVersion?: 0 | 1;
      infeVersion?: 2 | 3;
      baseOffsetSize?: 0 | 4;
      indexSize?: 0 | 4;
      items: AvifItemSpec[];
    }): Uint8Array {
      const major = options.major ?? "avif";
      const compat = options.compat ?? ["mif1", "avif"];
      const ilocVersion = options.ilocVersion ?? 0;
      const iinfVersion = options.iinfVersion ?? (ilocVersion === 2 ? 1 : 0);
      const infeVersion = options.infeVersion ?? (ilocVersion === 2 ? 3 : 2);
      const baseOffsetSize = options.baseOffsetSize ?? 0;
      const indexSize = ilocVersion === 0 ? 0 : (options.indexSize ?? 0);

      const ftyp = bmffBox("ftyp", join(ascii(major), u32(0, false), ...compat.map(ascii)));

      const infeBoxes = options.items.map((item) => {
        const idBytes = infeVersion === 2 ? u16be(item.id) : u32(item.id, false);
        const typePayload =
          item.kind === "Exif"
            ? ascii("Exif")
            : item.kind === "xmp"
              ? join(ascii("mime"), ascii("\0application/rdf+xml\0"))
              : ascii("av01");
        return bmffFullBox("infe", infeVersion, 0, join(idBytes, u16be(0), typePayload));
      });
      const iinf = bmffFullBox(
        "iinf",
        iinfVersion,
        0,
        join(
          iinfVersion === 0 ? u16be(infeBoxes.length) : u32(infeBoxes.length, false),
          ...infeBoxes,
        ),
      );

      const buildMeta = (mdatDataStart: number): Uint8Array => {
        let relOffset = 0;
        const ilocItemParts: Uint8Array[] = [];
        for (const item of options.items) {
          const itemOffset = item.overrideOffset ?? mdatDataStart + relOffset;
          const itemLength = item.overrideLength ?? item.payload.byteLength;
          relOffset += item.payload.byteLength;

          const baseOffset = baseOffsetSize === 4 ? Math.min(itemOffset, 64) : 0;
          const extOffset = itemOffset - baseOffset;
          const idBytes = ilocVersion < 2 ? u16be(item.id) : u32(item.id, false);
          const methodBytes =
            ilocVersion === 1 || ilocVersion === 2
              ? Uint8Array.of(0, (item.constructionMethod ?? 0) & 0x0f)
              : new Uint8Array();
          const baseBytes = baseOffsetSize === 4 ? u32(baseOffset, false) : new Uint8Array();
          const idxBytes = indexSize === 4 ? u32(0, false) : new Uint8Array();

          if (item.multiExtent) {
            const half = Math.max(1, Math.floor(itemLength / 2));
            ilocItemParts.push(
              join(
                idBytes,
                methodBytes,
                u16be(0),
                baseBytes,
                u16be(2),
                idxBytes,
                u32(extOffset, false),
                u32(half, false),
                idxBytes,
                u32(extOffset + half, false),
                u32(itemLength - half, false),
              ),
            );
          } else {
            ilocItemParts.push(
              join(
                idBytes,
                methodBytes,
                u16be(0),
                baseBytes,
                u16be(1),
                idxBytes,
                u32(extOffset, false),
                u32(itemLength, false),
              ),
            );
          }
        }

        const sizes0 = (4 << 4) | 4; // offsetSize=4, lengthSize=4
        const sizes1 = (baseOffsetSize << 4) | indexSize;
        const countBytes =
          ilocVersion < 2 ? u16be(options.items.length) : u32(options.items.length, false);
        const iloc = bmffFullBox(
          "iloc",
          ilocVersion,
          0,
          join(Uint8Array.of(sizes0, sizes1), countBytes, ...ilocItemParts),
        );
        return bmffFullBox("meta", 0, 0, join(iinf, iloc));
      };

      const dummyMeta = buildMeta(0);
      const mdatDataStart = ftyp.byteLength + dummyMeta.byteLength + 8;
      const realMeta = buildMeta(mdatDataStart);
      const mdat = bmffBox("mdat", join(...options.items.map((item) => item.payload)));
      return join(ftyp, realMeta, mdat);
    }

    it.each([true, false])(
      "extracts AVIF Exif Software, redacted DateTime, and redacted UserComment:ai-parameters (%s-endian TIFF)",
      async (littleEndian) => {
        const secretPrompt = "AVIF_SECRET_PROMPT_CANARY_42";
        const comment = ascii(
          `ASCII\0\0\0${secretPrompt}\nSteps: 30, Sampler: DPM++ 2M, CFG scale: 6.5, Seed: 77`,
        );
        const tiff = makeRichTiff(littleEndian, {
          software: "FLUX.1 Dev",
          dateTime: "2026:09:18 10:20:30",
          userComment: comment,
          withGps: true,
        });
        // First 4 bytes of AVIF Exif item = tiff_header_offset (6 to skip "Exif\0\0")
        const exifItem = join(u32(6, false), ascii("Exif\0\0"), tiff);
        const avif = makeAvif({
          major: "mif1",
          compat: ["mif1", "avif"],
          items: [{ id: 1, kind: "Exif", payload: exifItem }],
        });

        const result = await parseMetadata(arrayBuffer(avif));
        expect(result.skippedReason).toBeNull();
        expect(result.entries).toEqual([
          { source: "avif-exif", field: "Software", value: "FLUX.1 Dev", bytes: 10 },
          { source: "avif-exif", field: "DateTime", value: null, bytes: 19 },
          {
            source: "avif-exif",
            field: "UserComment:ai-parameters",
            value: null,
            bytes: comment.byteLength,
          },
        ]);
        expect(JSON.stringify(result)).not.toContain(secretPrompt);
      },
    );

    it("extracts AVIF XMP xmp:CreatorTool and iptcExt:DigitalSourceType in attribute, element, and rdf:resource forms", async () => {
      const attrXmp = ascii(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmp:CreatorTool="Midjourney" iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>',
      );
      const attrRes = await parseMetadata(
        arrayBuffer(makeAvif({ items: [{ id: 2, kind: "xmp", payload: attrXmp }] })),
      );
      expect(attrRes.entries).toEqual([
        { source: "avif-xmp", field: "xmp:CreatorTool", value: "Midjourney", bytes: 10 },
        {
          source: "avif-xmp",
          field: "iptcExt:DigitalSourceType",
          value: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
          bytes: 70,
        },
      ]);

      const elementXmp = ascii(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"><xmp:CreatorTool>Google Gemini</xmp:CreatorTool><iptcExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia</iptcExt:DigitalSourceType></rdf:Description></rdf:RDF></x:xmpmeta>',
      );
      const elementRes = await parseMetadata(
        arrayBuffer(makeAvif({ items: [{ id: 3, kind: "xmp", payload: elementXmp }] })),
      );
      expect(elementRes.entries).toEqual([
        { source: "avif-xmp", field: "xmp:CreatorTool", value: "Google Gemini", bytes: 13 },
        {
          source: "avif-xmp",
          field: "iptcExt:DigitalSourceType",
          value:
            "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
          bytes: 83,
        },
      ]);

      const resourceXmp = ascii(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"><iptcExt:DigitalSourceType rdf:resource="http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"/></rdf:Description></rdf:RDF></x:xmpmeta>',
      );
      const resourceRes = await parseMetadata(
        arrayBuffer(makeAvif({ items: [{ id: 4, kind: "xmp", payload: resourceXmp }] })),
      );
      expect(resourceRes.entries).toEqual([
        {
          source: "avif-xmp",
          field: "iptcExt:DigitalSourceType",
          value: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
          bytes: 61,
        },
      ]);
    });

    it.each([
      { ilocVersion: 0 as const, baseOffsetSize: 0 as const, indexSize: 0 as const, id: 10 },
      { ilocVersion: 1 as const, baseOffsetSize: 4 as const, indexSize: 4 as const, id: 11 },
      {
        ilocVersion: 2 as const,
        baseOffsetSize: 4 as const,
        indexSize: 4 as const,
        id: 0x0001_0005,
      },
    ])(
      "supports AVIF iloc version $ilocVersion (baseOffsetSize=$baseOffsetSize, indexSize=$indexSize)",
      async ({ ilocVersion, baseOffsetSize, indexSize, id }) => {
        const exifItem = join(u32(0, false), makeTiff(true, 0x0131, `AVIF-v${ilocVersion}\0`));
        const avif = makeAvif({
          ilocVersion,
          baseOffsetSize,
          indexSize,
          items: [{ id, kind: "Exif", payload: exifItem }],
        });

        const result = await parseMetadata(arrayBuffer(avif));
        expect(result.entries).toEqual([
          { source: "avif-exif", field: "Software", value: `AVIF-v${ilocVersion}`, bytes: 7 },
        ]);
      },
    );

    it("skips multi-extent and non-file constructionMethod iloc items safely while reading valid siblings", async () => {
      const multiExif = join(u32(0, false), makeTiff(true, 0x0131, "SkippedMulti\0"));
      const idatExif = join(u32(0, false), makeTiff(true, 0x0131, "SkippedIdat\0"));
      const validXmp = xmpPacket("<xmp:CreatorTool>Kept Sibling</xmp:CreatorTool>");

      const avif = makeAvif({
        ilocVersion: 1,
        items: [
          { id: 1, kind: "Exif", payload: multiExif, multiExtent: true },
          { id: 2, kind: "Exif", payload: idatExif, constructionMethod: 1 },
          { id: 3, kind: "xmp", payload: validXmp },
        ],
      });

      const result = await parseMetadata(arrayBuffer(avif));
      expect(result.entries).toEqual([
        { source: "avif-xmp", field: "xmp:CreatorTool", value: "Kept Sibling", bytes: 12 },
      ]);
      expect(result.skippedReason).toBeNull();
    });

    it("skips out-of-bounds iloc offsets and lengths without throwing", async () => {
      const exifItem = join(u32(0, false), makeTiff(true, 0x0131, "OutOfBounds\0"));
      const avif = makeAvif({
        items: [
          { id: 1, kind: "Exif", payload: exifItem, overrideOffset: 0x00ff_ffff },
          {
            id: 2,
            kind: "xmp",
            payload: xmpPacket("<xmp:CreatorTool>Huge</xmp:CreatorTool>"),
            overrideLength: 0x0020_0000,
          },
        ],
      });

      const result = await parseMetadata(arrayBuffer(avif));
      expect(result.entries).toEqual([]);
      expect(result.skippedReason).toBeNull();
    });

    it("handles malformed and truncated AVIF BMFF boxes safely", async () => {
      const ftyp = bmffBox(
        "ftyp",
        join(ascii("avif"), u32(0, false), ascii("mif1"), ascii("avif")),
      );
      const truncatedMeta = join(ftyp, u32(200, false), ascii("meta"), Uint8Array.of(0, 0, 0, 0));
      const invalidSmallBox = join(ftyp, u32(4, false), ascii("meta"));
      const truncated64BitBox = join(ftyp, u32(1, false), ascii("meta"), Uint8Array.of(0, 0, 0, 0));

      for (const sample of [truncatedMeta, invalidSmallBox, truncated64BitBox]) {
        const result = await parseMetadata(arrayBuffer(sample));
        expect(result.entries).toEqual([]);
      }
    });

    it("detects UTF-16BE and UTF-16LE UNICODE UserComment (A1111 and ComfyUI JSON) while redacting prompts", async () => {
      const secretA1111 = "SECRET_UTF16_A1111_PROMPT";
      const a1111Text = `${secretA1111}\nSteps: 25, Sampler: Euler a, CFG scale: 7, Seed: 12345`;
      const secretComfy = "SECRET_COMFY_PROMPT_JSON";
      const comfyText = JSON.stringify({
        "3": {
          class_type: "KSampler",
          inputs: { seed: 42, prompt: secretComfy },
        },
      });

      const cases: { tiffLe: boolean; utf16Le: boolean; text: string; secret: string }[] = [
        { tiffLe: true, utf16Le: false, text: a1111Text, secret: secretA1111 },
        { tiffLe: false, utf16Le: true, text: a1111Text, secret: secretA1111 },
        { tiffLe: true, utf16Le: true, text: comfyText, secret: secretComfy },
        { tiffLe: false, utf16Le: false, text: comfyText, secret: secretComfy },
      ];

      for (const testCase of cases) {
        const payload = join(ascii("UNICODE\0"), encodeUtf16(testCase.text, testCase.utf16Le));
        const tiff = makeRichTiff(testCase.tiffLe, { userComment: payload });
        const result = await parseMetadata(
          arrayBuffer(jpeg(jpegSegment(0xe1, join(ascii("Exif\0\0"), tiff)))),
        );
        expect(result.entries).toContainEqual({
          source: "jpeg-exif",
          field: "UserComment:ai-parameters",
          value: null,
          bytes: payload.byteLength,
        });
        expect(JSON.stringify(result)).not.toContain(testCase.secret);
      }

      // ASCII ComfyUI JSON UserComment
      const asciiComfy = ascii(`ASCII\0\0\0${comfyText}`);
      const asciiRes = await parseMetadata(
        arrayBuffer(webp(webpChunk("EXIF", makeRichTiff(true, { userComment: asciiComfy })))),
      );
      expect(asciiRes.entries).toContainEqual({
        source: "webp-exif",
        field: "UserComment:ai-parameters",
        value: null,
        bytes: asciiComfy.byteLength,
      });
      expect(JSON.stringify(asciiRes)).not.toContain(secretComfy);

      // Ordinary non-AI UserComment must not trigger UserComment:ai-parameters
      const ordinary = ascii("ASCII\0\0\0Captured at Bondi Beach with a 35mm lens");
      const ordinaryRes = await parseMetadata(
        arrayBuffer(
          jpeg(
            jpegSegment(
              0xe1,
              join(ascii("Exif\0\0"), makeRichTiff(false, { userComment: ordinary })),
            ),
          ),
        ),
      );
      expect(ordinaryRes.entries).toEqual([]);
    });

    it("extracts self-closing <iptcExt:DigitalSourceType rdf:resource='...'/> across PNG, JPEG, WebP, and AVIF", async () => {
      const uri = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia";
      const packet = ascii(
        `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"><iptcExt:DigitalSourceType rdf:resource="${uri}"/></rdf:Description></rdf:RDF></x:xmpmeta>`,
      );

      const containers: {
        source: "png-xmp" | "jpeg-xmp" | "webp-xmp" | "avif-xmp";
        bytes: Uint8Array;
      }[] = [
        { source: "png-xmp", bytes: pngItxt("XML:com.adobe.xmp", packet) },
        {
          source: "jpeg-xmp",
          bytes: jpeg(jpegSegment(0xe1, join(ascii("http://ns.adobe.com/xap/1.0/\0"), packet))),
        },
        { source: "webp-xmp", bytes: webp(webpChunk("XMP ", packet)) },
        {
          source: "avif-xmp",
          bytes: makeAvif({ items: [{ id: 1, kind: "xmp", payload: packet }] }),
        },
      ];

      for (const container of containers) {
        const result = await parseMetadata(arrayBuffer(container.bytes));
        expect(result.entries, container.source).toContainEqual({
          source: container.source,
          field: "iptcExt:DigitalSourceType",
          value: uri,
          bytes: uri.length,
        });
      }
    });

    it("redacts prompt, GPS, and XSS payloads for EVERY entry in REDACTED_FIELDS", async () => {
      const allRedactedFields = [
        "parameters",
        "workflow",
        "prompt",
        "comment",
        "description",
        "datetime",
        "invokeai_metadata",
        "invokeai_graph",
        "sd-metadata",
        "dream",
        "sui_image_params",
        "generation_data",
        "novelai_metadata",
        "comfyui",
      ];
      const hostilePayload =
        'PROMPT_SECRET_9911 gps=37.7749,-122.4194 <script>alert("xss-9911")</script>';
      const payloadBytes = ascii(hostilePayload);

      for (const field of allRedactedFields) {
        const result = await parseMetadata(arrayBuffer(pngText(field, payloadBytes)));
        expect(result.entries, field).toEqual([
          { source: "png-text", field, value: null, bytes: payloadBytes.byteLength },
        ]);
        const serialized = JSON.stringify(result);
        expect(serialized, `${field} redacts prompt`).not.toContain("PROMPT_SECRET_9911");
        expect(serialized, `${field} redacts GPS`).not.toContain("37.7749");
        expect(serialized, `${field} redacts XSS`).not.toContain("<script>");
      }

      // XMP GPS coordinates must never be extracted into metadata entries
      const xmpWithGps = ascii(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:GPSLatitude="37,46.49N" exif:GPSLongitude="122,25.16W"/></rdf:RDF></x:xmpmeta>',
      );
      const gpsRes = await parseMetadata(arrayBuffer(pngItxt("XML:com.adobe.xmp", xmpWithGps)));
      expect(gpsRes.entries).toEqual([]);
      expect(JSON.stringify(gpsRes)).not.toContain("37,46.49N");
    });
  });

  describe("deeper AI generator metadata and JPEG IPTC IIM (APP13)", () => {
    function u16be(value: number): Uint8Array {
      const out = new Uint8Array(2);
      new DataView(out.buffer).setUint16(0, value, false);
      return out;
    }

    function iptcDataset(record: number, dataset: number, value: string): Uint8Array {
      const data = ascii(value);
      return join(Uint8Array.of(0x1c, record, dataset), u16be(data.byteLength), data);
    }

    function photoshopIrb(resourceId: number, payload: Uint8Array, name = ""): Uint8Array {
      const nameBytes = ascii(name);
      const namePad = (1 + nameBytes.byteLength) % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
      const payloadPad = payload.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array();
      return join(
        ascii("8BIM"),
        u16be(resourceId),
        Uint8Array.of(nameBytes.byteLength),
        nameBytes,
        namePad,
        u32(payload.byteLength, false),
        payload,
        payloadPad,
      );
    }

    it("detects ComfyUI prompt-only graphs across PNG tEXt, iTXt, and zTXt without leaking prompt text", async () => {
      const secret = "COMFY_SECRET_PROMPT_CANARY_7741";
      const comfyPrompt = ascii(
        JSON.stringify({
          "3": { class_type: "KSampler", inputs: { seed: 42, steps: 20 } },
          "6": { class_type: "CLIPTextEncode", inputs: { text: secret } },
        }),
      );

      // tEXt
      const textRes = await parseMetadata(arrayBuffer(pngText("prompt", comfyPrompt)));
      expect(textRes.entries).toEqual([
        {
          source: "png-text",
          field: "prompt:comfyui-graph",
          value: null,
          bytes: comfyPrompt.byteLength,
        },
      ]);
      expect(JSON.stringify(textRes)).not.toContain(secret);

      // uncompressed iTXt
      const itxtRes = await parseMetadata(arrayBuffer(pngItxt("prompt", comfyPrompt, 0)));
      expect(itxtRes.entries).toEqual([
        {
          source: "png-text",
          field: "prompt:comfyui-graph",
          value: null,
          bytes: comfyPrompt.byteLength,
        },
      ]);
      expect(JSON.stringify(itxtRes)).not.toContain(secret);

      // compressed iTXt
      const deflated = await deflate(comfyPrompt);
      const itxtCompRes = await parseMetadata(arrayBuffer(pngItxt("prompt", deflated, 1)));
      expect(itxtCompRes.entries).toEqual([
        {
          source: "png-text",
          field: "prompt:comfyui-graph",
          value: null,
          bytes: comfyPrompt.byteLength,
        },
      ]);
      expect(JSON.stringify(itxtCompRes)).not.toContain(secret);

      // zTXt
      const ztxtChunk = join(ascii("prompt"), Uint8Array.of(0, 0), deflated);
      const ztxtRes = await parseMetadata(
        arrayBuffer(
          join(PNG_SIGNATURE, pngChunk("zTXt", ztxtChunk), pngChunk("IEND", new Uint8Array())),
        ),
      );
      expect(ztxtRes.entries).toEqual([
        {
          source: "png-text",
          field: "prompt:comfyui-graph",
          value: null,
          bytes: comfyPrompt.byteLength,
        },
      ]);
      expect(JSON.stringify(ztxtRes)).not.toContain(secret);

      // Non-ComfyUI plain prompt remains plain redacted "prompt"
      const plain = ascii(`Plain non-graph ${secret}`);
      const plainRes = await parseMetadata(arrayBuffer(pngText("prompt", plain)));
      expect(plainRes.entries).toEqual([
        { source: "png-text", field: "prompt", value: null, bytes: plain.byteLength },
      ]);
      expect(JSON.stringify(plainRes)).not.toContain(secret);
    });

    it("detects NovelAI Comment JSON in PNG chunks without leaking prompt or negative prompt", async () => {
      const secret = "NOVELAI_SECRET_PROMPT_CANARY_5512";
      const secretUc = "NOVELAI_SECRET_NEGATIVE_CANARY_5512";
      const novelAiJson = ascii(
        JSON.stringify({
          prompt: secret,
          steps: 28,
          height: 1216,
          width: 832,
          scale: 5.5,
          seed: 987654321,
          sampler: "k_euler_ancestral",
          uc: secretUc,
        }),
      );

      const res = await parseMetadata(arrayBuffer(pngText("Comment", novelAiJson)));
      expect(res.entries).toEqual([
        {
          source: "png-text",
          field: "Comment:novelai-params",
          value: null,
          bytes: novelAiJson.byteLength,
        },
      ]);
      expect(JSON.stringify(res)).not.toContain(secret);
      expect(JSON.stringify(res)).not.toContain(secretUc);

      // Ordinary Comment without NovelAI keys remains redacted "Comment"
      const ordinary = ascii('{"note":"taken at Sydney Harbour"}');
      const ordinaryRes = await parseMetadata(arrayBuffer(pngText("Comment", ordinary)));
      expect(ordinaryRes.entries).toEqual([
        { source: "png-text", field: "Comment", value: null, bytes: ordinary.byteLength },
      ]);
    });

    it("detects Midjourney Job ID in PNG Description and JPEG EXIF ImageDescription (0x010e) without leaking prompt", async () => {
      const secret = "MIDJOURNEY_SECRET_PROMPT_CANARY_3391";
      const mjText = `${secret} — cinematic lighting --ar 16:9 --v 6.1 Job ID: 123e4567-e89b-12d3-a456-426614174000`;
      const mjBytes = ascii(mjText);

      // PNG Description
      const pngRes = await parseMetadata(arrayBuffer(pngText("Description", mjBytes)));
      expect(pngRes.entries).toEqual([
        {
          source: "png-text",
          field: "Description:midjourney-job",
          value: null,
          bytes: mjBytes.byteLength,
        },
      ]);
      expect(JSON.stringify(pngRes)).not.toContain(secret);
      expect(JSON.stringify(pngRes)).not.toContain("123e4567-e89b-12d3-a456-426614174000");

      // JPEG EXIF ImageDescription (0x010e) in both little-endian and big-endian TIFF
      for (const littleEndian of [true, false]) {
        const exifSeg = makeExif(littleEndian, 0x010e, `${mjText}\0`);
        const jpgRes = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xe1, exifSeg))));
        expect(jpgRes.entries).toEqual([
          {
            source: "jpeg-exif",
            field: "Description:midjourney-job",
            value: null,
            bytes: mjBytes.byteLength,
          },
        ]);
        expect(JSON.stringify(jpgRes)).not.toContain(secret);
      }

      // Ordinary EXIF ImageDescription produces no entries and never leaks caption
      const ordinaryExif = makeExif(false, 0x010e, "OLYMPUS DIGITAL CAMERA private caption\0");
      const ordinaryRes = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xe1, ordinaryExif))));
      expect(ordinaryRes.entries).toEqual([]);
      expect(JSON.stringify(ordinaryRes)).not.toContain("private caption");
    });

    it("extracts bounded Credit (2:110) and Source (2:115) from JPEG APP13 Photoshop 3.0 8BIM 0x0404", async () => {
      const iptcBlock = join(
        iptcDataset(1, 90, "\x1b%G"),
        iptcDataset(2, 110, "Made with Google AI"),
        iptcDataset(2, 115, "Google Imagen 3"),
        iptcDataset(2, 120, "PRIVATE_CAPTION_SHOULD_NOT_BE_EXTRACTED"),
      );
      const app13Payload = join(
        ascii("Photoshop 3.0\0"),
        photoshopIrb(0x040c, ascii("thumb"), "Odd"),
        photoshopIrb(0x0404, iptcBlock, "IPTC"),
      );

      const res = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xed, app13Payload))));
      expect(res.skippedReason).toBeNull();
      expect(res.entries).toEqual([
        { source: "jpeg-iptc", field: "iptc:Credit", value: "Made with Google AI", bytes: 19 },
        { source: "jpeg-iptc", field: "iptc:Source", value: "Google Imagen 3", bytes: 15 },
      ]);
      expect(JSON.stringify(res)).not.toContain("PRIVATE_CAPTION_SHOULD_NOT_BE_EXTRACTED");
    });

    it("bounds long IPTC APP13 fields and safely handles truncated or non-Photoshop APP13 segments", async () => {
      const longCredit = "A".repeat(260);
      const app13Long = join(
        ascii("Photoshop 3.0\0"),
        photoshopIrb(0x0404, iptcDataset(2, 110, longCredit)),
      );
      const longRes = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xed, app13Long))));
      expect(longRes.entries).toEqual([
        { source: "jpeg-iptc", field: "iptc:Credit", value: "A".repeat(200), bytes: 260 },
      ]);

      // Truncated 8BIM block does not throw
      const truncated = join(
        ascii("Photoshop 3.0\0"),
        ascii("8BIM"),
        u16be(0x0404),
        Uint8Array.of(0, 0),
        u32(100, false),
        Uint8Array.of(0x1c, 2, 110),
      );
      const truncRes = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xed, truncated))));
      expect(truncRes.entries).toEqual([]);
      expect(truncRes.skippedReason).toMatch(/truncated/i);

      // Non-Photoshop APP13 segment is silently ignored
      const otherApp13 = ascii("SomeOtherVendor\0payload");
      const otherRes = await parseMetadata(arrayBuffer(jpeg(jpegSegment(0xed, otherApp13))));
      expect(otherRes.entries).toEqual([]);
      expect(otherRes.skippedReason).toBeNull();
    });
  });
});
