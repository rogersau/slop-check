#!/usr/bin/env node
/**
 * Regenerates the checked-in synthetic test fixtures and `tests/fixtures/manifest.json`.
 *
 * Modes:
 * - Standalone / metadata-only (default when `C2PATOOL_DIR` is unset and signed PNGs exist,
 *   or explicitly via `--metadata-only` / `--standalone`):
 *     node scripts/generate-test-fixtures.mjs --metadata-only
 *   Preserves the 12 existing PNG fixtures untouched and deterministically generates all
 *   expanded multi-container metadata, IPTC, redaction, and false-positive control fixtures
 *   across PNG, JPEG, WebP, and AVIF.
 *
 * - Full regeneration including C2PA-signed PNGs (requires a local c2patool 0.9.12 directory
 *   whose `sample/` directory holds the public test-only certificates and keys):
 *     C2PATOOL_DIR=/path/to/c2patool-v0.9.12-x86_64-unknown-linux-gnu \
 *       node scripts/generate-test-fixtures.mjs
 *
 * Full regeneration changes C2PA manifest instance IDs and timestamps, so signed fixture hashes
 * change. Standalone mode is byte-for-byte deterministic.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const FIXTURES = join(ROOT, "tests", "fixtures");
const IMAGES = join(FIXTURES, "images");

const args = new Set(process.argv.slice(2));
const C2PATOOL_DIR = process.env.C2PATOOL_DIR;

const EXISTING_TWELVE_FILES = [
  "no-manifest.png",
  "ai-claim-test-root.png",
  "capture-claim-test-root.png",
  "corrupted-asset.png",
  "contradictory-claim-test-root.png",
  "remote-manifest.png",
  "metadata-ai-tool.png",
  "metadata-edit-tool.png",
  "metadata-params.png",
  "metadata-workflow.png",
  "metadata-unsigned-software.png",
  "large-dimensions.png",
];

const allExistingPresent = EXISTING_TWELVE_FILES.every((file) => existsSync(join(IMAGES, file)));
const metadataOnly =
  args.has("--metadata-only") || args.has("--standalone") || (!C2PATOOL_DIR && allExistingPresent);

if (!metadataOnly && !C2PATOOL_DIR) {
  console.error(
    "Set C2PATOOL_DIR to an extracted c2patool release directory, or ensure the 12 base PNG fixtures exist and pass --metadata-only.",
  );
  process.exit(1);
}

// ---------------------------------------------------------------------------
// Shared binary helpers
// ---------------------------------------------------------------------------

function u16(value, le = false) {
  const b = Buffer.alloc(2);
  if (le) b.writeUInt16LE(value, 0);
  else b.writeUInt16BE(value, 0);
  return b;
}

function u32(value, le = false) {
  const b = Buffer.alloc(4);
  if (le) b.writeUInt32LE(value >>> 0, 0);
  else b.writeUInt32BE(value >>> 0, 0);
  return b;
}

function crc32(buf) {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function sha256(file) {
  return createHash("sha256").update(readFileSync(file)).digest("hex");
}

// ---------------------------------------------------------------------------
// PNG builder
// ---------------------------------------------------------------------------

function pngChunk(type, data) {
  const typed = Buffer.concat([Buffer.from(type, "ascii"), data]);
  return Buffer.concat([u32(data.length, false), typed, u32(crc32(typed), false)]);
}

function makePng(width, height, offset, texts = [], extraChunks = []) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const rows = [];
  for (let y = 0; y < height; y++) {
    const row = Buffer.alloc(1 + width * 3);
    for (let x = 0; x < width; x++) {
      const i = 1 + x * 3;
      row[i] = (x * 5 + y * 3 + offset) % 256;
      row[i + 1] = (x * 2 + y * 7 + offset * 2) % 256;
      row[i + 2] = (x * 11 + y * 13 + offset * 3) % 256;
    }
    rows.push(row);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    ...extraChunks,
    ...texts.map(([keyword, value]) =>
      pngChunk(
        "tEXt",
        Buffer.concat([
          Buffer.from(keyword, "ascii"),
          Buffer.from([0]),
          Buffer.from(value, "utf8"),
        ]),
      ),
    ),
    pngChunk("IDAT", deflateSync(Buffer.concat(rows), { level: 9 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function makeRetinaDisplayP3Png(width, height, offset) {
  // Minimal valid-header ICC payload wrapped in PNG iCCP ("Display P3") + 144 DPI pHYs.
  const iccHeader = Buffer.alloc(132);
  iccHeader.writeUInt32BE(132, 0);
  iccHeader.write("acsp", 36, "ascii");
  const iccp = Buffer.concat([
    Buffer.from("Display P3", "ascii"),
    Buffer.from([0, 0]),
    deflateSync(iccHeader, { level: 9 }),
  ]);
  const phys = Buffer.alloc(9);
  phys.writeUInt32BE(5669, 0); // ~144 DPI in pixels/meter
  phys.writeUInt32BE(5669, 4);
  phys[8] = 1; // meters
  return makePng(width, height, offset, [], [pngChunk("iCCP", iccp), pngChunk("pHYs", phys)]);
}

// ---------------------------------------------------------------------------
// TIFF / EXIF & XMP builders
// ---------------------------------------------------------------------------

/**
 * Builds a deterministic, spec-compliant TIFF block supporting IFD0, ExifIFD, and GPS IFD.
 */
function buildTiff({ littleEndian = false, ifd0 = [], exifIfd = [], gpsIfd = [] }) {
  // Each entry: { tag, type, count, inlineBytes?, dataBytes? }
  // type: 2=ASCII, 3=SHORT, 4=LONG, 5=RATIONAL, 7=UNDEFINED
  const asciiEntry = (tag, text) => {
    const buf = Buffer.from(`${text}\0`, "utf8");
    return { tag, type: 2, count: buf.length, data: buf };
  };
  const shortEntry = (tag, value) => {
    const inline = Buffer.alloc(4);
    if (littleEndian) inline.writeUInt16LE(value, 0);
    else inline.writeUInt16BE(value, 0);
    return { tag, type: 3, count: 1, inline };
  };
  const longEntry = (tag, value) => ({
    tag,
    type: 4,
    count: 1,
    inline: u32(value, littleEndian),
  });
  const rationalEntry = (tag, pairs) => {
    const buf = Buffer.alloc(pairs.length * 8);
    pairs.forEach(([num, den], idx) => {
      if (littleEndian) {
        buf.writeUInt32LE(num >>> 0, idx * 8);
        buf.writeUInt32LE(den >>> 0, idx * 8 + 4);
      } else {
        buf.writeUInt32BE(num >>> 0, idx * 8);
        buf.writeUInt32BE(den >>> 0, idx * 8 + 4);
      }
    });
    return { tag, type: 5, count: pairs.length, data: buf };
  };
  const undefinedEntry = (tag, buf) => ({ tag, type: 7, count: buf.length, data: buf });

  const normalize = (spec) => {
    if (spec.kind === "ascii") return asciiEntry(spec.tag, spec.value);
    if (spec.kind === "short") return shortEntry(spec.tag, spec.value);
    if (spec.kind === "long") return longEntry(spec.tag, spec.value);
    if (spec.kind === "rational") return rationalEntry(spec.tag, spec.value);
    if (spec.kind === "undefined") return undefinedEntry(spec.tag, spec.value);
    throw new Error(`Unknown TIFF entry kind: ${spec.kind}`);
  };

  const ifd0Entries = ifd0.map(normalize);
  const exifEntries = exifIfd.map(normalize).sort((a, b) => a.tag - b.tag);
  const gpsEntries = gpsIfd.map(normalize).sort((a, b) => a.tag - b.tag);

  const hasExif = exifEntries.length > 0;
  const hasGps = gpsEntries.length > 0;
  const ifd0TotalCount = ifd0Entries.length + (hasExif ? 1 : 0) + (hasGps ? 1 : 0);

  const ifd0Start = 8;
  const ifd0Size = 2 + ifd0TotalCount * 12 + 4;
  const exifStart = ifd0Start + ifd0Size;
  const exifSize = hasExif ? 2 + exifEntries.length * 12 + 4 : 0;
  const gpsStart = exifStart + exifSize;
  const gpsSize = hasGps ? 2 + gpsEntries.length * 12 + 4 : 0;

  if (hasExif) ifd0Entries.push(longEntry(0x8769, exifStart));
  if (hasGps) ifd0Entries.push(longEntry(0x8825, gpsStart));
  ifd0Entries.sort((a, b) => a.tag - b.tag);

  const dataChunks = [];
  let nextDataOffset = gpsStart + gpsSize;

  const placeIfd = (entries) => {
    const buf = Buffer.alloc(2 + entries.length * 12 + 4);
    if (littleEndian) buf.writeUInt16LE(entries.length, 0);
    else buf.writeUInt16BE(entries.length, 0);

    entries.forEach((entry, idx) => {
      const pos = 2 + idx * 12;
      if (littleEndian) {
        buf.writeUInt16LE(entry.tag, pos);
        buf.writeUInt16LE(entry.type, pos + 2);
        buf.writeUInt32LE(entry.count, pos + 4);
      } else {
        buf.writeUInt16BE(entry.tag, pos);
        buf.writeUInt16BE(entry.type, pos + 2);
        buf.writeUInt32BE(entry.count, pos + 4);
      }
      if (entry.inline) {
        entry.inline.copy(buf, pos + 8);
      } else if (entry.data.length <= 4) {
        entry.data.copy(buf, pos + 8);
      } else {
        const offset = nextDataOffset;
        if (littleEndian) buf.writeUInt32LE(offset, pos + 8);
        else buf.writeUInt32BE(offset, pos + 8);
        const pad = entry.data.length % 2 === 1 ? Buffer.from([0]) : Buffer.alloc(0);
        dataChunks.push(entry.data, pad);
        nextDataOffset += entry.data.length + pad.length;
      }
    });
    return buf;
  };

  const header = Buffer.concat([
    Buffer.from(littleEndian ? "II" : "MM", "ascii"),
    u16(42, littleEndian),
    u32(ifd0Start, littleEndian),
  ]);
  const ifd0Buf = placeIfd(ifd0Entries);
  const exifBuf = hasExif ? placeIfd(exifEntries) : Buffer.alloc(0);
  const gpsBuf = hasGps ? placeIfd(gpsEntries) : Buffer.alloc(0);
  return Buffer.concat([header, ifd0Buf, exifBuf, gpsBuf, ...dataChunks]);
}

function encodeUtf16Le(text) {
  return Buffer.from(text, "utf16le");
}

/**
 * @param {{ creatorTool?: string | null, digitalSourceType?: string | null }} options
 */
function makeXmpPacket({ creatorTool = null, digitalSourceType = null }) {
  const attrs = [];
  const children = [];
  if (typeof creatorTool === "string" && creatorTool.length > 0) {
    attrs.push('xmlns:xmp="http://ns.adobe.com/xap/1.0/"');
    children.push(`<xmp:CreatorTool>${creatorTool}</xmp:CreatorTool>`);
  }
  if (typeof digitalSourceType === "string" && digitalSourceType.length > 0) {
    attrs.push('xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"');
    children.push(`<iptcExt:DigitalSourceType>${digitalSourceType}</iptcExt:DigitalSourceType>`);
  }
  return Buffer.from(
    `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" ${attrs.join(" ")}>${children.join("")}</rdf:Description></rdf:RDF></x:xmpmeta>`,
    "utf8",
  );
}

// ---------------------------------------------------------------------------
// Baseline JPEG builder (real decodable SOF0 JPEG, deterministic, zero deps)
// ---------------------------------------------------------------------------

// Standard Annex K luminance DC Huffman codes (symbols 0..11).
const DC_HUFF_BITS = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_HUFF_VALS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DC_CODES = [
  [0b00, 2],
  [0b010, 3],
  [0b011, 3],
  [0b100, 3],
  [0b101, 3],
  [0b110, 3],
  [0b1110, 4],
  [0b11110, 5],
  [0b111110, 6],
  [0b1111110, 7],
  [0b11111110, 8],
  [0b111111110, 9],
];
// Minimal valid AC Huffman table: 0x00 (EOB) = 00, 0x01 = 01 (never emits an all-1s prefix).
const AC_HUFF_BITS = [0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const AC_HUFF_VALS = [0x00, 0x01];

function jpegSegment(marker, data) {
  return Buffer.concat([Buffer.from([0xff, marker]), u16(data.length + 2, false), data]);
}

function makeJpeg(width, height, offset, appSegments = []) {
  // Quantization table (ID 0, 8-bit, uniform 16)
  const dqt = Buffer.alloc(65);
  dqt[0] = 0;
  dqt.fill(16, 1);

  // SOF0: 3-component YCbCr 4:4:4 (each MCU is one 8x8 block per channel)
  // P(1) + Y(2) + X(2) + Nf(1) + 3 * 3 bytes = 15 bytes
  const sof0 = Buffer.alloc(15);
  sof0[0] = 8;
  sof0.writeUInt16BE(height, 1);
  sof0.writeUInt16BE(width, 3);
  sof0[5] = 3;
  sof0[6] = 1;
  sof0[7] = 0x11;
  sof0[8] = 0;
  sof0[9] = 2;
  sof0[10] = 0x11;
  sof0[11] = 0;
  sof0[12] = 3;
  sof0[13] = 0x11;
  sof0[14] = 0;

  const dhtDc = Buffer.from([0x00, ...DC_HUFF_BITS, ...DC_HUFF_VALS]);
  const dhtAc = Buffer.from([0x10, ...AC_HUFF_BITS, ...AC_HUFF_VALS]);

  const sos = Buffer.from([3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);

  const scanBytes = [];
  let bitBuf = 0;
  let bitCount = 0;
  const writeBits = (bits, len) => {
    for (let i = len - 1; i >= 0; i--) {
      bitBuf = (bitBuf << 1) | ((bits >>> i) & 1);
      bitCount += 1;
      if (bitCount === 8) {
        scanBytes.push(bitBuf);
        if (bitBuf === 0xff) scanBytes.push(0x00); // JPEG byte stuffing
        bitBuf = 0;
        bitCount = 0;
      }
    }
  };
  const encodeDc = (diff) => {
    if (diff === 0) {
      writeBits(DC_CODES[0][0], DC_CODES[0][1]);
      return;
    }
    const abs = Math.abs(diff);
    const cat = Math.floor(Math.log2(abs)) + 1;
    writeBits(DC_CODES[cat][0], DC_CODES[cat][1]);
    const mag = diff > 0 ? diff : (1 << cat) - 1 + diff;
    writeBits(mag, cat);
  };

  const blocksX = Math.ceil(width / 8);
  const blocksY = Math.ceil(height / 8);
  const prev = [0, 0, 0];
  for (let by = 0; by < blocksY; by++) {
    for (let bx = 0; bx < blocksX; bx++) {
      // Smooth deterministic synthetic color pattern across 8x8 MCUs
      const yDc = ((bx * 3 + by * 2 + offset * 5) % 17) - 8;
      const cbDc = ((bx * 2 + offset * 3) % 13) - 6;
      const crDc = ((by * 2 + offset * 7) % 13) - 6;
      const vals = [yDc, cbDc, crDc];
      for (let c = 0; c < 3; c++) {
        const diff = vals[c] - prev[c];
        prev[c] = vals[c];
        encodeDc(diff);
        writeBits(0b00, 2); // AC EOB
      }
    }
  }
  if (bitCount > 0) {
    writeBits((1 << (8 - bitCount)) - 1, 8 - bitCount);
  }

  return Buffer.concat([
    Buffer.from([0xff, 0xd8]),
    ...appSegments,
    jpegSegment(0xdb, dqt),
    jpegSegment(0xc0, sof0),
    jpegSegment(0xc4, dhtDc),
    jpegSegment(0xc4, dhtAc),
    jpegSegment(0xda, sos),
    Buffer.from(scanBytes),
    Buffer.from([0xff, 0xd9]),
  ]);
}

function jpegExifSegment(tiffBuf) {
  return jpegSegment(0xe1, Buffer.concat([Buffer.from("Exif\0\0", "ascii"), tiffBuf]));
}

function jpegXmpSegment(xmpBuf) {
  return jpegSegment(
    0xe1,
    Buffer.concat([Buffer.from("http://ns.adobe.com/xap/1.0/\0", "ascii"), xmpBuf]),
  );
}

function jpegApp13IptcSegment(datasets) {
  const iptcChunks = datasets.map(({ dataset, value }) => {
    const valBuf = Buffer.from(value, "utf8");
    return Buffer.concat([Buffer.from([0x1c, 0x02, dataset]), u16(valBuf.length, false), valBuf]);
  });
  const iptcBlock = Buffer.concat(iptcChunks);
  const pad = iptcBlock.length % 2 === 1 ? Buffer.from([0x00]) : Buffer.alloc(0);
  const irb = Buffer.concat([
    Buffer.from("Photoshop 3.0\0", "ascii"),
    Buffer.from("8BIM", "ascii"),
    u16(0x0404, false),
    Buffer.from([0x00, 0x00]),
    u32(iptcBlock.length, false),
    iptcBlock,
    pad,
  ]);
  return jpegSegment(0xed, irb);
}

// ---------------------------------------------------------------------------
// Extended Lossless WebP builder (VP8X + VP8L + EXIF/XMP, browser-decodable)
// ---------------------------------------------------------------------------

function webpChunk(type, data) {
  const pad = data.length % 2 === 1 ? Buffer.from([0]) : Buffer.alloc(0);
  return Buffer.concat([Buffer.from(type, "ascii"), u32(data.length, true), data, pad]);
}

function makeVp8lSolid(width, height, [r, g, b, a = 255]) {
  const header = Buffer.alloc(5);
  header[0] = 0x2f;
  const packed = ((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14);
  header.writeUInt32LE(packed >>> 0, 1);

  const bytes = [];
  let cur = 0;
  let bits = 0;
  const pushBits = (val, count) => {
    for (let i = 0; i < count; i++) {
      cur |= ((val >>> i) & 1) << bits;
      bits += 1;
      if (bits === 8) {
        bytes.push(cur);
        cur = 0;
        bits = 0;
      }
    }
  };

  pushBits(0, 1); // transform_present = 0
  pushBits(0, 1); // color_cache_present = 0
  pushBits(0, 1); // meta_huffman = 0
  // Five 1-symbol simple Huffman codes: green, red, blue, alpha, distance
  for (const sym of [g, r, b, a, 0]) {
    pushBits(1, 1); // is_simple_code
    pushBits(0, 1); // num_symbols_minus_1 = 0
    pushBits(1, 1); // is_first_8bits = 1
    pushBits(sym, 8);
  }
  if (bits > 0) bytes.push(cur);
  return Buffer.concat([header, Buffer.from(bytes)]);
}

function makeWebp(width, height, rgba, { exif = null, xmp = null } = {}) {
  const vp8x = Buffer.alloc(10);
  let flags = 0;
  if (exif) flags |= 0x08;
  if (xmp) flags |= 0x04;
  vp8x[0] = flags;
  const w = width - 1;
  const h = height - 1;
  vp8x[4] = w & 0xff;
  vp8x[5] = (w >> 8) & 0xff;
  vp8x[6] = (w >> 16) & 0xff;
  vp8x[7] = h & 0xff;
  vp8x[8] = (h >> 8) & 0xff;
  vp8x[9] = (h >> 16) & 0xff;

  const chunks = [webpChunk("VP8X", vp8x), webpChunk("VP8L", makeVp8lSolid(width, height, rgba))];
  if (exif) chunks.push(webpChunk("EXIF", exif));
  if (xmp) chunks.push(webpChunk("XMP ", xmp));
  const body = Buffer.concat(chunks);
  return Buffer.concat([
    Buffer.from("RIFF", "ascii"),
    u32(body.length + 4, true),
    Buffer.from("WEBP", "ascii"),
    body,
  ]);
}

// ---------------------------------------------------------------------------
// Minimal valid BMFF AVIF builder (ftyp / meta / ispe / iinf / iloc / mdat)
// ---------------------------------------------------------------------------

function bmffBox(type, ...parts) {
  const payload = Buffer.concat(parts);
  return Buffer.concat([u32(8 + payload.length, false), Buffer.from(type, "ascii"), payload]);
}

function bmffFullBox(type, version, flags, ...parts) {
  const vf = Buffer.from([version & 0xff, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff]);
  return bmffBox(type, vf, ...parts);
}

function makeAvif(width, height, { kind, payload }) {
  const ftyp = bmffBox(
    "ftyp",
    Buffer.from("avif", "ascii"),
    u32(0, false),
    Buffer.from("mif1miafavif", "ascii"),
  );

  // Placeholder primary AV1 item bytes inside mdat (header-valid BMFF fixture for parser checks)
  const primaryPayload = Buffer.from([0x0a, 0x0b, 0x00, 0x00, 0x00, 0x24, 0xcf, 0x7f, 0x0d, 0xbf]);
  const metaItemBytes =
    kind === "exif"
      ? Buffer.concat([u32(6, false), Buffer.from("Exif\0\0", "ascii"), payload])
      : payload;

  const buildMeta = (primaryOffset, metaOffset) => {
    const hdlr = bmffFullBox(
      "hdlr",
      0,
      0,
      u32(0, false),
      Buffer.from("pict", "ascii"),
      Buffer.alloc(12),
      Buffer.from([0]),
    );
    const pitm = bmffFullBox("pitm", 0, 0, u16(1, false));
    const infePrimary = bmffFullBox(
      "infe",
      2,
      0,
      u16(1, false),
      u16(0, false),
      Buffer.from("av01", "ascii"),
      Buffer.from([0]),
    );
    const infeMeta =
      kind === "exif"
        ? bmffFullBox(
            "infe",
            2,
            0,
            u16(2, false),
            u16(0, false),
            Buffer.from("Exif", "ascii"),
            Buffer.from([0]),
          )
        : bmffFullBox(
            "infe",
            2,
            0,
            u16(2, false),
            u16(0, false),
            Buffer.from("mime", "ascii"),
            Buffer.from([0]),
            Buffer.from("application/rdf+xml\0", "ascii"),
          );
    const iinf = bmffFullBox("iinf", 0, 0, u16(2, false), infePrimary, infeMeta);
    const cdsc = bmffBox("cdsc", u16(2, false), u16(1, false), u16(1, false));
    const iref = bmffFullBox("iref", 0, 0, cdsc);
    const ispe = bmffFullBox("ispe", 0, 0, u32(width, false), u32(height, false));
    const ipco = bmffBox("ipco", ispe);
    const ipma = bmffFullBox("ipma", 0, 0, u32(1, false), u16(1, false), Buffer.from([1, 1]));
    const iprp = bmffBox("iprp", ipco, ipma);
    const iloc = bmffFullBox(
      "iloc",
      0,
      0,
      Buffer.from([0x44, 0x00]), // offset_size=4, length_size=4, base_offset_size=0
      u16(2, false),
      // item 1 (av01)
      u16(1, false),
      u16(0, false),
      u16(1, false),
      u32(primaryOffset, false),
      u32(primaryPayload.length, false),
      // item 2 (Exif or XMP)
      u16(2, false),
      u16(0, false),
      u16(1, false),
      u32(metaOffset, false),
      u32(metaItemBytes.length, false),
    );
    return bmffFullBox("meta", 0, 0, hdlr, pitm, iinf, iref, iprp, iloc);
  };

  const pass1Meta = buildMeta(0, 0);
  const mdatPayloadStart = ftyp.length + pass1Meta.length + 8;
  const primaryOffset = mdatPayloadStart;
  const metaOffset = primaryOffset + primaryPayload.length;
  const finalMeta = buildMeta(primaryOffset, metaOffset);
  const mdat = bmffBox("mdat", primaryPayload, metaItemBytes);
  return Buffer.concat([ftyp, finalMeta, mdat]);
}

// ---------------------------------------------------------------------------
// Step 1: Optional full regeneration of the 12 original PNGs (needs c2patool)
// ---------------------------------------------------------------------------

mkdirSync(IMAGES, { recursive: true });
mkdirSync(join(FIXTURES, "trust"), { recursive: true });

if (!metadataOnly) {
  const C2PATOOL = join(C2PATOOL_DIR, "c2patool");
  const SAMPLE = join(C2PATOOL_DIR, "sample");
  const SIGNING = {
    alg: "es256",
    private_key: join(SAMPLE, "es256_private.key"),
    sign_cert: join(SAMPLE, "es256_certs.pem"),
    claim_generator: "image-provenance-fixtures/0.1 c2patool/0.9.12",
  };

  const sign = (input, manifestPath, output, extraArgs = []) => {
    execFileSync(C2PATOOL, [input, "-m", manifestPath, "-o", output, "-f", ...extraArgs], {
      stdio: "pipe",
    });
  };

  const manifestObject = (kind) => {
    const ai = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia";
    const capture = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture";
    const sourceType = kind === "capture" ? capture : ai;
    const actions =
      kind === "contradictory"
        ? [capture, ai].map((digitalSourceType) => ({ action: "c2pa.created", digitalSourceType }))
        : [{ action: "c2pa.created", digitalSourceType: sourceType }];
    return {
      ...SIGNING,
      title: `Synthetic ${kind} fixture`,
      assertions: [{ label: "c2pa.actions.v2", data: { actions } }],
    };
  };

  const base = join(IMAGES, "no-manifest.png");
  writeFileSync(base, makePng(64, 64, 0));
  const aiManifest = join(tmpdir(), "image-provenance-ai.json");
  const captureManifest = join(tmpdir(), "image-provenance-capture.json");
  const contradictoryManifest = join(tmpdir(), "image-provenance-contradictory.json");
  writeFileSync(aiManifest, JSON.stringify(manifestObject("ai")));
  writeFileSync(captureManifest, JSON.stringify(manifestObject("capture")));
  writeFileSync(contradictoryManifest, JSON.stringify(manifestObject("contradictory")));
  sign(base, aiManifest, join(IMAGES, "ai-claim-test-root.png"));
  sign(base, captureManifest, join(IMAGES, "capture-claim-test-root.png"));
  sign(base, contradictoryManifest, join(IMAGES, "contradictory-claim-test-root.png"));
  sign(base, aiManifest, join(IMAGES, "remote-manifest.png"), [
    "-s",
    "-r",
    "https://example.invalid/remote.c2pa",
  ]);
  rmSync(join(IMAGES, "remote-manifest.c2pa"), { force: true });
  rmSync(aiManifest);
  rmSync(captureManifest);
  rmSync(contradictoryManifest);

  const corruptedSource = readFileSync(join(IMAGES, "ai-claim-test-root.png"));
  const idat = corruptedSource.indexOf("IDAT");
  if (idat < 0) throw new Error("IDAT chunk not found in generated fixture");
  corruptedSource[idat + 8] ^= 0xff;
  writeFileSync(join(IMAGES, "corrupted-asset.png"), corruptedSource);

  const headOnly = (width, height) =>
    Buffer.concat([
      Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      pngChunk(
        "IHDR",
        (() => {
          const ihdr = Buffer.alloc(13);
          ihdr.writeUInt32BE(width, 0);
          ihdr.writeUInt32BE(height, 4);
          ihdr[8] = 8;
          ihdr[9] = 2;
          return ihdr;
        })(),
      ),
      pngChunk("IDAT", Buffer.from([0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])),
      pngChunk("IEND", Buffer.alloc(0)),
    ]);

  writeFileSync(
    join(IMAGES, "metadata-ai-tool.png"),
    makePng(64, 64, 3, [["Software", "DALL·E 3 (synthetic fixture)"]]),
  );
  writeFileSync(
    join(IMAGES, "metadata-edit-tool.png"),
    makePng(64, 64, 4, [["Software", "Adobe Photoshop 25.0 (synthetic fixture)"]]),
  );
  writeFileSync(
    join(IMAGES, "metadata-params.png"),
    makePng(64, 64, 5, [
      ["parameters", '{"prompt": "<script>window.__pwned=1</script>", "steps": 20}'],
    ]),
  );
  writeFileSync(
    join(IMAGES, "metadata-workflow.png"),
    makePng(64, 64, 6, [["workflow", '{"nodes":[{"type":"KSampler"}]}']]),
  );
  writeFileSync(
    join(IMAGES, "metadata-unsigned-software.png"),
    makePng(64, 64, 7, [["Software", "Synthetic Camera App <img src=x onerror=window.__pwned=1>"]]),
  );
  writeFileSync(join(IMAGES, "large-dimensions.png"), headOnly(6000, 3000));

  writeFileSync(
    join(FIXTURES, "trust", "test-roots.pem"),
    readFileSync(join(SAMPLE, "trust_anchors.pem")),
  );
} else {
  console.error("Metadata-only mode: preserving the 12 existing PNG fixtures untouched.");
}

// ---------------------------------------------------------------------------
// Step 2: Deterministic multi-container metadata, IPTC & control fixtures
// ---------------------------------------------------------------------------

// 1. JPEG with EXIF UserComment Automatic1111 parameters (ASCII) + secret/XSS sentinel
const a1111Comment = Buffer.concat([
  Buffer.from("ASCII\0\0\0", "ascii"),
  Buffer.from(
    "SECRET_A1111_PROMPT_TOKEN <script>window.__a1111_xss=1</script>\nNegative prompt: blurry\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 424242, Size: 64x64, Model hash: deadbeef01",
    "utf8",
  ),
]);
writeFileSync(
  join(IMAGES, "jpeg-exif-a1111.jpg"),
  makeJpeg(64, 64, 11, [
    jpegExifSegment(
      buildTiff({
        littleEndian: false,
        exifIfd: [{ tag: 0x9286, kind: "undefined", value: a1111Comment }],
      }),
    ),
  ]),
);

// 2. JPEG with UTF-16 UNICODE ComfyUI UserComment + hostile/secret prompt sentinel
const comfyJson =
  '{"3":{"class_type":"KSampler","inputs":{"seed":99123,"steps":20}},"6":{"class_type":"CLIPTextEncode","inputs":{"text":"SECRET_COMFY_UNICODE_PROMPT <img src=x onerror=window.__comfy_xss=1>"}}}';
const comfyComment = Buffer.concat([Buffer.from("UNICODE\0", "ascii"), encodeUtf16Le(comfyJson)]);
writeFileSync(
  join(IMAGES, "jpeg-exif-comfyui-unicode.jpg"),
  makeJpeg(64, 64, 12, [
    jpegExifSegment(
      buildTiff({
        littleEndian: true,
        exifIfd: [{ tag: 0x9286, kind: "undefined", value: comfyComment }],
      }),
    ),
  ]),
);

// 3. JPEG with IPTC DigitalSourceType = trainedAlgorithmicMedia (XMP)
writeFileSync(
  join(IMAGES, "jpeg-iptc-ai.jpg"),
  makeJpeg(64, 64, 13, [
    jpegXmpSegment(
      makeXmpPacket({
        digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    ),
  ]),
);

// 4. JPEG with IPTC DigitalSourceType = digitalCapture (XMP, non-AI control)
writeFileSync(
  join(IMAGES, "jpeg-iptc-capture.jpg"),
  makeJpeg(64, 64, 14, [
    jpegXmpSegment(
      makeXmpPacket({
        digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
      }),
    ),
  ]),
);

// 5. WebP with EXIF Software ("FLUX.1 Dev")
writeFileSync(
  join(IMAGES, "webp-exif-flux.webp"),
  makeWebp(64, 64, [42, 128, 196, 255], {
    exif: buildTiff({
      littleEndian: true,
      ifd0: [{ tag: 0x0131, kind: "ascii", value: "FLUX.1 Dev" }],
    }),
  }),
);

// 6. WebP with XMP IPTC compositeWithTrainedAlgorithmicMedia
writeFileSync(
  join(IMAGES, "webp-xmp-iptc-ai-edit.webp"),
  makeWebp(64, 64, [184, 96, 52, 255], {
    xmp: makeXmpPacket({
      digitalSourceType:
        "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
    }),
  }),
);

// 7. AVIF (valid minimal BMFF) with Exif Software ("Midjourney")
writeFileSync(
  join(IMAGES, "avif-exif-midjourney.avif"),
  makeAvif(64, 64, {
    kind: "exif",
    payload: buildTiff({
      littleEndian: false,
      ifd0: [{ tag: 0x0131, kind: "ascii", value: "Midjourney" }],
    }),
  }),
);

// 8. AVIF (valid minimal BMFF) with application/rdf+xml XMP IPTC trainedAlgorithmicMedia
writeFileSync(
  join(IMAGES, "avif-xmp-iptc-ai.avif"),
  makeAvif(64, 64, {
    kind: "xmp",
    payload: makeXmpPacket({
      digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    }),
  }),
);

// 9. PNG with invokeai_metadata chunk (secret prompt string to test redaction)
writeFileSync(
  join(IMAGES, "png-invokeai-metadata.png"),
  makePng(64, 64, 21, [
    [
      "invokeai_metadata",
      '{"positive_prompt":"SECRET_INVOKEAI_PROMPT_TOKEN <script>window.__invoke_xss=1</script>","model":"sdxl"}',
    ],
  ]),
);

// 10. PNG with sui_image_params chunk (secret prompt string to test redaction)
writeFileSync(
  join(IMAGES, "png-sui-params.png"),
  makePng(64, 64, 22, [
    [
      "sui_image_params",
      '{"sui_image_params":{"prompt":"SECRET_SWARMUI_PROMPT_TOKEN <svg onload=window.__sui_xss=1>","steps":25}}',
    ],
  ]),
);

// 11. False-positive control: valid camera JPEG (Leica EXIF Make/Model/DateTimeOriginal/ISO/GPS, no AI)
writeFileSync(
  join(IMAGES, "jpeg-camera-leica-gps.jpg"),
  makeJpeg(64, 64, 31, [
    jpegExifSegment(
      buildTiff({
        littleEndian: false,
        ifd0: [
          { tag: 0x010f, kind: "ascii", value: "Leica Camera AG" },
          { tag: 0x0110, kind: "ascii", value: "LEICA M11-P" },
        ],
        exifIfd: [
          { tag: 0x829a, kind: "rational", value: [[1, 250]] },
          { tag: 0x829d, kind: "rational", value: [[20, 10]] },
          { tag: 0x8827, kind: "short", value: 200 },
          { tag: 0x9003, kind: "ascii", value: "2026:12:20 14:22:00" },
          { tag: 0x920a, kind: "rational", value: [[35, 1]] },
          { tag: 0xa434, kind: "ascii", value: "Summilux-M 35mm f/1.4" },
        ],
        gpsIfd: [
          { tag: 0x0001, kind: "ascii", value: "S" },
          {
            tag: 0x0002,
            kind: "rational",
            value: [
              [33, 1],
              [52, 1],
              [7, 1],
            ],
          },
          { tag: 0x0003, kind: "ascii", value: "E" },
          {
            tag: 0x0004,
            kind: "rational",
            value: [
              [151, 1],
              [12, 1],
              [33, 1],
            ],
          },
        ],
      }),
    ),
  ]),
);

// 12. False-positive control: Photoshop/Lightroom edit JPEG (no AI)
writeFileSync(
  join(IMAGES, "jpeg-edit-photoshop-lightroom.jpg"),
  makeJpeg(64, 64, 32, [
    jpegExifSegment(
      buildTiff({
        littleEndian: false,
        ifd0: [{ tag: 0x0131, kind: "ascii", value: "Adobe Photoshop Lightroom Classic 14.0" }],
      }),
    ),
    jpegXmpSegment(
      makeXmpPacket({
        creatorTool: "Adobe Photoshop 26.0",
      }),
    ),
  ]),
);

// 13. False-positive control: Retina Display P3 144 DPI screenshot PNG
writeFileSync(join(IMAGES, "png-retina-screenshot.png"), makeRetinaDisplayP3Png(128, 96, 33));

// 14. False-positive control: Stripped social-preset 1080px JPEG (1080x720, zero metadata)
writeFileSync(join(IMAGES, "jpeg-stripped-1080.jpg"), makeJpeg(1080, 720, 34, []));

// 15. JPEG APP13 IPTC IIM Credit naming AI generation (`iptc-ai-credit`)
writeFileSync(
  join(IMAGES, "jpeg-iptc-ai-credit.jpg"),
  makeJpeg(64, 64, 35, [jpegApp13IptcSegment([{ dataset: 110, value: "Made with Google AI" }])]),
);

// 16. JPEG APP13 IPTC IIM Credit naming AI-assisted editing (`iptc-ai-credit-edit`)
writeFileSync(
  join(IMAGES, "jpeg-iptc-ai-credit-edit.jpg"),
  makeJpeg(64, 64, 36, [
    jpegApp13IptcSegment([{ dataset: 110, value: "Edited with Generative AI" }]),
  ]),
);

// ---------------------------------------------------------------------------
// Step 3: Rewrite `tests/fixtures/manifest.json` with exact SHA-256 & metadata
// ---------------------------------------------------------------------------

const FIXTURE_SPECS = [
  // Existing 12 PNGs (preserved untouched in metadata-only mode)
  {
    file: "no-manifest.png",
    format: "png",
    category: "negative",
    expectedHeadline: "no-signals",
    expected: "no manifest present",
  },
  {
    file: "ai-claim-test-root.png",
    format: "png",
    category: "c2pa-ai",
    expectedHeadline: "ai-provenance",
    requiresTestRoots: true,
    expected: "valid AI generation claim; trusted only with test roots",
  },
  {
    file: "capture-claim-test-root.png",
    format: "png",
    category: "c2pa-capture",
    expectedHeadline: "credentials",
    requiresTestRoots: true,
    expected: "valid camera capture claim; trusted only with test roots",
  },
  {
    file: "corrupted-asset.png",
    format: "png",
    category: "c2pa-invalid",
    expectedHeadline: "unverified-credentials",
    requiresTestRoots: true,
    expected: "asset binding mismatch after signing",
  },
  {
    file: "contradictory-claim-test-root.png",
    format: "png",
    category: "c2pa-conflict",
    expectedHeadline: "review",
    requiresTestRoots: true,
    expected: "trusted claim records both AI generation and camera capture",
  },
  {
    file: "remote-manifest.png",
    format: "png",
    category: "c2pa-incomplete",
    expectedHeadline: "unverified-credentials",
    expected: "remote manifest reference; manifest data not embedded",
  },
  {
    file: "metadata-ai-tool.png",
    format: "png",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["generator-tool"],
    expected: "unsigned AI tool name in a PNG text field",
  },
  {
    file: "metadata-edit-tool.png",
    format: "png",
    category: "metadata-edit",
    expectedHeadline: "no-signals",
    expectedRules: ["edit-tool"],
    expected: "unsigned editing tool name; not an AI signal",
  },
  {
    file: "metadata-params.png",
    format: "png",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["png-parameters"],
    redactionSecrets: ["<script>window.__pwned=1</script>", "__pwned"],
    expected: "generation parameters field; value redacted from findings",
  },
  {
    file: "metadata-workflow.png",
    format: "png",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["png-workflow"],
    redactionSecrets: ["KSampler"],
    expected: "AI workflow field; value redacted from findings",
  },
  {
    file: "metadata-unsigned-software.png",
    format: "png",
    category: "negative",
    expectedHeadline: "no-signals",
    expectedRules: ["unsigned-software"],
    expected: "hostile string in an unsigned software field",
  },
  {
    file: "large-dimensions.png",
    format: "png",
    category: "negative",
    expectedHeadline: "no-signals",
    expected: "18 megapixels; preview skipped, byte checks still run",
  },
  // New 14 deterministic binary fixtures across PNG, JPEG, WebP, AVIF
  {
    file: "jpeg-exif-a1111.jpg",
    format: "jpeg",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["ai-generator-chunk"],
    redactionSecrets: ["SECRET_A1111_PROMPT_TOKEN", "__a1111_xss"],
    expected: "JPEG EXIF ASCII Automatic1111 UserComment; prompt redacted",
  },
  {
    file: "jpeg-exif-comfyui-unicode.jpg",
    format: "jpeg",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["ai-generator-chunk"],
    redactionSecrets: ["SECRET_COMFY_UNICODE_PROMPT", "__comfy_xss"],
    expected: "JPEG EXIF UTF-16 UNICODE ComfyUI UserComment; prompt and XSS redacted",
  },
  {
    file: "jpeg-iptc-ai.jpg",
    format: "jpeg",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["iptc-ai-generation"],
    expected: "JPEG XMP IPTC DigitalSourceType trainedAlgorithmicMedia",
  },
  {
    file: "jpeg-iptc-capture.jpg",
    format: "jpeg",
    category: "negative",
    expectedHeadline: "no-signals",
    expectedRules: ["iptc-capture"],
    expected: "JPEG XMP IPTC DigitalSourceType digitalCapture; non-AI control",
  },
  {
    file: "webp-exif-flux.webp",
    format: "webp",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["generator-tool"],
    expected: "WebP EXIF Software naming FLUX.1 Dev",
  },
  {
    file: "webp-xmp-iptc-ai-edit.webp",
    format: "webp",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["iptc-ai-edit"],
    expected: "WebP XMP IPTC DigitalSourceType compositeWithTrainedAlgorithmicMedia",
  },
  {
    file: "avif-exif-midjourney.avif",
    format: "avif",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["generator-tool"],
    expected: "AVIF minimal BMFF with Exif Software naming Midjourney",
  },
  {
    file: "avif-xmp-iptc-ai.avif",
    format: "avif",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["iptc-ai-generation"],
    expected: "AVIF minimal BMFF with application/rdf+xml XMP IPTC trainedAlgorithmicMedia",
  },
  {
    file: "png-invokeai-metadata.png",
    format: "png",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["ai-generator-chunk"],
    redactionSecrets: ["SECRET_INVOKEAI_PROMPT_TOKEN", "__invoke_xss"],
    expected: "PNG invokeai_metadata chunk; prompt and XSS redacted",
  },
  {
    file: "png-sui-params.png",
    format: "png",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["ai-generator-chunk"],
    redactionSecrets: ["SECRET_SWARMUI_PROMPT_TOKEN", "__sui_xss"],
    expected: "PNG sui_image_params chunk; prompt and XSS redacted",
  },
  {
    file: "jpeg-camera-leica-gps.jpg",
    format: "jpeg",
    category: "negative",
    expectedHeadline: "no-signals",
    expectedHasGps: true,
    redactionSecrets: ["GPSLatitude", "151"],
    expected:
      "Valid Leica camera JPEG with EXIF Make/Model/DateTimeOriginal/ISO and GPS flag; no AI",
  },
  {
    file: "jpeg-edit-photoshop-lightroom.jpg",
    format: "jpeg",
    category: "metadata-edit",
    expectedHeadline: "no-signals",
    expectedRules: ["edit-tool"],
    expected: "Photoshop and Lightroom edited JPEG; non-AI false-positive control",
  },
  {
    file: "png-retina-screenshot.png",
    format: "png",
    category: "negative",
    expectedHeadline: "no-signals",
    expectedDeliveryClue: "retina-screenshot",
    expected: "Retina Display P3 144 DPI screenshot PNG; non-AI delivery-clue control",
  },
  {
    file: "jpeg-stripped-1080.jpg",
    format: "jpeg",
    category: "negative",
    expectedHeadline: "no-signals",
    expectedDeliveryClue: "stripped-reencode",
    expected: "Stripped 1080px social-preset JPEG with zero metadata; non-AI control",
  },
  {
    file: "jpeg-iptc-ai-credit.jpg",
    format: "jpeg",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["iptc-ai-credit"],
    expected: "JPEG APP13 IPTC IIM Credit declaring AI generation (Made with Google AI)",
  },
  {
    file: "jpeg-iptc-ai-credit-edit.jpg",
    format: "jpeg",
    category: "metadata-ai",
    expectedHeadline: "ai-related",
    expectedRules: ["iptc-ai-credit-edit"],
    expected:
      "JPEG APP13 IPTC IIM Credit declaring AI-assisted editing (Edited with Generative AI)",
  },
];

const existingManifest = existsSync(join(FIXTURES, "manifest.json"))
  ? JSON.parse(readFileSync(join(FIXTURES, "manifest.json"), "utf8"))
  : null;

const manifest = {
  generatedAt: metadataOnly
    ? (existingManifest?.generatedAt ?? new Date().toISOString().slice(0, 10))
    : new Date().toISOString().slice(0, 10),
  generator: "scripts/generate-test-fixtures.mjs",
  c2patool: "0.9.12",
  signingCertificates: "c2patool sample es256 test certificates (FOR TESTING_ONLY)",
  trustRoots: "c2patool sample trust_anchors.pem (test-only)",
  fixtures: FIXTURE_SPECS.map((spec) => {
    const filePath = join(IMAGES, spec.file);
    const buf = readFileSync(filePath);
    return {
      file: spec.file,
      format: spec.format,
      category: spec.category,
      expectedHeadline: spec.expectedHeadline,
      expected: spec.expected,
      ...(spec.requiresTestRoots ? { requiresTestRoots: true } : {}),
      ...(spec.expectedRules ? { expectedRules: spec.expectedRules } : {}),
      ...(spec.redactionSecrets ? { redactionSecrets: spec.redactionSecrets } : {}),
      ...(spec.expectedHasGps ? { expectedHasGps: true } : {}),
      ...(spec.expectedDeliveryClue ? { expectedDeliveryClue: spec.expectedDeliveryClue } : {}),
      synthetic: true,
      sha256: sha256(filePath),
      bytes: buf.length,
    };
  }),
};

writeFileSync(join(FIXTURES, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
console.log(
  `Generated ${manifest.fixtures.length} fixture entries in tests/fixtures/manifest.json (${metadataOnly ? "metadata-only" : "full"} mode).`,
);
