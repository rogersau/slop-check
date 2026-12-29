import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vite-plus/test";
import {
  extractLocalGpsFromBytes,
  extractLocalPromptsFromBytes,
  inspectSensitiveLocalDetails,
} from "./sensitiveInspector";

const FIXTURES = join(import.meta.dirname, "..", "..", "tests", "fixtures", "images");

function u16be(v: number): Uint8Array {
  return new Uint8Array([(v >> 8) & 0xff, v & 0xff]);
}

function u32be(v: number): Uint8Array {
  return new Uint8Array([(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff]);
}

function joinBytes(...parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(new ArrayBuffer(total));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function buildJpegWithExifGps(options: {
  latRef: "N" | "S";
  lat: [number, number, number];
  lonRef: "E" | "W";
  lon: [number, number, number];
  altitude?: { value: number; belowSeaLevel?: boolean };
  dateStamp?: string;
  timeStamp?: [number, number, number];
}): ArrayBuffer {
  const enc = new TextEncoder();
  const tiff = new Uint8Array(512);
  const view = new DataView(tiff.buffer);
  tiff.set(enc.encode("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, 8, false);

  // IFD0 at 8: 1 entry -> GPSInfoIFDPointer (0x8825) pointing to 26
  view.setUint16(8, 1, false);
  view.setUint16(10, 0x8825, false);
  view.setUint16(12, 4, false);
  view.setUint32(14, 1, false);
  view.setUint32(18, 26, false);
  view.setUint32(22, 0, false);

  const gpsEntries =
    4 + (options.altitude ? 2 : 0) + (options.dateStamp ? 1 : 0) + (options.timeStamp ? 1 : 0);
  view.setUint16(26, gpsEntries, false);
  let entryCursor = 28;
  let dataCursor = 28 + gpsEntries * 12 + 4;

  const writeEntry = (tag: number, type: number, count: number, valueOrOffset: number) => {
    view.setUint16(entryCursor, tag, false);
    view.setUint16(entryCursor + 2, type, false);
    view.setUint32(entryCursor + 4, count, false);
    view.setUint32(entryCursor + 8, valueOrOffset, false);
    entryCursor += 12;
  };

  const writeRational = (num: number, den: number) => {
    view.setUint32(dataCursor, num, false);
    view.setUint32(dataCursor + 4, den, false);
    dataCursor += 8;
  };

  // Lat ref (inline 2 bytes)
  view.setUint16(entryCursor, 0x0001, false);
  view.setUint16(entryCursor + 2, 2, false);
  view.setUint32(entryCursor + 4, 2, false);
  tiff[entryCursor + 8] = options.latRef.charCodeAt(0);
  tiff[entryCursor + 9] = 0;
  entryCursor += 12;

  // Lat triple
  const latOff = dataCursor;
  writeRational(Math.round(options.lat[0] * 100), 100);
  writeRational(Math.round(options.lat[1] * 100), 100);
  writeRational(Math.round(options.lat[2] * 100), 100);
  writeEntry(0x0002, 5, 3, latOff);

  // Lon ref
  view.setUint16(entryCursor, 0x0003, false);
  view.setUint16(entryCursor + 2, 2, false);
  view.setUint32(entryCursor + 4, 2, false);
  tiff[entryCursor + 8] = options.lonRef.charCodeAt(0);
  tiff[entryCursor + 9] = 0;
  entryCursor += 12;

  // Lon triple
  const lonOff = dataCursor;
  writeRational(Math.round(options.lon[0] * 100), 100);
  writeRational(Math.round(options.lon[1] * 100), 100);
  writeRational(Math.round(options.lon[2] * 100), 100);
  writeEntry(0x0004, 5, 3, lonOff);

  if (options.altitude) {
    view.setUint16(entryCursor, 0x0005, false);
    view.setUint16(entryCursor + 2, 1, false);
    view.setUint32(entryCursor + 4, 1, false);
    tiff[entryCursor + 8] = options.altitude.belowSeaLevel ? 1 : 0;
    entryCursor += 12;

    const altOff = dataCursor;
    writeRational(Math.round(Math.abs(options.altitude.value) * 10), 10);
    writeEntry(0x0006, 5, 1, altOff);
  }

  if (options.timeStamp) {
    const timeOff = dataCursor;
    writeRational(options.timeStamp[0], 1);
    writeRational(options.timeStamp[1], 1);
    writeRational(options.timeStamp[2], 1);
    writeEntry(0x0007, 5, 3, timeOff);
  }

  if (options.dateStamp) {
    const dateBytes = enc.encode(`${options.dateStamp}\0`);
    const dateOff = dataCursor;
    tiff.set(dateBytes, dateOff);
    dataCursor += dateBytes.byteLength;
    writeEntry(0x001d, 2, dateBytes.byteLength, dateOff);
  }

  const exif = joinBytes(enc.encode("Exif\0\0"), tiff.subarray(0, dataCursor));
  const jpeg = joinBytes(
    new Uint8Array([0xff, 0xd8, 0xff, 0xe1]),
    u16be(exif.byteLength + 2),
    exif,
    new Uint8Array([0xff, 0xd9]),
  );
  return jpeg.buffer;
}

function buildJpegWithXmp(xmpXml: string): ArrayBuffer {
  const enc = new TextEncoder();
  const payload = joinBytes(enc.encode("http://ns.adobe.com/xap/1.0/\0"), enc.encode(xmpXml));
  const jpeg = joinBytes(
    new Uint8Array([0xff, 0xd8, 0xff, 0xe1]),
    u16be(payload.byteLength + 2),
    payload,
    new Uint8Array([0xff, 0xd9]),
  );
  return jpeg.buffer;
}

describe("sensitiveInspector (on-demand local GPS & prompt decoder)", () => {
  it("decodes EXIF GPS coordinates, altitude, UTC timestamp, and map links locally", () => {
    const jpeg = buildJpegWithExifGps({
      latRef: "S",
      lat: [33, 52, 7.7],
      lonRef: "E",
      lon: [151, 12, 33.5],
      altitude: { value: 42.5 },
      dateStamp: "2026:09:14",
      timeStamp: [4, 12, 30],
    });

    const gps = extractLocalGpsFromBytes(jpeg);
    expect(gps).not.toBeNull();
    expect(gps?.source).toBe("exif");
    expect(gps?.latitude).toBeCloseTo(-33.8688, 3);
    expect(gps?.longitude).toBeCloseTo(151.2093, 3);
    expect(gps?.decimalText).toBe("-33.868806, 151.209306");
    expect(gps?.dmsText).toContain("33°52'");
    expect(gps?.dmsText).toContain("151°12'");
    expect(gps?.altitudeMeters).toBe(42.5);
    expect(gps?.timestampUtc).toBe("2026-09-14 04:12:30 UTC");
    expect(gps?.osmUrl).toContain("openstreetmap.org");
    expect(gps?.googleMapsUrl).toContain("google.com/maps");
  });

  it("decodes GPS from the real Leica GPS fixture image", () => {
    const buf = readFileSync(join(FIXTURES, "jpeg-camera-leica-gps.jpg"));
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    const gps = extractLocalGpsFromBytes(ab);
    expect(gps).not.toBeNull();
    expect(gps?.latitude).toBeLessThan(0);
    expect(gps?.longitude).toBeGreaterThan(150);
  });

  it("decodes XMP DMS GPS fallback cleanly", () => {
    const jpeg = buildJpegWithXmp(
      '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:GPSLatitude="33,52.1S" exif:GPSLongitude="151,12.5E" exif:GPSAltitude="15/1"/></rdf:RDF></x:xmpmeta>',
    );
    const gps = extractLocalGpsFromBytes(jpeg);
    expect(gps).not.toBeNull();
    expect(gps?.source).toBe("xmp");
    expect(gps?.latitude).toBeCloseTo(-33.8683, 3);
    expect(gps?.longitude).toBeCloseTo(151.2083, 3);
    expect(gps?.altitudeMeters).toBe(15);
  });

  it("returns null safely on malformed/empty buffers without throwing", () => {
    expect(extractLocalGpsFromBytes(new ArrayBuffer(0))).toBeNull();
    expect(
      extractLocalGpsFromBytes(new Uint8Array([0xff, 0xd8, 0xff, 0xe1, 0, 4, 0, 0]).buffer),
    ).toBeNull();
  });

  it("extracts PNG prompt parameters & pretty-prints ComfyUI workflow JSON on demand", async () => {
    const enc = new TextEncoder();
    const makeChunk = (type: string, body: Uint8Array) =>
      joinBytes(u32be(body.byteLength), enc.encode(type), body, u32be(0));

    const png = joinBytes(
      new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      makeChunk(
        "tEXt",
        enc.encode("parameters\0a sunlit studio portrait\nSteps: 28, Sampler: Euler"),
      ),
      makeChunk(
        "tEXt",
        enc.encode('prompt\0{"1":{"class_type":"KSampler","inputs":{"steps":20}}}'),
      ),
      makeChunk("IEND", new Uint8Array(0)),
    );
    const ab = png.buffer;

    const prompts = await extractLocalPromptsFromBytes(ab);
    expect(prompts).toHaveLength(2);
    expect(prompts[0]?.key).toBe("PNG:parameters");
    expect(prompts[0]?.text).toContain("a sunlit studio portrait");
    expect(prompts[1]?.key).toBe("PNG:prompt");
    expect(prompts[1]?.isJson).toBe(true);
    expect(prompts[1]?.text).toContain('"class_type": "KSampler"');

    const details = await inspectSensitiveLocalDetails(new Blob([ab], { type: "image/png" }));
    expect(details.gps).toBeNull();
    expect(details.prompts).toHaveLength(2);
  });
});
