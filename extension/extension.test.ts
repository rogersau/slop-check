/// <reference types="node" />
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";
import { describe, expect, it } from "vite-plus/test";

import {
  C2PA_DETECTED_LABEL,
  NEGATIVE_CAVEAT,
  quickInspect,
  sanitizeResultForStorage,
} from "./lib/quickInspect.js";

const EXTENSION_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(EXTENSION_DIR, "..");
const FIXTURES_DIR = resolve(REPO_ROOT, "tests/fixtures/images");

function loadFixtureBuffer(name: string): ArrayBuffer {
  const buf = readFileSync(resolve(FIXTURES_DIR, name));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function concatBytes(parts: Uint8Array[]): ArrayBuffer {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out.buffer;
}

function u32be(value: number): Uint8Array {
  return new Uint8Array([
    (value >>> 24) & 0xff,
    (value >>> 16) & 0xff,
    (value >>> 8) & 0xff,
    value & 0xff,
  ]);
}

function u32le(value: number): Uint8Array {
  return new Uint8Array([
    value & 0xff,
    (value >>> 8) & 0xff,
    (value >>> 16) & 0xff,
    (value >>> 24) & 0xff,
  ]);
}

function asciiBytes(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function makeSyntheticJpegWithApp11C2pa(): ArrayBuffer {
  const soi = new Uint8Array([0xff, 0xd8]);
  const app11Payload = concatBytes([
    asciiBytes("JP"),
    new Uint8Array([0x01, 0x01, 0x00, 0x00, 0x00, 0x01]),
    asciiBytes("jumb"),
    asciiBytes("jumd"),
    asciiBytes("c2pa"),
  ]);
  const app11Len = app11Payload.byteLength + 2;
  const app11Header = new Uint8Array([0xff, 0xeb, (app11Len >> 8) & 0xff, app11Len & 0xff]);
  // Minimal SOF0 declaring 64x48
  const sof0 = new Uint8Array([
    0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x30, 0x00, 0x40, 0x01, 0x01, 0x11, 0x00,
  ]);
  const eoi = new Uint8Array([0xff, 0xd9]);
  return concatBytes([soi, app11Header, new Uint8Array(app11Payload), sof0, eoi]);
}

function makeSyntheticWebpWithC2pa(): ArrayBuffer {
  // VP8X (10 bytes: flags=0, reserved=0, width-1=31, height-1=31)
  const vp8xBody = new Uint8Array([0x00, 0x00, 0x00, 0x00, 31, 0, 0, 31, 0, 0]);
  const vp8x = concatBytes([asciiBytes("VP8X"), u32le(vp8xBody.byteLength), vp8xBody]);
  const c2paBody = concatBytes([asciiBytes("jumb"), asciiBytes("c2pa")]);
  const c2paChunk = concatBytes([
    asciiBytes("C2PA"),
    u32le(c2paBody.byteLength),
    new Uint8Array(c2paBody),
  ]);
  const riffBody = concatBytes([
    asciiBytes("WEBP"),
    new Uint8Array(vp8x),
    new Uint8Array(c2paChunk),
  ]);
  return concatBytes([asciiBytes("RIFF"), u32le(riffBody.byteLength), new Uint8Array(riffBody)]);
}

function makeSyntheticAvifWithC2paUuid(): ArrayBuffer {
  const ftypBody = concatBytes([
    asciiBytes("avif"),
    u32be(0),
    asciiBytes("mif1"),
    asciiBytes("avif"),
  ]);
  const ftyp = concatBytes([
    u32be(8 + ftypBody.byteLength),
    asciiBytes("ftyp"),
    new Uint8Array(ftypBody),
  ]);

  // ispe box: version/flags(4) + width(4) + height(4) = 12 bytes
  const ispeBody = concatBytes([u32be(0), u32be(128), u32be(96)]);
  const ispe = concatBytes([
    u32be(8 + ispeBody.byteLength),
    asciiBytes("ispe"),
    new Uint8Array(ispeBody),
  ]);
  const ipco = concatBytes([u32be(8 + ispe.byteLength), asciiBytes("ipco"), new Uint8Array(ispe)]);
  const iprp = concatBytes([u32be(8 + ipco.byteLength), asciiBytes("iprp"), new Uint8Array(ipco)]);
  const meta = concatBytes([
    u32be(12 + iprp.byteLength),
    asciiBytes("meta"),
    u32be(0),
    new Uint8Array(iprp),
  ]);

  // C2PA JUMBF UUID box (d8fec3d6-1b0e-483c-9297-5828877ec481)
  const c2paUuid = new Uint8Array([
    0xd8, 0xfe, 0xc3, 0xd6, 0x1b, 0x0e, 0x48, 0x3c, 0x92, 0x97, 0x58, 0x28, 0x87, 0x7e, 0xc4, 0x81,
  ]);
  const uuidBody = concatBytes([c2paUuid, asciiBytes("jumb"), asciiBytes("c2pa")]);
  const uuidBox = concatBytes([
    u32be(8 + uuidBody.byteLength),
    asciiBytes("uuid"),
    new Uint8Array(uuidBody),
  ]);

  return concatBytes([new Uint8Array(ftyp), new Uint8Array(meta), new Uint8Array(uuidBox)]);
}

function makePngChunk(type: string, body: Uint8Array): Uint8Array {
  return new Uint8Array(
    concatBytes([u32be(body.byteLength), asciiBytes(type), body, new Uint8Array(4)]),
  );
}

function makeSyntheticPngWithChunks(extraChunks: Uint8Array[]): ArrayBuffer {
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdrBody = new Uint8Array([0, 0, 0, 16, 0, 0, 0, 16, 8, 2, 0, 0, 0]);
  const ihdr = makePngChunk("IHDR", ihdrBody);
  const iend = makePngChunk("IEND", new Uint8Array(0));
  return concatBytes([sig, ihdr, ...extraChunks, iend]);
}

describe("extension manifest.json & static security guardrails", () => {
  const manifestPath = resolve(EXTENSION_DIR, "manifest.json");
  const manifestRaw = readFileSync(manifestPath, "utf8");
  const manifest = JSON.parse(manifestRaw) as {
    manifest_version: number;
    name: string;
    version: string;
    permissions?: string[];
    host_permissions?: string[];
    optional_host_permissions?: string[];
    background?: { service_worker?: string; type?: string };
    action?: { default_popup?: string };
    content_scripts?: Array<{ matches: string[]; js?: string[]; css?: string[] }>;
    web_accessible_resources?: Array<{ resources: string[]; matches: string[] }>;
    content_security_policy?: { extension_pages?: string };
  };

  it("is valid Manifest V3 with strictly minimal permissions and zero <all_urls>", () => {
    expect(manifest.manifest_version).toBe(3);
    expect(manifest.name).toContain("Slop Check");
    expect(manifest.permissions).toEqual(["contextMenus", "storage", "activeTab"]);
    expect(manifest.host_permissions).toBeUndefined();
    expect(manifest.optional_host_permissions).toBeUndefined();
    expect(manifestRaw).not.toContain("<all_urls>");
  });

  it("enforces strict MV3 extension_pages CSP without inline scripts or eval", () => {
    const csp = manifest.content_security_policy?.extension_pages ?? "";
    expect(csp).toContain("script-src 'self'");
    expect(csp).toContain("object-src 'none'");
    expect(csp).toContain("style-src 'self'");
    expect(csp).not.toContain("unsafe-inline");
    expect(csp).not.toContain("unsafe-eval");
  });

  it("references only files that exist on disk under extension/", () => {
    const referenced = [
      manifest.background?.service_worker,
      manifest.action?.default_popup,
      ...(manifest.content_scripts ?? []).flatMap((cs) => [...(cs.js ?? []), ...(cs.css ?? [])]),
      ...(manifest.web_accessible_resources ?? []).flatMap((r) => r.resources),
    ].filter((value): value is string => Boolean(value));

    expect(referenced.length).toBeGreaterThanOrEqual(4);
    for (const relPath of referenced) {
      expect(existsSync(resolve(EXTENSION_DIR, relPath))).toBe(true);
    }
  });

  it("contains zero inline scripts, eval, innerHTML, or credentialed fetches across extension files", () => {
    const popupHtml = readFileSync(resolve(EXTENSION_DIR, "popup.html"), "utf8");
    // No inline <script> bodies (only external <script type="module" src="popup.js">)
    expect(popupHtml).not.toMatch(/<script(?![^>]*\bsrc=)[^>]*>/i);
    expect(popupHtml).not.toMatch(/\bon\w+\s*=/i);
    expect(popupHtml).not.toMatch(/\bstyle\s*=/i);

    for (const file of ["background.js", "content.js", "popup.js", "lib/quickInspect.js"]) {
      const src = readFileSync(resolve(EXTENSION_DIR, file), "utf8");
      expect(src).not.toMatch(/\beval\s*\(/);
      expect(src).not.toMatch(/\bnew\s+Function\s*\(/);
      expect(src).not.toContain(".innerHTML");
      expect(src).not.toContain(".outerHTML");
      expect(src).not.toContain("insertAdjacentHTML");
      expect(src).not.toContain('credentials: "include"');
    }
  });
});

describe("quickInspect on real repository fixtures", () => {
  it("detects C2PA presence in ai-claim-test-root.png without claiming verification", async () => {
    const buf = loadFixtureBuffer("ai-claim-test-root.png");
    const result = await quickInspect(buf);

    expect(result.ok).toBe(true);
    expect(result.format).toBe("png");
    expect(result.width).toBeGreaterThan(0);
    expect(result.height).toBeGreaterThan(0);
    expect(result.c2pa.present).toBe(true);
    expect(result.c2pa.verified).toBe(false);
    expect(result.c2pa.container).toBe("png:caBX");
    expect(result.c2pa.label).toBe(C2PA_DETECTED_LABEL);
    expect(result.verdict.kind).toBe("c2pa-present");
    expect(result.verdict.tone).toBe("caution");
    expect(result.verdict.summary).toContain("signature check requires full Slop Check app");
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("detects unsigned AI tool metadata in metadata-ai-tool.png", async () => {
    const buf = loadFixtureBuffer("metadata-ai-tool.png");
    const result = await quickInspect(buf);

    expect(result.ok).toBe(true);
    expect(result.format).toBe("png");
    expect(result.c2pa.present).toBe(false);
    expect(result.verdict.kind).toBe("ai-clues");
    expect(result.verdict.tone).toBe("ai");
    expect(result.software.some((s) => /DALL/i.test(s))).toBe(true);
    expect(result.clues.some((c) => c.kind === "ai-metadata")).toBe(true);
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("extracts camera Make/Model and redacts GPS coordinates in jpeg-camera-leica-gps.jpg", async () => {
    const buf = loadFixtureBuffer("jpeg-camera-leica-gps.jpg");
    const result = await quickInspect(buf);

    expect(result.ok).toBe(true);
    expect(result.format).toBe("jpeg");
    expect(result.width).toBeGreaterThan(0);
    expect(result.height).toBeGreaterThan(0);
    expect(result.camera?.make).toBe("Leica Camera AG");
    expect(result.camera?.model).toBe("LEICA M11-P");
    expect(result.privacy.gpsPresent).toBe(true);
    expect(result.privacy.redactedFieldCount).toBeGreaterThanOrEqual(1);
    expect(result.clues.some((c) => c.kind === "privacy" && /redacted/i.test(c.detail))).toBe(true);
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);

    // Strictly verify raw GPS coordinates from the fixture (33°52'07"S, 151°12'33"E) never appear.
    const serialized = JSON.stringify(result);
    expect(serialized).not.toMatch(
      /33\.86|151\.20|33°|151°|52'|latitude|longitude|openstreetmap|google\.com\/maps/i,
    );
    expect(serialized).not.toMatch(/100%\s*(?:human|authentic|real)/i);
  });

  it("reports clean no-signals result with mandatory negative caveat on no-manifest.png", async () => {
    const buf = loadFixtureBuffer("no-manifest.png");
    const result = await quickInspect(buf);

    expect(result.ok).toBe(true);
    expect(result.format).toBe("png");
    expect(result.c2pa.present).toBe(false);
    expect(result.c2pa.verified).toBe(false);
    expect(result.privacy.gpsPresent).toBe(false);
    expect(result.verdict.kind).toBe("no-signals");
    expect(result.verdict.tone).toBe("neutral");
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("detects PNG AI prompt/workflow/SwarmUI/InvokeAI chunks while redacting payload contents", async () => {
    for (const fixture of [
      "metadata-params.png",
      "metadata-workflow.png",
      "png-sui-params.png",
      "png-invokeai-metadata.png",
    ]) {
      const result = await quickInspect(loadFixtureBuffer(fixture));
      expect(result.ok, fixture).toBe(true);
      expect(result.verdict.kind, fixture).toBe("ai-clues");
      expect(result.privacy.redactedFieldCount, fixture).toBeGreaterThanOrEqual(1);
      expect(result.caveat, fixture).toBe(NEGATIVE_CAVEAT);
    }
  });

  it("detects XMP IPTC DigitalSourceType AI tags across JPEG, WebP, and AVIF fixtures", async () => {
    for (const fixture of [
      "jpeg-iptc-ai.jpg",
      "webp-xmp-iptc-ai-edit.webp",
      "avif-xmp-iptc-ai.avif",
    ]) {
      const result = await quickInspect(loadFixtureBuffer(fixture));
      expect(result.ok, fixture).toBe(true);
      expect(result.verdict.kind, fixture).toBe("ai-clues");
      expect(result.digitalSourceType, fixture).not.toBeNull();
      expect(
        result.clues.some((c) => c.kind === "iptc"),
        fixture,
      ).toBe(true);
      expect(result.caveat, fixture).toBe(NEGATIVE_CAVEAT);
    }
  });

  it("detects EXIF AI UserComment & AVIF Midjourney metadata, and treats Photoshop edits neutrally", async () => {
    const a1111 = await quickInspect(loadFixtureBuffer("jpeg-exif-a1111.jpg"));
    expect(a1111.ok).toBe(true);
    expect(a1111.verdict.kind).toBe("ai-clues");

    const comfy = await quickInspect(loadFixtureBuffer("jpeg-exif-comfyui-unicode.jpg"));
    expect(comfy.ok).toBe(true);
    expect(comfy.verdict.kind).toBe("ai-clues");

    const avifMj = await quickInspect(loadFixtureBuffer("avif-exif-midjourney.avif"));
    expect(avifMj.ok).toBe(true);
    expect(avifMj.format).toBe("avif");
    expect(avifMj.verdict.kind).toBe("ai-clues");

    const psEdit = await quickInspect(loadFixtureBuffer("jpeg-edit-photoshop-lightroom.jpg"));
    expect(psEdit.ok).toBe(true);
    expect(psEdit.verdict.kind).toBe("camera-or-edit");
    expect(psEdit.verdict.tone).toBe("neutral");

    const webpFlux = await quickInspect(loadFixtureBuffer("webp-exif-flux.webp"));
    expect(webpFlux.ok).toBe(true);
    expect(webpFlux.format).toBe("webp");
    expect(webpFlux.verdict.kind).toBe("ai-clues");

    const iptcCredit = await quickInspect(loadFixtureBuffer("jpeg-iptc-ai-credit.jpg"));
    expect(iptcCredit.ok).toBe(true);
    expect(iptcCredit.verdict.kind).toBe("ai-clues");

    const iptcCreditEdit = await quickInspect(loadFixtureBuffer("jpeg-iptc-ai-credit-edit.jpg"));
    expect(iptcCreditEdit.ok).toBe(true);
    expect(iptcCreditEdit.verdict.kind).toBe("ai-clues");

    const iptcCapture = await quickInspect(loadFixtureBuffer("jpeg-iptc-capture.jpg"));
    expect(iptcCapture.ok).toBe(true);
    expect(iptcCapture.verdict.kind).toBe("camera-or-edit");
    expect(iptcCapture.verdict.tone).toBe("neutral");

    const largeValid = await quickInspect(loadFixtureBuffer("large-dimensions.png"));
    expect(largeValid.ok).toBe(true);
    expect(largeValid.width).toBe(6000);
    expect(largeValid.height).toBe(3000);
    expect(largeValid.caveat).toBe(NEGATIVE_CAVEAT);

    // Synthetic PNG exceeding the 16,384 px side limit is cleanly rejected.
    const tooWidePng = concatBytes([
      new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
      makePngChunk("IHDR", new Uint8Array([0, 0, 0x4e, 0x20, 0, 0, 0, 16, 8, 2, 0, 0, 0])),
      makePngChunk("IEND", new Uint8Array(0)),
    ]);
    const tooWideRes = await quickInspect(tooWidePng);
    expect(tooWideRes.ok).toBe(false);
    expect(tooWideRes.error?.code).toBe("dimensions");
    expect(tooWideRes.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("never outputs fake percentages or 100% human/authentic claims on any tested fixture", async () => {
    for (const fixture of [
      "ai-claim-test-root.png",
      "metadata-ai-tool.png",
      "jpeg-camera-leica-gps.jpg",
      "no-manifest.png",
    ]) {
      const result = await quickInspect(loadFixtureBuffer(fixture));
      const serialized = JSON.stringify(result);
      expect(serialized, fixture).not.toMatch(/\b\d+\s*%/);
      expect(serialized, fixture).not.toMatch(/100%\s*(?:human|authentic|real)/i);
      expect(result.caveat, fixture).toBe(NEGATIVE_CAVEAT);
    }
  });
});

describe("quickInspect container edge cases, C2PA containers, and byte immutability", () => {
  it("detects C2PA presence in JPEG APP11, WebP C2PA, and AVIF uuid without claiming verification", async () => {
    const jpegRes = await quickInspect(makeSyntheticJpegWithApp11C2pa());
    expect(jpegRes.ok).toBe(true);
    expect(jpegRes.format).toBe("jpeg");
    expect(jpegRes.width).toBe(64);
    expect(jpegRes.height).toBe(48);
    expect(jpegRes.c2pa).toEqual({
      present: true,
      verified: false,
      container: "jpeg:APP11-JUMBF",
      label: C2PA_DETECTED_LABEL,
    });

    const webpRes = await quickInspect(makeSyntheticWebpWithC2pa());
    expect(webpRes.ok).toBe(true);
    expect(webpRes.format).toBe("webp");
    expect(webpRes.width).toBe(32);
    expect(webpRes.height).toBe(32);
    expect(webpRes.c2pa).toEqual({
      present: true,
      verified: false,
      container: "webp:C2PA",
      label: C2PA_DETECTED_LABEL,
    });

    const avifRes = await quickInspect(makeSyntheticAvifWithC2paUuid());
    expect(avifRes.ok).toBe(true);
    expect(avifRes.format).toBe("avif");
    expect(avifRes.width).toBe(128);
    expect(avifRes.height).toBe(96);
    expect(avifRes.c2pa).toEqual({
      present: true,
      verified: false,
      container: "avif:uuid",
      label: C2PA_DETECTED_LABEL,
    });
  });

  it("flags unsupported formats (HEIC, GIF, SVG) and empty buffers cleanly", async () => {
    const heic = concatBytes([
      u32be(20),
      asciiBytes("ftyp"),
      asciiBytes("heic"),
      u32be(0),
      asciiBytes("mif1"),
    ]);
    const heicRes = await quickInspect(heic);
    expect(heicRes.ok).toBe(false);
    expect(heicRes.error?.detectedFormat).toBe("heic");
    expect(heicRes.verdict.kind).toBe("unsupported");
    expect(heicRes.caveat).toBe(NEGATIVE_CAVEAT);

    const gif = concatBytes([asciiBytes("GIF89a\x01\x00\x01\x00\x00\x00\x00")]);
    const gifRes = await quickInspect(gif);
    expect(gifRes.ok).toBe(false);
    expect(gifRes.error?.detectedFormat).toBe("gif");
    expect(gifRes.verdict.kind).toBe("unsupported");

    const svg = concatBytes([
      asciiBytes('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>'),
    ]);
    const svgRes = await quickInspect(svg);
    expect(svgRes.ok).toBe(false);
    expect(svgRes.error?.detectedFormat).toBe("svg");
    expect(svgRes.verdict.kind).toBe("unsupported");

    const emptyRes = await quickInspect(new ArrayBuffer(0));
    expect(emptyRes.ok).toBe(false);
    expect(emptyRes.error?.code).toBe("empty");
    expect(emptyRes.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("preserves exact original ArrayBuffer bytes without mutation", async () => {
    const buf = loadFixtureBuffer("ai-claim-test-root.png");
    const before = new Uint8Array(buf.slice(0));
    await quickInspect(buf);
    const after = new Uint8Array(buf);
    expect(after).toEqual(before);
  });

  it("sanitizes results for chrome.storage.session without persisting raw bytes", async () => {
    const raw = await quickInspect(loadFixtureBuffer("jpeg-camera-leica-gps.jpg"));
    const dirty = { ...raw, rawBuffer: new ArrayBuffer(16), secretPrompt: "hidden" };
    const clean = sanitizeResultForStorage(dirty, {
      sourceLabel: "example.com",
      sourceKind: "context-menu",
    });

    expect("rawBuffer" in clean).toBe(false);
    expect("secretPrompt" in clean).toBe(false);
    expect(clean.c2pa.verified).toBe(false);
    expect(clean.privacy.gpsPresent).toBe(true);
    expect(clean.sourceLabel).toBe("example.com");
    expect(clean.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("inflates compressed PNG zTXt AI chunks and redacts XMP GPS coordinates", async () => {
    const ztxtBody = new Uint8Array(
      concatBytes([
        asciiBytes("parameters"),
        new Uint8Array([0, 0]),
        new Uint8Array(deflateSync(Buffer.from("secret prompt\nSteps: 30, Sampler: Euler"))),
      ]),
    );
    const xmpXml =
      '<x:xmpmeta xmlns:x="adobe:ns:meta/">' +
      '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:exif="http://ns.adobe.com/exif/1.0/">' +
      '<rdf:Description rdf:about="" exif:GPSLatitude="33,52.11S" exif:GPSLongitude="151,12.55E"/>' +
      "</rdf:RDF></x:xmpmeta>";
    const itxtBody = new Uint8Array(
      concatBytes([
        asciiBytes("XML:com.adobe.xmp"),
        new Uint8Array([0, 0, 0, 0, 0]),
        asciiBytes(xmpXml),
      ]),
    );

    const png = makeSyntheticPngWithChunks([
      makePngChunk("zTXt", ztxtBody),
      makePngChunk("iTXt", itxtBody),
    ]);
    const result = await quickInspect(png);

    expect(result.ok).toBe(true);
    expect(result.verdict.kind).toBe("ai-clues");
    expect(result.privacy.gpsPresent).toBe(true);
    expect(result.privacy.redactedFieldCount).toBeGreaterThanOrEqual(2);
    const serialized = JSON.stringify(result);
    expect(serialized).not.toContain("secret prompt");
    expect(serialized).not.toContain("33,52.11S");
    expect(serialized).not.toContain("151,12.55E");
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
  });
});
