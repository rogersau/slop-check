import { test, expect, type Page, type Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { REMOTE_CONSENT_POLICY_VERSION, REMOTE_PROVIDERS } from "../../shared/remote";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const TEST_ANCHORS = readFileSync(
  join(import.meta.dirname, "..", "fixtures", "trust", "test-roots.pem"),
  "utf8",
);

const SECRET_PROMPT = "SECRET_PROMPT_DO_NOT_LEAK_9F42A";
const SECRET_RAW_PAYLOAD = "RAW_UPSTREAM_SECRET_PAYLOAD_77B1";
const SECRET_FILENAME = "private-client-upload-2026-secret.jpg";

function ascii(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((sum, part) => sum + part.byteLength, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function u16be(value: number): Uint8Array {
  return Uint8Array.of((value >> 8) & 0xff, value & 0xff);
}

function u32be(value: number): Uint8Array {
  const buf = new Uint8Array(4);
  new DataView(buf.buffer).setUint32(0, value, false);
  return buf;
}

function u32le(value: number): Uint8Array {
  const buf = new Uint8Array(4);
  new DataView(buf.buffer).setUint32(0, value, true);
  return buf;
}

function bmffBox(type: string, ...payloads: Uint8Array[]): Uint8Array {
  const body = concatBytes(...payloads);
  return concatBytes(u32be(8 + body.byteLength), ascii(type), body);
}

function makeExifTiffWithSoftwareAndPrompt(software: string, prompt: string): Uint8Array {
  const softwareBytes = ascii(`${software}\0`);
  const userComment = ascii(
    `ASCII\0\0\0${prompt}\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 42`,
  );

  // Header (8) + IFD0 (2 + 2*12 + 4 = 30) + ExifIFD (2 + 1*12 + 4 = 18) = 56
  const ifd0Offset = 8;
  const exifIfdOffset = ifd0Offset + 2 + 2 * 12 + 4;
  const softwareOffset = exifIfdOffset + 2 + 12 + 4;
  const commentOffset = softwareOffset + softwareBytes.byteLength;
  const total = commentOffset + userComment.byteLength;

  const tiff = new Uint8Array(total);
  const view = new DataView(tiff.buffer);
  tiff.set(ascii("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, ifd0Offset, false);

  // IFD0: 2 entries (Software 0x0131, ExifIFD 0x8769)
  view.setUint16(ifd0Offset, 2, false);
  const e0 = ifd0Offset + 2;
  view.setUint16(e0, 0x0131, false);
  view.setUint16(e0 + 2, 2, false);
  view.setUint32(e0 + 4, softwareBytes.byteLength, false);
  view.setUint32(e0 + 8, softwareOffset, false);

  const e1 = e0 + 12;
  view.setUint16(e1, 0x8769, false);
  view.setUint16(e1 + 2, 4, false);
  view.setUint32(e1 + 4, 1, false);
  view.setUint32(e1 + 8, exifIfdOffset, false);
  view.setUint32(e1 + 12, 0, false);

  // ExifIFD: 1 entry (UserComment 0x9286)
  view.setUint16(exifIfdOffset, 1, false);
  const ex0 = exifIfdOffset + 2;
  view.setUint16(ex0, 0x9286, false);
  view.setUint16(ex0 + 2, 7, false);
  view.setUint32(ex0 + 4, userComment.byteLength, false);
  view.setUint32(ex0 + 8, commentOffset, false);
  view.setUint32(ex0 + 12, 0, false);

  tiff.set(softwareBytes, softwareOffset);
  tiff.set(userComment, commentOffset);
  return tiff;
}

/**
 * Valid 1x1 baseline JPEG with an APP1 EXIF segment carrying Software + A1111 UserComment.
 */
function buildSyntheticJpeg(software: string, prompt: string): Buffer {
  const tiff = makeExifTiffWithSoftwareAndPrompt(software, prompt);
  const app1Payload = concatBytes(ascii("Exif\0\0"), tiff);
  const app1 = concatBytes(
    Uint8Array.of(0xff, 0xe1),
    u16be(app1Payload.byteLength + 2),
    app1Payload,
  );

  // Minimal valid 1x1 grayscale baseline JPEG body (without SOI)
  const dqt = Uint8Array.from([0xff, 0xdb, 0x00, 0x43, 0x00, ...new Array(64).fill(1)]);
  const sof0 = Uint8Array.from([
    0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
  ]);
  const dhtDc = Uint8Array.from([
    0xff, 0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  ]);
  const dhtAc = Uint8Array.from([
    0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  ]);
  const sosAndData = Uint8Array.from([
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x7f, 0xff, 0xd9,
  ]);

  return Buffer.from(
    concatBytes(Uint8Array.of(0xff, 0xd8), app1, dqt, sof0, dhtDc, dhtAc, sosAndData),
  );
}

/**
 * Valid 1x1 lossless WebP carrying an XMP IPTC DigitalSourceType chunk.
 */
function buildSyntheticWebpWithXmp(): Buffer {
  const vp8xPayload = Uint8Array.from([
    0x04,
    0x00,
    0x00,
    0x00, // XMP flag (bit 2)
    0x00,
    0x00,
    0x00, // width - 1 = 0 -> 1px
    0x00,
    0x00,
    0x00, // height - 1 = 0 -> 1px
  ]);
  // Minimal valid 1x1 VP8L lossless bitstream
  const vp8lPayload = Uint8Array.from([
    0x2f, 0x00, 0x00, 0x00, 0x00, 0x07, 0x10, 0xfe, 0x8f, 0xfe, 0x07, 0x00,
  ]);
  const xmpPayload = ascii(
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>',
  );

  const webpChunk = (fourcc: string, data: Uint8Array) =>
    concatBytes(
      ascii(fourcc),
      u32le(data.byteLength),
      data,
      data.byteLength % 2 === 1 ? Uint8Array.of(0) : new Uint8Array(),
    );

  const body = concatBytes(
    webpChunk("VP8X", vp8xPayload),
    webpChunk("VP8L", vp8lPayload),
    webpChunk("XMP ", xmpPayload),
  );
  return Buffer.from(concatBytes(ascii("RIFF"), u32le(4 + body.byteLength), ascii("WEBP"), body));
}

/**
 * Valid minimal BMFF AVIF with `ftyp`, `meta` (`hdlr`, `pitm`, `iinf`, `iprp/ipco/ispe`, `iloc`),
 * and `mdat` containing an Exif Software item ("Midjourney").
 */
function buildSyntheticAvifWithExif(software: string): Buffer {
  const ftyp = bmffBox(
    "ftyp",
    ascii("avif"),
    u32be(0),
    ascii("avif"),
    ascii("mif1"),
    ascii("miaf"),
  );
  const hdlr = bmffBox(
    "hdlr",
    u32be(0),
    u32be(0),
    ascii("pict"),
    new Uint8Array(12),
    Uint8Array.of(0),
  );
  const pitm = bmffBox("pitm", u32be(0), u16be(1));

  // infe v2 items: item 1 = av01, item 2 = Exif
  const infeAv01 = bmffBox(
    "infe",
    Uint8Array.of(2, 0, 0, 0),
    u16be(1),
    u16be(0),
    ascii("av01"),
    Uint8Array.of(0),
  );
  const infeExif = bmffBox(
    "infe",
    Uint8Array.of(2, 0, 0, 0),
    u16be(2),
    u16be(0),
    ascii("Exif"),
    Uint8Array.of(0),
  );
  const iinf = bmffBox("iinf", u32be(0), u16be(2), infeAv01, infeExif);

  const ispe = bmffBox("ispe", u32be(0), u32be(64), u32be(64));
  const ipco = bmffBox("ipco", ispe);
  const iprp = bmffBox("iprp", ipco);

  // Build Exif item payload: 4-byte TIFF header offset (0) + TIFF bytes
  const softwareBytes = ascii(`${software}\0`);
  const tiff = new Uint8Array(8 + 2 + 12 + 4 + softwareBytes.byteLength);
  const view = new DataView(tiff.buffer);
  tiff.set(ascii("MM"), 0);
  view.setUint16(2, 42, false);
  view.setUint32(4, 8, false);
  view.setUint16(8, 1, false);
  view.setUint16(10, 0x0131, false);
  view.setUint16(12, 2, false);
  view.setUint32(14, softwareBytes.byteLength, false);
  view.setUint32(18, 26, false);
  view.setUint32(22, 0, false);
  tiff.set(softwareBytes, 26);

  const exifItemPayload = concatBytes(u32be(0), tiff);

  // Two-pass iloc so item 2 points to the exact file offset inside mdat
  const buildMeta = (exifOffset: number) => {
    const iloc = bmffBox(
      "iloc",
      Uint8Array.of(0, 0, 0, 0), // version 0, flags 0
      Uint8Array.of(0x44, 0x00), // offset_size=4, length_size=4, base_offset_size=0
      u16be(1), // 1 item (Exif item 2)
      u16be(2), // item_id=2
      u16be(0), // data_reference_index=0
      u16be(1), // extent_count=1
      u32be(exifOffset),
      u32be(exifItemPayload.byteLength),
    );
    return bmffBox("meta", u32be(0), hdlr, pitm, iinf, iprp, iloc);
  };

  const placeholderMeta = buildMeta(0);
  const mdatHeaderSize = 8;
  const exifFileOffset = ftyp.byteLength + placeholderMeta.byteLength + mdatHeaderSize;
  const meta = buildMeta(exifFileOffset);
  const mdat = bmffBox("mdat", exifItemPayload);

  return Buffer.from(concatBytes(ftyp, meta, mdat));
}

function enabledCapabilities() {
  return {
    schemaVersion: 1,
    generatedAt: "2026-09-18T00:00:00Z",
    documentationReviewedAt: "2026-09-14",
    checkers: [
      {
        id: "openai-provenance",
        kind: "remote",
        available: true,
        reasonCode: null,
        techniques: ["c2pa", "synthid"],
      },
    ],
    turnstile: { required: false, siteKey: null },
    consent: {
      policyVersion: REMOTE_CONSENT_POLICY_VERSION,
      providers: [...REMOTE_PROVIDERS],
    },
  };
}

function ndjsonBody(scanId: string, result: Record<string, unknown>): string {
  return (
    [
      { type: "started", version: 1, sequence: 1, scanId },
      { type: "check_result", version: 1, sequence: 2, scanId, result },
      { type: "complete", version: 1, sequence: 3, scanId },
    ]
      .map((event) => JSON.stringify(event))
      .join("\n") + "\n"
  );
}

async function setupMockedPage(
  page: Page,
  options: { testAnchors?: boolean; onCheck: (route: Route) => Promise<void> },
) {
  // Never permit accidental live network calls outside the local dev server.
  await page.route("**/*", (route) => {
    const url = route.request().url();
    if (
      url.startsWith("http://127.0.0.1:4173") ||
      url.startsWith("blob:") ||
      url.startsWith("data:")
    ) {
      return route.continue();
    }
    return route.abort();
  });

  if (options.testAnchors) {
    await page.addInitScript((anchors) => {
      (
        window as unknown as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: string }
      ).__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors;
    }, TEST_ANCHORS);
  }

  await page.route("**/api/capabilities", (route) =>
    route.fulfill({ json: enabledCapabilities() }),
  );
  await page.route("**/api/check", options.onCheck);
  await page.goto("/");
}

async function uploadAndWaitCompleted(
  page: Page,
  input: string | { name: string; mimeType: string; buffer: Buffer },
): Promise<void> {
  const article = page.locator("article[data-scan-id]");
  const before = (await article.count()) > 0 ? await article.getAttribute("data-scan-id") : null;
  await page.setInputFiles("#image-input", input);
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === before) return "waiting";
        return (await article.getAttribute("data-outcome").catch(() => null)) ?? "waiting";
      },
      { timeout: 60_000 },
    )
    .toBe("completed");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
}

async function consentAndSendOpenAI(page: Page): Promise<void> {
  const section = page.locator(".remote-check");
  await section.getByRole("checkbox", { name: "Allow OpenAI to check this image" }).check();
  await section.getByRole("button", { name: "Send to OpenAI and check" }).click();
}

test.describe("AI validation browser suite (mocked remote, zero live calls)", () => {
  test("AVIF images run local checks cleanly and never attempt unsupported remote OpenAI uploads", async ({
    page,
  }) => {
    let apiCheckCalls = 0;
    await setupMockedPage(page, {
      onCheck: async (route) => {
        apiCheckCalls += 1;
        await route.abort();
      },
    });

    const avifBuffer = buildSyntheticAvifWithExif("Midjourney");
    await uploadAndWaitCompleted(page, {
      name: "synthetic-sample.avif",
      mimeType: "image/avif",
      buffer: avifBuffer,
    });

    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".image-facts")).toContainText("AVIF image");
    await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
    await expect(page.locator(".coverage")).toContainText("File details: checked");

    const remoteSection = page.locator(".remote-check");
    await expect(remoteSection).toContainText(
      "OpenAI supports JPEG, PNG, and WebP only. Local checks still ran on this AVIF.",
    );
    await expect(
      remoteSection.getByRole("checkbox", { name: "Allow OpenAI to check this image" }),
    ).toHaveCount(0);
    await expect(
      remoteSection.getByRole("button", { name: "Send to OpenAI and check" }),
    ).toHaveCount(0);
    expect(apiCheckCalls).toBe(0);

    // Also verify in-memory synthetic WebP with IPTC XMP completes cleanly locally.
    const webpBuffer = buildSyntheticWebpWithXmp();
    await uploadAndWaitCompleted(page, {
      name: "synthetic-iptc.webp",
      mimeType: "image/webp",
      buffer: webpBuffer,
    });
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".image-facts")).toContainText("WebP image");
    await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
    await expect(page.locator(".coverage")).toContainText("File details: checked");
    await expect(
      remoteSection.getByRole("checkbox", { name: "Allow OpenAI to check this image" }),
    ).toBeVisible();
    expect(apiCheckCalls).toBe(0);
  });

  test("mocked OpenAI synthid: detected elevates stripped no-manifest.png to AI provenance found while preserving local negative C2PA row and caveat", async ({
    page,
  }) => {
    await setupMockedPage(page, {
      onCheck: async (route) => {
        const scanId = route.request().headers()["x-scan-id"] ?? "";
        await route.fulfill({
          contentType: "application/x-ndjson",
          body: ndjsonBody(scanId, {
            scanId,
            checkerId: "openai-provenance",
            location: "provider",
            status: "completed",
            findings: [
              {
                kind: "c2pa",
                technique: "c2pa",
                detection: "not_detected",
                validation: "not_present",
                scope: "unknown",
                aiRelated: false,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
              },
              {
                kind: "watermark",
                technique: "synthid",
                detection: "detected",
                validation: "not_applicable",
                scope: "generation",
                aiRelated: true,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI's SynthID watermark was detected.",
              },
            ],
            reasonCode: null,
            durationMs: 12,
            limitations: [
              "The provider only reports its own signals; it does not detect other providers' provenance or watermarks.",
            ],
          }),
        });
      },
    });

    await uploadAndWaitCompleted(page, join(FIXTURES, "no-manifest.png"));
    await expect(page.locator(".headline h3")).toHaveText("No background information found");

    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-check")).toContainText("Additional check complete.");
    await expect(page.locator(".headline h3")).toHaveText("AI provenance found");

    const findings = page.locator(".findings");
    await expect(findings).toContainText("On your device");
    await expect(findings).toContainText("Not found");
    await expect(findings).toContainText("OpenAI · External");
    await expect(findings).toContainText("OpenAI's SynthID watermark was detected.");

    const coverage = page.locator(".coverage");
    await expect(coverage).toContainText("Content Credentials: checked");
    await expect(coverage).toContainText("OpenAI: checked");
    await expect(page.locator(".caveat")).toContainText(
      "No detection does not prove an image is human-made.",
    );
  });

  test("mocked OpenAI not_detected does NOT downgrade locally trusted AI or capture C2PA credentials", async ({
    page,
  }) => {
    await setupMockedPage(page, {
      testAnchors: true,
      onCheck: async (route) => {
        const scanId = route.request().headers()["x-scan-id"] ?? "";
        await route.fulfill({
          contentType: "application/x-ndjson",
          body: ndjsonBody(scanId, {
            scanId,
            checkerId: "openai-provenance",
            location: "provider",
            status: "completed",
            findings: [
              {
                kind: "c2pa",
                technique: "c2pa",
                detection: "not_detected",
                validation: "not_present",
                scope: "unknown",
                aiRelated: false,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
              },
              {
                kind: "watermark",
                technique: "synthid",
                detection: "not_detected",
                validation: "not_applicable",
                scope: "unknown",
                aiRelated: false,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI did not detect its SynthID watermark.",
              },
            ],
            reasonCode: null,
            durationMs: 9,
            limitations: [],
          }),
        });
      },
    });

    await uploadAndWaitCompleted(page, join(FIXTURES, "ai-claim-test-root.png"));
    await expect(page.locator(".headline h3")).toHaveText("Made with AI");
    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-check")).toContainText("Additional check complete.");
    await expect(page.locator(".headline h3")).toHaveText("Made with AI");
    await expect(page.locator(".coverage")).toContainText("OpenAI: checked");

    await uploadAndWaitCompleted(page, join(FIXTURES, "capture-claim-test-root.png"));
    await expect(page.locator(".headline h3")).toHaveText("Image history found");
    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-check")).toContainText("Additional check complete.");
    await expect(page.locator(".headline h3")).toHaveText("Image history found");
    await expect(page.locator(".coverage")).toContainText("OpenAI: checked");
  });

  test("mocked OpenAI generation-scoped synthid: detected + locally trusted capture credential surfaces Conflicting information found", async ({
    page,
  }) => {
    await setupMockedPage(page, {
      testAnchors: true,
      onCheck: async (route) => {
        const scanId = route.request().headers()["x-scan-id"] ?? "";
        await route.fulfill({
          contentType: "application/x-ndjson",
          body: ndjsonBody(scanId, {
            scanId,
            checkerId: "openai-provenance",
            location: "provider",
            status: "completed",
            findings: [
              {
                kind: "c2pa",
                technique: "c2pa",
                detection: "not_detected",
                validation: "not_present",
                scope: "unknown",
                aiRelated: false,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI found no OpenAI-issued C2PA AI-generation credentials.",
              },
              {
                kind: "watermark",
                technique: "synthid",
                detection: "detected",
                validation: "not_applicable",
                scope: "generation",
                aiRelated: true,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI's SynthID watermark was detected.",
              },
            ],
            reasonCode: null,
            durationMs: 11,
            limitations: [],
          }),
        });
      },
    });

    await uploadAndWaitCompleted(page, join(FIXTURES, "capture-claim-test-root.png"));
    await expect(page.locator(".headline h3")).toHaveText("Image history found");

    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-check")).toContainText("Additional check complete.");
    await expect(page.locator(".headline h3")).toHaveText("Conflicting information found");
    await expect(page.locator(".verdict-pill")).toHaveText("Conflicting signals");
    await expect(page.locator(".findings")).toContainText(
      "OpenAI's SynthID watermark was detected.",
    );
  });

  test("mocked OpenAI 429, 500, and timeout errors preserve local AI metadata without fabricating negative detections", async ({
    page,
  }) => {
    let attempt = 0;
    await setupMockedPage(page, {
      onCheck: async (route) => {
        attempt += 1;
        const scanId = route.request().headers()["x-scan-id"] ?? "";
        if (attempt === 1) {
          await route.fulfill({
            status: 429,
            headers: { "retry-after": "60" },
            json: { error: "rate_limited", message: "Too many requests." },
          });
          return;
        }
        if (attempt === 2) {
          await route.fulfill({
            status: 500,
            json: { error: "provider_error", message: "Upstream failure." },
          });
          return;
        }
        await route.fulfill({
          contentType: "application/x-ndjson",
          body: ndjsonBody(scanId, {
            scanId,
            checkerId: "openai-provenance",
            location: "provider",
            status: "error",
            findings: [],
            reasonCode: "timeout",
            durationMs: 30_000,
            limitations: ["The provider did not respond within the deadline."],
          }),
        });
      },
    });

    await uploadAndWaitCompleted(page, join(FIXTURES, "metadata-ai-tool.png"));
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");

    // 1) HTTP 429 rate limited
    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-error")).toContainText(/too many requests/i);
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".coverage")).toContainText("OpenAI: failed");
    await expect(page.locator(".findings")).not.toContainText("OpenAI · External");

    // 2) HTTP 500 provider error via Try again
    await page.locator(".remote-error").getByRole("button", { name: "Try again" }).click();
    await expect(page.locator(".remote-error")).toBeVisible();
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".coverage")).toContainText("OpenAI: failed");
    await expect(page.locator(".findings")).not.toContainText("OpenAI · External");

    // 3) Adapter timeout streamed as check_result error
    await page.locator(".remote-error").getByRole("button", { name: "Try again" }).click();
    await expect(page.locator(".coverage")).toContainText(
      "OpenAI: failed (The provider took too long to respond.)",
    );
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".findings")).not.toContainText("OpenAI · External");
    expect(attempt).toBe(3);
  });

  test("downloaded JSON report includes remote findings and redacts filenames, URLs, prompts, and raw payloads", async ({
    page,
  }) => {
    await setupMockedPage(page, {
      onCheck: async (route) => {
        const scanId = route.request().headers()["x-scan-id"] ?? "";
        await route.fulfill({
          contentType: "application/x-ndjson",
          body: ndjsonBody(scanId, {
            scanId,
            checkerId: "openai-provenance",
            location: "provider",
            status: "completed",
            findings: [
              {
                kind: "watermark",
                technique: "synthid",
                detection: "detected",
                validation: "not_applicable",
                scope: "generation",
                aiRelated: true,
                issuer: null,
                model: null,
                generatedAt: null,
                fieldPath: null,
                summary: "OpenAI's SynthID watermark was detected.",
                rawProviderPayload: SECRET_RAW_PAYLOAD,
                sourceUrl: "https://internal.provider.invalid/raw-leak",
              },
            ],
            reasonCode: null,
            durationMs: 14,
            limitations: ["The provider only reports its own signals."],
          }),
        });
      },
    });

    const jpegBuffer = buildSyntheticJpeg("FLUX.1 Dev", SECRET_PROMPT);
    await uploadAndWaitCompleted(page, {
      name: SECRET_FILENAME,
      mimeType: "image/jpeg",
      buffer: jpegBuffer,
    });
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
    await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
    await expect(page.locator(".coverage")).toContainText("File details: checked");

    await consentAndSendOpenAI(page);
    await expect(page.locator(".remote-check")).toContainText("Additional check complete.");
    await expect(page.locator(".headline h3")).toHaveText("AI provenance found");

    await page.getByText("Report options", { exact: true }).click();
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download report" }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toBe("slop-check-report.json");

    const filePath = await download.path();
    expect(filePath).not.toBeNull();
    const rawJson = await readFile(filePath!, "utf8");
    const report = JSON.parse(rawJson) as {
      schemaVersion: number;
      headline: { kind: string; title: string };
      checks: { checkerId: string; status: string }[];
      findings: {
        kind: string;
        technique: string;
        detection: string;
        scope: string;
        fieldPath: string | null;
      }[];
      coverage: { completed: string[] };
      caveats: string[];
    };

    expect(report.schemaVersion).toBe(1);
    expect(report.headline.kind).toBe("ai-provenance");
    expect(report.headline.title).toBe("AI provenance found");
    expect(report.checks).toContainEqual(
      expect.objectContaining({ checkerId: "openai-provenance", status: "completed" }),
    );
    expect(report.coverage.completed).toContain("OpenAI");
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        kind: "watermark",
        technique: "synthid",
        detection: "detected",
        scope: "generation",
      }),
    );
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        kind: "metadata",
        fieldPath: "jpeg-exif:UserComment:ai-parameters",
      }),
    );
    expect(report.caveats.join(" ")).toMatch(/does not prove/i);

    // Redaction invariants: no filenames, URLs, prompts, or raw upstream payloads.
    expect(rawJson).not.toContain(SECRET_FILENAME);
    expect(rawJson).not.toContain("private-client-upload");
    expect(rawJson).not.toContain(SECRET_PROMPT);
    expect(rawJson).not.toContain(SECRET_RAW_PAYLOAD);
    expect(rawJson).not.toContain("https://");
    expect(rawJson).not.toContain("http://");
  });
});
