import { test, expect, type BrowserContext, type Page } from "@playwright/test";
import { join } from "node:path";
import { deflateSync } from "node:zlib";
import {
  buildStandardQuantTable,
  JPEG_ZIGZAG_TO_NATURAL,
} from "../../src/analysis/jpegFingerprint";
import {
  applyHomography,
  computeHomographyBetweenQuads,
  type PosterQuad,
} from "../../src/analysis/perspectiveRectify";
import { embedSdDwtDctWatermarkForTest } from "../../src/analysis/watermarks";

const BASE_URL = "http://127.0.0.1:4173";
const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");

function crc32(buf: Uint8Array): number {
  let c = ~0;
  for (const byte of buf) {
    c ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
    }
  }
  return ~c >>> 0;
}

function makePngChunk(type: string, data: Uint8Array): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.byteLength, 0);
  const typeBytes = Buffer.from(type, "ascii");
  const body = Buffer.concat([typeBytes, Buffer.from(data)]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

function encodeRgbaToPng(rgba: Uint8ClampedArray, width: number, height: number): Buffer {
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * (stride + 1);
    raw[rowStart] = 0; // PNG filter type 0 (None)
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowStart + 1);
  }
  const compressed = deflateSync(raw, { level: 1 });

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    makePngChunk("IHDR", ihdr),
    makePngChunk("IDAT", compressed),
    makePngChunk("IEND", new Uint8Array(0)),
  ]);
}

function makePhotographicGradientRgba(width: number, height: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  let state = 0x1234_5678;
  const nextJitter = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) / 0x1_0000_0000 - 0.5) * 6;
  };

  for (let y = 0; y < height; y += 1) {
    const ny = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x += 1) {
      const nx = x / Math.max(1, width - 1);
      const wave = Math.sin(nx * Math.PI * 3) * Math.cos(ny * Math.PI * 2) * 18;
      const jitter = nextJitter();
      const idx = (y * width + x) * 4;
      rgba[idx] = Math.max(30, Math.min(225, Math.round(72 + nx * 108 + wave + jitter)));
      rgba[idx + 1] = Math.max(30, Math.min(225, Math.round(88 + ny * 92 - wave * 0.4 + jitter)));
      rgba[idx + 2] = Math.max(
        30,
        Math.min(225, Math.round(138 - nx * 46 + ny * 38 + wave * 0.5 + jitter)),
      );
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

/** Builds a valid minimal 1x1 baseline JPEG with standard Annex-K Q=85 quantization table. */
function buildAnnexKJpegQ85(): Buffer {
  const natural = buildStandardQuantTable("luminance", 85, true);
  const zigzag = new Uint8Array(64);
  for (let k = 0; k < 64; k += 1) {
    zigzag[k] = natural[JPEG_ZIGZAG_TO_NATURAL[k]!]!;
  }
  const dqt = Buffer.concat([Buffer.from([0xff, 0xdb, 0x00, 0x43, 0x00]), Buffer.from(zigzag)]);
  const sof0 = Buffer.from([
    0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
  ]);
  const dhtDc = Buffer.from([
    0xff, 0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  ]);
  const dhtAc = Buffer.from([
    0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  ]);
  const sosAndData = Buffer.from([
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0x7f, 0xff, 0xd9,
  ]);

  return Buffer.concat([Buffer.from([0xff, 0xd8]), dqt, sof0, dhtDc, dhtAc, sosAndData]);
}

/** Builds a synthetic tilted CMYK-halftoned framed poster on a gallery wall (triggers both auto-recapture & quad detection). */
function buildTiltedHalftonePosterPng(): Buffer {
  const width = 640;
  const height = 540;
  const rgba = new Uint8ClampedArray(width * height * 4);

  const truePxQuad: PosterQuad = [
    { x: 0.14 * (width - 1), y: 0.11 * (height - 1) },
    { x: 0.85 * (width - 1), y: 0.16 * (height - 1) },
    { x: 0.89 * (width - 1), y: 0.87 * (height - 1) },
    { x: 0.1 * (width - 1), y: 0.82 * (height - 1) },
  ];
  const unitQuad: PosterQuad = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  const homography = computeHomographyBetweenQuads(truePxQuad, unitQuad);
  if (!homography) throw new Error("Failed to build poster test homography");

  const dotLattice = (x: number, y: number, angleDeg: number, freq: number): number => {
    const rad = (angleDeg * Math.PI) / 180;
    const u = x * Math.cos(rad) + y * Math.sin(rad);
    const v = -x * Math.sin(rad) + y * Math.cos(rad);
    return 0.5 * (Math.cos(2 * Math.PI * freq * u) + Math.cos(2 * Math.PI * freq * v));
  };

  let rng = 0x51a7_2026;
  const nextNoise = (): number => {
    rng = (rng + 0x6d2b79f5) >>> 0;
    let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) / 0x1_0000_0000 - 0.5) * 4;
  };

  const clampByte = (v: number): number => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));
  const freq = 0.21;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pt = applyHomography(homography.forward, x, y);
      const noise = nextNoise();
      const idx = (y * width + x) * 4;

      if (pt && pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1) {
        const lamp = 0.88 + 0.2 * (0.65 * pt.x + 0.35 * pt.y);
        let r: number;
        let g: number;
        let b: number;

        // Crisp unprinted paper border around colorful halftoned sunset-and-ridge artwork interior
        const isBorder = pt.x < 0.09 || pt.x > 0.91 || pt.y < 0.12 || pt.y > 0.88;
        if (isBorder) {
          r = 232;
          g = 228;
          b = 218;
          rgba[idx] = clampByte(Math.max(20, Math.min(244, r * lamp + noise * 0.4)));
          rgba[idx + 1] = clampByte(Math.max(20, Math.min(244, g * lamp + noise * 0.4)));
          rgba[idx + 2] = clampByte(Math.max(20, Math.min(244, b * lamp + noise * 0.4)));
          rgba[idx + 3] = 255;
        } else {
          const ax = (pt.x - 0.09) / 0.82;
          const ay = (pt.y - 0.12) / 0.76;
          const sunDist = Math.hypot(ax - 0.52, ay - 0.36);
          const ridgeY = 0.62 + 0.09 * Math.sin(ax * Math.PI * 2.4);
          if (ay > ridgeY) {
            r = 56 + 38 * ax;
            g = 72 + 28 * (1 - ay);
            b = 98 + 32 * (1 - ax);
          } else if (sunDist < 0.16) {
            r = 222;
            g = 152;
            b = 84;
          } else {
            r = 198 - 44 * ay + 24 * ax;
            g = 144 + 42 * (1 - ay);
            b = 118 + 68 * (1 - ay);
          }

          // Angled CMYK halftone rosette (15°, 75°, 45°) on matte paper tonal floor
          const cDot = dotLattice(x, y, 15, freq) * 18;
          const mDot = dotLattice(x, y, 75, freq) * 18;
          const kDot = dotLattice(x, y, 45, freq) * 15;

          rgba[idx] = clampByte(
            Math.max(20, Math.min(242, r * lamp - cDot + mDot * 0.35 + kDot + noise)),
          );
          rgba[idx + 1] = clampByte(
            Math.max(20, Math.min(242, g * lamp - mDot + cDot * 0.25 + kDot + noise)),
          );
          rgba[idx + 2] = clampByte(
            Math.max(20, Math.min(242, b * lamp + cDot * 0.3 + mDot * 0.3 + kDot + noise)),
          );
          rgba[idx + 3] = 255;
        }
      } else {
        // Darker warm-charcoal gallery wall so poster edges stand out cleanly
        const wall = 54 + 6 * Math.sin(x * 0.09) + 5 * Math.cos(y * 0.11) + noise;
        rgba[idx] = clampByte(wall + 4);
        rgba[idx + 1] = clampByte(wall);
        rgba[idx + 2] = clampByte(wall - 4);
        rgba[idx + 3] = 255;
      }
    }
  }

  return encodeRgbaToPng(rgba, width, height);
}

/** Builds a synthetic 9:19.5 Light-mode social-feed phone screenshot PNG (status bar + header + 4:5 photo + captions + nav bar). */
function buildPhoneScreenshotPng(): Buffer {
  const width = 450;
  const height = 974;
  const rgba = new Uint8ClampedArray(width * height * 4);
  rgba.fill(255);

  const fillRect = (
    x0: number,
    y0: number,
    w: number,
    h: number,
    r: number,
    g: number,
    b: number,
  ) => {
    for (let y = Math.max(0, Math.floor(y0)); y < Math.min(height, Math.ceil(y0 + h)); y += 1) {
      const row = y * width;
      for (let x = Math.max(0, Math.floor(x0)); x < Math.min(width, Math.ceil(x0 + w)); x += 1) {
        const p = (row + x) * 4;
        rgba[p] = r;
        rgba[p + 1] = g;
        rgba[p + 2] = b;
        rgba[p + 3] = 255;
      }
    }
  };

  const drawText = (xStart: number, yStart: number, xEnd: number, h: number) => {
    for (let x = Math.floor(xStart); x + 5 < xEnd; x += 12) {
      fillRect(x, yStart, 4, h, 28, 28, 30);
    }
  };

  // Top status bar + Instagram-style author header
  drawText(30, 18, 100, 8);
  drawText(334, 18, 418, 8);
  fillRect(16, 86, 32, 32, 214, 88, 120);
  drawText(58, 96, 230, 10);
  fillRect(0, 134, width, 1, 232, 232, 232);

  // Embedded 4:5 photographic region (y = 136..698)
  const photoY = 136;
  const photoH = 562;
  const photo = makePhotographicGradientRgba(width, photoH);
  rgba.set(photo, photoY * width * 4);

  // Action icons + captions + grey comment input pill + bottom nav + home indicator
  drawText(16, 714, 160, 14);
  drawText(16, 744, 380, 10);
  drawText(16, 768, 310, 10);
  fillRect(16, 810, width - 32, 34, 239, 239, 239);
  drawText(24, 906, width - 24, 14);
  fillRect(148, 954, 154, 5, 28, 28, 30);

  return encodeRgbaToPng(rgba, width, height);
}

async function setupLocalOnlyPage(page: Page, context: BrowserContext) {
  const consoleErrors: string[] = [];
  const externalRequests: string[] = [];
  const localRequests: string[] = [];

  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => {
    consoleErrors.push(error.message);
  });

  await context.route("**/*", (route) => {
    const url = route.request().url();
    if (url.startsWith("blob:") || url.startsWith("data:")) {
      return route.continue();
    }
    if (!url.startsWith(BASE_URL)) {
      externalRequests.push(url);
      return route.abort();
    }
    if (url.includes("/api/check")) {
      externalRequests.push(url);
      return route.abort();
    }
    localRequests.push(url);
    return route.continue();
  });

  await page.goto("/");
  return { consoleErrors, externalRequests, localRequests };
}

test.describe("4-layer AI detection integration", () => {
  test("renders SignalBreakdown, interactive ForensicLab modes & slider, and opt-in VisualModelPanel with zero external requests", async ({
    page,
    context,
  }) => {
    const { consoleErrors, externalRequests, localRequests } = await setupLocalOnlyPage(
      page,
      context,
    );

    await page.setInputFiles("#image-input", join(FIXTURES, "metadata-ai-tool.png"));
    const article = page.locator("article[data-scan-id]");
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });

    // 1. Default Simple view: clean 4-row checklist, trust ladder, and one-click AI prompt (zero external requests)
    await expect(article).toHaveAttribute("data-detail-mode", "simple");
    const breakdown = page.locator(".signal-breakdown");
    await expect(breakdown).toBeVisible();
    await expect(breakdown).toHaveAttribute("data-mode", "simple");
    await expect(breakdown.locator(".signal-simple-row")).toHaveCount(4);
    await expect(breakdown.locator(".signal-trust-ladder")).toBeVisible();
    await expect(page.locator(".sunny-ai-cta-btn")).toBeEnabled();

    // Switch to Technical view for 4-layer cards, ForensicLab heatmaps, and full VisualModelPanel
    await page.getByRole("button", { name: "Technical", exact: true }).click();
    await expect(article).toHaveAttribute("data-detail-mode", "technical");
    await expect(breakdown.locator(".signal-layer-card")).toHaveCount(4);
    await expect(
      breakdown.locator('.signal-layer-card[data-layer="metadata-container"]'),
    ).toHaveAttribute("data-status", "ai-clue");
    await expect(
      breakdown.locator('.signal-layer-card[data-layer="visual-model"]'),
    ).toHaveAttribute("data-status", "not-run");

    // 2. Interactive ForensicLab completes locally, auto-opens the flagged view, and switches all 4 view modes + split slider
    const lab = page.locator(".forensic-lab");
    await expect(lab).toHaveAttribute("data-phase", "ready", { timeout: 30_000 });
    await expect(lab).toHaveAttribute("data-mode", /^(ela|noise|fft)$/);
    await expect(lab.locator(".forensic-dynamic-cue")).toBeVisible();
    await expect(lab.locator(".forensic-stage-img").first()).toHaveJSProperty("complete", true);

    await lab
      .locator(".forensic-mode-bar")
      .getByRole("button", { name: /Compression/i })
      .click();
    await expect(lab).toHaveAttribute("data-mode", "ela");

    const slider = lab.locator(".forensic-range-input");
    await expect(slider).toBeVisible();
    await lab.getByRole("button", { name: "Map", exact: true }).click();
    await expect(slider).toHaveValue("0");
    await lab.getByRole("button", { name: "Original", exact: true }).last().click();
    await expect(slider).toHaveValue("100");
    await lab.getByRole("button", { name: "50 / 50", exact: true }).click();
    await expect(slider).toHaveValue("50");

    // Switch through Grain (Noise), Grid (2D FFT), and Original modes
    await lab.locator(".forensic-mode-bar").getByRole("button", { name: /Grain/i }).click();
    await expect(lab).toHaveAttribute("data-mode", "noise");
    await expect(lab.locator(".forensic-stage-img").first()).toBeVisible();

    await lab.locator(".forensic-mode-bar").getByRole("button", { name: /Grid/i }).click();
    await expect(lab).toHaveAttribute("data-mode", "fft");
    await expect(lab.locator(".forensic-stage-img").first()).toBeVisible();
    const fftToggle = lab.getByRole("checkbox", { name: /Overlay Original vs 2D FFT/i });
    await fftToggle.check();
    await expect(lab.locator(".forensic-range-input")).toBeVisible();

    await lab.locator(".forensic-mode-bar").getByRole("button", { name: "Original" }).click();
    await expect(lab).toHaveAttribute("data-mode", "original");
    await expect(lab.locator(".forensic-stage-img")).toBeVisible();

    // Pixel forensics layer card reflects completed metrics
    await expect(
      breakdown.locator('.signal-layer-card[data-layer="pixel-forensics"]'),
    ).not.toHaveAttribute("data-status", "not-run");

    // 3. Opt-in Visual AI Scan panel renders without loading model weights or worker before user clicks
    const visualPanel = page.locator("#visual-model-panel");
    await expect(visualPanel).toBeVisible();
    await expect(visualPanel).toContainText("Visual AI Scan");
    await expect(visualPanel.getByRole("button", { name: "Run Visual AI Scan" })).toBeEnabled();
    await expect(breakdown.getByRole("button", { name: "Run Visual AI Scan" })).toBeEnabled();

    expect(localRequests.some((url) => url.includes("visualModel.worker"))).toBe(false);
    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("detects an embedded Stable Diffusion DwtDct watermark locally in the browser worker with zero network calls", async ({
    page,
    context,
  }) => {
    const { consoleErrors, externalRequests } = await setupLocalOnlyPage(page, context);

    const width = 256;
    const height = 256;
    const base = makePhotographicGradientRgba(width, height);
    const watermarked = embedSdDwtDctWatermarkForTest(base, width, height, { payload: "SDV2" });
    const pngBuffer = encodeRgbaToPng(watermarked, width, height);

    await page.setInputFiles("#image-input", {
      name: "sd-dwtdct-watermarked.png",
      mimeType: "image/png",
      buffer: pngBuffer,
    });

    const article = page.locator("article[data-scan-id]");
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });

    // Headline elevates from no-signals -> ai-related ("Possible AI involvement"), never fake provider provenance
    await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");

    // 4-layer scorecard elevates to strong-ai-signals via Layer 1 open watermark without double-counting Layer 2
    const breakdown = page.locator(".signal-breakdown");
    await expect(breakdown).toHaveAttribute("data-tier", "strong-ai-signals");
    await page.getByRole("button", { name: "Technical", exact: true }).click();
    const layer1 = breakdown.locator('.signal-layer-card[data-layer="provenance-watermarks"]');
    const layer2 = breakdown.locator('.signal-layer-card[data-layer="metadata-container"]');
    await expect(layer1).toHaveAttribute("data-status", "ai-clue");
    await expect(layer1).toContainText("Open watermark found");
    await expect(layer2).toHaveAttribute("data-status", "clean");

    // Evidence card & coverage show local watermark detection
    await expect(page.locator(".findings")).toContainText("Open AI watermark");
    await expect(page.locator(".findings")).toContainText("On your device");
    await expect(page.locator(".findings")).toContainText("DwtDct");
    await expect(page.locator(".coverage")).toContainText("Open watermarks: checked");

    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("shows JPEG encoder fingerprint pill in ForensicLedger and keeps zero horizontal overflow at 320px", async ({
    page,
    context,
  }) => {
    const { consoleErrors, externalRequests } = await setupLocalOnlyPage(page, context);

    // 1. Verify plain-English JPEG fingerprint pill in ForensicLedger (with technical spec tooltip)
    await page.setInputFiles("#image-input", {
      name: "annex-k-q85.jpg",
      mimeType: "image/jpeg",
      buffer: buildAnnexKJpegQ85(),
    });
    const article = page.locator("article[data-scan-id]");
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
    await expect(page.locator(".sunny-clues")).toContainText("Saved as:");
    await expect(page.locator(".sunny-clues")).toContainText("Standard JPEG");
    await expect(page.locator(".sunny-clues")).toContainText("~Q85");
    await expect(page.locator(".sunny-clues .clue-pill").first()).toHaveAttribute(
      "title",
      /Standard Annex-K/,
    );

    // 2. Verify zero horizontal overflow at 320px in both light & dark modes (Simple + Technical views)
    for (const colorScheme of ["light", "dark"] as const) {
      await page.setViewportSize({ width: 320, height: 900 });
      await page.emulateMedia({ colorScheme });
      await page.setInputFiles("#image-input", join(FIXTURES, "metadata-ai-tool.png"));
      await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
      await expect(page.locator(".signal-breakdown")).toBeVisible();

      const simpleOverflow = await page.evaluate(() => ({
        viewport: window.innerWidth,
        docScroll: document.documentElement.scrollWidth,
        bodyScroll: document.body.scrollWidth,
      }));
      expect(simpleOverflow.docScroll).toBeLessThanOrEqual(simpleOverflow.viewport);
      expect(simpleOverflow.bodyScroll).toBeLessThanOrEqual(simpleOverflow.viewport);

      await page.getByRole("button", { name: "Technical", exact: true }).click();
      await expect(page.locator(".forensic-lab")).toHaveAttribute("data-phase", "ready", {
        timeout: 30_000,
      });
      await expect(page.locator("#visual-model-panel")).toBeVisible();

      const overflow = await page.evaluate(() => ({
        viewport: window.innerWidth,
        docScroll: document.documentElement.scrollWidth,
        bodyScroll: document.body.scrollWidth,
        breakdownOverflow:
          (document.querySelector(".signal-breakdown")?.scrollWidth ?? 0) >
          (document.querySelector(".signal-breakdown")?.clientWidth ?? 0),
        labOverflow:
          (document.querySelector(".forensic-lab")?.scrollWidth ?? 0) >
          (document.querySelector(".forensic-lab")?.clientWidth ?? 0),
        visualOverflow:
          (document.querySelector("#visual-model-panel")?.scrollWidth ?? 0) >
          (document.querySelector("#visual-model-panel")?.clientWidth ?? 0),
      }));

      expect(overflow.docScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.bodyScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.breakdownOverflow).toBe(false);
      expect(overflow.labOverflow).toBe(false);
      expect(overflow.visualOverflow).toBe(false);
    }

    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("opens PosterRectifyDrawer manually at 320px light/dark and auto-surfaces recapture banner on tilted CMYK halftone posters with zero external requests", async ({
    page,
    context,
  }) => {
    const { consoleErrors, externalRequests, localRequests } = await setupLocalOnlyPage(
      page,
      context,
    );

    const article = page.locator("article[data-scan-id]");

    // 1. Manual entry point ("Photo of a printed poster?") on a normal fixture + 320px light/dark zero overflow
    for (const colorScheme of ["light", "dark"] as const) {
      await page.setViewportSize({ width: 320, height: 900 });
      await page.emulateMedia({ colorScheme });
      await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
      await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });

      const manualPosterBtn = page.getByRole("button", { name: "Photo of a printed poster?" });
      await expect(manualPosterBtn).toBeVisible();
      await manualPosterBtn.click();

      const drawer = page.locator(".poster-drawer");
      await expect(drawer).toBeVisible();
      await expect(drawer).toContainText(
        "Drag the 4 corners onto the artwork itself — leave out poster borders and text.",
      );
      await expect(drawer.locator(".poster-handle")).toHaveCount(4);
      await expect(
        drawer.getByRole("checkbox", { name: /Remove printer halftone dots/i }),
      ).toBeVisible();
      await expect(drawer.locator(".poster-preview-canvas.is-ready")).toBeVisible({
        timeout: 15_000,
      });

      const overflow = await page.evaluate(() => ({
        viewport: window.innerWidth,
        docScroll: document.documentElement.scrollWidth,
        bodyScroll: document.body.scrollWidth,
        drawerOverflow:
          (document.querySelector(".poster-drawer")?.scrollWidth ?? 0) >
          (document.querySelector(".poster-drawer")?.clientWidth ?? 0),
      }));
      expect(overflow.docScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.bodyScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.drawerOverflow).toBe(false);
    }

    // 2. Upload a synthetic tilted CMYK-halftoned poster PNG -> drawer resets closed & auto recapture banner appears locally
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ colorScheme: "light" });
    const posterPng = buildTiltedHalftonePosterPng();
    await page.setInputFiles("#image-input", {
      name: "tilted-cmyk-poster.png",
      mimeType: "image/png",
      buffer: posterPng,
    });
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
    await expect(page.locator(".poster-drawer")).toHaveCount(0);

    const recaptureBanner = page.locator(".recapture-banner");
    await expect(recaptureBanner).toBeVisible({ timeout: 30_000 });
    await expect(recaptureBanner).toHaveAttribute("data-recapture-tier", "likely-print-recapture");
    await expect(recaptureBanner).toHaveAttribute("data-surface", "likely-print");
    await expect(recaptureBanner).toContainText(
      "Printing strips digital signatures and watermarks",
    );
    await expect(page.locator(".sunny-ai-cta-btn")).toHaveText("Auto-straighten & scan poster");

    const openFromBannerBtn = recaptureBanner.getByRole("button", {
      name: "Adjust corners",
    });
    await expect(openFromBannerBtn).toBeVisible();
    await openFromBannerBtn.click();

    const posterDrawer = page.locator(".poster-drawer");
    await expect(posterDrawer).toBeVisible();
    await expect(posterDrawer.locator(".poster-handle")).toHaveCount(4);
    await expect(
      posterDrawer.getByRole("button", { name: "Auto-detect", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
    await expect(
      posterDrawer.getByRole("button", { name: "Outer frame", exact: true }),
    ).toBeVisible();
    await expect(posterDrawer).toContainText(/Auto-trimmed \d+% border\/text/);
    await expect(
      posterDrawer.getByRole("checkbox", { name: /Remove printer halftone dots/i }),
    ).toBeChecked();
    await expect(posterDrawer.locator(".poster-preview-canvas.is-ready")).toBeVisible({
      timeout: 15_000,
    });

    // Zero external network requests and zero visual model worker fetches before clicking scan
    expect(localRequests.some((url) => url.includes("visualModel.worker"))).toBe(false);
    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test("auto-detects phone screenshots, opens ScreenshotCropDrawer cleanly at 320px light/dark, and keeps zero external requests", async ({
    page,
    context,
  }) => {
    const { consoleErrors, externalRequests, localRequests } = await setupLocalOnlyPage(
      page,
      context,
    );

    const article = page.locator("article[data-scan-id]");
    const screenshotPng = buildPhoneScreenshotPng();

    for (const colorScheme of ["light", "dark"] as const) {
      await page.setViewportSize({ width: 320, height: 900 });
      await page.emulateMedia({ colorScheme });
      await page.setInputFiles("#image-input", {
        name: "instagram-phone-screenshot.png",
        mimeType: "image/png",
        buffer: screenshotPng,
      });
      await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });

      // Auto-detected screenshot banner & auto-crop primary CTA
      const banner = page.locator(".screenshot-banner");
      await expect(banner).toBeVisible({ timeout: 30_000 });
      await expect(banner).toContainText("Phone screenshot detected");
      await expect(page.locator(".sunny-ai-cta-btn")).toHaveText("Auto-crop & scan with AI");

      // Open interactive ScreenshotCropDrawer from banner
      await banner.getByRole("button", { name: "Adjust crop" }).click();
      const drawer = page.locator(".screenshot-drawer");
      await expect(drawer).toBeVisible();
      await expect(drawer).toHaveAttribute("data-auto-detected", "true");
      await expect(drawer.getByRole("button", { name: "Auto-crop", exact: true })).toHaveAttribute(
        "aria-pressed",
        "true",
      );
      await expect(drawer.locator(".screenshot-handle")).toHaveCount(4);
      await expect(drawer.locator(".screenshot-preview-canvas.is-ready")).toBeVisible({
        timeout: 15_000,
      });

      // Zero horizontal overflow at 320px in both light & dark modes
      const overflow = await page.evaluate(() => ({
        viewport: window.innerWidth,
        docScroll: document.documentElement.scrollWidth,
        bodyScroll: document.body.scrollWidth,
        drawerOverflow:
          (document.querySelector(".screenshot-drawer")?.scrollWidth ?? 0) >
          (document.querySelector(".screenshot-drawer")?.clientWidth ?? 0),
      }));
      expect(overflow.docScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.bodyScroll).toBeLessThanOrEqual(overflow.viewport);
      expect(overflow.drawerOverflow).toBe(false);
    }

    // Manual entry point ("Crop screenshot?") works on a regular non-screenshot image
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ colorScheme: "light" });
    await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
    await expect(page.locator(".screenshot-banner")).toHaveCount(0);
    await expect(page.locator(".screenshot-drawer")).toHaveCount(0);

    const manualBtn = page.getByRole("button", { name: "Crop screenshot?" });
    await expect(manualBtn).toBeVisible();
    await manualBtn.click();
    await expect(page.locator(".screenshot-drawer")).toBeVisible();
    await expect(page.locator(".screenshot-drawer")).toHaveAttribute("data-auto-detected", "false");

    expect(localRequests.some((url) => url.includes("visualModel.worker"))).toBe(false);
    expect(externalRequests).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
});
