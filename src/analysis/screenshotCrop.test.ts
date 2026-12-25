import { describe, expect, it } from "vite-plus/test";
import type { RasterBuffer } from "./pixelForensics";
import {
  cropRasterBuffer,
  detectPhoneScreenshotCrop,
  FULL_FRAME_CROP_RECT,
  resolvePixelCropRect,
  validateCropRect,
  type NormalizedCropRect,
} from "./screenshotCrop";

type Rgb = readonly [number, number, number];

function createCanvas(width: number, height: number, fill: Rgb): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const p = i * 4;
    data[p] = fill[0];
    data[p + 1] = fill[1];
    data[p + 2] = fill[2];
    data[p + 3] = 255;
  }
  return { width, height, data };
}

function fillRect(
  buf: RasterBuffer,
  x0: number,
  y0: number,
  w: number,
  h: number,
  color: Rgb,
): void {
  const rx0 = Math.max(0, Math.floor(x0));
  const ry0 = Math.max(0, Math.floor(y0));
  const rx1 = Math.min(buf.width, Math.ceil(x0 + w));
  const ry1 = Math.min(buf.height, Math.ceil(y0 + h));
  for (let y = ry0; y < ry1; y += 1) {
    const row = y * buf.width;
    for (let x = rx0; x < rx1; x += 1) {
      const p = (row + x) * 4;
      buf.data[p] = color[0];
      buf.data[p + 1] = color[1];
      buf.data[p + 2] = color[2];
      buf.data[p + 3] = 255;
    }
  }
}

/** Paints realistic textured photographic content into a rectangular region. */
function drawPhotoRegion(
  buf: RasterBuffer,
  x0: number,
  y0: number,
  w: number,
  h: number,
  options: { seed?: number; roundedRadius?: number; bgColor?: Rgb; grayscale?: boolean } = {},
): void {
  let state = options.seed ?? 0x2026_abcd;
  const nextRand = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 0x1_0000_0000;
  };
  const clampByte = (v: number): number => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));
  const rCorner = options.roundedRadius ?? 0;

  for (let dy = 0; dy < h; dy += 1) {
    const y = y0 + dy;
    if (y < 0 || y >= buf.height) continue;
    const ny = dy / Math.max(1, h - 1);
    for (let dx = 0; dx < w; dx += 1) {
      const x = x0 + dx;
      if (x < 0 || x >= buf.width) continue;

      // Optional rounded corners leaving UI background exposed at corners
      if (rCorner > 0) {
        const cx = dx < rCorner ? rCorner - dx : dx >= w - rCorner ? dx - (w - rCorner - 1) : 0;
        const cy = dy < rCorner ? rCorner - dy : dy >= h - rCorner ? dy - (h - rCorner - 1) : 0;
        if (cx > 0 && cy > 0 && cx * cx + cy * cy > rCorner * rCorner) {
          continue;
        }
      }

      const nx = dx / Math.max(1, w - 1);
      const grain = (nextRand() - 0.5) * 16;
      const hills = 0.55 + 0.1 * Math.sin(nx * Math.PI * 3.1) + 0.05 * Math.cos(nx * Math.PI * 7.4);
      const sun = Math.hypot(nx - 0.68, ny - 0.28);

      let r: number;
      let g: number;
      let b: number;
      if (ny > hills) {
        r = 46 + 44 * nx + 18 * Math.sin(dx * 0.17) + grain;
        g = 94 + 46 * (1 - ny) + 14 * Math.cos(dy * 0.13) + grain;
        b = 58 + 32 * (1 - nx) + grain;
      } else if (sun < 0.14) {
        r = 242 + grain * 0.4;
        g = 196 + grain * 0.5;
        b = 108 + grain * 0.5;
      } else {
        r = 84 + 92 * ny + 22 * Math.sin(nx * 5) + grain;
        g = 132 + 54 * (1 - ny) + grain;
        b = 188 + 42 * (1 - ny) - 20 * nx + grain;
      }

      if (options.grayscale) {
        const yVal = 0.299 * r + 0.587 * g + 0.114 * b;
        r = yVal;
        g = yVal;
        b = yVal;
      }

      const p = (y * buf.width + x) * 4;
      buf.data[p] = clampByte(r);
      buf.data[p + 1] = clampByte(g);
      buf.data[p + 2] = clampByte(b);
      buf.data[p + 3] = 255;
    }
  }
}

/** Draws crisp simulated mobile text/icon glyphs along a horizontal UI row. */
function drawUiTextLine(
  buf: RasterBuffer,
  xStart: number,
  yStart: number,
  xEnd: number,
  glyphHeight: number,
  ink: Rgb,
): void {
  let x = Math.floor(xStart);
  let word = 0;
  while (x + 5 < xEnd) {
    const wordLen = 14 + ((word * 13) % 24);
    for (let gx = x; gx < Math.min(xEnd, x + wordLen); gx += 5) {
      fillRect(buf, gx, yStart, 3, glyphHeight, ink);
    }
    x += wordLen + 8;
    word += 1;
  }
}

function drawStatusBar(buf: RasterBuffer, ink: Rgb): void {
  const y = Math.round(buf.height * 0.018);
  const h = Math.max(4, Math.round(buf.height * 0.011));
  // Left clock "9:41"
  drawUiTextLine(buf, buf.width * 0.07, y, buf.width * 0.22, h, ink);
  // Right signal / wifi / battery icons
  drawUiTextLine(buf, buf.width * 0.74, y, buf.width * 0.93, h, ink);
}

function drawHomeIndicator(buf: RasterBuffer, ink: Rgb): void {
  const w = Math.round(buf.width * 0.34);
  const x = Math.round((buf.width - w) / 2);
  const y = Math.round(buf.height * 0.978);
  fillRect(buf, x, y, w, Math.max(3, Math.round(buf.height * 0.005)), ink);
}

function computeIoU(a: NormalizedCropRect, b: NormalizedCropRect): number {
  const ix0 = Math.max(a.x, b.x);
  const iy0 = Math.max(a.y, b.y);
  const ix1 = Math.min(a.x + a.width, b.x + b.width);
  const iy1 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

/** Adds subtle deterministic JPEG-like noise (+/- 3 grey levels) to test re-encoded screenshots. */
function addMildCompressionJitter(buf: RasterBuffer, amplitude = 3): void {
  let s = 0x9988_7766;
  for (let i = 0; i < buf.data.length; i += 4) {
    s = (s + 0x6d2b79f5) >>> 0;
    const n = ((s >>> 24) / 255 - 0.5) * 2 * amplitude;
    buf.data[i] = Math.max(0, Math.min(255, Math.round(buf.data[i]! + n)));
    buf.data[i + 1] = Math.max(0, Math.min(255, Math.round(buf.data[i + 1]! + n)));
    buf.data[i + 2] = Math.max(0, Math.min(255, Math.round(buf.data[i + 2]! + n)));
  }
}

describe("screenshotCrop pure validation & slicing helpers", () => {
  it("validates crop rectangles and rejects out-of-bounds, degenerate, and non-finite inputs", () => {
    expect(validateCropRect(FULL_FRAME_CROP_RECT)).toEqual({ valid: true, area: 1 });
    expect(validateCropRect({ x: 0.1, y: 0.2, width: 0.8, height: 0.5 })).toEqual({
      valid: true,
      area: 0.4,
    });
    expect(validateCropRect({ x: -0.1, y: 0.2, width: 0.8, height: 0.5 }).valid).toBe(false);
    expect(validateCropRect({ x: 0.4, y: 0.2, width: 0.8, height: 0.5 }).valid).toBe(false);
    expect(validateCropRect({ x: 0.1, y: 0.2, width: 0.02, height: 0.5 }).valid).toBe(false);
    expect(validateCropRect({ x: Number.NaN, y: 0, width: 0.5, height: 0.5 }).valid).toBe(false);
  });

  it("slices exact sub-rectangles without mutating the source buffer", () => {
    const src = createCanvas(100, 200, [10, 20, 30]);
    fillRect(src, 20, 40, 60, 100, [200, 120, 40]);
    const snapshot = new Uint8ClampedArray(src.data);

    const rect: NormalizedCropRect = { x: 0.2, y: 0.2, width: 0.6, height: 0.5 };
    const px = resolvePixelCropRect(rect, 100, 200);
    expect(px).toEqual({ x: 20, y: 40, width: 60, height: 100 });

    const cropped = cropRasterBuffer(src, rect);
    expect(cropped.width).toBe(60);
    expect(cropped.height).toBe(100);
    expect(cropped.data[0]).toBe(200);
    expect(cropped.data[1]).toBe(120);
    expect(cropped.data[2]).toBe(40);
    expect(src.data).toEqual(snapshot);
  });
});

describe("detectPhoneScreenshotCrop positive screenshot layouts", () => {
  it("detects and tightly crops a Light-mode Instagram feed screenshot (off-center photo + header + captions)", () => {
    const W = 450;
    const H = 974; // 9:19.5 iPhone aspect
    const bg: Rgb = [255, 255, 255];
    const ink: Rgb = [28, 28, 30];
    const buf = createCanvas(W, H, bg);

    drawStatusBar(buf, ink);
    // Author row (avatar + username)
    fillRect(buf, 16, 86, 32, 32, [215, 92, 118]);
    drawUiTextLine(buf, 58, 96, 230, 10, ink);
    // Hairline divider
    fillRect(buf, 0, 134, W, 1, [232, 232, 232]);

    // 4:5 photo placed off-center in upper/middle region (136..698)
    const photoY = 136;
    const photoH = 562;
    drawPhotoRegion(buf, 0, photoY, W, photoH, { seed: 101 });

    // Action icons + likes + caption + comment input pill + bottom nav
    drawUiTextLine(buf, 16, 714, 150, 14, ink);
    drawUiTextLine(buf, 16, 744, 380, 10, ink);
    drawUiTextLine(buf, 16, 766, 310, 10, ink);
    fillRect(buf, 16, 810, W - 32, 34, [239, 239, 239]); // "Add a comment..." pill
    drawUiTextLine(buf, 24, 906, W - 24, 16, ink);
    drawHomeIndicator(buf, ink);

    const before = new Uint8ClampedArray(buf.data);
    const res = detectPhoneScreenshotCrop(buf, { sourceWidth: 1170, sourceHeight: 2532 });

    expect(buf.data.every((v, i) => v === before[i])).toBe(true);
    expect(res.detected).toBe(true);
    expect(res.layoutKind).toBe("social-feed");
    expect(res.chromeTheme).toBe("light");
    expect(res.confidence).toBeGreaterThanOrEqual(0.75);
    expect(res.cues.hasTopChrome).toBe(true);
    expect(res.cues.hasBottomChrome).toBe(true);
    expect(res.cues.hasUiTextOrIcons).toBe(true);

    const gt: NormalizedCropRect = { x: 0, y: photoY / H, width: 1, height: photoH / H };
    expect(computeIoU(res.cropRect, gt)).toBeGreaterThanOrEqual(0.95);
    expect(res.cropPx.width).toBeGreaterThanOrEqual(1120);
    expect(res.cropPx.height).toBeGreaterThanOrEqual(1400);
  });

  it("detects and trims Dark-mode X/Twitter screenshot including left avatar gutter, thread line, and rounded corners", () => {
    const W = 450;
    const H = 974;
    const bg: Rgb = [21, 32, 43]; // X Dim #15202B
    const ink: Rgb = [231, 233, 234];
    const buf = createCanvas(W, H, bg);

    drawStatusBar(buf, ink);
    // Tweet author + 3 lines of tweet text
    fillRect(buf, 16, 82, 40, 40, [82, 148, 226]);
    drawUiTextLine(buf, 68, 86, 260, 10, ink);
    drawUiTextLine(buf, 68, 114, 410, 10, ink);
    drawUiTextLine(buf, 68, 136, 390, 10, ink);
    drawUiTextLine(buf, 68, 158, 300, 10, ink);

    // Thin vertical thread connector line in left gutter
    fillRect(buf, 35, 130, 2, 540, [62, 78, 92]);

    // Indented rounded media card (x: 68..430, y: 186..520)
    const cardX = 68;
    const cardY = 186;
    const cardW = 362;
    const cardH = 334;
    drawPhotoRegion(buf, cardX, cardY, cardW, cardH, { seed: 202, roundedRadius: 10 });

    // Engagement row + replies below
    drawUiTextLine(buf, 68, 544, 410, 12, [136, 153, 166]);
    fillRect(buf, 0, 578, W, 1, [56, 68, 77]);
    drawUiTextLine(buf, 68, 608, 390, 10, ink);
    drawUiTextLine(buf, 68, 634, 340, 10, ink);
    drawUiTextLine(buf, 68, 710, 400, 10, ink);
    drawHomeIndicator(buf, ink);

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(true);
    expect(res.chromeTheme).toBe("dark");
    expect(res.cues.leftMarginFraction).toBeGreaterThanOrEqual(0.12);
    expect(res.cues.hasRoundedCardMargins).toBe(true);

    const gt: NormalizedCropRect = {
      x: cardX / W,
      y: cardY / H,
      width: cardW / W,
      height: cardH / H,
    };
    expect(computeIoU(res.cropRect, gt)).toBeGreaterThanOrEqual(0.88);
  });

  it("detects and crops a fullscreen black-letterboxed landscape photo on a 9:20 phone screen", () => {
    const W = 432;
    const H = 960;
    const bg: Rgb = [0, 0, 0];
    const buf = createCanvas(W, H, bg);

    // 16:9 landscape photo centered vertically
    const photoH = 244;
    const photoY = Math.round((H - photoH) / 2);
    drawPhotoRegion(buf, 0, photoY, W, photoH, { seed: 303 });

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(true);
    expect(res.layoutKind).toBe("letterbox");
    expect(res.chromeTheme).toBe("dark");
    expect(res.removedAreaFraction).toBeGreaterThan(0.7);

    const gt: NormalizedCropRect = { x: 0, y: photoY / H, width: 1, height: photoH / H };
    expect(computeIoU(res.cropRect, gt)).toBeGreaterThanOrEqual(0.95);
  });

  it("detects mixed-theme screenshot (black Android system bars + white Reddit feed) even with JPEG jitter", () => {
    const W = 450;
    const H = 980;
    const buf = createCanvas(W, H, [255, 255, 255]);

    // Black top Android status bar + dark bottom nav bar
    fillRect(buf, 0, 0, W, 44, [0, 0, 0]);
    drawStatusBar(buf, [240, 240, 240]);
    fillRect(buf, 0, H - 56, W, 56, [0, 0, 0]);
    drawUiTextLine(buf, 80, H - 36, W - 80, 12, [220, 220, 220]);

    // Reddit post header + title on white canvas
    drawUiTextLine(buf, 16, 66, 240, 10, [40, 40, 40]);
    drawUiTextLine(buf, 16, 92, 410, 12, [20, 20, 20]);
    drawUiTextLine(buf, 16, 114, 340, 12, [20, 20, 20]);

    // Embedded post image
    const photoY = 148;
    const photoH = 520;
    drawPhotoRegion(buf, 10, photoY, W - 20, photoH, { seed: 404 });

    // Upvote bar + comment text on white canvas
    drawUiTextLine(buf, 16, 686, 360, 12, [90, 90, 90]);
    drawUiTextLine(buf, 16, 724, 410, 10, [30, 30, 30]);
    drawUiTextLine(buf, 16, 750, 370, 10, [30, 30, 30]);

    addMildCompressionJitter(buf, 3);

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(true);
    expect(res.chromeTheme).toBe("mixed");

    const gt: NormalizedCropRect = {
      x: 10 / W,
      y: photoY / H,
      width: (W - 20) / W,
      height: photoH / H,
    };
    expect(computeIoU(res.cropRect, gt)).toBeGreaterThanOrEqual(0.92);
  });

  it("handles monochrome/grayscale embedded photos inside a mobile screenshot", () => {
    const W = 450;
    const H = 974;
    const buf = createCanvas(W, H, [18, 18, 18]);
    drawStatusBar(buf, [235, 235, 235]);
    drawUiTextLine(buf, 18, 88, 280, 10, [230, 230, 230]);

    const photoY = 150;
    const photoH = 520;
    drawPhotoRegion(buf, 0, photoY, W, photoH, { seed: 505, grayscale: true });

    drawUiTextLine(buf, 18, 700, 360, 10, [220, 220, 220]);
    drawUiTextLine(buf, 18, 730, 310, 10, [200, 200, 200]);
    drawHomeIndicator(buf, [235, 235, 235]);

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(true);
    const gt: NormalizedCropRect = { x: 0, y: photoY / H, width: 1, height: photoH / H };
    expect(computeIoU(res.cropRect, gt)).toBeGreaterThanOrEqual(0.94);
  });
});

describe("detectPhoneScreenshotCrop strict anti-false-positive guards", () => {
  it("never triggers on a full-bleed vertical 9:19.5 photograph", () => {
    const W = 450;
    const H = 974;
    const buf = createCanvas(W, H, [0, 0, 0]);
    drawPhotoRegion(buf, 0, 0, W, H, { seed: 606 });

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(false);
  });

  it("never triggers when real camera EXIF is present", () => {
    const W = 450;
    const H = 974;
    const buf = createCanvas(W, H, [0, 0, 0]);
    drawPhotoRegion(buf, 0, 300, W, 320, { seed: 707 });

    const res = detectPhoneScreenshotCrop(buf, { hasCameraExif: true });
    expect(res.detected).toBe(false);
    expect(res.reason).toBe("camera-exif-present");
  });

  it("never triggers when physical print recapture is strongly detected", () => {
    const W = 450;
    const H = 974;
    const buf = createCanvas(W, H, [245, 245, 245]);
    drawPhotoRegion(buf, 0, 200, W, 500, { seed: 708 });

    const res = detectPhoneScreenshotCrop(buf, { recaptureLikelyPrint: true });
    expect(res.detected).toBe(false);
    expect(res.reason).toBe("print-recapture-detected");
  });

  it("never triggers on a portrait product/person silhouette against a clean white studio backdrop", () => {
    const W = 450;
    const H = 900;
    const buf = createCanvas(W, H, [252, 252, 252]);

    // Tapered organic subject (head + shoulders + torso) centered on pure white studio backdrop
    for (let y = 180; y < 740; y += 1) {
      const t = (y - 180) / 560;
      // Narrow head at top, wider shoulders in middle, narrower waist at bottom
      const halfW = t < 0.2 ? 32 + t * 140 : t < 0.5 ? 118 : 118 - (t - 0.5) * 150;
      const cx = W / 2;
      for (let x = Math.round(cx - halfW); x <= Math.round(cx + halfW); x += 1) {
        const p = (y * W + x) * 4;
        buf.data[p] = 175 + ((x + y) % 19);
        buf.data[p + 1] = 122 + ((x * 3 + y) % 15);
        buf.data[p + 2] = 98 + ((x + y * 2) % 17);
        buf.data[p + 3] = 255;
      }
    }

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(false);
  });

  it("never triggers on a vertical night photograph with dark sky at top and lit street below", () => {
    const W = 450;
    const H = 900;
    const buf = createCanvas(W, H, [8, 10, 14]);
    // Smooth dark night sky gradient in top 35% + illuminated city/street scene below
    for (let y = 0; y < 320; y += 1) {
      const g = Math.round(6 + (y / 320) * 14);
      fillRect(buf, 0, y, W, 1, [g, g + 2, g + 6]);
    }
    drawPhotoRegion(buf, 0, 320, W, H - 320, { seed: 808 });

    const res = detectPhoneScreenshotCrop(buf);
    expect(res.detected).toBe(false);
  });

  it("never triggers on standard landscape (16:9), square (1:1), or 5:7 portrait archival plates", () => {
    const land = createCanvas(640, 360, [0, 0, 0]);
    drawPhotoRegion(land, 120, 0, 400, 360, { seed: 909 });
    expect(detectPhoneScreenshotCrop(land).detected).toBe(false);

    const sq = createCanvas(512, 512, [255, 255, 255]);
    drawPhotoRegion(sq, 0, 90, 512, 330, { seed: 910 });
    expect(detectPhoneScreenshotCrop(sq).detected).toBe(false);

    // 5:7 portrait archival scan (aspect ~1.39) with matte paper margins + bottom label
    const plate = createCanvas(450, 625, [242, 238, 230]);
    drawPhotoRegion(plate, 45, 70, 360, 430, { seed: 911 });
    drawUiTextLine(plate, 90, 540, 360, 10, [48, 46, 44]);
    expect(detectPhoneScreenshotCrop(plate).detected).toBe(false);
  });
});
