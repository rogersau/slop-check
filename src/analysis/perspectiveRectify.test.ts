import { describe, expect, it } from "vite-plus/test";
import {
  applyHomography,
  computeHomography,
  computeHomographyBetweenQuads,
  DEFAULT_MAX_RECTIFY_DIMENSION,
  descreenHalftone,
  detectPosterArtworkCrop,
  FULL_FRAME_QUAD,
  invertHomography,
  MAX_SAFE_DESCREEN_DIMENSION,
  orderQuadCorners,
  projectRectIntoQuad,
  rectifyPosterRegion,
  validatePosterQuad,
  type PosterQuad,
} from "./perspectiveRectify.ts";
import type { RasterBuffer } from "./pixelForensics.ts";
import { analyzePrintRecapture } from "./recaptureForensics.ts";

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

function makeRaster(
  width: number,
  height: number,
  fill: (x: number, y: number) => readonly [number, number, number, number],
): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a] = fill(x, y);
      const p = (y * width + x) * 4;
      data[p] = clampByte(r);
      data[p + 1] = clampByte(g);
      data[p + 2] = clampByte(b);
      data[p + 3] = clampByte(a);
    }
  }
  return { width, height, data };
}

function buffersEqual(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Synthesizes a clean geometric test poster with four distinct colored quadrants,
 * crisp white border frame, and a centered dark crosshair so alignment errors are obvious.
 */
function makeReferencePoster(width: number, height: number): RasterBuffer {
  return makeRaster(width, height, (x, y) => {
    const nx = x / (width - 1);
    const ny = y / (height - 1);
    // Crisp light border
    if (nx < 0.06 || nx > 0.94 || ny < 0.06 || ny > 0.94) {
      return [232, 230, 224, 255];
    }
    // Center crosshair
    if (Math.abs(nx - 0.5) < 0.025 || Math.abs(ny - 0.5) < 0.025) {
      return [28, 30, 34, 255];
    }
    // Distinct smooth quadrant colors
    if (nx < 0.5 && ny < 0.5) return [210 - nx * 40, 72 + ny * 40, 68, 255]; // warm red
    if (nx >= 0.5 && ny < 0.5) return [64, 168 + nx * 20, 96 + ny * 30, 255]; // green
    if (nx < 0.5 && ny >= 0.5) return [66 + nx * 20, 112, 206 - ny * 20, 255]; // blue
    return [218, 184 - nx * 20, 66 + ny * 20, 255]; // gold
  });
}

/**
 * Forward-warps `poster` into a larger `sceneW x sceneH` buffer at `targetQuadPx`
 * over a neutral textured wall background (simulating a tilted handheld camera shot).
 */
function warpPosterIntoScene(
  poster: RasterBuffer,
  sceneW: number,
  sceneH: number,
  targetQuadPx: PosterQuad,
): RasterBuffer {
  const posterQuad: PosterQuad = [
    { x: 0, y: 0 },
    { x: poster.width - 1, y: 0 },
    { x: poster.width - 1, y: poster.height - 1 },
    { x: 0, y: poster.height - 1 },
  ];
  // Mapping scene -> poster is `computeHomography(targetQuadPx, poster.width, poster.height)`
  const H = computeHomographyBetweenQuads(targetQuadPx, posterQuad);
  if (!H) throw new Error("Test setup failed: invalid target quad.");

  return makeRaster(sceneW, sceneH, (x, y) => {
    const pt = applyHomography(H.forward, x, y);
    if (pt && pt.x >= 0 && pt.x <= poster.width - 1 && pt.y >= 0 && pt.y <= poster.height - 1) {
      const x0 = Math.floor(pt.x);
      const y0 = Math.floor(pt.y);
      const x1 = Math.min(poster.width - 1, x0 + 1);
      const y1 = Math.min(poster.height - 1, y0 + 1);
      const fx = pt.x - x0;
      const fy = pt.y - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;
      const p00 = (y0 * poster.width + x0) * 4;
      const p10 = (y0 * poster.width + x1) * 4;
      const p01 = (y1 * poster.width + x0) * 4;
      const p11 = (y1 * poster.width + x1) * 4;
      const d = poster.data;
      return [
        d[p00]! * w00 + d[p10]! * w10 + d[p01]! * w01 + d[p11]! * w11,
        d[p00 + 1]! * w00 + d[p10 + 1]! * w10 + d[p01 + 1]! * w01 + d[p11 + 1]! * w11,
        d[p00 + 2]! * w00 + d[p10 + 2]! * w10 + d[p01 + 2]! * w01 + d[p11 + 2]! * w11,
        255,
      ];
    }
    // Neutral grey wall background
    const wall = 92 + ((x * 7 + y * 13) % 11);
    return [wall, wall - 2, wall - 5, 255];
  });
}

describe("computeHomography & quad validation", () => {
  it("recovers exact identity homography for aligned rectangle corners", () => {
    const quad: PosterQuad = [
      { x: 0, y: 0 },
      { x: 255, y: 0 },
      { x: 255, y: 191 },
      { x: 0, y: 191 },
    ];
    const res = computeHomography(quad, 256, 192);
    expect(res).not.toBeNull();
    expect(res!.minPivot).toBeGreaterThan(0.1);

    const expectedIdentity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (let i = 0; i < 9; i += 1) {
      expect(res!.forward[i]).toBeCloseTo(expectedIdentity[i]!, 8);
      expect(res!.inverse[i]).toBeCloseTo(expectedIdentity[i]!, 8);
    }
  });

  it("solves perspective keystone homography accurately at large coordinates and round-trips cleanly", () => {
    const srcQuad: PosterQuad = [
      { x: 640, y: 420 },
      { x: 3280, y: 690 },
      { x: 3520, y: 2680 },
      { x: 390, y: 2490 },
    ];
    const dstW = 1000;
    const dstH = 800;
    const res = computeHomography(srcQuad, dstW, dstH);
    expect(res).not.toBeNull();

    const dstCorners: PosterQuad = [
      { x: 0, y: 0 },
      { x: dstW - 1, y: 0 },
      { x: dstW - 1, y: dstH - 1 },
      { x: 0, y: dstH - 1 },
    ];

    for (let i = 0; i < 4; i += 1) {
      const mapped = applyHomography(res!.forward, srcQuad[i]!.x, srcQuad[i]!.y);
      expect(mapped).not.toBeNull();
      expect(Math.hypot(mapped!.x - dstCorners[i]!.x, mapped!.y - dstCorners[i]!.y)).toBeLessThan(
        1e-4,
      );

      const back = applyHomography(res!.inverse, dstCorners[i]!.x, dstCorners[i]!.y);
      expect(back).not.toBeNull();
      expect(Math.hypot(back!.x - srcQuad[i]!.x, back!.y - srcQuad[i]!.y)).toBeLessThan(1e-4);
    }

    // Round-trip interior point
    const midDst = applyHomography(res!.forward, 1950, 1540);
    expect(midDst).not.toBeNull();
    const midRoundTrip = applyHomography(res!.inverse, midDst!.x, midDst!.y);
    expect(midRoundTrip).not.toBeNull();
    expect(Math.hypot(midRoundTrip!.x - 1950, midRoundTrip!.y - 1540)).toBeLessThan(1e-4);

    // Explicit matrix inversion matches solver inverse
    const invCheck = invertHomography(res!.forward);
    expect(invCheck).not.toBeNull();
    for (let i = 0; i < 9; i += 1) {
      expect(invCheck![i]).toBeCloseTo(res!.inverse[i]!, 6);
    }
  });

  it("orders arbitrary scrambled 4 corners into canonical [TL, TR, BR, BL]", () => {
    const ordered = orderQuadCorners([
      { x: 220, y: 310 }, // BR
      { x: 40, y: 30 }, // TL
      { x: 25, y: 295 }, // BL
      { x: 245, y: 45 }, // TR
    ]);
    expect(ordered).toEqual([
      { x: 40, y: 30 },
      { x: 245, y: 45 },
      { x: 220, y: 310 },
      { x: 25, y: 295 },
    ]);
  });

  it("rejects collinear, coincident, self-intersecting, concave, reversed-winding, and non-finite quads", () => {
    const degenerateCases: Array<{ name: string; quad: PosterQuad }> = [
      {
        name: "collinear 3 vertices",
        quad: [
          { x: 10, y: 10 },
          { x: 50, y: 10 },
          { x: 90, y: 10 },
          { x: 10, y: 90 },
        ],
      },
      {
        name: "coincident vertices",
        quad: [
          { x: 20, y: 20 },
          { x: 20, y: 20 },
          { x: 100, y: 100 },
          { x: 20, y: 100 },
        ],
      },
      {
        name: "zero area collapsed line",
        quad: [
          { x: 0, y: 0 },
          { x: 100, y: 100 },
          { x: 200, y: 200 },
          { x: 50, y: 50 },
        ],
      },
      {
        name: "self-intersecting bowtie",
        quad: [
          { x: 10, y: 10 },
          { x: 100, y: 10 },
          { x: 10, y: 100 },
          { x: 100, y: 100 },
        ],
      },
      {
        name: "concave dart",
        quad: [
          { x: 10, y: 10 },
          { x: 120, y: 10 },
          { x: 45, y: 45 },
          { x: 10, y: 120 },
        ],
      },
      {
        name: "acute needle sliver (< 10 deg corner)",
        quad: [
          { x: 0, y: 0 },
          { x: 500, y: 2 },
          { x: 500, y: 10 },
          { x: 495, y: 10 },
        ],
      },
      {
        name: "NaN coordinate",
        quad: [
          { x: Number.NaN, y: 0 },
          { x: 100, y: 0 },
          { x: 100, y: 100 },
          { x: 0, y: 100 },
        ],
      },
    ];

    const dummyRaster = makeRaster(128, 128, () => [120, 120, 120, 255]);

    for (const tc of degenerateCases) {
      expect(validatePosterQuad(tc.quad).valid, tc.name).toBe(false);
      expect(computeHomography(tc.quad, 128, 128), tc.name).toBeNull();
      expect(() => rectifyPosterRegion(dummyRaster, tc.quad, { coordinateMode: "pixels" })).toThrow(
        RangeError,
      );
    }

    // Reversed (counter-clockwise) winding is rejected by computeHomography & rectifyPosterRegion
    const ccwQuad: PosterQuad = [
      { x: 10, y: 10 },
      { x: 10, y: 110 },
      { x: 110, y: 110 },
      { x: 110, y: 10 },
    ];
    expect(computeHomography(ccwQuad, 100, 100)).toBeNull();
    expect(() => rectifyPosterRegion(dummyRaster, ccwQuad, { coordinateMode: "pixels" })).toThrow(
      RangeError,
    );

    // Invalid destination dimensions rejected
    const validQuad: PosterQuad = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ];
    expect(computeHomography(validQuad, 1, 100)).toBeNull();
    expect(computeHomography(validQuad, 100, 0)).toBeNull();
    expect(computeHomography(validQuad, 100.5, 100)).toBeNull();
  });
});

describe("rectifyPosterRegion", () => {
  it("unwarps a known perspective-warped poster back to the aligned reference rectangle without mutating input", () => {
    const posterW = 180;
    const posterH = 220;
    const reference = makeReferencePoster(posterW, posterH);

    const sceneW = 360;
    const sceneH = 360;
    const warpedQuadPx: PosterQuad = [
      { x: 64, y: 42 },
      { x: 292, y: 66 },
      { x: 318, y: 306 },
      { x: 42, y: 288 },
    ];
    const warpedScene = warpPosterIntoScene(reference, sceneW, sceneH, warpedQuadPx);
    const beforeSnapshot = warpedScene.data.slice();

    for (const interpolation of ["bilinear", "bicubic"] as const) {
      const rectified = rectifyPosterRegion(warpedScene, warpedQuadPx, {
        outputWidth: posterW,
        outputHeight: posterH,
        coordinateMode: "pixels",
        interpolation,
      });

      expect(rectified.width).toBe(posterW);
      expect(rectified.height).toBe(posterH);
      expect(rectified.interpolation).toBe(interpolation);

      // Source buffer must stay 100% untouched
      expect(buffersEqual(warpedScene.data, beforeSnapshot)).toBe(true);

      // Measure interior alignment MAE (skipping 2 px outer sampling boundary)
      let absErrSum = 0;
      let sampleCount = 0;
      for (let y = 3; y < posterH - 3; y += 1) {
        for (let x = 3; x < posterW - 3; x += 1) {
          const p = (y * posterW + x) * 4;
          absErrSum +=
            Math.abs(rectified.data[p]! - reference.data[p]!) +
            Math.abs(rectified.data[p + 1]! - reference.data[p + 1]!) +
            Math.abs(rectified.data[p + 2]! - reference.data[p + 2]!);
          sampleCount += 3;
        }
      }
      const mae = absErrSum / sampleCount;
      expect(mae, `MAE for ${interpolation}`).toBeLessThan(6.0);

      // Verify all four colored quadrants landed in their exact canonical positions
      const sampleRgb = (nx: number, ny: number) => {
        const px = Math.round(nx * (posterW - 1));
        const py = Math.round(ny * (posterH - 1));
        const p = (py * posterW + px) * 4;
        return [rectified.data[p]!, rectified.data[p + 1]!, rectified.data[p + 2]!] as const;
      };
      const [tlR, tlG, tlB] = sampleRgb(0.25, 0.25); // warm red
      expect(tlR).toBeGreaterThan(tlG + 80);
      expect(tlR).toBeGreaterThan(tlB + 80);

      const [trR, trG, trB] = sampleRgb(0.75, 0.25); // green
      expect(trG).toBeGreaterThan(trR + 80);
      expect(trG).toBeGreaterThan(trB + 40);

      const [blR, blG, blB] = sampleRgb(0.25, 0.75); // blue
      expect(blB).toBeGreaterThan(blR + 80);
      expect(blB).toBeGreaterThan(blG + 50);

      const [brR, brG, brB] = sampleRgb(0.75, 0.75); // gold
      expect(brR).toBeGreaterThan(180);
      expect(brG).toBeGreaterThan(140);
      expect(brB).toBeLessThan(110);

      // Center dark crosshair aligned at (0.5, 0.5)
      const [cR, cG, cB] = sampleRgb(0.5, 0.5);
      expect((cR + cG + cB) / 3).toBeLessThan(55);
    }
  });

  it("supports normalized [0..1] full-frame quads as exact identity and enforces maxDimension cap", () => {
    const src = makeReferencePoster(160, 120);
    const identity = rectifyPosterRegion(src, FULL_FRAME_QUAD);
    expect(identity.width).toBe(160);
    expect(identity.height).toBe(120);
    expect(buffersEqual(identity.data, src.data)).toBe(true);

    const capped = rectifyPosterRegion(src, FULL_FRAME_QUAD, { maxDimension: 80 });
    expect(capped.width).toBe(80);
    expect(capped.height).toBe(60);

    // Explicit single-axis outputWidth above DEFAULT_MAX_RECTIFY_DIMENSION is honored up to MAX_SAFE_RECTIFY_DIMENSION
    const explicitWide = rectifyPosterRegion(src, FULL_FRAME_QUAD, { outputWidth: 1600 });
    expect(explicitWide.width).toBe(1600);
    expect(explicitWide.height).toBe(1200);

    // Oversized explicit dimensions are safely rejected
    expect(() =>
      rectifyPosterRegion(src, FULL_FRAME_QUAD, { outputWidth: 8000, outputHeight: 8000 }),
    ).toThrow(RangeError);
    expect(() => rectifyPosterRegion(src, FULL_FRAME_QUAD, { outputWidth: 8000 })).toThrow(
      RangeError,
    );
    expect(DEFAULT_MAX_RECTIFY_DIMENSION).toBe(1280);
  });

  it("applies exact fillColor for out-of-bounds samples when outOfBoundsMode is 'fill'", () => {
    const src = makeRaster(64, 64, () => [200, 150, 100, 255]);
    const paddedQuad: PosterQuad = [
      { x: -16, y: -16 },
      { x: 79, y: -16 },
      { x: 79, y: 79 },
      { x: -16, y: 79 },
    ];
    const fillColor = [12, 34, 56, 255] as const;
    const out = rectifyPosterRegion(src, paddedQuad, {
      outputWidth: 96,
      outputHeight: 96,
      coordinateMode: "pixels",
      outOfBoundsMode: "fill",
      fillColor,
    });

    // Outer corner (0, 0) maps to (-16, -16) -> exact fillColor
    expect([out.data[0], out.data[1], out.data[2], out.data[3]]).toEqual([...fillColor]);
    // Center (48, 48) maps inside the source -> source color
    const mid = (48 * 96 + 48) * 4;
    expect([out.data[mid], out.data[mid + 1], out.data[mid + 2]]).toEqual([200, 150, 100]);
  });
});

describe("descreenHalftone", () => {
  it("strongly attenuates angled CMYK halftone peaks while preserving artwork structure and leaving input untouched", () => {
    const w = 256;
    const h = 256;

    // Clean underlying poster artwork (smooth gradients + geometric circle & bar)
    const cleanArtwork = makeRaster(w, h, (x, y) => {
      const dx = x - w * 0.5;
      const dy = y - h * 0.5;
      const inCircle = dx * dx + dy * dy < 58 * 58;
      const inBar = y >= 188 && y <= 214 && x >= 40 && x <= 216;
      const grad = (x / w) * 35 + (y / h) * 25;
      if (inCircle) return [196, 118, 86, 255];
      if (inBar) return [54, 62, 74, 255];
      return [115 + grad, 132 + grad * 0.6, 152 - grad * 0.4, 255];
    });

    // Apply angled CMYK halftone dots (C=15 deg, M=75 deg, K=45 deg, f = 0.21 cycles/px)
    // plus a planar left-to-right room illumination ramp
    const f = 0.21;
    const dotWave = (x: number, y: number, deg: number): number => {
      const rad = (deg * Math.PI) / 180;
      const u = x * Math.cos(rad) + y * Math.sin(rad);
      const v = -x * Math.sin(rad) + y * Math.cos(rad);
      return 0.5 * (Math.cos(2 * Math.PI * f * u) + Math.cos(2 * Math.PI * f * v));
    };

    const screenedPoster = makeRaster(w, h, (x, y) => {
      const p = (y * w + x) * 4;
      const ramp = 0.86 + (0.28 * x) / (w - 1); // uneven room lighting across poster
      const cDot = dotWave(x, y, 15) * 18;
      const mDot = dotWave(x, y, 75) * 18;
      const kDot = dotWave(x, y, 45) * 16;
      return [
        cleanArtwork.data[p]! * ramp + mDot - cDot + kDot,
        cleanArtwork.data[p + 1]! * ramp - mDot + cDot * 0.4 + kDot,
        cleanArtwork.data[p + 2]! * ramp + cDot + mDot * 0.3 + kDot,
        255,
      ];
    });

    const originalSnapshot = screenedPoster.data.slice();
    const beforeRecapture = analyzePrintRecapture(screenedPoster);
    expect(beforeRecapture.metrics.halftone.rosetteScore).toBeGreaterThan(0.55);

    const descreened = descreenHalftone(screenedPoster, { method: "auto" });
    expect(descreened.width).toBe(w);
    expect(descreened.height).toBe(h);
    // Input buffer must remain completely untouched
    expect(buffersEqual(screenedPoster.data, originalSnapshot)).toBe(true);
    expect(descreened.appliedNotches).toBeGreaterThan(0);
    expect(descreened.peakAttenuationDb).toBeGreaterThan(8);
    expect(descreened.illuminationFlattened).toBe(true);

    // Halftone rosette score drops dramatically after de-screening
    const afterRecapture = analyzePrintRecapture(descreened);
    expect(afterRecapture.metrics.halftone.rosetteScore).toBeLessThan(
      beforeRecapture.metrics.halftone.rosetteScore * 0.45,
    );

    // Illumination gradient span should also be reduced
    expect(afterRecapture.metrics.tonalIllumination.planarGradientSpan).toBeLessThan(
      beforeRecapture.metrics.tonalIllumination.planarGradientSpan,
    );

    // Explicit lowpass mode also attenuates halftone peaks cleanly
    const lowpassed = descreenHalftone(screenedPoster, {
      method: "lowpass",
      lowpassSigma: 1.0,
      flattenIllumination: false,
    });
    expect(lowpassed.peakAttenuationDb).toBeGreaterThan(4);
    expect(lowpassed.illuminationFlattened).toBe(false);
    expect(buffersEqual(screenedPoster.data, originalSnapshot)).toBe(true);
  });

  it("leaves clean non-halftone images untouched by FFT notches when illumination flattening is off", () => {
    const clean = makeRaster(128, 128, (x, y) => {
      const base = 110 + (x / 128) * 20 + (y / 128) * 15;
      return [base, base + 5, base - 4, 255];
    });
    const out = descreenHalftone(clean, { method: "fft-notch", flattenIllumination: false });
    expect(out.appliedNotches).toBe(0);
    expect(out.peakAttenuationDb).toBe(0);
    expect(out.illuminationFlattened).toBe(false);
    expect(buffersEqual(out.data, clean.data)).toBe(true);
  });

  it("avoids notching pure JPEG 8x8 block artifacts", () => {
    const blocky = makeRaster(256, 256, (x, y) => {
      const bx = Math.floor(x / 8) * 8;
      const by = Math.floor(y / 8) * 8;
      const base = 70 + (bx / 256) * 90 + (by / 256) * 50;
      const edgeStep = x % 8 === 0 || y % 8 === 0 ? -9 : 0;
      return [base + edgeStep, base + edgeStep, base + edgeStep, 255];
    });
    const out = descreenHalftone(blocky, { method: "fft-notch", flattenIllumination: false });
    expect(out.appliedNotches).toBe(0);
  });

  it("enforces safe dimension/pixel limits so raw multi-megapixel photos cannot OOM workers", () => {
    const oversizedEdge: RasterBuffer = {
      width: MAX_SAFE_DESCREEN_DIMENSION + 1,
      height: 64,
      data: new Uint8ClampedArray((MAX_SAFE_DESCREEN_DIMENSION + 1) * 64 * 4),
    };
    expect(() => descreenHalftone(oversizedEdge)).toThrow(RangeError);
  });
});

describe("detectPosterArtworkCrop & projectRectIntoQuad", () => {
  it("strips outer paper borders and smooth-background typography banners without mutating input", () => {
    const w = 320;
    const h = 440;
    // Outer cream poster paper (8% sides) + top title header (y < 92) + bottom credits footer (y >= 348)
    // surrounding richly textured photographic/painted artwork in x=[26..294), y=[92..348)
    let rng = 0x9e37_79b9;
    const nextJitter = (): number => {
      rng = (rng + 0x6d2b79f5) >>> 0;
      let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return (((t ^ (t >>> 14)) >>> 0) / 0x1_0000_0000 - 0.5) * 48;
    };

    const poster = makeRaster(w, h, (x, y) => {
      const inArtX = x >= 26 && x < 294;
      const inArtY = y >= 92 && y < 348;
      if (inArtX && inArtY) {
        const j = nextJitter();
        const wave = Math.sin(x * 0.27) * Math.cos(y * 0.23) * 42;
        return [128 + wave + j, 96 - wave * 0.6 + j, 154 + wave * 0.4 - j, 255];
      }
      // Sparse crisp dark headline strokes inside top banner (y=36..58) & footer (y=376..392)
      const inTopText = y >= 36 && y <= 58 && x >= 52 && x <= 268 && x % 14 < 4;
      const inBotText = y >= 376 && y <= 392 && x >= 76 && x <= 244 && x % 12 < 3;
      if (inTopText || inBotText) {
        return [26, 26, 28, 255];
      }
      // Clean cream poster paper background
      return [244, 240, 232, 255];
    });

    const snapshot = poster.data.slice();
    const tiltedOuterQuad: PosterQuad = [
      { x: 0.14, y: 0.1 },
      { x: 0.84, y: 0.14 },
      { x: 0.88, y: 0.88 },
      { x: 0.1, y: 0.84 },
    ];

    const res = detectPosterArtworkCrop(poster, { sourceQuad: tiltedOuterQuad });
    expect(buffersEqual(poster.data, snapshot)).toBe(true);
    expect(res.detected).toBe(true);
    expect(res.removedAreaFraction).toBeGreaterThan(0.35);
    expect(res.trimmedSides.top).toBeGreaterThan(0.15);
    expect(res.trimmedSides.bottom).toBeGreaterThan(0.15);
    expect(res.trimmedSides.left).toBeGreaterThan(0.05);
    expect(res.trimmedSides.right).toBeGreaterThan(0.05);
    expect(res.cropRect.x).toBeGreaterThan(0.05);
    expect(res.cropRect.y).toBeGreaterThan(0.15);
    expect(res.cropRect.width).toBeLessThan(0.9);
    expect(res.cropRect.height).toBeLessThan(0.7);

    // Projected inner quad is a valid clockwise convex quad strictly inside the tilted outer quad
    expect(res.mappedQuad).toBeDefined();
    const check = validatePosterQuad(res.mappedQuad!);
    expect(check.valid).toBe(true);
    if (check.valid) {
      expect(check.orientation).toBe("cw");
    }
    expect(res.mappedQuad![0].x).toBeGreaterThan(tiltedOuterQuad[0].x);
    expect(res.mappedQuad![0].y).toBeGreaterThan(tiltedOuterQuad[0].y);
    expect(res.mappedQuad![2].x).toBeLessThan(tiltedOuterQuad[2].x);
    expect(res.mappedQuad![2].y).toBeLessThan(tiltedOuterQuad[2].y);
  });

  it("leaves full-bleed richly textured artwork untouched and handles tiny buffers safely", () => {
    let rng = 0x1234_abcd;
    const nextNoise = (): number => {
      rng = (rng + 0x6d2b79f5) >>> 0;
      let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return (((t ^ (t >>> 14)) >>> 0) / 0x1_0000_0000 - 0.5) * 60;
    };

    const fullBleed = makeRaster(256, 256, (x, y) => {
      const n = nextNoise();
      const pat = Math.sin(x * 0.29) * Math.cos(y * 0.31) * 45;
      return [120 + pat + n, 110 - pat * 0.5 + n, 130 + pat * 0.3 - n, 255];
    });
    const res = detectPosterArtworkCrop(fullBleed);
    expect(res.detected).toBe(false);
    expect(res.removedAreaFraction).toBe(0);
    expect(res.cropRect).toEqual({ x: 0, y: 0, width: 1, height: 1 });

    const tiny = makeRaster(48, 48, () => [240, 240, 240, 255]);
    const tinyRes = detectPosterArtworkCrop(tiny);
    expect(tinyRes.detected).toBe(false);
  });

  it("projects normalized sub-rectangles cleanly back through a perspective homography", () => {
    const outer: PosterQuad = [
      { x: 0.2, y: 0.1 },
      { x: 0.8, y: 0.1 },
      { x: 0.9, y: 0.9 },
      { x: 0.1, y: 0.9 },
    ];
    const mapped = projectRectIntoQuad(outer, { x: 0.1, y: 0.2, width: 0.8, height: 0.6 });
    expect(mapped).not.toBeNull();
    expect(mapped![0].y).toBeCloseTo(mapped![1].y, 3);
    expect(mapped![2].y).toBeCloseTo(mapped![3].y, 3);
    expect(mapped![0].y).toBeGreaterThan(0.1);
    expect(mapped![2].y).toBeLessThan(0.9);
    // Perspective foreshortening: bottom inner width is wider than top inner width
    const topW = mapped![1].x - mapped![0].x;
    const botW = mapped![2].x - mapped![3].x;
    expect(botW).toBeGreaterThan(topW);

    // Rejects degenerate sub-rects
    expect(projectRectIntoQuad(outer, { x: 0.4, y: 0.4, width: 0.02, height: 0.5 })).toBeNull();
  });
});
