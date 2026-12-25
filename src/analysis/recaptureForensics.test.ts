import { describe, expect, it } from "vite-plus/test";
import {
  applyHomography,
  computeHomographyBetweenQuads,
  FULL_FRAME_QUAD,
  rectifyPosterRegion,
  type PosterQuad,
} from "./perspectiveRectify.ts";
import type { RasterBuffer } from "./pixelForensics.ts";
import {
  analyzePrintRecapture,
  detectPosterQuad,
  type PrintRecaptureReport,
} from "./recaptureForensics.ts";

/** Deterministic PRNG (Mulberry32) so tests are 100% reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeGaussianRng(seed: number): () => number {
  const rand = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    const u1 = Math.max(1e-9, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    spare = mag * Math.sin(2 * Math.PI * u2);
    return mag * Math.cos(2 * Math.PI * u2);
  };
}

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

function dotLattice(x: number, y: number, angleDeg: number, freq: number): number {
  const rad = (angleDeg * Math.PI) / 180;
  const u = x * Math.cos(rad) + y * Math.sin(rad);
  const v = -x * Math.sin(rad) + y * Math.cos(rad);
  return 0.5 * (Math.cos(2 * Math.PI * freq * u) + Math.cos(2 * Math.PI * freq * v));
}

function assertReportFinite(report: PrintRecaptureReport): void {
  const m = report.metrics;
  const nums = [
    m.width,
    m.height,
    m.patchSize,
    m.activePatches,
    m.halftone.rosetteScore,
    m.halftone.lumaPeakRatio,
    m.halftone.chromaPeakRatio,
    m.halftone.maxDistinctAngles,
    m.halftone.patchesWithRosette,
    m.halftone.chromaLumaAngleOffsetDeg,
    m.halftone.frequencyConsistency,
    m.halftone.jpegAxialSuppressionRatio,
    m.moire.score,
    m.moire.chromaBeatPeakRatio,
    m.moire.chromaToLumaRipple,
    m.moire.chromaExcessPeakRatio,
    m.tonalIllumination.score,
    m.tonalIllumination.blackFloorP02,
    m.tonalIllumination.highlightCeilingP98,
    m.tonalIllumination.dynamicRange,
    m.tonalIllumination.clippedBlackFraction,
    m.tonalIllumination.clippedWhiteFraction,
    m.tonalIllumination.planarGradientSpan,
    m.tonalIllumination.planarFitR2,
    m.screenVsPrint.screenScore,
    m.screenVsPrint.printScore,
    m.screenVsPrint.axialGridPeakRatio,
    m.screenVsPrint.blueSubpixelRatio,
    m.durationMs,
    ...report.indicators.map((ind) => ind.score),
  ];
  for (const n of nums) {
    expect(Number.isFinite(n)).toBe(true);
  }
  expect(report.indicators).toHaveLength(4);
  expect(report.limitations.length).toBeGreaterThanOrEqual(2);
}

/** Synthesizes a realistic natural-like scene (smooth lighting + organic shapes + Gaussian camera noise). */
function makeNaturalPhoto(width: number, height: number, seed: number): RasterBuffer {
  const gauss = makeGaussianRng(seed);
  return makeRaster(width, height, (x, y) => {
    const nx = x / width;
    const ny = y / height;
    // Soft rolling hill horizon + sky + gentle sunlight gradient
    const horizon = 0.52 + 0.08 * Math.sin(nx * 4.2 + 0.5) + 0.03 * Math.cos(nx * 9.1);
    const n = gauss() * 3.5;
    if (ny < horizon) {
      // Sky with deep highlights
      const r = 115 + ny * 95 + nx * 35 + n;
      const g = 152 + ny * 72 + nx * 25 + n;
      const b = 212 + ny * 38 + n;
      return [r, g, b, 255];
    }
    // Shaded foliage foreground with deep shadows
    const shade = (ny - horizon) * 140;
    const r = Math.max(0, 62 - shade * 0.45 + 22 * Math.sin(nx * 7 + ny * 5) + n);
    const g = Math.max(0, 96 - shade * 0.55 + 28 * Math.cos(nx * 6 - ny * 4) + n);
    const b = Math.max(0, 44 - shade * 0.4 + n);
    return [r, g, b, 255];
  });
}

describe("analyzePrintRecapture — print & moire detection", () => {
  it("detects a synthetic CMYK halftone-screened poster photo across native multi-patches without mutating input", () => {
    const w = 512;
    const h = 512;
    const gauss = makeGaussianRng(707);
    const freq = 0.21; // ~4.8 px dot pitch at native camera resolution

    const posterPhoto = makeRaster(w, h, (x, y) => {
      const nx = x / (w - 1);
      const ny = y / (h - 1);

      // Underlying poster artwork compressed to matte ink-on-paper range [20..236]
      const dx = nx - 0.5;
      const dy = ny - 0.5;
      const blob = Math.exp(-(dx * dx + dy * dy) * 7);
      let r = 34 + 150 * blob + 42 * nx;
      let g = 48 + 90 * (1 - blob) + 38 * ny;
      let b = 62 + 115 * (1 - nx * 0.6) - 25 * dy;

      // Subtle room lighting ramp across flat poster surface
      const lamp = 0.88 + 0.22 * (0.65 * nx + 0.35 * ny);
      r *= lamp;
      g *= lamp;
      b *= lamp;

      // CMYK angled halftone rosette: C=15 deg, M=75 deg, Y=0 deg (weak), K=45 deg
      const cDot = dotLattice(x, y, 15, freq) * 17;
      const mDot = dotLattice(x, y, 75, freq) * 17;
      const kDot = dotLattice(x, y, 45, freq) * 15;
      const sensorNoise = gauss() * 2.5;

      // Subtractive ink modulation mapped into RGB
      const outR = Math.max(18, Math.min(242, r - cDot + mDot * 0.35 + kDot + sensorNoise));
      const outG = Math.max(18, Math.min(242, g - mDot + cDot * 0.25 + kDot + sensorNoise));
      const outB = Math.max(18, Math.min(242, b + cDot * 0.3 + mDot * 0.3 + kDot + sensorNoise));
      return [outR, outG, outB, 255];
    });

    const snapshot = posterPhoto.data.slice();
    const report = analyzePrintRecapture(posterPhoto);
    assertReportFinite(report);
    expect(buffersEqual(posterPhoto.data, snapshot)).toBe(true);

    // Uses native 256x256 multi-patches (center + 4 quadrants) on 512x512 image
    expect(report.metrics.patchSize).toBe(256);
    expect(report.metrics.patches).toHaveLength(5);
    expect(report.metrics.activePatches).toBe(5);

    expect(report.likelihoodTier).toBe("likely-print-recapture");
    expect(report.surfaceClassification).toBe("likely-print");
    expect(report.metrics.halftone.maxDistinctAngles).toBeGreaterThanOrEqual(3);
    expect(report.metrics.halftone.patchesWithRosette).toBeGreaterThanOrEqual(4);
    expect(report.metrics.halftone.rosetteScore).toBeGreaterThan(0.6);
    expect(report.metrics.tonalIllumination.blackFloorP02).toBeGreaterThanOrEqual(12);
    expect(report.metrics.tonalIllumination.highlightCeilingP98).toBeLessThanOrEqual(246);

    const halftoneInd = report.indicators.find((i) => i.id === "halftone-rosette");
    expect(halftoneInd?.status).toBe("elevated");
    expect(report.screenVsPrintNote.toLowerCase()).toContain("printed");
  });

  it("supports pre-extracted native patches for large-image worker pipelines", () => {
    const freq = 0.19;
    const makeHalftonePatch = (seed: number) => {
      const gauss = makeGaussianRng(seed);
      return makeRaster(256, 256, (x, y) => {
        const cDot = dotLattice(x, y, 15, freq) * 18;
        const mDot = dotLattice(x, y, 75, freq) * 18;
        const kDot = dotLattice(x, y, 45, freq) * 14;
        const n = gauss() * 2;
        return [120 - cDot + kDot + n, 125 - mDot + kDot + n, 130 + cDot * 0.4 + kDot + n, 255];
      });
    };

    const overviewBuffer = makeRaster(128, 128, (x, y) => {
      const lum = 28 + (x / 128) * 140 + (y / 128) * 45;
      return [lum, lum, lum, 255];
    });

    const report = analyzePrintRecapture(overviewBuffer, {
      nativePatches: [
        { name: "center", buffer: makeHalftonePatch(1) },
        { name: "top-left", buffer: makeHalftonePatch(2) },
        { name: "bottom-right", buffer: makeHalftonePatch(3) },
      ],
    });

    assertReportFinite(report);
    expect(report.metrics.patchSize).toBe(256);
    expect(report.metrics.activePatches).toBe(3);
    expect(report.likelihoodTier).toBe("likely-print-recapture");
    expect(report.limitations.some((l) => l.includes("128×128"))).toBe(false);
  });

  it("samples tonal floor and planar illumination inside options.regionQuad when poster sits off-center on a dark wall", () => {
    const w = 400;
    const h = 320;
    const gauss = makeGaussianRng(755);
    // Poster sits on the right half (x >= 0.52) with lifted matte blacks (~24) & warm lighting ramp;
    // left half is pitch-black unlit wall (0, 0, 0)
    const offCenterScene = makeRaster(w, h, (x, y) => {
      const nx = x / (w - 1);
      const ny = y / (h - 1);
      if (nx >= 0.52 && nx <= 0.96 && ny >= 0.1 && ny <= 0.9) {
        const px = (nx - 0.52) / 0.44;
        const py = (ny - 0.1) / 0.8;
        const shadow = px < 0.25 ? 24 : 182;
        const lum = shadow + 26 * px + 14 * py + gauss() * 2;
        return [lum, lum, lum, 255];
      }
      return [0, 0, 0, 255];
    });

    const withoutQuad = analyzePrintRecapture(offCenterScene);
    expect(withoutQuad.metrics.tonalIllumination.blackFloorP02).toBeLessThanOrEqual(4);
    expect(withoutQuad.metrics.tonalIllumination.clippedBlackFraction).toBeGreaterThan(0.4);

    const posterRegion: PosterQuad = [
      { x: 0.52, y: 0.1 },
      { x: 0.96, y: 0.1 },
      { x: 0.96, y: 0.9 },
      { x: 0.52, y: 0.9 },
    ];
    const withQuad = analyzePrintRecapture(offCenterScene, { regionQuad: posterRegion });
    assertReportFinite(withQuad);
    expect(withQuad.metrics.tonalIllumination.blackFloorP02).toBeGreaterThanOrEqual(18);
    expect(withQuad.metrics.tonalIllumination.clippedBlackFraction).toBeLessThan(0.02);
    expect(withQuad.metrics.tonalIllumination.score).toBeGreaterThan(0.5);
  });

  it("detects localized chroma moire beats relative to luma", () => {
    const w = 256;
    const h = 256;
    const gauss = makeGaussianRng(808);
    // Pure color moire wave (opposing R/B oscillation keeping luma nearly constant)
    const moirePhoto = makeRaster(w, h, (x, y) => {
      const base = 128 + (x / w) * 45 + (y / h) * 30 + gauss() * 2;
      const beat1 = Math.cos(2 * Math.PI * (0.09 * x + 0.05 * y)) * 18;
      const beat2 = Math.cos(2 * Math.PI * (-0.06 * x + 0.11 * y)) * 16;
      // Modulate Cb/Cr strongly while keeping Y mostly steady
      const dr = beat1 + beat2 * 0.6;
      const db = -beat1 * 0.7 + beat2;
      const dg = -(0.299 * dr + 0.114 * db) / 0.587;
      return [base + dr, base + dg, base + db, 255];
    });

    const report = analyzePrintRecapture(moirePhoto);
    assertReportFinite(report);
    const moireInd = report.indicators.find((i) => i.id === "chroma-moire");
    expect(moireInd?.status).toBe("elevated");
    expect(report.metrics.moire.score).toBeGreaterThan(0.5);
    expect(report.metrics.moire.chromaBeatPeakRatio).toBeGreaterThan(5.5);
    expect(report.likelihoodTier).not.toBe("none");
  });

  it("distinguishes an axis-aligned RGB LCD/OLED screen pixel grid from CMYK offset print", () => {
    const w = 384;
    const h = 384;
    const gauss = makeGaussianRng(909);
    // Period = 5 px (0.20 cycles/px -> NOT a JPEG 8x8 harmonic!), strictly horizontal/vertical RGB subpixel stripes
    const screenPhoto = makeRaster(w, h, (x, y) => {
      const nx = x / w;
      const ny = y / h;
      // High emissive contrast (true dark blacks to bright highlights)
      const base = nx < 0.08 ? 2 : nx > 0.9 ? 252 : 30 + nx * 195 + ny * 25;
      const horizMask = Math.cos((2 * Math.PI * y) / 5);
      // RGB vertical subpixel stripes shifted by 1/3 period, strongest in blue/red channels
      const rSub = Math.cos((2 * Math.PI * x) / 5) * 18;
      const gSub = Math.cos((2 * Math.PI * (x - 1.67)) / 5) * 10;
      const bSub = Math.cos((2 * Math.PI * (x - 3.33)) / 5) * 24;
      const n = gauss() * 1.5;
      return [
        base + rSub + horizMask * 14 + n,
        base + gSub + horizMask * 12 + n,
        base + bSub + horizMask * 18 + n,
        255,
      ];
    });

    const report = analyzePrintRecapture(screenPhoto);
    assertReportFinite(report);
    expect(report.metrics.screenVsPrint.screenScore).toBeGreaterThan(0.5);
    expect(report.surfaceClassification).toBe("likely-screen");
    expect(report.likelihoodTier).toBe("possible-print-or-screen");
    const screenInd = report.indicators.find((i) => i.id === "screen-grid");
    expect(screenInd?.status).toBe("elevated");
    expect(report.screenVsPrintNote.toLowerCase()).toContain("screen");
  });

  it("keeps a tilted 15-degree RGB LCD monitor in 'possible-print-or-screen' rather than overclaiming 'likely-print-recapture'", () => {
    const w = 384;
    const h = 384;
    const gauss = makeGaussianRng(910);
    const rad = (15 * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const f = 0.21;

    // Rotated 2-axis orthogonal RGB subpixel screen with emissive dynamic range (true black to bright white)
    const tiltedScreen = makeRaster(w, h, (x, y) => {
      const nx = x / w;
      const base = nx < 0.08 ? 2 : nx > 0.9 ? 253 : 24 + nx * 215;
      const u = x * c + y * s;
      const v = -x * s + y * c;
      const rowMask = Math.cos(2 * Math.PI * f * v) * 14;
      const rSub = Math.cos(2 * Math.PI * f * u) * 16;
      const gSub = Math.cos(2 * Math.PI * f * (u - 1.5)) * 10;
      const bSub = Math.cos(2 * Math.PI * f * (u - 3.0)) * 22;
      const n = gauss() * 1.5;
      return [base + rSub + rowMask + n, base + gSub + rowMask + n, base + bSub + rowMask + n, 255];
    });

    const report = analyzePrintRecapture(tiltedScreen);
    assertReportFinite(report);
    expect(report.likelihoodTier).toBe("possible-print-or-screen");
    expect(report.surfaceClassification).toBe("ambiguous-print-or-screen");
  });

  it("caps 2-axis zero-offset surfaces (tilted woven oil canvas & matte anti-glare equal-RGB LCD) below 'likely-print-recapture'", () => {
    const w = 384;
    const h = 384;
    const gauss = makeGaussianRng(911);

    // Repro A: painted oil canvas tilted 12 deg under matte gallery lighting (2-axis weave, offsetDeg = 0)
    const canvasPainting = makeRaster(w, h, (x, y) => {
      const nx = x / w;
      const ny = y / h;
      const shadow = nx < 0.28 ? 26 : 165;
      const ramp = 24 * nx + 16 * ny;
      const weave = dotLattice(x, y, 12, 0.2) * 18;
      const n = gauss() * 2;
      return [
        shadow + ramp + weave * 1.15 + n,
        shadow + ramp * 0.9 + weave * 0.75 + n,
        shadow + ramp * 0.85 - weave * 0.35 + n,
        255,
      ];
    });
    const canvasReport = analyzePrintRecapture(canvasPainting);
    assertReportFinite(canvasReport);
    expect(canvasReport.likelihoodTier).not.toBe("likely-print-recapture");
    expect(canvasReport.surfaceClassification).not.toBe("likely-print");

    // Repro B: tilted 15 deg matte anti-glare LCD with equal-amplitude RGB subpixels + mild backlight ramp
    const rad = (15 * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const f = 0.21;
    const matteLcd = makeRaster(w, h, (x, y) => {
      const nx = x / w;
      const ny = y / h;
      const base = (nx < 0.25 ? 24 : 185) + 22 * nx + 14 * ny;
      const u = x * c + y * s;
      const v = -x * s + y * c;
      const rowMask = Math.cos(2 * Math.PI * f * v) * 14;
      const rSub = Math.cos(2 * Math.PI * f * u) * 16;
      const gSub = Math.cos(2 * Math.PI * f * (u - 1.5)) * 16;
      const bSub = Math.cos(2 * Math.PI * f * (u - 3.0)) * 16;
      const n = gauss() * 1.5;
      return [base + rSub + rowMask + n, base + gSub + rowMask + n, base + bSub + rowMask + n, 255];
    });
    const lcdReport = analyzePrintRecapture(matteLcd);
    assertReportFinite(lcdReport);
    expect(lcdReport.likelihoodTier).toBe("possible-print-or-screen");
    expect(lcdReport.surfaceClassification).toBe("ambiguous-print-or-screen");
  });
});

describe("analyzePrintRecapture — false-positive guards", () => {
  it("stays clean ('none') on a direct natural camera photograph", () => {
    const natural = makeNaturalPhoto(512, 512, 1001);
    const report = analyzePrintRecapture(natural);
    assertReportFinite(report);
    expect(report.likelihoodTier).toBe("none");
    expect(report.surfaceClassification).toBe("none");
    expect(report.metrics.halftone.rosetteScore).toBeLessThan(0.15);
    expect(report.metrics.moire.score).toBeLessThan(0.25);
  });

  it("never triggers recapture solely from lifted blacks and a smooth lighting gradient (film/hazy photo)", () => {
    const gauss = makeGaussianRng(1002);
    const hazyPhoto = makeRaster(384, 384, (x, y) => {
      const nx = x / 384;
      const ny = y / 384;
      // Matte lifted-black film look [24..228] with a dark shadow patch + gentle ~35-level sunlight ramp
      const shadow = nx < 0.3 ? 24 : 180;
      const lum = shadow + 28 * nx + 18 * ny + gauss() * 3.5;
      return [lum + 4, lum, lum - 6, 255];
    });

    const report = analyzePrintRecapture(hazyPhoto);
    assertReportFinite(report);
    expect(report.metrics.tonalIllumination.score).toBeGreaterThan(0.5);
    expect(report.likelihoodTier).toBe("none");
  });

  it("rejects 1D diagonal striped textures (striped shirt / blinds) as non-halftone", () => {
    const gauss = makeGaussianRng(1003);
    const angleRad = (28 * Math.PI) / 180;
    const stripedScene = makeRaster(384, 384, (x, y) => {
      const u = x * Math.cos(angleRad) + y * Math.sin(angleRad);
      // Strong 1D periodic stripes + 2nd harmonic along the SAME orientation
      const stripe = Math.cos(2 * Math.PI * 0.17 * u) * 28 + Math.cos(2 * Math.PI * 0.34 * u) * 10;
      const base = 120 + (y / 384) * 35 + gauss() * 2;
      return [base + stripe, base + stripe * 0.9, base + stripe * 0.85, 255];
    });

    const report = analyzePrintRecapture(stripedScene);
    assertReportFinite(report);
    expect(report.metrics.halftone.maxDistinctAngles).toBeLessThanOrEqual(1);
    expect(report.metrics.halftone.rosetteScore).toBe(0);
    expect(report.likelihoodTier).toBe("none");
  });

  it("rejects 1D diagonal colored striped shirts (e.g. red/cyan stripes) without false chroma moire", () => {
    const gauss = makeGaussianRng(1008);
    const angleRad = (32 * Math.PI) / 180;
    const coloredStripedShirt = makeRaster(384, 384, (x, y) => {
      const u = x * Math.cos(angleRad) + y * Math.sin(angleRad);
      const stripe = Math.cos(2 * Math.PI * 0.19 * u);
      const base = 128 + (x / 384) * 28 + gauss() * 2;
      // Vivid red/cyan 1D stripes carrying both luma and chroma periodicity along one angle
      return [base + stripe * 42, base - stripe * 28, base - stripe * 32, 255];
    });

    const report = analyzePrintRecapture(coloredStripedShirt);
    assertReportFinite(report);
    expect(report.metrics.halftone.maxDistinctAngles).toBeLessThanOrEqual(1);
    expect(report.metrics.halftone.rosetteScore).toBe(0);
    expect(report.metrics.moire.score).toBeLessThan(0.2);
    expect(report.likelihoodTier).toBe("none");
  });

  it("suppresses sharp 1D edge ridges (high-contrast geometric text/bars) without false halftone spikes", () => {
    const gauss = makeGaussianRng(1004);
    const sharpEdges = makeRaster(384, 384, (x, y) => {
      // Sharp diagonal & straight step edges without periodic dot screen
      const diag = x + y > 384 ? 225 : 22;
      const bar = x > 140 && x < 240 && y > 100 && y < 290 ? 185 : diag;
      const n = gauss() * 1.5;
      return [bar + n, bar + n, bar + n, 255];
    });

    const report = analyzePrintRecapture(sharpEdges);
    assertReportFinite(report);
    expect(report.metrics.halftone.rosetteScore).toBe(0);
    expect(report.likelihoodTier).toBe("none");
  });

  it("excludes heavy JPEG 8x8 DCT block grid artifacts from halftone rosette detection", () => {
    const natural = makeNaturalPhoto(512, 512, 1005);
    // Simulate severe 8x8 JPEG block quantization (piecewise-constant / stepped 8x8 blocks)
    const blocky = makeRaster(512, 512, (x, y) => {
      const bx = Math.floor(x / 8) * 8;
      const by = Math.floor(y / 8) * 8;
      const p = (by * 512 + bx) * 4;
      // Add subtle block-boundary quantization discontinuity (classic low-quality JPEG)
      const edgeStep = x % 8 === 0 || y % 8 === 0 ? -7 : 0;
      return [
        Math.round(natural.data[p]! / 18) * 18 + edgeStep,
        Math.round(natural.data[p + 1]! / 18) * 18 + edgeStep,
        Math.round(natural.data[p + 2]! / 18) * 18 + edgeStep,
        255,
      ];
    });

    const report = analyzePrintRecapture(blocky);
    assertReportFinite(report);
    expect(report.metrics.halftone.jpegAxialSuppressionRatio).toBeGreaterThan(5.0);
    expect(report.metrics.halftone.rosetteScore).toBeLessThan(0.2);
    expect(report.likelihoodTier).toBe("none");
  });

  it("caps a localized single-patch 2-axis monochrome woven grid below 'likely-print-recapture'", () => {
    const natural = makeNaturalPhoto(512, 512, 1006);
    const localizedFabric = makeRaster(512, 512, (x, y) => {
      const p = (y * 512 + x) * 4;
      const r = natural.data[p]!;
      const g = natural.data[p + 1]!;
      const b = natural.data[p + 2]!;
      // Only a small shirt patch in top-left quadrant has angled monochrome weave
      if (x >= 30 && x < 210 && y >= 30 && y < 210) {
        const weave = dotLattice(x, y, 22, 0.2) * 16;
        return [r + weave, g + weave, b + weave, 255];
      }
      return [r, g, b, 255];
    });

    const report = analyzePrintRecapture(localizedFabric);
    assertReportFinite(report);
    expect(report.likelihoodTier).not.toBe("likely-print-recapture");
  });

  it("handles tiny, uniform, and invalid buffers gracefully without throwing or emitting NaN", () => {
    const tiny = makeRaster(16, 16, () => [128, 128, 128, 255]);
    const tinyReport = analyzePrintRecapture(tiny);
    assertReportFinite(tinyReport);
    expect(tinyReport.likelihoodTier).toBe("none");

    const flat = makeRaster(256, 256, () => [100, 110, 120, 255]);
    const flatReport = analyzePrintRecapture(flat);
    assertReportFinite(flatReport);
    expect(flatReport.metrics.activePatches).toBe(0);
    expect(flatReport.likelihoodTier).toBe("none");

    const broken: RasterBuffer = { width: 0, height: 0, data: new Uint8ClampedArray(0) };
    const brokenReport = analyzePrintRecapture(broken);
    assertReportFinite(brokenReport);
    expect(brokenReport.likelihoodTier).toBe("none");
  });
});

describe("detectPosterQuad", () => {
  it("automatically locates a tilted framed poster on a textured wall and chains cleanly into rectifyPosterRegion", () => {
    const sceneW = 420;
    const sceneH = 360;
    const trueNormQuad: PosterQuad = [
      { x: 0.19, y: 0.14 },
      { x: 0.81, y: 0.19 },
      { x: 0.85, y: 0.85 },
      { x: 0.14, y: 0.8 },
    ];
    const truePxQuad: PosterQuad = [
      { x: trueNormQuad[0].x * (sceneW - 1), y: trueNormQuad[0].y * (sceneH - 1) },
      { x: trueNormQuad[1].x * (sceneW - 1), y: trueNormQuad[1].y * (sceneH - 1) },
      { x: trueNormQuad[2].x * (sceneW - 1), y: trueNormQuad[2].y * (sceneH - 1) },
      { x: trueNormQuad[3].x * (sceneW - 1), y: trueNormQuad[3].y * (sceneH - 1) },
    ];

    const posterQuad: PosterQuad = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ];
    const H = computeHomographyBetweenQuads(truePxQuad, posterQuad);
    if (!H) throw new Error("Failed to construct test homography.");

    const gauss = makeGaussianRng(1101);
    const scene = makeRaster(sceneW, sceneH, (x, y) => {
      const pt = applyHomography(H.forward, x, y);
      const noise = gauss() * 2.5;
      if (pt && pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1) {
        // Bright poster with colorful interior art and crisp paper border
        if (pt.x < 0.07 || pt.x > 0.93 || pt.y < 0.07 || pt.y > 0.93) {
          return [238 + noise, 236 + noise, 230 + noise, 255];
        }
        const cx = pt.x - 0.5;
        const cy = pt.y - 0.5;
        if (cx * cx + cy * cy < 0.07) {
          return [205 + noise, 82 + noise, 74 + noise, 255];
        }
        return [212 + pt.x * 20 + noise, 196 + pt.y * 20 + noise, 170 + noise, 255];
      }
      // Darker textured brick/plaster wall background
      const wall = 58 + 8 * Math.sin(x * 0.13) + 6 * Math.cos(y * 0.17) + noise;
      return [wall, wall - 3, wall - 6, 255];
    });

    const detection = detectPosterQuad(scene);
    expect(detection.detected).toBe(true);
    expect(detection.confidence).toBeGreaterThanOrEqual(0.6);
    expect(detection.areaFraction).toBeGreaterThan(0.35);
    expect(detection.areaFraction).toBeLessThan(0.65);
    expect(detection.fallbackReason).toBeNull();

    // Every detected corner should land within 3.5% of the true normalized corner
    for (let i = 0; i < 4; i += 1) {
      const err = Math.hypot(
        detection.quad[i]!.x - trueNormQuad[i]!.x,
        detection.quad[i]!.y - trueNormQuad[i]!.y,
      );
      expect(err, `corner ${i} normalized error`).toBeLessThan(0.035);
    }

    // Chaining detected quad directly into rectifyPosterRegion recovers the centered red artwork
    const flattened = rectifyPosterRegion(scene, detection.quad, {
      outputWidth: 160,
      outputHeight: 160,
    });
    const centerIdx = (80 * 160 + 80) * 4;
    expect(flattened.data[centerIdx]!).toBeGreaterThan(170); // warm red center circle
    expect(flattened.data[centerIdx + 1]!).toBeLessThan(120);
  });

  it("detects a dark poster on a bright gallery wall (inverted contrast) and falls back cleanly when poster fills full frame", () => {
    const w = 360;
    const h = 360;
    const gauss = makeGaussianRng(1105);
    // Dark charcoal poster framed on a bright white gallery wall
    const darkPosterScene = makeRaster(w, h, (x, y) => {
      const inside = x >= 68 && x <= 292 && y >= 54 && y <= 306;
      const n = gauss() * 2;
      if (inside) {
        return [36 + ((x - 68) / 224) * 24 + n, 40 + n, 52 + n, 255];
      }
      return [238 + n, 236 + n, 232 + n, 255];
    });

    const darkDet = detectPosterQuad(darkPosterScene);
    expect(darkDet.detected).toBe(true);
    expect(darkDet.confidence).toBeGreaterThanOrEqual(0.65);
    expect(darkDet.quad[0].x).toBeCloseTo(68 / (w - 1), 1);
    expect(darkDet.quad[0].y).toBeCloseTo(54 / (h - 1), 1);

    // Poster filling 97% of the frame should cleanly fall back to FULL_FRAME_QUAD
    const fullFramePoster = makeRaster(300, 300, (x, y) => {
      const margin = x < 4 || x > 295 || y < 4 || y > 295;
      return margin ? [30, 30, 30, 255] : [220, 210, 195, 255];
    });
    const fullDet = detectPosterQuad(fullFramePoster);
    expect(fullDet.detected).toBe(false);
    expect(fullDet.quad).toEqual(FULL_FRAME_QUAD);
  });

  it("rejects repeating brick and floor-tile grids whose straight lines continue past corners", () => {
    const w = 360;
    const h = 300;
    const gauss = makeGaussianRng(1109);

    // Full-frame architectural tile grid with crisp grout lines running edge-to-edge
    const tileGrid = makeRaster(w, h, (x, y) => {
      const grout = x % 60 < 3 || y % 60 < 3;
      const tileTone =
        ((Math.floor(x / 60) + Math.floor(y / 60)) % 2 === 0 ? 186 : 158) + gauss() * 3;
      if (grout) return [52 + gauss() * 2, 50 + gauss() * 2, 48 + gauss() * 2, 255];
      return [tileTone, tileTone - 4, tileTone - 8, 255];
    });
    const tileDet = detectPosterQuad(tileGrid);
    expect(tileDet.detected).toBe(false);
    expect(tileDet.quad).toEqual(FULL_FRAME_QUAD);

    // Repeating staggered brick wall texture
    const brickWall = makeRaster(w, h, (x, y) => {
      const row = Math.floor(y / 28);
      const offset = (row % 2) * 36;
      const mortar = y % 28 < 3 || (x + offset) % 72 < 3;
      const n = gauss() * 4;
      if (mortar) return [205 + n, 200 + n, 192 + n, 255];
      return [142 + n, 76 + n, 62 + n, 255];
    });
    const brickDet = detectPosterQuad(brickWall);
    expect(brickDet.detected).toBe(false);
    expect(brickDet.quad).toEqual(FULL_FRAME_QUAD);
  });

  it("cleanly falls back to full-frame corners when no framed poster exists or image is tiny/uniform", () => {
    const natural = makeNaturalPhoto(320, 240, 1102);
    const natDet = detectPosterQuad(natural);
    expect(natDet.detected).toBe(false);
    expect(natDet.quad).toEqual(FULL_FRAME_QUAD);
    expect(natDet.fallbackReason).toBeTruthy();

    const flat = makeRaster(200, 200, () => [140, 140, 140, 255]);
    const flatDet = detectPosterQuad(flat);
    expect(flatDet.detected).toBe(false);
    expect(flatDet.quad).toEqual(FULL_FRAME_QUAD);

    const tiny = makeRaster(24, 24, () => [140, 140, 140, 255]);
    const tinyDet = detectPosterQuad(tiny);
    expect(tinyDet.detected).toBe(false);
    expect(tinyDet.quad).toEqual(FULL_FRAME_QUAD);
  });
});
