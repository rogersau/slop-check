import { describe, expect, it } from "vite-plus/test";
import { PREVIEW_PIXEL_LIMIT, type ImageInfo } from "../../shared/imageInfo";
import { shouldDeferPixelForensics } from "../app/useDetectionLayers";
import {
  BIT_PLANE_INDICES,
  buildHistogramCaption,
  COLOR_CHANNELS,
  computeBitPlaneStats,
  computeChannelHistogram,
  computeLuminanceGradient,
  computeSobelEdges,
  extractBitPlane,
  extractColorChannel,
  formatRgbHex,
  rgbToLuma,
  rgbToYCbCr,
  sampleRasterPixel,
  type BitPlaneIndex,
  type ColorChannelId,
} from "./channelForensics";
import type { RasterBuffer } from "./pixelForensics";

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
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = a;
    }
  }
  return { width, height, data };
}

function snapshotBytes(buffer: RasterBuffer): Uint8ClampedArray {
  return new Uint8ClampedArray(buffer.data);
}

describe("channelForensics", () => {
  describe("color conversions & pixel sampling", () => {
    it("computes BT.601 luminance and YCbCr accurately for primary and neutral colors", () => {
      expect(rgbToLuma(0, 0, 0)).toBe(0);
      expect(rgbToLuma(255, 255, 255)).toBe(255);
      expect(rgbToLuma(120, 120, 120)).toBe(120);

      const gray = rgbToYCbCr(128, 128, 128);
      expect(gray.y).toBe(128);
      expect(gray.cb).toBe(128);
      expect(gray.cr).toBe(128);

      const blue = rgbToYCbCr(0, 0, 255);
      expect(blue.cb).toBe(255);
      expect(blue.cr).toBeLessThan(128);

      const red = rgbToYCbCr(255, 0, 0);
      expect(red.cr).toBe(255);
      expect(red.cb).toBeLessThan(128);
    });

    it("formats uppercase #RRGGBB hex strings and clamps out-of-range inputs", () => {
      expect(formatRgbHex(0, 15, 255)).toBe("#000FFF");
      expect(formatRgbHex(255, 128, 0)).toBe("#FF8000");
      expect(formatRgbHex(-10, 300, Number.NaN)).toBe("#00FF00");
    });

    it("samples pixels safely without mutating the source buffer", () => {
      const raster = makeRaster(4, 3, (x, y) => [x * 50, y * 80, 100, 255]);
      const before = snapshotBytes(raster);

      const sample = sampleRasterPixel(raster, 2, 1);
      expect(sample).toEqual({
        x: 2,
        y: 1,
        r: 100,
        g: 80,
        b: 100,
        a: 255,
        luma: rgbToLuma(100, 80, 100),
        hex: "#645064",
      });

      // Clamps out-of-bounds coordinates safely
      expect(sampleRasterPixel(raster, -5, 99)).toMatchObject({ x: 0, y: 2 });
      expect(sampleRasterPixel(null, 0, 0)).toBeNull();
      expect(raster.data).toEqual(before);
    });
  });

  describe("computeChannelHistogram & buildHistogramCaption", () => {
    it("counts 256 bins accurately for RGB and luminance and computes means & clipping", () => {
      // 4 pixels: pure black, pure white, pure red, pure green
      const raster = makeRaster(2, 2, (x, y) => {
        if (x === 0 && y === 0) return [0, 0, 0, 255];
        if (x === 1 && y === 0) return [255, 255, 255, 255];
        if (x === 0 && y === 1) return [255, 0, 0, 255];
        return [0, 255, 0, 255];
      });
      const before = snapshotBytes(raster);

      const hist = computeChannelHistogram(raster);
      expect(hist.totalPixels).toBe(4);
      expect(hist.bins.r[0]).toBe(2);
      expect(hist.bins.r[255]).toBe(2);
      expect(hist.bins.g[0]).toBe(2);
      expect(hist.bins.g[255]).toBe(2);
      expect(hist.bins.b[0]).toBe(3);
      expect(hist.bins.b[255]).toBe(1);

      expect(hist.bins.luma[0]).toBe(1);
      expect(hist.bins.luma[255]).toBe(1);
      expect(hist.bins.luma[rgbToLuma(255, 0, 0)]).toBe(1);
      expect(hist.bins.luma[rgbToLuma(0, 255, 0)]).toBe(1);

      expect(hist.maxCount.r).toBe(2);
      expect(hist.maxCount.b).toBe(3);
      expect(hist.maxCount.rgb).toBe(3);
      expect(hist.mean.r).toBe(127.5);
      expect(hist.clipping.shadowFraction).toBe(0.25);
      expect(hist.clipping.highlightFraction).toBe(0.25);
      expect(hist.clipping.rgbShadowFraction).toBe(0.75);
      expect(hist.clipping.rgbHighlightFraction).toBe(0.75);
      expect(raster.data).toEqual(before);

      const caption = buildHistogramCaption(hist);
      expect(caption).toContain("shadows");
      expect(caption).toContain("highlights");
    });

    it("detects interior comb gaps on posterized / stretched gradients", () => {
      // Every even brightness level from 20 to 220 (101 active levels, 100 empty odd bins between them)
      const raster = makeRaster(101, 1, (x) => {
        const v = 20 + x * 2;
        return [v, v, v, 255];
      });
      const hist = computeChannelHistogram(raster);
      expect(hist.clipping.shadowFraction).toBe(0);
      expect(hist.clipping.highlightFraction).toBe(0);
      expect(hist.clipping.activeLumaSpan).toBe(200);
      expect(hist.clipping.interiorCombGaps).toBe(100);
      expect(buildHistogramCaption(hist)).toContain("combing");
    });

    it("reports smooth non-clipped images without false clipping warnings", () => {
      const raster = makeRaster(160, 1, (x) => {
        const v = 40 + x;
        return [v, v, v, 255];
      });
      const hist = computeChannelHistogram(raster);
      expect(hist.clipping.shadowFraction).toBe(0);
      expect(hist.clipping.highlightFraction).toBe(0);
      expect(hist.clipping.interiorCombGaps).toBe(0);
      expect(buildHistogramCaption(hist)).toContain("without heavy edge clipping");
    });

    it("reports single-sided shadow-only and highlight-only clipping captions accurately", () => {
      const darkRaster = makeRaster(10, 1, (x) => (x < 2 ? [0, 0, 0, 255] : [100, 100, 100, 255]));
      const darkHist = computeChannelHistogram(darkRaster);
      expect(darkHist.clipping.shadowFraction).toBe(0.2);
      expect(darkHist.clipping.highlightFraction).toBe(0);
      expect(buildHistogramCaption(darkHist)).toContain("Shadows clip at pure black");

      const brightRaster = makeRaster(10, 1, (x) =>
        x < 2 ? [255, 255, 255, 255] : [120, 120, 120, 255],
      );
      const brightHist = computeChannelHistogram(brightRaster);
      expect(brightHist.clipping.highlightFraction).toBe(0.2);
      expect(brightHist.clipping.shadowFraction).toBe(0);
      expect(buildHistogramCaption(brightHist)).toContain("Highlights clip at pure white");
    });

    it("handles invalid / empty buffers cleanly without NaN or throwing", () => {
      const empty = computeChannelHistogram({
        width: 0,
        height: 0,
        data: new Uint8ClampedArray(0),
      });
      expect(empty.totalPixels).toBe(0);
      expect(Number.isFinite(empty.mean.luma)).toBe(true);
      expect(Number.isFinite(empty.clipping.shadowFraction)).toBe(true);
      expect(buildHistogramCaption(empty)).toContain("unavailable");
    });
  });

  describe("extractColorChannel", () => {
    it("extracts R, G, B, Y, Cb, Cr channels without mutating the source raster", () => {
      const raster = makeRaster(2, 1, (x) =>
        x === 0 ? [200, 100, 50, 255] : [128, 128, 128, 255],
      );
      const before = snapshotBytes(raster);

      const expectedPixel0: Record<ColorChannelId, number> = {
        r: 200,
        g: 100,
        b: 50,
        y: rgbToYCbCr(200, 100, 50).y,
        cb: rgbToYCbCr(200, 100, 50).cb,
        cr: rgbToYCbCr(200, 100, 50).cr,
      };

      for (const ch of COLOR_CHANNELS) {
        const out = extractColorChannel(raster, ch.id);
        expect(out.width).toBe(2);
        expect(out.height).toBe(1);
        expect(out.data[0]).toBe(expectedPixel0[ch.id]);
        expect(out.data[1]).toBe(expectedPixel0[ch.id]);
        expect(out.data[2]).toBe(expectedPixel0[ch.id]);
        expect(out.data[3]).toBe(255);
      }

      // Neutral gray (128, 128, 128) maps to exact 128 in Cb and Cr regardless of chromaGain
      const cbBoosted = extractColorChannel(raster, "cb", { chromaGain: 3 });
      expect(cbBoosted.data[4]).toBe(128);
      const crBoosted = extractColorChannel(raster, "cr", { chromaGain: 3 });
      expect(crBoosted.data[4]).toBe(128);

      // Isolated presentation keeps pure red in R channel only and preserves neutral gray on Cb/Cr
      const isolatedR = extractColorChannel(raster, "r", { presentation: "isolated" });
      expect(Array.from(isolatedR.data.slice(0, 4))).toEqual([200, 0, 0, 255]);
      const isolatedCb = extractColorChannel(raster, "cb", { presentation: "isolated" });
      expect(Array.from(isolatedCb.data.slice(4, 8))).toEqual([128, 128, 128, 255]);
      const isolatedCr = extractColorChannel(raster, "cr", { presentation: "isolated" });
      expect(Array.from(isolatedCr.data.slice(4, 8))).toEqual([128, 128, 128, 255]);

      expect(raster.data).toEqual(before);
    });
  });

  describe("extractBitPlane & computeBitPlaneStats", () => {
    it("extracts bits 0..7 accurately for RGB and single channels without mutating source", () => {
      // 0b10101010 = 170 (bits 1,3,5,7 set); 0b01010101 = 85 (bits 0,2,4,6 set)
      const raster = makeRaster(2, 1, (x) =>
        x === 0 ? [0b10101010, 0b01010101, 0b00000001, 255] : [0, 255, 0, 255],
      );
      const before = snapshotBytes(raster);

      for (const bit of BIT_PLANE_INDICES) {
        const rgbPlane = extractBitPlane(raster, bit, "rgb");
        expect(rgbPlane.data[0]).toBe((0b10101010 & (1 << bit)) !== 0 ? 255 : 0);
        expect(rgbPlane.data[1]).toBe((0b01010101 & (1 << bit)) !== 0 ? 255 : 0);
        expect(rgbPlane.data[2]).toBe((0b00000001 & (1 << bit)) !== 0 ? 255 : 0);
        expect(rgbPlane.data[3]).toBe(255);
      }

      const lsbRed = extractBitPlane(raster, 0 as BitPlaneIndex, "r");
      expect(Array.from(lsbRed.data.slice(0, 4))).toEqual([0, 0, 0, 255]);

      const msbRed = extractBitPlane(raster, 7 as BitPlaneIndex, "r");
      expect(Array.from(msbRed.data.slice(0, 4))).toEqual([255, 255, 255, 255]);

      expect(raster.data).toEqual(before);
    });

    it("distinguishes checkerboard LSB transitions from uniform bit-planes", () => {
      const checker = makeRaster(8, 8, (x, y) => {
        const bit = (x + y) % 2;
        return [bit, bit, bit, 255];
      });
      const solid = makeRaster(8, 8, () => [1, 1, 1, 255]);

      const checkerStats = computeBitPlaneStats(checker, 0, "luma");
      const solidStats = computeBitPlaneStats(solid, 0, "luma");

      expect(checkerStats.onesFraction).toBeCloseTo(0.5, 4);
      expect(checkerStats.transitionRate).toBe(1);
      expect(solidStats.onesFraction).toBe(1);
      expect(solidStats.transitionRate).toBe(0);
    });
  });

  describe("computeSobelEdges", () => {
    it("produces zero magnitude on flat images and highlights vertical/horizontal step edges", () => {
      const flat = makeRaster(12, 12, () => [120, 120, 120, 255]);
      const flatRes = computeSobelEdges(flat);
      expect(flatRes.meanMagnitude).toBe(0);
      expect(flatRes.maxMagnitude).toBe(0);
      expect(flatRes.strongEdgeFraction).toBe(0);
      expect(flatRes.raster.data.every((v, idx) => (idx % 4 === 3 ? v === 255 : v === 0))).toBe(
        true,
      );

      // Sharp vertical black -> white step at x = 6
      const step = makeRaster(12, 12, (x) => (x < 6 ? [0, 0, 0, 255] : [255, 255, 255, 255]));
      const before = snapshotBytes(step);
      const stepRes = computeSobelEdges(step);

      expect(stepRes.maxMagnitude).toBeCloseTo(1020, 1);
      expect(stepRes.strongEdgeFraction).toBeGreaterThan(0);

      // Edge pixels along x=5 and x=6 (y=6) should be bright white; interior flat pixels dark
      const edgeLeft = stepRes.raster.data[(6 * 12 + 5) * 4];
      const edgeRight = stepRes.raster.data[(6 * 12 + 6) * 4];
      const farLeft = stepRes.raster.data[(6 * 12 + 2) * 4];
      const farRight = stepRes.raster.data[(6 * 12 + 9) * 4];

      expect(edgeLeft).toBe(255);
      expect(edgeRight).toBe(255);
      expect(farLeft).toBe(0);
      expect(farRight).toBe(0);

      // Explicit gain scaling option works deterministically
      const scaled = computeSobelEdges(step, { gain: 0.1 });
      expect(scaled.raster.data[(6 * 12 + 5) * 4]).toBe(102);

      // Horizontal black -> white step at y = 6
      const hStep = makeRaster(12, 12, (_x, y) => (y < 6 ? [0, 0, 0, 255] : [255, 255, 255, 255]));
      const hRes = computeSobelEdges(hStep);
      expect(hRes.maxMagnitude).toBeCloseTo(1020, 1);
      expect(hRes.raster.data[(5 * 12 + 6) * 4]).toBe(255);
      expect(hRes.raster.data[(2 * 12 + 6) * 4]).toBe(0);

      expect(step.data).toEqual(before);
    });

    it("handles sub-3x3 tiny images safely", () => {
      const tiny = makeRaster(2, 2, () => [200, 100, 50, 255]);
      const res = computeSobelEdges(tiny);
      expect(res.raster.width).toBe(2);
      expect(res.raster.height).toBe(2);
      expect(res.maxMagnitude).toBe(0);
    });
  });

  describe("computeLuminanceGradient", () => {
    it("returns pure black opaque pixels on flat images and preserves source bytes", () => {
      const flat = makeRaster(16, 16, () => [130, 130, 130, 255]);
      const before = snapshotBytes(flat);
      const out = computeLuminanceGradient(flat);

      expect(out.width).toBe(16);
      expect(out.height).toBe(16);
      expect(out.data.every((v, idx) => (idx % 4 === 3 ? v === 255 : v === 0))).toBe(true);
      expect(flat.data).toEqual(before);
    });

    it("maps opposing horizontal and vertical lighting directions to distinct complementary hues", () => {
      // Brightening left-to-right (+X => 0° Red)
      const leftToRight = makeRaster(24, 24, (x) => {
        const v = Math.round((x / 23) * 255);
        return [v, v, v, 255];
      });
      // Brightening right-to-left (-X => 180° Cyan)
      const rightToLeft = makeRaster(24, 24, (x) => {
        const v = Math.round(((23 - x) / 23) * 255);
        return [v, v, v, 255];
      });
      // Brightening top-to-bottom (+Y => 90° Yellow-Green)
      const topToBottom = makeRaster(24, 24, (_x, y) => {
        const v = Math.round((y / 23) * 255);
        return [v, v, v, 255];
      });
      // Brightening bottom-to-top (-Y => 270° Violet)
      const bottomToTop = makeRaster(24, 24, (_x, y) => {
        const v = Math.round(((23 - y) / 23) * 255);
        return [v, v, v, 255];
      });

      const center = (12 * 24 + 12) * 4;

      const lr = computeLuminanceGradient(leftToRight);
      expect(lr.data[center]!).toBeGreaterThan(200); // Red dominant
      expect(lr.data[center + 1]!).toBeLessThan(20);
      expect(lr.data[center + 2]!).toBeLessThan(20);

      const rl = computeLuminanceGradient(rightToLeft);
      expect(rl.data[center]!).toBeLessThan(20); // Cyan dominant
      expect(rl.data[center + 1]!).toBeGreaterThan(200);
      expect(rl.data[center + 2]!).toBeGreaterThan(200);

      const tb = computeLuminanceGradient(topToBottom);
      expect(tb.data[center + 1]!).toBeGreaterThan(200); // Yellow-Green: G > R > B
      expect(tb.data[center]!).toBeGreaterThan(90);
      expect(tb.data[center + 2]!).toBeLessThan(20);

      const bt = computeLuminanceGradient(bottomToTop);
      expect(bt.data[center + 2]!).toBeGreaterThan(200); // Violet: B > R > G
      expect(bt.data[center]!).toBeGreaterThan(90);
      expect(bt.data[center + 1]!).toBeLessThan(20);
    });

    it("attenuates incoherent checkerboard noise relative to coherent directional edges", () => {
      // Coherent vertical step edge
      const coherent = makeRaster(20, 20, (x) =>
        x < 10 ? [40, 40, 40, 255] : [220, 220, 220, 255],
      );
      // Incoherent 2x2 alternating blocks (opposing gradients cancel in 3x3 neighborhood)
      const chaotic = makeRaster(20, 20, (x, y) => {
        const on = ((x >> 1) + (y >> 1)) % 2 === 0;
        return on ? [40, 40, 40, 255] : [220, 220, 220, 255];
      });

      const cohOut = computeLuminanceGradient(coherent);
      const chaOut = computeLuminanceGradient(chaotic);

      const cohIdx = (10 * 20 + 9) * 4;
      const cohPeak = Math.max(
        cohOut.data[cohIdx]!,
        cohOut.data[cohIdx + 1]!,
        cohOut.data[cohIdx + 2]!,
      );

      let chaMaxSum = 0;
      let chaCount = 0;
      for (let y = 4; y < 16; y += 1) {
        for (let x = 4; x < 16; x += 1) {
          const p = (y * 20 + x) * 4;
          chaMaxSum += Math.max(chaOut.data[p]!, chaOut.data[p + 1]!, chaOut.data[p + 2]!);
          chaCount += 1;
        }
      }
      const chaMeanPeak = chaMaxSum / chaCount;

      expect(cohPeak).toBeGreaterThan(230);
      expect(chaMeanPeak).toBeLessThan(cohPeak * 0.65);
    });

    it("handles tiny sub-3x3 and empty buffers cleanly without throwing", () => {
      const tiny = makeRaster(2, 2, () => [180, 90, 45, 255]);
      const tinyOut = computeLuminanceGradient(tiny);
      expect(tinyOut.width).toBe(2);
      expect(tinyOut.height).toBe(2);
      expect(tinyOut.data[3]).toBe(255);

      const emptyOut = computeLuminanceGradient({
        width: 0,
        height: 0,
        data: new Uint8ClampedArray(0),
      });
      expect(emptyOut.width).toBe(1);
      expect(emptyOut.height).toBe(1);
    });
  });

  describe("offline deferral regression guard (useDetectionLayers)", () => {
    const normalInfo: ImageInfo = {
      format: "png",
      mime: "image/png",
      width: 800,
      height: 600,
      bytes: 120_000,
      animated: false,
    };

    const largeInfo: ImageInfo = {
      format: "jpeg",
      mime: "image/jpeg",
      width: 6000,
      height: 4000,
      bytes: 8_000_000,
      animated: false,
    };

    it("never defers local pixel forensics for normal-sized images regardless of offline state", () => {
      expect(normalInfo.width * normalInfo.height).toBeLessThanOrEqual(PREVIEW_PIXEL_LIMIT);
      expect(shouldDeferPixelForensics(normalInfo, true, true)).toBe(false);
    });

    it("still defers when inputs are missing or the image exceeds PREVIEW_PIXEL_LIMIT", () => {
      expect(largeInfo.width * largeInfo.height).toBeGreaterThan(PREVIEW_PIXEL_LIMIT);
      expect(shouldDeferPixelForensics(largeInfo, true, true)).toBe(true);
      expect(shouldDeferPixelForensics(normalInfo, false, true)).toBe(true);
      expect(shouldDeferPixelForensics(normalInfo, true, false)).toBe(true);
      expect(shouldDeferPixelForensics(null, true, true)).toBe(true);
    });
  });
});
