import { describe, expect, it } from "vite-plus/test";
import {
  computeBoundedDiffDimensions,
  computePixelDiffFromRasters,
  generatePixelDiff,
  resampleRasterBilinear,
  summarizePixelDiff,
  type PixelDiffRaster,
} from "./pixelDiff";

function makeSolidRaster(
  width: number,
  height: number,
  rgba: readonly [number, number, number, number],
): PixelDiffRaster {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const p = i * 4;
    data[p] = rgba[0];
    data[p + 1] = rgba[1];
    data[p + 2] = rgba[2];
    data[p + 3] = rgba[3];
  }
  return { width, height, data };
}

function setPixel(
  raster: PixelDiffRaster,
  x: number,
  y: number,
  rgba: readonly [number, number, number, number],
): void {
  const p = (y * raster.width + x) * 4;
  raster.data[p] = rgba[0];
  raster.data[p + 1] = rgba[1];
  raster.data[p + 2] = rgba[2];
  raster.data[p + 3] = rgba[3];
}

function pixelBrightness(raster: PixelDiffRaster, x: number, y: number): number {
  const p = (y * raster.width + x) * 4;
  return raster.data[p]! + raster.data[p + 1]! + raster.data[p + 2]!;
}

describe("computePixelDiffFromRasters", () => {
  it("reports zero diff on identical rasters without mutating input buffers", () => {
    const a = makeSolidRaster(16, 12, [100, 140, 180, 255]);
    const b = makeSolidRaster(16, 12, [100, 140, 180, 255]);
    const copyA = new Uint8ClampedArray(a.data);
    const copyB = new Uint8ClampedArray(b.data);

    const res = computePixelDiffFromRasters(a, b, { sensitivity: "5x" });

    expect(res.changedPixelsPct).toBe(0);
    expect(res.meanDelta).toBe(0);
    expect(res.maxDelta).toBe(0);
    expect(res.dimensionsMatch).toBe(true);
    expect(res.widthA).toBe(16);
    expect(res.heightA).toBe(12);
    expect(res.widthB).toBe(16);
    expect(res.heightB).toBe(12);
    expect(res.diffRaster.width).toBe(16);
    expect(res.diffRaster.height).toBe(12);
    expect(a.data).toEqual(copyA);
    expect(b.data).toEqual(copyB);

    // Unchanged pixels render as muted neutral grayscale ghost (R === G === B)
    expect(res.diffRaster.data[0]).toBe(res.diffRaster.data[1]);
    expect(res.diffRaster.data[1]).toBe(res.diffRaster.data[2]);
    expect(res.diffRaster.data[3]).toBe(255);
  });

  it("accurately measures localized edits and amplifies heatmap intensity across 1x, 5x, and 15x", () => {
    const a = makeSolidRaster(10, 10, [80, 80, 80, 255]);
    const b = makeSolidRaster(10, 10, [80, 80, 80, 255]);

    // Modify 4 of 100 pixels (4%) by subtle Δ=10 on all RGB channels
    setPixel(b, 2, 2, [90, 90, 90, 255]);
    setPixel(b, 3, 2, [90, 90, 90, 255]);
    setPixel(b, 2, 3, [90, 90, 90, 255]);
    setPixel(b, 3, 3, [90, 90, 90, 255]);

    const diff1x = computePixelDiffFromRasters(a, b, { sensitivity: "1x" });
    const diff5x = computePixelDiffFromRasters(a, b, { sensitivity: "5x" });
    const diff15x = computePixelDiffFromRasters(a, b, { sensitivity: "15x" });

    // Quantitative metrics stay consistent regardless of heatmap gain
    for (const diff of [diff1x, diff5x, diff15x]) {
      expect(diff.changedPixelsPct).toBe(4);
      expect(diff.meanDelta).toBe(0.4);
      expect(diff.maxDelta).toBe(10);
      expect(diff.dimensionsMatch).toBe(true);
    }

    // Heatmap brightness at edited pixel (2, 2) strictly increases from 1x -> 5x -> 15x
    const b1 = pixelBrightness(diff1x.diffRaster, 2, 2);
    const b5 = pixelBrightness(diff5x.diffRaster, 2, 2);
    const b15 = pixelBrightness(diff15x.diffRaster, 2, 2);
    expect(b5).toBeGreaterThan(b1);
    expect(b15).toBeGreaterThan(b5);

    // Unchanged pixel (0, 0) remains muted grayscale across all sensitivities
    expect(pixelBrightness(diff1x.diffRaster, 0, 0)).toBe(
      pixelBrightness(diff15x.diffRaster, 0, 0),
    );
  });

  it("handles mismatched dimensions by resampling B to A and reporting dimensionsMatch=false", () => {
    const a = makeSolidRaster(16, 12, [40, 60, 80, 255]);
    const b = makeSolidRaster(8, 6, [40, 60, 80, 255]);

    const res = computePixelDiffFromRasters(a, b, { sensitivity: "5x" });
    expect(res.dimensionsMatch).toBe(false);
    expect(res.widthA).toBe(16);
    expect(res.heightA).toBe(12);
    expect(res.widthB).toBe(8);
    expect(res.heightB).toBe(6);
    expect(res.comparedWidth).toBe(16);
    expect(res.comparedHeight).toBe(12);
    expect(res.changedPixelsPct).toBe(0);
    expect(res.meanDelta).toBe(0);
  });

  it("bounds output comparison dimensions to maxLongEdge", () => {
    expect(computeBoundedDiffDimensions(2048, 1024, 512)).toEqual({ width: 512, height: 256 });
    expect(computeBoundedDiffDimensions(300, 200, 1024)).toEqual({ width: 300, height: 200 });

    const a = makeSolidRaster(64, 32, [10, 20, 30, 255]);
    const b = makeSolidRaster(64, 32, [30, 40, 50, 255]);
    const res = computePixelDiffFromRasters(a, b, { maxLongEdge: 16 });
    expect(res.comparedWidth).toBe(16);
    expect(res.comparedHeight).toBe(8);
    expect(res.diffRaster.width).toBe(16);
    expect(res.diffRaster.height).toBe(8);
    expect(res.widthA).toBe(64);
    expect(res.heightA).toBe(32);
    expect(res.changedPixelsPct).toBe(100);
    expect(res.meanDelta).toBe(20);
  });

  it("rejects invalid rasters cleanly", () => {
    expect(() =>
      resampleRasterBilinear({ width: 0, height: 10, data: new Uint8ClampedArray(0) }, 10, 10),
    ).toThrow(RangeError);
    expect(() =>
      computePixelDiffFromRasters(
        { width: 4, height: 4, data: new Uint8ClampedArray(8) },
        makeSolidRaster(4, 4, [0, 0, 0, 255]),
      ),
    ).toThrow(RangeError);
  });
});

describe("generatePixelDiff", () => {
  it("returns a valid image/png diffBlob and complete stats from derived rasters", async () => {
    const a = makeSolidRaster(12, 8, [50, 100, 150, 255]);
    const b = makeSolidRaster(12, 8, [50, 100, 150, 255]);
    setPixel(b, 0, 0, [250, 100, 150, 255]);

    const result = await generatePixelDiff(a, b, { sensitivity: "15x" });

    expect(result.diffBlob).toBeInstanceOf(Blob);
    expect(result.diffBlob.type).toBe("image/png");
    expect(result.diffBlob.size).toBeGreaterThan(32);

    // Check PNG signature magic bytes
    const header = new Uint8Array(await result.diffBlob.slice(0, 8).arrayBuffer());
    expect(Array.from(header)).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);

    expect(result.dimensionsMatch).toBe(true);
    expect(result.widthA).toBe(12);
    expect(result.heightA).toBe(8);
    expect(result.widthB).toBe(12);
    expect(result.heightB).toBe(8);
    expect(result.maxDelta).toBe(200);
    expect(result.changedPixelsPct).toBeCloseTo(100 / 96, 1);
  });

  it("refuses cross-origin remote URLs so pixel diff never issues external network requests", async () => {
    await expect(
      generatePixelDiff(
        { previewUrl: "https://remote.example/a.png" },
        { previewUrl: "https://remote.example/b.png" },
      ),
    ).rejects.toThrow(/local decoded images/i);
  });

  it("honours AbortSignal immediately", async () => {
    const controller = new AbortController();
    controller.abort();
    const a = makeSolidRaster(8, 8, [0, 0, 0, 255]);
    await expect(generatePixelDiff(a, a, { signal: controller.signal })).rejects.toMatchObject({
      name: "AbortError",
    });
  });
});

describe("summarizePixelDiff", () => {
  it("explains identical, recompression, localized, and mismatched-size diffs honestly", () => {
    const identical = summarizePixelDiff({
      changedPixelsPct: 0,
      meanDelta: 0,
      maxDelta: 0,
      dimensionsMatch: true,
      widthA: 100,
      heightA: 100,
      widthB: 100,
      heightB: 100,
      comparedWidth: 100,
      comparedHeight: 100,
      sensitivity: "5x",
    });
    expect(identical).toMatch(/match identically/i);

    const subtle = summarizePixelDiff({
      changedPixelsPct: 82.5,
      meanDelta: 1.8,
      maxDelta: 14,
      dimensionsMatch: true,
      widthA: 1000,
      heightA: 800,
      widthB: 1000,
      heightB: 800,
      comparedWidth: 1000,
      comparedHeight: 800,
      sensitivity: "5x",
    });
    expect(subtle).toMatch(/JPEG re-saving/i);

    const resized = summarizePixelDiff({
      changedPixelsPct: 4.5,
      meanDelta: 4.2,
      maxDelta: 120,
      dimensionsMatch: false,
      widthA: 4000,
      heightA: 3000,
      widthB: 1600,
      heightB: 1200,
      comparedWidth: 1024,
      comparedHeight: 768,
      sensitivity: "5x",
    });
    expect(resized).toMatch(/different dimensions/i);
    expect(resized).toMatch(/localized/i);
    expect(resized).not.toMatch(/proves?.*(?:ai|human)/i);
  });
});
