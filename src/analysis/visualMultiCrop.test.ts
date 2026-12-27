import { describe, expect, it } from "vite-plus/test";
import type { RasterBuffer } from "./pixelForensics";
import { sigmoid } from "./visualModel";
import {
  aggregateMultiViewScores,
  combinePosterMultiViewScores,
  computePatchDetailScore,
  extractNativeDetailPatches,
  extractPosterCenterCrop,
  extractPosterInteriorTiles,
} from "./visualMultiCrop";

function makeTexturedRaster(width: number, height: number, flatHalf = false): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (flatHalf && x < width / 2) {
        data[i] = 240;
        data[i + 1] = 240;
        data[i + 2] = 240;
      } else {
        const v = ((x * 19 + y * 37) ^ ((x >> 3) * 53)) & 255;
        data[i] = v;
        data[i + 1] = (v * 3) & 255;
        data[i + 2] = (255 - v) & 255;
      }
      data[i + 3] = 255;
    }
  }
  return { width, height, data };
}

describe("visualMultiCrop", () => {
  it("returns no native patches for small images where global resize already keeps native pixels", () => {
    const small = makeTexturedRaster(512, 512);
    expect(extractNativeDetailPatches(small)).toEqual([]);
    const narrow = makeTexturedRaster(500, 1200);
    expect(extractNativeDetailPatches(narrow)).toEqual([]);
  });

  it("extracts up to 3 separated detail-rich 440x440 patches, skips flat regions, and never mutates input", () => {
    const raster = makeTexturedRaster(1600, 1200, true);
    const snapshot = new Uint8ClampedArray(raster.data);

    const patches = extractNativeDetailPatches(raster, { patchSize: 440, maxPatches: 3 });
    expect(patches.length).toBeGreaterThanOrEqual(2);
    expect(patches.length).toBeLessThanOrEqual(3);

    for (const p of patches) {
      expect(p.width).toBe(440);
      expect(p.height).toBe(440);
      expect(p.buffer.width).toBe(440);
      expect(p.buffer.height).toBe(440);
      expect(p.detailScore).toBeGreaterThanOrEqual(8);
      // Should never pick a patch fully inside the flat left half (x + 440 <= 800)
      expect(p.x + p.width).toBeGreaterThan(800);
      expect(p.rect.x).toBeGreaterThanOrEqual(0);
      expect(p.rect.y).toBeGreaterThanOrEqual(0);
      expect(p.rect.x + p.rect.width).toBeLessThanOrEqual(1.0001);
      expect(p.rect.y + p.rect.height).toBeLessThanOrEqual(1.0001);
    }

    expect(computePatchDetailScore(raster, 20, 20, 440, 440)).toBe(0);
    // Input pixels strictly untouched
    expect(raster.data.every((v, idx) => v === snapshot[idx])).toBe(true);
  });

  it("blends global and median native patch logits accurately and rescues high-res painting false positives", () => {
    const output = { kind: "sigmoid" as const, slope: 0.635226, intercept: -0.264322 };
    const scoreOf = (l: number) => sigmoid(output.slope * l + output.intercept);

    // Simulate a 4000x2663 oil painting: downscaled global looks smooth (+7.2 -> 0.987),
    // but native 1:1 patches reveal real brushwork (+1.8, -3.2, -6.5 -> median -3.2).
    const res = aggregateMultiViewScores(
      { score: scoreOf(7.2), rawLogit: 7.2 },
      [
        { score: scoreOf(1.8), rawLogit: 1.8, rect: { x: 0.1, y: 0.1, width: 0.2, height: 0.2 } },
        { score: scoreOf(-3.2), rawLogit: -3.2, rect: { x: 0.4, y: 0.4, width: 0.2, height: 0.2 } },
        { score: scoreOf(-6.5), rawLogit: -6.5, rect: { x: 0.7, y: 0.7, width: 0.2, height: 0.2 } },
      ],
      output,
    );

    expect(res.rawLogit).toBeCloseTo(0.55 * 7.2 + 0.45 * -3.2, 6);
    expect(res.score).toBeCloseTo(scoreOf(0.55 * 7.2 + 0.45 * -3.2), 6);
    expect(res.score).toBeLessThan(0.85);
    expect(res.summary?.viewCount).toBe(4);
    expect(res.summary?.patchCount).toBe(3);
    expect(res.summary?.localizedPeak).toBeUndefined();
  });

  it("surfaces a non-overriding localizedPeak clue when one native 1:1 patch spikes inside a mostly real collage", () => {
    const output = { kind: "sigmoid" as const, slope: 0.635226, intercept: -0.264322 };
    const scoreOf = (l: number) => sigmoid(output.slope * l + output.intercept);
    const spikeRect = { x: 0.6, y: 0.1, width: 0.3, height: 0.3 };

    const res = aggregateMultiViewScores(
      { score: scoreOf(-2.0), rawLogit: -2.0 },
      [
        { score: scoreOf(6.0), rawLogit: 6.0, rect: spikeRect },
        { score: scoreOf(-3.0), rawLogit: -3.0, rect: { x: 0.1, y: 0.1, width: 0.3, height: 0.3 } },
        { score: scoreOf(-3.5), rawLogit: -3.5, rect: { x: 0.1, y: 0.6, width: 0.3, height: 0.3 } },
      ],
      output,
    );

    // Holistic whole-image score stays low (zero whole-image FPR inflation),
    // while localizedPeak honestly flags the high-scoring 1:1 inset!
    expect(res.score).toBeLessThan(0.35);
    expect(res.summary?.localizedPeak?.score).toBeGreaterThan(0.95);
    expect(res.summary?.localizedPeak?.rect).toEqual(spikeRect);
  });

  it("extracts non-mutating 75% center crops and gates 4 interior 55% poster tiles strictly to >=640px short edge", () => {
    const small = makeTexturedRaster(639, 900);
    const smallSnap = new Uint8ClampedArray(small.data);
    const smallCenter = extractPosterCenterCrop(small);
    expect(smallCenter.width).toBe(Math.round(639 * 0.75));
    expect(smallCenter.height).toBe(Math.round(900 * 0.75));
    // Below 640px short edge -> tiles disabled to prevent blurry micro-crops
    expect(extractPosterInteriorTiles(small)).toEqual([]);
    expect(small.data.every((v, idx) => v === smallSnap[idx])).toBe(true);

    const large = makeTexturedRaster(1000, 800);
    const largeSnap = new Uint8ClampedArray(large.data);
    const tiles = extractPosterInteriorTiles(large);
    expect(tiles).toHaveLength(4);
    for (const t of tiles) {
      expect(t.width).toBe(550);
      expect(t.height).toBe(440);
      expect(t.data.length).toBe(550 * 440 * 4);
      // Mutating a tile copy must never touch source pixels
      t.data[0] = (t.data[0]! + 77) & 255;
    }
    expect(large.data.every((v, idx) => v === largeSnap[idx])).toBe(true);
  });

  it("combines poster multi-view scores in log-odds space and rejects out-of-range inputs", () => {
    const c75Only = combinePosterMultiViewScores(0.5, 0.9);
    expect(c75Only.viewCount).toBe(2);
    expect(c75Only.top2TileScore).toBeNull();
    expect(c75Only.score).toBeCloseTo(c75Only.c75Score, 6);
    expect(c75Only.score).toBeGreaterThan(0.7);
    expect(c75Only.score).toBeLessThan(0.9);

    // 4 interior tiles: top-2 blend lifts strong interior artwork while filtering out a single noisy corner
    const withTiles = combinePosterMultiViewScores(0.6, 0.85, [0.98, 0.94, 0.2, 0.15]);
    expect(withTiles.viewCount).toBe(6);
    expect(withTiles.top2TileScore).not.toBeNull();
    expect(withTiles.top2TileScore!).toBeGreaterThan(0.95);
    expect(withTiles.score).toBeGreaterThan(withTiles.c75Score);

    // Single high tile alone cannot spike as strongly when the second-highest tile is low
    const oneSpikyTile = combinePosterMultiViewScores(0.3, 0.3, [0.98, 0.15, 0.12, 0.1]);
    expect(oneSpikyTile.score).toBeLessThan(0.8);

    expect(() => combinePosterMultiViewScores(-0.1, 0.5)).toThrow(RangeError);
    expect(() => combinePosterMultiViewScores(0.5, 1.1)).toThrow(RangeError);
    expect(() => combinePosterMultiViewScores(0.5, 0.5, [0.2, Number.NaN])).toThrow(RangeError);
  });
});
