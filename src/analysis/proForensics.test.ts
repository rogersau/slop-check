import { describe, expect, it } from "vite-plus/test";
import type { RasterBuffer } from "./pixelForensics";
import {
  CLONE_DETECT_MAX_EDGE,
  computeJpegGhostFrame,
  computeJpegGhostSweep,
  DEFAULT_JPEG_GHOST_QUALITIES,
  detectCloneRegions,
  isJpegMagicBytes,
  JPEG_GHOST_MAX_EDGE,
  renderLevelSweep,
  selectMostUnevenGhostQuality,
} from "./proForensics";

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

function bytesEqual(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/** Deterministic non-periodic 2D value-noise scene (no repeating wave crests). */
function hash2d(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function smoothNoise(x: number, y: number, scale: number, seed: number): number {
  const sx = x / scale;
  const sy = y / scale;
  const x0 = Math.floor(sx);
  const y0 = Math.floor(sy);
  const fx = sx - x0;
  const fy = sy - y0;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2d(x0, y0, seed);
  const b = hash2d(x0 + 1, y0, seed);
  const c = hash2d(x0, y0 + 1, seed);
  const d = hash2d(x0 + 1, y0 + 1, seed);
  return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy;
}

function makeNonRepeatingScene(width: number, height: number): RasterBuffer {
  return makeRaster(width, height, (x, y) => {
    const n1 = smoothNoise(x, y, 18, 1) * 90 + smoothNoise(x, y, 6, 2) * 45;
    const n2 = smoothNoise(x, y, 22, 3) * 85 + smoothNoise(x, y, 7, 4) * 40;
    const n3 = smoothNoise(x, y, 20, 5) * 85 + smoothNoise(x, y, 5, 6) * 45;
    const r = Math.max(0, Math.min(255, Math.round(40 + n1 + (x / width) * 60)));
    const g = Math.max(0, Math.min(255, Math.round(45 + n2 + (y / height) * 55)));
    const b = Math.max(0, Math.min(255, Math.round(50 + n3 + ((width - x) / width) * 55)));
    return [r, g, b, 255];
  });
}

/** Paints a distinct rich non-periodic textured motif inside `[ox..ox+w, oy..oy+h)`. */
function stampRichPatch(
  raster: RasterBuffer,
  ox: number,
  oy: number,
  pw: number,
  ph: number,
  jitter = 0,
): void {
  for (let dy = 0; dy < ph; dy += 1) {
    for (let dx = 0; dx < pw; dx += 1) {
      const tx = ox + dx;
      const ty = oy + dy;
      if (tx < 0 || ty < 0 || tx >= raster.width || ty >= raster.height) continue;

      // Distinct multi-scale geometric + organic texture
      const ring = Math.sin(Math.hypot(dx - pw * 0.45, dy - ph * 0.4) * 0.55) * 68;
      const diag = Math.cos((dx * 0.35 + dy * 0.25) * 1.1) * 52;
      const fine = (((dx * 17 + dy * 31) % 29) - 14) * 2.2;
      const noise = jitter === 0 ? 0 : (((dx * 7 + dy * 13) % 5) - 2) * jitter;

      const r = Math.max(0, Math.min(255, Math.round(135 + ring + fine + noise)));
      const g = Math.max(0, Math.min(255, Math.round(110 + diag - fine * 0.6 + noise)));
      const b = Math.max(0, Math.min(255, Math.round(145 - ring * 0.7 + diag * 0.5 + noise)));

      const p = (ty * raster.width + tx) * 4;
      raster.data[p] = r;
      raster.data[p + 1] = g;
      raster.data[p + 2] = b;
      raster.data[p + 3] = 255;
    }
  }
}

describe("proForensics", () => {
  describe("renderLevelSweep", () => {
    it("stretches [position - width/2, position + width/2] linearly to [0, 255] without mutating source", () => {
      const ramp = makeRaster(256, 1, (x) => [x, x, x, 255]);
      const before = snapshotBytes(ramp);

      // Window [96, 160] (position=128, width=64)
      const out = renderLevelSweep(ramp, 128, 64);
      expect(out.width).toBe(256);
      expect(out.height).toBe(1);

      expect(out.data[0]).toBe(0);
      expect(out.data[96 * 4]).toBe(0);
      expect(out.data[112 * 4]).toBe(64);
      expect(out.data[128 * 4]).toBe(128);
      expect(out.data[144 * 4]).toBe(191);
      expect(out.data[160 * 4]).toBe(255);
      expect(out.data[255 * 4]).toBe(255);
      expect(out.data[128 * 4 + 3]).toBe(255);

      expect(bytesEqual(ramp.data, before)).toBe(true);
    });

    it("amplifies subtle shadow tonal seams into strong visible contrast", () => {
      const subtle = makeRaster(8, 1, (x) => (x < 4 ? [22, 22, 22, 255] : [28, 28, 28, 255]));
      const out = renderLevelSweep(subtle, 25, 16);
      const leftVal = out.data[0]!;
      const rightVal = out.data[4 * 4]!;
      expect(rightVal - leftVal).toBeGreaterThanOrEqual(90);
    });

    it("handles invalid rasters and non-finite parameters safely", () => {
      const empty = renderLevelSweep(
        { width: 0, height: 0, data: new Uint8ClampedArray(0) },
        Number.NaN,
        Number.NaN,
      );
      expect(empty.width).toBe(1);
      expect(empty.height).toBe(1);
      expect(empty.data[3]).toBe(255);

      const single = makeRaster(1, 1, () => [128, 128, 128, 255]);
      const safe = renderLevelSweep(single, Number.NaN, 0);
      expect(Number.isFinite(safe.data[0])).toBe(true);
    });
  });

  describe("detectCloneRegions", () => {
    it("skips flat sky and smooth low-variance walls with zero false positives", () => {
      const flatSky = makeRaster(180, 140, (x, y) => [
        130 + Math.round((x / 180) * 6),
        195 + Math.round((y / 140) * 6),
        235,
        255,
      ]);
      const before = snapshotBytes(flatSky);

      for (const sensitivity of ["low", "medium", "high"] as const) {
        const res = detectCloneRegions(flatSky, { sensitivity });
        expect(res.clusterCount).toBe(0);
        expect(res.matchedBlockPairs).toBe(0);
        expect(res.clusters).toEqual([]);
        expect(res.summary).toContain("No repeated copy-move block clusters");
      }
      expect(bytesEqual(flatSky.data, before)).toBe(true);
    });

    it("detects an exact copy-moved patch separated by >= 24px and colors source orange & copy cyan", () => {
      const scene = makeNonRepeatingScene(180, 140);
      stampRichPatch(scene, 20, 24, 40, 40, 0);
      stampRichPatch(scene, 104, 68, 40, 40, 0); // shift dx = 84, dy = 44 (dist ~94.8px)
      const before = snapshotBytes(scene);

      const res = detectCloneRegions(scene, { sensitivity: "medium" });
      expect(res.clusterCount).toBeGreaterThanOrEqual(1);
      expect(res.matchedBlockPairs).toBeGreaterThan(0);
      expect(res.summary).toContain("orange");
      expect(res.summary).toContain("cyan");

      const top = res.clusters[0]!;
      expect(Math.abs(top.dx - 84)).toBeLessThanOrEqual(4);
      expect(Math.abs(top.dy - 44)).toBeLessThanOrEqual(4);

      // Verify source region pixel is tinted orange (R > B) and target pixel is tinted cyan (B > R)
      const srcCenter = ((24 + 20) * res.analyzedWidth + (20 + 20)) * 4;
      const tgtCenter = ((68 + 20) * res.analyzedWidth + (104 + 20)) * 4;
      expect(res.raster.data[srcCenter]!).toBeGreaterThan(res.raster.data[srcCenter + 2]! + 80);
      expect(res.raster.data[tgtCenter + 2]!).toBeGreaterThan(res.raster.data[tgtCenter]! + 80);

      // Original buffer untouched
      expect(bytesEqual(scene.data, before)).toBe(true);

      // Deterministic across repeated runs
      const res2 = detectCloneRegions(scene, { sensitivity: "medium" });
      expect(res2.clusterCount).toBe(res.clusterCount);
      expect(res2.matchedBlockPairs).toBe(res.matchedBlockPairs);
      expect(bytesEqual(res2.raster.data, res.raster.data)).toBe(true);
    });

    it("detects odd-offset and mildly noisy (recompression-like) clones and scales cleanly by sensitivity", () => {
      const scene = makeNonRepeatingScene(200, 150);
      // Small-medium 28x28 patch shifted by odd offset (53, 19) with subtle recompression jitter
      stampRichPatch(scene, 24, 28, 28, 28, 0);
      stampRichPatch(scene, 77, 47, 28, 28, 2.2);

      const low = detectCloneRegions(scene, { sensitivity: "low" });
      const med = detectCloneRegions(scene, { sensitivity: "medium" });
      const high = detectCloneRegions(scene, { sensitivity: "high" });

      expect(high.clusterCount).toBeGreaterThanOrEqual(1);
      expect(high.matchedBlockPairs).toBeGreaterThanOrEqual(med.matchedBlockPairs);
      expect(med.matchedBlockPairs).toBeGreaterThanOrEqual(low.matchedBlockPairs);
    });

    it("ignores matches closer than 24px and stays clean on non-repeating scenes", () => {
      const scene = makeNonRepeatingScene(180, 140);
      // Stamp two identical patches shifted by only (12, 8) -> distance 14.4px (< 24px threshold)
      stampRichPatch(scene, 50, 40, 28, 28, 0);
      stampRichPatch(scene, 62, 48, 28, 28, 0);

      const res = detectCloneRegions(scene, { sensitivity: "medium" });
      expect(res.clusterCount).toBe(0);
      expect(res.matchedBlockPairs).toBe(0);
    });

    it("bounds oversized inputs to <= 640px longest edge and completes within parallel CI budget", () => {
      const large = makeNonRepeatingScene(960, 720);
      stampRichPatch(large, 120, 100, 120, 120, 0);
      stampRichPatch(large, 520, 320, 120, 120, 0);
      const before = snapshotBytes(large);

      const t0 = performance.now();
      const res = detectCloneRegions(large, { sensitivity: "medium" });
      const elapsedMs = performance.now() - t0;

      expect(Math.max(res.analyzedWidth, res.analyzedHeight)).toBeLessThanOrEqual(
        CLONE_DETECT_MAX_EDGE,
      );
      expect(res.analyzedWidth).toBe(640);
      expect(res.analyzedHeight).toBe(480);
      expect(res.clusterCount).toBeGreaterThanOrEqual(1);
      // Generous upper bound avoids parallel CPU-contention flakes in CI while still catching algorithmic regressions.
      expect(elapsedMs).toBeLessThan(2_000);
      expect(bytesEqual(large.data, before)).toBe(true);
    });

    it("handles tiny (< 48px) and empty rasters cleanly", () => {
      const tiny = makeRaster(32, 32, (x, y) => [x * 7, y * 7, 120, 255]);
      const tinyRes = detectCloneRegions(tiny);
      expect(tinyRes.clusterCount).toBe(0);
      expect(tinyRes.summary).toContain("too small");

      const emptyRes = detectCloneRegions({
        width: 0,
        height: 0,
        data: new Uint8ClampedArray(0),
      });
      expect(emptyRes.clusterCount).toBe(0);
      expect(emptyRes.raster.width).toBe(1);
    });
  });

  describe("JPEG Ghost Quality Sweep", () => {
    it("verifies raw JPEG magic bytes rather than trusting MIME labels", () => {
      expect(isJpegMagicBytes(new Uint8Array([0xff, 0xd8, 0xff, 0xe0]))).toBe(true);
      expect(isJpegMagicBytes(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBe(false);
      expect(isJpegMagicBytes(new Uint8Array([0x52, 0x49, 0x46, 0x46]))).toBe(false);
      expect(isJpegMagicBytes(new Uint8Array([0xff, 0xd8]))).toBe(false);
    });

    it("computes dark ghost holes and high regionalVariance when a spliced region matches the test quality", () => {
      const width = 64;
      const height = 64;
      const original = makeRaster(width, height, () => [120, 120, 120, 255]);
      // Top-left quadrant has near-zero recompression delta (ghost hole), rest has delta 14
      const ghosted = makeRaster(width, height, (x, y) =>
        x < 32 && y < 32 ? [120, 120, 120, 255] : [134, 134, 134, 255],
      );
      // Uniform recompression delta across whole image
      const uniform = makeRaster(width, height, () => [130, 130, 130, 255]);

      const identicalFrame = computeJpegGhostFrame(original, original, 95);
      expect(identicalFrame.meanDiff).toBe(0);
      expect(identicalFrame.regionalVariance).toBe(0);

      const ghostFrame = computeJpegGhostFrame(original, ghosted, 75);
      const uniformFrame = computeJpegGhostFrame(original, uniform, 75);

      expect(ghostFrame.meanDiff).toBeCloseTo(10.5, 1);
      expect(ghostFrame.regionalVariance).toBeGreaterThan(0.15);
      expect(uniformFrame.regionalVariance).toBe(0);

      // Inside ghost quadrant (8, 8) should be darker in heatmap than surrounding area (48, 48)
      const inGhost = (8 * width + 8) * 4;
      const outside = (48 * width + 48) * 4;
      const ghostBright =
        ghostFrame.diffRaster.data[inGhost]! +
        ghostFrame.diffRaster.data[inGhost + 1]! +
        ghostFrame.diffRaster.data[inGhost + 2]!;
      const outsideBright =
        ghostFrame.diffRaster.data[outside]! +
        ghostFrame.diffRaster.data[outside + 1]! +
        ghostFrame.diffRaster.data[outside + 2]!;
      expect(ghostBright).toBeLessThan(outsideBright * 0.25);

      expect(selectMostUnevenGhostQuality([uniformFrame, ghostFrame, identicalFrame])).toBe(75);
    });

    it("skips non-JPEG blobs cleanly even if MIME type is spoofed as image/jpeg", async () => {
      const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);
      const spoofedBlob = new Blob([pngBytes], { type: "image/jpeg" });

      let reencodeCalled = false;
      const res = await computeJpegGhostSweep(spoofedBlob, {
        reencodeAndDecode: async (r) => {
          reencodeCalled = true;
          return r;
        },
      });

      expect(res.isJpeg).toBe(false);
      expect(res.frames).toEqual([]);
      expect(res.mostUnevenQuality).toBeNull();
      expect(reencodeCalled).toBe(false);
    });

    it("sweeps default Q45..Q95 bounded to <= 512px and identifies the most uneven ghost quality", async () => {
      const fakeJpegBytes = new Uint8Array([
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46,
      ]);
      const jpegBlob = new Blob([fakeJpegBytes], { type: "image/jpeg" });
      const beforeBytes = new Uint8Array(await jpegBlob.arrayBuffer());

      // Oversized decoded base (800x600) should be bounded to 512x384 before re-encoding
      const oversizedBase = makeRaster(800, 600, () => [128, 128, 128, 255]);
      const seenDims: Array<readonly [number, number]> = [];

      const res = await computeJpegGhostSweep(jpegBlob, {
        decodeBaseRaster: async () => oversizedBase,
        reencodeAndDecode: async (base, quality) => {
          seenDims.push([base.width, base.height]);
          // Simulate a Q65 spliced top-left quadrant inside a Q90 host JPEG:
          // At Q65 the spliced patch changes by ~0.5 while the host changes by ~9.
          // At other qualities both regions change more evenly.
          return makeRaster(base.width, base.height, (x, y) => {
            const inSplice = x < base.width / 2 && y < base.height / 2;
            const delta =
              quality === 65
                ? inSplice
                  ? 0
                  : 12
                : inSplice
                  ? Math.max(2, Math.round(Math.abs(quality - 65) * 0.25))
                  : Math.max(2, Math.round(Math.abs(quality - 90) * 0.25) + 4);
            const v = Math.min(255, 128 + delta);
            return [v, v, v, 255];
          });
        },
      });

      expect(res.isJpeg).toBe(true);
      expect(Math.max(res.width, res.height)).toBeLessThanOrEqual(JPEG_GHOST_MAX_EDGE);
      expect(res.width).toBe(512);
      expect(res.height).toBe(384);
      expect(res.frames.map((f) => f.quality)).toEqual([...DEFAULT_JPEG_GHOST_QUALITIES]);
      expect(seenDims.every(([w, h]) => w === 512 && h === 384)).toBe(true);
      expect(res.mostUnevenQuality).toBe(65);
      expect(res.summary).toContain("Q65");

      // Original blob bytes untouched
      const afterBytes = new Uint8Array(await jpegBlob.arrayBuffer());
      expect(afterBytes).toEqual(beforeBytes);
    });

    it("aborts cleanly with AbortError when signal is cancelled", async () => {
      const fakeJpegBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);
      const jpegBlob = new Blob([fakeJpegBytes], { type: "image/jpeg" });

      const preAborted = new AbortController();
      preAborted.abort();
      await expect(
        computeJpegGhostSweep(jpegBlob, { signal: preAborted.signal }),
      ).rejects.toMatchObject({ name: "AbortError" });

      const midController = new AbortController();
      await expect(
        computeJpegGhostSweep(jpegBlob, {
          signal: midController.signal,
          decodeBaseRaster: async () => makeRaster(64, 64, () => [100, 100, 100, 255]),
          reencodeAndDecode: async (base, quality) => {
            if (quality >= 55) midController.abort();
            return base;
          },
        }),
      ).rejects.toMatchObject({ name: "AbortError" });
    });
  });
});
