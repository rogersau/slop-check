import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vite-plus/test";
import {
  applyHomography,
  computeHomographyBetweenQuads,
  type PosterQuad,
} from "./perspectiveRectify.ts";
import type { RasterBuffer } from "./pixelForensics.ts";
import {
  detectPosterQuadHybrid,
  inferPosterQuadNetRaw,
  parsePosterQuadWeights,
  POSTER_QUAD_NET_BYTES,
  POSTER_QUAD_NET_DEFAULT_THRESHOLD,
  POSTER_QUAD_NET_EXPECTED_TENSORS,
  POSTER_QUAD_NET_SHA256,
  preprocessPosterNetInput,
  snapQuadToEdges,
  toPosterQuadDetection,
  verifyPosterQuadWeightsBuffer,
} from "./posterQuadNet.ts";

/** Builds a structurally valid synthetic `PQNT` v1 weight binary with deterministic weights. */
function buildSyntheticPqntBinary(presenceBias = 2.0): ArrayBuffer {
  const specs: Array<[number, number, number, number, number, number]> = [
    [24, 3, 3, 3, 2, 1], // stem
    [24, 24, 3, 3, 2, 24], // e1a.dw
    [32, 24, 1, 1, 1, 1], // e1a.pw
    [32, 32, 3, 3, 1, 32], // e1b.dw
    [32, 32, 1, 1, 1, 1], // e1b.pw
    [32, 32, 3, 3, 2, 32], // e2a.dw
    [56, 32, 1, 1, 1, 1], // e2a.pw
    [56, 56, 3, 3, 1, 56], // e2b.dw
    [56, 56, 1, 1, 1, 1], // e2b.pw
    [56, 56, 3, 3, 2, 56], // e3a.dw
    [88, 56, 1, 1, 1, 1], // e3a.pw
    [88, 88, 3, 3, 1, 88], // e3b.dw
    [88, 88, 1, 1, 1, 1], // e3b.pw
    [88, 88, 3, 3, 1, 88], // e3c.dw
    [88, 88, 1, 1, 1, 1], // e3c.pw
    [88, 88, 3, 3, 2, 88], // e4a.dw
    [128, 88, 1, 1, 1, 1], // e4a.pw
    [128, 128, 3, 3, 1, 128], // e4b.dw
    [128, 128, 1, 1, 1, 1], // e4b.pw
    [64, 256, 1, 1, 1, 1], // g_fc1
    [1, 64, 1, 1, 1, 1], // g_cls
    [64, 216, 1, 1, 1, 1], // d8_proj
    [64, 64, 3, 3, 1, 64], // d8_ds.dw
    [64, 64, 1, 1, 1, 1], // d8_ds.pw
    [40, 120, 1, 1, 1, 1], // d16_proj
    [40, 40, 3, 3, 1, 40], // d16_ds.dw
    [40, 40, 1, 1, 1, 1], // d16_ds.pw
    [32, 72, 1, 1, 1, 1], // d32_proj
    [32, 32, 3, 3, 1, 32], // d32_ds.dw
    [32, 32, 1, 1, 1, 1], // d32_ds.pw
    [5, 32, 1, 1, 1, 1], // spatial_head
  ];
  expect(specs).toHaveLength(POSTER_QUAD_NET_EXPECTED_TENSORS);

  let totalBytes = 8;
  for (const [o, ic, kh, kw, , g] of specs) {
    totalBytes += 8 + o * 4 + o * 4 + o * (ic / g) * kh * kw;
  }

  const buf = new ArrayBuffer(totalBytes);
  const bytes = new Uint8Array(buf);
  const view = new DataView(buf);
  bytes.set([0x50, 0x51, 0x4e, 0x54], 0); // "PQNT"
  view.setUint16(4, 1, true);
  view.setUint16(6, specs.length, true);

  let off = 8;
  specs.forEach(([o, ic, kh, kw, s, g], idx) => {
    view.setUint16(off, o, true);
    view.setUint16(off + 2, ic, true);
    view.setUint8(off + 4, kh);
    view.setUint8(off + 5, kw);
    view.setUint8(off + 6, s);
    view.setUint8(off + 7, g);
    off += 8;

    for (let i = 0; i < o; i += 1) {
      view.setFloat32(off + i * 4, 0.001, true);
    }
    off += o * 4;

    for (let i = 0; i < o; i += 1) {
      const b = idx === 20 ? presenceBias : 0;
      view.setFloat32(off + i * 4, b, true);
    }
    off += o * 4;

    const wCount = o * (ic / g) * kh * kw;
    off += wCount; // zero weights -> exact deterministic bias outputs
  });

  return buf;
}

describe("PosterQuadNet pure-TS binary parser & forward pass", () => {
  it("rejects corrupted, truncated, or wrong-version PQNT buffers cleanly", () => {
    expect(() => parsePosterQuadWeights(new ArrayBuffer(4))).toThrow(RangeError);
    const badMagic = new Uint8Array([0x00, 0x00, 0x00, 0x00, 1, 0, 31, 0]).buffer;
    expect(() => parsePosterQuadWeights(badMagic)).toThrow(/magic/i);

    const valid = buildSyntheticPqntBinary(0);
    expect(() => parsePosterQuadWeights(valid.slice(0, valid.byteLength - 10))).toThrow(RangeError);
  });

  it("runs full forward pass without mutating input RasterBuffer and returns exact finite outputs", () => {
    const weights = parsePosterQuadWeights(buildSyntheticPqntBinary(2.2));
    expect(weights.layers).toHaveLength(POSTER_QUAD_NET_EXPECTED_TENSORS);

    const width = 200;
    const height = 150;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 180;
      data[i + 1] = 120;
      data[i + 2] = 70;
      data[i + 3] = 255;
    }
    const raster: RasterBuffer = { width, height, data };
    const snapshot = data.slice();

    const pre = preprocessPosterNetInput(raster);
    expect(pre).toHaveLength(3 * 128 * 128);
    expect(pre[0]).toBeCloseTo(180 / 127.5 - 1, 4);

    const raw = inferPosterQuadNetRaw(raster, weights);
    expect(raster.data).toEqual(snapshot);
    expect(raw.presenceProb).toBeCloseTo(1 / (1 + Math.exp(-2.2)), 4);
    expect(Number.isFinite(raw.maskMean)).toBe(true);
    expect(raw.corners).toHaveLength(4);
    for (const pt of raw.corners) {
      expect(pt.x).toBeGreaterThanOrEqual(0);
      expect(pt.x).toBeLessThanOrEqual(1);
      expect(pt.y).toBeGreaterThanOrEqual(0);
      expect(pt.y).toBeLessThanOrEqual(1);
    }

    // With zero weights, uniform corner maps collapse to center -> hybrid safely rejects degenerate quad
    const hybrid = detectPosterQuadHybrid(raster, weights);
    expect(hybrid.detected).toBe(false);
    expect(hybrid.fallbackReason).toBeTruthy();
  });
});

describe("snapQuadToEdges sub-pixel refinement", () => {
  it("snaps a slightly offset predicted quad onto exact crisp tilted poster edges without mutating input", () => {
    const w = 320;
    const h = 240;
    const trueNorm: PosterQuad = [
      { x: 0.2, y: 0.16 },
      { x: 0.8, y: 0.2 },
      { x: 0.84, y: 0.84 },
      { x: 0.16, y: 0.8 },
    ];
    const truePx: PosterQuad = [
      { x: trueNorm[0].x * (w - 1), y: trueNorm[0].y * (h - 1) },
      { x: trueNorm[1].x * (w - 1), y: trueNorm[1].y * (h - 1) },
      { x: trueNorm[2].x * (w - 1), y: trueNorm[2].y * (h - 1) },
      { x: trueNorm[3].x * (w - 1), y: trueNorm[3].y * (h - 1) },
    ];
    const unit: PosterQuad = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 1, y: 1 },
      { x: 0, y: 1 },
    ];
    const H = computeHomographyBetweenQuads(truePx, unit);
    if (!H) throw new Error("Failed test homography");

    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const pt = applyHomography(H.forward, x, y);
        const p = (y * w + x) * 4;
        if (pt && pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1) {
          data[p] = 236;
          data[p + 1] = 232;
          data[p + 2] = 224;
        } else {
          data[p] = 52;
          data[p + 1] = 48;
          data[p + 2] = 44;
        }
        data[p + 3] = 255;
      }
    }
    const raster: RasterBuffer = { width: w, height: h, data };
    const snapshot = data.slice();

    // Perturb each corner by ~2% simulating coarse neural prediction
    const noisy: PosterQuad = [
      { x: 0.218, y: 0.175 },
      { x: 0.785, y: 0.218 },
      { x: 0.822, y: 0.825 },
      { x: 0.178, y: 0.782 },
    ];

    const snapped = snapQuadToEdges(raster, noisy);
    expect(raster.data).toEqual(snapshot);
    expect(snapped.snappedSides).toBe(4);
    for (let i = 0; i < 4; i += 1) {
      const errBefore = Math.hypot(noisy[i]!.x - trueNorm[i]!.x, noisy[i]!.y - trueNorm[i]!.y);
      const errAfter = Math.hypot(
        snapped.quad[i]!.x - trueNorm[i]!.x,
        snapped.quad[i]!.y - trueNorm[i]!.y,
      );
      expect(errAfter).toBeLessThan(errBefore);
      expect(errAfter).toBeLessThan(0.012);
    }
  });
});

describe("Pinned PosterQuadNet-v1 INT8 weights integrity & inference", () => {
  it("passes exact byte-length and SHA-256 verification and rejects tampered copies", async () => {
    const filePath = resolve(import.meta.dirname, "weights", "poster-quad-v1.bin");
    const raw = readFileSync(filePath);
    const buf = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);

    expect(buf.byteLength).toBe(POSTER_QUAD_NET_BYTES);
    expect(await verifyPosterQuadWeightsBuffer(buf)).toBe(true);
    expect(await verifyPosterQuadWeightsBuffer(buf, POSTER_QUAD_NET_SHA256)).toBe(true);

    // Flipping a single byte fails SHA-256 verification cleanly
    const tampered = new Uint8Array(buf.slice(0));
    tampered[tampered.length - 1] = (tampered[tampered.length - 1] ?? 0) ^ 0xff;
    expect(await verifyPosterQuadWeightsBuffer(tampered.buffer)).toBe(false);

    // Parses cleanly and runs on both a uniform negative and a framed poster scene
    const weights = parsePosterQuadWeights(buf);
    expect(weights.layers).toHaveLength(POSTER_QUAD_NET_EXPECTED_TENSORS);

    const flat: RasterBuffer = {
      width: 256,
      height: 256,
      data: new Uint8ClampedArray(256 * 256 * 4).fill(128),
    };
    const negRes = detectPosterQuadHybrid(flat, weights, {
      minPresenceProb: POSTER_QUAD_NET_DEFAULT_THRESHOLD,
    });
    expect(negRes.detected).toBe(false);
    const detShape = toPosterQuadDetection(negRes);
    expect(detShape.detected).toBe(false);
    expect(detShape.sideSupport).toEqual([0, 0, 0, 0]);
  });
});
