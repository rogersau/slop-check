import { describe, expect, it } from "vite-plus/test";
import {
  centerCropRgb,
  computeShortestEdgeDimensions,
  preprocessRgbaToNchw,
  resampleRgbaToRgb,
  rgbToNchwFloat32,
} from "./imageResample";

function makeSolidRgba(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
  a = 255,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = a;
  }
  return out;
}

describe("imageResample (Pillow-parity preprocessing)", () => {
  it("preserves exact RGB values and dimensions on 1:1 identity resize across all kernels", () => {
    const rgba = new Uint8ClampedArray([
      10, 20, 30, 255, 40, 50, 60, 128, 70, 80, 90, 0, 200, 210, 220, 255,
    ]);
    for (const method of ["bilinear", "bicubic", "lanczos"] as const) {
      const rgb = resampleRgbaToRgb(rgba, 2, 2, 2, 2, method);
      expect(Array.from(rgb)).toEqual([10, 20, 30, 40, 50, 60, 70, 80, 90, 200, 210, 220]);
    }
  });

  it("preserves constant images without ringing or edge darkening (partition of unity)", () => {
    const rgba = makeSolidRgba(17, 13, 37, 149, 241, 255);
    for (const method of ["bilinear", "bicubic", "lanczos"] as const) {
      for (const [dw, dh] of [
        [7, 5],
        [32, 29],
        [1, 1],
      ] as const) {
        const rgb = resampleRgbaToRgb(rgba, 17, 13, dw, dh, method);
        expect(rgb.length).toBe(dw * dh * 3);
        for (let i = 0; i < dw * dh; i++) {
          expect(rgb[i * 3]).toBe(37);
          expect(rgb[i * 3 + 1]).toBe(149);
          expect(rgb[i * 3 + 2]).toBe(241);
        }
      }
    }
  });

  it("matches Pillow bilinear ramp linearity and edge clamping", () => {
    // 2x1 horizontal ramp [0, 200] upsampled to 4x1 -> Pillow pixel centers at 0.25, 0.75, 1.25, 1.75
    // Expected: [0 (clamped), 50 (0.75*0 + 0.25*200), 150 (0.25*0 + 0.75*200), 200 (clamped)]
    const rgba = new Uint8ClampedArray([0, 0, 0, 255, 200, 100, 40, 255]);
    const rgb = resampleRgbaToRgb(rgba, 2, 1, 4, 1, "bilinear");
    expect(Array.from(rgb)).toEqual([0, 0, 0, 50, 25, 10, 150, 75, 30, 200, 100, 40]);

    // 4x1 linear ramp [0, 60, 120, 180] downsampled to 2x1:
    // Pillow widens the bilinear triangle kernel by scale=2 (support=2), giving weights
    // [3/7, 3/7, 1/7] on pixels [0,1,2] -> 300/7 ≈ 43 and [1/7, 3/7, 3/7] on [1,2,3] -> 960/7 ≈ 137.
    const ramp = new Uint8ClampedArray([
      0, 0, 0, 255, 60, 60, 60, 255, 120, 120, 120, 255, 180, 180, 180, 255,
    ]);
    const down = resampleRgbaToRgb(ramp, 4, 1, 2, 1, "bilinear");
    expect(Array.from(down)).toEqual([43, 43, 43, 137, 137, 137]);
  });

  it("clamps bicubic/lanczos overshoot strictly within [0, 255]", () => {
    // High-contrast step edge that induces negative filter lobes in bicubic/lanczos
    const w = 16;
    const h = 4;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const val = x < 8 ? 0 : 255;
        const i = (y * w + x) * 4;
        rgba[i] = val;
        rgba[i + 1] = val;
        rgba[i + 2] = val;
        rgba[i + 3] = 255;
      }
    }
    for (const method of ["bicubic", "lanczos"] as const) {
      const rgb = resampleRgbaToRgb(rgba, w, h, 32, 8, method);
      expect(rgb.length).toBe(32 * 8 * 3);
      for (const byte of rgb) {
        expect(byte).toBeGreaterThanOrEqual(0);
        expect(byte).toBeLessThanOrEqual(255);
      }
      // Deep inside the black and white regions must stay at 0 and 255.
      expect(rgb[0]).toBe(0);
      expect(rgb[(32 - 1) * 3]).toBe(255);
    }
  });

  it("keeps RGB channels strictly separated with exact NCHW layout and normalization", () => {
    // 2x2 image where R, G, B have distinct patterns
    const rgb = new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 64, 32]);
    const mean: [number, number, number] = [0.485, 0.456, 0.406];
    const std: [number, number, number] = [0.229, 0.224, 0.225];
    const rescaleFactor = 1 / 255;
    const tensor = rgbToNchwFloat32(rgb, 2, 2, { rescaleFactor, mean, std });

    expect(tensor.length).toBe(12);
    // R plane (indices 0..3): [255, 0, 0, 128]
    expect(tensor[0]).toBeCloseTo((1 - mean[0]) / std[0], 5);
    expect(tensor[1]).toBeCloseTo((0 - mean[0]) / std[0], 5);
    expect(tensor[2]).toBeCloseTo((0 - mean[0]) / std[0], 5);
    expect(tensor[3]).toBeCloseTo((128 / 255 - mean[0]) / std[0], 5);
    // G plane (indices 4..7): [0, 255, 0, 64]
    expect(tensor[4]).toBeCloseTo((0 - mean[1]) / std[1], 5);
    expect(tensor[5]).toBeCloseTo((1 - mean[1]) / std[1], 5);
    expect(tensor[6]).toBeCloseTo((0 - mean[1]) / std[1], 5);
    expect(tensor[7]).toBeCloseTo((64 / 255 - mean[1]) / std[1], 5);
    // B plane (indices 8..11): [0, 0, 255, 32]
    expect(tensor[8]).toBeCloseTo((0 - mean[2]) / std[2], 5);
    expect(tensor[9]).toBeCloseTo((0 - mean[2]) / std[2], 5);
    expect(tensor[10]).toBeCloseTo((1 - mean[2]) / std[2], 5);
    expect(tensor[11]).toBeCloseTo((32 / 255 - mean[2]) / std[2], 5);
  });

  it("computes shortest-edge resize dimensions and center crop accurately", () => {
    expect(computeShortestEdgeDimensions(1024, 512, 440)).toEqual({ width: 880, height: 440 });
    expect(computeShortestEdgeDimensions(512, 1024, 440)).toEqual({ width: 440, height: 880 });
    expect(computeShortestEdgeDimensions(440, 600, 440)).toEqual({ width: 440, height: 600 });

    // 4x4 RGB with unique values per pixel -> 2x2 center crop picks rows 1..2, cols 1..2
    const rgb = new Uint8Array(4 * 4 * 3);
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const i = (y * 4 + x) * 3;
        rgb[i] = y * 10 + x;
        rgb[i + 1] = 100 + y * 10 + x;
        rgb[i + 2] = 200 + y * 10 + x;
      }
    }
    const cropped = centerCropRgb(rgb, 4, 4, 2, 2);
    expect(Array.from(cropped)).toEqual([11, 111, 211, 12, 112, 212, 21, 121, 221, 22, 122, 222]);
  });

  it("runs full shortest-edge + center-crop preprocessing pipeline to [1, 3, H, W]", () => {
    const rgba = makeSolidRgba(160, 80, 128, 128, 128, 255);
    const result = preprocessRgbaToNchw(rgba, 160, 80, {
      resize: { kind: "shortest-edge", shortestEdge: 44, cropWidth: 38, cropHeight: 38 },
      resample: "bicubic",
      rescaleFactor: 1 / 255,
      mean: [0.5, 0.5, 0.5],
      std: [0.5, 0.5, 0.5],
    });
    expect(result.resizedWidth).toBe(88);
    expect(result.resizedHeight).toBe(44);
    expect(result.dims).toEqual([1, 3, 38, 38]);
    expect(result.data.length).toBe(3 * 38 * 38);
    const expected = (128 / 255 - 0.5) / 0.5;
    expect(result.data[0]).toBeCloseTo(expected, 5);
    expect(result.data[result.data.length - 1]).toBeCloseTo(expected, 5);
  });

  it("rejects invalid dimensions or truncated pixel buffers", () => {
    expect(() => resampleRgbaToRgb(new Uint8Array(4), 0, 1, 1, 1)).toThrow(RangeError);
    expect(() => resampleRgbaToRgb(new Uint8Array(4), 2, 2, 1, 1)).toThrow(RangeError);
    expect(() => centerCropRgb(new Uint8Array(3), 2, 2, 1, 1)).toThrow(RangeError);
    expect(() =>
      rgbToNchwFloat32(new Uint8Array(3), 2, 2, {
        rescaleFactor: 1 / 255,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
      }),
    ).toThrow(RangeError);
  });
});
