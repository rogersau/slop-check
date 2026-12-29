import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vite-plus/test";
import { ImageFingerprint } from "../app/ImageFingerprint";
import {
  classifyPerceptualSimilarity,
  computeDHash64,
  computePerceptualHashesFromBlob,
  computePerceptualHashesFromRgba,
  computePerceptualHashesFromUrl,
  computePHash64,
  hammingDistanceHex,
  rgbaToLuma,
} from "./perceptualHash";

function makeSyntheticSceneRgba(
  width: number,
  height: number,
  variant: "base" | "brighter" | "noisy" | "inverted" | "different" | "transparent",
): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const ny = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x += 1) {
      const nx = x / Math.max(1, width - 1);
      let luma: number;
      if (variant === "different") {
        // Distinct high-contrast geometric pattern with opposite layout
        const ring = Math.hypot(nx - 0.72, ny - 0.25);
        luma =
          120 +
          70 * Math.cos(nx * Math.PI * 5.2 - ny * Math.PI * 2.7) +
          (ring < 0.22 ? 60 : -45) +
          (ny > 0.65 ? 50 : -20);
      } else {
        // Smooth asymmetric photographic-like scene: bright upper-left sun, diagonal hill, dark lower-right
        const sun = Math.exp(-(((nx - 0.24) ** 2 + (ny - 0.22) ** 2) / 0.05)) * 120;
        const hill = ny > 0.55 + 0.14 * Math.sin(nx * Math.PI * 2.2) ? -65 : 25;
        const wave = 35 * Math.sin(nx * Math.PI * 3.1) * Math.cos(ny * Math.PI * 1.9);
        luma = 110 + sun + hill + wave;
      }

      if (variant === "brighter") {
        luma = luma * 0.85 + 24;
      } else if (variant === "noisy") {
        // Deterministic light compression-like perturbation
        const jitter = ((x * 37 + y * 17) % 11) - 5;
        luma += jitter;
      } else if (variant === "inverted") {
        luma = 255 - luma;
      }

      const clamped = Math.max(0, Math.min(255, Math.round(luma)));
      const idx = (y * width + x) * 4;
      data[idx] = clamped;
      data[idx + 1] = clamped;
      data[idx + 2] = clamped;
      data[idx + 3] = variant === "transparent" && nx < 0.15 && ny < 0.15 ? 0 : 255;
    }
  }
  return data;
}

describe("perceptualHash", () => {
  it("computes deterministic 16-char hex pHash and dHash with 0 distance for identical inputs", () => {
    const rgba = makeSyntheticSceneRgba(128, 96, "base");
    const first = computePerceptualHashesFromRgba(rgba, 128, 96);
    const second = computePerceptualHashesFromRgba(rgba, 128, 96);

    expect(first.pHash).toMatch(/^[0-9a-f]{16}$/);
    expect(first.dHash).toMatch(/^[0-9a-f]{16}$/);
    expect(first).toEqual(second);
    expect(hammingDistanceHex(first.pHash, second.pHash)).toBe(0);
    expect(hammingDistanceHex(first.dHash, second.dHash)).toBe(0);
  });

  it("stays exact across additive brightness shifts and positive contrast scaling on pHash (DC excluded)", () => {
    const baseLuma = new Float32Array(32 * 32);
    const shiftedLuma = new Float32Array(32 * 32);
    const scaledLuma = new Float32Array(32 * 32);
    for (let y = 0; y < 32; y += 1) {
      for (let x = 0; x < 32; x += 1) {
        const val =
          80 +
          30 * Math.sin((x / 31) * Math.PI * 2.5) +
          25 * Math.cos((y / 31) * Math.PI * 1.8) +
          (x > 16 && y < 14 ? 20 : -10);
        const i = y * 32 + x;
        baseLuma[i] = val;
        shiftedLuma[i] = val + 45;
        scaledLuma[i] = val * 1.4;
      }
    }

    const hBase = computePHash64(baseLuma);
    const hShifted = computePHash64(shiftedLuma);
    const hScaled = computePHash64(scaledLuma);

    expect(hShifted).toBe(hBase);
    expect(hScaled).toBe(hBase);
    expect(hammingDistanceHex(hBase, hShifted)).toBe(0);
  });

  it("stays close across resizing, light noise, and brightness adjustments", () => {
    const orig = makeSyntheticSceneRgba(160, 120, "base");
    const resized = makeSyntheticSceneRgba(64, 48, "base");
    const noisy = makeSyntheticSceneRgba(160, 120, "noisy");
    const brighter = makeSyntheticSceneRgba(160, 120, "brighter");

    const hOrig = computePerceptualHashesFromRgba(orig, 160, 120);
    const hResized = computePerceptualHashesFromRgba(resized, 64, 48);
    const hNoisy = computePerceptualHashesFromRgba(noisy, 160, 120);
    const hBright = computePerceptualHashesFromRgba(brighter, 160, 120);

    expect(hammingDistanceHex(hOrig.pHash, hResized.pHash)).toBeLessThanOrEqual(4);
    expect(hammingDistanceHex(hOrig.dHash, hResized.dHash)).toBeLessThanOrEqual(4);
    expect(hammingDistanceHex(hOrig.pHash, hNoisy.pHash)).toBeLessThanOrEqual(4);
    expect(hammingDistanceHex(hOrig.pHash, hBright.pHash)).toBeLessThanOrEqual(4);

    const cls = classifyPerceptualSimilarity(
      hammingDistanceHex(hOrig.pHash, hResized.pHash),
      hammingDistanceHex(hOrig.dHash, hResized.dHash),
    );
    expect(cls.band).toBe("near-identical");
  });

  it("separates distinct scenes and inverted images cleanly", () => {
    const base = computePerceptualHashesFromRgba(makeSyntheticSceneRgba(128, 96, "base"), 128, 96);
    const diff = computePerceptualHashesFromRgba(
      makeSyntheticSceneRgba(128, 96, "different"),
      128,
      96,
    );
    const inv = computePerceptualHashesFromRgba(
      makeSyntheticSceneRgba(128, 96, "inverted"),
      128,
      96,
    );

    expect(hammingDistanceHex(base.pHash, diff.pHash)).toBeGreaterThanOrEqual(20);
    expect(hammingDistanceHex(base.pHash, inv.pHash)).toBeGreaterThanOrEqual(48);
    expect(hammingDistanceHex(base.dHash, inv.dHash)).toBeGreaterThanOrEqual(48);
  });

  it("handles flat uniform images and pure horizontal/vertical gradients deterministically", () => {
    const flat0 = new Float32Array(32 * 32).fill(0);
    const flat128 = new Float32Array(32 * 32).fill(128);
    expect(computePHash64(flat0)).toBe("0000000000000000");
    expect(computePHash64(flat128)).toBe("0000000000000000");

    const dFlat = new Float32Array(9 * 8).fill(200);
    expect(computeDHash64(dFlat)).toBe("0000000000000000");

    // Strictly decreasing left-to-right gradient -> all 1s
    const dDec = new Float32Array(9 * 8);
    const dInc = new Float32Array(9 * 8);
    for (let y = 0; y < 8; y += 1) {
      for (let x = 0; x < 9; x += 1) {
        dDec[y * 9 + x] = 200 - x * 20;
        dInc[y * 9 + x] = 20 + x * 20;
      }
    }
    expect(computeDHash64(dDec)).toBe("ffffffffffffffff");
    expect(computeDHash64(dInc)).toBe("0000000000000000");
    expect(hammingDistanceHex(computeDHash64(dDec), computeDHash64(dInc))).toBe(64);

    // Pure horizontal vs pure vertical 32x32 gradients produce distinct non-zero pHashes
    const hGrad = new Float32Array(32 * 32);
    const vGrad = new Float32Array(32 * 32);
    for (let y = 0; y < 32; y += 1) {
      for (let x = 0; x < 32; x += 1) {
        hGrad[y * 32 + x] = x * 8;
        vGrad[y * 32 + x] = y * 8;
      }
    }
    const phH = computePHash64(hGrad);
    const phV = computePHash64(vGrad);
    expect(phH).not.toBe("0000000000000000");
    expect(phV).not.toBe("0000000000000000");
    expect(phH).not.toBe(phV);
  });

  it("computes exact Hamming distances and validates inputs", () => {
    expect(hammingDistanceHex("0000000000000000", "ffffffffffffffff")).toBe(64);
    expect(hammingDistanceHex("0000000000000000", "0000000000000001")).toBe(1);
    expect(hammingDistanceHex("F0A50123456789AB", "f0a50123456789ab")).toBe(0);
    expect(hammingDistanceHex("a5a5a5a5a5a5a5a5", "5a5a5a5a5a5a5a5a")).toBe(64);

    expect(() => hammingDistanceHex("abcd", "ab")).toThrow(RangeError);
    expect(() => hammingDistanceHex("zzzzzzzzzzzzzzzz", "0000000000000000")).toThrow(RangeError);
    expect(() => computePHash64(new Float32Array(10))).toThrow(RangeError);
    expect(() => computeDHash64(new Float32Array(10))).toThrow(RangeError);
  });

  it("classifies perceptual similarity bands as heuristic visual clues with crop/rotation caveats", () => {
    const near = classifyPerceptualSimilarity(2, 3);
    expect(near.band).toBe("near-identical");
    expect(near.label).toMatch(/heuristic/i);
    expect(near.detail).toMatch(/crops|rotations/i);
    expect(near.detail).not.toMatch(/%/);

    const sim = classifyPerceptualSimilarity(8, 10);
    expect(sim.band).toBe("similar");
    expect(sim.detail).toMatch(/heuristic/i);
    expect(sim.detail).toMatch(/crops|rotations/i);

    const partial = classifyPerceptualSimilarity(16, 17);
    expect(partial.band).toBe("partial");
    expect(partial.detail).toMatch(/crops|rotations/i);

    const diff = classifyPerceptualSimilarity(30, 32);
    expect(diff.band).toBe("different");
    expect(diff.detail).toMatch(/crops|rotations/i);

    // High pHash distance must not be falsely promoted by low dHash alone
    expect(classifyPerceptualSimilarity(28, 3).band).toBe("different");
  });

  it("composites alpha over white cleanly and safely returns null for non-local URLs / headless blob decode", async () => {
    const transparentPixel = new Uint8ClampedArray([0, 0, 0, 0]);
    expect(rgbaToLuma(transparentPixel, 1, 1)[0]).toBeCloseTo(255, 2);

    // Never fetch remote URLs
    expect(await computePerceptualHashesFromUrl("https://example.com/image.png")).toBeNull();
    expect(await computePerceptualHashesFromUrl("//example.com/image.png")).toBeNull();

    // Empty blob returns null safely
    expect(await computePerceptualHashesFromBlob(new Blob([]))).toBeNull();
  });

  it("preserves exact SHA-256 E2E selectors in ImageFingerprint when optional blob is passed", () => {
    const sha = "a".repeat(64);
    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" });

    const htmlWithBlob = renderToStaticMarkup(
      createElement(ImageFingerprint, { hash: sha, unavailable: false, blob }),
    );

    // Exact E2E selectors preserved
    expect(htmlWithBlob).toContain("Digital fingerprint · SHA-256");
    expect(htmlWithBlob).toContain("Copy fingerprint");
    expect(htmlWithBlob).toContain("Compare with a report fingerprint");
    expect(htmlWithBlob).toContain("Compare fingerprints");
    expect(htmlWithBlob).toContain("Visual fingerprint (pHash)");

    // CRITICAL E2E invariant: strictly ONE <code> element inside .image-fingerprint (SHA-256 only!)
    const codeMatches = htmlWithBlob.match(/<code\b/g) ?? [];
    expect(codeMatches).toHaveLength(1);
    expect(htmlWithBlob).toContain(`<code>${sha}</code>`);
    // CSP invariant: zero inline styles or <style> tags
    expect(htmlWithBlob).not.toMatch(/\sstyle=/i);
    expect(htmlWithBlob).not.toMatch(/<style\b/i);

    // Backward compatible when blob is omitted
    const htmlWithoutBlob = renderToStaticMarkup(
      createElement(ImageFingerprint, { hash: sha, unavailable: false }),
    );
    expect(htmlWithoutBlob).not.toContain("Visual fingerprint (pHash)");
  });
});
