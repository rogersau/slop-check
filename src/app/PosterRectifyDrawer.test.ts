import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import {
  FULL_FRAME_QUAD,
  rectifyPosterRegion,
  type PosterQuad,
} from "../analysis/perspectiveRectify";
import type { RasterBuffer } from "../analysis/pixelForensics";
import {
  CENTER_ARTWORK_QUAD,
  clampNormalizedPoint,
  defaultDescreenChecked,
  moveQuadCorner,
  nudgeQuadCorner,
  PosterRectifyDrawer,
  QUAD_NUDGE_SHIFT_STEP,
  QUAD_NUDGE_STEP,
  resolveInitialDrawerQuad,
  validateDrawerQuad,
  type PosterRectifyDrawerProps,
} from "./PosterRectifyDrawer";

function makeTestProps(
  overrides: Partial<PosterRectifyDrawerProps> = {},
): PosterRectifyDrawerProps {
  return {
    originalUrl: "blob:https://slopcheck.example/test-poster",
    blob: new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: "image/jpeg" }),
    onScanRectified: vi.fn(),
    onClose: vi.fn(),
    ...overrides,
  };
}

function renderDrawer(overrides: Partial<PosterRectifyDrawerProps> = {}): string {
  return renderToStaticMarkup(createElement(PosterRectifyDrawer, makeTestProps(overrides)));
}

describe("PosterRectifyDrawer pure quad & default helpers", () => {
  it("clamps coordinates safely into [0, 1] and guards non-finite inputs", () => {
    expect(clampNormalizedPoint({ x: -0.25, y: 1.4 })).toEqual({ x: 0, y: 1 });
    expect(clampNormalizedPoint({ x: Number.NaN, y: Number.POSITIVE_INFINITY })).toEqual({
      x: 0,
      y: 0,
    });
    expect(clampNormalizedPoint({ x: 0.123456, y: 0.876543 })).toEqual({
      x: 0.1235,
      y: 0.8765,
    });
  });

  it("nudges all 4 corners by 1% on Arrow keys and 5% with Shift without mutating input", () => {
    expect(QUAD_NUDGE_STEP).toBe(0.01);
    expect(QUAD_NUDGE_SHIFT_STEP).toBe(0.05);

    const start: PosterQuad = [
      { x: 0.2, y: 0.2 },
      { x: 0.8, y: 0.2 },
      { x: 0.8, y: 0.8 },
      { x: 0.2, y: 0.8 },
    ];
    const snapshot = structuredClone(start);

    const rightFine = nudgeQuadCorner(start, 0, "ArrowRight", false);
    expect(rightFine?.accepted).toBe(true);
    expect(rightFine?.quad[0]).toEqual({ x: 0.21, y: 0.2 });

    const upFine = nudgeQuadCorner(start, 1, "ArrowUp", false);
    expect(upFine?.accepted).toBe(true);
    expect(upFine?.quad[1]).toEqual({ x: 0.8, y: 0.19 });

    const downCoarse = nudgeQuadCorner(start, 2, "ArrowDown", true);
    expect(downCoarse?.accepted).toBe(true);
    expect(downCoarse?.quad[2]).toEqual({ x: 0.8, y: 0.85 });

    const leftCoarse = nudgeQuadCorner(start, 3, "ArrowLeft", true);
    expect(leftCoarse?.accepted).toBe(true);
    expect(leftCoarse?.quad[3]).toEqual({ x: 0.15, y: 0.8 });

    // Edge clamping stays safely in [0, 1]
    const clampedTopLeft = nudgeQuadCorner(FULL_FRAME_QUAD, 0, "ArrowLeft", true);
    expect(clampedTopLeft?.accepted).toBe(true);
    expect(clampedTopLeft?.quad[0]).toEqual({ x: 0, y: 0 });

    const clampedBottomRight = nudgeQuadCorner(FULL_FRAME_QUAD, 2, "ArrowRight", true);
    expect(clampedBottomRight?.accepted).toBe(true);
    expect(clampedBottomRight?.quad[2]).toEqual({ x: 1, y: 1 });

    // Non-arrow keys are ignored
    expect(nudgeQuadCorner(start, 0, "Enter", false)).toBeNull();
    expect(nudgeQuadCorner(start, 0, "Tab", false)).toBeNull();

    // Original input quad was never mutated
    expect(start).toEqual(snapshot);
  });

  it("rejects concave, self-intersecting, reversed, and tiny collapsed quads with plain-English feedback", () => {
    // Drag TL past the TR-BL diagonal -> concave / reflex
    const concave = moveQuadCorner(CENTER_ARTWORK_QUAD, 0, { x: 0.72, y: 0.72 });
    expect(concave.accepted).toBe(false);
    expect(concave.quad).toEqual(CENTER_ARTWORK_QUAD);
    expect(concave.feedback).toMatch(/cross or fold inward/i);

    // Drag TL past TR -> self-intersecting bowtie
    const bowtie = moveQuadCorner(CENTER_ARTWORK_QUAD, 0, { x: 0.95, y: 0.12 });
    expect(bowtie.accepted).toBe(false);
    expect(bowtie.quad).toEqual(CENTER_ARTWORK_QUAD);
    expect(bowtie.feedback).toBeTruthy();

    // Counter-clockwise flipped quad
    const ccwQuad: PosterQuad = [
      { x: 0.88, y: 0.12 },
      { x: 0.12, y: 0.12 },
      { x: 0.12, y: 0.88 },
      { x: 0.88, y: 0.88 },
    ];
    const ccwCheck = validateDrawerQuad(ccwQuad);
    expect(ccwCheck.valid).toBe(false);
    if (!ccwCheck.valid) {
      expect(ccwCheck.reason).toMatch(/clockwise/i);
    }

    // Tiny micro-area quad
    const tinyQuad: PosterQuad = [
      { x: 0.5, y: 0.5 },
      { x: 0.52, y: 0.5 },
      { x: 0.52, y: 0.52 },
      { x: 0.5, y: 0.52 },
    ];
    const tinyCheck = validateDrawerQuad(tinyQuad);
    expect(tinyCheck.valid).toBe(false);
    if (!tinyCheck.valid) {
      expect(tinyCheck.reason).toMatch(/too small/i);
    }
  });

  it("resolves initial quad to Auto-detect when valid, otherwise Center artwork (12% inset)", () => {
    const detectedQuad: PosterQuad = [
      { x: 0.15, y: 0.1 },
      { x: 0.85, y: 0.14 },
      { x: 0.82, y: 0.9 },
      { x: 0.12, y: 0.86 },
    ];

    const withDetected = resolveInitialDrawerQuad(detectedQuad, true);
    expect(withDetected.canAutoDetect).toBe(true);
    expect(withDetected.hasOuterPreset).toBe(false);
    expect(withDetected.activePreset).toBe("auto");
    expect(withDetected.quad).toEqual(detectedQuad);

    const innerArtworkQuad: PosterQuad = [
      { x: 0.21, y: 0.22 },
      { x: 0.79, y: 0.24 },
      { x: 0.77, y: 0.8 },
      { x: 0.19, y: 0.78 },
    ];
    const withInnerTrim = resolveInitialDrawerQuad(detectedQuad, true, innerArtworkQuad);
    expect(withInnerTrim.canAutoDetect).toBe(true);
    expect(withInnerTrim.hasOuterPreset).toBe(true);
    expect(withInnerTrim.activePreset).toBe("auto");
    expect(withInnerTrim.quad).toEqual(innerArtworkQuad);
    expect(withInnerTrim.outerQuad).toEqual(detectedQuad);

    const withoutDetected = resolveInitialDrawerQuad(FULL_FRAME_QUAD, false, innerArtworkQuad);
    expect(withoutDetected.canAutoDetect).toBe(false);
    expect(withoutDetected.hasOuterPreset).toBe(false);
    expect(withoutDetected.activePreset).toBe("center");
    expect(withoutDetected.quad).toEqual(CENTER_ARTWORK_QUAD);

    // Invalid detected quad falls back safely to Center artwork
    const degenerate: PosterQuad = [
      { x: 0.5, y: 0.5 },
      { x: 0.5, y: 0.5 },
      { x: 0.5, y: 0.5 },
      { x: 0.5, y: 0.5 },
    ];
    const invalidFallback = resolveInitialDrawerQuad(degenerate, true);
    expect(invalidFallback.canAutoDetect).toBe(false);
    expect(invalidFallback.hasOuterPreset).toBe(false);
    expect(invalidFallback.quad).toEqual(CENTER_ARTWORK_QUAD);
  });

  it("defaults halftone de-screen checkbox from halftoneDetected or likely-print-recapture", () => {
    expect(defaultDescreenChecked(false, "none")).toBe(false);
    expect(defaultDescreenChecked(false, "possible-print-or-screen")).toBe(false);
    expect(defaultDescreenChecked(true, "none")).toBe(true);
    expect(defaultDescreenChecked(false, "likely-print-recapture")).toBe(true);
    expect(defaultDescreenChecked(true, "likely-print-recapture")).toBe(true);
  });

  it("produces valid rectified preview & scan buffers from CENTER_ARTWORK_QUAD without mutating input", () => {
    const width = 120;
    const height = 160;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 180;
      data[i + 1] = 140;
      data[i + 2] = 90;
      data[i + 3] = 255;
    }
    const source: RasterBuffer = { width, height, data };
    const before = new Uint8ClampedArray(data);

    const preview = rectifyPosterRegion(source, CENTER_ARTWORK_QUAD, {
      maxDimension: 768,
      coordinateMode: "normalized",
      interpolation: "bilinear",
    });
    expect(preview.width).toBeGreaterThan(2);
    expect(preview.height).toBeGreaterThan(2);

    const scan = rectifyPosterRegion(source, CENTER_ARTWORK_QUAD, {
      maxDimension: 1280,
      coordinateMode: "normalized",
      interpolation: "bicubic",
    });
    expect(scan.width).toBeGreaterThan(2);
    expect(scan.height).toBeGreaterThan(2);
    expect(source.data).toEqual(before);
  });
});

describe("PosterRectifyDrawer SSR markup & UX honesty guarantees", () => {
  it("renders accessible heading, framing guidance, 4 corner handles, presets, visual checklist, and honesty caveat", () => {
    const detectedQuad: PosterQuad = [
      { x: 0.14, y: 0.11 },
      { x: 0.86, y: 0.13 },
      { x: 0.84, y: 0.89 },
      { x: 0.11, y: 0.87 },
    ];
    const html = renderDrawer({
      initialQuad: detectedQuad,
      quadDetected: true,
      recaptureLikelihood: "likely-print-recapture",
      halftoneDetected: false,
    });

    // Header & explicit artwork-interior framing guidance
    expect(html).toContain("Straighten printed poster");
    expect(html).toContain("Printed surface detected");
    expect(html).toContain(
      "Drag the 4 corners onto the artwork itself — leave out poster borders and text.",
    );

    // SVG polygon matches active quad coordinates
    expect(html).toContain('points="14.00,11.00 86.00,13.00 84.00,89.00 11.00,87.00"');

    // All 4 accessible corner handle controls
    expect(html).toContain('data-corner="tl"');
    expect(html).toContain('data-corner="tr"');
    expect(html).toContain('data-corner="br"');
    expect(html).toContain('data-corner="bl"');
    expect(html).toContain('aria-label="Top-left corner (14%, 11%)"');
    expect(html).toContain('aria-label="Top-right corner (86%, 13%)"');
    expect(html).toContain('aria-label="Bottom-right corner (84%, 89%)"');
    expect(html).toContain('aria-label="Bottom-left corner (11%, 87%)"');

    // Quick presets including Auto-detect when quadDetected is true
    expect(html).toContain("Auto-detect");
    expect(html).toContain("Center artwork");
    expect(html).toContain("Full image");

    // Halftone FFT notch checkbox defaults checked for likely-print-recapture
    expect(html).toContain("Remove printer halftone dots (FFT notch)");
    expect(html).toContain(
      "Reduces printed dot patterns before scanning; leaves original file untouched.",
    );
    expect(html).toMatch(/<input[^>]*type="checkbox"[^>]*checked=""/);

    // Primary action button
    expect(html).toContain("Scan straightened artwork");

    // Collapsible human visual checklist + crisp vector text reminder
    expect(html).toContain("<details");
    expect(html).toContain("Quick visual checks for printed posters");
    expect(html).toMatch(/melting or garbled small text/i);
    expect(html).toMatch(/asymmetric ornaments, hands, or eyes/i);
    expect(html).toMatch(/overly smooth, plastic shading/i);
    expect(html).toMatch(/real vector typography/i);

    // Explicit honesty note
    expect(html).toContain(
      "Original file bytes stay untouched. Accuracy is lower on photographed prints than on original digital files — treat as a screening clue, not proof.",
    );

    // Zero fake probability or certainty claims
    expect(html).not.toMatch(/\b\d{1,3}%\s*(?:ai|human|authentic|real|sure|likely|probability)/i);
    expect(html).not.toMatch(/guaranteed|100%\s*authentic|proves?\s+(?:ai|human)/i);
  });

  it("renders Outer frame preset and auto-trimmed border chip when initialArtworkQuad is supplied", () => {
    const outerQuad: PosterQuad = [
      { x: 0.14, y: 0.11 },
      { x: 0.86, y: 0.13 },
      { x: 0.84, y: 0.89 },
      { x: 0.11, y: 0.87 },
    ];
    const innerQuad: PosterQuad = [
      { x: 0.2, y: 0.22 },
      { x: 0.8, y: 0.23 },
      { x: 0.78, y: 0.79 },
      { x: 0.18, y: 0.78 },
    ];
    const html = renderDrawer({
      initialQuad: outerQuad,
      initialArtworkQuad: innerQuad,
      artworkTrimFraction: 0.28,
      quadDetected: true,
      recaptureLikelihood: "likely-print-recapture",
    });

    expect(html).toContain("Auto-trimmed 28% border/text");
    expect(html).toContain("Auto-detect");
    expect(html).toContain("Outer frame");
    // Handles start on the trimmed inner artwork quad, not the outer frame
    expect(html).toContain('aria-label="Top-left corner (20%, 22%)"');
    expect(html).toContain('aria-label="Bottom-right corner (78%, 79%)"');
  });

  it("omits Auto-detect preset and unchecks halftone toggle by default when not detected", () => {
    const html = renderDrawer({
      quadDetected: false,
      recaptureLikelihood: "none",
      halftoneDetected: false,
    });

    expect(html).not.toContain("Auto-detect");
    expect(html).not.toContain("Outer frame");
    expect(html).not.toContain("Auto-trimmed");
    expect(html).toContain("Center artwork");
    expect(html).toContain("Full image");
    // Center artwork (12% inset) coordinates rendered on handles
    expect(html).toContain('aria-label="Top-left corner (12%, 12%)"');
    expect(html).toContain('aria-label="Bottom-right corner (88%, 88%)"');
    // Checkbox not checked by default
    expect(html).not.toMatch(/<input[^>]*type="checkbox"[^>]*checked=""/);
  });

  it("renders calm context chip for possible-print-or-screen without auto-checking halftone", () => {
    const html = renderDrawer({
      recaptureLikelihood: "possible-print-or-screen",
      halftoneDetected: false,
    });

    expect(html).toContain("Possible print or screen photo");
    expect(html).not.toMatch(/<input[^>]*type="checkbox"[^>]*checked=""/);
  });

  it("checks halftone toggle when halftoneDetected is true even if recaptureLikelihood is none", () => {
    const html = renderDrawer({
      recaptureLikelihood: "none",
      halftoneDetected: true,
    });

    expect(html).toMatch(/<input[^>]*type="checkbox"[^>]*checked=""/);
  });

  it("renders graceful scanning state and handles null originalUrl without crashing", () => {
    const html = renderDrawer({
      originalUrl: null,
      scanning: true,
    });

    expect(html).toContain("Scanning straightened artwork…");
    expect(html).toContain("Loading photo preview for corner placement…");
    expect(html).toMatch(/<button[^>]*class="button-primary poster-scan-btn"[^>]*disabled=""/);
  });
});
