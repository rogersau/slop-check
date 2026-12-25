import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import type { ScreenshotCropDetection } from "../analysis/screenshotCrop";
import {
  CENTER_SCREENSHOT_CROP_RECT,
  CROP_NUDGE_SHIFT_STEP,
  CROP_NUDGE_STEP,
  moveCropCorner,
  nudgeCropCorner,
  resolveInitialScreenshotCrop,
  ScreenshotCropDrawer,
  type ScreenshotCropDrawerProps,
} from "./ScreenshotCropDrawer";

const DETECTED_SCREENSHOT: ScreenshotCropDetection = {
  detected: true,
  confidence: 0.94,
  layoutKind: "social-feed",
  chromeTheme: "light",
  cropRect: { x: 0, y: 0.14, width: 1, height: 0.56 },
  cropPx: { x: 0, y: 354, width: 1170, height: 1418 },
  removedAreaFraction: 0.44,
  cues: {
    phoneAspect: true,
    topBarFraction: 0.14,
    bottomBarFraction: 0.3,
    leftMarginFraction: 0,
    rightMarginFraction: 0,
    hasTopChrome: true,
    hasBottomChrome: true,
    hasSharpHorizontalSeam: true,
    hasUiTextOrIcons: true,
    hasRoundedCardMargins: false,
  },
  reason: "detected",
  summary: "Detected phone screenshot UI around the image (44% app bars/chrome trimmed).",
};

function makeProps(overrides: Partial<ScreenshotCropDrawerProps> = {}): ScreenshotCropDrawerProps {
  return {
    originalUrl: "blob:https://slopcheck.example/test-screenshot",
    blob: new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: "image/png" }),
    imageWidth: 1170,
    imageHeight: 2532,
    onScanCropped: vi.fn(),
    onScanFullImage: vi.fn(),
    onClose: vi.fn(),
    ...overrides,
  };
}

describe("ScreenshotCropDrawer pure crop helpers", () => {
  it("resolves initial crop to Auto-crop when detected, else Center image fallback", () => {
    const withAuto = resolveInitialScreenshotCrop(DETECTED_SCREENSHOT);
    expect(withAuto.canAutoCrop).toBe(true);
    expect(withAuto.activePreset).toBe("auto");
    expect(withAuto.rect).toEqual(DETECTED_SCREENSHOT.cropRect);

    const withoutAuto = resolveInitialScreenshotCrop(null);
    expect(withoutAuto.canAutoCrop).toBe(false);
    expect(withoutAuto.activePreset).toBe("center");
    expect(withoutAuto.rect).toEqual(CENTER_SCREENSHOT_CROP_RECT);
  });

  it("nudges all 4 crop corners by 1% on Arrow keys and 5% with Shift without mutating input", () => {
    expect(CROP_NUDGE_STEP).toBe(0.01);
    expect(CROP_NUDGE_SHIFT_STEP).toBe(0.05);

    const start = { x: 0.1, y: 0.2, width: 0.8, height: 0.5 };
    const snap = { ...start };

    const tlRight = nudgeCropCorner(start, "tl", "ArrowRight", false);
    expect(tlRight?.accepted).toBe(true);
    expect(tlRight?.rect).toEqual({ x: 0.11, y: 0.2, width: 0.79, height: 0.5 });

    const brDown = nudgeCropCorner(start, "br", "ArrowDown", true);
    expect(brDown?.accepted).toBe(true);
    expect(brDown?.rect).toEqual({ x: 0.1, y: 0.2, width: 0.8, height: 0.55 });

    expect(nudgeCropCorner(start, "tl", "Enter", false)).toBeNull();
    expect(start).toEqual(snap);
  });

  it("rejects collapsed or inverted crop boxes with plain-English feedback", () => {
    const start = { x: 0.1, y: 0.2, width: 0.8, height: 0.5 };
    const inverted = moveCropCorner(start, "tl", { x: 0.95, y: 0.2 });
    expect(inverted.accepted).toBe(false);
    expect(inverted.rect).toEqual(start);
    expect(inverted.feedback).toMatch(/at least 10%/i);

    const tiny = moveCropCorner(start, "br", { x: 0.14, y: 0.24 });
    expect(tiny.accepted).toBe(false);
    expect(tiny.rect).toEqual(start);
  });
});

describe("ScreenshotCropDrawer SSR markup", () => {
  it("renders accessible heading, Auto-crop preset, 4 corner handles, dimensions, and original-bytes guarantee", () => {
    const html = renderToStaticMarkup(
      createElement(ScreenshotCropDrawer, makeProps({ detection: DETECTED_SCREENSHOT })),
    );

    expect(html).toContain("Crop screenshot to image");
    expect(html).toContain("Auto-cropped 44% UI bars");
    expect(html).toContain("Auto-crop");
    expect(html).toContain("Center image");
    expect(html).toContain("Full screenshot");
    expect(html).toContain('data-corner="tl"');
    expect(html).toContain('data-corner="tr"');
    expect(html).toContain('data-corner="br"');
    expect(html).toContain('data-corner="bl"');
    expect(html).toContain("1170 × 1418 px");
    expect(html).toContain("Scan cropped image");
    expect(html).toContain("Scan full instead");
    expect(html).toContain("Original file bytes stay untouched");
  });

  it("omits Auto-crop preset when not auto-detected and handles scanning state", () => {
    const html = renderToStaticMarkup(
      createElement(ScreenshotCropDrawer, makeProps({ detection: null, scanning: true })),
    );

    expect(html).not.toContain("Auto-crop");
    expect(html).toContain("Center image");
    expect(html).toContain("Scanning cropped image…");
  });
});
