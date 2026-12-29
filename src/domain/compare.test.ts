import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import { CompareView } from "../app/CompareView";
import {
  buildComparison,
  buildComparisonRows,
  buildMarkdownSummary,
  type CompareItem,
  type CompareLayerSummariesMap,
} from "./compare";
import { buildSanitisedReport } from "./report";

function sampleItem(overrides: Partial<CompareItem> = {}): CompareItem {
  return {
    id: "scan-1",
    label: "Original photo",
    previewUrl: null,
    info: {
      format: "jpeg",
      mime: "image/jpeg",
      width: 4032,
      height: 3024,
      animated: false,
      bytes: 3_200_000,
    },
    hashSha256: "a".repeat(64),
    headline: {
      kind: "credentials",
      title: "Image history found",
      detail: "Signed record verified.",
    },
    findings: [],
    hasC2pa: true,
    c2paValidationState: "Trusted",
    forensics: {
      camera: {
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: null,
        capturedAt: "2026-12-20 10:00",
        exposure: "1/250 s · f/1.8",
      },
      software: ["iOS 18.2"],
      digitalSourceType: {
        code: "digitalCapture",
        label: "Digital camera capture (IPTC)",
        category: "capture",
      },
      privacy: { hasGps: true, redactedFieldCount: 0 },
      colorProfile: "Display P3",
      dpi: 72,
      deliveryClues: [],
    },
    ...overrides,
  };
}

describe("buildComparison", () => {
  it("highlights stripped credentials, camera EXIF and GPS on a smaller re-saved copy", () => {
    const original = sampleItem();
    const sharedCopy = sampleItem({
      id: "scan-2",
      label: "Shared copy",
      info: {
        format: "jpeg",
        mime: "image/jpeg",
        width: 1600,
        height: 1200,
        animated: false,
        bytes: 420_000,
      },
      hashSha256: "b".repeat(64),
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No clues found.",
      },
      hasC2pa: false,
      c2paValidationState: null,
      forensics: {
        camera: null,
        software: [],
        digitalSourceType: null,
        privacy: { hasGps: false, redactedFieldCount: 0 },
        colorProfile: null,
        dpi: null,
        deliveryClues: [],
      },
    });

    const diff = buildComparison(original, sharedCopy);
    expect(diff.identicalBytes).toBe(false);
    expect(diff.sizeDeltaPercent).toBe(-87);
    expect(diff.keptCount).toBe(0);
    expect(diff.totalInA).toBeGreaterThanOrEqual(5);
    expect(diff.takeaway).toMatch(/87% smaller.*stripped.*c2pa manifest/i);
    expect(diff.rows.find((r) => r.id === "c2pa-manifest")?.diff).toBe("stripped");
    expect(diff.rows.find((r) => r.id === "camera")?.diff).toBe("stripped");
    expect(diff.rows.find((r) => r.id === "gps")?.diff).toBe("stripped");
    expect(diff.rows.find((r) => r.id === "size")?.delta).toBe("−87% bytes");
  });

  it("reports byte-for-byte identity when hashes match", () => {
    const a = sampleItem();
    const b = sampleItem({ id: "scan-2" });
    const diff = buildComparison(a, b);
    expect(diff.identicalBytes).toBe(true);
    expect(diff.takeaway).toMatch(/identical file/i);
  });

  it("adds L1 watermark, L2 JPEG fingerprint, L3 pixel forensics, and L4 visual AI rows via layerSummaries", () => {
    const a = sampleItem({ id: "scan-a" });
    const b = sampleItem({
      id: "scan-b",
      hashSha256: "b".repeat(64),
      hasC2pa: false,
      c2paValidationState: null,
      forensics: {
        camera: null,
        software: [],
        digitalSourceType: null,
        privacy: { hasGps: false, redactedFieldCount: 0 },
        colorProfile: null,
        dpi: null,
        deliveryClues: [],
      },
    });

    const layerSummaries: CompareLayerSummariesMap = {
      "scan-a": {
        watermarks: {
          checked: ["stealth-pnginfo", "sd-dwtdct"],
          hits: [
            {
              technique: "sd-dwtdct",
              label: "Stable Diffusion DwtDct watermark",
              confidence: "strong",
              summary: "Matched SDV2 bits",
              aiRelated: true,
            },
          ],
        },
        jpegFingerprint: {
          estimatedQuality: 92,
          subsampling: "4:4:4",
          matchesStandardAnnexK: true,
          encoderHint: "software-libjpeg-pillow",
          doubleCompressionSuspected: false,
          notes: [],
        },
        pixelMetrics: {
          overallAnomalyLevel: "notable",
          indicators: [
            {
              id: "ela-splice",
              label: "Compression check (ELA)",
              status: "elevated",
              score: 0.85,
              summary: "Elevated ELA variance",
            },
            {
              id: "noise-inconsistency",
              label: "Grain consistency (Noise)",
              status: "typical",
              score: 0.2,
              summary: "Even noise",
            },
            {
              id: "fft-periodic",
              label: "Grid artifacts (2D FFT)",
              status: "typical",
              score: 0.1,
              summary: "Smooth spectrum",
            },
            {
              id: "cfa-demosaic",
              label: "Camera sensor (CFA)",
              status: "inconclusive",
              score: 0.0,
              summary: "Not applicable",
            },
          ],
          recapture: {
            likelihoodTier: "likely-print-recapture",
            surfaceClassification: "likely-print",
            summary: "Halftone pattern found.",
            screenVsPrintNote: "Looks printed.",
          },
        },
        visualResult: {
          modelId: "slop-check-vit384-v8-fp16",
          modelLabel: "Slop Check ViT-384 v8",
          backend: "wasm",
          scanTier: "deep",
          scanMode: "printed-poster",
          aiScore: 0.942,
          verdict: "strong-ai-visual",
          verdictLabel: "Strong visual AI pattern (poster scan)",
          summary: "Heuristic pattern match.",
        },
      },
      "scan-b": {
        watermarks: { checked: ["stealth-pnginfo", "sd-dwtdct"], hits: [] },
        jpegFingerprint: {
          estimatedQuality: 70,
          subsampling: "4:2:0",
          matchesStandardAnnexK: true,
          encoderHint: "recompressed-low-quality",
          doubleCompressionSuspected: true,
          notes: [],
        },
        pixelMetrics: {
          overallAnomalyLevel: "none",
          indicators: [
            {
              id: "ela-splice",
              label: "Compression check (ELA)",
              status: "typical",
              score: 0.12,
              summary: "Consistent",
            },
          ],
        },
        visualResult: {
          modelId: "slop-check-vit384-v8-fp16",
          modelLabel: "Slop Check ViT-384 v8",
          backend: "wasm",
          scanTier: "standard",
          aiScore: 0.132,
          verdict: "no-strong-ai-visual",
          verdictLabel: "No strong AI pattern",
          summary: "No strong pattern.",
        },
      },
    };

    const rows = buildComparisonRows(a, b, { layerSummaries });

    // L1 watermark stripped
    const wmRow = rows.find((r) => r.id === "watermarks");
    expect(wmRow?.a).toBe("Stable Diffusion DwtDct watermark (strong)");
    expect(wmRow?.b).toBeNull();
    expect(wmRow?.diff).toBe("stripped");

    // L2 JPEG fingerprint + quality delta
    const jpegRow = rows.find((r) => r.id === "jpeg-fingerprint");
    expect(jpegRow?.group).toBe("File");
    expect(jpegRow?.a).toContain("~Q92");
    expect(jpegRow?.b).toContain("~Q70");
    expect(jpegRow?.b).toContain("re-saved?");
    expect(jpegRow?.delta).toBe("−22 Q");
    expect(jpegRow?.diff).toBe("changed");

    // L3 Pixel forensics rows
    expect(rows.find((r) => r.id === "pixel-overall")).toMatchObject({
      group: "Pixel Forensics",
      a: "Notable anomalies",
      b: "Typical",
      diff: "changed",
    });
    expect(rows.find((r) => r.id === "pixel-ela")?.a).toBe("Flagged");
    expect(rows.find((r) => r.id === "pixel-ela")?.b).toBe("Normal");
    expect(rows.find((r) => r.id === "pixel-capture-context")?.a).toBe("Photo of print");

    // L4 Visual AI rows (raw 0..1 heuristic score, NEVER formatted as %)
    const scoreRow = rows.find((r) => r.id === "visual-score");
    expect(scoreRow).toMatchObject({
      group: "Visual AI Scan",
      a: "0.942",
      b: "0.132",
      diff: "changed",
      delta: "−0.810",
    });
    expect(scoreRow?.a).not.toContain("%");
    expect(rows.find((r) => r.id === "visual-mode")?.a).toBe("Deep Scan · Printed poster");

    // Verify CompareView renders all L1-L4 groups, 3 visual modes, pickers, swap button, and .compare-table
    const html = renderToStaticMarkup(
      createElement(CompareView, {
        a,
        b,
        allItems: [a, b],
        onPick: vi.fn(),
        onSwap: vi.fn(),
        layerSummaries,
      }),
    );
    expect(html).toContain('class="compare-table"');
    expect(html).toContain("Side by side");
    expect(html).toContain("Split slider");
    expect(html).toContain("Pixel diff");
    expect(html).toContain("Pixel Loupe");
    expect(html).toContain("Swap A and B");
    expect(html).toContain("⇄");
    expect(html).toContain("Pixel Forensics");
    expect(html).toContain("Visual AI Scan");
    expect(html).toContain("0.942");
  });

  it("marks one-sided L4 scan cleanly without falsely highlighting it as stripped", () => {
    const a = sampleItem({ id: "a" });
    const b = sampleItem({ id: "b", hashSha256: "b".repeat(64) });
    const rows = buildComparisonRows(a, b, {
      layerSummaries: {
        a: {
          visualResult: {
            modelId: "vit",
            modelLabel: "ViT",
            backend: "wasm",
            aiScore: 0.88,
            verdict: "strong-ai-visual",
            verdictLabel: "Strong visual AI pattern",
            summary: "Clue",
          },
        },
      },
    });
    const verdictRow = rows.find((r) => r.id === "visual-verdict");
    expect(verdictRow?.a).toBe("Strong visual AI pattern");
    expect(verdictRow?.b).toBe("Not run");
    expect(verdictRow?.diff).toBe("changed");
    expect(rows.find((r) => r.id === "visual-score")?.delta).toBe("Not run on B");
  });
});

describe("buildMarkdownSummary", () => {
  it("formats safe Markdown without leaking GPS coordinates or filenames", () => {
    const report = buildSanitisedReport({
      generatedAt: new Date("2026-12-22T00:00:00Z"),
      inputMethod: "file",
      image: { format: "png", mime: "image/png", width: 512, height: 512, bytes: 120_000 },
      sha256: "a".repeat(64),
      headline: { kind: "ai-related", title: "Possible AI involvement", detail: "Clue found." },
      findings: [],
      coverage: {
        completed: ["Content Credentials", "File details"],
        failed: [],
        unavailable: [],
        notRun: [],
      },
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
    });

    const md = buildMarkdownSummary(report, {
      camera: null,
      software: ["Midjourney"],
      digitalSourceType: {
        code: "trainedAlgorithmicMedia",
        label: "AI-generated media (IPTC)",
        category: "ai",
      },
      privacy: { hasGps: true, redactedFieldCount: 1 },
      colorProfile: "sRGB",
      dpi: 72,
      deliveryClues: [],
    });

    expect(md).toContain("### Slop Check — Possible AI involvement");
    expect(md).toContain("AI-generated media (IPTC)");
    expect(md).toContain("Midjourney");
    expect(md).toContain("coordinates omitted");
  });
});
