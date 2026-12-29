import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import { BatchSummaryDrawer } from "../app/BatchSummaryDrawer";
import { SessionQueue, type QueueItem } from "../app/SessionQueue";
import {
  BATCH_EXPORT_SCHEMA_VERSION,
  BATCH_PRIVACY_NOTICE,
  buildBatchExportSummary,
  compareItemToBatchInput,
  escapeCsvCell,
  queueItemToBatchInput,
  serializeBatchCsv,
  serializeBatchJson,
} from "./batchExport";
import type { CompareItem, CompareLayerSummariesMap } from "./compare";
import { NEGATIVE_CAVEAT } from "./headline";

function makeCompareItem(overrides: Partial<CompareItem> = {}): CompareItem {
  return {
    id: "scan-1",
    label: "secret-passport-scan-john-doe.jpg",
    previewUrl: "blob:https://slopcheck.local/preview-1",
    info: {
      format: "jpeg",
      mime: "image/jpeg",
      width: 2048,
      height: 1536,
      animated: false,
      bytes: 512_000,
    },
    hashSha256: "a".repeat(64),
    headline: {
      kind: "no-signals",
      title: "No background information found",
      detail: "No signed record or AI metadata found.",
    },
    findings: [],
    hasC2pa: false,
    c2paValidationState: null,
    forensics: {
      camera: {
        make: "Leica",
        model: "M11",
        lens: "50mm",
        capturedAt: "2026-12-01",
        exposure: null,
      },
      software: ["Adobe Photoshop 26"],
      digitalSourceType: null,
      privacy: { hasGps: true, redactedFieldCount: 2 },
      colorProfile: "sRGB",
      dpi: 72,
      deliveryClues: [],
      jpegFingerprint: {
        estimatedQuality: 85,
        subsampling: "4:2:0",
        progressive: false,
        dqtTableCount: 2,
        matchesStandardAnnexK: true,
        encoderHint: "software-libjpeg-pillow",
        doubleCompressionSuspected: false,
        notes: [],
      },
    },
    ...overrides,
  };
}

describe("escapeCsvCell", () => {
  it("neutralizes all spreadsheet formula prefixes (=, +, -, @, tab, CR) and quotes safely", () => {
    expect(escapeCsvCell("=CMD|' /C calc'!A0")).toBe("'=CMD|' /C calc'!A0");
    expect(escapeCsvCell("+1+2")).toBe("'+1+2");
    expect(escapeCsvCell("-2+3")).toBe("'-2+3");
    expect(escapeCsvCell("@SUM(A1:A5)")).toBe("'@SUM(A1:A5)");
    expect(escapeCsvCell('\t=HYPERLINK("https://evil.example")')).toBe(
      '"\'\t=HYPERLINK(""https://evil.example"")"',
    );
    expect(escapeCsvCell("\tfoo")).toBe("'\tfoo");
    expect(escapeCsvCell("\r=1+1")).toBe('"\'\\r=1+1"'.replace("\\r", "\r"));
    expect(escapeCsvCell("  =2+2")).toBe("'  =2+2");

    // RFC 4180 quoting for commas, quotes, and newlines
    expect(escapeCsvCell('Hello, "world"')).toBe('"Hello, ""world"""');
    expect(escapeCsvCell("line1\nline2")).toBe('"line1\nline2"');
    expect(escapeCsvCell(null)).toBe("");
    expect(escapeCsvCell(undefined)).toBe("");
    expect(escapeCsvCell(42)).toBe("42");
    expect(escapeCsvCell(true)).toBe("true");
  });
});

describe("buildBatchExportSummary & CSV/JSON serialization", () => {
  it("omits filenames, source URLs, raw GPS coordinates, and prompts while preserving mandatory caveat", () => {
    const item1 = makeCompareItem({
      id: "scan-1",
      label: "confidential-client-photo.jpg",
    });
    const item2 = makeCompareItem({
      id: "scan-2",
      label: "Direct link: https://private.corp.example/secret?token=xyz999",
      hashSha256: "b".repeat(64),
      hasC2pa: true,
      c2paValidationState: "Trusted",
      headline: {
        kind: "ai-provenance",
        title: "Made with AI",
        detail: "Signed AI record.",
      },
      forensics: {
        camera: null,
        software: ['=HYPERLINK("https://evil.example","click")'],
        digitalSourceType: {
          code: "trainedAlgorithmicMedia",
          label: "AI-generated media (IPTC)",
          category: "ai",
        },
        privacy: { hasGps: false, redactedFieldCount: 1 },
        colorProfile: "sRGB",
        dpi: 72,
        deliveryClues: [],
      },
    });

    const summary = buildBatchExportSummary(
      [
        compareItemToBatchInput(
          item1,
          1,
          {
            pixelMetrics: { overallAnomalyLevel: "mild", indicators: [] },
            visualResult: {
              modelId: "vit",
              modelLabel: "ViT",
              backend: "wasm",
              aiScore: 0.9124,
              verdict: "strong-ai-visual",
              verdictLabel: "Strong visual AI pattern",
              summary: "Clue",
            },
          },
          { kind: "ai-related", title: "Strong AI signals found" },
        ),
        compareItemToBatchInput(item2, 2, {
          watermarks: {
            checked: ["sd-dwtdct"],
            hits: [
              {
                technique: "sd-dwtdct",
                label: "Stable Diffusion DwtDct watermark",
                confidence: "strong",
                summary: "Matched",
                aiRelated: true,
              },
            ],
          },
        }),
      ],
      { exportedAt: new Date("2026-12-28T12:00:00Z") },
    );

    expect(summary.schemaVersion).toBe(BATCH_EXPORT_SCHEMA_VERSION);
    expect(summary.exportedAt).toBe("2026-12-28T12:00:00.000Z");
    expect(summary.totalCount).toBe(2);
    expect(summary.counts.aiRelated).toBe(1);
    expect(summary.counts.aiProvenance).toBe(1);
    expect(summary.caveat).toBe(NEGATIVE_CAVEAT);
    expect(summary.privacyNotice).toBe(BATCH_PRIVACY_NOTICE);

    // Specimens are anonymized; verdictOverride applied to item 1
    expect(summary.items[0]?.specimen).toBe("Image 1");
    expect(summary.items[0]?.verdict).toBe("Strong AI signals found");
    expect(summary.items[0]?.verdictKind).toBe("ai-related");
    expect(summary.items[0]?.visualAiScore).toBe(0.912);
    expect(summary.items[0]?.hasGpsTags).toBe(true);
    expect(summary.items[0]?.hasRedactedPrompts).toBe(true);
    expect(summary.items[1]?.specimen).toBe("Image 2");
    expect(summary.items[1]?.watermarkStatus).toBe("Stable Diffusion DwtDct watermark (strong)");

    const jsonText = serializeBatchJson(summary);
    const csvText = serializeBatchCsv(summary);

    // Filenames & source URLs must never leak
    expect(jsonText).not.toContain("confidential-client-photo");
    expect(jsonText).not.toContain("private.corp.example");
    expect(jsonText).not.toContain("xyz999");
    expect(csvText).not.toContain("confidential-client-photo");
    expect(csvText).not.toContain("private.corp.example");
    expect(csvText).not.toContain("xyz999");

    // Mandatory negative caveat present in both JSON and CSV
    expect(jsonText).toContain(NEGATIVE_CAVEAT);
    expect(csvText).toContain(NEGATIVE_CAVEAT);

    // Malicious software string starting with = inside metadataClues is formula-escaped when cell starts with =
    const formulaOnlyItem = buildBatchExportSummary([
      compareItemToBatchInput(
        makeCompareItem({
          forensics: {
            camera: null,
            software: ["=SUM(1,2)"],
            digitalSourceType: null,
            privacy: { hasGps: false, redactedFieldCount: 0 },
            colorProfile: null,
            dpi: null,
            deliveryClues: [],
          },
        }),
        1,
      ),
    ]);
    const formulaCsv = serializeBatchCsv(formulaOnlyItem);
    expect(formulaCsv).toContain('"\'=SUM(1,2)"');
  });

  it("handles queue-only items cleanly before rich compareItems are wired", () => {
    const summary = buildBatchExportSummary([
      queueItemToBatchInput({ id: "1", status: "done", kind: "no-signals", title: "No clues" }, 1),
      queueItemToBatchInput({ id: "2", status: "checking" }, 2),
      queueItemToBatchInput({ id: "3", status: "error" }, 3),
    ]);

    expect(summary.totalCount).toBe(3);
    expect(summary.counts.noSignals).toBe(1);
    expect(summary.counts.checking).toBe(1);
    expect(summary.counts.incompleteOrError).toBe(1);
    expect(summary.items[1]?.verdict).toBe("Checking");
    expect(summary.items[2]?.verdict).toBe("Check failed");
  });
});

describe("SessionQueue & BatchSummaryDrawer SSR contracts", () => {
  const queueItems: QueueItem[] = [
    {
      id: "scan-1",
      name: "one.png",
      thumbUrl: "blob:https://slopcheck.local/1",
      status: "done",
      kind: "no-signals",
      title: "No background information found",
    },
    {
      id: "scan-2",
      name: "two.png",
      thumbUrl: "blob:https://slopcheck.local/2",
      status: "done",
      kind: "credentials",
      title: "Image history found",
    },
  ];

  it("preserves E2E contracts in SessionQueue and renders upgrades (Checked images, pending, remove, verdictOverrides, Summary & Export)", () => {
    const html = renderToStaticMarkup(
      createElement(SessionQueue, {
        items: queueItems,
        activeId: "scan-1",
        view: "dossier",
        onSelect: vi.fn(),
        onView: vi.fn(),
        onAdd: vi.fn(),
        onClear: vi.fn(),
        pendingCount: 3,
        onRemove: vi.fn(),
        verdictOverrides: {
          "scan-1": { kind: "ai-related", title: "Strong AI signals found" },
        },
      }),
    );

    // Clear Result-mode heading + exact .queue-count contract ("2 images")
    expect(html).toContain("Checked images");
    expect(html).toContain('<span class="queue-count">2 images</span>');
    expect(html).toContain("+3 queued");

    // E2E buttons preserved: Compare, Clear, Add images, plus new Summary & Export
    expect(html).toContain("Compare");
    expect(html).toContain("Clear");
    expect(html).toContain('aria-label="Add images"');
    expect(html).toContain("Summary &amp; Export");

    // Per-item remove buttons rendered as siblings (not nested inside thumb button)
    expect(html).toContain('aria-label="Remove one.png from session"');
    expect(html).toContain('aria-label="Remove two.png from session"');

    // Live Layer 4 verdict override updated thumbnail dot and aria-label
    expect(html).toContain('data-kind="ai-related"');
    expect(html).toContain("Strong AI signals found");

    // Zero inline style attributes
    expect(html).not.toContain('style="');
  });

  it("renders BatchSummaryDrawer with scannable table, CSV/JSON export controls, privacy notice, and caveat", () => {
    const compareItems = [makeCompareItem({ id: "scan-1", label: "one.png" })];
    const layerSummaries: CompareLayerSummariesMap = {
      "scan-1": {
        visualResult: {
          modelId: "vit",
          modelLabel: "ViT",
          backend: "wasm",
          aiScore: 0.891,
          verdict: "strong-ai-visual",
          verdictLabel: "Strong visual AI pattern",
          summary: "Clue",
        },
      },
    };

    const html = renderToStaticMarkup(
      createElement(BatchSummaryDrawer, {
        items: queueItems,
        compareItems,
        layerSummaries,
        verdictOverrides: {
          "scan-1": { kind: "ai-related", title: "Strong AI signals found" },
        },
        activeId: "scan-1",
        onSelect: vi.fn(),
        onClose: vi.fn(),
      }),
    );

    expect(html).toContain("Batch summary (2 images)");
    expect(html).toContain("Export CSV");
    expect(html).toContain("Export JSON");
    expect(html).toContain("Strong AI signals found");
    expect(html).toContain("0.891");
    expect(html).toContain(BATCH_PRIVACY_NOTICE);
    expect(html).toContain(NEGATIVE_CAVEAT);
    expect(html).not.toContain('style="');
  });
});
