import { describe, expect, it } from "vite-plus/test";
import { buildComparison, buildMarkdownSummary, type CompareItem } from "./compare";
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

    expect(md).toContain("### Image Provenance — Possible AI involvement");
    expect(md).toContain("AI-generated media (IPTC)");
    expect(md).toContain("Midjourney");
    expect(md).toContain("coordinates omitted");
  });
});
