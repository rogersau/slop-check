import { describe, expect, it } from "vite-plus/test";
import { metadataFindings, METADATA_RULES } from "./metadataRules";
import type { MetadataReport } from "./metadata";

function report(
  entries: MetadataReport["entries"],
  extra: Partial<MetadataReport> = {},
): MetadataReport {
  return { entries, limitsHit: [], skippedReason: null, ...extra };
}

function entry(
  field: string,
  value: string | null,
  source: MetadataReport["entries"][number]["source"],
) {
  return { field, value, source, bytes: value?.length ?? 0 };
}

describe("metadataFindings", () => {
  it("has exactly one finding per rule for its supporting fixture entry", () => {
    const cases: { entry: ReturnType<typeof entry>; ruleId: string }[] = [
      { entry: entry("Software", "DALL·E 3", "png-text"), ruleId: "generator-tool" },
      { entry: entry("Software", "Stable Diffusion", "png-exif"), ruleId: "generator-tool" },
      { entry: entry("xmp:CreatorTool", "Midjourney", "png-xmp"), ruleId: "generator-tool" },
      { entry: entry("Generator", "Stable Diffusion", "png-text"), ruleId: "generator-tool" },
      { entry: entry("parameters", null, "png-text"), ruleId: "png-parameters" },
      { entry: entry("workflow", null, "png-text"), ruleId: "png-workflow" },
      { entry: entry("Software", "Adobe Photoshop 25.0", "png-text"), ruleId: "edit-tool" },
      { entry: entry("Software", "Adobe Photoshop 25.0", "webp-exif"), ruleId: "edit-tool" },
      {
        entry: entry("Software", "Synthetic Camera App", "jpeg-exif"),
        ruleId: "unsigned-software",
      },
      {
        entry: entry("Generator", "Custom renderer", "png-text"),
        ruleId: "unsigned-software",
      },
    ];

    for (const testCase of cases) {
      const findings = metadataFindings(report([testCase.entry]));
      expect(findings, testCase.ruleId).toHaveLength(1);
      const matched = METADATA_RULES.find((rule) => rule.id === testCase.ruleId);
      expect(findings[0]?.summary).toBe(matched?.summary);
    }
  });

  it("marks only AI rules as AI-related", () => {
    const generator = metadataFindings(report([entry("Software", "Midjourney", "png-text")]));
    expect(generator[0]).toMatchObject({ aiRelated: true, scope: "generation" });

    const edit = metadataFindings(report([entry("Software", "GIMP 3", "png-text")]));
    expect(edit[0]).toMatchObject({ aiRelated: false, scope: "edit" });
  });

  it("maps EXIF software hints from PNG and WebP to the existing EXIF technique", () => {
    const ai = metadataFindings(report([entry("Software", "Midjourney", "png-exif")]));
    expect(ai[0]).toMatchObject({ technique: "exif", aiRelated: true, scope: "generation" });

    const ordinary = metadataFindings(report([entry("Software", "Camera Utility", "webp-exif")]));
    expect(ordinary[0]).toMatchObject({ technique: "exif", aiRelated: false, scope: "unknown" });
  });

  it("does not treat a longer software name containing a tool name as an AI signal", () => {
    const findings = metadataFindings(report([entry("Software", "Midjourneyish exporter", "png-text")]));

    expect(findings).toHaveLength(1);
    expect(findings[0]).toMatchObject({ aiRelated: false, scope: "unknown" });
  });

  it("records the exact field path and never the redacted value", () => {
    const findings = metadataFindings(
      report([entry("parameters", '{"prompt": "secret text"}', "png-text")]),
    );
    expect(findings[0]?.fieldPath).toBe("png-text:parameters");
    expect(JSON.stringify(findings)).not.toContain("secret text");
  });

  it("ignores unrelated fields and prompt-only text", () => {
    const findings = metadataFindings(
      report([
        entry("Author", "Ada Lovelace", "jpeg-exif"),
        entry("prompt", null, "png-text"),
        entry("Comment", null, "png-text"),
      ]),
    );
    expect(findings).toHaveLength(0);
  });
});
