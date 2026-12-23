import { describe, expect, it } from "vite-plus/test";
import { metadataFindings, METADATA_RULES } from "./metadataRules";
import type { MetadataEntry, MetadataReport, MetadataSource } from "./metadata";

function report(
  entries: MetadataReport["entries"],
  extra: Partial<MetadataReport> = {},
): MetadataReport {
  return { entries, limitsHit: [], skippedReason: null, ...extra };
}

function entry(field: string, value: string | null, source: MetadataSource): MetadataEntry {
  return { field, value, source, bytes: value?.length ?? 0 };
}

describe("metadataFindings", () => {
  it("explicitly exercises and covers every rule in METADATA_RULES", () => {
    const cases: { entry: MetadataEntry; ruleId: string; aiRelated: boolean; scope: string }[] = [
      {
        entry: entry(
          "iptcExt:DigitalSourceType",
          "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
          "jpeg-xmp",
        ),
        ruleId: "iptc-ai-generation",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry(
          "iptcExt:DigitalSourceType",
          "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
          "avif-xmp",
        ),
        ruleId: "iptc-ai-edit",
        aiRelated: true,
        scope: "edit",
      },
      {
        entry: entry(
          "iptcExt:DigitalSourceType",
          "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
          "webp-xmp",
        ),
        ruleId: "iptc-ai-edit",
        aiRelated: true,
        scope: "edit",
      },
      {
        entry: entry(
          "iptcExt:DigitalSourceType",
          "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
          "png-xmp",
        ),
        ruleId: "iptc-capture",
        aiRelated: false,
        scope: "capture",
      },
      {
        entry: entry("iptc:Credit", "Edited with Google AI", "jpeg-iptc"),
        ruleId: "iptc-ai-credit-edit",
        aiRelated: true,
        scope: "edit",
      },
      {
        entry: entry("iptc:Credit", "Made with Google AI", "jpeg-iptc"),
        ruleId: "iptc-ai-credit",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("Software", "DALL·E 3", "png-text"),
        ruleId: "generator-tool",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("Software", "Stable Diffusion", "png-exif"),
        ruleId: "generator-tool",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("xmp:CreatorTool", "Midjourney", "png-xmp"),
        ruleId: "generator-tool",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("Generator", "Stable Diffusion", "png-text"),
        ruleId: "generator-tool",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("parameters", null, "png-text"),
        ruleId: "png-parameters",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("workflow", null, "png-text"),
        ruleId: "png-workflow",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("invokeai_metadata", null, "png-text"),
        ruleId: "ai-generator-chunk",
        aiRelated: true,
        scope: "generation",
      },
      {
        entry: entry("Software", "Adobe Photoshop 25.0", "png-text"),
        ruleId: "edit-tool",
        aiRelated: false,
        scope: "edit",
      },
      {
        entry: entry("Software", "Adobe Photoshop 25.0", "webp-exif"),
        ruleId: "edit-tool",
        aiRelated: false,
        scope: "edit",
      },
      {
        entry: entry("Software", "Synthetic Camera App", "jpeg-exif"),
        ruleId: "unsigned-software",
        aiRelated: false,
        scope: "unknown",
      },
      {
        entry: entry("Generator", "Custom renderer", "png-text"),
        ruleId: "unsigned-software",
        aiRelated: false,
        scope: "unknown",
      },
    ];

    const coveredRuleIds = new Set<string>();
    for (const testCase of cases) {
      const findings = metadataFindings(report([testCase.entry]));
      expect(findings, testCase.ruleId).toHaveLength(1);
      const matched = METADATA_RULES.find((rule) => rule.id === testCase.ruleId);
      expect(matched, `rule ${testCase.ruleId} exists`).toBeDefined();
      expect(findings[0]).toMatchObject({
        summary: matched?.summary,
        aiRelated: testCase.aiRelated,
        scope: testCase.scope,
      });
      coveredRuleIds.add(testCase.ruleId);
    }

    expect(coveredRuleIds).toEqual(new Set(METADATA_RULES.map((rule) => rule.id)));
  });

  describe("positive AI generator-tool matrix", () => {
    const aiGeneratorTools = [
      "FLUX.1 Dev",
      "FLUX.1 [dev]",
      "FLUX.1.1 Pro",
      "FLUX.2",
      "FLUX Dev",
      "FLUX Schnell",
      "FLUX Kontext",
      "Black Forest Labs",
      "Google Gemini",
      "Gemini 2.5",
      "Gemini 2.5 Flash",
      "Gemini 2.0 Flash",
      "Gemini 3 Pro",
      "Gemini AI",
      "Gemini Image",
      "Grok 2",
      "Grok 3",
      "Grok Imagine",
      "xAI Grok",
      "Luma Dream Machine",
      "Luma AI",
      "Luma Labs",
      "Luma Photon",
      "Adobe Firefly",
      "Firefly Image 3",
      "Firefly v3",
      "Google Imagen",
      "Imagen 3",
      "Imagen 4 Ultra",
      "OpenAI",
      "OpenAI API",
      "GPT Image",
      "GPT-Image-1",
      "DALL·E 3",
      "DALL-E 2",
      "Midjourney",
      "Midjourney v6.1",
      "ComfyUI",
      "ComfyUI 0.3",
      "Automatic1111",
      "InvokeAI",
      "NovelAI",
      "Nano Banana",
      "Seedream",
      "Qwen-Image",
      "Ideogram",
      "Ideogram 2.0",
      "Recraft",
      "Recraft V3",
      "Stable Diffusion",
      "SDXL",
      "Leonardo.ai",
      "Leonardo AI",
      "Leonardo Phoenix",
      "Krea AI",
      "Krea.ai",
      "Bria AI",
      "Bria.ai",
      "Bria FIBO",
      "RunwayML",
      "Runway ML",
      "Runway Gen-3",
      "OpenAI Sora",
      "Sora 2",
      "Sora AI",
      "Playground AI",
      "DreamStudio",
      "Fooocus",
      "SwarmUI",
      "Draw Things",
      "Civitai",
      "Bing Image Creator",
    ];

    it.each(aiGeneratorTools)("detects %s as generator-tool AI evidence", (toolName) => {
      const findings = metadataFindings(report([entry("Software", toolName, "png-text")]));
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        kind: "metadata",
        detection: "detected",
        validation: "not_applicable",
        aiRelated: true,
        scope: "generation",
        fieldPath: "png-text:Software",
      });
    });
  });

  describe("false-positive non-AI software matrix", () => {
    const nonAiEditApps = [
      "Adobe Photoshop 2026",
      "Adobe Photoshop 25.0",
      "Lightroom Classic",
      "Adobe Lightroom Classic 14.2",
      "Capture One",
      "Capture One 23",
      "GIMP 3",
      "Affinity Photo 2",
      "Pixelmator Pro",
      "Photomator",
      "darktable 5.0",
      "RawTherapee 5.11",
      "Canva",
      "Figma",
      "Snapseed",
      "VSCO",
      "Procreate",
      "Adobe Dreamweaver",
    ];

    it.each(nonAiEditApps)("classifies %s as non-AI edit-tool", (toolName) => {
      const findings = metadataFindings(report([entry("Software", toolName, "jpeg-exif")]));
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        aiRelated: false,
        scope: "edit",
      });
    });

    const nonAiGenericSoftware = [
      "Gemini Photo Scanner",
      "Gemini Duplicate Finder",
      "Gemini 2",
      "Flux Color Engine",
      "f.lux",
      "Flux 2026",
      "Fluxbox 1.3.7",
      "LumaFusion",
      "Luma Fusion",
      "Luma Touch",
      "Luma HDR",
      "Bria Softphone",
      "Bria 6.5",
      "Dreamweaver",
      "Dream Camera",
      "Apple Photos",
      "Canon DPP",
      "Midjourneyish",
      "Midjourneyish exporter",
      "Grok Debugger",
      "OpenGrok",
      "Krea Photo Studio",
      "Leonardo Painting",
      "Sora Reader",
      "Sora Camera 2026",
      "Runway Fashion Studio",
      "Editor de Imagen",
      "Imagen 2026",
      "FLIR Firefly S",
      "OpenAIR Graphics",
      "Minecraft",
      "Swift Playgrounds",
    ];

    it.each(nonAiGenericSoftware)("does not false-positive %s as an AI generator", (toolName) => {
      const findings = metadataFindings(report([entry("Software", toolName, "jpeg-exif")]));
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        aiRelated: false,
        scope: "unknown",
      });
    });
  });

  describe("AI generator-specific chunks and redaction invariants", () => {
    const aiChunkFields = [
      "parameters",
      "workflow",
      "invokeai_metadata",
      "invokeai_graph",
      "sd-metadata",
      "dream",
      "sui_image_params",
      "generation_data",
      "novelai_metadata",
      "comfyui",
      "UserComment:ai-parameters",
      "prompt:comfyui-graph",
      "Comment:novelai-params",
      "Description:midjourney-job",
    ];

    it.each(aiChunkFields)(
      "matches %s with redacted null value and never leaks raw content if provided",
      (field) => {
        const source: MetadataSource =
          field === "UserComment:ai-parameters" ? "jpeg-exif" : "png-text";
        const expectedTechnique = field === "UserComment:ai-parameters" ? "exif" : "png-text";

        const redactedFindings = metadataFindings(report([entry(field, null, source)]));
        expect(redactedFindings).toHaveLength(1);
        expect(redactedFindings[0]).toMatchObject({
          technique: expectedTechnique,
          aiRelated: true,
          scope: "generation",
          fieldPath: `${source}:${field}`,
          issuer: null,
          model: null,
          generatedAt: null,
        });

        const secretCanary = 'SECRET_PROMPT_LEAK_CANARY_<script>alert("xss")</script>';
        const nonNullFindings = metadataFindings(report([entry(field, secretCanary, source)]));
        expect(nonNullFindings).toHaveLength(1);
        expect(JSON.stringify(nonNullFindings)).not.toContain("SECRET_PROMPT_LEAK_CANARY");
        expect(JSON.stringify(nonNullFindings)).not.toContain("<script>");
      },
    );

    it("never matches value-requiring AI rules against redacted null values", () => {
      const findings = metadataFindings(
        report([
          entry("iptcExt:DigitalSourceType", null, "jpeg-xmp"),
          entry("Software", null, "png-text"),
        ]),
      );
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        aiRelated: false,
        scope: "unknown",
        fieldPath: "png-text:Software",
      });
    });

    it("ignores unrelated and prompt-only redacted fields", () => {
      const findings = metadataFindings(
        report([
          entry("Author", "Ada Lovelace", "jpeg-exif"),
          entry("prompt", null, "png-text"),
          entry("Comment", null, "png-text"),
          entry("Description", null, "png-text"),
          entry("DateTime", null, "jpeg-exif"),
        ]),
      );
      expect(findings).toHaveLength(0);
    });
  });

  it("maps container sources to exact techniques across PNG, JPEG, WebP, and AVIF", () => {
    const cases: { source: MetadataSource; technique: string }[] = [
      { source: "png-text", technique: "png-text" },
      { source: "jpeg-exif", technique: "exif" },
      { source: "jpeg-iptc", technique: "iptc" },
      { source: "png-exif", technique: "exif" },
      { source: "webp-exif", technique: "exif" },
      { source: "avif-exif", technique: "exif" },
      { source: "jpeg-xmp", technique: "xmp" },
      { source: "png-xmp", technique: "xmp" },
      { source: "webp-xmp", technique: "xmp" },
      { source: "avif-xmp", technique: "xmp" },
    ];

    for (const { source, technique } of cases) {
      const findings = metadataFindings(report([entry("Software", "Midjourney", source)]));
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        technique,
        aiRelated: true,
        scope: "generation",
        fieldPath: `${source}:Software`,
      });
    }
  });

  it("classifies all IPTC DigitalSourceType categories accurately", () => {
    const cases: { uri: string; aiRelated: boolean; scope: string }[] = [
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        aiRelated: true,
        scope: "generation",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
        aiRelated: true,
        scope: "edit",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
        aiRelated: true,
        scope: "edit",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
        aiRelated: false,
        scope: "capture",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture",
        aiRelated: false,
        scope: "capture",
      },
      {
        uri: "http://cv.iptc.org/newscodes/digitalsourcetype/compositeCapture",
        aiRelated: false,
        scope: "capture",
      },
    ];

    for (const testCase of cases) {
      const findings = metadataFindings(
        report([entry("iptcExt:DigitalSourceType", testCase.uri, "avif-xmp")]),
      );
      expect(findings, testCase.uri).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        technique: "xmp",
        aiRelated: testCase.aiRelated,
        scope: testCase.scope,
        fieldPath: "avif-xmp:iptcExt:DigitalSourceType",
      });
    }

    const unknownDst = metadataFindings(
      report([
        entry(
          "iptcExt:DigitalSourceType",
          "http://cv.iptc.org/newscodes/digitalsourcetype/humanEdits",
          "jpeg-xmp",
        ),
      ]),
    );
    expect(unknownDst).toHaveLength(0);
  });

  describe("IPTC IIM Credit and Source AI disclosure rules", () => {
    const aiGenerationCredits = [
      "Made with Google AI",
      "Generated with AI",
      "Generated by AI",
      "Created with Generative AI",
      "AI-generated image",
      "AI generated",
      "Adobe Firefly",
      "Firefly Image 3",
      "Google AI",
      "Google Imagen 3",
      "Google Gemini",
      "Imagine with Meta AI",
      "Midjourney v6.1",
      "DALL·E 3",
      "Stable Diffusion XL",
      "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    ];

    it.each(aiGenerationCredits)(
      "matches explicit AI generation credit/source %s as iptc generation finding",
      (credit) => {
        for (const field of ["iptc:Credit", "iptc:Source"] as const) {
          const findings = metadataFindings(report([entry(field, credit, "jpeg-iptc")]));
          expect(findings, `${field}=${credit}`).toHaveLength(1);
          expect(findings[0]).toMatchObject({
            kind: "metadata",
            technique: "iptc",
            detection: "detected",
            validation: "not_applicable",
            aiRelated: true,
            scope: "generation",
            fieldPath: `jpeg-iptc:${field}`,
          });
        }
      },
    );

    const aiEditCredits = [
      "Edited with Google AI",
      "Modified with AI",
      "Enhanced with Generative AI",
      "AI-edited",
      "compositeWithTrainedAlgorithmicMedia",
      "algorithmicallyEnhanced",
    ];

    it.each(aiEditCredits)("matches explicit AI edit credit %s with edit scope", (credit) => {
      const findings = metadataFindings(report([entry("iptc:Credit", credit, "jpeg-iptc")]));
      expect(findings).toHaveLength(1);
      expect(findings[0]).toMatchObject({
        technique: "iptc",
        aiRelated: true,
        scope: "edit",
        fieldPath: "jpeg-iptc:iptc:Credit",
      });
    });

    const ordinaryCredits = [
      "Getty Images",
      "Reuters",
      "Associated Press",
      "AP Photo/Jane Doe",
      "AFP via Getty Images",
      "John Smith Photography",
      "AI Weiwei Studio",
      "Ai Tanaka / Kyodo News",
      "Adobe Stock / Jane Doe",
      "Adobe Photoshop",
      "Canon Inc.",
      "Sony Corporation",
      "Google LLC",
      "Meta Platforms Press",
      "OpenAI Press Office",
      "Firefly Photo Studio",
      "Gemini Press Agency",
      "Flux Studio Photography",
      "Wikimedia Commons",
      "NASA / JPL",
    ];

    it.each(ordinaryCredits)(
      "does not false-positive ordinary photographer/agency credit %s",
      (credit) => {
        for (const field of ["iptc:Credit", "iptc:Source"] as const) {
          const findings = metadataFindings(report([entry(field, credit, "jpeg-iptc")]));
          expect(findings, `${field}=${credit}`).toHaveLength(0);
        }
      },
    );
  });
});
