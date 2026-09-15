import type { Finding, FindingScope } from "../domain/analysis";
import type { MetadataEntry, MetadataReport } from "./metadata";

export type MetadataRule = {
  id: string;
  /** Field name pattern; matched case-insensitively against the container field. */
  field: RegExp;
  /** Optional value pattern. Rules that require a value never match redacted fields. */
  value?: RegExp;
  aiRelated: boolean;
  scope: FindingScope;
  summary: string;
};

/**
 * Small, explicit, fixture-tested rule table. Matches field names and, for
 * tool-name fields only, curated tool names. Prompt-bearing values are never
 * retained and are never matched against provider names.
 */
export const METADATA_RULES: MetadataRule[] = [
  {
    id: "generator-tool",
    field: /^(Software|xmp:CreatorTool|Generator)$/i,
    value:
      /dall[-·]?e|midjourney|stable diffusion|sdxl|comfyui|invokeai|automatic1111|novelai|firefly|imagen|gemini|grok|leonardo|ideogram/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "Unsigned metadata names an AI generation tool. Names are editable hints, not verified origin.",
  },
  {
    id: "png-parameters",
    field: /^parameters$/i,
    aiRelated: true,
    scope: "generation",
    summary: "A generation parameters field is present (unsigned hint; the value is not shown).",
  },
  {
    id: "png-workflow",
    field: /^workflow$/i,
    aiRelated: true,
    scope: "generation",
    summary: "AI workflow data is present (unsigned hint; the value is not shown).",
  },
  {
    id: "edit-tool",
    field: /^(Software|xmp:CreatorTool)$/i,
    value: /adobe|photoshop|lightroom|capture one|gimp|affinity|pixelmator|darktable|rawtherapee/i,
    aiRelated: false,
    scope: "edit",
    summary: "Unsigned metadata names an editing tool. Editing is not evidence of AI generation.",
  },
  {
    id: "unsigned-software",
    field: /^(Software|xmp:CreatorTool)$/i,
    aiRelated: false,
    scope: "unknown",
    summary: "An unsigned software tag is present. Names are editable hints, not verified origin.",
  },
];

function techniqueFor(entry: MetadataEntry): string {
  if (entry.source === "png-text") return "png-text";
  if (entry.source === "jpeg-exif") return "exif";
  return "xmp";
}

function matches(rule: MetadataRule, entry: MetadataEntry): boolean {
  if (!rule.field.test(entry.field)) return false;
  if (rule.value === undefined) return true;
  return entry.value !== null && rule.value.test(entry.value);
}

export function metadataFindings(report: MetadataReport): Finding[] {
  const findings: Finding[] = [];
  for (const entry of report.entries) {
    const rule = METADATA_RULES.find((candidate) => matches(candidate, entry));
    if (!rule) continue;
    findings.push({
      kind: "metadata",
      technique: techniqueFor(entry),
      detection: "detected",
      validation: "not_applicable",
      scope: rule.scope,
      aiRelated: rule.aiRelated,
      issuer: null,
      model: null,
      generatedAt: null,
      fieldPath: `${entry.source}:${entry.field}`,
      summary: rule.summary,
    });
  }
  return findings;
}
