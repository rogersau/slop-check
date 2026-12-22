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
      /\b(?:dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|sdxl|comfyui|invokeai|automatic1111|novelai|firefly|imagen|gemini|grok|leonardo|ideogram)\b/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "Hidden details in the file mention an AI image tool. These details are easy to edit, so this is only a hint.",
  },
  {
    id: "png-parameters",
    field: /^parameters$/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "The file contains settings that AI image tools usually save. We don't show the contents.",
  },
  {
    id: "png-workflow",
    field: /^workflow$/i,
    aiRelated: true,
    scope: "generation",
    summary: "The file contains data from an AI image workflow. We don't show the contents.",
  },
  {
    id: "edit-tool",
    field: /^(Software|xmp:CreatorTool|Generator)$/i,
    value:
      /\b(?:adobe|photoshop|lightroom|capture[\s_-]+one|gimp|affinity|pixelmator|darktable|rawtherapee)\b/i,
    aiRelated: false,
    scope: "edit",
    summary:
      "Hidden details in the file mention an editing app. Editing alone doesn't mean AI was used.",
  },
  {
    id: "unsigned-software",
    field: /^(Software|xmp:CreatorTool|Generator)$/i,
    aiRelated: false,
    scope: "unknown",
    summary:
      "Hidden details in the file mention a software name. These details are easy to edit, so this is only a hint.",
  },
];

function techniqueFor(entry: MetadataEntry): string {
  if (entry.source === "png-text") return "png-text";
  if (entry.source === "jpeg-exif" || entry.source === "png-exif" || entry.source === "webp-exif") {
    return "exif";
  }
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
