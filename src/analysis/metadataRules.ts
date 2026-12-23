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
 * tool-name or IPTC DigitalSourceType fields only, curated values.
 * Prompt-bearing values are never retained and are never matched against provider names.
 */
export const METADATA_RULES: MetadataRule[] = [
  {
    id: "iptc-ai-generation",
    field: /^(?:iptcExt:)?DigitalSourceType$/i,
    value: /\btrainedAlgorithmicMedia\b/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "Unsigned IPTC metadata declares this image as AI-generated (trainedAlgorithmicMedia). Metadata can be edited, so treat this as a clue, not proof.",
  },
  {
    id: "iptc-ai-edit",
    field: /^(?:iptcExt:)?DigitalSourceType$/i,
    value: /\b(?:compositeWithTrainedAlgorithmicMedia|algorithmicallyEnhanced)\b/i,
    aiRelated: true,
    scope: "edit",
    summary:
      "Unsigned IPTC metadata declares AI-assisted editing. Metadata can be edited, so treat this as a clue, not proof.",
  },
  {
    id: "iptc-capture",
    field: /^(?:iptcExt:)?DigitalSourceType$/i,
    value: /\b(?:digitalCapture|computationalCapture|compositeCapture)\b/i,
    aiRelated: false,
    scope: "capture",
    summary:
      "Unsigned IPTC metadata declares camera or device capture. This is editable metadata, not cryptographic proof.",
  },
  {
    id: "iptc-ai-credit-edit",
    field: /^iptc:(?:Credit|Source)$/i,
    value:
      /\b(?:(?:edited|modified|enhanced|retouched)\s+(?:with|by|using)\s+(?:[\w-]+\s+){0,2}(?:generative\s+)?ai|ai[-\s]+(?:edited|modified|enhanced)|compositeWithTrainedAlgorithmicMedia|algorithmicallyEnhanced)\b/i,
    aiRelated: true,
    scope: "edit",
    summary:
      "Unsigned IPTC credit/source metadata declares AI-assisted editing. Metadata can be edited, so treat this as a clue, not proof.",
  },
  {
    id: "iptc-ai-credit",
    field: /^iptc:(?:Credit|Source)$/i,
    value:
      /\b(?:(?:made|generated|created|produced|synthesi[sz]ed|imagined)\s+(?:with|by|using)\s+(?:[\w-]+\s+){0,2}(?:generative\s+)?ai|ai[-\s]+generated|generative\s+ai|trainedAlgorithmicMedia|(?:made|generated|created)\s+(?:with|by|using)\s+(?:adobe\s+firefly|midjourney|dall[-·\s]?e|stable[-_\s]+diffusion|google\s+(?:imagen|gemini)|bing\s+image\s+creator|meta\s+ai)|adobe[\s_-]+firefly|firefly[\s._-]+(?:ai|image|gen(?:erative)?|v?[1-9]\d?(?:\.\d+)?)|google[\s_-]+(?:ai|imagen|gemini)|meta[\s_-]+ai|dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|comfyui|invokeai|automatic1111|novelai|ideogram|gpt[-_\s]*image|bing[\s_-]+image[\s_-]+creator|grok[\s._-]+imagine|black[\s_-]+forest[\s_-]+labs)\b/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "Unsigned IPTC credit/source metadata declares AI generation. Metadata can be edited, so treat this as a clue, not proof.",
  },
  {
    id: "generator-tool",
    field: /^(Software|xmp:CreatorTool|Generator)$/i,
    value:
      /\b(?:dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|sdxl|comfyui|invokeai|automatic1111|novelai|adobe[\s_-]+firefly|firefly[\s._-]+(?:image|ai|gen(?:erative)?|model|v?[1-9]\d?(?:\.\d+)?)|google[\s_-]+imagen|imagen[\s._-]*(?:[1-9]\d?(?:\.\d+)?|fast|ultra)|google[\s_-]+gemini|gemini[\s._-]+(?:ai|pro|flash|ultra|nano|image|imagen|exp|live|advanced|[1-9]\d?\.\d+|[1-9]\d?[\s._-]+(?:pro|flash|ultra|nano|image|exp|live|thinking))|xai[\s_-]+grok|grok[\s._-]+(?:ai|imagine|image|aurora|[1-9]\d?(?:\.\d+)?)|leonardo[\s._-]+(?:ai|phoenix|diffusion|kino|vision)|ideogram|flux(?:[._-][1-9]\d?(?:\.\d+)*|[\s_-]+(?:[1-9]\d?(?:\.\d+)*|dev|schnell|pro|kontext|ultra|fill|canny|depth|redux|ai))|black[\s_-]+forest[\s_-]+labs|gpt[-_\s]*image|openai|recraft|playground[\s_-]*ai|krea[\s._-]+(?:ai|realtime|image|video|flux)|bria[\s._-]+(?:ai|fibo|image|diffusion)|luma[\s._-]+(?:ai|labs|dream[\s_-]+machine|photon|ray)|runway[\s._-]*(?:ml|ai|gen[-_\s]*\d+)|sora[\s._-]+(?:ai|video|image|[1-9]\d?(?:\.\d+)?)|dreamstudio|fooocus|swarmui|draw[\s_-]+things|civitai|seedream|qwen[-_\s]*image|nano[-_\s]+banana|bing[\s_-]+image[\s_-]+creator)\b/i,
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
    id: "ai-generator-chunk",
    field:
      /^(?:invokeai_metadata|invokeai_graph|sd-metadata|dream|sui_image_params|generation_data|novelai_metadata|comfyui|UserComment:ai-parameters|prompt:comfyui-graph|Comment:novelai-params|Description:midjourney-job)$/i,
    aiRelated: true,
    scope: "generation",
    summary:
      "The file contains metadata fields commonly written by AI image generators. We don't show the contents.",
  },
  {
    id: "edit-tool",
    field: /^(Software|xmp:CreatorTool|Generator)$/i,
    value:
      /\b(?:adobe|photoshop|lightroom|capture[\s_-]+one|gimp|affinity|pixelmator|photomator|darktable|rawtherapee|canva|figma|snapseed|vsco|procreate)\b/i,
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
  if (entry.source === "jpeg-iptc") return "iptc";
  if (
    entry.source === "jpeg-exif" ||
    entry.source === "png-exif" ||
    entry.source === "webp-exif" ||
    entry.source === "avif-exif"
  ) {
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
