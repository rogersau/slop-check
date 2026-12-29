/**
 * Pure, honest Generator & Tool Attribution engine.
 *
 * Aggregates ONLY real Layer 1/2 evidence (signed C2PA Content Credentials,
 * open/stealth local watermarks, structured EXIF/XMP/IPTC/PNG metadata tags,
 * and authoritative remote provenance/watermark findings).
 *
 * Epistemic guardrails:
 * - NEVER guesses a specific generator brand from the binary visual AI score.
 * - NEVER treats non-AI editors (Photoshop, Lightroom, GIMP) or cameras
 *   (Google Pixel, Nikon) as AI generators without explicit AI declarations.
 * - Marks entries `trustLevel: "verified"` ONLY for cryptographically Trusted
 *   C2PA AI credentials or authoritative remote provider watermark / trusted
 *   C2PA detections. Everything else (untrusted/invalid C2PA, local DwtDct or
 *   stealth watermarks, unsigned metadata) is strictly `trustLevel: "clue"`.
 * - When Visual AI flags an unmarked image with ZERO tool tags, returns
 *   `status: "unknown-unmarked"` explaining honestly why a binary visual model
 *   cannot identify which generator brand made an unmarked image.
 */

import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import type { VisualModelResult } from "../analysis/visualModel";
import type { LocalWatermarkReport } from "../analysis/watermarks";
import type { Finding } from "./analysis";

export type GeneratorTrustLevel = "verified" | "clue";

export type GeneratorFamily =
  | "OpenAI"
  | "Adobe"
  | "Google"
  | "Microsoft"
  | "Midjourney"
  | "Stable Diffusion"
  | "Black Forest Labs"
  | "ComfyUI"
  | "InvokeAI"
  | "SwarmUI"
  | "NovelAI"
  | "xAI"
  | "Ideogram"
  | "Recraft"
  | "Meta"
  | "Amazon"
  | "Open-Source / Local Diffusion"
  | "Other AI Tool";

export type GeneratorAttributionEntry = {
  toolName: string;
  family: GeneratorFamily;
  trustLevel: GeneratorTrustLevel;
  evidenceLabel: string;
  detail: string;
};

export type GeneratorAttributionStatus =
  | "attributed-verified"
  | "attributed-clue"
  | "unknown-unmarked"
  | "none";

export type GeneratorAttributionResult = {
  status: GeneratorAttributionStatus;
  headline: string;
  summary: string;
  entries: GeneratorAttributionEntry[];
  caveat: string;
};

export type DeriveGeneratorAttributionInput = {
  c2pa?: C2paReport | null;
  watermarks?: LocalWatermarkReport | null;
  metadata?: MetadataReport | null;
  forensics?: ForensicContext | null;
  remoteFindings?: readonly Finding[] | null;
  visualResult?: Pick<VisualModelResult, "verdict" | "aiScore" | "scanMode" | "modelLabel"> | null;
};

type ToolMatch = {
  toolName: string;
  family: GeneratorFamily;
};

type CuratedToolRule = {
  pattern: RegExp;
  toolName: string;
  family: GeneratorFamily;
  /** When true, only matches in C2PA if AI actions/ingredients are explicitly declared. */
  requireAiContextInC2pa?: boolean;
};

const CURATED_TOOL_RULES: readonly CuratedToolRule[] = [
  // OpenAI (ChatGPT / DALL-E / GPT Image / Sora)
  {
    pattern: /\bdall[-·\s]?e(?:\s*[23])?\b/i,
    toolName: "OpenAI DALL-E",
    family: "OpenAI",
  },
  {
    pattern: /\b(?:chatgpt|gpt[-_\s]*image(?:[-_\s]*\d+(?:\.\d+)?)?)\b/i,
    toolName: "OpenAI ChatGPT / GPT Image",
    family: "OpenAI",
  },
  {
    pattern: /\bsora[\s._-]+(?:ai|video|image|[1-9]\d?(?:\.\d+)?)\b/i,
    toolName: "OpenAI Sora",
    family: "OpenAI",
  },
  {
    pattern: /\bopenai\b/i,
    toolName: "OpenAI (ChatGPT / DALL-E)",
    family: "OpenAI",
  },

  // Adobe Firefly (never plain Photoshop without AI context)
  {
    pattern:
      /\b(?:adobe[\s_-]+firefly|firefly[\s._-]+(?:image|ai|gen(?:erative)?|model|v?[1-9]\d?(?:\.\d+)?))\b/i,
    toolName: "Adobe Firefly",
    family: "Adobe",
  },
  {
    pattern: /\bfirefly\b/i,
    toolName: "Adobe Firefly",
    family: "Adobe",
    requireAiContextInC2pa: true,
  },

  // Google Imagen / Gemini (never plain Google Pixel camera without AI context)
  {
    pattern: /\b(?:google[\s_-]+imagen|imagen[\s._-]*(?:[1-9]\d?(?:\.\d+)?|fast|ultra))\b/i,
    toolName: "Google Imagen",
    family: "Google",
  },
  {
    pattern:
      /\b(?:google[\s_-]+gemini|gemini[\s._-]+(?:ai|pro|flash|ultra|nano|image|imagen|exp|live|advanced|[1-9]\d?\.\d+|[1-9]\d?[\s._-]+(?:pro|flash|ultra|nano|image|exp|live|thinking))|nano[-_\s]+banana)\b/i,
    toolName: "Google Gemini / Imagen",
    family: "Google",
  },
  {
    pattern: /\bgoogle[\s_-]+ai\b/i,
    toolName: "Google AI (Imagen / Gemini)",
    family: "Google",
  },

  // Microsoft Designer / Bing Image Creator
  {
    pattern: /\bmicrosoft[\s_-]+designer\b/i,
    toolName: "Microsoft Designer",
    family: "Microsoft",
  },
  {
    pattern: /\bbing[\s_-]+image[\s_-]+creator\b/i,
    toolName: "Microsoft Bing Image Creator",
    family: "Microsoft",
  },

  // Midjourney
  {
    pattern: /\bmidjourney\b/i,
    toolName: "Midjourney",
    family: "Midjourney",
  },

  // ComfyUI
  {
    pattern: /\bcomfyui\b/i,
    toolName: "ComfyUI",
    family: "ComfyUI",
  },

  // AUTOMATIC1111 / Forge
  {
    pattern:
      /\b(?:automatic1111|a1111|sd[\s_-]*webui[\s_-]*forge|stable[\s_-]+diffusion[\s_-]+webui[\s_-]*forge|webui[\s_-]*reforge)\b/i,
    toolName: "AUTOMATIC1111 / Forge",
    family: "Stable Diffusion",
  },

  // InvokeAI
  {
    pattern: /\binvokeai\b/i,
    toolName: "InvokeAI",
    family: "InvokeAI",
  },

  // SwarmUI
  {
    pattern: /\bswarmui\b/i,
    toolName: "SwarmUI",
    family: "SwarmUI",
  },

  // Black Forest Labs / Flux
  {
    pattern:
      /\b(?:black[\s_-]+forest[\s_-]+labs|flux(?:[._-][1-9]\d?(?:\.\d+)*|[\s_-]+(?:[1-9]\d?(?:\.\d+)*|dev|schnell|pro|kontext|ultra|fill|canny|depth|redux|ai)))\b/i,
    toolName: "Black Forest Labs Flux",
    family: "Black Forest Labs",
  },

  // Stable Diffusion / SDXL & ecosystem UIs
  {
    pattern: /\b(?:sdxl|stable[-_\s]+diffusion[-_\s]+xl)\b/i,
    toolName: "Stable Diffusion XL (SDXL)",
    family: "Stable Diffusion",
  },
  {
    pattern: /\b(?:stable[-_\s]+diffusion|stability[\s_-]+ai|dreamstudio)\b/i,
    toolName: "Stable Diffusion",
    family: "Stable Diffusion",
  },
  {
    pattern: /\bfooocus\b/i,
    toolName: "Fooocus (Stable Diffusion)",
    family: "Stable Diffusion",
  },
  {
    pattern: /\bdraw[\s_-]+things\b/i,
    toolName: "Draw Things",
    family: "Open-Source / Local Diffusion",
  },
  {
    pattern: /\bcivitai\b/i,
    toolName: "Civitai Generator",
    family: "Open-Source / Local Diffusion",
  },

  // NovelAI
  {
    pattern: /\bnovelai\b/i,
    toolName: "NovelAI",
    family: "NovelAI",
  },

  // xAI / Grok
  {
    pattern: /\b(?:xai[\s_-]+grok|grok[\s._-]+(?:ai|imagine|image|aurora|[1-9]\d?(?:\.\d+)?))\b/i,
    toolName: "xAI Grok",
    family: "xAI",
  },

  // Ideogram
  {
    pattern: /\bideogram\b/i,
    toolName: "Ideogram",
    family: "Ideogram",
  },

  // Recraft
  {
    pattern: /\brecraft\b/i,
    toolName: "Recraft",
    family: "Recraft",
  },

  // Meta AI
  {
    pattern: /\bmeta[\s_-]+ai\b/i,
    toolName: "Meta AI",
    family: "Meta",
  },

  // Amazon Titan / Nova Canvas
  {
    pattern: /\b(?:amazon[\s_-]+(?:titan|nova[\s_-]+canvas)|nova[\s_-]+canvas)\b/i,
    toolName: "Amazon Nova Canvas / Titan",
    family: "Amazon",
  },

  // Other curated AI tools from metadataRules.ts
  {
    pattern: /\bleonardo[\s._-]+(?:ai|phoenix|diffusion|kino|vision)\b/i,
    toolName: "Leonardo AI",
    family: "Other AI Tool",
  },
  {
    pattern: /\bplayground[\s_-]*ai\b/i,
    toolName: "Playground AI",
    family: "Other AI Tool",
  },
  {
    pattern: /\bkrea[\s._-]+(?:ai|realtime|image|video|flux)\b/i,
    toolName: "Krea AI",
    family: "Other AI Tool",
  },
  {
    pattern: /\bbria[\s._-]+(?:ai|fibo|image|diffusion)\b/i,
    toolName: "Bria AI",
    family: "Other AI Tool",
  },
  {
    pattern: /\bluma[\s._-]+(?:ai|labs|dream[\s_-]+machine|photon|ray)\b/i,
    toolName: "Luma AI",
    family: "Other AI Tool",
  },
  {
    pattern: /\brunway[\s._-]*(?:ml|ai|gen[-_\s]*\d+)\b/i,
    toolName: "Runway",
    family: "Other AI Tool",
  },
  {
    pattern: /\bseedream\b/i,
    toolName: "Seedream",
    family: "Other AI Tool",
  },
  {
    pattern: /\bqwen[-_\s]*image\b/i,
    toolName: "Qwen Image",
    family: "Other AI Tool",
  },
];

type StructuralFieldRule = {
  pattern: RegExp;
  toolName: string;
  family: GeneratorFamily;
  evidenceLabel: string;
  detail: string;
};

const STRUCTURAL_METADATA_FIELD_RULES: readonly StructuralFieldRule[] = [
  {
    pattern: /^Description:midjourney-job$/i,
    toolName: "Midjourney",
    family: "Midjourney",
    evidenceLabel: "Midjourney Job ID metadata",
    detail:
      "Found a Midjourney UUID Job ID pattern in PNG Description metadata (contents redacted; editable clue, not cryptographic proof).",
  },
  {
    pattern: /^(?:prompt:comfyui-graph|workflow|comfyui)$/i,
    toolName: "ComfyUI",
    family: "ComfyUI",
    evidenceLabel: "ComfyUI workflow metadata",
    detail:
      "Found ComfyUI node-graph or workflow JSON metadata embedded in the file (contents redacted; editable clue, not cryptographic proof).",
  },
  {
    pattern: /^(?:parameters|UserComment:ai-parameters)$/i,
    toolName: "AUTOMATIC1111 / Forge",
    family: "Stable Diffusion",
    evidenceLabel: "SD WebUI parameters metadata",
    detail:
      "Found Stable Diffusion WebUI generation parameters metadata (commonly written by AUTOMATIC1111, Forge, or compatible tools; contents redacted).",
  },
  {
    pattern: /^(?:invokeai_metadata|invokeai_graph|sd-metadata|dream)$/i,
    toolName: "InvokeAI",
    family: "InvokeAI",
    evidenceLabel: "InvokeAI metadata chunk",
    detail:
      "Found InvokeAI generation metadata chunks embedded in the file (contents redacted; editable clue, not cryptographic proof).",
  },
  {
    pattern: /^sui_image_params$/i,
    toolName: "SwarmUI",
    family: "SwarmUI",
    evidenceLabel: "SwarmUI metadata chunk",
    detail:
      "Found SwarmUI generation parameter fields (sui_image_params) embedded in the file (contents redacted; editable clue).",
  },
  {
    pattern: /^(?:Comment:novelai-params|novelai_metadata)$/i,
    toolName: "NovelAI",
    family: "NovelAI",
    evidenceLabel: "NovelAI metadata chunk",
    detail:
      "Found NovelAI generation parameter fields embedded in the file (contents redacted; editable clue, not cryptographic proof).",
  },
  {
    pattern: /^generation_data$/i,
    toolName: "Local Diffusion Tool (generation_data)",
    family: "Open-Source / Local Diffusion",
    evidenceLabel: "Generation metadata chunk",
    detail:
      "Found an embedded generation_data metadata field commonly written by local diffusion tools (contents redacted; editable clue).",
  },
];

const METADATA_VALUE_FIELDS = /^(?:Software|xmp:CreatorTool|Generator|iptc:Credit|iptc:Source)$/i;

function sanitizeLabel(raw: string, maxLength = 72): string {
  let out = "";
  for (const ch of raw) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) continue;
    out += ch;
    if (out.length >= maxLength) break;
  }
  return out.replace(/\s+/g, " ").trim();
}

function matchCuratedTool(
  text: string,
  options: { inC2paWithAi?: boolean } = {},
): ToolMatch | null {
  const cleaned = sanitizeLabel(text, 240);
  if (!cleaned) return null;

  for (const rule of CURATED_TOOL_RULES) {
    if (rule.requireAiContextInC2pa && !options.inC2paWithAi) continue;
    if (rule.pattern.test(cleaned)) {
      return { toolName: rule.toolName, family: rule.family };
    }
  }

  // Vendor-level C2PA matches ONLY when the signed C2PA manifest explicitly declares AI actions/ingredients.
  if (options.inC2paWithAi) {
    if (/\badobe\b/i.test(cleaned)) {
      return /\bphotoshop\b/i.test(cleaned)
        ? { toolName: "Adobe Photoshop (Generative AI)", family: "Adobe" }
        : { toolName: "Adobe Firefly / Adobe AI", family: "Adobe" };
    }
    if (/\bgoogle\b/i.test(cleaned)) {
      return { toolName: "Google AI (Imagen / Gemini)", family: "Google" };
    }
    if (/\bmicrosoft\b/i.test(cleaned)) {
      return { toolName: "Microsoft Designer / Copilot", family: "Microsoft" };
    }
  }

  return null;
}

function describeC2paScope(c2pa: C2paReport): "generation" | "edit" | "ingredient" | "unknown" {
  if (c2pa.actions.some((action) => action.aiRelated && action.scope === "generation")) {
    return "generation";
  }
  if (c2pa.actions.some((action) => action.aiRelated && action.scope === "edit")) {
    return "edit";
  }
  if (c2pa.ingredients.some((ingredient) => ingredient.aiRelated)) {
    return "ingredient";
  }
  if (c2pa.findings.some((finding) => finding.aiRelated && finding.scope === "generation")) {
    return "generation";
  }
  if (c2pa.findings.some((finding) => finding.aiRelated && finding.scope === "edit")) {
    return "edit";
  }
  if (c2pa.findings.some((finding) => finding.aiRelated && finding.scope === "ingredient")) {
    return "ingredient";
  }
  return "unknown";
}

function c2paScopePhrase(scope: "generation" | "edit" | "ingredient" | "unknown"): string {
  if (scope === "generation") return "AI image generation";
  if (scope === "edit") return "AI-assisted editing";
  if (scope === "ingredient") return "an AI-marked ingredient in edit history";
  return "AI involvement";
}

function extractC2paAttributions(c2pa: C2paReport): GeneratorAttributionEntry[] {
  if (!c2pa.manifestPresent) return [];

  const hasAiAction =
    c2pa.actions.some((action) => action.aiRelated) ||
    c2pa.ingredients.some((ingredient) => ingredient.aiRelated) ||
    c2pa.findings.some((finding) => finding.aiRelated && finding.detection === "detected");

  const scope = describeC2paScope(c2pa);
  const candidates: string[] = [
    ...c2pa.claimGenerator,
    ...(c2pa.signature?.issuer ? [c2pa.signature.issuer] : []),
    ...(c2pa.signature?.commonName ? [c2pa.signature.commonName] : []),
  ];

  // Match against explicit AI generator claimGenerator/issuer entries first.
  // Plain Adobe Photoshop or Google Pixel capture manifests WITHOUT AI actions never match.
  let matched: ToolMatch | null = null;
  let matchedSourceText: string | null = null;

  for (const candidate of candidates) {
    const hit = matchCuratedTool(candidate, { inC2paWithAi: hasAiAction });
    if (hit) {
      // Only attribute if C2PA declared AI actions/ingredients, OR the claim generator itself is
      // unambiguously a dedicated AI generator (e.g. OpenAI / Firefly / Imagen / Midjourney).
      const isDedicatedAiTool =
        hasAiAction ||
        hit.family === "OpenAI" ||
        hit.family === "Midjourney" ||
        hit.family === "Black Forest Labs" ||
        hit.family === "Ideogram" ||
        hit.family === "Recraft" ||
        hit.toolName === "Adobe Firefly" ||
        hit.toolName === "Google Imagen" ||
        hit.toolName === "Microsoft Designer" ||
        hit.toolName === "Microsoft Bing Image Creator";
      if (isDedicatedAiTool) {
        matched = hit;
        matchedSourceText = sanitizeLabel(candidate);
        break;
      }
    }
  }

  // If C2PA explicitly declares AI actions/ingredients with another claim generator or signer,
  // record the exact sanitized agent/issuer instead of hiding it.
  if (!matched && hasAiAction) {
    const rawFallback =
      c2pa.claimGenerator[0] ?? c2pa.signature?.issuer ?? c2pa.signature?.commonName ?? null;
    const cleaned = rawFallback ? sanitizeLabel(rawFallback.replace(/\/[\d.]+.*$/, "")) : "";
    if (cleaned.length > 0) {
      matched = { toolName: cleaned, family: "Other AI Tool" };
      matchedSourceText = sanitizeLabel(rawFallback ?? cleaned);
    }
  }

  if (!matched) return [];

  const scopeText = c2paScopePhrase(scope);
  const issuerNote = c2pa.signature?.issuer
    ? ` Signed by ${sanitizeLabel(c2pa.signature.issuer)}.`
    : "";
  const agentNote =
    matchedSourceText && matchedSourceText !== c2pa.signature?.issuer
      ? ` Claim generator: ${matchedSourceText}.`
      : "";

  if (c2pa.validationState === "Trusted" && hasAiAction) {
    return [
      {
        toolName: matched.toolName,
        family: matched.family,
        trustLevel: "verified",
        evidenceLabel: "Verified C2PA credential",
        detail: `Trusted cryptographic Content Credentials declare ${scopeText}.${issuerNote}${agentNote}`,
      },
    ];
  }

  if (c2pa.validationState === "Valid") {
    return [
      {
        toolName: matched.toolName,
        family: matched.family,
        trustLevel: "clue",
        evidenceLabel: "C2PA credential (untrusted signer)",
        detail: `Cryptographically intact Content Credentials mention ${scopeText}, but the signing certificate is not on the trusted list.${issuerNote}${agentNote}`,
      },
    ];
  }

  return [
    {
      toolName: matched.toolName,
      family: matched.family,
      trustLevel: "clue",
      evidenceLabel:
        c2pa.validationState === "Invalid"
          ? "Invalid C2PA credential"
          : "Unverified C2PA credential",
      detail:
        c2pa.validationState === "Invalid"
          ? `Found in a C2PA manifest whose signature failed verification — treat as an unverified clue only.${agentNote}`
          : `Found in a C2PA manifest whose verification state was incomplete — treat as an unverified clue only.${agentNote}`,
    },
  ];
}

function extractWatermarkAttributions(
  watermarks: LocalWatermarkReport,
): GeneratorAttributionEntry[] {
  const entries: GeneratorAttributionEntry[] = [];
  for (const hit of watermarks.hits) {
    if (!hit.aiRelated) continue;
    if (hit.technique === "sd-dwtdct") {
      const isV1 = /^StableDiffusionV1/i.test(hit.variant);
      const toolName = isV1 ? "Stable Diffusion v1" : "Stable Diffusion / Diffusers (SDXL / SD v2)";
      const accuracyText =
        typeof hit.bitAccuracy === "number" && Number.isFinite(hit.bitAccuracy)
          ? ` (${Math.round(hit.bitAccuracy * 100)}% watermark bit match)`
          : "";
      entries.push({
        toolName,
        family: "Stable Diffusion",
        trustLevel: "clue",
        evidenceLabel: "DwtDct watermark",
        detail: `Matched the open-source Stable Diffusion / Diffusers DwtDct frequency watermark (${sanitizeLabel(hit.variant)})${accuracyText}. Shared across open diffusion pipelines — local clue, not a cryptographic signature.`,
      });
      continue;
    }

    if (hit.technique === "stealth-pnginfo") {
      entries.push({
        toolName: "NovelAI / Stealth PNGInfo tool",
        family: "NovelAI",
        trustLevel: "clue",
        evidenceLabel: "Stealth PNG watermark",
        detail: `Detected hidden pixel-bit stealth PNG metadata (${sanitizeLabel(hit.variant)}; contents redacted). Commonly written by NovelAI and AUTOMATIC1111 stealth-pnginfo extensions — local clue, not cryptographic proof.`,
      });
    }
  }
  return entries;
}

function extractMetadataAttributions(
  metadata: MetadataReport | null | undefined,
  forensics: ForensicContext | null | undefined,
): GeneratorAttributionEntry[] {
  const entries: GeneratorAttributionEntry[] = [];

  if (metadata) {
    for (const entry of metadata.entries) {
      const structural = STRUCTURAL_METADATA_FIELD_RULES.find((rule) =>
        rule.pattern.test(entry.field),
      );
      if (structural) {
        entries.push({
          toolName: structural.toolName,
          family: structural.family,
          trustLevel: "clue",
          evidenceLabel: structural.evidenceLabel,
          detail: structural.detail,
        });
        continue;
      }

      if (entry.value !== null && METADATA_VALUE_FIELDS.test(entry.field)) {
        const matched = matchCuratedTool(entry.value);
        if (matched) {
          entries.push({
            toolName: matched.toolName,
            family: matched.family,
            trustLevel: "clue",
            evidenceLabel: `${entry.source} (${entry.field})`,
            detail: `Unsigned metadata field "${entry.field}" reads "${sanitizeLabel(entry.value)}". Metadata is easily edited or stripped — treat as a clue, not proof.`,
          });
        }
      }
    }
  }

  if (forensics?.software) {
    for (const softwareValue of forensics.software) {
      const matched = matchCuratedTool(softwareValue);
      if (!matched) continue;
      // Avoid duplicating a metadata entry already extracted from `metadata.entries` for the same tool.
      const alreadyFound = entries.some(
        (existing) => existing.family === matched.family && existing.toolName === matched.toolName,
      );
      if (alreadyFound) continue;
      entries.push({
        toolName: matched.toolName,
        family: matched.family,
        trustLevel: "clue",
        evidenceLabel: "Software metadata tag",
        detail: `Unsigned software metadata tag reads "${sanitizeLabel(softwareValue)}". Metadata is easily edited or stripped — treat as a clue, not proof.`,
      });
    }
  }

  return entries;
}

function extractRemoteAttributions(
  remoteFindings: readonly Finding[],
): GeneratorAttributionEntry[] {
  const entries: GeneratorAttributionEntry[] = [];
  for (const finding of remoteFindings) {
    if (finding.detection !== "detected" || !finding.aiRelated) continue;

    // Statistical remote classifiers (e.g., Google Verify AI likelihood) do NOT identify
    // which generator brand created an image — never misattribute them as generator origin.
    if (finding.kind === "unknown") continue;

    const searchText = [finding.issuer, finding.model, finding.summary]
      .filter((part): part is string => typeof part === "string" && part.length > 0)
      .join(" ");

    const matched = matchCuratedTool(searchText, { inC2paWithAi: finding.kind === "c2pa" });

    if (finding.kind === "watermark") {
      const baseFamily: GeneratorFamily = matched?.family ?? "Other AI Tool";
      const modelSuffix = finding.model ? ` (${sanitizeLabel(finding.model)})` : "";
      const toolName = matched
        ? finding.model && !matched.toolName.toLowerCase().includes(finding.model.toLowerCase())
          ? `${matched.toolName}${modelSuffix}`
          : matched.toolName
        : finding.issuer
          ? `${sanitizeLabel(finding.issuer)}${modelSuffix}`
          : `Remote provider watermark (${sanitizeLabel(finding.technique)})`;
      const timestampNote = finding.generatedAt
        ? ` Reported timestamp: ${sanitizeLabel(finding.generatedAt)}.`
        : "";

      entries.push({
        toolName,
        family: baseFamily,
        trustLevel: "verified",
        evidenceLabel: "Remote provider watermark",
        detail: `${sanitizeLabel(finding.summary, 180)}${timestampNote}`,
      });
      continue;
    }

    if (finding.kind === "c2pa") {
      const isTrusted = finding.validation === "trusted";
      const baseFamily: GeneratorFamily = matched?.family ?? "Other AI Tool";
      const modelSuffix = finding.model ? ` (${sanitizeLabel(finding.model)})` : "";
      const toolName = matched
        ? finding.model && !matched.toolName.toLowerCase().includes(finding.model.toLowerCase())
          ? `${matched.toolName}${modelSuffix}`
          : matched.toolName
        : finding.issuer
          ? `${sanitizeLabel(finding.issuer)}${modelSuffix}`
          : "C2PA AI credential (remote)";

      entries.push({
        toolName,
        family: baseFamily,
        trustLevel: isTrusted ? "verified" : "clue",
        evidenceLabel: isTrusted ? "Remote verified C2PA" : "Remote C2PA (untrusted signer)",
        detail: sanitizeLabel(finding.summary, 200),
      });
    }
  }
  return entries;
}

function dedupeAndSortEntries(
  rawEntries: readonly GeneratorAttributionEntry[],
): GeneratorAttributionEntry[] {
  const seen = new Map<string, GeneratorAttributionEntry>();
  for (const entry of rawEntries) {
    const key = `${entry.family}::${entry.toolName}::${entry.evidenceLabel}`;
    const existing = seen.get(key);
    if (!existing) {
      seen.set(key, entry);
      continue;
    }
    if (existing.trustLevel !== "verified" && entry.trustLevel === "verified") {
      seen.set(key, entry);
    }
  }
  const list = Array.from(seen.values());
  list.sort((a, b) => {
    if (a.trustLevel === b.trustLevel) return 0;
    return a.trustLevel === "verified" ? -1 : 1;
  });
  return list;
}

/**
 * Aggregates real Layer 1/2 provenance, watermark, metadata, and remote
 * provider evidence into an honest generator/tool attribution summary.
 */
export function deriveGeneratorAttribution(
  input: DeriveGeneratorAttributionInput,
): GeneratorAttributionResult {
  const rawEntries: GeneratorAttributionEntry[] = [
    ...(input.c2pa ? extractC2paAttributions(input.c2pa) : []),
    ...(input.remoteFindings ? extractRemoteAttributions(input.remoteFindings) : []),
    ...(input.watermarks ? extractWatermarkAttributions(input.watermarks) : []),
    ...extractMetadataAttributions(input.metadata, input.forensics),
  ];

  const entries = dedupeAndSortEntries(rawEntries);

  if (entries.length > 0) {
    const verifiedEntries = entries.filter((entry) => entry.trustLevel === "verified");
    if (verifiedEntries.length > 0) {
      const primary = verifiedEntries[0]!;
      const hasExtraClues = entries.length > verifiedEntries.length;
      const headline =
        verifiedEntries.length === 1
          ? `Verified generator record: ${primary.toolName}`
          : `Verified generator records (${verifiedEntries.length} signed signals)`;
      const summary = hasExtraClues
        ? `${primary.toolName} was identified through a verified provenance signal, alongside ${entries.length - verifiedEntries.length} unverified metadata or watermark clue${entries.length - verifiedEntries.length === 1 ? "" : "s"}.`
        : `${primary.toolName} was identified through a verified provenance signal recorded in this file.`;
      return {
        status: "attributed-verified",
        headline,
        summary,
        entries,
        caveat:
          "Verified credentials confirm the signed tool record, not whether the depicted scene is real or whether earlier edits occurred before signing.",
      };
    }

    const primary = entries[0]!;
    const headline =
      entries.length === 1
        ? `Possible tool clue: ${primary.toolName}`
        : `Possible AI tool clues (${entries.length} signals)`;
    const summary =
      entries.length === 1
        ? `Unverified file evidence points toward ${primary.toolName}, but metadata tags, open watermarks, and untrusted certificates can be edited or copied.`
        : `Multiple unverified clues reference AI tools (${entries.map((e) => e.toolName).join(", ")}), but unsigned metadata and open watermarks are not cryptographic proof.`;
    return {
      status: "attributed-clue",
      headline,
      summary,
      entries,
      caveat:
        "Clues from EXIF/XMP/PNG metadata, open watermarks, or untrusted C2PA manifests are editable and never prove which tool created the image.",
    };
  }

  const visualFlagged =
    input.visualResult?.verdict === "strong-ai-visual" ||
    input.visualResult?.verdict === "moderate-ai-visual";

  if (visualFlagged) {
    return {
      status: "unknown-unmarked",
      headline: "Generator brand unknown (unmarked image)",
      summary:
        "The on-device visual AI scan flagged AI-like visual patterns, but this image carries no Content Credentials, open watermarks, or generator metadata tags. Because the binary visual scan looks for overall AI patterns rather than brand-specific fingerprints, it cannot reliably guess which specific generator brand (such as Midjourney, DALL-E, Flux, or Imagen) made an unmarked image.",
      entries: [],
      caveat:
        "Visual AI scores are heuristic clues — not proof of AI authorship and never a reliable way to identify a specific generator brand.",
    };
  }

  return {
    status: "none",
    headline: "No generator or AI tool attribution found",
    summary:
      "No Content Credentials, open watermarks, or metadata tags naming an AI generator were found in this file.",
    entries: [],
    caveat:
      "Absence of generator tags does not prove an image is human-made — social platforms, messaging apps, and screenshots routinely strip metadata.",
  };
}
