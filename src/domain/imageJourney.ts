import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import { METADATA_RULES } from "../analysis/metadataRules";

export const NON_CHRONOLOGY_DISCLAIMER =
  "These entries come from embedded declarations and file clues, not a complete or independently verified timeline. Their order does not prove when each step happened.";

export type JourneyVerificationBadge =
  | "verified-trusted"
  | "verified-untrusted"
  | "verification-failed"
  | "verification-incomplete"
  | "unverified-clue";

export type JourneyStepKind =
  | "c2pa-signer"
  | "c2pa-action"
  | "c2pa-ingredients"
  | "exif-camera"
  | "iptc-source"
  | "software-clue"
  | "ai-metadata-clue"
  | "jpeg-clue"
  | "delivery-clue";

export type JourneyStepTone = "verified" | "ai" | "caution" | "warn" | "neutral";

export type JourneyStep = {
  id: string;
  group: "signed" | "unverified";
  kind: JourneyStepKind;
  title: string;
  description: string;
  badge: string;
  tone: JourneyStepTone;
  scopeLabel?: string;
  meta?: string[];
};

export type ImageJourneyData = {
  hasAnySteps: boolean;
  nonChronologyDisclaimer: string;
  signedSection: {
    present: boolean;
    remoteReferenced: boolean;
    status: JourneyVerificationBadge | "absent";
    statusLabel: string;
    verificationSummary: string;
    steps: JourneyStep[];
    omittedActions: number;
  };
  unverifiedSection: {
    statusLabel: string;
    disclaimer: string;
    steps: JourneyStep[];
  };
};

export type ImageJourneyInput = {
  c2pa?: C2paReport | null;
  forensics?: ForensicContext | null;
  metadata?: MetadataReport | null;
};

const MAX_JOURNEY_ACTIONS = 20;
const MAX_SAFE_STR = 120;

const ACTION_LABELS: Record<string, string> = {
  "c2pa.created": "Image created",
  "c2pa.opened": "Existing image opened",
  "c2pa.edited": "Content edited",
  "c2pa.cropped": "Image cropped",
  "c2pa.resized": "Image resized",
  "c2pa.resized.proportional": "Image resized proportionally",
  "c2pa.orientation": "Orientation changed",
  "c2pa.converted": "File format converted",
  "c2pa.repackaged": "File container changed",
  "c2pa.transcoded": "Image encoding changed",
  "c2pa.placed": "Source material added",
  "c2pa.removed": "Source material removed",
  "c2pa.deleted": "Content removed",
  "c2pa.drawing": "Drawing tools used",
  "c2pa.addedText": "Text added",
  "c2pa.adjustedColor": "Colour adjusted",
  "c2pa.color_adjustments": "Colour adjusted",
  "c2pa.filtered": "Appearance filter applied",
  "c2pa.enhanced": "Image enhanced",
  "c2pa.edited.metadata": "File metadata edited",
  "c2pa.published": "Image published",
  "c2pa.redacted": "Earlier assertion redacted",
  "c2pa.watermarked": "Watermark insertion declared",
  "c2pa.watermarked.bound": "Watermark insertion declared",
  "c2pa.watermarked.unbound": "Watermark insertion declared",
};

const AI_TOOL_RE = METADATA_RULES.find((r) => r.id === "generator-tool")?.value;
const EDIT_TOOL_RE = METADATA_RULES.find((r) => r.id === "edit-tool")?.value;
const AI_REDACTED_FIELD_RE =
  /^(?:parameters|workflow|invokeai_metadata|invokeai_graph|sd-metadata|dream|sui_image_params|generation_data|novelai_metadata|comfyui|UserComment:ai-parameters|prompt:comfyui-graph|Comment:novelai-params|Description:midjourney-job)$/i;

function sanitizeText(value: string | null | undefined): string | null {
  if (!value) return null;
  let out = "";
  let count = 0;
  for (const ch of value) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) continue;
    out += ch;
    count += 1;
    if (count >= MAX_SAFE_STR) break;
  }
  const trimmed = out.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function formatSignatureTime(raw: string | null | undefined): string | null {
  const clean = sanitizeText(raw);
  if (!clean) return null;
  const iso = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/.exec(clean);
  if (iso) return `${iso[1]} ${iso[2]} UTC`;
  return clean;
}

function resolveC2paStatus(c2pa: C2paReport): {
  status: JourneyVerificationBadge;
  statusLabel: string;
  verificationSummary: string;
  baseTone: JourneyStepTone;
  stepBadge: string;
} {
  const baseFinding = c2pa.findings.find((finding) => finding.technique === "c2pa");
  const validation = baseFinding?.validation;

  if (validation === "trusted" || (!validation && c2pa.validationState === "Trusted")) {
    return {
      status: "verified-trusted",
      statusLabel: "Cryptographically verified · Trusted signer",
      verificationSummary:
        "Signature and integrity checks passed, and the signer chains to the bundled local trust policy.",
      baseTone: "verified",
      stepBadge: "Verified signed record",
    };
  }
  if (validation === "valid_untrusted" || (!validation && c2pa.validationState === "Valid")) {
    return {
      status: "verified-untrusted",
      statusLabel: "Valid signature · Signer not trusted",
      verificationSummary:
        "The cryptographic signature checks out, but the signer is not in the bundled local trust list. Treat the identity as unconfirmed.",
      baseTone: "caution",
      stepBadge: "Signed (signer unverified)",
    };
  }
  if (validation === "invalid" || (!validation && c2pa.validationState === "Invalid")) {
    return {
      status: "verification-failed",
      statusLabel: "Verification failed · Treat as unverified",
      verificationSummary:
        "This record failed signature or integrity verification. Treat its declarations as unverified.",
      baseTone: "warn",
      stepBadge: "Failed verification",
    };
  }
  return {
    status: "verification-incomplete",
    statusLabel: "Incomplete verification · Treat as unverified",
    verificationSummary:
      "This record could not be fully verified offline. Treat its declarations as unverified.",
    baseTone: "caution",
    stepBadge: "Incomplete record",
  };
}

export function deriveImageJourney(input: ImageJourneyInput): ImageJourneyData {
  const c2pa = input.c2pa ?? null;
  const forensics = input.forensics ?? null;
  const metadata = input.metadata ?? null;

  const signedSteps: JourneyStep[] = [];
  let omittedActions = 0;

  const remoteReferenced = Boolean(
    c2pa &&
    !c2pa.manifestPresent &&
    c2pa.findings.some(
      (f) =>
        f.technique === "c2pa" && f.detection === "inconclusive" && f.validation === "incomplete",
    ),
  );

  let signedStatus: JourneyVerificationBadge | "absent" = "absent";
  let signedStatusLabel = remoteReferenced
    ? "Remote record referenced · Not fetched locally"
    : "No signed Content Credentials found";
  let signedSummary = remoteReferenced
    ? "This image points to an online Content Credential. Local checks never fetch external links, so its signed history could not be inspected."
    : "No C2PA Content Credentials were embedded in this file. Absence of a signed record does not prove the image is human-made or unedited.";

  if (c2pa && c2pa.manifestPresent && c2pa.activeLabel !== null) {
    const resolved = resolveC2paStatus(c2pa);
    signedStatus = resolved.status;
    signedStatusLabel = resolved.statusLabel;
    signedSummary = resolved.verificationSummary;

    // 1. Signer & credential overview step
    const issuer = sanitizeText(c2pa.signature?.issuer);
    const commonName = sanitizeText(c2pa.signature?.commonName);
    const signedAt = formatSignatureTime(c2pa.signature?.time);
    const generators = c2pa.claimGenerator
      .map((gen) => sanitizeText(gen))
      .filter((gen): gen is string => gen !== null)
      .slice(0, 3);

    const signerMeta: string[] = [];
    if (issuer) signerMeta.push(`Issuer: ${issuer}`);
    if (commonName && commonName !== issuer) signerMeta.push(`Certificate: ${commonName}`);
    if (signedAt) signerMeta.push(`Signed: ${signedAt}`);
    if (generators.length > 0) signerMeta.push(`Tool: ${generators.join(", ")}`);

    signedSteps.push({
      id: "signed-signer",
      group: "signed",
      kind: "c2pa-signer",
      title:
        resolved.status === "verified-trusted"
          ? "Signed Content Credential verified"
          : resolved.status === "verified-untrusted"
            ? "Signed Content Credential (unverified signer)"
            : resolved.status === "verification-failed"
              ? "Content Credential failed verification"
              : "Content Credential could not be fully verified",
      description:
        resolved.status === "verified-trusted"
          ? "A valid signature confirms this record has not been altered since signing. It still does not prove who operated the tool or whether the scene is real."
          : resolved.status === "verified-untrusted"
            ? "The signature matches the file bytes, but the signing certificate is not in the bundled trust snapshot."
            : "The file embeds a C2PA manifest, but its verification did not pass.",
      badge: resolved.stepBadge,
      tone: resolved.baseTone,
      scopeLabel:
        resolved.status === "verified-trusted"
          ? "Trusted signer"
          : resolved.status === "verified-untrusted"
            ? "Untrusted signer"
            : "Unverified",
      meta: signerMeta.length > 0 ? signerMeta : undefined,
    });

    // 2. Declared C2PA actions (bounded to 20, strictly mapped via ACTION_LABELS)
    const visibleActions = c2pa.actions.slice(0, MAX_JOURNEY_ACTIONS);
    omittedActions = Math.max(0, c2pa.actions.length - MAX_JOURNEY_ACTIONS);

    for (const [index, action] of visibleActions.entries()) {
      const label = ACTION_LABELS[action.action] ?? "Other recorded action";
      let description: string;
      let scopeLabel: string;
      let tone: JourneyStepTone = resolved.baseTone;

      if (action.aiRelated) {
        tone = resolved.status === "verification-failed" ? "warn" : "ai";
        if (action.scope === "generation") {
          scopeLabel = "AI generation";
          description =
            "The signed declaration marks this step as AI-generated media (trainedAlgorithmicMedia).";
        } else {
          scopeLabel = "AI-assisted edit";
          description =
            "The signed declaration marks this step as AI-assisted editing — not necessarily full-image generation.";
        }
      } else if (action.scope === "capture") {
        scopeLabel = "Device capture";
        description =
          "The signed declaration states capture by a camera or recording device. This does not prove the depicted scene is real.";
      } else if (action.scope === "edit") {
        scopeLabel = "Edit";
        description = "Records an editing step without declaring generative AI involvement.";
      } else {
        scopeLabel = "Recorded action";
        description = "This recorded action alone does not establish whether AI was used.";
      }

      signedSteps.push({
        id: `signed-action-${index + 1}`,
        group: "signed",
        kind: "c2pa-action",
        title: label,
        description,
        badge: resolved.stepBadge,
        tone,
        scopeLabel,
      });
    }

    // 3. Source ingredients summary (NEVER exposes raw ingredient titles/filenames)
    if (c2pa.ingredients.length > 0) {
      const total = c2pa.ingredients.length;
      const aiCount = c2pa.ingredients.filter((ing) => ing.aiRelated).length;
      signedSteps.push({
        id: "signed-ingredients",
        group: "signed",
        kind: "c2pa-ingredients",
        title:
          total === 1 ? "1 source ingredient referenced" : `${total} source ingredients referenced`,
        description:
          aiCount > 0
            ? `${aiCount} of ${total} listed source ${aiCount === 1 ? "item explicitly declares" : "items explicitly declare"} AI-related material. An AI-related ingredient does not prove the whole final image was AI-generated. Source files are not downloaded.`
            : "Source ingredients are listed in this record without AI declarations. Source filenames are withheld and external files are not downloaded.",
        badge: resolved.stepBadge,
        tone: aiCount > 0 ? "ai" : resolved.baseTone,
        scopeLabel: aiCount > 0 ? "AI ingredient only" : "Source ingredients",
        meta: [
          `${total} ${total === 1 ? "ingredient" : "ingredients"} listed`,
          ...(aiCount > 0 ? [`${aiCount} AI-declared`] : []),
        ],
      });
    }
  } else if (c2pa && c2pa.manifestPresent && c2pa.activeLabel === null) {
    signedStatus = "verification-incomplete";
    signedStatusLabel = "Signed record present · Active manifest unreadable";
    signedSummary =
      "A C2PA manifest store was detected, but no active manifest could be read locally. Treat it as unchecked.";
  }

  // Build Unverified File Clues section (strictly separated from signed C2PA)
  const unverifiedSteps: JourneyStep[] = [];

  // 1. EXIF Camera hardware clue
  if (forensics?.camera) {
    const cam = forensics.camera;
    const camName = [cam.make, cam.model].filter(Boolean).join(" ").trim();
    const meta: string[] = [];
    if (camName) meta.push(`Camera: ${camName}`);
    if (cam.lens) meta.push(`Lens: ${cam.lens}`);
    if (cam.exposure) meta.push(`Shot: ${cam.exposure}`);
    if (cam.capturedAt) meta.push(`EXIF date: ${cam.capturedAt}`);

    unverifiedSteps.push({
      id: "unverified-camera",
      group: "unverified",
      kind: "exif-camera",
      title: camName ? `Camera EXIF: ${camName}` : "Camera EXIF details present",
      description:
        "Unsigned camera metadata was found in the file header. Camera EXIF is easy to copy, edit, or strip and does not cryptographically prove a real photograph.",
      badge: "Unverified EXIF clue",
      tone: "neutral",
      scopeLabel: "Editable metadata",
      meta: meta.length > 0 ? meta : undefined,
    });
  }

  // 2. Unsigned IPTC DigitalSourceType clue
  if (forensics?.digitalSourceType) {
    const dst = forensics.digitalSourceType;
    unverifiedSteps.push({
      id: "unverified-iptc",
      group: "unverified",
      kind: "iptc-source",
      title: `Unsigned IPTC label: ${dst.label.replace(/\s*\(IPTC\)$/, "")}`,
      description:
        dst.category === "ai"
          ? "Unsigned IPTC metadata labels this file as AI-generated media. Because metadata is editable, treat this as a hint rather than proof."
          : dst.category === "ai-edit"
            ? "Unsigned IPTC metadata labels this file as AI-assisted editing. Treat as an editable hint."
            : dst.category === "capture"
              ? "Unsigned IPTC metadata labels this file as a device capture. Treat as an editable hint, not cryptographic proof."
              : "Unsigned IPTC source-type metadata is embedded in the file.",
      badge: "Unverified IPTC clue",
      tone: dst.category === "ai" || dst.category === "ai-edit" ? "ai" : "neutral",
      scopeLabel:
        dst.category === "ai"
          ? "AI generation clue"
          : dst.category === "ai-edit"
            ? "AI edit clue"
            : "Editable label",
      meta: [`Code: ${dst.code}`],
    });
  }

  // 3. Unsigned software / tool names (exclude pure C2PA claimGenerator duplicates)
  const c2paGeneratorSet = new Set(
    (c2pa?.claimGenerator ?? [])
      .map((g) => sanitizeText(g)?.toLowerCase())
      .filter((g): g is string => Boolean(g)),
  );
  const unverifiedSoftware: string[] = [];
  const seenSoft = new Set<string>();
  for (const name of forensics?.software ?? []) {
    const clean = sanitizeText(name);
    if (!clean) continue;
    const lower = clean.toLowerCase();
    if (c2paGeneratorSet.has(lower) || seenSoft.has(lower)) continue;
    seenSoft.add(lower);
    unverifiedSoftware.push(clean);
  }
  for (const entry of metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if ((local === "software" || local === "creatortool" || local === "generator") && entry.value) {
      const clean = sanitizeText(entry.value);
      if (!clean) continue;
      const lower = clean.toLowerCase();
      if (c2paGeneratorSet.has(lower) || seenSoft.has(lower)) continue;
      seenSoft.add(lower);
      unverifiedSoftware.push(clean);
    }
  }
  if (unverifiedSoftware.length > 0) {
    const hasAiSoftware = unverifiedSoftware.some((name) => AI_TOOL_RE?.test(name));
    const hasEditSoftware = unverifiedSoftware.some((name) => EDIT_TOOL_RE?.test(name));
    unverifiedSteps.push({
      id: "unverified-software",
      group: "unverified",
      kind: "software-clue",
      title: hasAiSoftware
        ? "File metadata names an AI image tool"
        : hasEditSoftware
          ? "File metadata names an editing app"
          : "File metadata names software",
      description: hasAiSoftware
        ? "Unsigned metadata references a known AI generator tool. Software tags can be edited or left behind by other apps, so treat this as a clue."
        : "Unsigned metadata references software that saved or edited the file. Editing alone does not imply AI generation.",
      badge: "Unverified file clue",
      tone: hasAiSoftware ? "ai" : "neutral",
      scopeLabel: hasAiSoftware ? "AI tool clue" : "Editing hint",
      meta: unverifiedSoftware.slice(0, 4),
    });
  }

  // 4. Hidden AI prompt / workflow metadata fields (never expose contents!)
  const aiRedactedEntries = (metadata?.entries ?? []).filter(
    (entry) => entry.value === null && AI_REDACTED_FIELD_RE.test(entry.field),
  );
  if (aiRedactedEntries.length > 0) {
    const fieldNames = [...new Set(aiRedactedEntries.map((entry) => entry.field))].slice(0, 4);
    unverifiedSteps.push({
      id: "unverified-ai-params",
      group: "unverified",
      kind: "ai-metadata-clue",
      title: "Hidden AI generator settings embedded",
      description:
        "The file contains metadata fields typically written by AI image generators (such as prompt parameters or workflow graphs). Contents are withheld for privacy; metadata can still be forged or stripped.",
      badge: "Unverified file clue",
      tone: "ai",
      scopeLabel: "Hidden AI metadata",
      meta: fieldNames.map((name) => `Field: ${name} (hidden)`),
    });
  }

  // 5. JPEG compression / re-save clue
  const fp = forensics?.jpegFingerprint;
  if (fp && (fp.doubleCompressionSuspected || fp.estimatedQuality !== null)) {
    const meta: string[] = [];
    if (fp.estimatedQuality !== null) meta.push(`Estimated ~Q${fp.estimatedQuality}`);
    if (fp.subsampling !== "unknown") meta.push(fp.subsampling);
    meta.push(fp.progressive ? "Progressive" : "Baseline");
    if (fp.matchesStandardAnnexK) meta.push("Standard Annex-K tables");

    unverifiedSteps.push({
      id: "unverified-jpeg",
      group: "unverified",
      kind: "jpeg-clue",
      title: fp.doubleCompressionSuspected
        ? "JPEG appears re-encoded or re-saved"
        : "JPEG encoding structure inspected",
      description: fp.doubleCompressionSuspected
        ? "Quantization tables suggest this JPEG may have been saved more than once (common when forwarding through social media, browsers, or messaging apps)."
        : "Inspecting JPEG quantization tables provides container context only; it cannot verify whether an image is AI-generated or camera-captured.",
      badge: "Unverified container clue",
      tone: fp.doubleCompressionSuspected ? "caution" : "neutral",
      scopeLabel: fp.doubleCompressionSuspected ? "Possible re-save" : "Encoding info",
      meta,
    });
  }

  // 6. Delivery clues (screenshot profile or stripped re-encode)
  for (const clue of forensics?.deliveryClues ?? []) {
    unverifiedSteps.push({
      id: `unverified-delivery-${clue.id}`,
      group: "unverified",
      kind: "delivery-clue",
      title: clue.title,
      description: clue.detail,
      badge: "Unverified delivery clue",
      tone: "caution",
      scopeLabel: clue.id === "retina-screenshot" ? "Screenshot clue" : "Stripped copy clue",
    });
  }

  return {
    hasAnySteps: signedSteps.length > 0 || unverifiedSteps.length > 0 || remoteReferenced,
    nonChronologyDisclaimer: NON_CHRONOLOGY_DISCLAIMER,
    signedSection: {
      present: Boolean(c2pa?.manifestPresent && c2pa.activeLabel !== null),
      remoteReferenced,
      status: signedStatus,
      statusLabel: signedStatusLabel,
      verificationSummary: signedSummary,
      steps: signedSteps,
      omittedActions,
    },
    unverifiedSection: {
      statusLabel: "Unverified file clues · Editable or strippable",
      disclaimer:
        "File metadata, software names, and container clues are unsigned. They can be edited, copied, or stripped when images are shared, so treat them separately from signed records.",
      steps: unverifiedSteps,
    },
  };
}
