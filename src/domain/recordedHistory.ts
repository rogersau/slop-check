import type { C2paReport } from "../analysis/c2paReport";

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
  "c2pa.redacted": "An earlier assertion redacted",
  "c2pa.watermarked": "Watermark insertion declared",
  "c2pa.watermarked.bound": "Watermark insertion declared",
  "c2pa.watermarked.unbound": "Watermark insertion declared",
};

export type RecordedHistory = {
  verification: string;
  disclosure: string;
  entries: { label: string; description: string }[];
  omittedActions: number;
  sourceCount: number;
  aiSourceCount: number;
};

/** Describes declared actions; never infers chronology, authorship or a watermark detection. */
export function deriveRecordedHistory(report: C2paReport): RecordedHistory | null {
  if (!report.manifestPresent || report.activeLabel === null) return null;
  if (report.actions.length === 0 && report.ingredients.length === 0) return null;
  const validation = report.findings.find((finding) => finding.technique === "c2pa")?.validation;
  const verification =
    validation === "trusted"
      ? "From a record with a verified signature and trusted signer."
      : validation === "valid_untrusted"
        ? "The record’s signature is valid, but its signer is not trusted by the local policy."
        : validation === "invalid"
          ? "This record failed verification. Treat these as unverified declarations."
          : "This record could not be fully verified. Treat these as unverified declarations.";
  return {
    verification,
    disclosure:
      "These are declarations in the active record, not a complete or independently verified history. Their order does not establish when they happened.",
    entries: report.actions.slice(0, 20).map((action) => ({
      label: ACTION_LABELS[action.action] ?? "Other recorded action",
      description: action.aiRelated
        ? action.scope === "generation"
          ? "The source type declares AI-generated media."
          : "The source type declares AI-assisted editing."
        : action.scope === "capture"
          ? "The source type declares capture by a device. This does not prove the scene is authentic."
          : "This action alone does not establish whether AI was used.",
    })),
    omittedActions: Math.max(0, report.actions.length - 20),
    sourceCount: report.ingredients.length,
    aiSourceCount: report.ingredients.filter((ingredient) => ingredient.aiRelated).length,
  };
}
