import type { ForensicContext } from "../analysis/forensicContext";
import { METADATA_RULES } from "../analysis/metadataRules";
import { PinIcon } from "./icons";

export type ForensicSummaryView = {
  digitalSourceType?: { code: string; label: string; ai: boolean };
  aiTool?: string;
  editingApp?: string;
  camera?: {
    make?: string;
    model?: string;
    lens?: string;
    capturedAt?: string;
    exposure?: string;
  };
  colorProfile?: string;
  dpi?: number;
  jpegFingerprint?: { label: string; techTitle: string; warn: boolean };
  promptPresent: boolean;
  gpsPresent: boolean;
};

function formatJpegFingerprintPill(
  fp: ForensicContext["jpegFingerprint"],
): { label: string; techTitle: string; warn: boolean } | undefined {
  if (!fp) return undefined;
  if (fp.estimatedQuality === null && fp.dqtTableCount === 0) return undefined;

  const techParts: string[] = [];
  if (fp.estimatedQuality !== null) techParts.push(`~Q${fp.estimatedQuality}`);
  if (fp.subsampling !== "unknown") techParts.push(fp.subsampling);
  if (fp.matchesStandardAnnexK) techParts.push("Standard Annex-K");
  else if (fp.dqtTableCount > 0) techParts.push("Custom tables");
  if (fp.progressive) techParts.push("Progressive");
  if (fp.doubleCompressionSuspected) techParts.push("Re-encoded");

  if (techParts.length === 0) return undefined;

  const qNote = fp.estimatedQuality !== null ? ` (~Q${fp.estimatedQuality})` : "";
  const label = fp.doubleCompressionSuspected
    ? `Re-saved JPEG${qNote}`
    : fp.matchesStandardAnnexK
      ? `Standard JPEG${qNote}`
      : `Custom JPEG${qNote}`;

  return {
    label,
    techTitle: techParts.join(" · "),
    warn: fp.doubleCompressionSuspected,
  };
}

const AI_TOOL_RE = METADATA_RULES.find((r) => r.id === "generator-tool")?.value;
const EDIT_TOOL_RE = METADATA_RULES.find((r) => r.id === "edit-tool")?.value;

// eslint-disable-next-line react/only-export-components -- pure projection helper paired with ForensicLedger
export function toForensicSummaryView(
  ctx: ForensicContext | null | undefined,
): ForensicSummaryView | null {
  if (!ctx) return null;

  let aiTool: string | undefined;
  let editingApp: string | undefined;
  let otherSoftware: string | undefined;

  for (const name of ctx.software) {
    if (!aiTool && AI_TOOL_RE?.test(name)) {
      aiTool = name;
    } else if (!editingApp && EDIT_TOOL_RE?.test(name)) {
      editingApp = name;
    } else if (!otherSoftware) {
      otherSoftware = name;
    }
  }

  return {
    digitalSourceType: ctx.digitalSourceType
      ? {
          code: ctx.digitalSourceType.code,
          label: ctx.digitalSourceType.label.replace(/\s*\(IPTC\)$/, ""),
          ai:
            ctx.digitalSourceType.category === "ai" || ctx.digitalSourceType.category === "ai-edit",
        }
      : undefined,
    aiTool,
    editingApp: editingApp ?? otherSoftware,
    camera: ctx.camera
      ? {
          make: ctx.camera.make ?? undefined,
          model: ctx.camera.model ?? undefined,
          lens: ctx.camera.lens ?? undefined,
          capturedAt: ctx.camera.capturedAt ?? undefined,
          exposure: ctx.camera.exposure ?? undefined,
        }
      : undefined,
    colorProfile: ctx.colorProfile ?? undefined,
    dpi: ctx.dpi ?? undefined,
    jpegFingerprint: formatJpegFingerprintPill(ctx.jpegFingerprint),
    promptPresent: ctx.privacy.redactedFieldCount > 0,
    gpsPresent: ctx.privacy.hasGps,
  };
}

export function ForensicLedger({ summary: s }: { summary: ForensicSummaryView }) {
  const camera = [s.camera?.make, s.camera?.model].filter(Boolean).join(" ").trim();
  const lensExposure = [s.camera?.lens, s.camera?.exposure].filter(Boolean).join(" · ");
  const profileLabel = [s.colorProfile, s.dpi ? `${s.dpi} DPI` : null].filter(Boolean).join(" · ");

  const pills: { label: string; value: string; tone?: "ai" | "warn"; title?: string }[] = [];

  if (s.digitalSourceType) {
    pills.push({
      label: "Source label",
      value: s.digitalSourceType.label,
      tone: s.digitalSourceType.ai ? "ai" : undefined,
    });
  }
  if (s.aiTool) {
    pills.push({ label: "AI tool named", value: s.aiTool, tone: "ai" });
  }
  if (s.editingApp) {
    pills.push({ label: "App / software", value: s.editingApp });
  }
  if (camera) {
    pills.push({ label: "Camera", value: camera });
  }
  if (lensExposure) {
    pills.push({ label: "Lens & shot", value: lensExposure });
  }
  if (s.camera?.capturedAt) {
    pills.push({ label: "Taken", value: s.camera.capturedAt });
  }
  if (s.promptPresent) {
    pills.push({ label: "Prompt data", value: "Hidden", tone: "ai" });
  }
  if (profileLabel) {
    pills.push({ label: "Colour", value: profileLabel });
  }
  if (s.jpegFingerprint) {
    pills.push({
      label: "Saved as",
      value: s.jpegFingerprint.label,
      title: s.jpegFingerprint.techTitle,
      tone: s.jpegFingerprint.warn ? "warn" : undefined,
    });
  }

  if (pills.length === 0 && !s.gpsPresent) return null;

  return (
    <div className="sunny-clues" aria-label="Detected file details">
      {pills.length > 0 ? (
        <ul className="clue-pills" role="list">
          {pills.map((item) => (
            <li key={item.label} className="clue-pill" data-tone={item.tone} title={item.title}>
              <span>{item.label}:</span> <strong>{item.value}</strong>
            </li>
          ))}
        </ul>
      ) : null}
      {s.gpsPresent ? (
        <p className="privacy-note" role="status">
          <PinIcon />
          <span>
            <strong>GPS location tag found</strong> (hidden here). Strip metadata before sharing.
          </span>
        </p>
      ) : null}
    </div>
  );
}
