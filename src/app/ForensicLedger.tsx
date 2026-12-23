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
  promptPresent: boolean;
  gpsPresent: boolean;
};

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
    promptPresent: ctx.privacy.redactedFieldCount > 0,
    gpsPresent: ctx.privacy.hasGps,
  };
}

export function ForensicLedger({ summary: s }: { summary: ForensicSummaryView }) {
  const camera = [s.camera?.make, s.camera?.model].filter(Boolean).join(" ").trim();
  const lensExposure = [s.camera?.lens, s.camera?.exposure].filter(Boolean).join(" · ");
  const profileLabel = [s.colorProfile, s.dpi ? `${s.dpi} DPI` : null].filter(Boolean).join(" · ");

  const pills: { label: string; value: string; tone?: "ai" | "warn" }[] = [];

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
    pills.push({ label: "Prompt / notes", value: "Present (hidden for privacy)", tone: "ai" });
  }
  if (profileLabel) {
    pills.push({ label: "Colour", value: profileLabel });
  }

  if (pills.length === 0 && !s.gpsPresent) return null;

  return (
    <div className="sunny-clues" aria-label="Detected file details">
      {pills.length > 0 ? (
        <ul className="clue-pills" role="list">
          {pills.map((item) => (
            <li key={item.label} className="clue-pill" data-tone={item.tone}>
              <span>{item.label}:</span> <strong>{item.value}</strong>
            </li>
          ))}
        </ul>
      ) : null}
      {s.gpsPresent ? (
        <p className="privacy-note" role="status">
          <PinIcon />
          <span>
            <strong>Heads up — GPS location is inside this file.</strong> We never show or export
            your coordinates, but anyone with this image can read them. Strip location data before
            sharing.
          </span>
        </p>
      ) : null}
    </div>
  );
}
