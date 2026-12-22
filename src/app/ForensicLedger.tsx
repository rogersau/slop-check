import type { ReactNode } from "react";
import type { ForensicContext } from "../analysis/forensicContext";
import { METADATA_RULES } from "../analysis/metadataRules";
import { PinIcon } from "./icons";

export type ForensicSummaryView = {
  digitalSourceType?: { code: string; label: string; ai: boolean };
  aiTool?: string;
  editingApp?: string;
  otherSoftware?: string;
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

// eslint-disable-next-line react-refresh/only-export-components -- pure projection helper paired with ForensicLedger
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

function Missing({ text = "Not recorded" }: { text?: string }) {
  return <span className="missing">{text}</span>;
}

function Redacted({ label }: { label: string }) {
  return (
    <span className="redacted">
      <span className="redaction-bar" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="ledger-row">
      <dt>
        {label}
        {hint ? <small>{hint}</small> : null}
      </dt>
      <dd>{children}</dd>
    </div>
  );
}

export function ForensicLedger({ summary: s }: { summary: ForensicSummaryView }) {
  const camera = [s.camera?.make, s.camera?.model].filter(Boolean).join(" ").trim();
  const profileLabel = [s.colorProfile, s.dpi ? `${s.dpi} DPI` : null].filter(Boolean).join(" · ");

  return (
    <section className="forensic-ledger" aria-labelledby="ledger-heading">
      <div className="section-heading">
        <span className="section-index" aria-hidden="true">
          § 03
        </span>
        <h4 id="ledger-heading">Forensic summary</h4>
        <span>Read from file metadata · editable unless signed</span>
        {s.gpsPresent ? (
          <span className="privacy-pill">
            <PinIcon /> GPS location embedded
          </span>
        ) : null}
      </div>
      <dl className="ledger">
        <Row label="Source type" hint="IPTC DigitalSourceType">
          {s.digitalSourceType ? (
            <>
              <span className="dst-badge" data-ai={s.digitalSourceType.ai || undefined}>
                {s.digitalSourceType.label}
              </span>
              <code>{s.digitalSourceType.code}</code>
            </>
          ) : (
            <Missing />
          )}
        </Row>
        <Row label="AI tool named">{s.aiTool ?? <Missing text="None found" />}</Row>
        <Row label="Software / app">{s.editingApp ?? <Missing />}</Row>
        <Row label="Camera">{camera || <Missing />}</Row>
        <Row label="Lens / exposure">
          {[s.camera?.lens, s.camera?.exposure].filter(Boolean).join(" · ") || <Missing />}
        </Row>
        <Row label="Captured">
          {s.camera?.capturedAt ? (
            <time dateTime={s.camera.capturedAt}>{s.camera.capturedAt}</time>
          ) : (
            <Missing />
          )}
        </Row>
        <Row label="Prompt / notes">
          {s.promptPresent ? <Redacted label="Present, withheld" /> : <Missing text="None found" />}
        </Row>
        <Row label="Location">
          {s.gpsPresent ? (
            <Redacted label="Coordinates present, withheld" />
          ) : (
            <Missing text="None found" />
          )}
        </Row>
        <Row label="Colour profile">{profileLabel || <Missing />}</Row>
      </dl>
      {s.gpsPresent ? (
        <p className="privacy-note" role="status">
          <PinIcon />
          <span>
            Coordinates are hidden here and never included in reports, but anyone with this file can
            read them. Remove location data before sharing.
          </span>
        </p>
      ) : null}
    </section>
  );
}
