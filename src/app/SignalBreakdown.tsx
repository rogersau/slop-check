import type { ReactNode, SVGProps } from "react";
import { NEGATIVE_CAVEAT } from "../domain/headline";
import type {
  FusionLayerId,
  FusionLayerStatus,
  FusionLayerSummary,
  SignalFusionSummary,
  SignalFusionTier,
} from "../domain/signalFusion";
import "./SignalBreakdown.css";

export type SignalBreakdownProps = {
  summary: SignalFusionSummary;
  mode?: "simple" | "technical";
  hideBanner?: boolean;
  showTrustLadder?: boolean;
  variant?: "nutrition" | "default";
  hasPrimaryVisualCta?: boolean;
  extraRows?: ReactNode;
  fullBlock?: ReactNode;
  afterList?: ReactNode;
  onRunPixelForensics?: () => void;
  onRunVisualModel?: () => void;
  onInspectLayer?: (layerId: FusionLayerId) => void;
  pixelRunning?: boolean;
  visualRunning?: boolean;
};

type IconProps = SVGProps<SVGSVGElement>;

function SvgIcon({ children, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.9}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {children}
    </svg>
  );
}

function LayerIcon({ layerId }: { layerId: FusionLayerId }) {
  switch (layerId) {
    case "provenance-watermarks":
      return (
        <SvgIcon className="signal-layer-icon">
          <path d="M12 3 5 6v6c0 4.6 3 7.8 7 9 4-1.2 7-4.4 7-9V6l-7-3Z" />
          <path d="m9.2 12.2 1.9 1.9 3.8-4" />
        </SvgIcon>
      );
    case "metadata-container":
      return (
        <SvgIcon className="signal-layer-icon">
          <path d="M14 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5L14 3.5Z" />
          <path d="M14 3.5V8.5h5" />
          <path d="M9 13h6M9 16.5h4" />
        </SvgIcon>
      );
    case "pixel-forensics":
      return (
        <SvgIcon className="signal-layer-icon">
          <rect x="3.5" y="4" width="17" height="16" rx="2.5" />
          <path d="M3.5 12h17M12 4v16" />
          <circle cx="8" cy="8" r="1.1" fill="currentColor" stroke="none" />
          <circle cx="16" cy="16" r="1.1" fill="currentColor" stroke="none" />
        </SvgIcon>
      );
    case "visual-model":
      return (
        <SvgIcon className="signal-layer-icon">
          <path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" />
          <circle cx="12" cy="12" r="2.8" />
        </SvgIcon>
      );
  }
}

function StatusIcon({ status }: { status: FusionLayerStatus }) {
  switch (status) {
    case "ai-verified":
      return (
        <SvgIcon className="signal-badge-icon">
          <path d="M12 3 5 6v6c0 4.4 2.9 7.6 7 8.8 4.1-1.2 7-4.4 7-8.8V6l-7-3Z" />
          <path d="m9.2 12.2 1.9 1.9 3.8-4" />
        </SvgIcon>
      );
    case "ai-clue":
      return (
        <SvgIcon className="signal-badge-icon">
          <path d="M12 3.5 21 19a1.4 1.4 0 0 1-1.2 2.1H4.2A1.4 1.4 0 0 1 3 19L12 3.5Z" />
          <path d="M12 9.5v4.5" />
          <circle cx="12" cy="17" r="0.7" fill="currentColor" stroke="none" />
        </SvgIcon>
      );
    case "authentic-signal":
      return (
        <SvgIcon className="signal-badge-icon">
          <circle cx="12" cy="12" r="9" />
          <path d="m8.5 12.2 2.3 2.3 4.7-4.8" />
        </SvgIcon>
      );
    case "anomaly":
      return (
        <SvgIcon className="signal-badge-icon">
          <path d="M12 3.5 21 19a1.4 1.4 0 0 1-1.2 2.1H4.2A1.4 1.4 0 0 1 3 19L12 3.5Z" />
          <path d="M12 9.5v4.5" />
          <circle cx="12" cy="17" r="0.7" fill="currentColor" stroke="none" />
        </SvgIcon>
      );
    case "clean":
      return (
        <SvgIcon className="signal-badge-icon">
          <circle cx="12" cy="12" r="9" />
          <path d="M8.5 12h7" />
        </SvgIcon>
      );
    case "inconclusive":
      return (
        <SvgIcon className="signal-badge-icon">
          <circle cx="12" cy="12" r="9" />
          <path d="M9.6 9.5a2.5 2.5 0 0 1 4.6 1.2c0 1.6-2.2 2-2.2 3.3" />
          <circle cx="12" cy="17" r="0.7" fill="currentColor" stroke="none" />
        </SvgIcon>
      );
    case "not-run":
      return (
        <SvgIcon className="signal-badge-icon">
          <circle cx="12" cy="12" r="8.5" strokeDasharray="3.2 2.8" />
        </SvgIcon>
      );
    case "error":
      return (
        <SvgIcon className="signal-badge-icon">
          <circle cx="12" cy="12" r="9" />
          <path d="m9 9 6 6m0-6-6 6" />
        </SvgIcon>
      );
  }
}

function TierIcon({ tier }: { tier: SignalFusionTier }) {
  switch (tier) {
    case "verified-ai":
      return <StatusIcon status="ai-verified" />;
    case "strong-ai-signals":
    case "possible-ai-signals":
      return <StatusIcon status="ai-clue" />;
    case "verified-camera":
      return <StatusIcon status="authentic-signal" />;
    case "conflicting":
      return <StatusIcon status="anomaly" />;
    case "incomplete":
      return <StatusIcon status="inconclusive" />;
    case "no-signals":
      return <StatusIcon status="clean" />;
  }
}

const LAYER_STEP_LABELS: Record<FusionLayerId, string> = {
  "provenance-watermarks": "Layer 1",
  "metadata-container": "Layer 2",
  "pixel-forensics": "Layer 3",
  "visual-model": "Layer 4",
};

const SIMPLE_LAYER_META: Record<
  FusionLayerId,
  { title: string; trustLabel: string; trustKind: "proof" | "clue" }
> = {
  "provenance-watermarks": {
    title: "Digital signature & watermarks",
    trustLabel: "Proof",
    trustKind: "proof",
  },
  "metadata-container": {
    title: "File info & software tags",
    trustLabel: "Clue",
    trustKind: "clue",
  },
  "pixel-forensics": {
    title: "Pixel check",
    trustLabel: "Clue",
    trustKind: "clue",
  },
  "visual-model": {
    title: "Visual AI scan",
    trustLabel: "Clue",
    trustKind: "clue",
  },
};

function renderLayerAction(layer: FusionLayerSummary, props: SignalBreakdownProps, simple = false) {
  const { onRunPixelForensics, onRunVisualModel, onInspectLayer, pixelRunning, visualRunning } =
    props;

  if (layer.id === "pixel-forensics") {
    if (pixelRunning) {
      return (
        <div className="signal-layer-action">
          <span className="signal-layer-running" role="status">
            <span className="signal-mini-spinner" aria-hidden="true" />
            Running Pixel Forensics…
          </span>
        </div>
      );
    }
    if (layer.status === "not-run" && (onRunPixelForensics || onInspectLayer)) {
      return (
        <div className="signal-layer-action">
          <button
            type="button"
            className="signal-action-btn"
            onClick={onRunPixelForensics ?? (() => onInspectLayer?.("pixel-forensics"))}
          >
            Inspect Pixel Forensics
          </button>
        </div>
      );
    }
    if (layer.status !== "not-run" && onInspectLayer) {
      return (
        <div className="signal-layer-action">
          <button
            type="button"
            className="signal-action-link"
            onClick={() => onInspectLayer("pixel-forensics")}
          >
            {simple ? "View heatmap" : "Open lab"}
          </button>
        </div>
      );
    }
  }

  if (layer.id === "visual-model") {
    if (visualRunning) {
      return (
        <div className="signal-layer-action">
          <span className="signal-layer-running" role="status">
            <span className="signal-mini-spinner" aria-hidden="true" />
            Running Visual AI Scan…
          </span>
        </div>
      );
    }
    if (layer.status === "not-run" && (onRunVisualModel || onInspectLayer)) {
      return (
        <div className="signal-layer-action">
          <button
            type="button"
            className="signal-action-btn signal-action-btn-primary"
            onClick={onRunVisualModel ?? (() => onInspectLayer?.("visual-model"))}
          >
            Run Visual AI Scan
          </button>
        </div>
      );
    }
    if (layer.status !== "not-run" && onInspectLayer) {
      return (
        <div className="signal-layer-action">
          <button
            type="button"
            className="signal-action-link"
            onClick={() => onInspectLayer("visual-model")}
          >
            View scan
          </button>
        </div>
      );
    }
  }

  if (
    (layer.id === "provenance-watermarks" || layer.id === "metadata-container") &&
    layer.status !== "not-run" &&
    onInspectLayer &&
    !simple
  ) {
    return (
      <div className="signal-layer-action">
        <button
          type="button"
          className="signal-action-link"
          onClick={() => onInspectLayer(layer.id)}
        >
          View evidence
        </button>
      </div>
    );
  }

  return null;
}

const SIMPLE_SUMMARY_OVERRIDES: Record<string, string> = {
  "No Content Credentials or watermarks found.": "No digital signature or AI watermark found.",
  "Trusted Content Credential declares AI generation.":
    "A trusted digital signature says AI made this picture.",
  "Trusted Content Credential declares AI editing.":
    "A trusted digital signature says AI edited part of this picture.",
  "Trusted Content Credential for camera capture.":
    "A trusted digital signature confirms a camera took this photo.",
  "Signed record found, but signer isn't in the trust list.":
    "A digital signature is attached, but the signer isn't verified.",
  "Content Credentials present, but validation failed.":
    "A digital signature was found, but couldn't be confirmed.",
  "No AI tags in EXIF, XMP, IPTC, or PNG.": "No AI tool tags found in this file's details.",
  "No AI tags; JPEG tables suggest re-saving.":
    "No AI tool tags found; the file looks re-saved or compressed.",
  "Editing or camera tags found; no AI fields.":
    "Camera or editing app details found, with no AI tool tags.",
  "ELA, noise, FFT, and Bayer checks haven't run yet.": "Visual pixel checks haven't run yet.",
  "No notable pixel or frequency anomalies.": "Nothing unusual spotted in the picture's pixels.",
  "Opt-in on-device scan. Click below to run.":
    "Runs privately on your device to look for visual AI patterns.",
};

function simpleLayerSummary(layer: FusionLayerSummary): string {
  return SIMPLE_SUMMARY_OVERRIDES[layer.summary] ?? layer.summary;
}

type NutritionStrengthKind = "proof" | "record" | "clue" | "none" | "notrun";

function deriveNutritionStrength(layer: FusionLayerSummary): {
  kind: NutritionStrengthKind;
  label: string;
} {
  if (layer.status === "not-run" || layer.status === "error") {
    return { kind: "notrun", label: "Not run" };
  }
  if (layer.id === "provenance-watermarks") {
    if (layer.status === "ai-verified" || layer.status === "authentic-signal") {
      return { kind: "proof", label: "Proof" };
    }
    if (layer.status === "inconclusive" || layer.status === "anomaly") {
      return { kind: "record", label: "Record" };
    }
    if (layer.status === "ai-clue") {
      return { kind: "clue", label: "Clue" };
    }
    return { kind: "none", label: "None" };
  }
  if (layer.status === "ai-clue" || layer.status === "anomaly") {
    return { kind: "clue", label: "Clue" };
  }
  if (layer.status === "inconclusive") {
    return { kind: "clue", label: "Clue" };
  }
  return { kind: "none", label: "None" };
}

function TrustLadder({ nutrition = false }: { nutrition?: boolean }) {
  if (nutrition) {
    return (
      <aside className="signal-trust-ladder pf-foot" aria-label="How much to trust each check">
        <p className="pf-foot-lead">
          * <b>Strength is a kind of evidence, not a probability.</b> Proof = a signed record we
          could verify. Record = signed, but the signer isn&apos;t trusted. Clue = easy to fake, or
          a model&apos;s guess.
        </p>
        <p className="caveat">{NEGATIVE_CAVEAT}</p>
      </aside>
    );
  }
  return (
    <aside className="signal-trust-ladder" aria-label="How much to trust each check">
      <div className="trust-ladder-grid">
        <div className="trust-ladder-item" data-level="proof">
          <span className="trust-ladder-tag">Proof</span>
          <p>Verified digital signatures &amp; official watermarks.</p>
        </div>
        <div className="trust-ladder-item" data-level="clue">
          <span className="trust-ladder-tag">Clues</span>
          <p>File tags, heatmaps &amp; AI scans — helpful leads, not proof.</p>
        </div>
        <div className="trust-ladder-item" data-level="limit">
          <span className="trust-ladder-tag">Keep in mind</span>
          <p className="caveat">{NEGATIVE_CAVEAT}</p>
        </div>
      </div>
    </aside>
  );
}

export function SignalBreakdown(props: SignalBreakdownProps) {
  const {
    summary,
    mode = "technical",
    hideBanner = false,
    showTrustLadder = false,
    variant = "default",
    extraRows,
    fullBlock,
    afterList,
  } = props;
  const isNutrition = mode === "simple" && variant === "nutrition";

  return (
    <section
      className={`signal-breakdown${isNutrition ? " signal-breakdown-nutrition" : ""}`}
      aria-labelledby={hideBanner ? undefined : "signal-breakdown-heading"}
      aria-label={hideBanner ? "4-layer check overview" : undefined}
      data-tier={summary.tier}
      data-mode={mode}
    >
      {!hideBanner ? (
        <div className="signal-fusion-banner" data-tier={summary.tier}>
          <div className="signal-fusion-banner-top">
            <span className="signal-tier-pill" data-tier={summary.tier}>
              <TierIcon tier={summary.tier} />
              <span>{summary.strengthLabel}</span>
            </span>
            <ol className="signal-layer-strip" aria-label="4-layer signal status overview">
              {summary.layers.map((layer) => (
                <li
                  key={layer.id}
                  className="signal-strip-pip"
                  data-status={layer.status}
                  title={`${layer.title}: ${layer.badge}`}
                >
                  <StatusIcon status={layer.status} />
                  <span className="signal-strip-label">{LAYER_STEP_LABELS[layer.id]}</span>
                </li>
              ))}
            </ol>
          </div>
          <h4 id="signal-breakdown-heading" className="signal-fusion-title">
            {summary.title}
          </h4>
          <p className="signal-fusion-subtitle">{summary.subtitle}</p>
        </div>
      ) : null}

      {isNutrition ? (
        <>
          <div className="pf-tbl-head">
            <span>Checked on this device</span>
            <span>Strength*</span>
          </div>
          <ul className="signal-simple-list pf-facts-list" role="list">
            {summary.layers.map((layer) => {
              const meta = SIMPLE_LAYER_META[layer.id];
              const strength = deriveNutritionStrength(layer);
              const showInlineRun =
                layer.id === "visual-model" &&
                layer.status === "not-run" &&
                !props.visualRunning &&
                Boolean(props.onRunVisualModel || props.onInspectLayer);
              return (
                <li
                  key={layer.id}
                  className="signal-simple-row pf-fact-row"
                  data-layer={layer.id}
                  data-status={layer.status}
                >
                  <div className="pf-fact-main">
                    <span className="signal-simple-title pf-row-name">{meta.title}</span>
                    <div className="pf-fact-sub">
                      <p className="signal-layer-summary pf-row-note">
                        {simpleLayerSummary(layer)}
                      </p>
                      {!showInlineRun ? renderLayerAction(layer, props, true) : null}
                    </div>
                  </div>
                  <div className="pf-fact-val">
                    {showInlineRun ? (
                      <button
                        type="button"
                        className={
                          props.hasPrimaryVisualCta ? "pf-run-btn" : "pf-run-btn sunny-ai-cta-btn"
                        }
                        onClick={
                          props.onRunVisualModel ?? (() => props.onInspectLayer?.("visual-model"))
                        }
                      >
                        Run Visual AI Scan
                      </button>
                    ) : (
                      <span
                        className="pf-str signal-status-badge"
                        data-k={strength.kind}
                        data-status={layer.status}
                        title={layer.badge}
                      >
                        {strength.label}
                      </span>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
          {extraRows ? <div className="pf-extra-rows">{extraRows}</div> : null}
          {fullBlock}
        </>
      ) : mode === "simple" ? (
        <ul className="signal-simple-list" role="list">
          {summary.layers.map((layer) => {
            const meta = SIMPLE_LAYER_META[layer.id];
            return (
              <li
                key={layer.id}
                className="signal-simple-row"
                data-layer={layer.id}
                data-status={layer.status}
              >
                <div className="signal-simple-top">
                  <div className="signal-simple-title-group">
                    <LayerIcon layerId={layer.id} />
                    <span className="signal-simple-title">{meta.title}</span>
                    <span className="signal-trust-chip" data-kind={meta.trustKind}>
                      {meta.trustLabel}
                    </span>
                  </div>
                  <span className="signal-status-badge" data-status={layer.status}>
                    <StatusIcon status={layer.status} />
                    <span>{layer.badge}</span>
                  </span>
                </div>
                <div className="signal-simple-bottom">
                  <p className="signal-layer-summary">{simpleLayerSummary(layer)}</p>
                  {renderLayerAction(layer, props, true)}
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <ul className="signal-layer-grid" role="list">
          {summary.layers.map((layer) => (
            <li
              key={layer.id}
              className="signal-layer-card"
              data-layer={layer.id}
              data-status={layer.status}
            >
              <div className="signal-layer-head">
                <div className="signal-layer-id-row">
                  <LayerIcon layerId={layer.id} />
                  <span className="signal-layer-kicker">{LAYER_STEP_LABELS[layer.id]}</span>
                </div>
                <span className="signal-status-badge" data-status={layer.status}>
                  <StatusIcon status={layer.status} />
                  <span>{layer.badge}</span>
                </span>
              </div>

              <h5 className="signal-layer-title">{layer.title}</h5>
              <p className="signal-layer-summary">{layer.summary}</p>

              {renderLayerAction(layer, props, false)}

              <details className="signal-layer-notes">
                <summary>Details ({layer.detailRows.length})</summary>
                <div className="signal-layer-notes-body">
                  <ul className="signal-detail-rows" role="list">
                    {layer.detailRows.map((row, idx) => (
                      <li key={idx} className="signal-detail-row" data-tone={row.tone}>
                        <div className="signal-detail-row-top">
                          <span className="signal-detail-label">
                            {row.label}
                            {row.tech ? (
                              <span className="signal-detail-tech">{row.tech}</span>
                            ) : null}
                          </span>
                          <span className="signal-detail-status" data-tone={row.tone}>
                            {row.status}
                          </span>
                        </div>
                        <p className="signal-detail-note">{row.note}</p>
                      </li>
                    ))}
                  </ul>
                  {!showTrustLadder ? <p className="signal-layer-caveat">{layer.caveat}</p> : null}
                </div>
              </details>
            </li>
          ))}
        </ul>
      )}

      {afterList}

      {showTrustLadder ? (
        <TrustLadder nutrition={isNutrition} />
      ) : (
        <p className="signal-fusion-caveat">{summary.caveat}</p>
      )}
    </section>
  );
}
