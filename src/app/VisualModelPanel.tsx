import { useEffect, useRef, useState } from "react";
import {
  DEEP_VISUAL_PROFILE,
  formatModelSize,
  getDeepScanExtraBytes,
  getVisualProfileForTier,
  getVisualThresholdsForMode,
  verdictMeterPercent,
  type VisualModelResult,
  type VisualScanProgress,
  type VisualScanTier,
  type VisualVerdict,
} from "../analysis/visualModel";
import { runVisualModelScan, VisualModelCancelledError } from "../analysis/visualModelClient";
import type { VisualScanController, VisualScanStatus } from "./useDetectionLayers";
import "./VisualModelPanel.css";

export type VisualModelPanelProps = {
  blob: Blob | null;
  scanId?: string | null;
  disabled?: boolean;
  compact?: boolean;
  controller?: VisualScanController;
  /** Optional custom run handler (e.g. to preserve printed-poster or auto-screenshot crop routing). */
  onRun?: () => void;
  /** Optional custom Deep Scan run handler (2-model orthogonal ensemble, preserving crop/poster routing). */
  onRunDeep?: () => void;
  result?: VisualModelResult | null;
  onResult?: (result: VisualModelResult | null) => void;
};

type LocalPanelState = {
  targetKey: string | Blob | null;
  status: VisualScanStatus;
  result: VisualModelResult | null;
  progress: VisualScanProgress | null;
  errorMessage: string | null;
};

const VERDICT_TONE: Record<VisualVerdict, "ai" | "caution" | "neutral" | "clean"> = {
  "strong-ai-visual": "ai",
  "moderate-ai-visual": "caution",
  inconclusive: "neutral",
  "no-strong-ai-visual": "clean",
};

const PHASE_LABELS: Record<VisualScanProgress["phase"], string> = {
  downloading: "Downloading AI model (cached for next time)",
  initializing: "Preparing on-device scan",
  inferring: "Scanning image pixels on your device",
};

function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export function VisualModelPanel({
  blob,
  scanId,
  disabled = false,
  compact = false,
  controller: externalController,
  onRun,
  onRunDeep,
  result: controlledResult,
  onResult,
}: VisualModelPanelProps) {
  const targetKey: string | Blob | null = scanId ?? blob;
  const [panelState, setPanelState] = useState<LocalPanelState>(() => ({
    targetKey,
    status: controlledResult ? "completed" : "idle",
    result: controlledResult ?? null,
    progress: null,
    errorMessage: null,
  }));
  const abortRef = useRef<AbortController | null>(null);

  // Synchronize external cancellation cleanly when the active image changes or unmounts.
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, [blob, scanId]);

  const matchesCurrent = panelState.targetKey === targetKey;
  const activeResult = externalController
    ? externalController.result
    : controlledResult !== undefined
      ? controlledResult
      : matchesCurrent
        ? panelState.result
        : null;
  const status: VisualScanStatus = externalController
    ? externalController.status
    : matchesCurrent
      ? panelState.status
      : activeResult
        ? "completed"
        : "idle";
  const progress = externalController
    ? externalController.progress
    : matchesCurrent
      ? panelState.progress
      : null;
  const errorMessage = externalController
    ? externalController.errorMessage
    : matchesCurrent
      ? panelState.errorMessage
      : null;

  async function handleRun(tier: VisualScanTier = "standard") {
    if (tier === "deep" && onRunDeep) {
      if (!disabled) onRunDeep();
      return;
    }
    if (tier === "standard" && onRun) {
      if (!disabled) onRun();
      return;
    }
    if (externalController) {
      if (!disabled) externalController.run(tier === "deep" ? { scanTier: "deep" } : undefined);
      return;
    }
    if (!blob || disabled || status === "running") return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const targetProfile = getVisualProfileForTier(tier);
    const bytesTotal =
      tier === "deep" && activeResult !== null
        ? getDeepScanExtraBytes() || targetProfile.totalSizeBytes
        : targetProfile.totalSizeBytes;

    setPanelState({
      targetKey,
      status: "running",
      result: activeResult,
      progress: {
        phase: "downloading",
        percent: 0,
        bytesLoaded: 0,
        bytesTotal,
        detail:
          tier === "deep"
            ? "Preparing 2-model Deep Scan on your device…"
            : "Checking device cache for AI model…",
      },
      errorMessage: null,
    });

    try {
      const scanResult = await runVisualModelScan(blob, {
        ...(tier !== "standard" ? { scanTier: tier } : {}),
        signal: controller.signal,
        onProgress: (next) => {
          if (!controller.signal.aborted) {
            setPanelState((prev) =>
              prev.targetKey === targetKey ? { ...prev, progress: next } : prev,
            );
          }
        },
      });
      if (controller.signal.aborted) return;
      setPanelState({
        targetKey,
        status: "completed",
        result: scanResult,
        progress: null,
        errorMessage: null,
      });
      onResult?.(scanResult);
    } catch (error) {
      if (error instanceof VisualModelCancelledError || controller.signal.aborted) {
        setPanelState((prev) => ({
          targetKey,
          status: "cancelled",
          result: prev.targetKey === targetKey ? prev.result : null,
          progress: null,
          errorMessage: null,
        }));
        return;
      }
      setPanelState((prev) => ({
        targetKey,
        status: "error",
        result: prev.targetKey === targetKey ? prev.result : null,
        progress: null,
        errorMessage:
          error instanceof Error
            ? error.message
            : "The local visual AI scan could not complete. Retry to try again.",
      }));
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }

  function handleCancel() {
    if (externalController) {
      externalController.cancel();
      return;
    }
    abortRef.current?.abort();
    abortRef.current = null;
    setPanelState((prev) => ({
      targetKey,
      status: "cancelled",
      result: prev.targetKey === targetKey ? prev.result : null,
      progress: null,
      errorMessage: null,
    }));
  }

  const profile = getVisualProfileForTier(activeResult?.scanTier);
  const deepAvailable = Boolean(DEEP_VISUAL_PROFILE);
  const deepExtraBytes = getDeepScanExtraBytes();
  const isDeepResult = activeResult?.scanTier === "deep";
  const isPosterScan = activeResult?.scanMode === "printed-poster";
  const thresholds = getVisualThresholdsForMode(activeResult?.scanMode, profile);
  const meterPercent = activeResult ? verdictMeterPercent(activeResult.aiScore) : 0;
  const lowBandPct = Math.round(thresholds.noStrongMax * 1000) / 10;
  const modBandPct = Math.round(thresholds.moderateMin * 1000) / 10;
  const strongBandPct = Math.round(thresholds.strongMin * 1000) / 10;
  const abstainWidthPct = Math.round((modBandPct - lowBandPct) * 10) / 10;
  const moderateWidthPct = Math.round((strongBandPct - modBandPct) * 10) / 10;
  const strongWidthPct = Math.round((100 - strongBandPct) * 10) / 10;

  return (
    <section
      id={compact ? undefined : "visual-model-panel"}
      className={`visual-model-panel${compact ? " visual-model-panel-compact" : ""}`}
      aria-labelledby={compact ? undefined : "visual-model-heading"}
      aria-label={compact ? "Visual AI scan result" : undefined}
    >
      {!compact ? (
        <>
          <div className="visual-model-head">
            <div>
              <span className="visual-model-eyebrow">Layer 4 · On-Device</span>
              <h4 id="visual-model-heading">Visual AI Scan</h4>
            </div>
            <div className="visual-model-chips">
              <span
                className="visual-chip"
                title="One-time model download size, cached privately on your device"
              >
                {formatModelSize(profile.totalSizeBytes)} (once)
              </span>
              <span className="visual-chip visual-chip-runtime">On-device</span>
            </div>
          </div>

          <p className="visual-model-desc">
            Looks for visual patterns common in AI-generated images. Runs privately on your device —
            your image is never uploaded.
          </p>
        </>
      ) : null}

      {status === "running" && progress ? (
        <div className="visual-progress-box" role="status" aria-live="polite">
          <div className="visual-progress-top">
            <span className="visual-progress-label">
              {progress.detail || PHASE_LABELS[progress.phase]}
            </span>
            <span className="visual-progress-pct">{progress.percent}%</span>
          </div>
          <div
            className="visual-progress-track"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress.percent}
            aria-label={PHASE_LABELS[progress.phase]}
          >
            <div className="visual-progress-fill" style={{ width: `${progress.percent}%` }} />
          </div>
          <div className="visual-progress-meta">
            {progress.phase === "downloading" && progress.bytesTotal > 0 ? (
              <span>
                {formatModelSize(progress.bytesLoaded)} / {formatModelSize(progress.bytesTotal)}
              </span>
            ) : (
              <span>{PHASE_LABELS[progress.phase]}</span>
            )}
            <button type="button" className="button button-small" onClick={handleCancel}>
              Cancel
            </button>
          </div>
        </div>
      ) : null}

      {status === "cancelled" ? (
        <p className="visual-status-note" role="status">
          Scan cancelled.
        </p>
      ) : null}

      {status === "error" && errorMessage ? (
        <div className="visual-error-box" role="alert">
          <p>{errorMessage}</p>
        </div>
      ) : null}

      {activeResult ? (
        <div
          className="visual-result-card"
          data-tone={VERDICT_TONE[activeResult.verdict]}
          role={compact ? undefined : "region"}
          aria-label={compact ? undefined : "Visual AI scan result"}
        >
          <div className="visual-result-top">
            <div className="visual-result-badges">
              <span className="visual-verdict-badge" data-tone={VERDICT_TONE[activeResult.verdict]}>
                {activeResult.verdictLabel}
              </span>
              {isDeepResult ? (
                <span className="visual-mode-badge">Deep Scan (2 models)</span>
              ) : null}
              {isPosterScan ? (
                <>
                  <span className="visual-mode-badge">Printed poster scan</span>
                  {activeResult.descreened ? (
                    <span className="visual-mode-badge visual-mode-badge-subtle">
                      Halftone de-screened
                    </span>
                  ) : null}
                </>
              ) : activeResult.croppedRegion ? (
                <span className="visual-mode-badge">
                  {activeResult.croppedRegion.source === "auto-screenshot"
                    ? "Screenshot auto-cropped"
                    : "Cropped region scanned"}
                </span>
              ) : null}
              {!compact && activeResult.multiCrop ? (
                <span className="visual-mode-badge visual-mode-badge-subtle">
                  {activeResult.multiCrop.viewCount} views · 1:1 patches
                </span>
              ) : null}
            </div>
            {!compact ? (
              <span className="visual-timing-meta">
                {activeResult.backend.toUpperCase()} · {Math.round(activeResult.inferenceMs)} ms
                {activeResult.loadMs > 0
                  ? ` (+${(activeResult.loadMs / 1000).toFixed(1)}s load)`
                  : " · cached"}
              </span>
            ) : null}
          </div>

          <p className="visual-result-summary">{activeResult.summary}</p>

          {activeResult.multiCrop?.localizedPeak ? (
            <p className="visual-localized-note" role="note">
              {compact ? (
                "Part of this picture looks much more AI-like than the rest — it could be a collage, pasted cutout, or partial edit. Take a closer look."
              ) : (
                <>
                  Localized AI-like region detected in a native 1:1 patch (index{" "}
                  <code>{activeResult.multiCrop.localizedPeak.score.toFixed(2)}</code>) — possible
                  collage, pasted inset, or partial edit. Inspect closely.
                </>
              )}
            </p>
          ) : null}

          {/* Calibrated qualitative verdict meter (never a fake "100% authentic" score) */}
          <div className="visual-meter-block">
            <div className="visual-meter-labels" aria-hidden="true">
              <span>Low</span>
              <span>Uncertain</span>
              <span>Strong AI</span>
            </div>
            <div
              className="visual-meter-track"
              role="meter"
              aria-label="Calibrated visual AI pattern index"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={meterPercent}
              aria-valuetext={
                compact
                  ? activeResult.verdictLabel
                  : `${activeResult.verdictLabel} (model index ${activeResult.aiScore.toFixed(2)})`
              }
            >
              <span
                className="visual-meter-zone visual-meter-zone-clean"
                style={{ left: "0%", width: `${lowBandPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-abstain"
                style={{ left: `${lowBandPct}%`, width: `${abstainWidthPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-moderate"
                style={{ left: `${modBandPct}%`, width: `${moderateWidthPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-strong"
                style={{ left: `${strongBandPct}%`, width: `${strongWidthPct}%` }}
              />
              <span
                className="visual-meter-marker"
                style={{ left: `clamp(4px, ${meterPercent}%, calc(100% - 4px))` }}
              />
            </div>
            {compact ? (
              <p className="visual-meter-caption">
                Visual pattern clue — runs privately on your device and is never final proof.
              </p>
            ) : (
              <p className="visual-meter-caption">
                Pattern index: <code>{activeResult.aiScore.toFixed(3)}</code> (higher = more AI-like
                visual patterns; not a calibrated probability)
              </p>
            )}
          </div>

          {compact && deepAvailable && !isDeepResult && status !== "running" ? (
            <div className="visual-compact-deep">
              <p className="visual-compact-deep-copy">
                Want a second AI opinion? Deep Scan checks this picture with a second independent
                model right on your device.
              </p>
              <button
                type="button"
                className="button visual-compact-deep-btn"
                disabled={!blob || disabled}
                onClick={() => void handleRun("deep")}
              >
                Get a second AI opinion (Run Deep Scan)
              </button>
            </div>
          ) : null}

          {!compact && activeResult.perModel && activeResult.perModel.length > 1 ? (
            <div className="visual-ensemble-breakdown">
              <h5>Per-model ensemble breakdown</h5>
              <ul>
                {activeResult.perModel.map((member) => (
                  <li key={member.modelId}>
                    <span>
                      {member.modelLabel} ({Math.round(member.weight * 100)}% weight)
                    </span>
                    <code>
                      {member.rawScore.toFixed(3)} · {Math.round(member.inferenceMs)} ms
                    </code>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {!compact ? (
            <details className="visual-details">
              <summary>Model &amp; benchmark details</summary>
              <dl className="visual-meta-grid">
                <div>
                  <dt>Model</dt>
                  <dd>{activeResult.modelLabel}</dd>
                </div>
                <div>
                  <dt>Runtime &amp; pinned revision</dt>
                  <dd>
                    {activeResult.backend.toUpperCase()} ·{" "}
                    <code>{activeResult.revision.slice(0, 12)}</code> (SHA-256 verified)
                  </dd>
                </div>
                <div>
                  <dt>Preprocessing</dt>
                  <dd>{activeResult.preprocessingParity}</dd>
                </div>
                <div>
                  <dt>
                    {isPosterScan
                      ? `Measured real physical-print corpus (${activeResult.benchmarkSummary.corpusSize} photographed prints)`
                      : `Measured corpus (${activeResult.benchmarkSummary.corpusSize} public images)`}
                  </dt>
                  <dd>
                    AI recall {formatPercent(activeResult.benchmarkSummary.aiRecall)} · Non-AI false
                    positive rate {formatPercent(activeResult.benchmarkSummary.nonAiFpr)}
                    {activeResult.benchmarkSummary.rocAuc !== undefined
                      ? ` · ROC-AUC ${activeResult.benchmarkSummary.rocAuc.toFixed(3)}`
                      : ""}
                  </dd>
                </div>
              </dl>
              <ul className="visual-limitations">
                {activeResult.limitations.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </details>
          ) : null}
        </div>
      ) : null}

      {!compact ? (
        <div className="visual-model-actions">
          {status !== "running" ? (
            <>
              <button
                type="button"
                className="button-primary"
                disabled={!blob || disabled}
                onClick={() => void handleRun("standard")}
              >
                {activeResult ? "Re-run Visual AI Scan" : "Run Visual AI Scan"}
              </button>
              {deepAvailable && !isDeepResult ? (
                <button
                  type="button"
                  className="button"
                  disabled={!blob || disabled}
                  onClick={() => void handleRun("deep")}
                  title="Runs a second orthogonal on-device neural architecture (SigLIP-Base/384) alongside ViT-384 for an independent second opinion"
                >
                  Run Deep Scan (+{formatModelSize(deepExtraBytes)} once)
                </button>
              ) : null}
            </>
          ) : null}
          <span className="visual-privacy-hint">Runs locally · never uploads your image</span>
        </div>
      ) : null}
    </section>
  );
}
