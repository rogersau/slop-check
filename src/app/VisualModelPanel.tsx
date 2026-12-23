import { useEffect, useRef, useState } from "react";
import {
  ACTIVE_VISUAL_PROFILE,
  formatModelSize,
  verdictMeterPercent,
  type VisualModelResult,
  type VisualScanProgress,
  type VisualVerdict,
} from "../analysis/visualModel";
import { runVisualModelScan, VisualModelCancelledError } from "../analysis/visualModelClient";
import "./VisualModelPanel.css";

export type VisualModelPanelProps = {
  blob: Blob | null;
  scanId?: string | null;
  disabled?: boolean;
  result?: VisualModelResult | null;
  onResult?: (result: VisualModelResult | null) => void;
};

type PanelStatus = "idle" | "running" | "completed" | "cancelled" | "error";

type LocalPanelState = {
  targetKey: string | Blob | null;
  status: PanelStatus;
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
  downloading: "Downloading verified model weights (cached locally after first run)",
  initializing: "Starting local ONNX runtime",
  inferring: "Running Pillow-parity visual analysis on your device",
};

function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export function VisualModelPanel({
  blob,
  scanId,
  disabled = false,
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
  const activeResult =
    controlledResult !== undefined ? controlledResult : matchesCurrent ? panelState.result : null;
  const status: PanelStatus = matchesCurrent
    ? panelState.status
    : activeResult
      ? "completed"
      : "idle";
  const progress = matchesCurrent ? panelState.progress : null;
  const errorMessage = matchesCurrent ? panelState.errorMessage : null;

  async function handleRun() {
    if (!blob || disabled || status === "running") return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setPanelState({
      targetKey,
      status: "running",
      result: activeResult,
      progress: {
        phase: "downloading",
        percent: 0,
        bytesLoaded: 0,
        bytesTotal: ACTIVE_VISUAL_PROFILE.totalSizeBytes,
        detail: "Checking browser cache for pinned model weights…",
      },
      errorMessage: null,
    });

    try {
      const scanResult = await runVisualModelScan(blob, {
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

  const profile = ACTIVE_VISUAL_PROFILE;
  const meterPercent = activeResult ? verdictMeterPercent(activeResult.aiScore) : 0;
  const lowBandPct = Math.round(profile.thresholds.noStrongMax * 100);
  const modBandPct = Math.round(profile.thresholds.moderateMin * 100);
  const strongBandPct = Math.round(profile.thresholds.strongMin * 100);

  return (
    <section
      id="visual-model-panel"
      className="visual-model-panel"
      aria-labelledby="visual-model-heading"
    >
      <div className="visual-model-head">
        <div>
          <span className="visual-model-eyebrow">Optional Layer 4 · On-Device Neural Scan</span>
          <h4 id="visual-model-heading">Deep Visual AI Scan</h4>
        </div>
        <div className="visual-model-chips">
          <span className="visual-chip" title="Model weight download size (cached after first use)">
            {formatModelSize(profile.totalSizeBytes)}
          </span>
          <span className="visual-chip visual-chip-runtime">
            {activeResult ? activeResult.backend.toUpperCase() : "WebGPU / WASM"}
          </span>
        </div>
      </div>

      <p className="visual-model-desc">
        Inspects visual pixel structure locally in a browser worker using{" "}
        <strong>{profile.label}</strong>. Your image never leaves your device. Model weights are
        fetched only when you click below, verified by SHA-256, and cached locally for instant
        repeat scans.
      </p>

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
          Visual AI scan cancelled. Your image stayed on this device.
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
          role="region"
          aria-label="Visual AI scan result"
        >
          <div className="visual-result-top">
            <span className="visual-verdict-badge" data-tone={VERDICT_TONE[activeResult.verdict]}>
              {activeResult.verdictLabel}
            </span>
            <span className="visual-timing-meta">
              {activeResult.backend.toUpperCase()} · {Math.round(activeResult.inferenceMs)} ms
              {activeResult.loadMs > 0
                ? ` (+${(activeResult.loadMs / 1000).toFixed(1)}s load)`
                : " · cached"}
            </span>
          </div>

          <p className="visual-result-summary">{activeResult.summary}</p>

          {/* Calibrated qualitative verdict meter (never a fake "100% authentic" score) */}
          <div className="visual-meter-block">
            <div className="visual-meter-labels" aria-hidden="true">
              <span>No strong signal</span>
              <span>Abstention band</span>
              <span>Strong AI pattern</span>
            </div>
            <div
              className="visual-meter-track"
              role="meter"
              aria-label="Calibrated visual AI pattern index"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={meterPercent}
              aria-valuetext={`${activeResult.verdictLabel} (model index ${activeResult.aiScore.toFixed(2)})`}
            >
              <span
                className="visual-meter-zone visual-meter-zone-clean"
                style={{ left: "0%", width: `${lowBandPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-abstain"
                style={{ left: `${lowBandPct}%`, width: `${modBandPct - lowBandPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-moderate"
                style={{ left: `${modBandPct}%`, width: `${strongBandPct - modBandPct}%` }}
              />
              <span
                className="visual-meter-zone visual-meter-zone-strong"
                style={{ left: `${strongBandPct}%`, width: `${100 - strongBandPct}%` }}
              />
              <span
                className="visual-meter-marker"
                style={{ left: `clamp(4px, ${meterPercent}%, calc(100% - 4px))` }}
              />
            </div>
            <p className="visual-meter-caption">
              Raw classifier index: <code>{activeResult.aiScore.toFixed(3)}</code> (not a calibrated
              probability of AI authorship).
            </p>
          </div>

          {activeResult.perModel && activeResult.perModel.length > 1 ? (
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

          <details className="visual-details">
            <summary>Model provenance, benchmark &amp; measured limitations</summary>
            <dl className="visual-meta-grid">
              <div>
                <dt>Model</dt>
                <dd>{activeResult.modelLabel}</dd>
              </div>
              <div>
                <dt>Pinned revision</dt>
                <dd>
                  <code>{activeResult.revision.slice(0, 12)}</code>
                </dd>
              </div>
              <div>
                <dt>Preprocessing</dt>
                <dd>{activeResult.preprocessingParity}</dd>
              </div>
              <div>
                <dt>Measured corpus ({activeResult.benchmarkSummary.corpusSize} public images)</dt>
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
        </div>
      ) : null}

      <div className="visual-model-actions">
        {status !== "running" ? (
          <button
            type="button"
            className="button-primary"
            disabled={!blob || disabled}
            onClick={() => void handleRun()}
          >
            {activeResult
              ? "Re-run Deep Visual AI Scan (local in browser)"
              : "Run Deep Visual AI Scan (local in browser)"}
          </button>
        ) : null}
        <span className="visual-privacy-hint">
          Local inference only · never uploads your image · never overrides Content Credentials
        </span>
      </div>
    </section>
  );
}
