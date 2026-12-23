import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { PREVIEW_PIXEL_LIMIT, type ImageInfo } from "../../shared/imageInfo";
import {
  runPixelForensics,
  type PixelForensicsMetrics,
  type PixelForensicsResult,
} from "../analysis/forensicsClient";
import type { PixelSignalIndicator, PixelSignalStatus } from "../analysis/pixelForensics";
import type { PixelForensicsController, PixelLabPhase } from "./useDetectionLayers";
import { AlertIcon, CompareIcon, InfoIcon, RefreshIcon } from "./icons";
import "./ForensicLab.css";

export type ForensicLabProps = {
  originalUrl: string | null;
  blob: Blob;
  info: ImageInfo;
  scanId: string;
  controller?: PixelForensicsController;
  hideCaveat?: boolean;
  onResult?: (metrics: PixelForensicsMetrics | null) => void;
};

type ViewMode = "original" | "ela" | "noise" | "fft";

const MODE_OPTIONS: readonly {
  id: ViewMode;
  label: string;
  tech: string | null;
  indicatorIds: readonly PixelSignalIndicator["id"][];
}[] = [
  { id: "original", label: "Original", tech: null, indicatorIds: [] },
  { id: "ela", label: "Compression", tech: "ELA", indicatorIds: ["ela-splice"] },
  {
    id: "noise",
    label: "Grain",
    tech: "Noise",
    indicatorIds: ["noise-inconsistency"],
  },
  {
    id: "fft",
    label: "Grid",
    tech: "2D FFT",
    indicatorIds: ["fft-periodic", "fft-rolloff"],
  },
];

const VIEW_GUIDANCE: Record<
  ViewMode,
  { title: string; normal: string; suspicious: string; legendLow?: string; legendHigh?: string }
> = {
  original: {
    title: "How to use this view",
    normal: "Unaltered reference image.",
    suspicious: "Switch to Compression, Grain, or Grid to inspect hidden pixel patterns.",
  },
  ela: {
    title: "How to read Compression (ELA)",
    normal: "Even dark tones across similar textures (sharp outlines glow slightly).",
    suspicious: "Bright isolated patches can point to edits, splices, or pasted objects.",
    legendLow: "Low change",
    legendHigh: "High change",
  },
  noise: {
    title: "How to read Grain (Noise)",
    normal: "Broadly even texture across smooth and mid-tone areas.",
    suspicious: "Overly smooth patches next to grainy areas can point to AI fill or retouching.",
    legendLow: "Smooth",
    legendHigh: "Grainy",
  },
  fft: {
    title: "How to read Grid (2D FFT)",
    normal: "Bright center fading smoothly outward with no sharp dots.",
    suspicious: "Symmetric off-center dots suggest repeating upscaling or AI grid patterns.",
    legendLow: "Low energy",
    legendHigh: "High energy",
  },
};

const STATUS_LABELS: Record<PixelSignalStatus, string> = {
  elevated: "Flagged",
  typical: "Normal",
  inconclusive: "Unclear",
};

const OVERALL_META: Record<
  PixelForensicsMetrics["overallAnomalyLevel"],
  { label: string; tone: "ok" | "caution" | "warn" }
> = {
  none: { label: "Typical", tone: "ok" },
  mild: { label: "Mild variations", tone: "caution" },
  notable: { label: "Notable anomalies", tone: "warn" },
};

function pickInitialMode(result: PixelForensicsResult): ViewMode {
  const byId = new Map(result.metrics.indicators.map((ind) => [ind.id, ind.status]));
  if (byId.get("ela-splice") === "elevated" && result.maps.elaUrl) return "ela";
  if (byId.get("noise-inconsistency") === "elevated" && result.maps.noiseUrl) return "noise";
  if (
    (byId.get("fft-periodic") === "elevated" || byId.get("fft-rolloff") === "elevated") &&
    result.maps.fftUrl
  ) {
    return "fft";
  }
  return result.maps.elaUrl ? "ela" : "noise";
}

function buildDynamicViewCue(
  mode: ViewMode,
  metrics: PixelForensicsMetrics,
): { tone: "flagged" | "ok" | "info"; title: string; text: string } {
  const byId = new Map(metrics.indicators.map((ind) => [ind.id, ind]));

  if (mode === "original") {
    return {
      tone: "info",
      title: "Reference photo",
      text: "Tap Compression, Grain, or Grid above to inspect hidden pixel patterns.",
    };
  }

  if (mode === "ela") {
    const ind = byId.get("ela-splice");
    if (ind?.status === "elevated") {
      return {
        tone: "flagged",
        title: "What stands out here",
        text: `Some regions react ${metrics.ela.regionVarianceRatio.toFixed(1)}× stronger to re-saving than the rest (normal is under 3.2×). Drag the slider to check bright patches.`,
      };
    }
    if (ind?.status === "inconclusive") {
      return {
        tone: "info",
        title: "Limited signal",
        text: ind.summary,
      };
    }
    return {
      tone: "ok",
      title: "Looks consistent",
      text: `Even compression shading across the image (${metrics.ela.regionVarianceRatio.toFixed(1)}× ratio; normal is under 3.2×). Sharp edges naturally glow a little.`,
    };
  }

  if (mode === "noise") {
    const ind = byId.get("noise-inconsistency");
    if (ind?.status === "elevated") {
      return {
        tone: "flagged",
        title: "What stands out here",
        text: `Grain differs by ${metrics.noise.varianceRatio.toFixed(1)}× across regions (normal is under 4.2×). Drag the slider to compare overly smooth patches against grainy areas.`,
      };
    }
    if (ind?.status === "inconclusive") {
      return {
        tone: "info",
        title: "Limited signal",
        text: ind.summary,
      };
    }
    return {
      tone: "ok",
      title: "Looks consistent",
      text: `Grain looks fairly even across this image (${metrics.noise.varianceRatio.toFixed(1)}× spread; normal is under 4.2×).`,
    };
  }

  const periodic = byId.get("fft-periodic");
  const rolloff = byId.get("fft-rolloff");
  if (periodic?.status === "elevated") {
    return {
      tone: "flagged",
      title: "What stands out here",
      text: `Repeating off-center dots detected (${metrics.fft.periodicSpikeRatio.toFixed(1)}× above background; normal is under 9.0×) — often from AI upscaling or resampling.`,
    };
  }
  if (rolloff?.status === "elevated") {
    return {
      tone: "flagged",
      title: "What stands out here",
      text: `Fine detail drops off unusually (slope ${metrics.fft.highFreqSlope.toFixed(2)}; typical is -4.2 to -0.9) — common in soft AI renders or heavy compression.`,
    };
  }
  if (periodic?.status === "inconclusive" && rolloff?.status === "inconclusive") {
    return {
      tone: "info",
      title: "Limited signal",
      text: periodic.summary,
    };
  }
  return {
    tone: "ok",
    title: "Looks typical",
    text: `Smooth outward fade with no repeating grid dots (${metrics.fft.periodicSpikeRatio.toFixed(1)}× peak; normal is under 9.0×).`,
  };
}

function indicatorPlainBaseline(
  indicator: PixelSignalIndicator,
  metrics: PixelForensicsMetrics,
): string {
  switch (indicator.id) {
    case "ela-splice":
      return `Measured ${metrics.ela.regionVarianceRatio.toFixed(1)}× difference · Normal: under 3.2×`;
    case "noise-inconsistency":
      return `Measured ${metrics.noise.varianceRatio.toFixed(1)}× grain spread · Normal: under 4.2×`;
    case "fft-periodic":
      return `Measured ${metrics.fft.periodicSpikeRatio.toFixed(1)}× peak · Normal: under 9.0×`;
    case "fft-rolloff":
      return `Detail slope ${metrics.fft.highFreqSlope.toFixed(2)} · Typical: -4.2 to -0.9`;
    case "cfa-demosaic":
      return metrics.cfa.applicable
        ? `Sensor score ${metrics.cfa.bayerScore.toFixed(2)} · Camera pattern: 0.20+`
        : "Not checked on this image";
  }
}

export function ForensicLab(props: ForensicLabProps) {
  return <ForensicLabSession key={props.scanId} {...props} />;
}

function ForensicLabSession({
  originalUrl,
  blob,
  info,
  scanId,
  controller: externalController,
  hideCaveat = false,
  onResult,
}: ForensicLabProps) {
  const headingId = useId();
  const sliderId = useId();
  const isLargeImage = info.width * info.height > PREVIEW_PIXEL_LIMIT;
  const megapixels = ((info.width * info.height) / 1_000_000).toFixed(1);

  const [localPhase, setLocalPhase] = useState<PixelLabPhase>(
    isLargeImage ? "deferred" : "running",
  );
  const [localResult, setLocalResult] = useState<PixelForensicsResult | null>(null);
  const [localErrorMessage, setLocalErrorMessage] = useState<string | null>(null);
  const [localRunNonce, setLocalRunNonce] = useState<number>(
    externalController ? 0 : isLargeImage ? 0 : 1,
  );

  const phase = externalController ? externalController.phase : localPhase;
  const result = externalController ? externalController.result : localResult;
  const errorMessage = externalController ? externalController.errorMessage : localErrorMessage;

  const [userMode, setUserMode] = useState<ViewMode | null>(null);
  const [split, setSplit] = useState<number>(50);
  const [fftCompareOriginal, setFftCompareOriginal] = useState<boolean>(false);
  const [dragging, setDragging] = useState<boolean>(false);

  const onResultRef = useRef(onResult);
  useEffect(() => {
    onResultRef.current = onResult;
  }, [onResult]);

  const stageRef = useRef<HTMLDivElement | null>(null);

  const triggerForensics = useCallback(() => {
    if (externalController) {
      externalController.trigger();
      return;
    }
    setLocalPhase("running");
    setLocalErrorMessage(null);
    setLocalResult(null);
    setLocalRunNonce((n) => n + 1);
  }, [externalController]);

  useEffect(() => {
    if (externalController) return;
    if (localRunNonce === 0) {
      onResultRef.current?.(null);
      return;
    }

    const controller = new AbortController();
    let ownedResult: PixelForensicsResult | null = null;
    let active = true;

    void runPixelForensics(blob, { signal: controller.signal })
      .then((forensicResult) => {
        if (!active || controller.signal.aborted) {
          forensicResult.dispose();
          return;
        }
        ownedResult = forensicResult;
        setLocalResult(forensicResult);
        setLocalPhase("ready");
        onResultRef.current?.(forensicResult.metrics);
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) {
          return;
        }
        const message =
          error instanceof Error && error.message
            ? error.message
            : "Local pixel forensics could not complete on this image.";
        setLocalErrorMessage(message);
        setLocalPhase("error");
        onResultRef.current?.(null);
      });

    return () => {
      active = false;
      controller.abort();
      if (ownedResult) {
        ownedResult.dispose();
        ownedResult = null;
      }
      onResultRef.current?.(null);
    };
  }, [externalController, localRunNonce, blob]);

  const activeMode: ViewMode =
    userMode ?? (result ? pickInitialMode(result) : isLargeImage ? "original" : "ela");

  const activeMapUrl = useMemo(() => {
    if (!result) return null;
    if (activeMode === "ela") return result.maps.elaUrl;
    if (activeMode === "noise") return result.maps.noiseUrl;
    if (activeMode === "fft") return result.maps.fftUrl;
    return null;
  }, [activeMode, result]);

  const canSplit =
    phase === "ready" &&
    originalUrl !== null &&
    activeMapUrl !== null &&
    (activeMode === "ela" ||
      activeMode === "noise" ||
      (activeMode === "fft" && fftCompareOriginal));

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(((clientX - rect.left) / rect.width) * 100);
    setSplit(Math.max(0, Math.min(100, pct)));
  }, []);

  const handleStagePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (!canSplit) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      setDragging(true);
      updateSplitFromClientX(event.clientX);
    },
    [canSplit, updateSplitFromClientX],
  );

  const handleStagePointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (!dragging || !canSplit) return;
      updateSplitFromClientX(event.clientX);
    },
    [dragging, canSplit, updateSplitFromClientX],
  );

  const handleStagePointerUp = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDragging(false);
  }, []);

  const guidance = VIEW_GUIDANCE[activeMode];
  const overall = result ? OVERALL_META[result.metrics.overallAnomalyLevel] : null;
  const activeModeOption = MODE_OPTIONS.find((m) => m.id === activeMode);
  const activeModeLabel = activeModeOption
    ? activeModeOption.tech
      ? `${activeModeOption.label} (${activeModeOption.tech})`
      : activeModeOption.label
    : "Original";
  const dynamicCue = result ? buildDynamicViewCue(activeMode, result.metrics) : null;

  const elevatedIds = useMemo(() => {
    const set = new Set<PixelSignalIndicator["id"]>();
    for (const ind of result?.metrics.indicators ?? []) {
      if (ind.status === "elevated") set.add(ind.id);
    }
    return set;
  }, [result]);

  const stageRatioNum =
    activeMode === "fft" && !fftCompareOriginal
      ? 1
      : info.height > 0
        ? info.width / info.height
        : 1;
  const stageStyle = {
    aspectRatio: `${stageRatioNum}`,
    maxWidth: `min(100%, calc(min(62vh, 32rem) * ${stageRatioNum}))`,
  };

  return (
    <section
      className="forensic-lab"
      aria-labelledby={headingId}
      data-scan-id={scanId}
      data-phase={phase}
      data-mode={activeMode}
    >
      <div className="forensic-lab-head">
        <div className="forensic-lab-title-group">
          <div className="forensic-lab-eyebrow">
            <CompareIcon />
            <span>On-device heatmap</span>
            {result ? (
              <span className="forensic-lab-meta">
                {result.metrics.width}×{result.metrics.height} · {result.metrics.durationMs} ms
              </span>
            ) : null}
          </div>
          <h4 id={headingId}>Pixel Forensics</h4>
        </div>

        {overall ? (
          <span className="forensic-overall-pill" data-tone={overall.tone} role="status">
            <span className="forensic-status-symbol" aria-hidden="true">
              {overall.tone === "warn" ? "!" : overall.tone === "caution" ? "~" : "✓"}
            </span>
            {overall.label}
          </span>
        ) : null}
      </div>

      {phase === "deferred" ? (
        <div className="forensic-lab-callout" role="status">
          <div className="forensic-lab-callout-copy">
            <strong>Large image ({megapixels} MP) — paused</strong>
            <p>Click to run Compression, Grain, and Grid checks locally.</p>
          </div>
          <button type="button" className="button-primary" onClick={triggerForensics}>
            Run Pixel Forensics
          </button>
        </div>
      ) : null}

      {phase === "running" ? (
        <div className="forensic-lab-status" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Running compression, grain, grid, and sensor checks…</span>
        </div>
      ) : null}

      {phase === "error" ? (
        <div className="forensic-lab-error" role="alert">
          <AlertIcon />
          <span>{errorMessage ?? "Pixel forensics could not run on this image."}</span>
          <button type="button" className="button button-small" onClick={triggerForensics}>
            <RefreshIcon />
            Retry
          </button>
        </div>
      ) : null}

      {phase === "ready" && result ? (
        <>
          {/* 4-mode view selector with plain-English primary label + tech tag */}
          <div className="forensic-mode-bar" role="group" aria-label="Forensic view mode">
            {MODE_OPTIONS.map((option) => {
              const hasElevated = option.indicatorIds.some((id) => elevatedIds.has(id));
              const isSelected = activeMode === option.id;
              return (
                <button
                  key={option.id}
                  type="button"
                  className="forensic-mode-btn"
                  aria-pressed={isSelected}
                  onClick={() => setUserMode(option.id)}
                >
                  <span className="forensic-mode-label">
                    <span>{option.label}</span>
                    {option.tech ? <span className="forensic-mode-tech">{option.tech}</span> : null}
                  </span>
                  {hasElevated ? (
                    <span
                      className="forensic-mode-alert"
                      aria-label="Flagged anomaly signal"
                      title="Flagged signal in this view"
                    >
                      !
                    </span>
                  ) : null}
                </button>
              );
            })}
          </div>

          {/* Dynamic plain-English callout tied to THIS image & active heatmap */}
          {dynamicCue ? (
            <div className="forensic-dynamic-cue" data-tone={dynamicCue.tone} role="status">
              <strong>{dynamicCue.title}:</strong> <span>{dynamicCue.text}</span>
            </div>
          ) : null}

          {/* Visual inspection stage */}
          <div className="forensic-stage-wrap">
            {activeMode === "original" ? (
              originalUrl ? (
                <div className="forensic-stage" style={stageStyle}>
                  <img
                    src={originalUrl}
                    alt="Original inspected image"
                    className="forensic-stage-img"
                  />
                  <span className="forensic-corner-tag forensic-corner-left">Original</span>
                </div>
              ) : (
                <p className="forensic-stage-fallback">
                  Preview skipped for this large image. Heatmaps are available in Compression,
                  Grain, and Grid tabs.
                </p>
              )
            ) : activeMapUrl ? (
              <div
                ref={stageRef}
                className={`forensic-stage${canSplit ? " forensic-stage-splittable" : ""}${dragging ? " is-dragging" : ""}`}
                style={stageStyle}
                onPointerDown={handleStagePointerDown}
                onPointerMove={handleStagePointerMove}
                onPointerUp={handleStagePointerUp}
                onPointerCancel={handleStagePointerUp}
              >
                <img
                  src={activeMapUrl}
                  alt={`${activeModeLabel} visualization`}
                  className={`forensic-stage-img${activeMode === "fft" ? " forensic-stage-fft" : ""}`}
                  draggable={false}
                />

                {canSplit && originalUrl ? (
                  <>
                    <img
                      src={originalUrl}
                      alt=""
                      aria-hidden="true"
                      className="forensic-stage-img forensic-stage-overlay"
                      style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
                      draggable={false}
                    />
                    <div
                      className="forensic-split-divider"
                      style={{ left: `${split}%` }}
                      aria-hidden="true"
                    >
                      <span className="forensic-split-knob">↔</span>
                    </div>
                    <span className="forensic-corner-tag forensic-corner-left">Original</span>
                    <span className="forensic-corner-tag forensic-corner-right">
                      {activeModeOption?.label ?? activeModeLabel}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="forensic-corner-tag forensic-corner-left">
                      {activeModeOption?.label ?? activeModeLabel}
                    </span>
                    {activeMode === "fft" ? (
                      <span className="forensic-corner-tag forensic-corner-right">
                        Frequency map
                      </span>
                    ) : null}
                  </>
                )}
              </div>
            ) : (
              <p className="forensic-stage-fallback">
                Map unavailable in this browser. Try Grain or Grid.
              </p>
            )}

            {/* Color scale legend */}
            {activeMode !== "original" && guidance.legendLow && guidance.legendHigh ? (
              <div className="forensic-legend" aria-label={`${activeModeLabel} color scale`}>
                <span>{guidance.legendLow}</span>
                <span className={`forensic-legend-bar forensic-legend-${activeMode}`} />
                <span>{guidance.legendHigh}</span>
              </div>
            ) : null}

            {/* Keyboard-accessible Before / After split slider */}
            {activeMode !== "original" && originalUrl && activeMapUrl ? (
              <div className="forensic-split-controls">
                {activeMode === "fft" ? (
                  <label className="forensic-fft-toggle">
                    <input
                      type="checkbox"
                      checked={fftCompareOriginal}
                      onChange={(event) => setFftCompareOriginal(event.target.checked)}
                    />
                    <span>Overlay Original vs 2D FFT split slider</span>
                  </label>
                ) : null}

                {canSplit ? (
                  <div className="forensic-slider-row">
                    <label htmlFor={sliderId} className="forensic-slider-label">
                      Compare
                    </label>
                    <input
                      id={sliderId}
                      type="range"
                      min={0}
                      max={100}
                      step={1}
                      value={split}
                      aria-valuetext={`${split}% Original, ${100 - split}% ${activeModeLabel}`}
                      onChange={(event) => setSplit(Number(event.target.value))}
                      className="forensic-range-input"
                    />
                    <div className="forensic-split-presets">
                      <button
                        type="button"
                        className="forensic-preset-btn"
                        aria-pressed={split === 0}
                        onClick={() => setSplit(0)}
                      >
                        Map
                      </button>
                      <button
                        type="button"
                        className="forensic-preset-btn"
                        aria-pressed={split === 50}
                        onClick={() => setSplit(50)}
                      >
                        50 / 50
                      </button>
                      <button
                        type="button"
                        className="forensic-preset-btn"
                        aria-pressed={split === 100}
                        onClick={() => setSplit(100)}
                      >
                        Original
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>

          {/* Collapsible "How to read" guidance */}
          <details className="forensic-guide">
            <summary>
              <InfoIcon />
              {guidance.title}
            </summary>
            <div className="forensic-guide-cols">
              <p>
                <strong>Normal:</strong> {guidance.normal}
              </p>
              <p>
                <strong>Look for:</strong> {guidance.suspicious}
              </p>
            </div>
          </details>

          {/* Diagnostic indicator cards with visual bars + plain baselines (flagged first) */}
          <div className="forensic-indicators" aria-label="Pixel and frequency diagnostic signals">
            {[...result.metrics.indicators]
              .sort((a, b) => {
                const rank = (s: PixelSignalStatus) =>
                  s === "elevated" ? 0 : s === "typical" ? 1 : 2;
                return rank(a.status) - rank(b.status);
              })
              .map((indicator) => {
                const pct = Math.max(4, Math.min(100, Math.round(indicator.score * 100)));
                return (
                  <div
                    key={indicator.id}
                    className="forensic-indicator-card"
                    data-status={indicator.status}
                  >
                    <div className="forensic-indicator-top">
                      <span className="forensic-indicator-name">{indicator.label}</span>
                      <span className="forensic-indicator-pill" data-status={indicator.status}>
                        <span className="forensic-status-symbol" aria-hidden="true">
                          {indicator.status === "elevated"
                            ? "!"
                            : indicator.status === "typical"
                              ? "✓"
                              : "–"}
                        </span>
                        {STATUS_LABELS[indicator.status]}
                      </span>
                    </div>
                    <p className="forensic-indicator-summary">{indicator.summary}</p>
                    {indicator.status !== "inconclusive" ? (
                      <div className="forensic-indicator-bar-track" aria-hidden="true">
                        <span
                          className="forensic-indicator-bar-fill"
                          data-status={indicator.status}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    ) : null}
                    <p className="forensic-indicator-metric">
                      {indicatorPlainBaseline(indicator, result.metrics)}
                    </p>
                  </div>
                );
              })}
          </div>

          {/* Collapsible numerical measurements & limitations */}
          <details className="forensic-limits-details">
            <summary>Raw measurements &amp; limits ({result.metrics.limitations.length})</summary>
            <dl className="forensic-metrics-dl">
              <div>
                <dt>ELA mean / p95 diff</dt>
                <dd>
                  {result.metrics.ela.meanDiff.toFixed(2)} / {result.metrics.ela.p95Diff.toFixed(2)}
                </dd>
              </div>
              <div>
                <dt>ELA regional ratio / hotspots</dt>
                <dd>
                  {result.metrics.ela.regionVarianceRatio.toFixed(2)}× /{" "}
                  {(result.metrics.ela.hotspotFraction * 100).toFixed(2)}%
                </dd>
              </div>
              <div>
                <dt>Noise global σ / range</dt>
                <dd>
                  {result.metrics.noise.globalStd.toFixed(2)} (
                  {result.metrics.noise.gridMinStd.toFixed(2)}–
                  {result.metrics.noise.gridMaxStd.toFixed(2)})
                </dd>
              </div>
              <div>
                <dt>Noise p90/p10 / chroma ratio</dt>
                <dd>
                  {result.metrics.noise.varianceRatio.toFixed(2)}× /{" "}
                  {result.metrics.noise.chromaLumaRatio.toFixed(2)}
                </dd>
              </div>
              <div>
                <dt>FFT slope / periodic spike</dt>
                <dd>
                  {result.metrics.fft.highFreqSlope.toFixed(2)} /{" "}
                  {result.metrics.fft.periodicSpikeRatio.toFixed(2)}×
                </dd>
              </div>
              <div>
                <dt>Bayer CFA score</dt>
                <dd>
                  {result.metrics.cfa.applicable
                    ? result.metrics.cfa.bayerScore.toFixed(3)
                    : "Not applicable"}
                </dd>
              </div>
            </dl>
            <ul className="forensic-limits-list">
              {result.metrics.limitations.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </details>

          {!hideCaveat ? (
            <p className="forensic-honest-caveat">
              <strong>Inspection aid only:</strong> Re-saving, sharpening, and phone processing also
              alter pixel statistics.
            </p>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
