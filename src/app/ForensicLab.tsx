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
import { AlertIcon, CompareIcon, InfoIcon, RefreshIcon } from "./icons";
import "./ForensicLab.css";

export type ForensicLabProps = {
  originalUrl: string | null;
  blob: Blob;
  info: ImageInfo;
  scanId: string;
  onResult?: (metrics: PixelForensicsMetrics | null) => void;
};

type ViewMode = "original" | "ela" | "noise" | "fft";
type LabPhase = "deferred" | "running" | "ready" | "error";

const MODE_OPTIONS: readonly {
  id: ViewMode;
  label: string;
  shortLabel: string;
  indicatorIds: readonly PixelSignalIndicator["id"][];
}[] = [
  { id: "original", label: "Original", shortLabel: "Original", indicatorIds: [] },
  { id: "ela", label: "ELA Splice Map", shortLabel: "ELA Map", indicatorIds: ["ela-splice"] },
  {
    id: "noise",
    label: "Noise Residual",
    shortLabel: "Noise",
    indicatorIds: ["noise-inconsistency"],
  },
  {
    id: "fft",
    label: "2D FFT Spectrum",
    shortLabel: "2D FFT",
    indicatorIds: ["fft-periodic", "fft-rolloff"],
  },
];

const VIEW_GUIDANCE: Record<
  ViewMode,
  { title: string; normal: string; suspicious: string; legendLow?: string; legendHigh?: string }
> = {
  original: {
    title: "Original image view",
    normal:
      "Displays the unaltered image for visual reference while keeping the exact original file bytes untouched.",
    suspicious:
      "Switch to ELA, Noise Residual, or 2D FFT to inspect hidden compression, grain, and frequency cues.",
  },
  ela: {
    title: "How to read Error Level Analysis (ELA)",
    normal:
      "Uniform dark-to-plum tones across surfaces of similar texture indicate the whole image shares a consistent JPEG compression history. Sharp edges naturally glow slightly brighter.",
    suspicious:
      "A localized patch glowing bright orange or yellow against a calm dark background can mean that area was freshly edited, spliced, or inpainted at a different compression level.",
    legendLow: "Low error delta",
    legendHigh: "High error delta (fresh edit / sharp edge)",
  },
  noise: {
    title: "How to read the Noise Residual Map",
    normal:
      "Authentic camera photos usually carry a broadly consistent grain floor across mid-tone regions (steady teal/cyan texture), even across smooth skies and shadows.",
    suspicious:
      "Abruptly dark, overly smooth islands sitting inside a grainy photo — or a noisy cutout pasted onto a clean background — point to local smoothing, cloning, or inpainting.",
    legendLow: "Smooth / low residual",
    legendHigh: "Strong grain / residual jump",
  },
  fft: {
    title: "How to read the 2D FFT Frequency Spectrum",
    normal:
      "The bright dot in the center is low-frequency structure (DC). Natural images fade smoothly outward like a soft starburst, with faint horizontal/vertical lines along strong edges.",
    suspicious:
      "Sharp, symmetric star-like dots away from the center indicate periodic grid patterns from upsampling, neural decoders, or screen rescaling. Very abrupt outer fade suggests heavy smoothing.",
    legendLow: "Low spectral energy",
    legendHigh: "High energy (DC center · off-center dots = periodic grid)",
  },
};

const STATUS_LABELS: Record<PixelSignalStatus, string> = {
  elevated: "Elevated",
  typical: "Typical",
  inconclusive: "Inconclusive",
};

const OVERALL_META: Record<
  PixelForensicsMetrics["overallAnomalyLevel"],
  { label: string; tone: "ok" | "caution" | "warn" }
> = {
  none: { label: "No strong pixel anomalies", tone: "ok" },
  mild: { label: "Mild pixel anomalies", tone: "caution" },
  notable: { label: "Notable pixel anomalies", tone: "warn" },
};

function indicatorMetricReadout(
  indicator: PixelSignalIndicator,
  metrics: PixelForensicsMetrics,
): string {
  switch (indicator.id) {
    case "ela-splice":
      return `Ratio ${metrics.ela.regionVarianceRatio.toFixed(1)}× · p95 ${metrics.ela.p95Diff.toFixed(1)} · ${(metrics.ela.hotspotFraction * 100).toFixed(1)}% hotspot`;
    case "noise-inconsistency":
      return `p90/p10 ${metrics.noise.varianceRatio.toFixed(1)}× · σ ${metrics.noise.globalStd.toFixed(2)} · C/L ${metrics.noise.chromaLumaRatio.toFixed(2)}`;
    case "fft-periodic":
      return `Peak ${metrics.fft.periodicSpikeRatio.toFixed(1)}× local bg`;
    case "fft-rolloff":
      return `Slope ${metrics.fft.highFreqSlope.toFixed(2)} · H/M ${metrics.fft.midHighEnergyRatio.toFixed(2)}`;
    case "cfa-demosaic":
      return metrics.cfa.applicable
        ? `Bayer score ${metrics.cfa.bayerScore.toFixed(2)}`
        : "Not applicable";
  }
}

export function ForensicLab(props: ForensicLabProps) {
  return <ForensicLabSession key={props.scanId} {...props} />;
}

function ForensicLabSession({ originalUrl, blob, info, scanId, onResult }: ForensicLabProps) {
  const headingId = useId();
  const sliderId = useId();
  const isLargeImage = info.width * info.height > PREVIEW_PIXEL_LIMIT;
  const megapixels = ((info.width * info.height) / 1_000_000).toFixed(1);

  const [phase, setPhase] = useState<LabPhase>(isLargeImage ? "deferred" : "running");
  const [result, setResult] = useState<PixelForensicsResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [activeMode, setActiveMode] = useState<ViewMode>(isLargeImage ? "original" : "ela");
  const [split, setSplit] = useState<number>(50);
  const [fftCompareOriginal, setFftCompareOriginal] = useState<boolean>(false);
  const [dragging, setDragging] = useState<boolean>(false);
  const [runNonce, setRunNonce] = useState<number>(isLargeImage ? 0 : 1);

  const onResultRef = useRef(onResult);
  useEffect(() => {
    onResultRef.current = onResult;
  }, [onResult]);

  const stageRef = useRef<HTMLDivElement | null>(null);

  const triggerForensics = useCallback(() => {
    setPhase("running");
    setErrorMessage(null);
    setResult(null);
    setRunNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    if (runNonce === 0) {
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
        setResult(forensicResult);
        setPhase("ready");
        setActiveMode(forensicResult.maps.elaUrl ? "ela" : "noise");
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
        setErrorMessage(message);
        setPhase("error");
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
  }, [runNonce, blob]);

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
  const activeModeLabel = MODE_OPTIONS.find((m) => m.id === activeMode)?.label ?? "Original";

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
            <span>100% Local · Browser Worker</span>
            {result ? (
              <span className="forensic-lab-meta">
                {result.metrics.width}×{result.metrics.height} · {result.metrics.durationMs} ms
              </span>
            ) : null}
          </div>
          <h4 id={headingId}>Pixel &amp; Frequency Forensics Lab</h4>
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
            <strong>Large image ({megapixels} MP) — pixel forensics paused by default</strong>
            <p>
              To keep your browser fast on images over 16 MP, ELA, noise residual, and 2D FFT
              inspection wait for your click. Everything runs locally on your device.
            </p>
          </div>
          <button type="button" className="button-primary" onClick={triggerForensics}>
            Run Pixel &amp; Frequency Forensics
          </button>
        </div>
      ) : null}

      {phase === "running" ? (
        <div className="forensic-lab-status" role="status" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <span>Computing ELA splice map, SRM noise residual, 2D FFT spectrum, and Bayer CFA…</span>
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
          {/* 4-mode view selector */}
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
                  onClick={() => setActiveMode(option.id)}
                >
                  <span>{option.label}</span>
                  {hasElevated ? (
                    <span
                      className="forensic-mode-alert"
                      aria-label="Elevated anomaly signal"
                      title="Elevated signal in this view"
                    >
                      !
                    </span>
                  ) : null}
                </button>
              );
            })}
          </div>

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
                  Original browser preview was skipped for this large image, while the local
                  forensic maps remain available in the ELA, Noise, and 2D FFT tabs.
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
                      {activeModeLabel}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="forensic-corner-tag forensic-corner-left">
                      {activeModeLabel}
                    </span>
                    {activeMode === "fft" ? (
                      <span className="forensic-corner-tag forensic-corner-right">
                        DC centered · 256×256
                      </span>
                    ) : null}
                  </>
                )}
              </div>
            ) : (
              <p className="forensic-stage-fallback">
                This forensic map could not be rendered in the current browser context. Try
                switching to Noise Residual or 2D FFT Spectrum.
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
                      Compare Original vs {activeModeLabel}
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
                        Map 100%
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

          {/* Plain-English "How to read this view" guidance */}
          <div className="forensic-guide">
            <h5>
              <InfoIcon />
              {guidance.title}
            </h5>
            <div className="forensic-guide-cols">
              <p>
                <strong>Typical photo:</strong> {guidance.normal}
              </p>
              <p>
                <strong>What stands out:</strong> {guidance.suspicious}
              </p>
            </div>
          </div>

          {/* Diagnostic indicator pills */}
          <div className="forensic-indicators" aria-label="Pixel and frequency diagnostic signals">
            {result.metrics.indicators.map((indicator) => (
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
                <p className="forensic-indicator-metric">
                  {indicatorMetricReadout(indicator, result.metrics)}
                </p>
              </div>
            ))}
          </div>

          {/* Collapsible numerical measurements & limitations */}
          <details className="forensic-limits-details">
            <summary>
              Forensic measurements &amp; limits ({result.metrics.limitations.length})
            </summary>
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

          <p className="forensic-honest-caveat">
            <strong>Inspection aid only:</strong> Pixel and frequency forensics highlight visual
            anomalies like local recompression jumps, grain discontinuities, or periodic grids, but
            cannot prove AI generation or human authorship on their own. Re-saving, sharpening, and
            computational phone cameras also alter pixel statistics.
          </p>
        </>
      ) : null}
    </section>
  );
}
