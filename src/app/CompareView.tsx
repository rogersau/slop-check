import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  classifyPerceptualSimilarity,
  computePerceptualHashesFromUrl,
  hammingDistanceHex,
  type PerceptualHashes,
  type PerceptualSimilarityClassification,
} from "../analysis/perceptualHash";
import {
  generatePixelDiff,
  PIXEL_DIFF_SENSITIVITIES,
  summarizePixelDiff,
  type PixelDiffResult,
  type PixelDiffSensitivity,
} from "../analysis/pixelDiff";
import {
  buildComparison,
  type CompareDiff,
  type CompareGroup,
  type CompareItem,
  type CompareLayerSummariesMap,
} from "../domain/compare";
import { ForensicLoupe, type LoupePoint, type LoupeZoom } from "./ForensicLoupe";
import { AlertIcon, DownloadIcon, RefreshIcon } from "./icons";
import "./CompareView.css";

export type CompareVisualMode = "side-by-side" | "split" | "diff";

export type CompareViewProps = {
  a: CompareItem;
  b: CompareItem;
  allItems: CompareItem[];
  onPick: (slot: "a" | "b", id: string) => void;
  onSwap: () => void;
  /** Optional L1–L4 session layer summaries keyed by scan/item ID (for Wave-2B cache wiring). */
  layerSummaries?: CompareLayerSummariesMap;
};

const DIFF_TEXT: Record<CompareDiff, string> = {
  kept: "✓ Kept",
  stripped: "↘ Stripped",
  changed: "≠ Changed",
  added: "+ Added",
  absent: "— Not in either",
};

const LAYER_DIFF_TEXT: Record<CompareDiff, string> = {
  kept: "✓ Match",
  stripped: "↘ Stripped",
  changed: "≠ Different",
  added: "+ Added",
  absent: "— Not run",
};

const GROUPS: readonly CompareGroup[] = [
  "Content Credentials",
  "Metadata",
  "Pixel Forensics",
  "Visual AI Scan",
  "File",
];

const VISUAL_MODE_OPTIONS: readonly { id: CompareVisualMode; label: string }[] = [
  { id: "side-by-side", label: "Side by side" },
  { id: "split", label: "Split slider" },
  { id: "diff", label: "Pixel diff" },
];

const SENSITIVITY_LABELS: Record<PixelDiffSensitivity, string> = {
  "1x": "1×",
  "5x": "5×",
  "15x": "15×",
};

function fmtFacts(item: CompareItem): string {
  const bytes =
    item.info.bytes < 1024
      ? `${item.info.bytes} B`
      : item.info.bytes < 1024 * 1024
        ? `${Math.round(item.info.bytes / 1024)} KB`
        : `${(item.info.bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${item.info.width.toLocaleString()} × ${item.info.height.toLocaleString()} · ${bytes}`;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

/** Maps a pointer event on an `object-fit: contain` image box to normalized [0, 1] image coordinates. */
function pointerToContainedImagePoint(
  clientX: number,
  clientY: number,
  container: HTMLElement,
  imgWidth: number,
  imgHeight: number,
): LoupePoint | null {
  const imgEl = container.querySelector("img");
  const rect = (imgEl ?? container).getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0 || imgWidth <= 0 || imgHeight <= 0) return null;
  const imgAspect = imgWidth / imgHeight;
  const boxAspect = rect.width / rect.height;
  let drawW = rect.width;
  let drawH = rect.height;
  let offsetX = 0;
  let offsetY = 0;
  if (imgAspect > boxAspect) {
    drawH = rect.width / imgAspect;
    offsetY = (rect.height - drawH) / 2;
  } else {
    drawW = rect.height * imgAspect;
    offsetX = (rect.width - drawW) / 2;
  }
  return {
    x: clamp01((clientX - rect.left - offsetX) / drawW),
    y: clamp01((clientY - rect.top - offsetY) / drawH),
  };
}

/** Projects normalized [0, 1] image coordinates into a 4:3 letterboxed box's [0..100]% coordinates. */
function imagePointToContainedPercent(
  point: LoupePoint,
  imgWidth: number,
  imgHeight: number,
  boxAspect: number,
): { leftPct: number; topPct: number } {
  if (imgWidth <= 0 || imgHeight <= 0 || boxAspect <= 0) {
    return { leftPct: point.x * 100, topPct: point.y * 100 };
  }
  const imgAspect = imgWidth / imgHeight;
  if (imgAspect > boxAspect) {
    const heightFrac = boxAspect / imgAspect;
    const topOffset = (1 - heightFrac) / 2;
    return {
      leftPct: point.x * 100,
      topPct: (topOffset + point.y * heightFrac) * 100,
    };
  }
  const widthFrac = imgAspect / boxAspect;
  const leftOffset = (1 - widthFrac) / 2;
  return {
    leftPct: (leftOffset + point.x * widthFrac) * 100,
    topPct: point.y * 100,
  };
}

type DiffState = {
  key: string;
  phase: "idle" | "running" | "ready" | "error";
  result: PixelDiffResult | null;
  diffUrl: string | null;
  errorMessage: string | null;
};

type PerceptualCompareState = {
  key: string;
  phase: "idle" | "ready" | "unavailable";
  hashA: PerceptualHashes | null;
  hashB: PerceptualHashes | null;
  pHashDist: number | null;
  dHashDist: number | null;
  classification: PerceptualSimilarityClassification | null;
};

export function CompareView({ a, b, allItems, onPick, onSwap, layerSummaries }: CompareViewProps) {
  const sliderId = useId();
  const [visualMode, setVisualMode] = useState<CompareVisualMode>("side-by-side");
  const [split, setSplit] = useState<number>(50);
  const [dragging, setDragging] = useState<boolean>(false);
  const [showLoupe, setShowLoupe] = useState<boolean>(false);
  const [loupePoint, setLoupePoint] = useState<LoupePoint>({ x: 0.5, y: 0.5 });
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(4);
  const [loupeLocked, setLoupeLocked] = useState<boolean>(false);
  const [sensitivity, setSensitivity] = useState<PixelDiffSensitivity>("5x");
  const [diffNonce, setDiffNonce] = useState<number>(0);
  const [diffState, setDiffState] = useState<DiffState>({
    key: "",
    phase: "idle",
    result: null,
    diffUrl: null,
    errorMessage: null,
  });
  const [perceptualState, setPerceptualState] = useState<PerceptualCompareState>({
    key: "",
    phase: "idle",
    hashA: null,
    hashB: null,
    pHashDist: null,
    dHashDist: null,
    classification: null,
  });

  const stageRef = useRef<HTMLDivElement | null>(null);
  const hashCacheRef = useRef<Map<string, PerceptualHashes>>(new Map());

  const comparison = useMemo(
    () => buildComparison(a, b, { layerSummaries }),
    [a, b, layerSummaries],
  );

  const visibleGroups = useMemo(
    () => GROUPS.filter((group) => comparison.rows.some((row) => row.group === group)),
    [comparison.rows],
  );

  const options = allItems.map((item, idx) => (
    <option key={item.id} value={item.id}>
      {String(idx + 1).padStart(2, "0")} · {item.label}
    </option>
  ));

  const bothHavePreviews = a.previewUrl !== null && b.previewUrl !== null;
  const dimsMatch = a.info.width === b.info.width && a.info.height === b.info.height;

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
      if (!bothHavePreviews) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      setDragging(true);
      updateSplitFromClientX(event.clientX);
    },
    [bothHavePreviews, updateSplitFromClientX],
  );

  const handleStagePointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (dragging && bothHavePreviews) {
        updateSplitFromClientX(event.clientX);
        return;
      }
      if (showLoupe && !loupeLocked && bothHavePreviews) {
        const pt = pointerToContainedImagePoint(
          event.clientX,
          event.clientY,
          event.currentTarget,
          a.info.width,
          a.info.height,
        );
        if (pt) setLoupePoint(pt);
      }
    },
    [
      dragging,
      bothHavePreviews,
      updateSplitFromClientX,
      showLoupe,
      loupeLocked,
      a.info.width,
      a.info.height,
    ],
  );

  const handleStagePointerUp = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDragging(false);
  }, []);

  const handleInspectHover = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>, width: number, height: number) => {
      if (!showLoupe || loupeLocked || !bothHavePreviews) return;
      const pt = pointerToContainedImagePoint(
        event.clientX,
        event.clientY,
        event.currentTarget,
        width,
        height,
      );
      if (pt) setLoupePoint(pt);
    },
    [showLoupe, loupeLocked, bothHavePreviews],
  );

  const handleInspectClick = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>, width: number, height: number) => {
      if (!showLoupe || !bothHavePreviews) return;
      const pt = pointerToContainedImagePoint(
        event.clientX,
        event.clientY,
        event.currentTarget,
        width,
        height,
      );
      if (pt) setLoupePoint(pt);
      setLoupeLocked((prev) => !prev);
    },
    [showLoupe, bothHavePreviews],
  );

  const perceptualRequestKey =
    a.previewUrl && b.previewUrl ? `${a.id}|${a.previewUrl}|${b.id}|${b.previewUrl}` : "";

  useEffect(() => {
    if (!a.previewUrl || !b.previewUrl || !perceptualRequestKey) {
      return;
    }

    const controller = new AbortController();
    let active = true;
    const urlA = a.previewUrl;
    const urlB = b.previewUrl;
    const cache = hashCacheRef.current;

    const getOrCompute = async (url: string): Promise<PerceptualHashes | null> => {
      const cached = cache.get(url);
      if (cached) return cached;
      const computed = await computePerceptualHashesFromUrl(url, { signal: controller.signal });
      if (computed) {
        if (cache.size >= 32) {
          const firstKey = cache.keys().next().value;
          if (firstKey !== undefined) cache.delete(firstKey);
        }
        cache.set(url, computed);
      }
      return computed;
    };

    void Promise.all([getOrCompute(urlA), getOrCompute(urlB)]).then(([resA, resB]) => {
      if (!active || controller.signal.aborted) return;
      if (!resA || !resB) {
        setPerceptualState({
          key: perceptualRequestKey,
          phase: "unavailable",
          hashA: null,
          hashB: null,
          pHashDist: null,
          dHashDist: null,
          classification: null,
        });
        return;
      }
      const pHashDist = hammingDistanceHex(resA.pHash, resB.pHash);
      const dHashDist = hammingDistanceHex(resA.dHash, resB.dHash);
      const classification = classifyPerceptualSimilarity(pHashDist, dHashDist);
      setPerceptualState({
        key: perceptualRequestKey,
        phase: "ready",
        hashA: resA,
        hashB: resB,
        pHashDist,
        dHashDist,
        classification,
      });
    });

    return () => {
      active = false;
      controller.abort();
    };
  }, [a.previewUrl, b.previewUrl, perceptualRequestKey]);

  const activePerceptual =
    perceptualRequestKey && perceptualState.key === perceptualRequestKey
      ? perceptualState
      : {
          key: perceptualRequestKey,
          phase: (perceptualRequestKey ? "running" : "idle") as
            | "idle"
            | "running"
            | "ready"
            | "unavailable",
          hashA: null,
          hashB: null,
          pHashDist: null,
          dHashDist: null,
          classification: null,
        };

  const diffRequestKey = `${a.id}|${a.previewUrl ?? ""}|${b.id}|${b.previewUrl ?? ""}|${sensitivity}|${diffNonce}`;

  useEffect(() => {
    if (visualMode !== "diff" || !a.previewUrl || !b.previewUrl) {
      return;
    }

    const controller = new AbortController();
    let ownedUrl: string | null = null;
    let active = true;

    void generatePixelDiff(
      { previewUrl: a.previewUrl, width: a.info.width, height: a.info.height },
      { previewUrl: b.previewUrl, width: b.info.width, height: b.info.height },
      { sensitivity, signal: controller.signal },
    )
      .then((res) => {
        if (!active || controller.signal.aborted) return;
        const url = URL.createObjectURL(res.diffBlob);
        ownedUrl = url;
        setDiffState({
          key: diffRequestKey,
          phase: "ready",
          result: res,
          diffUrl: url,
          errorMessage: null,
        });
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        const message =
          error instanceof Error && error.message
            ? error.message
            : "Could not compute pixel difference for these images.";
        setDiffState({
          key: diffRequestKey,
          phase: "error",
          result: null,
          diffUrl: null,
          errorMessage: message,
        });
      });

    return () => {
      active = false;
      controller.abort();
      if (ownedUrl) {
        URL.revokeObjectURL(ownedUrl);
        ownedUrl = null;
      }
    };
  }, [
    visualMode,
    a.id,
    a.previewUrl,
    a.info.width,
    a.info.height,
    b.id,
    b.previewUrl,
    b.info.width,
    b.info.height,
    sensitivity,
    diffRequestKey,
  ]);

  const activeDiff =
    visualMode === "diff" && diffState.key === diffRequestKey
      ? diffState
      : {
          key: diffRequestKey,
          phase: (visualMode === "diff" && bothHavePreviews ? "running" : "idle") as
            | "idle"
            | "running"
            | "ready"
            | "error",
          result: null,
          diffUrl: null,
          errorMessage: null,
        };

  const stageRatioNum = a.info.height > 0 ? a.info.width / a.info.height : 4 / 3;
  const stageStyle = {
    aspectRatio: `${stageRatioNum}`,
    maxWidth: `min(100%, calc(min(62vh, 32rem) * ${stageRatioNum}))`,
  };

  return (
    <section className="compare" aria-labelledby="compare-heading" data-visual-mode={visualMode}>
      <header className="compare-head">
        <p className="eyebrow">Side by side</p>
        <h3 id="compare-heading">What survived between these copies</h3>
        <div className="compare-pickers">
          <label>
            Original (A)
            <select value={a.id} onChange={(e) => onPick("a", e.target.value)}>
              {options}
            </select>
          </label>
          <button
            type="button"
            className="button button-small compare-swap-btn"
            onClick={onSwap}
            aria-label="Swap A and B"
          >
            ⇄
          </button>
          <label>
            Copy (B)
            <select value={b.id} onChange={(e) => onPick("b", e.target.value)}>
              {options}
            </select>
          </label>
        </div>

        <div className="compare-mode-row">
          <div className="compare-mode-bar" role="group" aria-label="Visual comparison mode">
            {VISUAL_MODE_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className="compare-mode-btn"
                aria-pressed={visualMode === opt.id}
                onClick={() => setVisualMode(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="compare-loupe-toggle"
            aria-pressed={showLoupe && bothHavePreviews}
            disabled={!bothHavePreviews}
            title={
              bothHavePreviews
                ? "Inspect synced 2×/4×/8× zoomed pixels side by side"
                : "Pixel Loupe requires previews for both images"
            }
            onClick={() => setShowLoupe((open) => !open)}
          >
            Pixel Loupe
          </button>
          {!dimsMatch && (visualMode !== "side-by-side" || showLoupe) ? (
            <span className="compare-dim-badge">Different sizes — B scaled to match A</span>
          ) : null}
        </div>
      </header>

      {visualMode === "side-by-side" ? (
        <div className="compare-plates">
          {[a, b].map((item, i) => (
            <figure key={item.id} className="compare-plate" data-slot={i ? "B" : "A"}>
              <div
                className={`compare-mat${showLoupe && bothHavePreviews ? " compare-mat-inspectable" : ""}`}
                onPointerMove={(e) => handleInspectHover(e, item.info.width, item.info.height)}
                onPointerDown={(e) => handleInspectClick(e, item.info.width, item.info.height)}
              >
                {item.previewUrl ? (
                  <img
                    src={item.previewUrl}
                    alt={`Specimen ${i ? "B" : "A"}`}
                    className={item.info.width < 256 ? "pixelated" : undefined}
                  />
                ) : (
                  <p className="preview-skipped">Preview skipped (large image)</p>
                )}
                {showLoupe && bothHavePreviews
                  ? (() => {
                      const pos = imagePointToContainedPercent(
                        loupePoint,
                        item.info.width,
                        item.info.height,
                        4 / 3,
                      );
                      return (
                        <span
                          className="compare-crosshair"
                          style={{
                            left: `${pos.leftPct}%`,
                            top: `${pos.topPct}%`,
                          }}
                          aria-hidden="true"
                        />
                      );
                    })()
                  : null}
                <span className="slot-badge" aria-hidden="true">
                  {i ? "B" : "A"}
                </span>
              </div>
              <figcaption>
                <span className="compare-name">{item.label}</span>
                <span className="compare-facts">{fmtFacts(item)}</span>
                <span className="compare-verdict">
                  <span className="verdict-dot" data-kind={item.headline.kind} aria-hidden="true" />
                  {item.headline.title}
                </span>
              </figcaption>
            </figure>
          ))}
        </div>
      ) : null}

      {visualMode === "split" ? (
        <div className="compare-split-wrap">
          {bothHavePreviews && a.previewUrl && b.previewUrl ? (
            <>
              <div
                ref={stageRef}
                className={`compare-stage compare-stage-splittable${dragging ? " is-dragging" : ""}`}
                style={stageStyle}
                onPointerDown={handleStagePointerDown}
                onPointerMove={handleStagePointerMove}
                onPointerUp={handleStagePointerUp}
                onPointerCancel={handleStagePointerUp}
              >
                <img
                  src={b.previewUrl}
                  alt={`Specimen B: ${b.label}`}
                  className={`compare-stage-img${b.info.width < 256 ? " pixelated" : ""}`}
                  draggable={false}
                />
                <img
                  src={a.previewUrl}
                  alt=""
                  aria-hidden="true"
                  className={`compare-stage-img compare-stage-overlay${a.info.width < 256 ? " pixelated" : ""}`}
                  style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
                  draggable={false}
                />
                <div
                  className="compare-split-divider"
                  style={{ left: `${split}%` }}
                  aria-hidden="true"
                >
                  <span className="compare-split-knob">↔</span>
                </div>
                <span className="compare-corner-tag compare-corner-left">A · {a.label}</span>
                <span className="compare-corner-tag compare-corner-right">B · {b.label}</span>
              </div>

              <div className="compare-split-controls">
                <label htmlFor={sliderId} className="compare-slider-label">
                  Split curtain
                </label>
                <input
                  id={sliderId}
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={split}
                  aria-valuetext={`${split}% A (${a.label}), ${100 - split}% B (${b.label})`}
                  onChange={(event) => setSplit(Number(event.target.value))}
                  className="compare-range-input"
                />
                <div className="compare-split-presets">
                  <button
                    type="button"
                    className="compare-preset-btn"
                    aria-pressed={split === 100}
                    onClick={() => setSplit(100)}
                  >
                    100% A
                  </button>
                  <button
                    type="button"
                    className="compare-preset-btn"
                    aria-pressed={split === 50}
                    onClick={() => setSplit(50)}
                  >
                    50 / 50
                  </button>
                  <button
                    type="button"
                    className="compare-preset-btn"
                    aria-pressed={split === 0}
                    onClick={() => setSplit(0)}
                  >
                    100% B
                  </button>
                </div>
              </div>
            </>
          ) : (
            <p className="compare-stage-fallback">
              Split slider requires previews for both images (skipped on images larger than 16 MP).
            </p>
          )}

          <div className="compare-specimen-strip">
            {[a, b].map((item, i) => (
              <div key={item.id} className="compare-specimen-card">
                <div className="compare-specimen-head">
                  <span className="compare-specimen-slot" aria-hidden="true">
                    {i ? "B" : "A"}
                  </span>
                  <span className="compare-specimen-label">{item.label}</span>
                </div>
                <span className="compare-facts">{fmtFacts(item)}</span>
                <span className="compare-verdict">
                  <span className="verdict-dot" data-kind={item.headline.kind} aria-hidden="true" />
                  {item.headline.title}
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {visualMode === "diff" ? (
        <div className="compare-diff-wrap">
          <div className="compare-diff-toolbar">
            <div className="compare-sensitivity-group">
              <span className="compare-sensitivity-label">Sensitivity</span>
              <div className="compare-sensitivity-pills" role="group" aria-label="Diff sensitivity">
                {PIXEL_DIFF_SENSITIVITIES.map((level) => (
                  <button
                    key={level}
                    type="button"
                    className="compare-preset-btn"
                    aria-pressed={sensitivity === level}
                    onClick={() => setSensitivity(level)}
                  >
                    {SENSITIVITY_LABELS[level]}
                  </button>
                ))}
              </div>
            </div>

            {activeDiff.phase === "ready" && activeDiff.diffUrl ? (
              <a
                href={activeDiff.diffUrl}
                download={`slop-check-pixel-diff-${sensitivity}.png`}
                className="compare-diff-download"
              >
                <DownloadIcon />
                Download diff PNG
              </a>
            ) : null}
          </div>

          {!bothHavePreviews ? (
            <p className="compare-stage-fallback">
              Pixel diff requires decoded previews for both images (skipped on images larger than 16
              MP).
            </p>
          ) : activeDiff.phase === "running" ? (
            <div className="compare-diff-status" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <span>Computing pixel difference heatmap locally…</span>
            </div>
          ) : activeDiff.phase === "error" ? (
            <div className="compare-diff-error" role="alert">
              <AlertIcon />
              <span>{activeDiff.errorMessage ?? "Could not generate pixel diff."}</span>
              <button
                type="button"
                className="button button-small"
                onClick={() => setDiffNonce((n) => n + 1)}
              >
                <RefreshIcon />
                Retry
              </button>
            </div>
          ) : activeDiff.phase === "ready" && activeDiff.result && activeDiff.diffUrl ? (
            <>
              <div
                className={`compare-stage${showLoupe && bothHavePreviews ? " compare-mat-inspectable" : ""}`}
                style={stageStyle}
                onPointerMove={(e) => handleInspectHover(e, a.info.width, a.info.height)}
                onPointerDown={(e) => handleInspectClick(e, a.info.width, a.info.height)}
              >
                <img
                  src={activeDiff.diffUrl}
                  alt={`Pixel difference heatmap between ${a.label} and ${b.label} at ${SENSITIVITY_LABELS[sensitivity]} sensitivity`}
                  className="compare-stage-img"
                />
                {showLoupe && bothHavePreviews ? (
                  <span
                    className="compare-crosshair"
                    style={{
                      left: `${loupePoint.x * 100}%`,
                      top: `${loupePoint.y * 100}%`,
                    }}
                    aria-hidden="true"
                  />
                ) : null}
                <span className="compare-corner-tag compare-corner-left">
                  Pixel diff · {SENSITIVITY_LABELS[sensitivity]}
                </span>
                <span className="compare-corner-tag compare-corner-right">
                  {activeDiff.result.dimensionsMatch ? "Same size" : "Scaled to A"}
                </span>
              </div>

              <div className="compare-diff-legend" aria-label="Pixel difference heatmap scale">
                <span className="compare-diff-legend-low">No change</span>
                <span className="compare-diff-legend-bar" aria-hidden="true" />
                <span className="compare-diff-legend-high">Big change</span>
              </div>

              <p className="compare-diff-summary" role="status">
                {summarizePixelDiff(activeDiff.result)}
              </p>

              <dl className="compare-diff-stats">
                <div className="compare-diff-stat">
                  <dt>Changed pixels</dt>
                  <dd>{activeDiff.result.changedPixelsPct.toFixed(1)}%</dd>
                </div>
                <div className="compare-diff-stat">
                  <dt>Average shift</dt>
                  <dd>{activeDiff.result.meanDelta.toFixed(1)} / 255</dd>
                </div>
                <div className="compare-diff-stat">
                  <dt>Peak shift</dt>
                  <dd>{activeDiff.result.maxDelta} / 255</dd>
                </div>
                <div className="compare-diff-stat">
                  <dt>Dimensions</dt>
                  <dd>
                    {activeDiff.result.dimensionsMatch
                      ? `${activeDiff.result.widthA}×${activeDiff.result.heightA}`
                      : `${activeDiff.result.widthA}×${activeDiff.result.heightA} → ${activeDiff.result.widthB}×${activeDiff.result.heightB}`}
                  </dd>
                </div>
              </dl>

              <p className="compare-diff-note">
                Computed locally on derived copies — original image bytes stay untouched. Re-saving
                or resizing shifts pixels without proving manipulation or AI generation.
              </p>
            </>
          ) : null}
        </div>
      ) : null}

      {showLoupe && bothHavePreviews && a.previewUrl && b.previewUrl ? (
        <div className="compare-loupe-slot">
          <ForensicLoupe
            imageUrl={a.previewUrl}
            imageLabel={`A · ${a.label}`}
            compareUrl={b.previewUrl}
            compareLabel={`B · ${b.label}`}
            naturalWidth={a.info.width}
            naturalHeight={a.info.height}
            point={loupePoint}
            onPointChange={setLoupePoint}
            zoom={loupeZoom}
            onZoomChange={setLoupeZoom}
            locked={loupeLocked}
            onLockedChange={setLoupeLocked}
            onClose={() => setShowLoupe(false)}
          />
        </div>
      ) : null}

      {bothHavePreviews && activePerceptual.phase === "running" ? (
        <div className="compare-phash-banner" data-band="loading" role="status" aria-live="polite">
          <span className="compare-phash-eyebrow">Visual similarity (pHash)</span>
          <span className="compare-phash-loading">Computing perceptual hashes locally…</span>
        </div>
      ) : activePerceptual.phase === "ready" &&
        activePerceptual.classification &&
        activePerceptual.hashA &&
        activePerceptual.hashB &&
        activePerceptual.pHashDist !== null &&
        activePerceptual.dHashDist !== null ? (
        <div
          className="compare-phash-banner"
          data-band={activePerceptual.classification.band}
          role="region"
          aria-label="Visual similarity (pHash)"
        >
          <div className="compare-phash-head">
            <div className="compare-phash-title-group">
              <span className="compare-phash-eyebrow">Visual similarity (pHash)</span>
              <strong className="compare-phash-band">
                {activePerceptual.classification.label}
              </strong>
            </div>
            <div className="compare-phash-chips">
              <span className="compare-phash-dist-chip">
                {activePerceptual.pHashDist} / 64 bits different
              </span>
              <span className="compare-phash-sub-chip">
                dHash: {activePerceptual.dHashDist} / 64
              </span>
            </div>
          </div>
          <p className="compare-phash-detail">{activePerceptual.classification.detail}</p>
          <div className="compare-phash-codes">
            <span>
              A: <kbd>{activePerceptual.hashA.pHash}</kbd>
            </span>
            <span>
              B: <kbd>{activePerceptual.hashB.pHash}</kbd>
            </span>
          </div>
        </div>
      ) : null}

      <p className="compare-summary" role="status">
        {comparison.takeaway}
      </p>

      <table className="compare-table">
        <caption className="visually-hidden">Provenance signals in image A and image B</caption>
        <thead>
          <tr>
            <th scope="col">Signal</th>
            <th scope="col">A · Original</th>
            <th scope="col">B · Copy</th>
            <th scope="col">Result</th>
          </tr>
        </thead>
        {visibleGroups.map((group) => {
          const isLayerGroup = group === "Pixel Forensics" || group === "Visual AI Scan";
          const chipLabels = isLayerGroup ? LAYER_DIFF_TEXT : DIFF_TEXT;
          return (
            <tbody key={group}>
              <tr className="compare-group">
                <th colSpan={4} scope="colgroup">
                  {group}
                </th>
              </tr>
              {comparison.rows
                .filter((r) => r.group === group)
                .map((r) => (
                  <tr key={r.id} data-diff={r.diff}>
                    <th scope="row">{r.label}</th>
                    <td data-label="A">{r.a ?? "—"}</td>
                    <td data-label="B">
                      {r.b ?? "—"}
                      {r.delta ? <span className="diff-delta">{r.delta}</span> : null}
                    </td>
                    <td>
                      <span className="diff-chip" data-diff={r.diff}>
                        {r.id === "sha256" && !comparison.identicalBytes
                          ? "Different bytes"
                          : chipLabels[r.diff]}
                      </span>
                    </td>
                  </tr>
                ))}
            </tbody>
          );
        })}
      </table>
    </section>
  );
}
