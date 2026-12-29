import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  FULL_FRAME_CROP_RECT,
  resolvePixelCropRect,
  validateCropRect,
  type NormalizedCropRect,
  type ScreenshotCropDetection,
} from "../analysis/screenshotCrop";
import type { VisualCropSource } from "../analysis/visualModel";
import { AlertIcon } from "./icons";
import "./ScreenshotCropDrawer.css";

export type ScreenshotCropDrawerProps = {
  originalUrl: string | null;
  blob: Blob;
  imageWidth?: number;
  imageHeight?: number;
  detection?: ScreenshotCropDetection | null;
  scanning?: boolean;
  onScanCropped: (cropRect: NormalizedCropRect, source: VisualCropSource) => void;
  onScanFullImage: () => void;
  onClose: () => void;
};

export type CropCornerId = "tl" | "tr" | "br" | "bl";
export type CropPresetId = "auto" | "center" | "full" | "custom";

export type CropUpdateResult =
  | { accepted: true; rect: NormalizedCropRect; feedback: null }
  | { accepted: false; rect: NormalizedCropRect; feedback: string };

// eslint-disable-next-line react/only-export-components -- shared preset constant paired with ScreenshotCropDrawer
export const CENTER_SCREENSHOT_CROP_RECT: NormalizedCropRect = {
  x: 0.04,
  y: 0.16,
  width: 0.92,
  height: 0.62,
};

export const CROP_NUDGE_STEP = 0.01;
export const CROP_NUDGE_SHIFT_STEP = 0.05;
export const MIN_CROP_SPAN = 0.1;

// eslint-disable-next-line react/only-export-components -- shared handle metadata paired with ScreenshotCropDrawer
export const CROP_CORNER_HANDLES: readonly {
  id: CropCornerId;
  shortLabel: "TL" | "TR" | "BR" | "BL";
  label: string;
}[] = [
  { id: "tl", shortLabel: "TL", label: "Top-left crop corner" },
  { id: "tr", shortLabel: "TR", label: "Top-right crop corner" },
  { id: "br", shortLabel: "BR", label: "Bottom-right crop corner" },
  { id: "bl", shortLabel: "BL", label: "Bottom-left crop corner" },
];

type DrawerSession = {
  sourceBlob: Blob;
  rect: NormalizedCropRect;
  activePreset: CropPresetId;
  userEdited: boolean;
  feedback: string | null;
};

function roundCoord(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

// eslint-disable-next-line react/only-export-components -- pure geometry helper paired with ScreenshotCropDrawer
export function resolveInitialScreenshotCrop(detection?: ScreenshotCropDetection | null): {
  rect: NormalizedCropRect;
  activePreset: Exclude<CropPresetId, "custom">;
  canAutoCrop: boolean;
} {
  if (detection?.detected && validateCropRect(detection.cropRect).valid) {
    return {
      rect: { ...detection.cropRect },
      activePreset: "auto",
      canAutoCrop: true,
    };
  }
  return {
    rect: CENTER_SCREENSHOT_CROP_RECT,
    activePreset: "center",
    canAutoCrop: false,
  };
}

// eslint-disable-next-line react/only-export-components -- pure geometry helper paired with ScreenshotCropDrawer
export function moveCropCorner(
  rect: NormalizedCropRect,
  corner: CropCornerId,
  nextPoint: { x: number; y: number },
): CropUpdateResult {
  const px = roundCoord(clamp01(nextPoint.x));
  const py = roundCoord(clamp01(nextPoint.y));

  let left = rect.x;
  let top = rect.y;
  let right = rect.x + rect.width;
  let bottom = rect.y + rect.height;

  if (corner === "tl" || corner === "bl") left = px;
  if (corner === "tr" || corner === "br") right = px;
  if (corner === "tl" || corner === "tr") top = py;
  if (corner === "bl" || corner === "br") bottom = py;

  if (right - left < MIN_CROP_SPAN || bottom - top < MIN_CROP_SPAN) {
    return {
      accepted: false,
      rect,
      feedback: "Keep the crop box at least 10% wide and tall around the image.",
    };
  }

  const candidate: NormalizedCropRect = {
    x: roundCoord(clamp01(left)),
    y: roundCoord(clamp01(top)),
    width: roundCoord(Math.min(1 - clamp01(left), right - left)),
    height: roundCoord(Math.min(1 - clamp01(top), bottom - top)),
  };

  const check = validateCropRect(candidate);
  if (!check.valid) {
    return { accepted: false, rect, feedback: check.reason };
  }
  return { accepted: true, rect: candidate, feedback: null };
}

// eslint-disable-next-line react/only-export-components -- pure keyboard-nudge helper paired with ScreenshotCropDrawer
export function nudgeCropCorner(
  rect: NormalizedCropRect,
  corner: CropCornerId,
  key: string,
  shiftKey = false,
): CropUpdateResult | null {
  const step = shiftKey ? CROP_NUDGE_SHIFT_STEP : CROP_NUDGE_STEP;
  let dx = 0;
  let dy = 0;
  if (key === "ArrowLeft") dx = -step;
  else if (key === "ArrowRight") dx = step;
  else if (key === "ArrowUp") dy = -step;
  else if (key === "ArrowDown") dy = step;
  else return null;

  const curX = corner === "tl" || corner === "bl" ? rect.x : rect.x + rect.width;
  const curY = corner === "tl" || corner === "tr" ? rect.y : rect.y + rect.height;
  return moveCropCorner(rect, corner, { x: curX + dx, y: curY + dy });
}

function cornerPoint(rect: NormalizedCropRect, corner: CropCornerId): { x: number; y: number } {
  switch (corner) {
    case "tl":
      return { x: rect.x, y: rect.y };
    case "tr":
      return { x: rect.x + rect.width, y: rect.y };
    case "br":
      return { x: rect.x + rect.width, y: rect.y + rect.height };
    case "bl":
      return { x: rect.x, y: rect.y + rect.height };
  }
}

export function ScreenshotCropDrawer({
  originalUrl,
  blob,
  imageWidth,
  imageHeight,
  detection = null,
  scanning = false,
  onScanCropped,
  onScanFullImage,
  onClose,
}: ScreenshotCropDrawerProps) {
  const headingId = useId();
  const instructionsId = useId();

  const initial = useMemo(() => resolveInitialScreenshotCrop(detection), [detection]);

  const [session, setSession] = useState<DrawerSession>(() => ({
    sourceBlob: blob,
    rect: initial.rect,
    activePreset: initial.activePreset,
    userEdited: false,
    feedback: null,
  }));

  const isSameBlob = session.sourceBlob === blob;
  const rect = isSameBlob && session.userEdited ? session.rect : initial.rect;
  const activePreset: CropPresetId =
    isSameBlob && session.userEdited ? session.activePreset : initial.activePreset;
  const feedback = isSameBlob ? session.feedback : null;

  const [draggingCorner, setDraggingCorner] = useState<CropCornerId | null>(null);
  const [loadedDims, setLoadedDims] = useState<{
    blob: Blob;
    width: number;
    height: number;
  } | null>(null);
  const [previewReady, setPreviewReady] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const sourceImgRef = useRef<HTMLImageElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rectRef = useRef<NormalizedCropRect>(rect);
  const grabOffsetRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  useEffect(() => {
    rectRef.current = rect;
  }, [rect]);

  const effectiveDims = useMemo(
    () =>
      loadedDims && loadedDims.blob === blob
        ? { width: loadedDims.width, height: loadedDims.height }
        : imageWidth && imageHeight && imageWidth > 0 && imageHeight > 0
          ? { width: imageWidth, height: imageHeight }
          : null,
    [blob, imageHeight, imageWidth, loadedDims],
  );

  const cropPx = useMemo(
    () =>
      effectiveDims ? resolvePixelCropRect(rect, effectiveDims.width, effectiveDims.height) : null,
    [effectiveDims, rect],
  );

  // Render live cropped preview directly from the loaded image element (zero heavy copies)
  const drawPreview = useCallback(() => {
    const img = sourceImgRef.current;
    const canvas = previewCanvasRef.current;
    if (!img || !canvas || !img.complete || img.naturalWidth <= 0 || img.naturalHeight <= 0) {
      return;
    }
    const px = resolvePixelCropRect(rect, img.naturalWidth, img.naturalHeight);
    const maxEdge = 480;
    const scale = Math.min(1, maxEdge / Math.max(1, px.width, px.height));
    const dstW = Math.max(2, Math.round(px.width * scale));
    const dstH = Math.max(2, Math.round(px.height * scale));
    canvas.width = dstW;
    canvas.height = dstH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, dstW, dstH);
    ctx.drawImage(img, px.x, px.y, px.width, px.height, 0, 0, dstW, dstH);
    setPreviewReady(true);
  }, [rect]);

  useEffect(() => {
    drawPreview();
  }, [drawPreview, loadedDims]);

  const applyUpdate = useCallback(
    (result: CropUpdateResult, preset: CropPresetId = "custom") => {
      setSession((prev) => {
        const same = prev.sourceBlob === blob;
        const baseRect = same && prev.userEdited ? prev.rect : initial.rect;
        const basePreset = same && prev.userEdited ? prev.activePreset : initial.activePreset;
        return {
          sourceBlob: blob,
          rect: result.accepted ? result.rect : baseRect,
          activePreset: result.accepted ? preset : basePreset,
          userEdited: result.accepted ? true : same ? prev.userEdited : false,
          feedback: result.feedback,
        };
      });
    },
    [blob, initial.activePreset, initial.rect],
  );

  const selectPreset = useCallback(
    (preset: Exclude<CropPresetId, "custom">) => {
      const nextRect =
        preset === "auto"
          ? initial.rect
          : preset === "center"
            ? CENTER_SCREENSHOT_CROP_RECT
            : FULL_FRAME_CROP_RECT;
      setSession({
        sourceBlob: blob,
        rect: nextRect,
        activePreset: preset,
        userEdited: true,
        feedback: null,
      });
    },
    [blob, initial.rect],
  );

  const pointerToNormalized = useCallback((clientX: number, clientY: number) => {
    const stage = stageRef.current;
    if (!stage) return null;
    const bounds = stage.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) return null;
    return {
      x: (clientX - bounds.left) / bounds.width,
      y: (clientY - bounds.top) / bounds.height,
    };
  }, []);

  const handleCornerPointerDown = useCallback(
    (corner: CropCornerId, event: ReactPointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      event.currentTarget.focus({ preventScroll: true });

      rectRef.current = rect;
      const pt = pointerToNormalized(event.clientX, event.clientY);
      const cur = cornerPoint(rect, corner);
      grabOffsetRef.current = pt ? { x: cur.x - pt.x, y: cur.y - pt.y } : { x: 0, y: 0 };
      setDraggingCorner(corner);
    },
    [pointerToNormalized, rect],
  );

  const handleCornerPointerMove = useCallback(
    (corner: CropCornerId, event: ReactPointerEvent<HTMLButtonElement>) => {
      if (draggingCorner !== corner) return;
      const pt = pointerToNormalized(event.clientX, event.clientY);
      if (!pt) return;
      const result = moveCropCorner(rectRef.current, corner, {
        x: pt.x + grabOffsetRef.current.x,
        y: pt.y + grabOffsetRef.current.y,
      });
      if (result.accepted) rectRef.current = result.rect;
      applyUpdate(result, "custom");
    },
    [applyUpdate, draggingCorner, pointerToNormalized],
  );

  const handleCornerPointerUp = useCallback((event: ReactPointerEvent<HTMLButtonElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDraggingCorner(null);
  }, []);

  const handleCornerKeyDown = useCallback(
    (corner: CropCornerId, event: ReactKeyboardEvent<HTMLButtonElement>) => {
      const result = nudgeCropCorner(rect, corner, event.key, event.shiftKey);
      if (!result) return;
      event.preventDefault();
      if (result.accepted) rectRef.current = result.rect;
      applyUpdate(result, "custom");
    },
    [applyUpdate, rect],
  );

  const handleScanClick = useCallback(() => {
    if (scanning) return;
    if (activePreset === "full") {
      onScanFullImage();
      return;
    }
    const check = validateCropRect(rect);
    if (!check.valid) {
      applyUpdate({ accepted: false, rect, feedback: check.reason });
      return;
    }
    const source: VisualCropSource =
      activePreset === "auto" && initial.canAutoCrop ? "auto-screenshot" : "manual-screenshot";
    onScanCropped(rect, source);
  }, [
    activePreset,
    applyUpdate,
    initial.canAutoCrop,
    onScanCropped,
    onScanFullImage,
    rect,
    scanning,
  ]);

  const stageStyle: CSSProperties | undefined = effectiveDims
    ? {
        aspectRatio: `${effectiveDims.width} / ${effectiveDims.height}`,
        maxWidth: `min(100%, calc(min(54vh, 26rem) * ${effectiveDims.width / effectiveDims.height}))`,
      }
    : undefined;

  const leftPct = (rect.x * 100).toFixed(2);
  const topPct = (rect.y * 100).toFixed(2);
  const rightPct = ((rect.x + rect.width) * 100).toFixed(2);
  const bottomPct = ((rect.y + rect.height) * 100).toFixed(2);
  const maskPath = `M0 0 H100 V100 H0 Z M${leftPct} ${topPct} H${rightPct} V${bottomPct} H${leftPct} Z`;

  const removedPct = Math.round(Math.max(0, 1 - rect.width * rect.height) * 100);

  return (
    <section
      className="screenshot-drawer"
      aria-labelledby={headingId}
      data-auto-detected={initial.canAutoCrop ? "true" : "false"}
    >
      <div className="screenshot-drawer-head">
        <div className="screenshot-drawer-title-group">
          <div className="screenshot-drawer-eyebrow">
            <span>Phone screenshot tool</span>
            {initial.canAutoCrop ? (
              <span className="screenshot-context-chip">Auto-cropped {removedPct}% UI bars</span>
            ) : null}
          </div>
          <h4 id={headingId}>Crop screenshot to image</h4>
        </div>

        <button
          type="button"
          className="button button-small screenshot-close-btn"
          onClick={onClose}
          aria-label="Close crop screenshot drawer"
        >
          Close
        </button>
      </div>

      <p className="screenshot-drawer-subtitle">
        Frame just the image inside the screenshot — leave out status bars, captions, comments, and
        black bars.
      </p>

      <div className="screenshot-workspace">
        <div className="screenshot-editor-col">
          <div className="screenshot-presets" role="group" aria-label="Screenshot crop presets">
            {initial.canAutoCrop ? (
              <button
                type="button"
                className="screenshot-preset-btn"
                aria-pressed={activePreset === "auto"}
                onClick={() => selectPreset("auto")}
              >
                Auto-crop
              </button>
            ) : null}
            <button
              type="button"
              className="screenshot-preset-btn"
              aria-pressed={activePreset === "center"}
              onClick={() => selectPreset("center")}
            >
              Center image
            </button>
            <button
              type="button"
              className="screenshot-preset-btn"
              aria-pressed={activePreset === "full"}
              onClick={() => selectPreset("full")}
            >
              Full screenshot
            </button>
          </div>

          <div className="screenshot-stage-outer">
            <div
              ref={stageRef}
              className={`screenshot-stage${draggingCorner !== null ? " is-dragging" : ""}`}
              style={stageStyle}
            >
              <div className="screenshot-stage-media">
                {originalUrl ? (
                  <img
                    ref={sourceImgRef}
                    src={originalUrl}
                    alt="Uploaded phone screenshot for cropping to the embedded image"
                    className="screenshot-stage-img"
                    draggable={false}
                    onLoad={(event) => {
                      const img = event.currentTarget;
                      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                        setLoadedDims({
                          blob,
                          width: img.naturalWidth,
                          height: img.naturalHeight,
                        });
                      }
                    }}
                  />
                ) : (
                  <div className="screenshot-stage-placeholder" role="status">
                    Preview skipped for this large image — you can still adjust crop bounds and
                    scan.
                  </div>
                )}

                <svg
                  className="screenshot-stage-svg"
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <path d={maskPath} className="screenshot-svg-mask" fillRule="evenodd" />
                  <rect
                    x={leftPct}
                    y={topPct}
                    width={(rect.width * 100).toFixed(2)}
                    height={(rect.height * 100).toFixed(2)}
                    className="screenshot-svg-outline-shadow"
                    vectorEffect="non-scaling-stroke"
                  />
                  <rect
                    x={leftPct}
                    y={topPct}
                    width={(rect.width * 100).toFixed(2)}
                    height={(rect.height * 100).toFixed(2)}
                    className="screenshot-svg-outline"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              </div>

              {CROP_CORNER_HANDLES.map((meta) => {
                const pt = cornerPoint(rect, meta.id);
                const isDragging = draggingCorner === meta.id;
                const xPct = Math.round(pt.x * 100);
                const yPct = Math.round(pt.y * 100);
                return (
                  <button
                    key={meta.id}
                    type="button"
                    className={`screenshot-handle${isDragging ? " is-active" : ""}`}
                    data-corner={meta.id}
                    style={{
                      left: `${(pt.x * 100).toFixed(2)}%`,
                      top: `${(pt.y * 100).toFixed(2)}%`,
                    }}
                    aria-label={`${meta.label} (${xPct}%, ${yPct}%)`}
                    aria-describedby={instructionsId}
                    onPointerDown={(event) => handleCornerPointerDown(meta.id, event)}
                    onPointerMove={(event) => handleCornerPointerMove(meta.id, event)}
                    onPointerUp={handleCornerPointerUp}
                    onPointerCancel={handleCornerPointerUp}
                    onLostPointerCapture={() => setDraggingCorner(null)}
                    onKeyDown={(event) => handleCornerKeyDown(meta.id, event)}
                  >
                    <span className="screenshot-handle-dot" aria-hidden="true">
                      {meta.shortLabel}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <p id={instructionsId} className="screenshot-keyboard-hint">
            Drag any corner to adjust
            <span className="screenshot-keyboard-only">
              , or select one and press Arrow keys to nudge 1% (hold <kbd>Shift</kbd> for 5% steps)
            </span>
            .
          </p>

          {feedback ? (
            <p className="screenshot-feedback" role="status" aria-live="polite">
              <AlertIcon />
              <span>{feedback}</span>
            </p>
          ) : null}
        </div>

        <div className="screenshot-sidebar-col">
          <div className="screenshot-preview-card">
            <div className="screenshot-preview-head">
              <span className="screenshot-preview-title">Cropped image preview</span>
              {cropPx ? (
                <span className="screenshot-preview-dims">
                  {cropPx.width} × {cropPx.height} px
                </span>
              ) : null}
            </div>

            <div className="screenshot-preview-frame">
              <canvas
                ref={previewCanvasRef}
                className={`screenshot-preview-canvas${previewReady ? " is-ready" : ""}`}
                role="img"
                aria-label={
                  cropPx
                    ? `Cropped screenshot image preview (${cropPx.width} by ${cropPx.height} pixels)`
                    : "Cropped screenshot image preview"
                }
              />
              {!previewReady ? (
                <p className="screenshot-preview-status" role="status">
                  {originalUrl
                    ? "Preparing cropped preview…"
                    : "Preview skipped (full-resolution crop will run on scan)."}
                </p>
              ) : null}
            </div>

            <p className="screenshot-preview-caption">
              Only this cropped picture is checked by the on-device AI scan.
            </p>
          </div>

          <div className="screenshot-actions">
            <button
              type="button"
              className="button-primary screenshot-scan-btn"
              disabled={scanning}
              onClick={handleScanClick}
            >
              {scanning ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Scanning cropped image…
                </>
              ) : activePreset === "full" ? (
                "Scan full screenshot"
              ) : (
                "Scan cropped image"
              )}
            </button>
            {activePreset !== "full" ? (
              <button
                type="button"
                className="button screenshot-full-btn"
                disabled={scanning}
                onClick={onScanFullImage}
              >
                Scan full instead
              </button>
            ) : null}
          </div>
        </div>
      </div>

      <p className="screenshot-honest-caveat">
        Original file bytes stay untouched. Cropping only removes surrounding app UI or black bars
        before running the local visual AI model.
      </p>
    </section>
  );
}
