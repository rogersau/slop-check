import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  formatRgbHex,
  rgbToLuma,
  sampleRasterPixel,
  type PixelSample,
} from "../analysis/channelForensics";
import type { RasterBuffer } from "../analysis/pixelForensics";
import "./ForensicLoupe.css";

export type LoupeZoom = 2 | 4 | 8;

export type LoupePoint = {
  /** Normalized image coordinate in [0, 1]. */
  x: number;
  y: number;
};

export type ForensicLoupeProps = {
  /** Primary image URL displayed in the magnifier (e.g. Original or Image A). */
  imageUrl: string;
  /** Accessible label describing the primary image. */
  imageLabel: string;
  /** Optional second image URL for synchronized side-by-side magnification. */
  compareUrl?: string | null;
  /** Accessible label for the optional synchronized comparison image. */
  compareLabel?: string;
  /** Optional bounded raster buffer for instant exact RGB / #HEX sampling. */
  raster?: RasterBuffer | null;
  /** Optional natural source dimensions for displaying true (x, y) pixel coordinates. */
  naturalWidth?: number;
  naturalHeight?: number;
  /** Controlled normalized focus point in [0, 1]; omits to manage internal state. */
  point?: LoupePoint;
  onPointChange?: (next: LoupePoint) => void;
  /** Controlled zoom factor (`2`, `4`, or `8`); defaults to internal `4`. */
  zoom?: LoupeZoom;
  onZoomChange?: (next: LoupeZoom) => void;
  /** Controlled crosshair lock state (pauses external hover movement). */
  locked?: boolean;
  onLockedChange?: (locked: boolean) => void;
  /** Optional close button handler. */
  onClose?: () => void;
};

const ZOOM_LEVELS: readonly LoupeZoom[] = [2, 4, 8];
const LOUPE_CANVAS_PX = 192;

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

function drawMagnifiedPatch(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  point: LoupePoint,
  zoom: LoupeZoom,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const imgW = img.naturalWidth;
  const imgH = img.naturalHeight;
  const size = canvas.width;
  const half = size / 2;

  ctx.fillStyle = "#14110f";
  ctx.fillRect(0, 0, size, size);

  if (imgW <= 0 || imgH <= 0) return;

  const pxX = Math.min(imgW - 1, Math.max(0, Math.floor(point.x * imgW)));
  const pxY = Math.min(imgH - 1, Math.max(0, Math.floor(point.y * imgH)));
  const patchSpan = size / zoom;
  const srcLeft = pxX + 0.5 - patchSpan / 2;
  const srcTop = pxY + 0.5 - patchSpan / 2;
  const srcRight = srcLeft + patchSpan;
  const srcBottom = srcTop + patchSpan;

  const clipLeft = Math.max(0, srcLeft);
  const clipTop = Math.max(0, srcTop);
  const clipRight = Math.min(imgW, srcRight);
  const clipBottom = Math.min(imgH, srcBottom);

  if (clipRight > clipLeft && clipBottom > clipTop) {
    const dstX = (clipLeft - srcLeft) * zoom;
    const dstY = (clipTop - srcTop) * zoom;
    const dstW = (clipRight - clipLeft) * zoom;
    const dstH = (clipBottom - clipTop) * zoom;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      img,
      clipLeft,
      clipTop,
      clipRight - clipLeft,
      clipBottom - clipTop,
      dstX,
      dstY,
      dstW,
      dstH,
    );
  }

  // Dual-contrast crosshair and center-pixel box readable over both black and white pixels.
  const boxSize = Math.max(zoom, 6);
  const boxHalf = boxSize / 2;
  const bx = Math.round(half - boxHalf);
  const by = Math.round(half - boxHalf);

  ctx.save();
  ctx.lineWidth = 1;

  // Crosshair guide lines outside the center box
  ctx.strokeStyle = "rgba(20, 17, 15, 0.72)";
  ctx.beginPath();
  ctx.moveTo(half + 0.5, 4);
  ctx.lineTo(half + 0.5, by - 3);
  ctx.moveTo(half + 0.5, by + boxSize + 3);
  ctx.lineTo(half + 0.5, size - 4);
  ctx.moveTo(4, half + 0.5);
  ctx.lineTo(bx - 3, half + 0.5);
  ctx.moveTo(bx + boxSize + 3, half + 0.5);
  ctx.lineTo(size - 4, half + 0.5);
  ctx.stroke();

  ctx.strokeStyle = "rgba(255, 249, 235, 0.72)";
  ctx.beginPath();
  ctx.moveTo(half - 0.5, 4);
  ctx.lineTo(half - 0.5, by - 3);
  ctx.moveTo(half - 0.5, by + boxSize + 3);
  ctx.lineTo(half - 0.5, size - 4);
  ctx.moveTo(4, half - 0.5);
  ctx.lineTo(bx - 3, half - 0.5);
  ctx.moveTo(bx + boxSize + 3, half - 0.5);
  ctx.lineTo(size - 4, half - 0.5);
  ctx.stroke();

  // Center pixel reticle
  ctx.strokeStyle = "#14110f";
  ctx.strokeRect(bx - 1.5, by - 1.5, boxSize + 3, boxSize + 3);
  ctx.strokeStyle = "#fff9eb";
  ctx.strokeRect(bx - 0.5, by - 0.5, boxSize + 1, boxSize + 1);
  ctx.restore();
}

function sampleFromImageElement(
  img: HTMLImageElement,
  point: LoupePoint,
  scratch: HTMLCanvasElement,
): PixelSample | null {
  const imgW = img.naturalWidth;
  const imgH = img.naturalHeight;
  if (imgW <= 0 || imgH <= 0) return null;

  const px = Math.min(imgW - 1, Math.max(0, Math.floor(point.x * imgW)));
  const py = Math.min(imgH - 1, Math.max(0, Math.floor(point.y * imgH)));
  const ctx = scratch.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;

  try {
    ctx.clearRect(0, 0, 1, 1);
    ctx.drawImage(img, px, py, 1, 1, 0, 0, 1, 1);
    const data = ctx.getImageData(0, 0, 1, 1).data;
    const r = data[0] ?? 0;
    const g = data[1] ?? 0;
    const b = data[2] ?? 0;
    const a = data[3] ?? 255;
    return {
      x: px,
      y: py,
      r,
      g,
      b,
      a,
      luma: rgbToLuma(r, g, b),
      hex: formatRgbHex(r, g, b),
    };
  } catch {
    return null;
  }
}

export function ForensicLoupe({
  imageUrl,
  imageLabel,
  compareUrl = null,
  compareLabel = "Active view",
  raster = null,
  naturalWidth,
  naturalHeight,
  point: controlledPoint,
  onPointChange,
  zoom: controlledZoom,
  onZoomChange,
  locked: controlledLocked,
  onLockedChange,
  onClose,
}: ForensicLoupeProps) {
  const headingId = useId();
  const [internalPoint, setInternalPoint] = useState<LoupePoint>({ x: 0.5, y: 0.5 });
  const [internalZoom, setInternalZoom] = useState<LoupeZoom>(4);
  const [internalLocked, setInternalLocked] = useState<boolean>(false);
  const [primaryLoaded, setPrimaryLoaded] = useState<{ url: string; seq: number } | null>(null);
  const [compareLoaded, setCompareLoaded] = useState<{ url: string; seq: number } | null>(null);
  const [primaryDims, setPrimaryDims] = useState<{ w: number; h: number } | null>(null);
  const [fallbackSample, setFallbackSample] = useState<PixelSample | null>(null);
  const [panning, setPanning] = useState<boolean>(false);

  const point = controlledPoint ?? internalPoint;
  const zoom = controlledZoom ?? internalZoom;
  const locked = controlledLocked ?? internalLocked;

  const primaryCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const compareCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const primaryImgRef = useRef<HTMLImageElement | null>(null);
  const compareImgRef = useRef<HTMLImageElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const panOriginRef = useRef<{
    clientX: number;
    clientY: number;
    point: LoupePoint;
  } | null>(null);

  const setPoint = useCallback(
    (next: LoupePoint) => {
      const clamped: LoupePoint = { x: clamp01(next.x), y: clamp01(next.y) };
      if (controlledPoint === undefined) {
        setInternalPoint(clamped);
      }
      onPointChange?.(clamped);
    },
    [controlledPoint, onPointChange],
  );

  const setZoom = useCallback(
    (next: LoupeZoom) => {
      if (controlledZoom === undefined) {
        setInternalZoom(next);
      }
      onZoomChange?.(next);
    },
    [controlledZoom, onZoomChange],
  );

  const setLocked = useCallback(
    (next: boolean) => {
      if (controlledLocked === undefined) {
        setInternalLocked(next);
      }
      onLockedChange?.(next);
    },
    [controlledLocked, onLockedChange],
  );

  // Load primary image
  useEffect(() => {
    let active = true;
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (!active) return;
      primaryImgRef.current = img;
      setPrimaryDims({ w: img.naturalWidth, h: img.naturalHeight });
      setPrimaryLoaded((prev) => ({ url: imageUrl, seq: (prev?.seq ?? 0) + 1 }));
    };
    img.onerror = () => {
      if (!active) return;
      primaryImgRef.current = null;
      setPrimaryLoaded(null);
    };
    img.src = imageUrl;

    return () => {
      active = false;
      img.onload = null;
      img.onerror = null;
    };
  }, [imageUrl]);

  // Load optional synchronized comparison image
  useEffect(() => {
    if (!compareUrl) {
      compareImgRef.current = null;
      return;
    }
    let active = true;
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (!active) return;
      compareImgRef.current = img;
      setCompareLoaded((prev) => ({ url: compareUrl, seq: (prev?.seq ?? 0) + 1 }));
    };
    img.onerror = () => {
      if (!active) return;
      compareImgRef.current = null;
      setCompareLoaded(null);
    };
    img.src = compareUrl;

    return () => {
      active = false;
      img.onload = null;
      img.onerror = null;
    };
  }, [compareUrl]);

  const refWidth = naturalWidth ?? primaryDims?.w ?? raster?.width ?? 1;
  const refHeight = naturalHeight ?? primaryDims?.h ?? raster?.height ?? 1;

  // Instant exact RGB/#HEX sample from raster when provided
  const rasterSample = useMemo(() => {
    if (!raster) return null;
    return sampleRasterPixel(
      raster,
      Math.floor(point.x * raster.width),
      Math.floor(point.y * raster.height),
    );
  }, [raster, point.x, point.y]);

  // Redraw magnified canvases and update fallback pixel sample when needed
  useEffect(() => {
    const primaryImg = primaryImgRef.current;
    const primaryCanvas = primaryCanvasRef.current;
    if (primaryImg && primaryCanvas && primaryLoaded?.url === imageUrl) {
      drawMagnifiedPatch(primaryCanvas, primaryImg, point, zoom);
      if (!raster) {
        if (!scratchCanvasRef.current && typeof document !== "undefined") {
          const c = document.createElement("canvas");
          c.width = 1;
          c.height = 1;
          scratchCanvasRef.current = c;
        }
        if (scratchCanvasRef.current) {
          setFallbackSample(sampleFromImageElement(primaryImg, point, scratchCanvasRef.current));
        }
      }
    }

    const compareImg = compareImgRef.current;
    const compareCanvas = compareCanvasRef.current;
    if (compareUrl && compareImg && compareCanvas && compareLoaded?.url === compareUrl) {
      drawMagnifiedPatch(compareCanvas, compareImg, point, zoom);
    }
  }, [imageUrl, compareUrl, primaryLoaded, compareLoaded, point, zoom, raster]);

  const sample = rasterSample ?? fallbackSample;
  const displayX = Math.min(Math.max(0, refWidth - 1), Math.max(0, Math.floor(point.x * refWidth)));
  const displayY = Math.min(
    Math.max(0, refHeight - 1),
    Math.max(0, Math.floor(point.y * refHeight)),
  );

  const handleCanvasPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLCanvasElement>) => {
      event.currentTarget.setPointerCapture(event.pointerId);
      setPanning(true);
      panOriginRef.current = {
        clientX: event.clientX,
        clientY: event.clientY,
        point,
      };
    },
    [point],
  );

  const handleCanvasPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLCanvasElement>) => {
      const origin = panOriginRef.current;
      if (!origin) return;
      const rect = event.currentTarget.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const patchSpan = LOUPE_CANVAS_PX / zoom;
      const imgW = Math.max(1, primaryDims?.w ?? refWidth);
      const imgH = Math.max(1, primaryDims?.h ?? refHeight);
      const dxNorm = -((event.clientX - origin.clientX) / rect.width) * (patchSpan / imgW);
      const dyNorm = -((event.clientY - origin.clientY) / rect.height) * (patchSpan / imgH);

      setPoint({
        x: origin.point.x + dxNorm,
        y: origin.point.y + dyNorm,
      });
    },
    [zoom, primaryDims, refWidth, refHeight, setPoint],
  );

  const handleCanvasPointerUp = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    panOriginRef.current = null;
    setPanning(false);
  }, []);

  const handleViewportKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      const mult = event.shiftKey ? 10 : 1;
      const stepX = mult / Math.max(1, refWidth);
      const stepY = mult / Math.max(1, refHeight);

      switch (event.key) {
        case "ArrowLeft":
          event.preventDefault();
          setPoint({ x: point.x - stepX, y: point.y });
          break;
        case "ArrowRight":
          event.preventDefault();
          setPoint({ x: point.x + stepX, y: point.y });
          break;
        case "ArrowUp":
          event.preventDefault();
          setPoint({ x: point.x, y: point.y - stepY });
          break;
        case "ArrowDown":
          event.preventDefault();
          setPoint({ x: point.x, y: point.y + stepY });
          break;
        case "Home":
          event.preventDefault();
          setPoint({ x: 0.5, y: 0.5 });
          break;
        case "+":
        case "=": {
          event.preventDefault();
          const idx = ZOOM_LEVELS.indexOf(zoom);
          const next = ZOOM_LEVELS[Math.min(ZOOM_LEVELS.length - 1, idx + 1)];
          if (next) setZoom(next);
          break;
        }
        case "-": {
          event.preventDefault();
          const idx = ZOOM_LEVELS.indexOf(zoom);
          const next = ZOOM_LEVELS[Math.max(0, idx - 1)];
          if (next) setZoom(next);
          break;
        }
        case " ":
        case "l":
        case "L":
          event.preventDefault();
          setLocked(!locked);
          break;
      }
    },
    [locked, point.x, point.y, refHeight, refWidth, setLocked, setPoint, setZoom, zoom],
  );

  const hasDual = Boolean(compareUrl);

  return (
    <section className="forensic-loupe" aria-labelledby={headingId}>
      <div className="forensic-loupe-head">
        <div className="forensic-loupe-title-wrap">
          <h5 id={headingId} className="forensic-loupe-title">
            Pixel Loupe
          </h5>
          <span className="forensic-loupe-subtitle">
            {hasDual ? `Synced ${zoom}× zoom` : `${zoom}× zoom`}
          </span>
        </div>

        <div className="forensic-loupe-actions">
          <div className="forensic-loupe-zoom" role="group" aria-label="Loupe magnification">
            {ZOOM_LEVELS.map((level) => (
              <button
                key={level}
                type="button"
                className="forensic-loupe-btn"
                aria-pressed={zoom === level}
                onClick={() => setZoom(level)}
              >
                {level}×
              </button>
            ))}
          </div>

          <button
            type="button"
            className="forensic-loupe-btn"
            aria-pressed={locked}
            onClick={() => setLocked(!locked)}
            title={locked ? "Unlock cursor hover tracking" : "Lock inspected pixel coordinates"}
          >
            {locked ? "Locked" : "Lock"}
          </button>

          {onClose ? (
            <button
              type="button"
              className="forensic-loupe-btn"
              onClick={onClose}
              aria-label="Close pixel loupe"
            >
              Hide
            </button>
          ) : null}
        </div>
      </div>

      <div
        className={`forensic-loupe-viewport${hasDual ? " forensic-loupe-dual" : ""}${panning ? " is-panning" : ""}`}
        tabIndex={0}
        role="group"
        aria-label={`Magnified pixel inspector at X ${displayX}, Y ${displayY}, ${zoom}x zoom. Use arrow keys to nudge, plus or minus to zoom, L to lock.`}
        onKeyDown={handleViewportKeyDown}
      >
        <figure className="forensic-loupe-pane">
          <canvas
            ref={primaryCanvasRef}
            width={LOUPE_CANVAS_PX}
            height={LOUPE_CANVAS_PX}
            className="forensic-loupe-canvas"
            aria-label={`${imageLabel} magnified ${zoom} times`}
            onPointerDown={handleCanvasPointerDown}
            onPointerMove={handleCanvasPointerMove}
            onPointerUp={handleCanvasPointerUp}
            onPointerCancel={handleCanvasPointerUp}
          />
          <figcaption className="forensic-loupe-pane-label">{imageLabel}</figcaption>
        </figure>

        {hasDual ? (
          <figure className="forensic-loupe-pane">
            <canvas
              ref={compareCanvasRef}
              width={LOUPE_CANVAS_PX}
              height={LOUPE_CANVAS_PX}
              className="forensic-loupe-canvas"
              aria-label={`${compareLabel} magnified ${zoom} times`}
              onPointerDown={handleCanvasPointerDown}
              onPointerMove={handleCanvasPointerMove}
              onPointerUp={handleCanvasPointerUp}
              onPointerCancel={handleCanvasPointerUp}
            />
            <figcaption className="forensic-loupe-pane-label">{compareLabel}</figcaption>
          </figure>
        ) : null}
      </div>

      <div className="forensic-loupe-readout" aria-live="polite">
        <span className="forensic-loupe-chip">
          <span className="forensic-loupe-chip-key">Pos</span>
          <code>
            ({displayX}, {displayY})
          </code>
        </span>

        {sample ? (
          <>
            <span className="forensic-loupe-chip">
              <span
                className="forensic-loupe-swatch"
                style={{ backgroundColor: sample.hex }}
                aria-hidden="true"
              />
              <code>{sample.hex}</code>
            </span>
            <span className="forensic-loupe-chip">
              <span className="forensic-loupe-chip-key">RGB</span>
              <code>
                {sample.r}, {sample.g}, {sample.b}
              </code>
            </span>
            <span className="forensic-loupe-chip">
              <span className="forensic-loupe-chip-key">Y</span>
              <code>{sample.luma}</code>
            </span>
          </>
        ) : null}
      </div>

      <p className="forensic-loupe-hint">
        <strong>What to look for:</strong> Zoom into edges, text, and skin at 2×–8× to inspect
        colour halos, repeating blocks, or abrupt sharpness shifts.{" "}
        <span className="forensic-loupe-kbd-hint">
          Hover image, drag inside loupe, or use arrow keys (+ Shift for 10 px).
        </span>
      </p>
    </section>
  );
}
