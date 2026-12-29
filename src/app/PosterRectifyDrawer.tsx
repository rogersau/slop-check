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
  computeHomography,
  FULL_FRAME_QUAD,
  rectifyPosterRegion,
  validatePosterQuad,
  type Point2D,
  type PosterQuad,
} from "../analysis/perspectiveRectify";
import type { RasterBuffer } from "../analysis/pixelForensics";
import { AlertIcon, InfoIcon } from "./icons";
import "./PosterRectifyDrawer.css";

export type PosterRectifyDrawerProps = {
  originalUrl: string | null;
  blob: Blob;
  initialQuad?: PosterQuad | null;
  initialArtworkQuad?: PosterQuad | null;
  artworkTrimFraction?: number;
  quadDetected?: boolean;
  recaptureLikelihood?: "none" | "possible-print-or-screen" | "likely-print-recapture";
  halftoneDetected?: boolean;
  scanning?: boolean;
  onScanRectified: (rectified: RasterBuffer, options: { descreen: boolean }) => void;
  onClose: () => void;
};

export type QuadCornerIndex = 0 | 1 | 2 | 3;
export type DrawerPresetId = "auto" | "outer" | "center" | "full" | "custom";

export type QuadUpdateResult =
  | {
      accepted: true;
      quad: PosterQuad;
      feedback: null;
    }
  | {
      accepted: false;
      quad: PosterQuad;
      feedback: string;
    };

export type CornerHandleMeta = {
  index: QuadCornerIndex;
  id: "tl" | "tr" | "br" | "bl";
  shortLabel: "TL" | "TR" | "BR" | "BL";
  label: string;
};

/** Clean 12% inset rectangle framing the poster artwork interior instead of outer borders. */
// eslint-disable-next-line react/only-export-components -- shared preset constant paired with PosterRectifyDrawer
export const CENTER_ARTWORK_QUAD: PosterQuad = [
  { x: 0.12, y: 0.12 },
  { x: 0.88, y: 0.12 },
  { x: 0.88, y: 0.88 },
  { x: 0.12, y: 0.88 },
];

export const QUAD_NUDGE_STEP = 0.01;
export const QUAD_NUDGE_SHIFT_STEP = 0.05;
export const MIN_DRAWER_QUAD_AREA = 0.005;

// eslint-disable-next-line react/only-export-components -- shared handle metadata paired with PosterRectifyDrawer
export const CORNER_HANDLES: readonly [
  CornerHandleMeta,
  CornerHandleMeta,
  CornerHandleMeta,
  CornerHandleMeta,
] = [
  { index: 0, id: "tl", shortLabel: "TL", label: "Top-left corner" },
  { index: 1, id: "tr", shortLabel: "TR", label: "Top-right corner" },
  { index: 2, id: "br", shortLabel: "BR", label: "Bottom-right corner" },
  { index: 3, id: "bl", shortLabel: "BL", label: "Bottom-left corner" },
];

const MAX_SOURCE_DECODE_EDGE = 2048;
const PREVIEW_MAX_DIMENSION = 768;
const SCAN_MAX_DIMENSION = 1280;
const PREVIEW_DEBOUNCE_DRAG_MS = 110;
const PREVIEW_DEBOUNCE_IDLE_MS = 25;

type DrawerSessionState = {
  sourceBlob: Blob;
  quad: PosterQuad;
  activePreset: DrawerPresetId;
  userEditedQuad: boolean;
  descreen: boolean;
  userEditedDescreen: boolean;
  quadFeedback: string | null;
};

type DecodeState = {
  blob: Blob;
  status: "decoding" | "ready" | "error";
  raster: RasterBuffer | null;
  naturalWidth: number;
  naturalHeight: number;
  error: string | null;
};

function roundCoord(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

// eslint-disable-next-line react/only-export-components -- pure geometry helper paired with PosterRectifyDrawer
export function clampNormalizedPoint(point: Point2D): Point2D {
  const safeX = Number.isFinite(point.x) ? Math.min(1, Math.max(0, point.x)) : 0;
  const safeY = Number.isFinite(point.y) ? Math.min(1, Math.max(0, point.y)) : 0;
  return { x: roundCoord(safeX), y: roundCoord(safeY) };
}

function clampNormalizedQuad(quad: PosterQuad): PosterQuad {
  const [p0, p1, p2, p3] = quad;
  return [
    clampNormalizedPoint(p0),
    clampNormalizedPoint(p1),
    clampNormalizedPoint(p2),
    clampNormalizedPoint(p3),
  ];
}

// eslint-disable-next-line react/only-export-components -- pure validation helper paired with PosterRectifyDrawer
export function validateDrawerQuad(
  quad: PosterQuad,
): { valid: true; area: number } | { valid: false; reason: string } {
  const check = validatePosterQuad(quad);
  if (!check.valid) {
    if (
      check.reason.includes("non-convex") ||
      check.reason.includes("self-intersecting") ||
      check.reason.includes("collinear") ||
      check.reason.includes("angle")
    ) {
      return {
        valid: false,
        reason:
          "Corners can’t cross or fold inward — keep the 4 handles forming an open outline around the artwork.",
      };
    }
    return {
      valid: false,
      reason: "Corners are too close together — drag them farther apart to frame the artwork.",
    };
  }

  if (check.orientation !== "cw") {
    return {
      valid: false,
      reason:
        "Corners crossed over — keep Top-left, Top-right, Bottom-right, and Bottom-left in clockwise order.",
    };
  }

  if (check.area < MIN_DRAWER_QUAD_AREA) {
    return {
      valid: false,
      reason: "Selected area is too small — spread the corners wider across the artwork.",
    };
  }

  if (!computeHomography(quad, 100, 100)) {
    return {
      valid: false,
      reason: "Perspective angle is too extreme to flatten cleanly — adjust the corners slightly.",
    };
  }

  return { valid: true, area: check.area };
}

// eslint-disable-next-line react/only-export-components -- pure quad-update helper paired with PosterRectifyDrawer
export function moveQuadCorner(
  quad: PosterQuad,
  cornerIndex: QuadCornerIndex,
  nextPoint: Point2D,
): QuadUpdateResult {
  const clamped = clampNormalizedPoint(nextPoint);
  const candidate: PosterQuad = [
    cornerIndex === 0 ? clamped : quad[0],
    cornerIndex === 1 ? clamped : quad[1],
    cornerIndex === 2 ? clamped : quad[2],
    cornerIndex === 3 ? clamped : quad[3],
  ];

  const check = validateDrawerQuad(candidate);
  if (!check.valid) {
    return {
      accepted: false,
      quad,
      feedback: check.reason,
    };
  }

  return {
    accepted: true,
    quad: candidate,
    feedback: null,
  };
}

// eslint-disable-next-line react/only-export-components -- pure keyboard-nudge helper paired with PosterRectifyDrawer
export function nudgeQuadCorner(
  quad: PosterQuad,
  cornerIndex: QuadCornerIndex,
  key: string,
  shiftKey = false,
): QuadUpdateResult | null {
  const step = shiftKey ? QUAD_NUDGE_SHIFT_STEP : QUAD_NUDGE_STEP;
  let dx = 0;
  let dy = 0;

  if (key === "ArrowLeft") dx = -step;
  else if (key === "ArrowRight") dx = step;
  else if (key === "ArrowUp") dy = -step;
  else if (key === "ArrowDown") dy = step;
  else return null;

  const current = quad[cornerIndex];
  return moveQuadCorner(quad, cornerIndex, {
    x: current.x + dx,
    y: current.y + dy,
  });
}

// eslint-disable-next-line react/only-export-components -- pure preset helper paired with PosterRectifyDrawer
export function resolveInitialDrawerQuad(
  initialQuad?: PosterQuad | null,
  quadDetected?: boolean,
  initialArtworkQuad?: PosterQuad | null,
): {
  quad: PosterQuad;
  outerQuad: PosterQuad | null;
  activePreset: Exclude<DrawerPresetId, "custom">;
  canAutoDetect: boolean;
  hasOuterPreset: boolean;
} {
  if (quadDetected) {
    const outerClamped = initialQuad ? clampNormalizedQuad(initialQuad) : null;
    const outerValid = outerClamped !== null && validateDrawerQuad(outerClamped).valid;
    const innerClamped = initialArtworkQuad ? clampNormalizedQuad(initialArtworkQuad) : null;
    const innerValid = innerClamped !== null && validateDrawerQuad(innerClamped).valid;

    if (innerValid && outerValid) {
      return {
        quad: innerClamped,
        outerQuad: outerClamped,
        activePreset: "auto",
        canAutoDetect: true,
        hasOuterPreset: true,
      };
    }
    if (innerValid) {
      return {
        quad: innerClamped,
        outerQuad: null,
        activePreset: "auto",
        canAutoDetect: true,
        hasOuterPreset: false,
      };
    }
    if (outerValid) {
      return {
        quad: outerClamped,
        outerQuad: null,
        activePreset: "auto",
        canAutoDetect: true,
        hasOuterPreset: false,
      };
    }
  }
  return {
    quad: CENTER_ARTWORK_QUAD,
    outerQuad: null,
    activePreset: "center",
    canAutoDetect: false,
    hasOuterPreset: false,
  };
}

// eslint-disable-next-line react/only-export-components -- pure default helper paired with PosterRectifyDrawer
export function defaultDescreenChecked(
  halftoneDetected?: boolean,
  recaptureLikelihood?: PosterRectifyDrawerProps["recaptureLikelihood"],
): boolean {
  return Boolean(halftoneDetected || recaptureLikelihood === "likely-print-recapture");
}

function drawSourceToRaster(
  source: CanvasImageSource,
  width: number,
  height: number,
): RasterBuffer {
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("2D canvas context is unavailable in this browser.");
    }
    try {
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(source, 0, 0, width, height);
      const imageData = ctx.getImageData(0, 0, width, height);
      return { width, height, data: new Uint8ClampedArray(imageData.data) };
    } finally {
      canvas.width = 0;
      canvas.height = 0;
    }
  }

  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("2D canvas context is unavailable in this browser.");
    }
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(source, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    return { width, height, data: new Uint8ClampedArray(imageData.data) };
  }

  throw new Error("Canvas image decoding is unavailable in this environment.");
}

async function decodeBlobToRaster(
  blob: Blob,
  maxLongEdge: number,
  signal: AbortSignal,
): Promise<{ raster: RasterBuffer; naturalWidth: number; naturalHeight: number }> {
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob);
    try {
      if (signal.aborted) {
        throw new Error("Aborted");
      }
      const naturalWidth = bitmap.width;
      const naturalHeight = bitmap.height;
      const scale = Math.min(1, maxLongEdge / Math.max(1, naturalWidth, naturalHeight));
      const width = Math.max(2, Math.round(naturalWidth * scale));
      const height = Math.max(2, Math.round(naturalHeight * scale));
      const raster = drawSourceToRaster(bitmap, width, height);
      return { raster, naturalWidth, naturalHeight };
    } finally {
      bitmap.close();
    }
  }

  if (typeof Image === "undefined" || typeof URL === "undefined") {
    throw new Error("Image decoding is unavailable in this environment.");
  }

  const objectUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image for straightening."));
      el.src = objectUrl;
    });
    if (signal.aborted) {
      throw new Error("Aborted");
    }
    const naturalWidth = img.naturalWidth || img.width;
    const naturalHeight = img.naturalHeight || img.height;
    const scale = Math.min(1, maxLongEdge / Math.max(1, naturalWidth, naturalHeight));
    const width = Math.max(2, Math.round(naturalWidth * scale));
    const height = Math.max(2, Math.round(naturalHeight * scale));
    const raster = drawSourceToRaster(img, width, height);
    return { raster, naturalWidth, naturalHeight };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

function renderRasterToCanvas(canvas: HTMLCanvasElement, raster: RasterBuffer): void {
  canvas.width = raster.width;
  canvas.height = raster.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const imageData = ctx.createImageData(raster.width, raster.height);
  imageData.data.set(raster.data);
  ctx.putImageData(imageData, 0, 0);
}

export function PosterRectifyDrawer({
  originalUrl,
  blob,
  initialQuad = null,
  initialArtworkQuad = null,
  artworkTrimFraction = 0,
  quadDetected = false,
  recaptureLikelihood = "none",
  halftoneDetected = false,
  scanning = false,
  onScanRectified,
  onClose,
}: PosterRectifyDrawerProps) {
  const headingId = useId();
  const instructionsId = useId();
  const descreenId = useId();
  const descreenHelpId = useId();

  const initialPreset = useMemo(
    () => resolveInitialDrawerQuad(initialQuad, quadDetected, initialArtworkQuad),
    [initialArtworkQuad, initialQuad, quadDetected],
  );
  const initialDescreen = defaultDescreenChecked(halftoneDetected, recaptureLikelihood);

  const [session, setSession] = useState<DrawerSessionState>(() => ({
    sourceBlob: blob,
    quad: initialPreset.quad,
    activePreset: initialPreset.activePreset,
    userEditedQuad: false,
    descreen: initialDescreen,
    userEditedDescreen: false,
    quadFeedback: null,
  }));

  const isSameBlob = session.sourceBlob === blob;
  const quad = isSameBlob && session.userEditedQuad ? session.quad : initialPreset.quad;
  const activePreset: DrawerPresetId =
    isSameBlob && session.userEditedQuad ? session.activePreset : initialPreset.activePreset;
  const descreen = isSameBlob && session.userEditedDescreen ? session.descreen : initialDescreen;
  const quadFeedback = isSameBlob ? session.quadFeedback : null;

  const [draggingCorner, setDraggingCorner] = useState<QuadCornerIndex | null>(null);
  const [imageDimsState, setImageDimsState] = useState<{
    blob: Blob;
    width: number;
    height: number;
  } | null>(null);
  const [decodeState, setDecodeState] = useState<DecodeState>(() => ({
    blob,
    status: "decoding",
    raster: null,
    naturalWidth: 0,
    naturalHeight: 0,
    error: null,
  }));
  const [previewState, setPreviewState] = useState<{
    blob: Blob;
    size: { width: number; height: number } | null;
    error: string | null;
  }>(() => ({
    blob,
    size: null,
    error: null,
  }));
  const [scanErrorState, setScanErrorState] = useState<{
    blob: Blob;
    message: string;
  } | null>(null);

  const imageDims =
    imageDimsState && imageDimsState.blob === blob
      ? { width: imageDimsState.width, height: imageDimsState.height }
      : null;
  const previewSize = previewState.blob === blob ? previewState.size : null;
  const previewError = previewState.blob === blob ? previewState.error : null;
  const scanError = scanErrorState && scanErrorState.blob === blob ? scanErrorState.message : null;

  const stageRef = useRef<HTMLDivElement | null>(null);
  const stageFallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const quadRef = useRef<PosterQuad>(quad);
  const grabOffsetRef = useRef<Point2D>({ x: 0, y: 0 });
  const hasRenderedPreviewRef = useRef(false);

  useEffect(() => {
    quadRef.current = quad;
  }, [quad]);

  // Decode immutable blob copy locally for fast preview + bicubic scan rectification.
  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    void decodeBlobToRaster(blob, MAX_SOURCE_DECODE_EDGE, controller.signal)
      .then(({ raster, naturalWidth, naturalHeight }) => {
        if (!active || controller.signal.aborted) return;
        setDecodeState({
          blob,
          status: "ready",
          raster,
          naturalWidth,
          naturalHeight,
          error: null,
        });
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        setDecodeState({
          blob,
          status: "error",
          raster: null,
          naturalWidth: 0,
          naturalHeight: 0,
          error:
            error instanceof Error && error.message
              ? error.message
              : "This image could not be decoded for poster straightening.",
        });
      });

    return () => {
      active = false;
      controller.abort();
      hasRenderedPreviewRef.current = false;
    };
  }, [blob]);

  const activeDecode = decodeState.blob === blob ? decodeState : null;
  const decodedRaster = activeDecode?.status === "ready" ? activeDecode.raster : null;
  const decodeError = activeDecode?.status === "error" ? activeDecode.error : null;

  // When originalUrl is unavailable (e.g. skipped >16MP preview), draw the bounded decoded raster on the stage.
  useEffect(() => {
    if (originalUrl || !decodedRaster || !stageFallbackCanvasRef.current) return;
    renderRasterToCanvas(stageFallbackCanvasRef.current, decodedRaster);
  }, [originalUrl, decodedRaster]);

  // Debounced live flattened preview thumbnail (maxDimension: 768, bilinear for responsive interaction).
  useEffect(() => {
    if (!decodedRaster) return;

    const delayMs = !hasRenderedPreviewRef.current
      ? 0
      : draggingCorner !== null
        ? PREVIEW_DEBOUNCE_DRAG_MS
        : PREVIEW_DEBOUNCE_IDLE_MS;

    const timer = window.setTimeout(() => {
      const canvas = previewCanvasRef.current;
      if (!canvas) return;
      try {
        const rectified = rectifyPosterRegion(decodedRaster, quad, {
          maxDimension: PREVIEW_MAX_DIMENSION,
          coordinateMode: "normalized",
          interpolation: "bilinear",
        });
        renderRasterToCanvas(canvas, rectified);
        hasRenderedPreviewRef.current = true;
        setPreviewState({
          blob,
          size: { width: rectified.width, height: rectified.height },
          error: null,
        });
      } catch (error: unknown) {
        setPreviewState((prev) => ({
          blob,
          size: prev.blob === blob ? prev.size : null,
          error:
            error instanceof Error && error.message
              ? error.message
              : "Adjust the corners slightly to update the preview.",
        }));
      }
    }, delayMs);

    return () => {
      window.clearTimeout(timer);
    };
  }, [blob, decodedRaster, quad, draggingCorner]);

  const applyQuadResult = useCallback(
    (result: QuadUpdateResult, preset: DrawerPresetId = "custom") => {
      setScanErrorState(null);
      setSession((prev) => {
        const same = prev.sourceBlob === blob;
        const baseQuad = same && prev.userEditedQuad ? prev.quad : initialPreset.quad;
        const basePreset =
          same && prev.userEditedQuad ? prev.activePreset : initialPreset.activePreset;
        const baseDescreen = same && prev.userEditedDescreen ? prev.descreen : initialDescreen;
        return {
          sourceBlob: blob,
          quad: result.accepted ? result.quad : baseQuad,
          activePreset: result.accepted ? preset : basePreset,
          userEditedQuad: result.accepted ? true : same ? prev.userEditedQuad : false,
          descreen: baseDescreen,
          userEditedDescreen: same ? prev.userEditedDescreen : false,
          quadFeedback: result.feedback,
        };
      });
    },
    [blob, initialDescreen, initialPreset.activePreset, initialPreset.quad],
  );

  const selectPreset = useCallback(
    (preset: Exclude<DrawerPresetId, "custom">) => {
      const nextQuad =
        preset === "auto"
          ? initialPreset.quad
          : preset === "outer"
            ? (initialPreset.outerQuad ?? initialPreset.quad)
            : preset === "center"
              ? CENTER_ARTWORK_QUAD
              : FULL_FRAME_QUAD;
      setScanErrorState(null);
      setSession((prev) => {
        const same = prev.sourceBlob === blob;
        return {
          sourceBlob: blob,
          quad: nextQuad,
          activePreset: preset,
          userEditedQuad: true,
          descreen: same && prev.userEditedDescreen ? prev.descreen : initialDescreen,
          userEditedDescreen: same ? prev.userEditedDescreen : false,
          quadFeedback: null,
        };
      });
    },
    [blob, initialDescreen, initialPreset.outerQuad, initialPreset.quad],
  );

  const pointerToNormalized = useCallback((clientX: number, clientY: number): Point2D | null => {
    const stage = stageRef.current;
    if (!stage) return null;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: (clientX - rect.left) / rect.width,
      y: (clientY - rect.top) / rect.height,
    };
  }, []);

  const handleCornerPointerDown = useCallback(
    (cornerIndex: QuadCornerIndex, event: ReactPointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      event.currentTarget.focus({ preventScroll: true });

      quadRef.current = quad;
      const pt = pointerToNormalized(event.clientX, event.clientY);
      const currentCorner = quad[cornerIndex];
      grabOffsetRef.current = pt
        ? { x: currentCorner.x - pt.x, y: currentCorner.y - pt.y }
        : { x: 0, y: 0 };
      setDraggingCorner(cornerIndex);
    },
    [pointerToNormalized, quad],
  );

  const handleCornerPointerMove = useCallback(
    (cornerIndex: QuadCornerIndex, event: ReactPointerEvent<HTMLButtonElement>) => {
      if (draggingCorner !== cornerIndex) return;
      const pt = pointerToNormalized(event.clientX, event.clientY);
      if (!pt) return;
      const target: Point2D = {
        x: pt.x + grabOffsetRef.current.x,
        y: pt.y + grabOffsetRef.current.y,
      };
      const result = moveQuadCorner(quadRef.current, cornerIndex, target);
      if (result.accepted) {
        quadRef.current = result.quad;
      }
      applyQuadResult(result, "custom");
    },
    [applyQuadResult, draggingCorner, pointerToNormalized],
  );

  const handleCornerPointerUp = useCallback((event: ReactPointerEvent<HTMLButtonElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDraggingCorner(null);
  }, []);

  const handleCornerKeyDown = useCallback(
    (cornerIndex: QuadCornerIndex, event: ReactKeyboardEvent<HTMLButtonElement>) => {
      const result = nudgeQuadCorner(quad, cornerIndex, event.key, event.shiftKey);
      if (!result) return;
      event.preventDefault();
      if (result.accepted) {
        quadRef.current = result.quad;
      }
      applyQuadResult(result, "custom");
    },
    [applyQuadResult, quad],
  );

  const handleDescreenChange = useCallback(
    (checked: boolean) => {
      setSession((prev) => {
        const same = prev.sourceBlob === blob;
        return {
          sourceBlob: blob,
          quad: same && prev.userEditedQuad ? prev.quad : initialPreset.quad,
          activePreset:
            same && prev.userEditedQuad ? prev.activePreset : initialPreset.activePreset,
          userEditedQuad: same ? prev.userEditedQuad : false,
          descreen: checked,
          userEditedDescreen: true,
          quadFeedback: same ? prev.quadFeedback : null,
        };
      });
    },
    [blob, initialPreset.activePreset, initialPreset.quad],
  );

  const handleScanClick = useCallback(() => {
    if (scanning || !decodedRaster) return;
    const validation = validateDrawerQuad(quad);
    if (!validation.valid) {
      applyQuadResult({ accepted: false, quad, feedback: validation.reason });
      return;
    }

    try {
      setScanErrorState(null);
      const rectified = rectifyPosterRegion(decodedRaster, quad, {
        maxDimension: SCAN_MAX_DIMENSION,
        coordinateMode: "normalized",
        interpolation: "bicubic",
      });
      onScanRectified(
        {
          width: rectified.width,
          height: rectified.height,
          data: rectified.data,
        },
        { descreen },
      );
    } catch (error: unknown) {
      setScanErrorState({
        blob,
        message:
          error instanceof Error && error.message
            ? error.message
            : "Could not straighten the selected poster area. Adjust the corners and try again.",
      });
    }
  }, [applyQuadResult, blob, decodedRaster, descreen, onScanRectified, quad, scanning]);

  const effectiveDims =
    activeDecode && activeDecode.naturalWidth > 0 && activeDecode.naturalHeight > 0
      ? { width: activeDecode.naturalWidth, height: activeDecode.naturalHeight }
      : imageDims;

  const stageStyle: CSSProperties | undefined = effectiveDims
    ? {
        aspectRatio: `${effectiveDims.width} / ${effectiveDims.height}`,
        maxWidth: `min(100%, calc(min(54vh, 28rem) * ${effectiveDims.width / effectiveDims.height}))`,
      }
    : undefined;

  const [p0, p1, p2, p3] = quad;
  const svgPoints = quad
    .map((pt) => `${(pt.x * 100).toFixed(2)},${(pt.y * 100).toFixed(2)}`)
    .join(" ");
  const maskPath = `M0 0 H100 V100 H0 Z M${(p0.x * 100).toFixed(2)} ${(p0.y * 100).toFixed(2)} L${(p1.x * 100).toFixed(2)} ${(p1.y * 100).toFixed(2)} L${(p2.x * 100).toFixed(2)} ${(p2.y * 100).toFixed(2)} L${(p3.x * 100).toFixed(2)} ${(p3.y * 100).toFixed(2)} Z`;

  const topMidX = ((p0.x + p1.x) * 50).toFixed(2);
  const topMidY = ((p0.y + p1.y) * 50).toFixed(2);
  const botMidX = ((p3.x + p2.x) * 50).toFixed(2);
  const botMidY = ((p3.y + p2.y) * 50).toFixed(2);
  const leftMidX = ((p0.x + p3.x) * 50).toFixed(2);
  const leftMidY = ((p0.y + p3.y) * 50).toFixed(2);
  const rightMidX = ((p1.x + p2.x) * 50).toFixed(2);
  const rightMidY = ((p1.y + p2.y) * 50).toFixed(2);

  const recaptureChipText =
    recaptureLikelihood === "likely-print-recapture"
      ? "Printed surface detected"
      : recaptureLikelihood === "possible-print-or-screen"
        ? "Possible print or screen photo"
        : null;
  const trimmedPct =
    initialPreset.hasOuterPreset && Number.isFinite(artworkTrimFraction) && artworkTrimFraction > 0
      ? Math.round(artworkTrimFraction * 100)
      : 0;

  return (
    <section
      className="poster-drawer"
      aria-labelledby={headingId}
      data-recapture={recaptureLikelihood}
    >
      <div className="poster-drawer-head">
        <div className="poster-drawer-title-group">
          <div className="poster-drawer-eyebrow">
            <span>Printed poster tool</span>
            {recaptureChipText ? (
              <span className="poster-context-chip">{recaptureChipText}</span>
            ) : null}
            {trimmedPct > 0 ? (
              <span className="poster-context-chip poster-context-chip-trim">
                Auto-trimmed {trimmedPct}% border/text
              </span>
            ) : null}
          </div>
          <h4 id={headingId}>Straighten printed poster</h4>
        </div>

        <button
          type="button"
          className="button button-small poster-close-btn"
          onClick={onClose}
          aria-label="Close straighten printed poster drawer"
        >
          Close
        </button>
      </div>

      <p className="poster-drawer-subtitle">
        Drag the 4 corners onto the artwork itself — leave out poster borders and text.
      </p>

      <div className="poster-workspace">
        <div className="poster-editor-col">
          <div className="poster-presets" role="group" aria-label="Corner presets">
            {initialPreset.canAutoDetect ? (
              <button
                type="button"
                className="poster-preset-btn"
                aria-pressed={activePreset === "auto"}
                onClick={() => selectPreset("auto")}
              >
                Auto-detect
              </button>
            ) : null}
            {initialPreset.hasOuterPreset ? (
              <button
                type="button"
                className="poster-preset-btn"
                aria-pressed={activePreset === "outer"}
                onClick={() => selectPreset("outer")}
              >
                Outer frame
              </button>
            ) : null}
            <button
              type="button"
              className="poster-preset-btn"
              aria-pressed={activePreset === "center"}
              onClick={() => selectPreset("center")}
            >
              Center artwork
            </button>
            <button
              type="button"
              className="poster-preset-btn"
              aria-pressed={activePreset === "full"}
              onClick={() => selectPreset("full")}
            >
              Full image
            </button>
          </div>

          <div className="poster-stage-outer">
            <div
              ref={stageRef}
              className={`poster-stage${draggingCorner !== null ? " is-dragging" : ""}`}
              style={stageStyle}
            >
              <div className="poster-stage-media">
                {originalUrl ? (
                  <img
                    src={originalUrl}
                    alt="Uploaded photo for straightening poster artwork corners"
                    className="poster-stage-img"
                    draggable={false}
                    onLoad={(event) => {
                      const img = event.currentTarget;
                      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                        setImageDimsState({
                          blob,
                          width: img.naturalWidth,
                          height: img.naturalHeight,
                        });
                      }
                    }}
                  />
                ) : decodedRaster ? (
                  <canvas
                    ref={stageFallbackCanvasRef}
                    className="poster-stage-img"
                    role="img"
                    aria-label="Decoded photo for straightening poster artwork corners"
                  />
                ) : (
                  <div className="poster-stage-placeholder" role="status">
                    {decodeError
                      ? "Preview unavailable for this file."
                      : "Loading photo preview for corner placement…"}
                  </div>
                )}

                <svg
                  className="poster-stage-svg"
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                >
                  <path d={maskPath} className="poster-svg-mask" fillRule="evenodd" />
                  <line
                    x1={topMidX}
                    y1={topMidY}
                    x2={botMidX}
                    y2={botMidY}
                    className="poster-svg-guide"
                    vectorEffect="non-scaling-stroke"
                  />
                  <line
                    x1={leftMidX}
                    y1={leftMidY}
                    x2={rightMidX}
                    y2={rightMidY}
                    className="poster-svg-guide"
                    vectorEffect="non-scaling-stroke"
                  />
                  <polygon
                    points={svgPoints}
                    className="poster-svg-outline-shadow"
                    vectorEffect="non-scaling-stroke"
                  />
                  <polygon
                    points={svgPoints}
                    className="poster-svg-outline"
                    vectorEffect="non-scaling-stroke"
                  />
                </svg>
              </div>

              {CORNER_HANDLES.map((meta) => {
                const pt = quad[meta.index];
                const isDragging = draggingCorner === meta.index;
                const xPct = Math.round(pt.x * 100);
                const yPct = Math.round(pt.y * 100);
                return (
                  <button
                    key={meta.id}
                    type="button"
                    className={`poster-handle${isDragging ? " is-active" : ""}`}
                    data-corner={meta.id}
                    style={{
                      left: `${(pt.x * 100).toFixed(2)}%`,
                      top: `${(pt.y * 100).toFixed(2)}%`,
                    }}
                    aria-label={`${meta.label} (${xPct}%, ${yPct}%)`}
                    aria-describedby={instructionsId}
                    onPointerDown={(event) => handleCornerPointerDown(meta.index, event)}
                    onPointerMove={(event) => handleCornerPointerMove(meta.index, event)}
                    onPointerUp={handleCornerPointerUp}
                    onPointerCancel={handleCornerPointerUp}
                    onLostPointerCapture={() => setDraggingCorner(null)}
                    onKeyDown={(event) => handleCornerKeyDown(meta.index, event)}
                  >
                    <span className="poster-handle-dot" aria-hidden="true">
                      {meta.shortLabel}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <p id={instructionsId} className="poster-keyboard-hint">
            Drag any corner handle to adjust
            <span className="poster-keyboard-only">
              , or select one and press Arrow keys to nudge 1% (hold <kbd>Shift</kbd> for 5% steps)
            </span>
            .
          </p>

          {quadFeedback ? (
            <p className="poster-quad-feedback" role="status" aria-live="polite">
              <AlertIcon />
              <span>{quadFeedback}</span>
            </p>
          ) : null}
        </div>

        <div className="poster-sidebar-col">
          <div className="poster-preview-card">
            <div className="poster-preview-head">
              <span className="poster-preview-title">Flattened artwork preview</span>
              {previewSize ? (
                <span className="poster-preview-dims">
                  {previewSize.width} × {previewSize.height} px
                </span>
              ) : null}
            </div>

            <div className="poster-preview-frame">
              <canvas
                ref={previewCanvasRef}
                className={`poster-preview-canvas${previewSize ? " is-ready" : ""}`}
                role="img"
                aria-label={
                  previewSize
                    ? `Flattened poster artwork preview (${previewSize.width} by ${previewSize.height} pixels)`
                    : "Flattened poster artwork preview"
                }
              />
              {!previewSize ? (
                <p className="poster-preview-status" role="status">
                  {decodeError ?? previewError ?? "Preparing flattened preview…"}
                </p>
              ) : null}
            </div>

            {previewError && previewSize ? (
              <p className="poster-preview-inline-note" role="status">
                {previewError}
              </p>
            ) : (
              <p className="poster-preview-caption">
                Only this straightened artwork is checked by the on-device visual scan.
              </p>
            )}
          </div>

          <div className="poster-option-card">
            <label htmlFor={descreenId} className="poster-checkbox-label">
              <input
                id={descreenId}
                type="checkbox"
                checked={descreen}
                aria-describedby={descreenHelpId}
                onChange={(event) => handleDescreenChange(event.target.checked)}
              />
              <span>
                <span aria-hidden="true">
                  Smooth out printed paper dots (recommended for prints)
                </span>
                <span className="visually-hidden">Remove printer halftone dots (FFT notch)</span>
              </span>
            </label>
            <p id={descreenHelpId} className="poster-option-help">
              Reduces printed dot patterns before scanning; leaves original file untouched.
            </p>
          </div>

          {decodeError || scanError ? (
            <div className="poster-error-box" role="alert">
              <AlertIcon />
              <span>{scanError ?? decodeError}</span>
            </div>
          ) : null}

          <div className="poster-actions">
            <button
              type="button"
              className="button-primary poster-scan-btn"
              disabled={scanning || !decodedRaster}
              onClick={handleScanClick}
            >
              {scanning ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Scanning straightened artwork…
                </>
              ) : (
                "Scan straightened artwork"
              )}
            </button>
            <button
              type="button"
              className="button poster-cancel-btn"
              disabled={scanning}
              onClick={onClose}
            >
              Cancel
            </button>
          </div>
        </div>
      </div>

      <details className="poster-checklist">
        <summary>
          <span className="poster-checklist-summary-label">
            <InfoIcon />
            <span>Quick visual checks for printed posters</span>
          </span>
          <span className="poster-checklist-toggle" aria-hidden="true" />
        </summary>
        <div className="poster-checklist-body">
          <ul>
            <li>
              <strong>Melting or garbled small text:</strong> Zoom in on tiny lettering, labels, or
              background signs drawn inside the illustration itself — AI art often warps fine text.
            </li>
            <li>
              <strong>Asymmetric ornaments, hands, or eyes:</strong> Look for repeating border
              motifs, jewelry, fingers, pupils, or building lines that fail to match across the
              artwork.
            </li>
            <li>
              <strong>Overly smooth, plastic shading:</strong> Watch for airbrushed skin, fused hair
              strands, or lighting highlights that disagree across painted objects.
            </li>
          </ul>
          <p className="poster-checklist-reminder">
            <strong>Keep in mind:</strong> Designers often place crisp, real vector typography and
            borders over AI-generated art. Clean poster text does not rule out AI artwork, which is
            why framing the artwork interior matters.
          </p>
        </div>
      </details>

      <p className="poster-honest-caveat">
        Original file bytes stay untouched. Accuracy is lower on photographed prints than on
        original digital files — treat as a screening clue, not proof.
      </p>
    </section>
  );
}
