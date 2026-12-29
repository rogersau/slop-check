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
  BIT_PLANE_INDICES,
  CHANNEL_FORENSICS_MAX_EDGE,
  COLOR_CHANNELS,
  computeBitPlaneStats,
  computeChannelHistogram,
  computeSobelEdges,
  decodeBlobToBoundedRaster,
  extractBitPlane,
  extractColorChannel,
  rasterToObjectUrl,
  type BitPlaneChannel,
  type BitPlaneIndex,
  type ColorChannelId,
} from "../analysis/channelForensics";
import {
  runPixelForensics,
  type PixelForensicsMetrics,
  type PixelForensicsResult,
} from "../analysis/forensicsClient";
import type {
  PixelSignalIndicator,
  PixelSignalStatus,
  RasterBuffer,
} from "../analysis/pixelForensics";
import { ForensicLoupe, type LoupePoint, type LoupeZoom } from "./ForensicLoupe";
import { HistogramChart } from "./HistogramChart";
import { AlertIcon, CompareIcon, InfoIcon, RefreshIcon } from "./icons";
import type { PixelForensicsController, PixelLabPhase } from "./useDetectionLayers";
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

type PrimaryViewMode = "original" | "ela" | "noise" | "fft";
type AdvancedViewMode = "channels" | "bitplane" | "edges";
type ViewMode = PrimaryViewMode | AdvancedViewMode;

const MODE_OPTIONS: readonly {
  id: PrimaryViewMode;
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

const BIT_PLANE_CHANNELS: readonly { id: BitPlaneChannel; label: string }[] = [
  { id: "rgb", label: "RGB" },
  { id: "r", label: "R" },
  { id: "g", label: "G" },
  { id: "b", label: "B" },
  { id: "luma", label: "Y" },
];

const VIEW_GUIDANCE: Record<
  ViewMode,
  {
    title: string;
    normal: string;
    suspicious: string;
    legendLow?: string;
    legendHigh?: string;
    legendClass?: string;
  }
> = {
  original: {
    title: "How to use this view",
    normal: "Unaltered reference image.",
    suspicious:
      "Switch to Compression, Grain, Grid, or an Advanced lens to inspect hidden pixel patterns.",
  },
  ela: {
    title: "How to read Compression (ELA)",
    normal: "Even dark tones across similar textures (sharp outlines glow slightly).",
    suspicious: "Bright isolated patches can point to edits, splices, or pasted objects.",
    legendLow: "Low change",
    legendHigh: "High change",
    legendClass: "forensic-legend-ela",
  },
  noise: {
    title: "How to read Grain (Noise)",
    normal: "Broadly even texture across smooth and mid-tone areas.",
    suspicious: "Overly smooth patches next to grainy areas can point to AI fill or retouching.",
    legendLow: "Smooth",
    legendHigh: "Grainy",
    legendClass: "forensic-legend-noise",
  },
  fft: {
    title: "How to read Grid (2D FFT)",
    normal: "Bright center fading smoothly outward with no sharp dots.",
    suspicious: "Symmetric off-center dots suggest repeating upscaling or AI grid patterns.",
    legendLow: "Low energy",
    legendHigh: "High energy",
    legendClass: "forensic-legend-fft",
  },
  channels: {
    title: "How to read Channels (R / G / B / Y / Cb / Cr)",
    normal: "Consistent sharpness and grain across each separated colour or brightness layer.",
    suspicious:
      "Pasted edits or AI fills often stand out in Blue (B) or chroma (Cb/Cr) as mismatched grain or blocky colour edges.",
    legendLow: "Low intensity",
    legendHigh: "High intensity",
    legendClass: "forensic-legend-gray",
  },
  bitplane: {
    title: "How to read Bit-Plane (LSB 0–7)",
    normal:
      "Lower bits (0–2) usually look like random TV static; upper bits (5–7) trace main shapes.",
    suspicious:
      "Crisp boxes, stripes, or smooth flat cutouts in bits 0–2 can hint at embedded watermarks, steganography, or synthetic gradients.",
    legendLow: "Bit = 0",
    legendHigh: "Bit = 1",
    legendClass: "forensic-legend-binary",
  },
  edges: {
    title: "How to read High-Contrast Edges (Sobel)",
    normal:
      "Natural depth-of-field transitions where in-focus subjects have crisper lines than blurred backgrounds.",
    suspicious:
      "Double halos around cutouts, razor-sharp edges next to waxy smooth areas, or mismatched edge density can signal compositing or AI rendering.",
    legendLow: "Flat area",
    legendHigh: "Strong edge",
    legendClass: "forensic-legend-edges",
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

function pickInitialMode(result: PixelForensicsResult): PrimaryViewMode {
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
  selectedChannel: ColorChannelId,
  selectedBit: BitPlaneIndex,
  bitStats: { onesFraction: number; transitionRate: number } | null,
  sobelStats: { meanMagnitude: number; strongEdgeFraction: number } | null,
): { tone: "flagged" | "ok" | "info"; title: string; text: string } {
  const byId = new Map(metrics.indicators.map((ind) => [ind.id, ind]));

  if (mode === "original") {
    return {
      tone: "info",
      title: "Reference photo",
      text: "Tap Compression, Grain, Grid, or an Advanced lens above to inspect hidden pixel patterns.",
    };
  }

  if (mode === "channels") {
    const ch = COLOR_CHANNELS.find((item) => item.id === selectedChannel) ?? COLOR_CHANNELS[0]!;
    return {
      tone: "info",
      title: `What to look for (${ch.label})`,
      text: ch.hint,
    };
  }

  if (mode === "bitplane") {
    const statSuffix = bitStats
      ? ` (${(bitStats.onesFraction * 100).toFixed(0)}% ones · ${(bitStats.transitionRate * 100).toFixed(0)}% pixel flips)`
      : "";
    if (selectedBit <= 2) {
      return {
        tone: "info",
        title: `What to look for (Bit ${selectedBit}${selectedBit === 0 ? " · LSB" : ""})`,
        text: `Lowest bits usually look like even static; crisp blocks, sharp shapes, or flat cutouts can point to hidden watermarks or synthetic fills${statSuffix}.`,
      };
    }
    return {
      tone: "info",
      title: `What to look for (Bit ${selectedBit}${selectedBit === 7 ? " · MSB" : ""})`,
      text: `Higher bits show broad light-and-dark contours; compare pasted objects for abrupt tonal stepping${statSuffix}.`,
    };
  }

  if (mode === "edges") {
    const edgePct = sobelStats
      ? ` (${(sobelStats.strongEdgeFraction * 100).toFixed(1)}% strong edge pixels)`
      : "";
    return {
      tone: "info",
      title: "What to look for (Sobel edges)",
      text: `Highlights sharp brightness boundaries — check for cutout halos, unnaturally waxy zones next to razor-sharp outlines, or mismatched focus${edgePct}.`,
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

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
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

  // Advanced lens controls (100% lazy — zero work until user enables one)
  const [selectedChannel, setSelectedChannel] = useState<ColorChannelId>("r");
  const [boostChroma, setBoostChroma] = useState<boolean>(true);
  const [selectedBit, setSelectedBit] = useState<BitPlaneIndex>(0);
  const [bitChannel, setBitChannel] = useState<BitPlaneChannel>("rgb");
  const [showHistogram, setShowHistogram] = useState<boolean>(false);
  const [showLoupe, setShowLoupe] = useState<boolean>(false);
  const [loupePoint, setLoupePoint] = useState<LoupePoint>({ x: 0.5, y: 0.5 });
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(4);
  const [loupeLocked, setLoupeLocked] = useState<boolean>(false);

  // Lazily decoded bounded derived raster (max 1024px longest edge, never mutates original bytes)
  const [derivedRaster, setDerivedRaster] = useState<RasterBuffer | null>(null);
  const [derivedError, setDerivedError] = useState<string | null>(null);
  const [derivedMapEntry, setDerivedMapEntry] = useState<{
    spec: { key: string; raster: RasterBuffer };
    url: string;
  } | null>(null);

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

  const isAdvancedMode =
    activeMode === "channels" || activeMode === "bitplane" || activeMode === "edges";
  const needsDerivedRaster = isAdvancedMode || showHistogram || showLoupe;

  // Lazy bounded decode on first use of any advanced lens, histogram, or pixel loupe
  useEffect(() => {
    if (!needsDerivedRaster || derivedRaster !== null) return;

    const controller = new AbortController();
    let active = true;

    void decodeBlobToBoundedRaster(blob, CHANNEL_FORENSICS_MAX_EDGE, controller.signal)
      .then((raster) => {
        if (!active || controller.signal.aborted) return;
        setDerivedRaster(raster);
        setDerivedError(null);
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        setDerivedError(
          error instanceof Error && error.message
            ? error.message
            : "Could not prepare local advanced view for this image.",
        );
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [blob, derivedRaster, needsDerivedRaster]);

  const histogram = useMemo(() => {
    if (!showHistogram || !derivedRaster) return null;
    return computeChannelHistogram(derivedRaster);
  }, [derivedRaster, showHistogram]);

  const bitStats = useMemo(() => {
    if (activeMode !== "bitplane" || !derivedRaster) return null;
    return computeBitPlaneStats(derivedRaster, selectedBit, bitChannel);
  }, [activeMode, bitChannel, derivedRaster, selectedBit]);

  const sobelOutput = useMemo(() => {
    if (activeMode !== "edges" || !derivedRaster) return null;
    return computeSobelEdges(derivedRaster);
  }, [activeMode, derivedRaster]);

  const derivedViewSpec = useMemo<{ key: string; raster: RasterBuffer } | null>(() => {
    if (!derivedRaster) return null;
    if (activeMode === "channels") {
      const chromaGain =
        (selectedChannel === "cb" || selectedChannel === "cr") && boostChroma ? 2.5 : 1;
      const key = `ch:${selectedChannel}:${chromaGain}`;
      const raster = extractColorChannel(derivedRaster, selectedChannel, {
        presentation: "grayscale",
        chromaGain,
      });
      return { key, raster };
    }
    if (activeMode === "bitplane") {
      const key = `bp:${selectedBit}:${bitChannel}`;
      const raster = extractBitPlane(derivedRaster, selectedBit, bitChannel);
      return { key, raster };
    }
    if (activeMode === "edges" && sobelOutput) {
      return { key: "edges:sobel", raster: sobelOutput.raster };
    }
    return null;
  }, [
    activeMode,
    bitChannel,
    boostChroma,
    derivedRaster,
    selectedBit,
    selectedChannel,
    sobelOutput,
  ]);

  // Render active derived lens buffer to a CSP-safe PNG object URL with strict cleanup revocation
  useEffect(() => {
    if (!derivedViewSpec) return;

    let cancelled = false;
    let createdUrl: string | null = null;
    const spec = derivedViewSpec;

    void rasterToObjectUrl(spec.raster)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        createdUrl = url;
        setDerivedMapEntry({ spec, url });
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setDerivedError(
          error instanceof Error && error.message
            ? error.message
            : "Could not render advanced forensic map.",
        );
      });

    return () => {
      cancelled = true;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
        createdUrl = null;
      }
    };
  }, [derivedViewSpec]);

  const activeDerivedUrl =
    derivedViewSpec && derivedMapEntry && derivedMapEntry.spec === derivedViewSpec
      ? derivedMapEntry.url
      : null;

  const activeMapUrl = useMemo(() => {
    if (activeMode === "channels" || activeMode === "bitplane" || activeMode === "edges") {
      return activeDerivedUrl;
    }
    if (!result) return null;
    if (activeMode === "ela") return result.maps.elaUrl;
    if (activeMode === "noise") return result.maps.noiseUrl;
    if (activeMode === "fft") return result.maps.fftUrl;
    return null;
  }, [activeDerivedUrl, activeMode, result]);

  const canSplit =
    phase === "ready" &&
    originalUrl !== null &&
    activeMapUrl !== null &&
    (activeMode === "ela" ||
      activeMode === "noise" ||
      activeMode === "channels" ||
      activeMode === "bitplane" ||
      activeMode === "edges" ||
      (activeMode === "fft" && fftCompareOriginal));

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(((clientX - rect.left) / rect.width) * 100);
    setSplit(Math.max(0, Math.min(100, pct)));
  }, []);

  const updateLoupeFromClient = useCallback((clientX: number, clientY: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    setLoupePoint({
      x: clamp01((clientX - rect.left) / rect.width),
      y: clamp01((clientY - rect.top) / rect.height),
    });
  }, []);

  const handleStagePointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (canSplit) {
        event.currentTarget.setPointerCapture(event.pointerId);
        setDragging(true);
        updateSplitFromClientX(event.clientX);
        return;
      }
      if (showLoupe) {
        event.currentTarget.setPointerCapture(event.pointerId);
        updateLoupeFromClient(event.clientX, event.clientY);
      }
    },
    [canSplit, showLoupe, updateLoupeFromClient, updateSplitFromClientX],
  );

  const handleStagePointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (dragging && canSplit) {
        updateSplitFromClientX(event.clientX);
        return;
      }
      if (showLoupe && !loupeLocked) {
        if (event.pointerType === "mouse" || (!canSplit && event.buttons > 0)) {
          updateLoupeFromClient(event.clientX, event.clientY);
        }
      }
    },
    [dragging, canSplit, showLoupe, loupeLocked, updateSplitFromClientX, updateLoupeFromClient],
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
  const selectedChannelMeta =
    COLOR_CHANNELS.find((c) => c.id === selectedChannel) ?? COLOR_CHANNELS[0]!;

  const activeModeShortLabel = (() => {
    if (activeMode === "channels") return `Channel ${selectedChannelMeta.shortLabel}`;
    if (activeMode === "bitplane") return `Bit ${selectedBit}`;
    if (activeMode === "edges") return "Edges";
    return activeModeOption?.label ?? "Original";
  })();

  const activeModeLabel = (() => {
    if (activeMode === "channels") return `Channel ${selectedChannelMeta.label}`;
    if (activeMode === "bitplane") {
      const bitTag = selectedBit === 0 ? " (LSB)" : selectedBit === 7 ? " (MSB)" : "";
      return `Bit-Plane ${selectedBit}${bitTag}`;
    }
    if (activeMode === "edges") return "Sobel Edges";
    if (!activeModeOption) return "Original";
    return activeModeOption.tech
      ? `${activeModeOption.label} (${activeModeOption.tech})`
      : activeModeOption.label;
  })();

  const dynamicCue = result
    ? buildDynamicViewCue(
        activeMode,
        result.metrics,
        selectedChannel,
        selectedBit,
        bitStats,
        sobelOutput,
      )
    : null;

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

  const legendLow =
    activeMode === "channels" && selectedChannel === "cb"
      ? "Yellow (−)"
      : activeMode === "channels" && selectedChannel === "cr"
        ? "Green (−)"
        : guidance.legendLow;
  const legendHigh =
    activeMode === "channels" && selectedChannel === "cb"
      ? "Blue (+)"
      : activeMode === "channels" && selectedChannel === "cr"
        ? "Red (+)"
        : guidance.legendHigh;

  const isLoadingDerived = isAdvancedMode && !activeMapUrl && !derivedError;

  const loupePrimaryUrl =
    activeMode === "fft" && !fftCompareOriginal ? activeMapUrl : (originalUrl ?? activeMapUrl);
  const loupePrimaryLabel =
    activeMode === "fft" && !fftCompareOriginal
      ? "Grid (2D FFT)"
      : originalUrl
        ? "Original"
        : activeModeShortLabel;
  const loupeCompareUrl =
    activeMode !== "original" &&
    (activeMode !== "fft" || fftCompareOriginal) &&
    originalUrl &&
    activeMapUrl
      ? activeMapUrl
      : null;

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
          {/* 4-mode primary selector with plain-English label + tech tag */}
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

          {/* Secondary Pro / Advanced lenses & companion tools bar (lazy on demand) */}
          <div className="forensic-pro-bar" role="toolbar" aria-label="Advanced forensic lenses">
            <span className="forensic-pro-label">Pro lenses</span>
            <div className="forensic-pro-pills">
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "channels"}
                onClick={() => setUserMode("channels")}
              >
                Channels
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "bitplane"}
                onClick={() => setUserMode("bitplane")}
              >
                Bit-Plane
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "edges"}
                onClick={() => setUserMode("edges")}
              >
                Edges
              </button>
              <button
                type="button"
                className="forensic-pro-btn forensic-pro-tool"
                aria-pressed={showHistogram}
                onClick={() => setShowHistogram((open) => !open)}
              >
                Histogram
              </button>
              <button
                type="button"
                className="forensic-pro-btn forensic-pro-tool"
                aria-pressed={showLoupe}
                onClick={() => setShowLoupe((open) => !open)}
              >
                Pixel Loupe
              </button>
            </div>
          </div>

          {/* Contextual sub-controls for Channels or Bit-Plane */}
          {activeMode === "channels" ? (
            <div className="forensic-sub-bar" role="group" aria-label="Color and chroma channels">
              <div className="forensic-sub-group">
                {COLOR_CHANNELS.map((ch) => (
                  <button
                    key={ch.id}
                    type="button"
                    className="forensic-sub-btn"
                    aria-pressed={selectedChannel === ch.id}
                    title={ch.label}
                    onClick={() => setSelectedChannel(ch.id)}
                  >
                    {ch.shortLabel}
                  </button>
                ))}
              </div>
              {selectedChannel === "cb" || selectedChannel === "cr" ? (
                <label className="forensic-sub-check">
                  <input
                    type="checkbox"
                    checked={boostChroma}
                    onChange={(event) => setBoostChroma(event.target.checked)}
                  />
                  <span>Boost chroma contrast (2.5×)</span>
                </label>
              ) : null}
            </div>
          ) : null}

          {activeMode === "bitplane" ? (
            <div className="forensic-sub-bar" role="group" aria-label="Bit-plane level and channel">
              <div className="forensic-sub-group" role="group" aria-label="Bit index 0 to 7">
                {BIT_PLANE_INDICES.map((bit) => (
                  <button
                    key={bit}
                    type="button"
                    className="forensic-sub-btn"
                    aria-pressed={selectedBit === bit}
                    onClick={() => setSelectedBit(bit)}
                  >
                    {bit === 0 ? "0 · LSB" : bit === 7 ? "7 · MSB" : String(bit)}
                  </button>
                ))}
              </div>
              <div
                className="forensic-sub-group"
                role="group"
                aria-label="Bit-plane source channel"
              >
                {BIT_PLANE_CHANNELS.map((ch) => (
                  <button
                    key={ch.id}
                    type="button"
                    className="forensic-sub-btn forensic-sub-btn-alt"
                    aria-pressed={bitChannel === ch.id}
                    onClick={() => setBitChannel(ch.id)}
                  >
                    {ch.label}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          {/* Dynamic plain-English callout tied to THIS image & active heatmap/lens */}
          {dynamicCue ? (
            <div className="forensic-dynamic-cue" data-tone={dynamicCue.tone} role="status">
              <strong>{dynamicCue.title}:</strong> <span>{dynamicCue.text}</span>
            </div>
          ) : null}

          {/* Visual inspection stage */}
          <div className="forensic-stage-wrap">
            {activeMode === "original" ? (
              originalUrl ? (
                <div
                  ref={stageRef}
                  className={`forensic-stage${showLoupe ? " forensic-stage-loupe" : ""}`}
                  style={stageStyle}
                  onPointerDown={handleStagePointerDown}
                  onPointerMove={handleStagePointerMove}
                  onPointerUp={handleStagePointerUp}
                  onPointerCancel={handleStagePointerUp}
                >
                  <img
                    src={originalUrl}
                    alt="Original inspected image"
                    className="forensic-stage-img"
                  />
                  {showLoupe ? (
                    <span
                      className="forensic-stage-reticle"
                      style={{
                        left: `${loupePoint.x * 100}%`,
                        top: `${loupePoint.y * 100}%`,
                      }}
                      aria-hidden="true"
                    />
                  ) : null}
                  <span className="forensic-corner-tag forensic-corner-left">Original</span>
                </div>
              ) : (
                <p className="forensic-stage-fallback">
                  Preview skipped for this large image. Heatmaps are available in Compression,
                  Grain, Grid, and Pro lenses.
                </p>
              )
            ) : isLoadingDerived ? (
              <div className="forensic-lab-status" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>Rendering {activeModeLabel} locally…</span>
              </div>
            ) : isAdvancedMode && derivedError ? (
              <p className="forensic-stage-fallback" role="alert">
                {derivedError}
              </p>
            ) : activeMapUrl ? (
              <div
                ref={stageRef}
                className={`forensic-stage${canSplit ? " forensic-stage-splittable" : ""}${dragging ? " is-dragging" : ""}${showLoupe ? " forensic-stage-loupe" : ""}`}
                style={stageStyle}
                onPointerDown={handleStagePointerDown}
                onPointerMove={handleStagePointerMove}
                onPointerUp={handleStagePointerUp}
                onPointerCancel={handleStagePointerUp}
              >
                <img
                  src={activeMapUrl}
                  alt={`${activeModeLabel} visualization`}
                  className={`forensic-stage-img${activeMode === "fft" || activeMode === "bitplane" ? " forensic-stage-fft" : ""}`}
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
                      {activeModeShortLabel}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="forensic-corner-tag forensic-corner-left">
                      {activeModeShortLabel}
                    </span>
                    {activeMode === "fft" ? (
                      <span className="forensic-corner-tag forensic-corner-right">
                        Frequency map
                      </span>
                    ) : null}
                  </>
                )}

                {showLoupe ? (
                  <span
                    className="forensic-stage-reticle"
                    style={{
                      left: `${loupePoint.x * 100}%`,
                      top: `${loupePoint.y * 100}%`,
                    }}
                    aria-hidden="true"
                  />
                ) : null}
              </div>
            ) : (
              <p className="forensic-stage-fallback">
                Map unavailable in this browser. Try Grain or Grid.
              </p>
            )}

            {/* Color scale legend (Low/High aligned left/right beneath bar on mobile) */}
            {activeMode !== "original" && legendLow && legendHigh ? (
              <div className="forensic-legend" aria-label={`${activeModeLabel} color scale`}>
                <span className="forensic-legend-low">{legendLow}</span>
                <span
                  className={`forensic-legend-bar ${guidance.legendClass ?? `forensic-legend-${activeMode}`}`}
                />
                <span className="forensic-legend-high">{legendHigh}</span>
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

            {/* Optional Synchronized Pixel Loupe companion tool */}
            {showLoupe && loupePrimaryUrl ? (
              <ForensicLoupe
                imageUrl={loupePrimaryUrl}
                imageLabel={loupePrimaryLabel}
                compareUrl={loupeCompareUrl}
                compareLabel={activeModeShortLabel}
                raster={activeMode === "fft" && !fftCompareOriginal ? null : derivedRaster}
                naturalWidth={info.width}
                naturalHeight={info.height}
                point={loupePoint}
                onPointChange={setLoupePoint}
                zoom={loupeZoom}
                onZoomChange={setLoupeZoom}
                locked={loupeLocked}
                onLockedChange={setLoupeLocked}
                onClose={() => setShowLoupe(false)}
              />
            ) : showLoupe && !loupePrimaryUrl ? (
              <p className="forensic-stage-fallback">
                Switch to a heatmap or Pro lens to inspect pixels with the loupe on this large
                image.
              </p>
            ) : null}

            {/* Optional Inline SVG RGB + Luminance Histogram */}
            {showHistogram ? (
              histogram ? (
                <HistogramChart histogram={histogram} />
              ) : derivedError ? (
                <p className="forensic-stage-fallback" role="alert">
                  {derivedError}
                </p>
              ) : (
                <div className="forensic-lab-status" role="status" aria-live="polite">
                  <span className="spinner" aria-hidden="true" />
                  <span>Computing RGB and luminance histogram…</span>
                </div>
              )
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
