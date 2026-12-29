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
  computeLuminanceGradient,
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
import {
  computeJpegGhostSweep,
  DEFAULT_JPEG_GHOST_QUALITIES,
  detectCloneRegions,
  renderLevelSweep,
  type CloneDetectionResult,
  type CloneSensitivity,
  type JpegGhostSweepResult,
} from "../analysis/proForensics";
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
type AdvancedViewMode = "channels" | "bitplane" | "edges" | "clone" | "ghost" | "levels";
type ViewMode = PrimaryViewMode | AdvancedViewMode;
type EdgesSubMode = "magnitude" | "gradient";

const CLONE_SENSITIVITIES: readonly { id: CloneSensitivity; label: string }[] = [
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

const LEVEL_SWEEP_PRESETS: readonly { label: string; position: number; width: number }[] = [
  { label: "Shadows", position: 32, width: 48 },
  { label: "Midtones", position: 128, width: 64 },
  { label: "Highlights", position: 224, width: 48 },
];

type LensHonestNotes = {
  whatThisShows: string;
  whatFoolsIt: string;
};

const PRO_LENS_HONEST_NOTES: Record<"clone" | "ghost" | "levels" | "gradient", LensHonestNotes> = {
  clone: {
    whatThisShows:
      "Finds near-identical 16×16 pixel blocks repeated at a consistent parallel offset (≥ 24 px apart) — source clusters are highlighted in orange and matching copies in cyan.",
    whatFoolsIt:
      "Natural repeating textures (bricks, tiles, windows, dense foliage, crowds) can trigger false positives. It also misses rotated, flipped, resized, or heavily re-compressed clones, and AI inpainting that invents new pixels rather than copying existing ones.",
  },
  ghost: {
    whatThisShows:
      "Re-saves a bounded local copy across JPEG qualities Q45–Q95 and measures pixel differences. A region previously compressed at a lower JPEG quality can dip darker ('ghost') near that quality while surrounding areas stay brighter.",
    whatFoolsIt:
      "Browser JPEG encoders use standard quantization tables that can differ from the camera, phone, or app that created the file. Re-saving the whole image through social media or messaging apps obscures earlier quality differences, and smooth vs. textured zones naturally differ.",
  },
  levels: {
    whatThisShows:
      "Stretches a narrow luminance slice ([Position − Width/2, Position + Width/2]) to full black-to-white contrast, surfacing faint compositing halos, cutout mattes, tonal seams, and uneven black-points.",
    whatFoolsIt:
      "Heavy 8-bit JPEG compression, smooth sky or fog gradients, low-light sensor noise, and HDR or colour-grading curves also create banding and brightness steps in genuine photos.",
  },
  gradient: {
    whatThisShows:
      "Maps local brightness gradient direction (atan2(gy, gx)) to a 360° colour wheel weighted by edge strength and 3×3 directional coherence — objects lit from the same direction tend to share matching edge hues.",
    whatFoolsIt:
      "Multiple light sources, reflections, curved glossy surfaces, surface colour/albedo boundaries (dark paint next to white paint), and heavy HDR sharpening all shift gradient hues without compositing.",
  },
};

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
    title: "How to read High-Contrast Edges & Light Gradient",
    normal:
      "Natural depth-of-field transitions where in-focus subjects have crisper lines and consistent lighting hues across similar surfaces.",
    suspicious:
      "Double halos around cutouts, razor-sharp edges next to waxy smooth areas, or opposite gradient hues on identically lit surfaces can signal compositing.",
    legendLow: "Flat area",
    legendHigh: "Strong edge",
    legendClass: "forensic-legend-edges",
  },
  clone: {
    title: "How to read Clone Detect (Copy-Move)",
    normal:
      "No highlighted orange/cyan clusters, or clusters that clearly match natural repeating architecture, tiles, or foliage.",
    suspicious:
      "Matching orange (source) and cyan (copy) clusters on organic subjects, skin, clouds, or objects that should not repeat identically.",
    legendLow: "Source (orange)",
    legendHigh: "Copy (cyan)",
    legendClass: "forensic-legend-clone",
  },
  ghost: {
    title: "How to read JPEG Ghost Quality Sweep",
    normal:
      "Brightness shifts evenly across the whole frame as you move the quality slider from Q45 to Q95.",
    suspicious:
      "A sharp-bordered patch turning distinctly darker than its surroundings at one specific quality can hint at a spliced region saved at a different quality.",
    legendLow: "Matches quality (dark)",
    legendHigh: "Higher diff (bright)",
    legendClass: "forensic-legend-ghost",
  },
  levels: {
    title: "How to read Level Sweep (Luminance Window)",
    normal:
      "Gradual tonal transitions across shadows, midtones, and highlights as you sweep Position and Width.",
    suspicious:
      "Abrupt rectangular boxes, mismatched shadow black-levels, or glowing cutout fringes around a subject can point to compositing or masking.",
    legendLow: "Below window (0)",
    legendHigh: "Above window (255)",
    legendClass: "forensic-legend-levels",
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
  edgesMode: EdgesSubMode,
  cloneResult: CloneDetectionResult | null,
  ghostSweep: JpegGhostSweepResult | null,
  ghostQuality: number,
  isJpeg: boolean,
  imageFormatLabel: string,
  levelPosition: number,
  levelWidth: number,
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
    if (edgesMode === "gradient") {
      return {
        tone: "info",
        title: "What to look for (Light Gradient Direction)",
        text: "Hue shows which way brightness rises (Red = right, Yellow-Green = down, Cyan = left, Violet = up). Compare lit edges on subjects vs. background for opposite lighting cues.",
      };
    }
    const edgePct = sobelStats
      ? ` (${(sobelStats.strongEdgeFraction * 100).toFixed(1)}% strong edge pixels)`
      : "";
    return {
      tone: "info",
      title: "What to look for (Sobel edges)",
      text: `Highlights sharp brightness boundaries — check for cutout halos, unnaturally waxy zones next to razor-sharp outlines, or mismatched focus${edgePct}.`,
    };
  }

  if (mode === "clone") {
    if (!cloneResult) {
      return {
        tone: "info",
        title: "Copy-Move / Clone Detector",
        text: "Scanning bounded 16×16 blocks locally for repeated parallel clusters…",
      };
    }
    if (cloneResult.clusterCount > 0) {
      return {
        tone: "flagged",
        title: `${cloneResult.clusterCount} repeated ${cloneResult.clusterCount === 1 ? "cluster" : "clusters"} highlighted`,
        text: cloneResult.summary,
      };
    }
    return {
      tone: "ok",
      title: "No repeated block clusters",
      text: cloneResult.summary,
    };
  }

  if (mode === "ghost") {
    if (!isJpeg) {
      return {
        tone: "info",
        title: `JPEG Ghost unavailable (${imageFormatLabel})`,
        text: `This file is ${imageFormatLabel}, not a JPEG. JPEG Ghost compares multi-quality JPEG recompression levels, so try Compression (ELA), Clone Detect, or Level Sweep instead.`,
      };
    }
    if (!ghostSweep) {
      return {
        tone: "info",
        title: "JPEG Ghost Quality Sweep",
        text: "Re-encoding a bounded ≤512 px local copy across Q45–Q95 to check regional quality differences…",
      };
    }
    const activeFrame =
      ghostSweep.frames.find((f) => f.quality === ghostQuality) ?? ghostSweep.frames[0] ?? null;
    const mostUnevenNote =
      ghostSweep.mostUnevenQuality !== null
        ? ` Most uneven: Q${ghostSweep.mostUnevenQuality}.`
        : "";
    const metricNote = activeFrame
      ? ` At Q${activeFrame.quality}: mean Δ ${activeFrame.meanDiff.toFixed(2)}, unevenness ${activeFrame.regionalVariance.toFixed(3)}.`
      : "";
    return {
      tone: "info",
      title: `JPEG Ghost (Q${ghostQuality})`,
      text: `Look for sharp-bordered dark patches ('ghosts') that dip below surrounding areas at a specific quality.${mostUnevenNote}${metricNote}`,
    };
  }

  if (mode === "levels") {
    const lo = Math.max(0, Math.round(levelPosition - levelWidth / 2));
    const hi = Math.min(255, Math.round(levelPosition + levelWidth / 2));
    return {
      tone: "info",
      title: `Level Sweep (window ${lo}–${hi})`,
      text: "Stretching this narrow brightness slice to full contrast — sweep Position across shadows (0–64), midtones, and highlights (192–255) to spot matte cutouts, halos, or tonal seams.",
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
  const ghostSliderId = useId();
  const levelPosId = useId();
  const levelWidthId = useId();
  const isLargeImage = info.width * info.height > PREVIEW_PIXEL_LIMIT;
  const megapixels = ((info.width * info.height) / 1_000_000).toFixed(1);
  const isJpeg = info.format === "jpeg";
  const imageFormatLabel = info.format.toUpperCase();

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
  const [edgesMode, setEdgesMode] = useState<EdgesSubMode>("magnitude");
  const [cloneSensitivity, setCloneSensitivity] = useState<CloneSensitivity>("medium");
  const [levelPosition, setLevelPosition] = useState<number>(128);
  const [levelWidth, setLevelWidth] = useState<number>(64);

  // JPEG Ghost sweep state (lazy — only computed for JPEG when user opens JPEG Ghost)
  const [ghostSweep, setGhostSweep] = useState<JpegGhostSweepResult | null>(null);
  const [ghostError, setGhostError] = useState<string | null>(null);
  const [ghostQuality, setGhostQuality] = useState<number>(75);
  const [ghostPlaying, setGhostPlaying] = useState<boolean>(false);
  const [ghostFrameUrls, setGhostFrameUrls] = useState<Record<number, string>>({});
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
      : false,
  );

  const [showHistogram, setShowHistogram] = useState<boolean>(false);
  const [showLoupe, setShowLoupe] = useState<boolean>(false);
  const [loupePoint, setLoupePoint] = useState<LoupePoint>({ x: 0.5, y: 0.5 });
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(4);
  const [loupeLocked, setLoupeLocked] = useState<boolean>(false);

  // Lazily decoded bounded derived raster (max 1024px longest edge, never mutates original bytes)
  const [derivedRaster, setDerivedRaster] = useState<RasterBuffer | null>(null);
  const [derivedError, setDerivedError] = useState<string | null>(null);
  const [derivedMapEntry, setDerivedMapEntry] = useState<{
    mode: ViewMode;
    spec: { key: string; raster: RasterBuffer };
    url: string;
  } | null>(null);
  const derivedUrlRef = useRef<string | null>(null);

  const selectViewMode = (nextMode: ViewMode) => {
    setUserMode(nextMode);
    if (nextMode !== "ghost") {
      setGhostPlaying(false);
    }
  };

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mql = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (event: MediaQueryListEvent) => {
      setPrefersReducedMotion(event.matches);
      if (event.matches) setGhostPlaying(false);
    };
    mql.addEventListener("change", onChange);
    return () => {
      mql.removeEventListener("change", onChange);
    };
  }, []);

  // Ensure any active derived blob URL is strictly revoked on component unmount
  useEffect(() => {
    return () => {
      if (derivedUrlRef.current) {
        URL.revokeObjectURL(derivedUrlRef.current);
        derivedUrlRef.current = null;
      }
    };
  }, []);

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
    activeMode === "channels" ||
    activeMode === "bitplane" ||
    activeMode === "edges" ||
    activeMode === "clone" ||
    activeMode === "ghost" ||
    activeMode === "levels";
  const needsDerivedRaster =
    activeMode === "channels" ||
    activeMode === "bitplane" ||
    activeMode === "edges" ||
    activeMode === "clone" ||
    activeMode === "levels" ||
    showHistogram ||
    showLoupe;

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

  // Lazy JPEG Ghost multi-quality sweep (JPEG only, bounded <= 512px)
  useEffect(() => {
    if (activeMode !== "ghost" || !isJpeg || ghostSweep !== null || ghostError !== null) return;

    const controller = new AbortController();
    let active = true;

    void computeJpegGhostSweep(blob, {
      qualities: DEFAULT_JPEG_GHOST_QUALITIES,
      signal: controller.signal,
    })
      .then((sweep) => {
        if (!active || controller.signal.aborted) return;
        setGhostSweep(sweep);
        setGhostError(null);
        const initialQ = sweep.mostUnevenQuality ?? sweep.frames[0]?.quality ?? 75;
        setGhostQuality(initialQ);
      })
      .catch((error: unknown) => {
        if (!active || controller.signal.aborted) return;
        setGhostError(
          error instanceof Error && error.message
            ? error.message
            : "JPEG Ghost sweep could not complete in this browser.",
        );
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [activeMode, blob, ghostError, ghostSweep, isJpeg]);

  // Render JPEG Ghost frames to CSP-safe blob URLs ONLY while in ghost mode; revoke all on switch/unmount
  useEffect(() => {
    if (
      activeMode !== "ghost" ||
      !ghostSweep ||
      !ghostSweep.isJpeg ||
      ghostSweep.frames.length === 0
    ) {
      return;
    }

    let cancelled = false;
    const createdUrls: string[] = [];

    void Promise.all(
      ghostSweep.frames.map(async (frame) => {
        const url = await rasterToObjectUrl(frame.diffRaster);
        return [frame.quality, url] as const;
      }),
    )
      .then((entries) => {
        if (cancelled) {
          for (const [, url] of entries) {
            URL.revokeObjectURL(url);
          }
          return;
        }
        const map: Record<number, string> = {};
        for (const [quality, url] of entries) {
          createdUrls.push(url);
          map[quality] = url;
        }
        setGhostFrameUrls(map);
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setGhostError(
          error instanceof Error && error.message
            ? error.message
            : "Could not render JPEG Ghost frames.",
        );
      });

    return () => {
      cancelled = true;
      for (const url of createdUrls) {
        URL.revokeObjectURL(url);
      }
      setGhostFrameUrls({});
    };
  }, [activeMode, ghostSweep]);

  // Play sweep animation timer (strictly respects prefers-reduced-motion)
  useEffect(() => {
    if (
      activeMode !== "ghost" ||
      !ghostPlaying ||
      prefersReducedMotion ||
      !ghostSweep ||
      ghostSweep.frames.length < 2
    ) {
      return;
    }

    const qualities = ghostSweep.frames.map((frame) => frame.quality);
    const timer = window.setInterval(() => {
      setGhostQuality((current) => {
        const idx = qualities.indexOf(current);
        return qualities[(idx + 1) % qualities.length] ?? qualities[0]!;
      });
    }, 650);

    return () => {
      window.clearInterval(timer);
    };
  }, [activeMode, ghostPlaying, ghostSweep, prefersReducedMotion]);

  const histogram = useMemo(() => {
    if (!showHistogram || !derivedRaster) return null;
    return computeChannelHistogram(derivedRaster);
  }, [derivedRaster, showHistogram]);

  const bitStats = useMemo(() => {
    if (activeMode !== "bitplane" || !derivedRaster) return null;
    return computeBitPlaneStats(derivedRaster, selectedBit, bitChannel);
  }, [activeMode, bitChannel, derivedRaster, selectedBit]);

  const sobelOutput = useMemo(() => {
    if (activeMode !== "edges" || edgesMode !== "magnitude" || !derivedRaster) return null;
    return computeSobelEdges(derivedRaster);
  }, [activeMode, derivedRaster, edgesMode]);

  const gradientRaster = useMemo(() => {
    if (activeMode !== "edges" || edgesMode !== "gradient" || !derivedRaster) return null;
    return computeLuminanceGradient(derivedRaster);
  }, [activeMode, derivedRaster, edgesMode]);

  const cloneOutput = useMemo(() => {
    if (activeMode !== "clone" || !derivedRaster) return null;
    return detectCloneRegions(derivedRaster, { sensitivity: cloneSensitivity });
  }, [activeMode, cloneSensitivity, derivedRaster]);

  const levelSweepRaster = useMemo(() => {
    if (activeMode !== "levels" || !derivedRaster) return null;
    return renderLevelSweep(derivedRaster, levelPosition, levelWidth);
  }, [activeMode, derivedRaster, levelPosition, levelWidth]);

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
    if (activeMode === "edges") {
      if (edgesMode === "gradient" && gradientRaster) {
        return { key: "edges:gradient", raster: gradientRaster };
      }
      if (sobelOutput) {
        return { key: "edges:sobel", raster: sobelOutput.raster };
      }
    }
    if (activeMode === "clone" && cloneOutput) {
      return { key: `clone:${cloneSensitivity}`, raster: cloneOutput.raster };
    }
    if (activeMode === "levels" && levelSweepRaster) {
      return { key: `levels:${levelPosition}:${levelWidth}`, raster: levelSweepRaster };
    }
    return null;
  }, [
    activeMode,
    bitChannel,
    boostChroma,
    cloneOutput,
    cloneSensitivity,
    derivedRaster,
    edgesMode,
    gradientRaster,
    levelPosition,
    levelSweepRaster,
    levelWidth,
    selectedBit,
    selectedChannel,
    sobelOutput,
  ]);

  // Render active derived lens buffer to a CSP-safe PNG object URL with strict revocation on switch/replace/unmount
  useEffect(() => {
    if (!derivedViewSpec) {
      if (derivedUrlRef.current) {
        URL.revokeObjectURL(derivedUrlRef.current);
        derivedUrlRef.current = null;
      }
      return;
    }

    let cancelled = false;
    const spec = derivedViewSpec;
    const modeForSpec = activeMode;

    void rasterToObjectUrl(spec.raster)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        const prevUrl = derivedUrlRef.current;
        derivedUrlRef.current = url;
        setDerivedMapEntry({ mode: modeForSpec, spec, url });
        if (prevUrl && prevUrl !== url) {
          URL.revokeObjectURL(prevUrl);
        }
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
    };
  }, [activeMode, derivedViewSpec]);

  const activeDerivedUrl =
    derivedViewSpec && derivedMapEntry && derivedMapEntry.mode === activeMode
      ? derivedMapEntry.url
      : null;

  const activeGhostUrl =
    activeMode === "ghost" && isJpeg ? (ghostFrameUrls[ghostQuality] ?? null) : null;

  const activeMapUrl = useMemo(() => {
    if (activeMode === "ghost") {
      return activeGhostUrl;
    }
    if (
      activeMode === "channels" ||
      activeMode === "bitplane" ||
      activeMode === "edges" ||
      activeMode === "clone" ||
      activeMode === "levels"
    ) {
      return activeDerivedUrl;
    }
    if (!result) return null;
    if (activeMode === "ela") return result.maps.elaUrl;
    if (activeMode === "noise") return result.maps.noiseUrl;
    if (activeMode === "fft") return result.maps.fftUrl;
    return null;
  }, [activeDerivedUrl, activeGhostUrl, activeMode, result]);

  const canSplit =
    phase === "ready" &&
    originalUrl !== null &&
    activeMapUrl !== null &&
    (activeMode === "ela" ||
      activeMode === "noise" ||
      activeMode === "channels" ||
      activeMode === "bitplane" ||
      activeMode === "edges" ||
      activeMode === "clone" ||
      activeMode === "ghost" ||
      activeMode === "levels" ||
      (activeMode === "fft" && fftCompareOriginal));

  const updateSplitFromClientX = useCallback(
    (clientX: number) => {
      const el = stageRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = Math.round(((clientX - rect.left) / rect.width) * 100);
      setSplit(Math.max(0, Math.min(100, pct)));
    },
    [setSplit],
  );

  const updateLoupeFromClient = useCallback(
    (clientX: number, clientY: number) => {
      const el = stageRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      setLoupePoint({
        x: clamp01((clientX - rect.left) / rect.width),
        y: clamp01((clientY - rect.top) / rect.height),
      });
    },
    [setLoupePoint],
  );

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
    if (activeMode === "edges") return edgesMode === "gradient" ? "Light Gradient" : "Edges";
    if (activeMode === "clone") return "Clone Detect";
    if (activeMode === "ghost") return isJpeg ? `Ghost Q${ghostQuality}` : "JPEG Ghost";
    if (activeMode === "levels") return `Levels ${levelPosition}`;
    return activeModeOption?.label ?? "Original";
  })();

  const activeModeLabel = (() => {
    if (activeMode === "channels") return `Channel ${selectedChannelMeta.label}`;
    if (activeMode === "bitplane") {
      const bitTag = selectedBit === 0 ? " (LSB)" : selectedBit === 7 ? " (MSB)" : "";
      return `Bit-Plane ${selectedBit}${bitTag}`;
    }
    if (activeMode === "edges") {
      return edgesMode === "gradient" ? "Light Gradient Direction" : "Sobel Edges";
    }
    if (activeMode === "clone") return "Clone Detect";
    if (activeMode === "ghost") return isJpeg ? `JPEG Ghost (Q${ghostQuality})` : "JPEG Ghost";
    if (activeMode === "levels") return "Level Sweep";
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
        edgesMode,
        cloneOutput,
        ghostSweep,
        ghostQuality,
        isJpeg,
        imageFormatLabel,
        levelPosition,
        levelWidth,
      )
    : null;

  const activeHonestNotes: LensHonestNotes | null = (() => {
    if (activeMode === "clone") return PRO_LENS_HONEST_NOTES.clone;
    if (activeMode === "ghost") return PRO_LENS_HONEST_NOTES.ghost;
    if (activeMode === "levels") return PRO_LENS_HONEST_NOTES.levels;
    if (activeMode === "edges" && edgesMode === "gradient") return PRO_LENS_HONEST_NOTES.gradient;
    return null;
  })();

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

  const levelLow = Math.max(0, Math.round(levelPosition - levelWidth / 2));
  const levelHigh = Math.min(255, Math.round(levelPosition + levelWidth / 2));

  const legendLow =
    activeMode === "channels" && selectedChannel === "cb"
      ? "Yellow (−)"
      : activeMode === "channels" && selectedChannel === "cr"
        ? "Green (−)"
        : activeMode === "edges" && edgesMode === "gradient"
          ? "0° Right · 90° Down"
          : activeMode === "levels"
            ? `≤ ${levelLow} (Black)`
            : guidance.legendLow;
  const legendHigh =
    activeMode === "channels" && selectedChannel === "cb"
      ? "Blue (+)"
      : activeMode === "channels" && selectedChannel === "cr"
        ? "Red (+)"
        : activeMode === "edges" && edgesMode === "gradient"
          ? "180° Left · 270° Up"
          : activeMode === "levels"
            ? `≥ ${levelHigh} (White)`
            : guidance.legendHigh;
  const legendClass =
    activeMode === "edges" && edgesMode === "gradient"
      ? "forensic-legend-gradient"
      : (guidance.legendClass ?? `forensic-legend-${activeMode}`);

  const activeAdvancedError = activeMode === "ghost" ? ghostError : derivedError;
  const isGhostDisabled = activeMode === "ghost" && !isJpeg;
  const isLoadingDerived =
    isAdvancedMode && !isGhostDisabled && !activeMapUrl && !activeAdvancedError;

  const ghostQualities = ghostSweep?.frames.map((frame) => frame.quality) ?? [
    ...DEFAULT_JPEG_GHOST_QUALITIES,
  ];
  const ghostMinQ = ghostQualities[0] ?? 45;
  const ghostMaxQ = ghostQualities[ghostQualities.length - 1] ?? 95;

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
                  onClick={() => selectViewMode(option.id)}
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
                onClick={() => selectViewMode("channels")}
              >
                Channels
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "bitplane"}
                onClick={() => selectViewMode("bitplane")}
              >
                Bit-Plane
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "edges"}
                onClick={() => selectViewMode("edges")}
              >
                Edges
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "clone"}
                onClick={() => selectViewMode("clone")}
              >
                Clone Detect
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                data-unavailable={!isJpeg ? "true" : undefined}
                aria-pressed={activeMode === "ghost"}
                onClick={() => selectViewMode("ghost")}
              >
                JPEG Ghost
              </button>
              <button
                type="button"
                className="forensic-pro-btn"
                aria-pressed={activeMode === "levels"}
                onClick={() => selectViewMode("levels")}
              >
                Level Sweep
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

          {/* Contextual sub-controls for Channels, Bit-Plane, Edges, Clone Detect, JPEG Ghost, or Level Sweep */}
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

          {activeMode === "edges" ? (
            <div className="forensic-sub-bar" role="group" aria-label="Edge lens mode">
              <div className="forensic-sub-group">
                <button
                  type="button"
                  className="forensic-sub-btn forensic-sub-btn-text"
                  aria-pressed={edgesMode === "magnitude"}
                  onClick={() => setEdgesMode("magnitude")}
                >
                  Edge Magnitude
                </button>
                <button
                  type="button"
                  className="forensic-sub-btn forensic-sub-btn-text"
                  aria-pressed={edgesMode === "gradient"}
                  onClick={() => setEdgesMode("gradient")}
                >
                  Light Gradient Direction
                </button>
              </div>
            </div>
          ) : null}

          {activeMode === "clone" ? (
            <div className="forensic-sub-bar" role="group" aria-label="Clone detection sensitivity">
              <div className="forensic-sub-labeled-group">
                <span className="forensic-sub-label">Sensitivity</span>
                <div className="forensic-sub-group">
                  {CLONE_SENSITIVITIES.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      className="forensic-sub-btn forensic-sub-btn-text"
                      aria-pressed={cloneSensitivity === opt.id}
                      onClick={() => setCloneSensitivity(opt.id)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
              {cloneOutput ? (
                <span className="forensic-sub-stat" role="status">
                  {cloneOutput.clusterCount}{" "}
                  {cloneOutput.clusterCount === 1 ? "cluster" : "clusters"} ·{" "}
                  {cloneOutput.matchedBlockPairs} pairs
                </span>
              ) : null}
            </div>
          ) : null}

          {activeMode === "ghost" ? (
            isJpeg ? (
              <div className="forensic-sub-bar forensic-sub-bar-stack">
                <div className="forensic-sub-slider-row">
                  <label htmlFor={ghostSliderId} className="forensic-sub-label">
                    JPEG Quality
                  </label>
                  <input
                    id={ghostSliderId}
                    type="range"
                    min={ghostMinQ}
                    max={ghostMaxQ}
                    step={10}
                    value={ghostQuality}
                    disabled={!ghostSweep}
                    aria-valuetext={`JPEG quality ${ghostQuality}`}
                    onChange={(event) => {
                      setGhostPlaying(false);
                      setGhostQuality(Number(event.target.value));
                    }}
                    className="forensic-sub-range"
                  />
                  <span className="forensic-sub-value">Q{ghostQuality}</span>
                </div>
                <div className="forensic-sub-actions">
                  <button
                    type="button"
                    className="forensic-sub-btn forensic-sub-btn-text"
                    disabled={!ghostSweep || ghostSweep.frames.length < 2 || prefersReducedMotion}
                    aria-pressed={ghostPlaying}
                    onClick={() => setGhostPlaying((playing) => !playing)}
                  >
                    {ghostPlaying ? "Pause sweep" : "Play sweep"}
                  </button>
                  {ghostSweep?.mostUnevenQuality !== null &&
                  ghostSweep?.mostUnevenQuality !== undefined ? (
                    <button
                      type="button"
                      className="forensic-sub-btn forensic-sub-btn-text forensic-ghost-uneven-btn"
                      aria-pressed={ghostQuality === ghostSweep.mostUnevenQuality}
                      onClick={() => {
                        setGhostPlaying(false);
                        setGhostQuality(ghostSweep.mostUnevenQuality!);
                      }}
                    >
                      Most uneven: Q{ghostSweep.mostUnevenQuality}
                    </button>
                  ) : null}
                  {prefersReducedMotion ? (
                    <span className="forensic-sub-note">
                      Reduced motion on — use slider to step manually.
                    </span>
                  ) : null}
                </div>
              </div>
            ) : (
              <div className="forensic-sub-bar forensic-ghost-disabled-note" role="status">
                <strong>JPEG files only:</strong>{" "}
                <span>
                  JPEG Ghost sweep is disabled for {imageFormatLabel} images because it compares
                  re-encoded JPEG compression tables.
                </span>
              </div>
            )
          ) : null}

          {activeMode === "levels" ? (
            <div
              className="forensic-sub-bar forensic-sub-bar-stack"
              role="group"
              aria-label="Level sweep controls"
            >
              <div className="forensic-sub-slider-row">
                <label htmlFor={levelPosId} className="forensic-sub-label">
                  Position
                </label>
                <input
                  id={levelPosId}
                  type="range"
                  min={0}
                  max={255}
                  step={1}
                  value={levelPosition}
                  aria-valuetext={`Center luminance ${levelPosition} (window ${levelLow} to ${levelHigh})`}
                  onChange={(event) => setLevelPosition(Number(event.target.value))}
                  className="forensic-sub-range"
                />
                <span className="forensic-sub-value">{levelPosition}</span>
              </div>
              <div className="forensic-sub-slider-row">
                <label htmlFor={levelWidthId} className="forensic-sub-label">
                  Width
                </label>
                <input
                  id={levelWidthId}
                  type="range"
                  min={16}
                  max={128}
                  step={1}
                  value={levelWidth}
                  aria-valuetext={`Window width ${levelWidth} levels`}
                  onChange={(event) => setLevelWidth(Number(event.target.value))}
                  className="forensic-sub-range"
                />
                <span className="forensic-sub-value">{levelWidth}</span>
              </div>
              <div className="forensic-sub-group" role="group" aria-label="Level sweep presets">
                {LEVEL_SWEEP_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    className="forensic-sub-btn forensic-sub-btn-text forensic-sub-btn-alt"
                    aria-pressed={levelPosition === preset.position && levelWidth === preset.width}
                    onClick={() => {
                      setLevelPosition(preset.position);
                      setLevelWidth(preset.width);
                    }}
                  >
                    {preset.label}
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
            ) : isGhostDisabled ? (
              <p className="forensic-stage-fallback" role="status">
                JPEG Ghost quality sweep only runs on JPEG images ({imageFormatLabel} detected).
                Switch to Compression (ELA), Clone Detect, or Level Sweep to inspect this image.
              </p>
            ) : isLoadingDerived ? (
              <div className="forensic-lab-status" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>Rendering {activeModeLabel} locally…</span>
              </div>
            ) : isAdvancedMode && activeAdvancedError ? (
              <p className="forensic-stage-fallback" role="alert">
                {activeAdvancedError}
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
            {activeMode !== "original" && !isGhostDisabled && legendLow && legendHigh ? (
              <div className="forensic-legend" aria-label={`${activeModeLabel} color scale`}>
                <span className="forensic-legend-low">{legendLow}</span>
                <span className={`forensic-legend-bar ${legendClass}`} />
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

          {/* Crisp "What this shows" & "What fools it" honest microcopy for Pro lenses */}
          {activeHonestNotes ? (
            <div className="forensic-lens-notes">
              <p>
                <strong>What this shows:</strong> {activeHonestNotes.whatThisShows}
              </p>
              <p>
                <strong>What fools it:</strong> {activeHonestNotes.whatFoolsIt}
              </p>
            </div>
          ) : null}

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
