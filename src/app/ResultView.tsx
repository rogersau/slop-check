import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { RasterBuffer } from "../analysis/pixelForensics";
import type { NormalizedCropRect } from "../analysis/screenshotCrop";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";
import type { VisualCropSource } from "../analysis/visualModel";
import type { RemoteCapabilities } from "../../shared/remote";
import type { CredentialValidation, Detection, Finding, FindingScope } from "../domain/analysis";
import { deriveCredentialChecks } from "../domain/credentialChecks";
import { deriveEvidenceGuide } from "../domain/evidenceGuide";
import { deriveGeneratorAttribution } from "../domain/generatorAttribution";
import {
  deriveHeadline,
  getHeadlineVerdictTone,
  summarizeCoverage,
  type VerdictTone,
} from "../domain/headline";
import { localEvidence } from "../domain/localEvidence";
import {
  buildChatSummary,
  buildPlainExplanation,
  type ActionCardId,
} from "../domain/plainExplainer";
import {
  buildMarkdownReport,
  buildReadableReport,
  buildSummaryText,
} from "../domain/readableReport";
import { deriveRecordedHistory } from "../domain/recordedHistory";
import { buildSanitisedReport } from "../domain/report";
import { hasRemoteConsent, type ScanState } from "../domain/scan";
import { fuseDetectionSignals, type FusionLayerId } from "../domain/signalFusion";
import { formatTechnicalDetails } from "../domain/technicalDetails";
import { ActionCards } from "./ActionCards";
import { AiSpotterChecklist } from "./AiSpotterChecklist";
import { CameraStoryCard } from "./CameraStoryCard";
import { ContainerExplorer } from "./ContainerExplorer";
import { CredentialChecks } from "./CredentialChecks";
import { EmbeddedThumbnailCard } from "./EmbeddedThumbnailCard";
import { EmptyDiagnostic } from "./EmptyDiagnostic";
import { ForensicLab } from "./ForensicLab";
import { ForensicLedger, toForensicSummaryView } from "./ForensicLedger";
import { GeneratorAttributionCard } from "./GeneratorAttributionCard";
import { ImageFingerprint } from "./ImageFingerprint";
import { ImageJourney } from "./ImageJourney";
import { ImagePreview } from "./ImagePreview";
import { MetadataTable } from "./MetadataTable";
import { PosterRectifyDrawer } from "./PosterRectifyDrawer";
import { PrivacyScrubberCard } from "./PrivacyScrubberCard";
import { RecordedHistory } from "./RecordedHistory";
import { ScreenshotCropDrawer } from "./ScreenshotCropDrawer";
import { SignalBreakdown } from "./SignalBreakdown";
import { TurnstileWidget } from "./TurnstileWidget";
import {
  usePixelForensicsController,
  useVisualScanController,
  type PixelForensicsController,
  type VisualScanController,
} from "./useDetectionLayers";
import { VerdictCardButton } from "./VerdictCardButton";
import { VisualModelPanel } from "./VisualModelPanel";
import {
  AlertIcon,
  CheckIcon,
  CopyIcon,
  DownloadIcon,
  EyeIcon,
  InfoIcon,
  LockIcon,
  PinIcon,
  RefreshIcon,
  ShieldIcon,
  SlidersIcon,
} from "./icons";
import "./App.css";

export type DetailMode = "simple" | "technical";
type ResultTab = "overview" | "privacy" | "guide" | "technical";

export type ResultViewProps = {
  state: ScanState;
  capabilities: RemoteCapabilities | null;
  capabilitiesLoading: boolean;
  offline?: boolean;
  detailMode?: DetailMode;
  onDetailModeChange?: (mode: DetailMode) => void;
  pixelController?: PixelForensicsController;
  visualController?: VisualScanController;
  onRefreshCapabilities: () => void;
  onReset: () => void;
  onRetryLocal: () => void;
  onRemoteConsent: (checkerId: string, policyVersion: string, consent: boolean) => void;
  onRunRemote: (providerId: string, turnstileToken?: string) => void;
  onCancelRemote: () => void;
};

const DETECTION_LABELS: Record<Detection, string> = {
  detected: "Found",
  not_detected: "Not found",
  inconclusive: "Unclear",
};

const VALIDATION_LABELS: Record<CredentialValidation, string> = {
  trusted: "Signature and signer verified",
  valid_untrusted: "Valid signature; signer not trusted",
  invalid: "Failed verification",
  not_present: "No record found",
  incomplete: "Couldn't complete",
  not_applicable: "Not applicable",
};

const TECHNIQUE_LABELS: Record<string, string> = {
  c2pa: "Signed record",
  "c2pa.actions": "Signed history",
  "png-text": "Text stored in file",
  exif: "Camera/app details",
  xmp: "Editing / IPTC details",
  synthid: "Invisible watermark (SynthID)",
  "google-verify-ai": "Statistical AI detection (Google Verify AI)",
  "sd-dwtdct": "Open watermark (Stable Diffusion DwtDct)",
  "stealth-pnginfo": "Hidden pixel metadata (Stealth PNG Info)",
  "metadata-coverage": "Metadata coverage",
};

function techniqueLabel(technique: string): string {
  return TECHNIQUE_LABELS[technique] ?? technique;
}

function fileTypeLabel(mime: string): string {
  if (mime === "image/png") return "PNG image";
  if (mime === "image/jpeg") return "JPEG image";
  if (mime === "image/webp") return "WebP image";
  if (mime === "image/avif") return "AVIF image";
  return mime;
}

const LIMIT_REASONS: Record<string, string> = {
  "field exceeds 1 MiB": "a detail was too large to read",
  "cumulative metadata exceeds 4 MiB": "the file's details were larger than we read",
  "entry limit reached": "there were more details than we read",
  "metadata chunk limit reached": "there were more file sections than we read",
  "metadata segment limit reached": "there were more file sections than we read",
  "XMP element limit reached": "the editing record contained too many entries",
  "XMP depth limit reached": "the editing record was nested too deeply to read safely",
  "XMP resource scope not established":
    "we couldn't confirm which image the editing record described",
};

const SCOPE_LABELS: Record<FindingScope, string> = {
  generation: "AI creation",
  edit: "Editing",
  ingredient: "Source image",
  capture: "Camera photo",
  unknown: "Unclear",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDimensions(width: number, height: number): string {
  return `${width.toLocaleString()} × ${height.toLocaleString()}`;
}

function sourceKindLabel(kind: string | undefined): string {
  if (kind === "example") return "Sample image · bundled";
  if (kind === "paste") return "Pasted image";
  if (kind === "url") return "Downloaded from a link";
  return "Your file";
}

function checkerLabel(finding: Finding): string {
  if (finding.technique === "google-verify-ai") return "Google Verify AI";
  if (finding.technique === "sd-dwtdct") return "Open AI watermark";
  if (finding.technique === "stealth-pnginfo") return "Hidden pixel metadata";
  if (finding.kind === "c2pa") return "Image history";
  if (finding.kind === "metadata") return "File details";
  if (finding.kind === "unknown") return "Unrecognised result";
  if (finding.kind === "watermark") return "AI watermark";
  return finding.kind;
}

export function ResultView({
  state,
  capabilities,
  capabilitiesLoading,
  offline = false,
  detailMode: controlledDetailMode,
  onDetailModeChange,
  pixelController: externalPixelController,
  visualController: externalVisualController,
  onRefreshCapabilities,
  onReset,
  onRetryLocal,
  onRemoteConsent,
  onRunRemote,
  onCancelRemote,
}: ResultViewProps) {
  const [uncontrolledDetailMode, setUncontrolledDetailMode] = useState<DetailMode>("simple");
  const detailMode = controlledDetailMode ?? uncontrolledDetailMode;
  const setDetailMode = useCallback(
    (next: DetailMode) => {
      if (onDetailModeChange) {
        onDetailModeChange(next);
      } else {
        setUncontrolledDetailMode(next);
      }
    },
    [onDetailModeChange],
  );

  const [simpleSubTabState, setSimpleSubTabState] = useState<{
    scanId: string | null;
    tab: "overview" | "privacy" | "guide";
  }>({ scanId: state.scanId, tab: "overview" });

  const simpleSubTab =
    simpleSubTabState.scanId === state.scanId ? simpleSubTabState.tab : "overview";
  const activeTab: ResultTab = detailMode === "technical" ? "technical" : simpleSubTab;

  const selectTab = useCallback(
    (tab: ResultTab) => {
      if (tab === "technical") {
        setDetailMode("technical");
      } else {
        setSimpleSubTabState({ scanId: state.scanId, tab });
        setDetailMode("simple");
      }
    },
    [setDetailMode, state.scanId],
  );

  const [labelDensity, setLabelDensity] = useState<"plain" | "full">("plain");
  const [activeLabSection, setActiveLabSection] = useState<string>("pixels");
  const [copyState, setCopyState] = useState<
    "idle" | "copied" | "copied-chat" | "copied-md" | "card-saved" | "manual"
  >("idle");
  const [manualSummary, setManualSummary] = useState("");
  const [findingPage, setFindingPage] = useState(0);
  const [turnstileToken, setTurnstileToken] = useState<string | null>(null);
  const [turnstileResetNonce, setTurnstileResetNonce] = useState(0);
  const [selectedRemoteProviderId, setSelectedRemoteProviderId] = useState<string | null>(null);
  const [posterDrawerState, setPosterDrawerState] = useState<{
    scanId: string | null;
    open: boolean;
  }>({ scanId: state.scanId, open: false });
  const [screenshotDrawerState, setScreenshotDrawerState] = useState<{
    scanId: string | null;
    open: boolean;
  }>({ scanId: state.scanId, open: false });

  const signalMatrixRef = useRef<HTMLDivElement>(null);
  const evidenceHeading = useRef<HTMLHeadingElement>(null);
  const fileFactsRef = useRef<HTMLElement>(null);
  const forensicLabRef = useRef<HTMLDivElement>(null);
  const visualPanelRef = useRef<HTMLDivElement>(null);
  const metadataAnchorRef = useRef<HTMLDivElement>(null);
  const reportsAnchorRef = useRef<HTMLDivElement>(null);
  const workbenchRef = useRef<HTMLDivElement>(null);
  const posterDrawerRef = useRef<HTMLDivElement>(null);
  const screenshotDrawerRef = useRef<HTMLDivElement>(null);
  const pendingScrollRef = useRef<FusionLayerId | null>(null);

  const { info, localCheck } = state;

  // Use hoisted session-cached L3/L4 controllers from App.tsx when provided,
  // with safe local fallbacks for standalone usage.
  const fallbackPixel = usePixelForensicsController(
    externalPixelController ? null : state.bytes,
    externalPixelController ? null : info,
    externalPixelController ? null : state.scanId,
    offline,
  );
  const fallbackVisual = useVisualScanController(
    externalVisualController ? null : state.bytes,
    externalVisualController ? null : state.scanId,
  );
  const pixelController = externalPixelController ?? fallbackPixel;
  const visualController = externalVisualController ?? fallbackVisual;

  const local =
    (localCheck && "local" in localCheck ? localCheck.local : null) ?? state.localProgress;
  const recapture = pixelController.result?.recapture ?? null;
  const posterQuad = pixelController.result?.posterQuad ?? null;
  const rawScreenshotCrop = pixelController.result?.screenshotCrop ?? null;
  const hasCameraExif = Boolean(local?.forensics?.camera);
  const screenshotCrop =
    rawScreenshotCrop?.detected &&
    !hasCameraExif &&
    recapture?.likelihoodTier !== "likely-print-recapture"
      ? rawScreenshotCrop
      : null;

  const posterDrawerOpen = posterDrawerState.scanId === state.scanId && posterDrawerState.open;
  const screenshotDrawerOpen =
    screenshotDrawerState.scanId === state.scanId && screenshotDrawerState.open;

  const setPosterDrawerOpen = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      setPosterDrawerState((prev) => {
        const currentOpen = prev.scanId === state.scanId ? prev.open : false;
        const resolved = typeof next === "function" ? next(currentOpen) : next;
        return { scanId: state.scanId, open: resolved };
      });
    },
    [state.scanId],
  );

  const setScreenshotDrawerOpen = useCallback(
    (next: boolean | ((prev: boolean) => boolean)) => {
      setScreenshotDrawerState((prev) => {
        const currentOpen = prev.scanId === state.scanId ? prev.open : false;
        const resolved = typeof next === "function" ? next(currentOpen) : next;
        return { scanId: state.scanId, open: resolved };
      });
    },
    [state.scanId],
  );

  const handleOpenPosterDrawer = useCallback(() => {
    setScreenshotDrawerOpen(false);
    setPosterDrawerOpen(true);
    requestAnimationFrame(() => {
      const behavior: ScrollBehavior =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth";
      posterDrawerRef.current?.scrollIntoView({ behavior, block: "nearest" });
    });
  }, [setPosterDrawerOpen, setScreenshotDrawerOpen]);

  const handleTogglePosterDrawer = useCallback(() => {
    if (posterDrawerOpen) {
      setPosterDrawerOpen(false);
    } else {
      handleOpenPosterDrawer();
    }
  }, [handleOpenPosterDrawer, posterDrawerOpen, setPosterDrawerOpen]);

  const handleOpenScreenshotDrawer = useCallback(() => {
    setPosterDrawerOpen(false);
    setScreenshotDrawerOpen(true);
    requestAnimationFrame(() => {
      const behavior: ScrollBehavior =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth";
      screenshotDrawerRef.current?.scrollIntoView({ behavior, block: "nearest" });
    });
  }, [setPosterDrawerOpen, setScreenshotDrawerOpen]);

  const handleToggleScreenshotDrawer = useCallback(() => {
    if (screenshotDrawerOpen) {
      setScreenshotDrawerOpen(false);
    } else {
      handleOpenScreenshotDrawer();
    }
  }, [handleOpenScreenshotDrawer, screenshotDrawerOpen, setScreenshotDrawerOpen]);

  const handleOpenPrivacyScrubber = useCallback(() => {
    selectTab("privacy");
    requestAnimationFrame(() => {
      const behavior: ScrollBehavior =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth";
      workbenchRef.current?.scrollIntoView({ behavior, block: "start" });
    });
  }, [selectTab]);

  const scrollToElement = useCallback((el: HTMLElement | null) => {
    if (!el) return;
    const behavior: ScrollBehavior =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth";
    el.scrollIntoView({ behavior, block: "start" });
  }, []);

  const canAutoStraightenPoster =
    recapture?.likelihoodTier === "likely-print-recapture" && Boolean(posterQuad?.detected);

  const runVisualWithTier = useCallback(
    (scanTier: "standard" | "deep" = "standard") => {
      const tierOpt = scanTier === "deep" ? { scanTier: "deep" as const } : {};
      if (canAutoStraightenPoster && posterQuad) {
        visualController.run({
          ...tierOpt,
          scanMode: "printed-poster",
          posterQuad: posterQuad.artworkQuad ?? posterQuad.quad,
          autoTrimArtwork: !posterQuad.artworkQuad,
          descreen: Boolean(recapture && recapture.metrics.halftone.rosetteScore >= 0.45),
        });
        return;
      }
      if (recapture?.likelihoodTier === "likely-print-recapture") {
        visualController.run({ ...tierOpt, scanMode: "printed-poster" });
        return;
      }
      if (screenshotCrop) {
        visualController.run({
          ...tierOpt,
          cropRect: screenshotCrop.cropRect,
          cropSource: "auto-screenshot",
        });
        return;
      }
      visualController.run(scanTier === "deep" ? { scanTier: "deep" } : undefined);
    },
    [canAutoStraightenPoster, posterQuad, recapture, screenshotCrop, visualController],
  );

  const defaultVisualRun = useCallback(() => {
    runVisualWithTier("standard");
  }, [runVisualWithTier]);

  const deepVisualRun = useCallback(() => {
    runVisualWithTier("deep");
  }, [runVisualWithTier]);

  const handleScanRectifiedPoster = useCallback(
    (rectified: RasterBuffer, options: { descreen: boolean }) => {
      setPosterDrawerOpen(false);
      visualController.run({
        scanMode: "printed-poster",
        rectifiedBuffer: rectified,
        descreen: options.descreen,
      });
    },
    [setPosterDrawerOpen, visualController],
  );

  const handleScanCroppedScreenshot = useCallback(
    (cropRect: NormalizedCropRect, source: VisualCropSource) => {
      setScreenshotDrawerOpen(false);
      visualController.run({
        cropRect,
        cropSource: source,
      });
    },
    [setScreenshotDrawerOpen, visualController],
  );

  const handleScanFullScreenshot = useCallback(() => {
    setScreenshotDrawerOpen(false);
    visualController.run();
  }, [setScreenshotDrawerOpen, visualController]);

  const scrollToLayer = useCallback((layerId: FusionLayerId) => {
    const behavior: ScrollBehavior =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth";
    if (layerId === "pixel-forensics") {
      forensicLabRef.current?.scrollIntoView({ behavior, block: "start" });
      return;
    }
    if (layerId === "visual-model") {
      visualPanelRef.current?.scrollIntoView({ behavior, block: "start" });
      visualPanelRef.current?.querySelector<HTMLButtonElement>(".button-primary")?.focus({
        preventScroll: true,
      });
      return;
    }
    evidenceHeading.current?.scrollIntoView({ behavior, block: "start" });
    evidenceHeading.current?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    if (detailMode === "technical" && pendingScrollRef.current) {
      const target = pendingScrollRef.current;
      pendingScrollRef.current = null;
      requestAnimationFrame(() => scrollToLayer(target));
    }
  }, [detailMode, scrollToLayer]);

  const handleInspectLayer = useCallback(
    (layerId: FusionLayerId) => {
      if (detailMode !== "technical") {
        pendingScrollRef.current = layerId;
        setDetailMode("technical");
        return;
      }
      scrollToLayer(layerId);
    },
    [detailMode, scrollToLayer, setDetailMode],
  );

  const checking = state.status === "analyzing";
  const technical = useMemo(
    () =>
      formatTechnicalDetails(
        local ?? {
          status: localCheck?.status,
          code: localCheck && "code" in localCheck ? localCheck.code : null,
          message: localCheck && "message" in localCheck ? localCheck.message : null,
        },
      ),
    [local, localCheck],
  );
  const history = useMemo(() => (local?.c2pa ? deriveRecordedHistory(local.c2pa) : null), [local]);
  const forensicView = useMemo(() => toForensicSummaryView(local?.forensics), [local?.forensics]);
  const generatorAttribution = useMemo(
    () =>
      deriveGeneratorAttribution({
        c2pa: local?.c2pa,
        watermarks: local?.watermarks,
        metadata: local?.metadata,
        forensics: local?.forensics,
        remoteFindings: state.remote.findings,
        visualResult: visualController.result,
      }),
    [
      local?.c2pa,
      local?.watermarks,
      local?.metadata,
      local?.forensics,
      state.remote.findings,
      visualController.result,
    ],
  );
  const evidence = useMemo(
    () =>
      local
        ? localEvidence(local, capabilities, state.remote)
        : localCheck
          ? {
              outcomes: [
                {
                  checkerId: "local",
                  label: "Local checks",
                  status:
                    localCheck.status === "cancelled" ? ("cancelled" as const) : ("error" as const),
                  reasonCode: "The local checks could not complete.",
                  findings: [],
                },
              ],
              findings: [],
            }
          : null,
    [capabilities, local, localCheck, state.remote],
  );
  const availableRemoteCheckers = useMemo(
    () =>
      (capabilities?.checkers ?? []).filter(
        (checker) =>
          checker.kind === "remote" &&
          checker.available &&
          (checker.id === "openai-provenance" || checker.id === "google-watermark-check") &&
          capabilities?.consent.providers.some((provider) => provider.id === checker.id),
      ),
    [capabilities],
  );
  const remoteChecker = useMemo(() => {
    if (availableRemoteCheckers.length === 0) return undefined;
    if (selectedRemoteProviderId) {
      const explicit = availableRemoteCheckers.find((c) => c.id === selectedRemoteProviderId);
      if (explicit) return explicit;
    }
    if (state.remote.checkerId) {
      const active = availableRemoteCheckers.find((c) => c.id === state.remote.checkerId);
      if (active) return active;
    }
    return availableRemoteCheckers[0];
  }, [availableRemoteCheckers, selectedRemoteProviderId, state.remote.checkerId]);
  const findingCount = evidence?.findings.length ?? 0;
  const pageCount = Math.max(1, Math.ceil(findingCount / 20));
  const currentPage = Math.min(findingPage, pageCount - 1);
  function changeFindingPage(page: number) {
    setFindingPage(page);
    evidenceHeading.current?.focus();
  }
  const remoteProvider = remoteChecker
    ? capabilities?.consent.providers.find((provider) => provider.id === remoteChecker.id)
    : undefined;
  const remoteResultProvider = state.remote.checkerId
    ? capabilities?.consent.providers.find((provider) => provider.id === state.remote.checkerId)
    : undefined;
  const remoteMatchesSelected =
    remoteChecker !== undefined && state.remote.checkerId === remoteChecker.id;
  const activeRemoteStatus = remoteMatchesSelected ? state.remote.status : "idle";
  const remoteConsent =
    remoteChecker !== undefined &&
    hasRemoteConsent(state.remote, remoteChecker.id, capabilities?.consent.policyVersion ?? "");
  const turnstileRequired = capabilities?.turnstile?.required ?? false;
  const turnstileSiteKey = capabilities?.turnstile?.siteKey ?? null;
  const supportsRemoteFormat = info?.mime !== "image/avif";
  const canSendRemote =
    !offline &&
    supportsRemoteFormat &&
    remoteConsent &&
    state.remote.status !== "running" &&
    (!turnstileRequired || (turnstileSiteKey !== null && turnstileToken !== null));

  function handleSelectRemoteProvider(providerId: string) {
    if (state.remote.status === "running" || providerId === remoteChecker?.id) return;
    setSelectedRemoteProviderId(providerId);
    setTurnstileToken(null);
    setTurnstileResetNonce((current) => current + 1);
  }

  function handleRunRemote(providerId: string) {
    if (!canSendRemote) return;
    const token = turnstileToken ?? undefined;
    setTurnstileToken(null);
    setTurnstileResetNonce((current) => current + 1);
    onRunRemote(providerId, token);
  }

  const headline = useMemo(() => (evidence ? deriveHeadline(evidence.outcomes) : null), [evidence]);
  const guide = useMemo(
    () => (evidence ? deriveEvidenceGuide(evidence.outcomes) : null),
    [evidence],
  );
  const coverage = useMemo(
    () => (evidence ? summarizeCoverage(evidence.outcomes) : null),
    [evidence],
  );
  const fusionOutcomes = useMemo(
    () =>
      evidence
        ? evidence.outcomes.filter((outcome) => outcome.checkerId !== "local-watermarks")
        : [],
    [evidence],
  );
  const fusion = useMemo(
    () =>
      evidence
        ? fuseDetectionSignals({
            outcomes: fusionOutcomes,
            watermarks: local?.watermarks ?? null,
            jpegFingerprint: local?.forensics?.jpegFingerprint ?? null,
            pixelMetrics: pixelController.result?.metrics ?? null,
            recapture,
            screenshotContext: screenshotCrop,
            pixelError: pixelController.errorMessage,
            visualResult: visualController.result,
            visualError: visualController.errorMessage,
          })
        : null,
    [
      evidence,
      fusionOutcomes,
      local?.watermarks,
      local?.forensics?.jpegFingerprint,
      pixelController.result?.metrics,
      recapture,
      screenshotCrop,
      pixelController.errorMessage,
      visualController.result,
      visualController.errorMessage,
    ],
  );

  // Unify Sunny's top verdict when the empirically benchmarked Visual AI Model (Layer 4)
  // finds AI patterns, so Sunny never contradicts Layer 4 — without letting raw pixel
  // statistics (which also trigger on bokeh, smooth skies, or graphics) false-alarm clean photos.
  const unifiedVerdict = useMemo(() => {
    if (!headline) return null;
    const visualResult = visualController.result;
    const isPosterScan = visualResult?.scanMode === "printed-poster";
    const visualFoundAi =
      visualResult?.verdict === "strong-ai-visual" ||
      visualResult?.verdict === "moderate-ai-visual";

    if (
      visualFoundAi &&
      fusion &&
      headline.kind === "no-signals" &&
      (fusion.tier === "strong-ai-signals" || fusion.tier === "possible-ai-signals")
    ) {
      return {
        kind: "ai-related" as const,
        tone: "ai" as VerdictTone,
        title: fusion.title,
        detail: isPosterScan
          ? `${fusion.subtitle} Scanned the straightened printed artwork — accuracy is lower on photographed prints than on original digital files.`
          : fusion.subtitle,
        strength: "limited" as const,
        pillLabel: isPosterScan ? `${fusion.strengthLabel} · Poster scan` : fusion.strengthLabel,
        nextStep: isPosterScan
          ? "This scanned the straightened printed artwork. Visual checks on photographed prints are screening clues with lower accuracy than on original digital files — look for the original digital source if it matters."
          : "Visual and pixel checks are clues, not cryptographic proof. Look for the original source file if it matters.",
      };
    }
    if (
      visualResult?.verdict === "strong-ai-visual" &&
      fusion &&
      headline.kind === "credentials" &&
      fusion.tier === "conflicting"
    ) {
      return {
        kind: "review" as const,
        tone: "conflict" as VerdictTone,
        title: fusion.title,
        detail: isPosterScan
          ? `${fusion.subtitle} Accuracy is lower on photographed prints than on original digital files.`
          : fusion.subtitle,
        strength: "conflicting" as const,
        pillLabel: isPosterScan ? "Conflicting signals · Poster scan" : "Conflicting signals",
        nextStep: isPosterScan
          ? "Your camera signed the photo you took, while the straightened-artwork scan flagged visual AI clues (lower accuracy on photographed prints than on original digital files). Switch to Technical view to compare both."
          : "A verified camera record disagrees with the Visual AI scan. Switch to Technical view to compare both.",
      };
    }
    const baseTone = getHeadlineVerdictTone(headline);
    if (
      isPosterScan &&
      visualResult &&
      (headline.kind === "no-signals" || headline.kind === "credentials")
    ) {
      const posterSuffix =
        visualResult.verdict === "inconclusive"
          ? " The straightened printed artwork scan was inconclusive — scores in this band overlap between photographed real and AI prints, and accuracy is lower than on original digital files."
          : " No strong AI visual patterns were found in the straightened printed artwork — accuracy is lower on photographed prints than on original digital files, and this does not prove human authorship.";
      return {
        kind: headline.kind,
        tone: baseTone,
        title: headline.title,
        detail: `${headline.detail}${posterSuffix}`,
        strength: guide?.strength ?? "none",
        pillLabel: guide?.label ?? null,
        nextStep: guide?.nextStep ?? null,
      };
    }
    return {
      kind: headline.kind,
      tone: baseTone,
      title: headline.title,
      detail: headline.detail,
      strength: guide?.strength ?? "none",
      pillLabel: guide?.label ?? null,
      nextStep: guide?.nextStep ?? null,
    };
  }, [headline, fusion, guide, visualController.result]);

  const plainExplanationInput = useMemo(
    () =>
      headline
        ? {
            headline,
            evidence: guide,
            fusion,
            forensics: local?.forensics ?? null,
            visualResult: visualController.result,
            recapture,
            screenshotCrop,
            posterQuadDetected: Boolean(posterQuad?.detected),
            canScrubMetadata: Boolean(state.bytes),
            visualRunning: visualController.status === "running",
            inputMethod: state.source?.kind ?? ("file" as const),
          }
        : null,
    [
      fusion,
      guide,
      headline,
      local?.forensics,
      posterQuad?.detected,
      recapture,
      screenshotCrop,
      state.bytes,
      state.source?.kind,
      visualController.result,
      visualController.status,
    ],
  );

  const plainExplanation = useMemo(
    () => (plainExplanationInput ? buildPlainExplanation(plainExplanationInput) : null),
    [plainExplanationInput],
  );

  const verdictCardInput = useMemo(
    () =>
      plainExplanationInput && plainExplanation
        ? {
            explanationInput: plainExplanationInput,
            explanation: plainExplanation,
            fusion,
            scannedAt: state.startedAt,
          }
        : null,
    [fusion, plainExplanation, plainExplanationInput, state.startedAt],
  );

  const limitations = useMemo(() => {
    if (!local) return [];
    const list = [
      ...(local.c2paError ? [`The image history check failed: ${local.c2paError}`] : []),
      ...(local.c2pa?.limitations ?? []),
      ...(local.watermarks?.limitations ?? []),
      ...(local.metadataError ? [`The file details check failed: ${local.metadataError}`] : []),
      ...(local.metadata?.limitsHit.map(
        (reason) => `Some file details were skipped (${LIMIT_REASONS[reason] ?? reason}).`,
      ) ?? []),
      ...(local.metadata?.skippedReason
        ? [`Some file details couldn't be read (${local.metadata.skippedReason}).`]
        : []),
      ...state.remote.limitations,
      ...(state.hashError ? [state.hashError] : []),
    ];
    return [...new Set(list)];
  }, [local, state.remote.limitations, state.hashError]);

  function currentReport() {
    if (!evidence || !headline || !coverage) return null;
    return buildSanitisedReport({
      generatedAt: new Date(),
      scannedAt: state.startedAt,
      evidence: guide,
      signalSummary: fusion,
      checks: evidence.outcomes,
      inputMethod: state.source?.kind ?? "file",
      image: info
        ? {
            format: info.format,
            mime: info.mime,
            width: info.width,
            height: info.height,
            bytes: info.bytes,
          }
        : null,
      sha256: state.hashSha256,
      credentialChecks: local?.c2pa?.manifestPresent ? deriveCredentialChecks(local.c2pa) : [],
      history,
      headline,
      findings: evidence.findings,
      coverage,
      limitations,
      trustSnapshot: local?.c2pa?.trustSnapshot ?? {
        retrievedAt: TRUST_SNAPSHOT.retrievedAt,
        sha256: TRUST_SNAPSHOT.sha256,
      },
    });
  }

  function download(content: string, type: string, filename: string) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1_000);
  }

  function onDownloadReport() {
    const report = currentReport();
    if (report)
      download(
        `${JSON.stringify(report, null, 2)}\n`,
        "application/json",
        "slop-check-report.json",
      );
  }

  function onReadableReport() {
    const report = currentReport();
    if (report)
      download(buildReadableReport(report, fusion), "text/html", "slop-check-report.html");
  }

  async function onCopySummary() {
    const report = currentReport();
    if (!report) return;
    const text = buildSummaryText(report, fusion);
    try {
      await navigator.clipboard.writeText(text);
      setCopyState("copied");
    } catch {
      setManualSummary(text);
      setCopyState("manual");
    }
  }

  async function onCopyChatSummary() {
    if (!plainExplanationInput) return;
    const text = buildChatSummary({ ...plainExplanationInput, scannedAt: state.startedAt });
    try {
      await navigator.clipboard.writeText(text);
      setCopyState("copied-chat");
    } catch {
      setManualSummary(text);
      setCopyState("manual");
    }
  }

  async function onCopyMarkdown() {
    const report = currentReport();
    if (!report) return;
    const text = buildMarkdownReport(report, {
      signalSummary: fusion,
      forensics: local?.forensics ?? null,
    });
    try {
      await navigator.clipboard.writeText(text);
      setCopyState("copied-md");
    } catch {
      setManualSummary(text);
      setCopyState("manual");
    }
  }

  // Only show "Why is this blank?" when the unified verdict is still no-signals (never after Visual AI flags AI!).
  const deliveryClues =
    unifiedVerdict?.kind === "no-signals" && local?.forensics?.deliveryClues
      ? local.forensics.deliveryClues
      : [];

  const showTopVisualPrompt =
    !checking &&
    Boolean(state.bytes && state.scanId) &&
    visualController.result === null &&
    fusion?.tier !== "verified-ai";

  const showRecaptureBanner =
    !checking &&
    Boolean(state.bytes && state.scanId) &&
    recapture !== null &&
    (recapture.likelihoodTier === "likely-print-recapture" ||
      recapture.likelihoodTier === "possible-print-or-screen");

  const showScreenshotBanner =
    !checking &&
    Boolean(state.bytes && state.scanId) &&
    !showRecaptureBanner &&
    screenshotCrop !== null;

  // Keep Overview calm: show only the single highest-value follow-up action card
  // (e.g., Deep Scan second opinion or GPS alert — never a stacked wall of boxes).
  const overviewActionCards = useMemo(() => {
    if (!plainExplanation || checking) return [];
    const primaryInBubble = new Set<ActionCardId>([
      "run-visual-scan",
      "crop-screenshot",
      "straighten-poster",
      "messaging-stripped-tip",
      "verify-source-tip",
    ]);
    return plainExplanation.actionCards.filter((card) => !primaryInBubble.has(card.id)).slice(0, 2);
  }, [checking, plainExplanation]);

  const showSpotterHint =
    !checking &&
    (unifiedVerdict?.kind === "no-signals" ||
      fusion?.tier === "possible-ai-signals" ||
      Boolean(plainExplanation?.suggestSpotterChecklist));

  const screenshotTrimmedPct = screenshotCrop
    ? Math.round(screenshotCrop.removedAreaFraction * 100)
    : 0;
  const screenshotBannerChip =
    screenshotCrop?.layoutKind === "letterbox"
      ? "Letterbox bars detected"
      : "Phone screenshot detected";
  const screenshotBannerCopy =
    screenshotCrop?.layoutKind === "letterbox"
      ? `Found the image inside letterbox bars (${screenshotTrimmedPct}% border trimmed for the AI scan). Original bytes stay untouched.`
      : `Found the image inside your screenshot (${screenshotTrimmedPct}% app bars trimmed for the AI scan). Original bytes stay untouched.`;

  const halftoneDetected = Boolean(recapture && recapture.metrics.halftone.rosetteScore >= 0.45);
  const posterTrimmedPct =
    canAutoStraightenPoster && posterQuad?.artworkQuad && posterQuad.artworkTrimFraction
      ? Math.round(posterQuad.artworkTrimFraction * 100)
      : 0;

  const recaptureBannerChip =
    recapture?.surfaceClassification === "likely-screen"
      ? "Possible screen photo"
      : canAutoStraightenPoster
        ? "Printed poster detected"
        : recapture?.likelihoodTier === "likely-print-recapture"
          ? "Printed surface detected"
          : recapture?.surfaceClassification === "likely-print"
            ? "Possible printed poster"
            : "Possible print or screen photo";

  const recaptureBannerCopy =
    recapture?.surfaceClassification === "likely-screen"
      ? "This looks like a photo of a screen. Photographing a display strips digital signatures and watermarks, so missing tags are expected — if it’s a printed poster instead, you can straighten and scan the artwork."
      : canAutoStraightenPoster
        ? posterTrimmedPct > 0
          ? `Found the printed poster and isolated its inner artwork (${posterTrimmedPct}% border/text trimmed for the AI scan). Printing strips digital signatures and watermarks, so missing tags are expected.`
          : "Found the printed poster edges — the AI scan will automatically straighten the poster and reduce print dots. Printing strips digital signatures and watermarks, so missing tags are expected."
        : recapture?.surfaceClassification === "likely-print"
          ? "This looks like a photo of a printed poster. Printing strips digital signatures and watermarks, so missing tags are expected."
          : "This looks like a photo of a printed poster or screen. Printing strips digital signatures and watermarks, so missing tags are expected.";

  const showCompactVisualCard =
    detailMode === "simple" &&
    Boolean(state.bytes && state.scanId) &&
    (visualController.result !== null ||
      visualController.status === "error" ||
      (visualController.status === "running" && !showTopVisualPrompt));

  const hasGpsTag = Boolean(local?.forensics?.privacy.hasGps);

  const remoteCheckSection =
    local && !checking && remoteChecker && remoteProvider ? (
      <section className="remote-check" aria-labelledby="remote-check-heading">
        <h4 id="remote-check-heading">Run additional checks</h4>
        {availableRemoteCheckers.length > 1 ? (
          <div className="remote-provider-picker" role="group" aria-label="Choose remote provider">
            {availableRemoteCheckers.map((checker) => {
              const def = capabilities?.consent.providers.find((p) => p.id === checker.id);
              const selected = checker.id === remoteChecker.id;
              return (
                <button
                  key={checker.id}
                  type="button"
                  className={selected ? "button-primary button-small" : "button button-small"}
                  aria-pressed={selected}
                  disabled={state.remote.status === "running"}
                  onClick={() => handleSelectRemoteProvider(checker.id)}
                >
                  {def?.label ?? checker.id}
                </button>
              );
            })}
          </div>
        ) : null}
        <p>Check the original image with {remoteProvider.label} for its provenance signals.</p>
        {offline ? (
          <p className="turnstile-note" role="status">
            Unavailable offline. Local checks still work.
          </p>
        ) : !supportsRemoteFormat ? (
          <p className="turnstile-note" role="status">
            {remoteProvider.label} supports JPEG, PNG, and WebP only. Local checks still ran on this
            AVIF.
          </p>
        ) : (
          <>
            <label className="remote-consent">
              <input
                type="checkbox"
                aria-describedby="remote-disclosure"
                checked={remoteConsent}
                disabled={state.remote.status === "running"}
                onChange={(event) =>
                  onRemoteConsent(
                    remoteChecker.id,
                    capabilities?.consent.policyVersion ?? "",
                    event.target.checked,
                  )
                }
              />
              <span>Allow {remoteProvider.label} to check this image</span>
            </label>
            <p id="remote-disclosure" className="remote-disclosure">
              {remoteProvider.disclosure}
            </p>
            {turnstileRequired &&
            remoteConsent &&
            activeRemoteStatus !== "running" &&
            activeRemoteStatus !== "completed" ? (
              turnstileSiteKey ? (
                <TurnstileWidget
                  siteKey={turnstileSiteKey}
                  resetNonce={turnstileResetNonce}
                  onToken={setTurnstileToken}
                />
              ) : (
                <p className="turnstile-note" role="alert">
                  Human verification is not configured for this deployment. Additional checks are
                  unavailable.
                </p>
              )
            ) : null}
            {activeRemoteStatus === "running" ? (
              <div className="remote-status" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>Checking with {remoteProvider.label}…</span>
                <button type="button" className="button-quiet" onClick={onCancelRemote}>
                  Cancel
                </button>
              </div>
            ) : null}
            {activeRemoteStatus === "error" ? (
              <div className="remote-error" role="alert">
                <span>
                  {state.remote.message ?? "The additional check could not be completed."}
                </span>
                <button
                  type="button"
                  className="button"
                  disabled={!canSendRemote}
                  onClick={() => handleRunRemote(remoteChecker.id)}
                >
                  Try again
                </button>
              </div>
            ) : null}
            {activeRemoteStatus === "cancelled" ? (
              <p className="remote-status" role="status">
                The additional check was cancelled.
              </p>
            ) : null}
            {activeRemoteStatus === "completed" ? (
              <p className="remote-status" role="status">
                Additional check complete.
              </p>
            ) : null}
            {activeRemoteStatus !== "running" &&
            activeRemoteStatus !== "completed" &&
            activeRemoteStatus !== "error" ? (
              <button
                type="button"
                className="button-primary"
                disabled={!canSendRemote}
                onClick={() => handleRunRemote(remoteChecker.id)}
              >
                Send to {remoteProvider.label} and check
              </button>
            ) : null}
          </>
        )}
      </section>
    ) : null;

  const primaryGenerator = generatorAttribution.entries[0] ?? null;
  const aiToolRowNote =
    generatorAttribution.status === "attributed-verified" && primaryGenerator
      ? `${primaryGenerator.toolName} · verified in signed record`
      : generatorAttribution.status === "attributed-clue" && primaryGenerator
        ? `${primaryGenerator.toolName} · stated in an unsigned tag`
        : generatorAttribution.status === "unknown-unmarked"
          ? "Unknown — pixels can't tell us which tool"
          : "None stated in the file";
  const aiToolRowKind: "proof" | "clue" | "none" =
    generatorAttribution.status === "attributed-verified"
      ? "proof"
      : generatorAttribution.status === "attributed-clue"
        ? "clue"
        : "none";
  const aiToolRowLabel =
    aiToolRowKind === "proof" ? "Proof" : aiToolRowKind === "clue" ? "Clue" : "None";

  const fullLabelRows: Array<{ label: string; value: string; mono?: boolean }> = [];
  if (state.hashSha256) {
    fullLabelRows.push({ label: "SHA-256", value: state.hashSha256, mono: true });
  }
  if (info) {
    const cb = local?.forensics?.containerBlocks;
    const blockNames = cb
      ? [
          cb.hasExif ? "EXIF" : null,
          cb.hasXmp ? "XMP" : null,
          cb.hasIptc ? "IPTC" : null,
          cb.hasIcc ? "ICC" : null,
          cb.hasPngText ? "PNG text" : null,
          local?.c2pa?.manifestPresent ? "C2PA" : null,
        ].filter((name): name is string => name !== null)
      : [];
    const blocks = blockNames.length > 0 ? ` · ${blockNames.join(", ")}` : "";
    fullLabelRows.push({
      label: "Container",
      value: `${fileTypeLabel(info.mime)} · ${formatDimensions(info.width, info.height)} · ${formatBytes(info.bytes)}${blocks}`,
    });
  }
  if (local?.forensics?.camera) {
    const camParts = [local.forensics.camera.make, local.forensics.camera.model]
      .filter(Boolean)
      .join(" ");
    if (camParts) {
      fullLabelRows.push({ label: "Camera (editable)", value: camParts });
    }
  }
  if (local?.c2pa?.manifestPresent) {
    const signerLabel =
      local.c2pa.signature?.issuer ?? local.c2pa.signature?.commonName ?? "Signed record";
    const signerText =
      local.c2pa.validationState === "Trusted"
        ? `${signerLabel} — verified on trust list`
        : local.c2pa.validationState === "Valid"
          ? `${signerLabel} — outside the trust list`
          : "Signature validation failed";
    fullLabelRows.push({ label: "Signer", value: signerText });
  } else {
    fullLabelRows.push({ label: "Signer", value: "None attached" });
  }

  const extraNutritionRows = (
    <>
      <div className="pf-fact-row pf-extra-row">
        <div className="pf-fact-main">
          <span className="pf-row-name">AI tool named</span>
          <p className="pf-row-note">{aiToolRowNote}</p>
        </div>
        <div className="pf-fact-val">
          <span className="pf-str" data-k={aiToolRowKind}>
            {aiToolRowLabel}
          </span>
        </div>
      </div>
      <div className="pf-fact-row pf-extra-row">
        <div className="pf-fact-main">
          <span className="pf-row-name">Location tag</span>
          <div className="pf-fact-sub">
            <p className="pf-row-note">
              {hasGpsTag
                ? "GPS coordinates stored inside this file (kept hidden until revealed)."
                : "None in this file"}
            </p>
            {hasGpsTag ? (
              <button
                type="button"
                className="signal-action-link"
                onClick={() => selectTab("privacy")}
              >
                Reveal or strip
              </button>
            ) : null}
          </div>
        </div>
        <div className="pf-fact-val">
          <span className="pf-str" data-k={hasGpsTag ? "record" : "none"}>
            {hasGpsTag ? "Found" : "None"}
          </span>
        </div>
      </div>
    </>
  );

  const inlineFullBlock =
    labelDensity === "full" && fullLabelRows.length > 0 ? (
      <div className="pf-full-block" aria-label="Full provenance label details">
        {fullLabelRows.map((row) => (
          <div key={row.label} className="pf-fact-row pf-full-row">
            <div className="pf-fact-main">
              <span className="pf-row-name">{row.label}</span>
              <p className={`pf-row-note${row.mono ? " pf-mono" : ""}`}>{row.value}</p>
            </div>
          </div>
        ))}
      </div>
    ) : null;

  return (
    <article
      className="result"
      data-scan-id={state.scanId ?? undefined}
      data-outcome={state.status}
      data-detail-mode={detailMode}
    >
      {/* Provenance Facts: Taped Specimen (left) + Filled Nutrition Label (right) */}
      <div className="sunny-reply pf-res-grid">
        <div className="sunny-friend pf-res-left">
          <figure className="result-photo-card pf-specimen">
            <span className="pf-tape" aria-hidden="true" />
            {state.previewUrl && info ? (
              <ImagePreview src={state.previewUrl} width={info.width} height={info.height} />
            ) : (
              <p className="preview-skipped">Preview skipped (large image) — checks still ran.</p>
            )}
            {info ? (
              <figcaption className="result-photo-meta">
                <span>{info.format.toUpperCase()}</span>
                <span aria-hidden="true">·</span>
                <span>{formatDimensions(info.width, info.height)}</span>
                <span aria-hidden="true">·</span>
                <span>{formatBytes(info.bytes)}</span>
              </figcaption>
            ) : null}
          </figure>
          <p className="pf-orig-note">
            <b>Original bytes, untouched.</b> Every check reads the exact file you gave us. The
            picture above is only a preview.
          </p>
          {!checking &&
          Boolean(state.bytes && state.scanId) &&
          (!showRecaptureBanner || !showScreenshotBanner) ? (
            <div className="sunny-helper-chips pf-specimen-helpers">
              {!showScreenshotBanner ? (
                <button
                  type="button"
                  className="sunny-poster-link"
                  aria-expanded={screenshotDrawerOpen}
                  onClick={handleToggleScreenshotDrawer}
                >
                  {visualController.result?.croppedRegion
                    ? "Adjust screenshot crop"
                    : "Crop screenshot?"}
                </button>
              ) : null}
              {!showRecaptureBanner ? (
                <button
                  type="button"
                  className="sunny-poster-link"
                  aria-expanded={posterDrawerOpen}
                  onClick={handleTogglePosterDrawer}
                >
                  {posterQuad?.detected
                    ? "Printed poster? (corners found)"
                    : visualController.result?.scanMode === "printed-poster"
                      ? "Adjust poster corners"
                      : "Photo of a printed poster?"}
                </button>
              ) : null}
            </div>
          ) : null}
        </div>

        {unifiedVerdict ? (
          <div
            className={`sunny-speech pf-label-sheet headline headline-${unifiedVerdict.kind}`}
            data-tone={unifiedVerdict.tone}
          >
            {!checking ? (
              <span className="visually-hidden" role="status" aria-live="polite">
                {unifiedVerdict.title}. {unifiedVerdict.detail}
              </span>
            ) : null}
            <div className="pf-lbl-head">
              <h2 className="pf-lbl-h">Provenance Facts</h2>
              <div className="pf-density" role="group" aria-label="Label detail">
                <button
                  type="button"
                  aria-pressed={labelDensity === "plain"}
                  onClick={() => setLabelDensity("plain")}
                >
                  Plain
                </button>
                <button
                  type="button"
                  aria-pressed={labelDensity === "full"}
                  onClick={() => setLabelDensity("full")}
                >
                  Full label
                </button>
              </div>
            </div>
            <div className="pf-lbl-serving">
              <b>Serving</b>{" "}
              <span className="source-label">{sourceKindLabel(state.source?.kind)}</span>
              {info ? (
                <>
                  {" "}
                  · {info.format.toUpperCase()} · {formatDimensions(info.width, info.height)} ·{" "}
                  {formatBytes(info.bytes)}
                </>
              ) : null}
            </div>
            <div className="pf-rule-xl" aria-hidden="true" />

            <div className="pf-answer">
              <div className="speech-meta pf-answer-k">
                <i className="pf-tone-sq" aria-hidden="true" />
                <span className="pf-answer-kicker">The answer</span>
                {unifiedVerdict.pillLabel ? (
                  <span
                    className="verdict-pill"
                    data-kind={unifiedVerdict.kind}
                    data-tone={unifiedVerdict.tone}
                  >
                    {unifiedVerdict.tone === "verified" ? (
                      <CheckIcon className="verdict-pill-icon" />
                    ) : unifiedVerdict.tone === "ai" ||
                      unifiedVerdict.tone === "conflict" ||
                      unifiedVerdict.tone === "caution" ? (
                      <AlertIcon className="verdict-pill-icon" />
                    ) : (
                      <InfoIcon className="verdict-pill-icon" />
                    )}
                    <span>{unifiedVerdict.pillLabel}</span>
                  </span>
                ) : null}
              </div>
              <h3>
                <mark>{unifiedVerdict.title}</mark>
              </h3>
              <p className="speech-answer">{unifiedVerdict.detail}</p>
            </div>

            {unifiedVerdict.pillLabel && unifiedVerdict.nextStep ? (
              <>
                <div className="pf-rule-m" aria-hidden="true" />
                <div
                  className="evidence-guide evidence-guide-inline pf-todo"
                  aria-label="Understanding this result"
                  data-strength={unifiedVerdict.strength}
                >
                  <span className="evidence-strength visually-hidden">
                    {unifiedVerdict.pillLabel}
                  </span>
                  <b>Do this</b>
                  <p className="evidence-next">{unifiedVerdict.nextStep}</p>
                </div>
              </>
            ) : null}

            {forensicView ? <ForensicLedger summary={forensicView} /> : null}

            {showTopVisualPrompt &&
            (visualController.status === "running" ||
              canAutoStraightenPoster ||
              showScreenshotBanner) ? (
              <div className="sunny-ai-cta pf-inline-cta">
                {visualController.status === "running" && visualController.progress ? (
                  <div className="sunny-ai-progress" role="status" aria-live="polite">
                    <div className="sunny-ai-progress-top">
                      <span>
                        {visualController.progress.detail || "Scanning pixels on your device…"}
                      </span>
                      <span>{visualController.progress.percent}%</span>
                    </div>
                    <div
                      className="visual-progress-track"
                      role="progressbar"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={visualController.progress.percent}
                      aria-label="Scanning image pixels on your device"
                    >
                      <div
                        className="visual-progress-fill"
                        style={{ width: `${visualController.progress.percent}%` }}
                      />
                    </div>
                    <button
                      type="button"
                      className="button-quiet sunny-ai-cancel"
                      onClick={visualController.cancel}
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <div className="sunny-ai-cta-main">
                    <p className="sunny-ai-cta-copy">
                      {canAutoStraightenPoster
                        ? posterTrimmedPct > 0
                          ? `Printed poster found — straightens artwork (${posterTrimmedPct}% border trimmed) before scanning on your device.`
                          : "Printed poster found — straightens and de-screens before scanning on your device."
                        : "Phone screenshot found — crops out app bars before scanning on your device."}
                    </p>
                    <button
                      type="button"
                      className="button-primary sunny-ai-cta-btn"
                      onClick={defaultVisualRun}
                    >
                      {canAutoStraightenPoster
                        ? "Auto-straighten & scan poster"
                        : "Auto-crop & scan with AI"}
                    </button>
                  </div>
                )}
              </div>
            ) : null}

            {fusion && activeTab === "overview" ? (
              <>
                <div className="pf-rule-xl" aria-hidden="true" />
                <SignalBreakdown
                  summary={fusion}
                  mode="simple"
                  variant="nutrition"
                  hasPrimaryVisualCta={Boolean(
                    showTopVisualPrompt && (canAutoStraightenPoster || showScreenshotBanner),
                  )}
                  hideBanner
                  showTrustLadder
                  extraRows={extraNutritionRows}
                  fullBlock={inlineFullBlock}
                  afterList={
                    showCompactVisualCard && state.bytes && state.scanId ? (
                      <VisualModelPanel
                        blob={state.bytes}
                        scanId={state.scanId}
                        compact
                        controller={visualController}
                        onRun={defaultVisualRun}
                        onRunDeep={deepVisualRun}
                      />
                    ) : null
                  }
                  pixelRunning={pixelController.phase === "running"}
                  visualRunning={visualController.status === "running"}
                  onRunPixelForensics={pixelController.trigger}
                  onRunVisualModel={defaultVisualRun}
                  onInspectLayer={handleInspectLayer}
                />
              </>
            ) : inlineFullBlock ? (
              <>
                <div className="pf-rule-m" aria-hidden="true" />
                {inlineFullBlock}
              </>
            ) : null}
          </div>
        ) : null}
      </div>

      {showRecaptureBanner ? (
        <aside
          className="recapture-banner"
          aria-label="Printed poster or screen capture notice"
          data-recapture-tier={recapture.likelihoodTier}
          data-surface={recapture.surfaceClassification}
        >
          <div className="recapture-banner-body">
            <span className="recapture-banner-chip">{recaptureBannerChip}</span>
            <p className="recapture-banner-copy">{recaptureBannerCopy}</p>
          </div>
          <button
            type="button"
            className={
              posterDrawerOpen || canAutoStraightenPoster
                ? "button button-small recapture-banner-btn"
                : "button-primary recapture-banner-btn"
            }
            aria-expanded={posterDrawerOpen}
            onClick={handleTogglePosterDrawer}
          >
            {posterDrawerOpen
              ? "Hide poster tool"
              : canAutoStraightenPoster
                ? "Adjust corners"
                : "Straighten poster & scan artwork"}
          </button>
        </aside>
      ) : null}

      {showScreenshotBanner && screenshotCrop ? (
        <aside
          className="screenshot-banner"
          aria-label="Phone screenshot auto-crop notice"
          data-layout-kind={screenshotCrop.layoutKind}
          data-chrome-theme={screenshotCrop.chromeTheme}
        >
          <div className="screenshot-banner-body">
            <span className="screenshot-banner-chip">{screenshotBannerChip}</span>
            <p className="screenshot-banner-copy">{screenshotBannerCopy}</p>
          </div>
          <button
            type="button"
            className="button button-small screenshot-banner-btn"
            aria-expanded={screenshotDrawerOpen}
            onClick={handleToggleScreenshotDrawer}
          >
            {screenshotDrawerOpen ? "Hide crop tool" : "Adjust crop"}
          </button>
        </aside>
      ) : null}

      {screenshotDrawerOpen && state.bytes ? (
        <div ref={screenshotDrawerRef} className="poster-drawer-slot">
          <ScreenshotCropDrawer
            originalUrl={state.previewUrl}
            blob={state.bytes}
            imageWidth={info?.width}
            imageHeight={info?.height}
            detection={screenshotCrop}
            scanning={visualController.status === "running"}
            onScanCropped={handleScanCroppedScreenshot}
            onScanFullImage={handleScanFullScreenshot}
            onClose={() => setScreenshotDrawerOpen(false)}
          />
        </div>
      ) : null}

      {posterDrawerOpen && state.bytes ? (
        <div ref={posterDrawerRef} className="poster-drawer-slot">
          <PosterRectifyDrawer
            originalUrl={state.previewUrl}
            blob={state.bytes}
            initialQuad={posterQuad?.quad ?? null}
            initialArtworkQuad={posterQuad?.artworkQuad ?? null}
            artworkTrimFraction={posterQuad?.artworkTrimFraction ?? 0}
            quadDetected={posterQuad?.detected ?? false}
            recaptureLikelihood={recapture?.likelihoodTier ?? "none"}
            halftoneDetected={halftoneDetected}
            scanning={visualController.status === "running"}
            onScanRectified={handleScanRectifiedPoster}
            onClose={() => setPosterDrawerOpen(false)}
          />
        </div>
      ) : null}

      {state.source?.kind === "example" ? (
        <p className="sample-notice">
          <InfoIcon />
          Bundled sample — demonstrates local checks only.
        </p>
      ) : null}

      {/* Calm Action Bar — 2 clear primary buttons + quiet secondary exports */}
      <div className="actions">
        <div className="actions-primary">
          {!checking &&
          (state.failure || local?.c2paError || local?.metadataError || state.hashError) ? (
            <button type="button" className="button" onClick={onRetryLocal}>
              <RefreshIcon />
              Retry local checks
            </button>
          ) : null}
          <button type="button" className="button-primary" onClick={onReset}>
            <RefreshIcon />
            Check another image
          </button>
          {!checking && evidence && headline && coverage ? (
            <>
              <button type="button" className="button" onClick={onCopyChatSummary}>
                <CopyIcon />
                Copy for chat
              </button>
              {verdictCardInput ? (
                <VerdictCardButton
                  input={verdictCardInput}
                  label="Save card"
                  onSaved={() => setCopyState("card-saved")}
                />
              ) : null}
            </>
          ) : null}
        </div>
        {!checking && evidence && headline && coverage ? (
          <div className="actions-quiet" aria-label="More export options">
            <button type="button" className="action-subtle-btn" onClick={onCopySummary}>
              Copy summary
            </button>
            <button type="button" className="action-subtle-btn" onClick={onReadableReport}>
              <DownloadIcon />
              Save readable report
            </button>
          </div>
        ) : null}
      </div>

      {copyState === "copied" ? (
        <p className="copy-status" role="status">
          Summary copied (excludes image and fingerprint).
        </p>
      ) : null}
      {copyState === "copied-chat" ? (
        <p className="copy-status" role="status">
          Plain-English chat summary copied (excludes image, filename, GPS &amp; fingerprint).
        </p>
      ) : null}
      {copyState === "copied-md" ? (
        <p className="copy-status" role="status">
          Markdown copied (excludes image, filename, and GPS).
        </p>
      ) : null}
      {copyState === "card-saved" ? (
        <p className="copy-status" role="status">
          Summary card PNG saved (excludes photo, filename, GPS &amp; prompts).
        </p>
      ) : null}
      {copyState === "manual" ? (
        <div className="copy-fallback">
          <label htmlFor="manual-summary">Copy your result summary</label>
          <p>Clipboard unavailable. Select and copy below.</p>
          <textarea
            id="manual-summary"
            value={manualSummary}
            readOnly
            onFocus={(event) => event.target.select()}
            rows={8}
          />
          <button type="button" className="button" onClick={() => setCopyState("idle")}>
            Close summary
          </button>
        </div>
      ) : null}

      {/* Clean 4-Tab Workbench (Overview · Privacy & Clean · Spot AI Guide · Technical) */}
      <div ref={workbenchRef} className="sunny-details-stack">
        {fusion ? (
          <nav className="workbench-tabs" aria-label="Result sections">
            <button
              type="button"
              className="workbench-tab"
              aria-pressed={activeTab === "overview"}
              onClick={() => selectTab("overview")}
            >
              <ShieldIcon />
              <span>Overview</span>
            </button>
            {!checking && state.bytes ? (
              <button
                type="button"
                className="workbench-tab"
                aria-pressed={activeTab === "privacy"}
                onClick={() => selectTab("privacy")}
              >
                <LockIcon />
                <span>Privacy &amp; Clean</span>
                {hasGpsTag ? (
                  <span className="workbench-tab-badge" aria-label="Location tag found">
                    GPS
                  </span>
                ) : null}
              </button>
            ) : null}
            <button
              type="button"
              className="workbench-tab"
              aria-pressed={activeTab === "guide"}
              onClick={() => selectTab("guide")}
            >
              <EyeIcon />
              <span>Spot AI Guide</span>
            </button>
            <button
              type="button"
              className="workbench-tab"
              aria-pressed={activeTab === "technical"}
              onClick={() => selectTab("technical")}
            >
              <SlidersIcon />
              <span>Technical</span>
            </button>
          </nav>
        ) : null}

        {activeTab === "overview" ? (
          <div className="workbench-panel">
            <GeneratorAttributionCard attribution={generatorAttribution} compact />

            {!checking && local?.forensics?.camera ? (
              <CameraStoryCard
                forensics={local.forensics}
                metadata={local?.metadata}
                c2pa={local?.c2pa}
                compact
                onOpenPrivacy={() => selectTab("privacy")}
              />
            ) : null}

            {overviewActionCards.length > 0 ? (
              <ActionCards
                cards={overviewActionCards}
                hideHeading
                handlers={{
                  "run-visual-scan": defaultVisualRun,
                  "run-deep-scan": deepVisualRun,
                  "crop-screenshot": handleOpenScreenshotDrawer,
                  "straighten-poster": handleOpenPosterDrawer,
                  "gps-privacy-scrubber": handleOpenPrivacyScrubber,
                }}
                busyCardId={
                  visualController.status === "running"
                    ? visualController.result
                      ? "run-deep-scan"
                      : "run-visual-scan"
                    : null
                }
              />
            ) : null}

            {hasGpsTag && !overviewActionCards.some((c) => c.id === "gps-privacy-scrubber") ? (
              <div className="overview-nudge overview-nudge-warn">
                <PinIcon />
                <p>
                  <strong>GPS location tag found</strong> in this photo. Strip metadata before
                  sharing publicly.
                </p>
                <button
                  type="button"
                  className="button button-small"
                  onClick={() => selectTab("privacy")}
                >
                  Clean copy
                </button>
              </div>
            ) : null}

            {remoteCheckSection}

            <div className="overview-footer-links">
              {showSpotterHint ? (
                <button
                  type="button"
                  className="overview-link-btn"
                  onClick={() => selectTab("guide")}
                >
                  <EyeIcon />
                  <span>Not sure? Check with your own eyes (6-point guide) →</span>
                </button>
              ) : null}
              <button
                type="button"
                className="overview-link-btn"
                onClick={() => selectTab("technical")}
              >
                <SlidersIcon />
                <span>Open Forensic Lab, heatmaps &amp; raw evidence →</span>
              </button>
            </div>
          </div>
        ) : activeTab === "privacy" ? (
          <div className="workbench-panel">
            {!checking && state.bytes ? (
              <PrivacyScrubberCard
                blob={state.bytes}
                sourceMime={info?.mime}
                forensics={local?.forensics}
                metadata={local?.metadata}
                c2pa={local?.c2pa}
              />
            ) : (
              <p className="workbench-empty">Finish reading the image to inspect privacy tags.</p>
            )}
          </div>
        ) : activeTab === "guide" ? (
          <div className="workbench-panel">
            {deliveryClues.length > 0 ? (
              <EmptyDiagnostic clues={deliveryClues} detailMode="simple" />
            ) : (
              <section className="guide-context-card" aria-labelledby="guide-why-heading">
                <h4 id="guide-why-heading">Why digital tags are often missing</h4>
                <ul className="guide-context-list">
                  <li>
                    <strong>Social media &amp; messaging apps</strong> (WhatsApp, Messenger,
                    Instagram, Facebook, X) usually strip camera details and AI tags automatically.
                  </li>
                  <li>
                    <strong>Screenshots &amp; photos of screens</strong> create a brand-new image
                    file with none of the original history attached.
                  </li>
                  <li>
                    <strong>Tip:</strong> When tags are missing, run the free{" "}
                    <strong>Visual AI scan</strong> above and use the visual checklist below
                    together.
                  </li>
                </ul>
              </section>
            )}
            <AiSpotterChecklist defaultOpen scanId={state.scanId} />
          </div>
        ) : (
          <div className="workbench-panel workbench-panel-technical pf-lab-layout">
            <nav className="pf-lab-index" aria-label="Lab sheet sections">
              <div className="pf-lab-group">
                <p className="pf-lab-group-title">Look at the pixels</p>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "pixels"}
                  onClick={() => {
                    setActiveLabSection("pixels");
                    scrollToElement(forensicLabRef.current);
                  }}
                >
                  <span>01</span>
                  <span>Pixel Forensics</span>
                </button>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "visual"}
                  onClick={() => {
                    setActiveLabSection("visual");
                    scrollToElement(visualPanelRef.current);
                  }}
                >
                  <span>02</span>
                  <span>Visual AI &amp; Hotspots</span>
                </button>
              </div>
              <div className="pf-lab-group">
                <p className="pf-lab-group-title">Read the file</p>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "signals"}
                  onClick={() => {
                    setActiveLabSection("signals");
                    scrollToElement(signalMatrixRef.current);
                  }}
                >
                  <span>03</span>
                  <span>4-Layer Matrix</span>
                </button>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "evidence"}
                  onClick={() => {
                    setActiveLabSection("evidence");
                    scrollToElement(evidenceHeading.current);
                  }}
                >
                  <span>04</span>
                  <span>Evidence &amp; Coverage</span>
                </button>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "fingerprint"}
                  onClick={() => {
                    setActiveLabSection("fingerprint");
                    scrollToElement(fileFactsRef.current);
                  }}
                >
                  <span>05</span>
                  <span>Fingerprint &amp; pHash</span>
                </button>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "metadata"}
                  onClick={() => {
                    setActiveLabSection("metadata");
                    scrollToElement(metadataAnchorRef.current);
                  }}
                >
                  <span>06</span>
                  <span>Camera &amp; Metadata</span>
                </button>
                <button
                  type="button"
                  aria-pressed={activeLabSection === "raw"}
                  onClick={() => {
                    setActiveLabSection("raw");
                    scrollToElement(reportsAnchorRef.current);
                  }}
                >
                  <span>07</span>
                  <span>Structure &amp; Raw</span>
                </button>
              </div>
              <div className="pf-lab-group">
                <p className="pf-lab-group-title">Protect &amp; check</p>
                {!checking && state.bytes ? (
                  <button type="button" onClick={() => selectTab("privacy")}>
                    <span>08</span>
                    <span>Privacy &amp; Clean Copy</span>
                  </button>
                ) : null}
                <button type="button" onClick={() => selectTab("guide")}>
                  <span>09</span>
                  <span>Spot-AI Checklist</span>
                </button>
              </div>
            </nav>

            <div className="pf-lab-main">
              {fusion ? (
                <div ref={signalMatrixRef} className="detection-layer-anchor">
                  <SignalBreakdown
                    summary={fusion}
                    mode="technical"
                    hideBanner
                    showTrustLadder
                    pixelRunning={pixelController.phase === "running"}
                    visualRunning={visualController.status === "running"}
                    onRunPixelForensics={pixelController.trigger}
                    onRunVisualModel={defaultVisualRun}
                    onInspectLayer={handleInspectLayer}
                  />
                </div>
              ) : null}

              {state.bytes && info && state.scanId ? (
                <div
                  ref={forensicLabRef}
                  id="forensic-lab-section"
                  className="detection-layer-anchor"
                >
                  <ForensicLab
                    originalUrl={state.previewUrl}
                    blob={state.bytes}
                    info={info}
                    scanId={state.scanId}
                    controller={pixelController}
                    hideCaveat
                  />
                </div>
              ) : null}

              {state.bytes && state.scanId ? (
                <div ref={visualPanelRef} className="detection-layer-anchor">
                  <VisualModelPanel
                    blob={state.bytes}
                    scanId={state.scanId}
                    controller={visualController}
                    onRun={defaultVisualRun}
                    onRunDeep={deepVisualRun}
                  />
                </div>
              ) : null}

              <GeneratorAttributionCard attribution={generatorAttribution} />

              {evidence ? (
                <section className="evidence-section" aria-labelledby="evidence-heading">
                  <h4
                    id="evidence-heading"
                    ref={evidenceHeading}
                    tabIndex={-1}
                    aria-describedby={pageCount > 1 ? "evidence-page-status" : undefined}
                  >
                    The evidence behind this result
                  </h4>
                  <div className="findings">
                    {evidence.findings
                      .slice(currentPage * 20, (currentPage + 1) * 20)
                      .map((finding, index) => (
                        <div className="finding-card" key={currentPage * 20 + index}>
                          <div className="finding-top">
                            <h5>
                              {checkerLabel(finding)}
                              <span className="finding-location">
                                {state.remote.findings.includes(finding)
                                  ? `${remoteResultProvider?.label ?? remoteProvider?.label ?? "Provider"} · External`
                                  : "On your device"}
                              </span>
                            </h5>
                            <span className={`badge badge-${finding.detection}`}>
                              {DETECTION_LABELS[finding.detection]}
                            </span>
                          </div>
                          <p>{finding.summary}</p>
                          <details>
                            <summary>How this was checked</summary>
                            <dl className="finding-details">
                              <dt>Method</dt>
                              <dd>{techniqueLabel(finding.technique)}</dd>
                              <dt>Verification</dt>
                              <dd>{VALIDATION_LABELS[finding.validation]}</dd>
                              <dt>Applies to</dt>
                              <dd>{SCOPE_LABELS[finding.scope]}</dd>
                              {finding.issuer ? (
                                <>
                                  <dt>Named issuer</dt>
                                  <dd>{finding.issuer}</dd>
                                </>
                              ) : null}
                              {finding.fieldPath ? (
                                <>
                                  <dt>Evidence field</dt>
                                  <dd>
                                    <code>{finding.fieldPath}</code>
                                  </dd>
                                </>
                              ) : null}
                            </dl>
                          </details>
                        </div>
                      ))}
                    {evidence.findings.length === 0 ? (
                      <p className="empty-findings">No findings.</p>
                    ) : null}
                  </div>
                  {pageCount > 1 ? (
                    <nav className="evidence-pagination" aria-label="Evidence pages">
                      <button
                        type="button"
                        className="button"
                        disabled={currentPage === 0}
                        onClick={() => changeFindingPage(currentPage - 1)}
                      >
                        Previous findings
                      </button>
                      <span id="evidence-page-status" role="status">
                        Showing {currentPage * 20 + 1}–
                        {Math.min((currentPage + 1) * 20, findingCount)} of {findingCount} findings
                      </span>
                      <button
                        type="button"
                        className="button"
                        disabled={currentPage + 1 === pageCount}
                        onClick={() => changeFindingPage(currentPage + 1)}
                      >
                        Next findings
                      </button>
                    </nav>
                  ) : null}
                </section>
              ) : null}

              {coverage ? (
                <section className="coverage" aria-labelledby="coverage-heading">
                  <h4 id="coverage-heading">Check coverage</h4>
                  <ul>
                    {coverage.running?.map((label) => (
                      <li key={`running-${label}`} className="coverage-running">
                        <span className="spinner" aria-hidden="true" />
                        <span>{label}: checking…</span>
                      </li>
                    ))}
                    {coverage.completed.map((label) => (
                      <li key={`done-${label}`} className="coverage-completed">
                        <span className="coverage-dot" aria-hidden="true" />
                        <span>{label}: checked</span>
                      </li>
                    ))}
                    {coverage.failed.map((item) => (
                      <li key={`fail-${item.label}`} className="coverage-failed">
                        <span className="coverage-dot" aria-hidden="true" />
                        <span>
                          {item.label}: failed ({item.reason})
                        </span>
                      </li>
                    ))}
                    {coverage.unavailable.map((item) => (
                      <li key={`unavailable-${item.label}`} className="coverage-unavailable">
                        <span className="coverage-dot" aria-hidden="true" />
                        <span>
                          {item.label}:{" "}
                          {item.label === "Extra services" && capabilitiesLoading
                            ? "Checking availability…"
                            : item.reason}
                        </span>
                      </li>
                    ))}
                    {coverage.notRun.map((label) => (
                      <li key={`notrun-${label}`} className="coverage-notRun">
                        <span className="coverage-dot" aria-hidden="true" />
                        <span>{label}: not run</span>
                      </li>
                    ))}
                  </ul>
                  {capabilities === null ? (
                    <div className="availability-recovery">
                      <button
                        type="button"
                        className="button-quiet"
                        disabled={capabilitiesLoading || offline}
                        onClick={onRefreshCapabilities}
                      >
                        {capabilitiesLoading
                          ? "Checking service availability…"
                          : offline
                            ? "Unavailable offline"
                            : "Refresh service availability"}
                      </button>
                      <p>Checks availability only — never sends your image.</p>
                    </div>
                  ) : null}
                </section>
              ) : null}

              {info ? (
                <section ref={fileFactsRef} className="file-card" aria-label="About this file">
                  <dl className="image-facts">
                    <div>
                      <dt>File type</dt>
                      <dd>{fileTypeLabel(info.mime)}</dd>
                    </div>
                    <div>
                      <dt>Size in pixels</dt>
                      <dd>{formatDimensions(info.width, info.height)}</dd>
                    </div>
                    <div>
                      <dt>File size</dt>
                      <dd>{formatBytes(info.bytes)}</dd>
                    </div>
                    <div className="fingerprint">
                      <dt>Digital fingerprint</dt>
                      <dd>
                        <ImageFingerprint
                          hash={state.hashSha256}
                          unavailable={state.hashError !== null}
                          blob={state.bytes}
                        />
                      </dd>
                    </div>
                  </dl>
                </section>
              ) : null}

              <div
                ref={metadataAnchorRef}
                className="detection-layer-anchor workbench-section-stack"
              >
                {!checking && local?.forensics?.camera ? (
                  <CameraStoryCard
                    forensics={local.forensics}
                    metadata={local?.metadata}
                    c2pa={local?.c2pa}
                    onOpenPrivacy={() => selectTab("privacy")}
                  />
                ) : null}
                {!checking && (local?.c2pa || local?.forensics || local?.metadata) ? (
                  <ImageJourney
                    c2pa={local?.c2pa}
                    forensics={local?.forensics}
                    metadata={local?.metadata}
                    collapsible
                  />
                ) : null}
              </div>

              {!checking && (local?.forensics?.metadataInventory?.length ?? 0) > 0 ? (
                <MetadataTable
                  entries={local?.forensics?.metadataInventory ?? []}
                  blob={state.bytes}
                />
              ) : null}

              {!checking && state.bytes && local?.forensics?.hasEmbeddedThumbnail ? (
                <EmbeddedThumbnailCard
                  blob={state.bytes}
                  hasEmbeddedThumbnail={local.forensics.hasEmbeddedThumbnail}
                />
              ) : null}

              {remoteCheckSection}

              <div ref={reportsAnchorRef} className="sunny-accordions detection-layer-anchor">
                {local?.c2pa?.manifestPresent ? <CredentialChecks report={local.c2pa} /> : null}
                {history ? <RecordedHistory history={history} /> : null}
                {!checking && state.bytes ? <ContainerExplorer blob={state.bytes} /> : null}
                {local || localCheck?.status !== "completed" ? (
                  <details className="technical-details">
                    <summary>Technical details</summary>
                    {technical.truncated ? (
                      <p className="technical-truncated">
                        Truncated for display. Evidence results are unchanged.
                      </p>
                    ) : null}
                    <pre>{technical.text}</pre>
                  </details>
                ) : null}
                {limitations.length > 0 ? (
                  <details className="technical-details">
                    <summary>Limits of these checks ({limitations.length})</summary>
                    <ul className="limitations">
                      {limitations.map((limitation, index) => (
                        <li key={index}>{limitation}</li>
                      ))}
                    </ul>
                  </details>
                ) : null}
                {!checking && evidence && headline && coverage ? (
                  <details className="export-details">
                    <summary>Report options</summary>
                    <p>Exports exclude the image, filename, GPS, and prompts.</p>
                    <div className="export-actions">
                      <button type="button" className="button" onClick={onDownloadReport}>
                        <DownloadIcon />
                        Download report
                      </button>
                      <button type="button" className="button" onClick={onCopyMarkdown}>
                        Copy Markdown card
                      </button>
                    </div>
                  </details>
                ) : null}
              </div>
            </div>
          </div>
        )}
      </div>
    </article>
  );
}
