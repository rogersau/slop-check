import type { ForensicContext } from "../analysis/forensicContext";
import type { EvidenceGuide } from "./evidenceGuide";
import { NEGATIVE_CAVEAT, type Headline } from "./headline";
import type { ReportInputMethod } from "./report";
import type {
  FusionRecaptureContext,
  FusionScreenshotContext,
  FusionVisualResult,
  SignalFusionSummary,
} from "./signalFusion";

export type PlainTone = "ai" | "verified" | "caution" | "neutral" | "warning";

export type ActionCardId =
  | "crop-screenshot"
  | "straighten-poster"
  | "run-visual-scan"
  | "run-deep-scan"
  | "messaging-stripped-tip"
  | "gps-privacy-scrubber"
  | "verify-source-tip";

export type ActionCardKind = "action" | "tip";

export type ActionCardEmphasis = "primary" | "secondary" | "caution";

export type SmartActionCard = {
  id: ActionCardId;
  kind: ActionCardKind;
  emphasis: ActionCardEmphasis;
  title: string;
  description: string;
  ctaLabel?: string;
  badge?: string;
};

export type PlainExplanationInput = {
  headline: Headline;
  evidence?: EvidenceGuide | null;
  fusion?: SignalFusionSummary | null;
  forensics?: ForensicContext | null;
  visualResult?: FusionVisualResult | null;
  recapture?: FusionRecaptureContext | null;
  screenshotCrop?: FusionScreenshotContext | null;
  posterQuadDetected?: boolean;
  canScrubMetadata?: boolean;
  visualRunning?: boolean;
  inputMethod?: ReportInputMethod;
};

export type PlainExplanation = {
  tone: PlainTone;
  badgeLabel: string;
  heading: string;
  meaning: string;
  whyBlankNote: string | null;
  caveat: string;
  requiresNegativeCaveat: boolean;
  actionCards: SmartActionCard[];
  suggestSpotterChecklist: boolean;
};

export type ChatSummaryInput = PlainExplanationInput & {
  scannedAt?: string | null;
};

function hasDeliveryClue(
  forensics: ForensicContext | null | undefined,
  id: "retina-screenshot" | "stripped-reencode",
): boolean {
  return Boolean(forensics?.deliveryClues.some((clue) => clue.id === id));
}

function buildWhyBlankNote(input: PlainExplanationInput): string | null {
  const { recapture, screenshotCrop, forensics, inputMethod } = input;
  if (recapture?.likelihoodTier === "likely-print-recapture") {
    return "Photos taken of a printed poster or page never carry the original file's digital labels.";
  }
  if (recapture?.surfaceClassification === "likely-screen") {
    return "Taking a photo of another screen removes the original picture's digital labels.";
  }
  if (screenshotCrop?.detected || hasDeliveryClue(forensics, "retina-screenshot")) {
    return "Screenshots don't keep the original photo's camera details or digital history.";
  }
  if (hasDeliveryClue(forensics, "stripped-reencode")) {
    return "Messaging apps, social media sites, and re-saving usually wipe out a picture's hidden details.";
  }
  if (inputMethod === "paste") {
    return "Pasting an image from your clipboard often removes its original file details.";
  }
  return null;
}

function buildActionCards(
  input: PlainExplanationInput,
  state: {
    isVerifiedAi: boolean;
    isNoSignals: boolean;
    isIncompleteOrRunning: boolean;
    hasVisualFlag: boolean;
  },
): SmartActionCard[] {
  const cards: SmartActionCard[] = [];
  const {
    recapture,
    screenshotCrop,
    posterQuadDetected = false,
    visualResult,
    visualRunning = false,
    forensics,
    canScrubMetadata = true,
    inputMethod,
  } = input;

  const isPrintRecapture =
    recapture?.likelihoodTier === "likely-print-recapture" ||
    recapture?.surfaceClassification === "likely-print";
  const isPossibleRecapture =
    isPrintRecapture || recapture?.likelihoodTier === "possible-print-or-screen";
  const isScreenshot = Boolean(screenshotCrop?.detected) && !isPrintRecapture;
  const hasGps = Boolean(forensics?.privacy.hasGps);
  const strippedClue =
    hasDeliveryClue(forensics, "stripped-reencode") ||
    hasDeliveryClue(forensics, "retina-screenshot") ||
    inputMethod === "paste" ||
    recapture?.surfaceClassification === "likely-screen";

  let primaryScanCovered = false;

  // 1. Capture-specific smart helper (printed poster or phone screenshot)
  if (!state.isVerifiedAi && !state.isIncompleteOrRunning) {
    if (isPossibleRecapture) {
      const autoReady =
        recapture?.likelihoodTier === "likely-print-recapture" && posterQuadDetected;
      cards.push({
        id: "straighten-poster",
        kind: "action",
        emphasis: !visualResult ? "primary" : "secondary",
        badge: autoReady ? "Recommended" : "Poster tool",
        title: autoReady ? "Straighten the printed poster & scan it" : "Photo of a printed poster?",
        description: autoReady
          ? "We spotted a printed poster. Straightening the edges and smoothing printer dots gives a clearer visual check on your device."
          : "Straighten the poster corners so we can scan just the artwork without the wall or background.",
        ctaLabel: autoReady
          ? "Auto-straighten & scan poster"
          : visualResult?.scanMode === "printed-poster"
            ? "Adjust corners & re-scan"
            : "Straighten poster & scan",
      });
      if (!visualResult) primaryScanCovered = true;
    } else if (isScreenshot) {
      cards.push({
        id: "crop-screenshot",
        kind: "action",
        emphasis: !visualResult ? "primary" : "secondary",
        badge: "Recommended",
        title: visualResult ? "Adjust the screenshot crop" : "Crop out the phone bars & scan",
        description:
          "App bars, captions, and borders can distract visual checks. Trimming them on a temporary copy keeps your original file untouched.",
        ctaLabel: visualResult ? "Adjust crop & re-scan" : "Auto-crop & scan with AI",
      });
      if (!visualResult) primaryScanCovered = true;
    }
  }

  // 2. Primary Visual AI Scan OR Deep Scan second opinion
  if (!state.isVerifiedAi && !state.isIncompleteOrRunning && !visualRunning) {
    if (!visualResult && !primaryScanCovered) {
      cards.push({
        id: "run-visual-scan",
        kind: "action",
        emphasis: "primary",
        badge: "Recommended",
        title: state.isNoSignals
          ? "Look closer at the picture with AI"
          : "Get a visual AI clue on your device",
        description: state.isNoSignals
          ? "No digital labels were left in this file. Run a private on-device scan to look for visual AI patterns — nothing leaves your device."
          : "Run a private on-device scan to look for visual AI patterns in the picture itself. Nothing leaves your device.",
        ctaLabel: "Scan pixels with AI",
      });
    } else if (visualResult && visualResult.scanTier !== "deep") {
      cards.push({
        id: "run-deep-scan",
        kind: "action",
        emphasis: visualResult.verdict === "inconclusive" ? "primary" : "secondary",
        badge: "Second opinion",
        title: "Try Deep Scan for a second AI opinion",
        description:
          "Runs two independent visual models together on your device to double-check tricky or borderline pictures. Stays completely private.",
        ctaLabel: "Run Deep Scan",
      });
    }
  }

  // 3. GPS privacy alert / scrubber card (high user-safety priority)
  if (hasGps) {
    cards.push({
      id: "gps-privacy-scrubber",
      kind: canScrubMetadata ? "action" : "tip",
      emphasis: "caution",
      badge: "Privacy alert",
      title: "Your location is saved inside this photo",
      description:
        "Hidden location tags are stored in this file (kept hidden here). Save a clean copy with those details removed before sharing it online.",
      ...(canScrubMetadata ? { ctaLabel: "Save clean copy (location removed)" } : {}),
    });
  }

  // 4. Messaging-app / screenshot stripped tip when file provenance is missing
  if (
    !state.isVerifiedAi &&
    !state.hasVisualFlag &&
    (state.isNoSignals || input.headline.kind === "unverified-credentials") &&
    strippedClue
  ) {
    const isShotTip = isScreenshot || hasDeliveryClue(forensics, "retina-screenshot");
    const isPasteTip = inputMethod === "paste";
    cards.push({
      id: "messaging-stripped-tip",
      kind: "tip",
      emphasis: "secondary",
      badge: "Tip",
      title: "Ask for the original file if you can",
      description: isShotTip
        ? "Screenshots drop original camera details and labels. Saving the original image file instead of taking a screenshot gives a fuller check."
        : isPasteTip
          ? "Pasting can strip hidden details. Save the picture to your device and choose that file directly for the fullest check."
          : "WhatsApp, social apps, and text messages usually wipe out a photo's original details. Sending it as a file or document keeps more clues intact.",
    });
  }

  // 5. Fallback source-verification tip when no other card applies (guarantees 1–3 cards)
  if (cards.length === 0) {
    cards.push({
      id: "verify-source-tip",
      kind: "tip",
      emphasis: "secondary",
      badge: "Good habit",
      title: "Double-check who shared it and why",
      description: state.isVerifiedAi
        ? "A digital AI label confirms AI was used on the file, but always consider the caption and context before passing it along."
        : "No automated tool can confirm whether a real-world story is true. Check trusted news sources or ask the sender where the picture came from.",
    });
  }

  // Always keep GPS privacy alert within the 3-card cap if more than 3 candidates exist.
  if (cards.length <= 3) return cards;
  const gpsCard = cards.find((card) => card.id === "gps-privacy-scrubber");
  const topThree = cards.slice(0, 3);
  if (gpsCard && !topThree.some((card) => card.id === "gps-privacy-scrubber")) {
    return [topThree[0]!, topThree[1]!, gpsCard];
  }
  return topThree;
}

/**
 * Produces a jargon-free Beginner ("Mum") explanation and 1–3 prioritized Smart
 * Action Cards from the current local + visual analysis state.
 */
export function buildPlainExplanation(input: PlainExplanationInput): PlainExplanation {
  const { headline, evidence, fusion, visualResult } = input;
  const isPosterScan = visualResult?.scanMode === "printed-poster";
  const visualStrong = visualResult?.verdict === "strong-ai-visual";
  const visualModerate = visualResult?.verdict === "moderate-ai-visual";
  const visualFlagged = visualStrong || visualModerate;

  const isVerifiedAi = fusion?.tier === "verified-ai" || headline.kind === "ai-provenance";
  const isConflicting = fusion?.tier === "conflicting" || headline.kind === "review";
  const isUntrustedCred =
    headline.kind === "credentials" && evidence?.kind === "untrusted-credentials";
  const isVerifiedCamera =
    !isConflicting &&
    !isUntrustedCred &&
    (fusion?.tier === "verified-camera" ||
      (headline.kind === "credentials" && evidence?.kind === "trusted-credentials"));
  const isIncomplete = headline.kind === "incomplete";
  const isRunning = isIncomplete && /running/i.test(headline.title);

  // 1. Verified AI provenance (signed credential or authoritative watermark)
  if (isVerifiedAi) {
    const isEdit = /edit/i.test(headline.title);
    const isSource = /source/i.test(headline.title);
    const badgeLabel = isEdit
      ? "Confirmed AI edit"
      : isSource
        ? "AI part included"
        : "Confirmed AI label";
    const heading = isEdit
      ? "AI was used to edit part of this picture"
      : isSource
        ? "Part of this picture came from AI"
        : "This picture carries a confirmed AI label";
    const meaning = isEdit
      ? "A trusted digital label attached to this file says AI changed part of the picture, though not necessarily all of it."
      : isSource
        ? "A trusted digital label says an AI-made piece was used in creating this picture, though the whole image may not be AI."
        : "A trusted digital label or maker's watermark attached to this file says AI was used to make it.";
    const caveat =
      "A confirmed label tells you what tool made or edited the file, not whether a story or caption about it is true.";
    return {
      tone: "ai",
      badgeLabel,
      heading,
      meaning,
      whyBlankNote: null,
      caveat,
      requiresNegativeCaveat: false,
      actionCards: buildActionCards(input, {
        isVerifiedAi: true,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: true,
      }),
      suggestSpotterChecklist: false,
    };
  }

  // 2. Conflicting signals (e.g. trusted camera signature vs AI visual/metadata clues)
  if (isConflicting) {
    const meaning =
      isPosterScan || input.recapture?.likelihoodTier === "likely-print-recapture"
        ? "A trusted camera signed the photo you took, while our visual scan noticed AI-like patterns in the printed poster inside it. Visual scans on photographed prints are less accurate than on original digital files."
        : "One check points to a camera photo while another points to AI clues. Look closely at where the picture came from before sharing it.";
    return {
      tone: "warning",
      badgeLabel: isPosterScan ? "Mixed signals · Poster" : "Mixed signals",
      heading: "Different checks disagree on this picture",
      meaning,
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: visualFlagged,
      }),
      suggestSpotterChecklist: true,
    };
  }

  // 3. Strong or moderate visual AI clues (on an unmarked file or alongside unsigned tags)
  if (visualFlagged) {
    const isStrong = visualStrong || fusion?.tier === "strong-ai-signals";
    const badgeLabel = isStrong
      ? isPosterScan
        ? "Strong visual clue · Poster"
        : "Strong AI clue"
      : isPosterScan
        ? "Possible clue · Poster"
        : "Possible AI clue";
    const heading = isStrong
      ? "Strong clues suggest AI may have been used"
      : "Some visual clues point to AI, but it isn't certain";
    const meaning = isPosterScan
      ? isStrong
        ? "There is no official digital label on this file, and our scan of the straightened printed artwork spotted strong AI-like patterns. Remember that scans on photographed prints are less accurate than on original digital files."
        : "Our scan of the straightened printed artwork noticed mild AI-like patterns. Scans on photographed prints are less accurate than on original digital files, so treat this as an early clue only."
      : isStrong
        ? "Our visual scan spotted strong AI-like patterns in the picture itself. Treat this as a strong clue rather than absolute proof — heavy filters or editing can occasionally look similar."
        : "Our visual scan noticed some AI-like patterns, though not strongly enough to be sure. Check where the picture came from or try Deep Scan for a second opinion.";
    return {
      tone: isStrong ? "ai" : "caution",
      badgeLabel,
      heading,
      meaning,
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: true,
      }),
      suggestSpotterChecklist: true,
    };
  }

  // 4. Unsigned / untrusted AI metadata clues (Layer 1/2)
  if (headline.kind === "ai-related") {
    const isStrong = fusion?.tier === "strong-ai-signals";
    return {
      tone: isStrong ? "ai" : "caution",
      badgeLabel: isStrong ? "Strong AI clue" : "Editable AI clue",
      heading: isStrong
        ? "Multiple clues point to AI involvement"
        : "File details mention an AI tool",
      meaning: isStrong
        ? "More than one local check pointed to AI involvement. These clues are helpful leads, though they aren't a verified digital signature."
        : "This file's saved details or an unverified tag mention an AI tool. Because file details can be edited or copied, treat this as a clue rather than final proof.",
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: false,
      }),
      suggestSpotterChecklist: true,
    };
  }

  // 5. Verified camera or trusted non-AI digital record
  if (isVerifiedCamera) {
    const isCamera = fusion?.tier === "verified-camera";
    return {
      tone: "verified",
      badgeLabel: isCamera ? "Verified camera record" : "Verified file record",
      heading: isCamera ? "Verified camera record found" : "Verified digital record found",
      meaning: isCamera
        ? "A trusted camera or app signed this photo when it was taken, and no AI labels were found. Keep in mind a real camera can still take a photo of a screen or printed poster."
        : "A trusted app signed this picture's editing record, and no AI labels were found. This confirms the record is intact, though it doesn't prove the scene itself wasn't staged or altered.",
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: false,
      }),
      suggestSpotterChecklist: false,
    };
  }

  // 6. Signed record whose signer is NOT on the trust list (MUST be amber/caution, NEVER green!)
  if (isUntrustedCred || headline.kind === "credentials") {
    return {
      tone: "caution",
      badgeLabel: "Signed, signer not verified",
      heading: "Digital stamp found, but we don't recognise who signed it",
      meaning:
        "This picture has a digital stamp attached, but the signer isn't on our trusted list. Treat it as background context rather than proof that the picture is genuine.",
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: false,
      }),
      suggestSpotterChecklist: true,
    };
  }

  // 7. Invalid or incomplete credentials
  if (headline.kind === "unverified-credentials") {
    return {
      tone: "caution",
      badgeLabel: "Record couldn't be verified",
      heading: "A digital record was found, but couldn't be confirmed",
      meaning:
        "This picture carries a digital history record, but it couldn't be confirmed. That often happens when an image is cropped or re-saved — it doesn't prove anyone tampered with it.",
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: false,
        hasVisualFlag: false,
      }),
      suggestSpotterChecklist: true,
    };
  }

  // 8. Checks still running or incomplete
  if (isIncomplete) {
    return {
      tone: "caution",
      badgeLabel: isRunning ? "Checking…" : "Checks didn't finish",
      heading: isRunning ? "Still checking this picture…" : "Some checks couldn't finish",
      meaning: isRunning
        ? "We're inspecting this picture right on your device. Findings will appear as each check finishes."
        : "Not all checks finished, so missing clues shouldn't be read as an all-clear. Try checking the file again.",
      whyBlankNote: null,
      caveat: NEGATIVE_CAVEAT,
      requiresNegativeCaveat: true,
      actionCards: buildActionCards(input, {
        isVerifiedAi: false,
        isNoSignals: false,
        isIncompleteOrRunning: true,
        hasVisualFlag: false,
      }),
      suggestSpotterChecklist: false,
    };
  }

  // 9. No signals found (with or without completed clean/inconclusive Visual AI scan)
  const whyBlankNote = buildWhyBlankNote(input);
  let badgeLabel = "No labels found";
  let heading = "No digital labels or tool tags in this file";
  let meaning =
    "This file doesn't carry a camera stamp or AI label. That's very common — most everyday photos, screenshots, and shared pictures have no tags left.";

  if (visualResult?.verdict === "inconclusive") {
    badgeLabel = isPosterScan ? "Uncertain · Poster" : "Uncertain";
    heading = "No clear answer from the checks we ran";
    meaning = isPosterScan
      ? "There are no digital labels on this file, and scanning the straightened printed artwork landed in the middle — photographed real prints and AI prints often overlap here."
      : "There are no digital labels in this file, and our visual scan couldn't tell either way. Real photos and AI pictures can look very similar to automated checks.";
  } else if (visualResult?.verdict === "no-strong-ai-visual") {
    badgeLabel = isPosterScan ? "No AI clues · Poster" : "No AI clues found";
    heading = "No AI labels or strong visual clues found";
    meaning = isPosterScan
      ? "No digital labels were found, and scanning the straightened printed artwork didn't spot strong AI patterns. Remember that scans of photographed prints are less accurate than original digital files."
      : "Neither the file details nor our on-device visual scan found strong AI clues. That's encouraging, though it still isn't proof a human made the picture.";
  }

  return {
    tone: "neutral",
    badgeLabel,
    heading,
    meaning,
    whyBlankNote,
    caveat: NEGATIVE_CAVEAT,
    requiresNegativeCaveat: true,
    actionCards: buildActionCards(input, {
      isVerifiedAi: false,
      isNoSignals: true,
      isIncompleteOrRunning: false,
      hasVisualFlag: false,
    }),
    suggestSpotterChecklist: true,
  };
}

function formatUtcDay(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return null;
  return parsed.toISOString().slice(0, 10);
}

/**
 * Produces a warm, 3–5 line plain-English summary ready to paste into WhatsApp
 * or family chat. Reflects Layer 4 visual scan results when run, preserves the
 * mandatory negative caveat when applicable, and excludes filenames, URLs, GPS,
 * prompts, 64-hex hashes, percentages, and technical jargon.
 */
export function buildChatSummary(input: ChatSummaryInput): string {
  const explanation = buildPlainExplanation(input);
  const lines: string[] = [`Slop Check result: ${explanation.heading}.`, explanation.meaning];

  if (explanation.whyBlankNote) {
    lines.push(explanation.whyBlankNote);
  }

  const utcDay = formatUtcDay(input.scannedAt);
  if (utcDay && lines.length < 4) {
    lines.push(`Checked privately on my device on ${utcDay} (UTC).`);
  }

  if (explanation.requiresNegativeCaveat) {
    lines.push(`Note: ${NEGATIVE_CAVEAT}`);
  } else {
    lines.push(`Note: ${explanation.caveat}`);
  }

  // Guarantee 3 to 5 lines cleanly.
  return lines.slice(0, 5).join("\n");
}
