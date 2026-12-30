import {
  h,
  svg,
  clear,
  formatBytes,
  formatNumber,
  humanEnum,
  badge,
  downloadText,
  downloadBytes,
  copyText,
  setStatus,
} from "./dom.js";
import { icon } from "./icons.js";
import { headlineKindKebab, NEGATIVE_CAVEAT } from "./session.js";
import { renderPrivacyTab } from "./privacy.js";
import { mountForensics } from "./forensics.js";
import { openPosterDrawer, openScreenshotDrawer } from "./drawers.js";
import { renderSpotterChecklist } from "./spotter.js";
import {
  mountVisualModelPanel,
  getVisualScanState,
  subscribeVisualState,
  triggerVisualScan,
  cancelVisualScan,
} from "./visual-model.js";

const TABS = [
  { id: "overview", label: "Overview", icon: "shield" },
  { id: "privacy", label: "Privacy & Clean", icon: "lock" },
  { id: "guide", label: "Spot AI Guide", icon: "eye" },
  { id: "technical", label: "Technical", icon: "sliders" },
];

const AI_TOOL_RE =
  /midjourney|dall[- ]?e|stable\s*diffusion|comfyui|automatic1111|invokeai|novelai|firefly|imagen|flux|ideogram|leonardo|krea|recraft|sora|runway|bing image|copilot|chatgpt|openai|gemini|grok|aurora/i;
const EDIT_TOOL_RE =
  /photoshop|lightroom|gimp|affinity|pixelmator|capture\s*one|darktable|snapseed|canva|figma|illustrator|apple photos|preview|procreate|paint|krita|davinci/i;

const FINDINGS_PER_PAGE = 20;

const C2PA_ACTION_LABELS = {
  "c2pa.created": "Image created",
  "c2pa.opened": "Existing image opened",
  "c2pa.edited": "Content edited",
  "c2pa.cropped": "Image cropped",
  "c2pa.resized": "Image resized",
  "c2pa.resized.proportional": "Image resized proportionally",
  "c2pa.orientation": "Orientation changed",
  "c2pa.converted": "File format converted",
  "c2pa.repackaged": "File container changed",
  "c2pa.transcoded": "Image encoding changed",
  "c2pa.placed": "Source material added",
  "c2pa.removed": "Source material removed",
  "c2pa.deleted": "Content removed",
  "c2pa.drawing": "Drawing tools used",
  "c2pa.addedText": "Text added",
  "c2pa.adjustedColor": "Colour adjusted",
  "c2pa.color_adjustments": "Colour adjusted",
  "c2pa.filtered": "Appearance filter applied",
  "c2pa.enhanced": "Image enhanced",
  "c2pa.edited.metadata": "File metadata edited",
  "c2pa.published": "Image published",
  "c2pa.redacted": "An earlier assertion redacted",
  "c2pa.watermarked": "Watermark insertion declared",
  "c2pa.watermarked.bound": "Watermark insertion declared",
  "c2pa.watermarked.unbound": "Watermark insertion declared",
};

const CONTAINER_KIND_META = {
  header: { label: "Header", order: 0 },
  metadata: { label: "Metadata", order: 1 },
  credentials: { label: "Credentials / C2PA", order: 2 },
  image: { label: "Image data", order: 3 },
  marker: { label: "Markers", order: 4 },
  trailer: { label: "Trailer", order: 5 },
  unknown: { label: "Other", order: 6 },
};

const smartFlowCache = new WeakMap();

function getSmartFlowState(item) {
  let st = smartFlowCache.get(item);
  if (!st) {
    st = {
      screenshotChecked: false,
      screenshotCrop: null,
      posterChecked: false,
      posterQuad: null,
    };
    smartFlowCache.set(item, st);
  }
  return st;
}

function extractCaptureContext(report) {
  const layers = Array.isArray(report?.signal_fusion?.layers) ? report.signal_fusion.layers : [];
  const pixelLayer = layers.find((l) => l && l.id === "PixelForensics");
  const detailRows = Array.isArray(pixelLayer?.detail_rows) ? pixelLayer.detail_rows : [];
  const mediumRow = detailRows.find((r) => r && r.label === "Capture medium");
  const clues = Array.isArray(report?.forensic_context?.delivery_clues)
    ? report.forensic_context.delivery_clues
    : [];

  let recapture = null;
  let screenshotHint = false;

  if (mediumRow) {
    const tech = String(mediumRow.tech || "");
    const status = String(mediumRow.status || "");
    if (/recapture/i.test(tech) || /print|screen/i.test(status)) {
      const isLikelyPrint = /likely print/i.test(status);
      const surface = /screen/i.test(tech) || /screen/i.test(status)
        ? /print/i.test(status)
          ? "ambiguous-print-or-screen"
          : "likely-screen"
        : /print/i.test(tech) || /print/i.test(status)
          ? "likely-print"
          : "ambiguous-print-or-screen";
      recapture = {
        likelihoodTier: isLikelyPrint ? "likely-print-recapture" : "possible-print-or-screen",
        surfaceClassification: surface,
        note: mediumRow.note || "",
      };
    } else if (/screenshot|letterbox/i.test(tech) || /ui bars|screenshot/i.test(status)) {
      screenshotHint = true;
    }
  }

  if (!recapture) {
    const pfIndicators = Array.isArray(report?.pixel_forensics?.indicators)
      ? report.pixel_forensics.indicators
      : [];
    const rcInd = pfIndicators.find(
      (ind) => ind && /recapture|halftone/i.test(String(ind.id || "")) && ind.status === "Elevated",
    );
    if (rcInd) {
      recapture = {
        likelihoodTier: "possible-print-or-screen",
        surfaceClassification: "likely-print",
        note: rcInd.summary || "",
      };
    }
  }

  if (clues.some((c) => c && (c.id === "retina-screenshot" || c.id === "screenshot"))) {
    screenshotHint = true;
  }

  return { recapture, screenshotHint, deliveryClues: clues };
}

function isRemoteEnabled(capabilities) {
  if (!capabilities || typeof capabilities !== "object") return false;
  if (capabilities.remote_enabled === true) return true;
  if (Array.isArray(capabilities.providers) && capabilities.providers.some((p) => p && p.available)) {
    return true;
  }
  return false;
}

function buildVerdictCardSvg(ctx, item) {
  const visualResult = getVisualScanState(item).result;
  if (visualResult && ctx && ctx.wasm && typeof ctx.wasm.verdictCardSvgWithVisual === "function") {
    try {
      const visualPayload = {
        verdict_label: visualResult.verdictLabel || "",
        band_key: visualResult.bandKey || "",
        score: Number(visualResult.score) || 0,
        model_label: visualResult.modelLabel || "",
      };
      return ctx.wasm.verdictCardSvgWithVisual(item.bytes, visualPayload);
    } catch {
      // Fall back cleanly to standard verdict card SVG.
    }
  }
  return ctx.wasm.verdictCardSvg(item.bytes);
}

const SIMPLE_LAYER_META = {
  ProvenanceWatermarks: { title: "Digital signature & watermarks", kebab: "provenance-watermarks" },
  MetadataContainer: { title: "File info & software tags", kebab: "metadata-container" },
  PixelForensics: { title: "Pixel check", kebab: "pixel-forensics" },
  VisualModel: { title: "Visual AI scan", kebab: "visual-model" },
};

const SIMPLE_SUMMARY_OVERRIDES = {
  "No Content Credentials or watermarks found.": "No digital signature or AI watermark found.",
  "Trusted Content Credential declares AI generation.":
    "A trusted digital signature says AI made this picture.",
  "Trusted Content Credential declares AI editing.":
    "A trusted digital signature says AI edited part of this picture.",
  "Trusted Content Credential for camera capture.":
    "A trusted digital signature confirms a camera took this photo.",
  "Signed record found, but signer isn't in the trust list.":
    "A digital signature is attached, but the signer isn't verified.",
  "Signed record found, but the signer is not confirmed by the trust list.":
    "A digital signature is attached, but the signer isn't verified.",
  "Content Credentials present, but validation failed.":
    "A digital signature was found, but couldn't be confirmed.",
  "No AI tags in EXIF, XMP, IPTC, or PNG.": "No AI tool tags found in this file's details.",
  "No AI tags; JPEG tables suggest re-saving.":
    "No AI tool tags found; the file looks re-saved or compressed.",
  "Editing or camera tags found; no AI fields.":
    "Camera or editing app details found, with no AI tool tags.",
  "ELA, noise, FFT, and Bayer checks haven't run yet.": "Visual pixel checks haven't run yet.",
  "No notable pixel or frequency anomalies.": "Nothing unusual spotted in the picture's pixels.",
  "Opt-in on-device scan. Click below to run.":
    "Runs privately on your device to look for visual AI patterns.",
  "Opt-in visual model not run.": "Runs privately on your device to look for visual AI patterns.",
  "On-device visual model not run.": "Runs privately on your device to look for visual AI patterns.",
};

function layerStatusKebab(status) {
  const map = {
    AiVerified: "ai-verified",
    AiClue: "ai-clue",
    AuthenticSignal: "authentic-signal",
    Anomaly: "anomaly",
    Clean: "clean",
    NotRun: "not-run",
    Inconclusive: "inconclusive",
    Error: "error",
  };
  return map[status] || String(status || "not-run").toLowerCase();
}

function sourceKindLabel(kind) {
  if (kind === "paste") return "Pasted image";
  if (kind === "url") return "Image from link";
  if (kind === "example") return "Bundled sample";
  if (kind === "rectified") return "Rectified poster";
  if (kind === "crop") return "Cropped screenshot";
  return "Your file";
}

function formatDimensions(w, hVal) {
  if (!w || !hVal) return "—";
  return `${formatNumber(w)} × ${formatNumber(hVal)}`;
}

function fileTypeLabel(info) {
  if (!info) return "Image";
  const fmt = String(info.format || "").toUpperCase();
  if (fmt) return fmt;
  if (info.mime) return info.mime.replace(/^image\//, "").toUpperCase();
  return "Image";
}

function trustStatusLabel(status) {
  const map = {
    Trusted: "Trusted signer",
    ValidUntrusted: "Valid signature · untrusted signer",
    Invalid: "Invalid signature",
    NotPresent: "No C2PA record present",
    Incomplete: "Incomplete verification",
  };
  return map[status] || humanEnum(status || "Not present");
}

function trustTone(status) {
  if (status === "Trusted") return "ok";
  if (status === "Invalid") return "warn";
  if (status === "ValidUntrusted" || status === "Incomplete") return "caution";
  return "neutral";
}

function deriveEvidenceMeta(report, visualResult, fusedFusion = null) {
  const hl = report.headline || {};
  const kind = hl.kind || "NoSignals";
  const kindKebab = headlineKindKebab(kind);
  const c2pa = report.c2pa_report;
  const untrusted = c2pa && c2pa.manifest_present && c2pa.trust_status === "ValidUntrusted";
  let tone = String(hl.tone || "Neutral").toLowerCase();
  let title = hl.title || "Result";
  let detail = hl.detail || "";
  let pillLabel = "No supported signal found";
  let strength = "none";
  let nextStep = "Treat as unknown, not proof of human authorship. Try the pixel or visual scans below.";

  if (kind === "AiProvenance") {
    pillLabel = "Trusted AI provenance";
    strength = "strong";
    tone = "ai";
    nextStep = "Review the recorded scope and history below.";
  } else if (kind === "AiRelated") {
    pillLabel = "Unverified AI clue";
    strength = "limited";
    tone = "ai";
    nextStep = "Treat as a lead and check the original file.";
  } else if (kind === "Credentials") {
    if (untrusted || tone === "caution") {
      pillLabel = "Signed record, signer unverified";
      strength = "limited";
      tone = "caution";
      nextStep = "Use as context only; check the original source.";
    } else {
      pillLabel = "Verified content record";
      strength = "supporting";
      tone = "verified";
      nextStep = "Review the capture or edit history below.";
    }
  } else if (kind === "UnverifiedCredentials") {
    pillLabel = "Could not verify the record";
    strength = "incomplete";
    tone = "caution";
    nextStep = "Retry with the original file.";
  } else if (kind === "Review") {
    pillLabel = "Conflicting signals";
    strength = "conflicting";
    tone = "conflict";
    nextStep = "Review each finding and check the original source.";
  } else if (kind === "Incomplete") {
    pillLabel = "Checks incomplete";
    strength = "incomplete";
    tone = "caution";
    nextStep = "Retry with the original image.";
  }

  // Reflect completed Layer 4 Visual AI result when no higher-priority C2PA proof exists
  if (visualResult && kind === "NoSignals") {
    const isPoster = visualResult.mode === "poster" || visualResult.scanMode === "printed-poster";
    if (visualResult.bandKey === "strong_ai_clue") {
      title = isPoster ? "Visual AI patterns spotted (poster scan)" : "Visual AI patterns spotted";
      detail = isPoster
        ? "No digital labels were found, and the straightened printed-poster scan saw strong AI patterns. Accuracy is lower on photographed prints than on original digital files — treat as a screening clue, not proof."
        : "No digital labels were found, but our on-device visual scan saw strong AI patterns. Still a clue, not proof.";
      pillLabel = isPoster ? "Visual AI clue · Poster scan" : "Visual AI clue";
      strength = "limited";
      tone = "ai";
      nextStep = isPoster
        ? "Screening clue on photographed print — look for the original digital source if it matters."
        : "Treat as a strong visual lead — check the source or run Deep Scan for a second opinion.";
    } else if (visualResult.bandKey === "moderate_ai_clue") {
      title = isPoster ? "Possible visual AI clues (poster scan)" : "Possible visual AI clues";
      detail = isPoster
        ? "No digital labels were found; the straightened printed-poster scan saw moderate synthetic patterns. Accuracy is lower on photographed prints — heuristic clue, not proof."
        : "No digital labels were found; our on-device visual scan saw moderate synthetic patterns. Heuristic clue, not proof.";
      pillLabel = isPoster ? "Visual AI clue · Poster scan" : "Visual AI clue";
      strength = "limited";
      tone = "caution";
      nextStep = "Check the source, run Deep Scan for a second opinion, or use the 6-point Spot AI Guide below.";
    } else if (visualResult.bandKey === "inconclusive") {
      title = "No clear answer from the checks we ran";
      detail = isPoster
        ? "No digital labels were found, and the straightened poster scan landed in the wide overlap band where photographed real and AI prints look similar."
        : "No digital labels were found, and our visual scan landed in the overlap band where real photos and AI images look similar.";
      pillLabel = isPoster ? "Inconclusive · Poster scan" : "Inconclusive visual scan";
      strength = "none";
      tone = "neutral";
      nextStep = "Try Detail Multi-View Scan (1:1 patches) for a closer look or use the 6-point Spot AI Guide below.";
    } else {
      title = "No AI labels or strong visual clues found";
      detail = isPoster
        ? "No digital labels or strong visual AI clues were found in the straightened poster. Accuracy is lower on photographed prints and never proves human authorship."
        : "Neither the file details nor our on-device visual scan found strong AI clues. Still not proof a human made it.";
      pillLabel = isPoster ? "No AI clues · Poster scan" : "No AI clues found";
      strength = "none";
      tone = "neutral";
      nextStep = "Treat as unknown, not proof of human authorship. Verify the original source if it matters.";
    }
  }

  // Surface camera-vs-visual conflict or multi-layer corroboration from canonical Blood signal fusion
  if (visualResult && fusedFusion && kind !== "NoSignals") {
    const fTier = String(fusedFusion.tier || "");
    if (fTier === "Conflicting") {
      title = fusedFusion.title || "Findings conflict — review both signals";
      detail = fusedFusion.subtitle || detail;
      pillLabel = "Conflicting signals";
      strength = "conflicting";
      tone = "conflict";
      nextStep = "Verified credentials and on-device visual patterns disagree — inspect both layers and the original source.";
    } else if (fTier === "StrongAiSignals" && kind === "AiRelatedInfo") {
      title = fusedFusion.title || "Multiple AI clues found";
      detail = fusedFusion.subtitle || detail;
      pillLabel = "Corroborating AI clues";
      strength = "limited";
      tone = "ai";
      nextStep = "File metadata and on-device visual patterns both lean synthetic — still heuristic clues, not cryptographic proof.";
    }
  }

  return { kind, kindKebab, tone, title, detail, pillLabel, strength, nextStep };
}

function buildForensicLedgerPills(report) {
  const fc = report.forensic_context;
  const jp = report.jpeg_fingerprint;
  const c2pa = report.c2pa_report;
  const pills = [];

  if (fc && fc.digital_source) {
    pills.push({
      label: "Source label",
      value: String(fc.digital_source.label || fc.digital_source.code || "").replace(/\s*\(IPTC\)$/, ""),
      tone: fc.digital_source.is_ai ? "ai" : undefined,
    });
  }

  const tools = [];
  if (fc && Array.isArray(fc.software_tools)) tools.push(...fc.software_tools);
  if (c2pa && Array.isArray(c2pa.claim_generators)) {
    for (const g of c2pa.claim_generators) {
      if (g && !tools.includes(g)) tools.push(g);
    }
  }
  let aiTool = null;
  let editApp = null;
  let otherApp = null;
  for (const name of tools) {
    if (!name) continue;
    if (!aiTool && AI_TOOL_RE.test(name)) aiTool = name;
    else if (!editApp && EDIT_TOOL_RE.test(name)) editApp = name;
    else if (!otherApp) otherApp = name;
  }
  if (aiTool) pills.push({ label: "AI tool named", value: aiTool, tone: "ai" });
  const appName = editApp || otherApp;
  if (appName) pills.push({ label: "App / software", value: appName });

  if (fc && fc.camera) {
    const cam = [fc.camera.make, fc.camera.model].filter(Boolean).join(" ").trim();
    if (cam) pills.push({ label: "Camera", value: cam });
    const exposure = [fc.camera.focal_length, fc.camera.aperture, fc.camera.shutter_speed, fc.camera.iso]
      .filter(Boolean)
      .join(" ");
    const lensExp = [fc.camera.lens, exposure].filter(Boolean).join(" · ");
    if (lensExp) pills.push({ label: "Lens & shot", value: lensExp });
    if (fc.camera.captured_at) pills.push({ label: "Taken", value: fc.camera.captured_at });
  }

  const redactedCount =
    (fc && fc.redacted_prompt_count) || (report.metadata_summary && report.metadata_summary.redacted_prompt_count) || 0;
  if (redactedCount > 0) {
    pills.push({ label: "Prompt data", value: "Hidden", tone: "ai" });
  }

  const profileLabel = [fc && fc.color_space, fc && fc.dpi ? `${fc.dpi} DPI` : null].filter(Boolean).join(" · ");
  if (profileLabel) pills.push({ label: "Colour", value: profileLabel });

  if (jp && (jp.estimated_quality !== null && jp.estimated_quality !== undefined || (jp.quant_table_count || 0) > 0)) {
    const qNote = jp.estimated_quality !== null && jp.estimated_quality !== undefined ? ` (~Q${jp.estimated_quality})` : "";
    const isRecomp = jp.encoder_hint === "RecompressedLowQuality";
    const isStandard = jp.encoder_hint === "SoftwareLibjpegPillow" || jp.encoder_hint === "Unknown";
    const label = isRecomp
      ? `Re-saved JPEG${qNote}`
      : isStandard
        ? `Standard JPEG${qNote}`
        : `Custom JPEG${qNote}`;
    const techParts = [];
    if (jp.estimated_quality !== null && jp.estimated_quality !== undefined) techParts.push(`~Q${jp.estimated_quality}`);
    if (jp.subsampling && jp.subsampling !== "Unknown") techParts.push(humanEnum(jp.subsampling));
    if (jp.is_progressive) techParts.push("Progressive");
    pills.push({
      label: "Saved as",
      value: label,
      title: techParts.join(" · "),
      tone: isRecomp ? "warn" : undefined,
    });
  }

  const gpsPresent = Boolean((fc && fc.has_gps) || (report.metadata_summary && report.metadata_summary.has_gps));
  return { pills, gpsPresent };
}

function renderForensicLedger(report) {
  const { pills, gpsPresent } = buildForensicLedgerPills(report);
  if (pills.length === 0 && !gpsPresent) return null;
  return h(
    "div",
    { class: "sunny-clues", "aria-label": "Detected file details" },
    pills.length > 0
      ? h(
          "ul",
          { class: "clue-pills", role: "list" },
          pills.map((item) =>
            h(
              "li",
              { class: "clue-pill", dataset: item.tone ? { tone: item.tone } : {}, title: item.title || undefined },
              h("span", {}, `${item.label}:`),
              " ",
              h("strong", {}, item.value),
            ),
          ),
        )
      : null,
    gpsPresent
      ? h(
          "p",
          { class: "privacy-note", role: "status" },
          icon("pin"),
          h("span", {}, h("strong", {}, "GPS location tag found"), " (hidden here). Strip metadata before sharing."),
        )
      : null,
  );
}

function deriveNutritionStrength(layerId, statusKebab) {
  if (statusKebab === "not-run" || statusKebab === "error") {
    return { kind: "notrun", label: "Not run" };
  }
  if (layerId === "ProvenanceWatermarks") {
    if (statusKebab === "ai-verified" || statusKebab === "authentic-signal") {
      return { kind: "proof", label: "Proof" };
    }
    if (statusKebab === "inconclusive" || statusKebab === "anomaly") {
      return { kind: "record", label: "Record" };
    }
    if (statusKebab === "ai-clue") {
      return { kind: "clue", label: "Clue" };
    }
    return { kind: "none", label: "None" };
  }
  if (statusKebab === "ai-clue" || statusKebab === "anomaly" || statusKebab === "inconclusive") {
    return { kind: "clue", label: "Clue" };
  }
  return { kind: "none", label: "None" };
}

function simpleSummaryForLayer(layer, visualState, report) {
  if (layer.id === "VisualModel") {
    if (visualState.status === "running") {
      return (visualState.progress && visualState.progress.detail) || "Running Visual AI scan on your device…";
    }
    if (visualState.result) {
      return visualState.result.summary || visualState.result.verdictLabel;
    }
    return "Runs privately on your device to look for visual AI patterns.";
  }
  if (layer.id === "ProvenanceWatermarks") {
    const c2pa = report.c2pa_report;
    if (c2pa && c2pa.manifest_present && c2pa.trust_status === "ValidUntrusted") {
      return "A digital signature is attached, but the signer isn't verified.";
    }
    if (c2pa && c2pa.manifest_present && c2pa.trust_status === "Invalid") {
      return "A digital signature was found, but couldn't be confirmed.";
    }
  }
  return SIMPLE_SUMMARY_OVERRIDES[layer.summary] || layer.summary || "";
}

function effectiveLayerStatus(layer, visualState, report) {
  if (layer.id === "VisualModel") {
    if (visualState.result) {
      const b = visualState.result.bandKey;
      if (b === "strong_ai_clue" || b === "moderate_ai_clue") return "ai-clue";
      if (b === "inconclusive") return "inconclusive";
      return "clean";
    }
    if (visualState.status === "error") return "error";
    return "not-run";
  }
  if (layer.id === "ProvenanceWatermarks") {
    const c2pa = report.c2pa_report;
    if (c2pa && c2pa.manifest_present && c2pa.trust_status === "ValidUntrusted") {
      return "inconclusive";
    }
  }
  return layerStatusKebab(layer.status);
}

function buildImagePreview(previewUrl, info) {
  if (!previewUrl || !info) {
    return h("p", { class: "preview-skipped", role: "status" }, "Preview unavailable. The original file is still checked.");
  }
  const dialogTitleId = `preview-dialog-title-${Math.random().toString(36).slice(2, 8)}`;
  const closeBtn = h(
    "button",
    {
      type: "button",
      class: "image-preview-close",
      onClick: () => dialog.close(),
    },
    "Close",
  );
  const dialog = h(
    "dialog",
    {
      class: "image-preview-dialog",
      "aria-labelledby": dialogTitleId,
      onClick: (event) => {
        if (event.target === dialog) dialog.close();
      },
    },
    h(
      "div",
      { class: "image-preview-dialog-head" },
      h("h2", { id: dialogTitleId }, "Image preview"),
      closeBtn,
    ),
    h(
      "div",
      { class: "image-preview-dialog-body" },
      h("img", {
        class: "image-preview-large",
        src: previewUrl,
        width: String(info.width || ""),
        height: String(info.height || ""),
        alt: "Larger preview of the checked image",
      }),
    ),
  );
  const trigger = h(
    "button",
    {
      type: "button",
      class: "image-preview-trigger",
      dataset: info.width && info.width < 256 ? { small: "true" } : {},
      "aria-label": "Enlarge image preview",
      onClick: () => {
        if (!dialog.open) {
          dialog.showModal();
          closeBtn.focus();
        }
      },
    },
    h("img", {
      src: previewUrl,
      width: String(info.width || ""),
      height: String(info.height || ""),
      alt: "Preview of the checked image",
      decoding: "async",
    }),
  );
  dialog.addEventListener("close", () => trigger.focus());
  const wrap = document.createDocumentFragment();
  wrap.append(trigger, dialog);
  return wrap;
}

function buildChatSummaryText(report, visualResult) {
  const meta = deriveEvidenceMeta(report, visualResult);
  const lines = [`Slop Check result: ${meta.title}.`, meta.detail];
  const day = report.scanned_at_utc ? String(report.scanned_at_utc).slice(0, 10) : new Date().toISOString().slice(0, 10);
  lines.push(`Checked privately on my device on ${day} (UTC).`);
  lines.push(`Note: ${NEGATIVE_CAVEAT}`);
  return lines.slice(0, 5).join("\n");
}

function buildPlainSummaryText(report, visualResult) {
  const meta = deriveEvidenceMeta(report, visualResult);
  const lines = [
    "Slop Check — Image Facts summary",
    `Answer: ${meta.title} (${meta.pillLabel})`,
    `Detail: ${meta.detail}`,
    `Do this: ${meta.nextStep}`,
  ];
  const info = report.image_info || {};
  lines.push(
    `File: ${fileTypeLabel(info)} · ${formatDimensions(info.width, info.height)} · ${formatBytes(info.bytes || 0)}`,
  );
  if (report.c2pa_report) {
    lines.push(`Digital signature: ${trustStatusLabel(report.c2pa_report.trust_status)}`);
  }
  if (visualResult) {
    lines.push(
      `Visual AI scan: ${visualResult.verdictLabel} (pattern index ${Number(visualResult.score).toFixed(2)}, not a calibrated probability)`,
    );
  }
  lines.push(`Note: ${NEGATIVE_CAVEAT}`);
  return lines.join("\n");
}

async function exportVerdictPng(ctx, item) {
  const svgMarkup = buildVerdictCardSvg(ctx, item);
  const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Verdict card SVG could not be rendered to canvas."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = 1200;
    canvas.height = 630;
    const c2d = canvas.getContext("2d");
    if (!c2d) throw new Error("Canvas 2D is unavailable for PNG export.");
    c2d.fillStyle = "#ffffff";
    c2d.fillRect(0, 0, canvas.width, canvas.height);
    c2d.drawImage(img, 0, 0, 1200, 630);
    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!pngBlob) throw new Error("PNG encoding failed.");
    const pngBytes = new Uint8Array(await pngBlob.arrayBuffer());
    downloadBytes(pngBytes, "slop-check-card.png", "image/png");
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ---------- Technical Lab cards (used in the Technical tab) ----------

function caveatBox(text, extraClass = "") {
  return h(
    "div",
    { class: `caveat-box ${extraClass}`.trim(), role: "note" },
    icon("alert"),
    h("p", {}, text || NEGATIVE_CAVEAT),
  );
}

function card(title, eyebrow, bodyNodes, badgeNode, extraClass = "") {
  return h(
    "section",
    { class: `card ${extraClass}`.trim(), "aria-label": title || eyebrow || "Section" },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        { class: "card-head-copy" },
        eyebrow ? h("span", { class: "eyebrow" }, eyebrow) : null,
        title ? h("h3", { class: "section-title" }, title) : null,
      ),
      badgeNode || null,
    ),
    ...(Array.isArray(bodyNodes) ? bodyNodes : [bodyNodes]),
  );
}

function renderSignalFusionCard(fusion, visualState) {
  const layers = Array.isArray(fusion.layers) ? fusion.layers : [];
  return card(
    "4-Layer Signal Matrix",
    "How the verdict was assembled",
    [
      h("p", { class: "section-sub" }, `${fusion.title || ""} — ${fusion.subtitle || ""}`),
      Array.isArray(fusion.reasons) && fusion.reasons.length > 0
        ? h("ul", { class: "reason-list" }, fusion.reasons.map((r) => h("li", {}, r)))
        : null,
      h(
        "div",
        { class: "signal-grid" },
        layers.map((layer) => {
          const isVisual = layer.id === "VisualModel";
          const status = isVisual && visualState.result
            ? visualState.result.bandKey
            : String(layer.status || "").toLowerCase();
          const badgeText = isVisual && visualState.result
            ? visualState.result.verdictLabel
            : layer.badge || humanEnum(layer.status || "");
          const summary = isVisual && visualState.result
            ? visualState.result.summary
            : layer.summary || "";
          return h(
            "article",
            { class: "signal-layer-card", dataset: { layer: layer.id || "", status } },
            h(
              "div",
              { class: "signal-layer-head" },
              h("h4", {}, layer.title || humanEnum(layer.id || "")),
              badge(badgeText, status),
            ),
            h("p", { class: "signal-layer-summary" }, summary),
            Array.isArray(layer.detail_rows) && layer.detail_rows.length > 0
              ? h(
                  "ul",
                  { class: "detail-row-list" },
                  layer.detail_rows.map((row) =>
                    h(
                      "li",
                      { class: "detail-row", dataset: { tone: String(row.tone || "info").toLowerCase() } },
                      h(
                        "div",
                        { class: "detail-row-head" },
                        h("strong", {}, row.label || ""),
                        row.tech ? h("code", {}, row.tech) : null,
                        h("span", { class: "detail-row-status" }, row.status || ""),
                      ),
                      row.note ? h("p", { class: "small muted" }, row.note) : null,
                    ),
                  ),
                )
              : null,
            layer.caveat ? h("p", { class: "layer-caveat small muted" }, layer.caveat) : null,
          );
        }),
      ),
      caveatBox(fusion.caveat),
    ],
    badge(fusion.strength_label || humanEnum(fusion.tier || ""), "neutral"),
  );
}

function renderC2paCard(report) {
  const c2pa = report.c2pa_report;
  const trust = c2pa ? c2pa.trust_status : "NotPresent";
  if (!c2pa || !c2pa.manifest_present) {
    return card(
      "C2PA Content Credentials",
      "Signed digital record",
      [
        h("p", { class: "small muted" }, "No C2PA manifest was found in this file. An absent record is not proof of human authorship or AI generation."),
      ],
      badge("No C2PA record", "neutral"),
      "c2pa-card",
    );
  }
  const sig = c2pa.signature || {};
  const codes = c2pa.validation_codes || { success: [], informational: [], failure: [] };
  return card(
    "C2PA Content Credentials",
    "Signed digital record",
    [
      h(
        "div",
        { class: "trust-callout", dataset: { tone: trustTone(trust) } },
        icon(trust === "Trusted" ? "shield" : trust === "Invalid" ? "alert" : "info"),
        h(
          "div",
          {},
          h("strong", {}, trustStatusLabel(trust)),
          h(
            "p",
            { class: "small" },
            "A valid signature only proves the record matches these exact bytes. It does not establish trusted identity or prove who created the image — valid signature ≠ trusted identity.",
          ),
        ),
      ),
      h(
        "dl",
        { class: "kv-grid" },
        h("dt", {}, "Active manifest"),
        h("dd", { class: "mono small" }, c2pa.active_label || "Present"),
        h("dt", {}, "Claim generator"),
        h("dd", {}, (c2pa.claim_generators || []).join(", ") || "Not declared"),
        h("dt", {}, "Signer certificate"),
        h("dd", {}, sig.common_name || sig.issuer || "Not available"),
        h("dt", {}, "Signer issuer"),
        h("dd", {}, sig.issuer || "Not available"),
        h("dt", {}, "Signature algorithm"),
        h("dd", {}, sig.alg || "Not reported"),
        h("dt", {}, "Signed at"),
        h("dd", {}, sig.time || "Not reported"),
        h("dt", {}, "Trust snapshot"),
        h(
          "dd",
          {},
          `${report.trust_snapshot?.certificate_count ?? c2pa.trust_snapshot?.certificate_count ?? 0} certificates · ${report.trust_snapshot?.retrieved_at ?? c2pa.trust_snapshot?.retrieved_at ?? "unknown date"}`,
        ),
      ),
      h(
        "div",
        { class: "split-list-grid" },
        h(
          "section",
          {},
          h("h4", {}, "Validation codes"),
          h(
            "div",
            { class: "code-lists" },
            h(
              "div",
              {},
              h("strong", { class: "small" }, `Success (${(codes.success || []).length})`),
              (codes.success || []).length
                ? h("ul", { class: "small mono" }, codes.success.map((c) => h("li", {}, c)))
                : h("p", { class: "small muted" }, "None"),
            ),
            h(
              "div",
              {},
              h("strong", { class: "small" }, `Failure (${(codes.failure || []).length})`),
              (codes.failure || []).length
                ? h("ul", { class: "small mono" }, codes.failure.map((c) => h("li", {}, c)))
                : h("p", { class: "small muted" }, "None"),
            ),
          ),
        ),
        h(
          "section",
          {},
          h("h4", {}, `Signed actions (${(c2pa.actions || []).length})`),
          (c2pa.actions || []).length
            ? h(
                "ul",
                { class: "action-list" },
                c2pa.actions.map((a) =>
                  h(
                    "li",
                    {},
                    h("strong", {}, a.action || "action"),
                    a.ai_related ? badge("AI-related", "ai") : null,
                    h("span", { class: "small muted" }, ` · ${humanEnum(a.scope || "unknown")}${a.software_agent ? ` · ${a.software_agent}` : ""}`),
                  ),
                ),
              )
            : h("p", { class: "small muted" }, "No actions declared."),
        ),
      ),
    ],
    badge(trustStatusLabel(trust), trustTone(trust)),
    "c2pa-card",
  );
}

function renderCredentialChecks(report) {
  const checks = report.credential_checks;
  if (!checks || !checks.present) return null;
  return card(
    "Credential checks",
    "C2PA verification breakdown",
    [
      h("p", { class: "small muted" }, checks.summary || ""),
      h(
        "ul",
        { class: "credential-check-list" },
        (checks.checks || []).map((c) =>
          h(
            "li",
            { class: "credential-check-item", dataset: { status: String(c.status || "") } },
            h("strong", {}, c.label || humanEnum(c.id || "")),
            badge(humanEnum(c.status || ""), c.status === "Passed" ? "ok" : c.status === "Failed" ? "warn" : "caution"),
            h("p", { class: "small muted" }, c.detail || ""),
          ),
        ),
      ),
    ],
    badge("Checks recorded", "neutral"),
  );
}

function renderFingerprintCard(report) {
  const wm = report.watermark_report;
  const jp = report.jpeg_fingerprint;
  const exif = report.exif_thumbnail;
  return card(
    "Fingerprint, pHash & encoding",
    "Exact byte hash, perceptual hashes & container clues",
    [
      h(
        "dl",
        { class: "kv-grid" },
        h("dt", {}, "SHA-256"),
        h("dd", { class: "mono small" }, report.sha256 || "—"),
        report.perceptual_hashes
          ? [h("dt", {}, "pHash"), h("dd", { class: "mono" }, report.perceptual_hashes.phash)]
          : null,
        report.perceptual_hashes
          ? [h("dt", {}, "dHash"), h("dd", { class: "mono" }, report.perceptual_hashes.dhash)]
          : null,
        wm
          ? [
              h("dt", {}, "Local watermarks"),
              h(
                "dd",
                {},
                (wm.hits || []).length > 0
                  ? `${wm.hits.length} hit(s)`
                  : `Checked ${(wm.checked || []).map(humanEnum).join(", ") || "local decoders"} — no match`,
              ),
            ]
          : null,
        jp
          ? [
              h("dt", {}, "JPEG fingerprint"),
              h(
                "dd",
                {},
                `${jp.estimated_quality !== null && jp.estimated_quality !== undefined ? `~Q${jp.estimated_quality}` : "Unknown Q"} · ${humanEnum(jp.subsampling || "Unknown")} · ${humanEnum(jp.encoder_hint || "Unknown")}${jp.is_progressive ? " · Progressive" : ""}`,
              ),
            ]
          : null,
        exif
          ? [
              h("dt", {}, "EXIF thumbnail"),
              h("dd", {}, exif.present ? `${humanEnum(exif.verdict || "")} (${exif.width || "?"}×${exif.height || "?"})` : "Not present"),
            ]
          : null,
      ),
    ],
    badge("Local", "neutral"),
  );
}

function renderCameraStory(report, options = {}) {
  const cam = report.camera_story || {};
  const compact = Boolean(options && options.compact);
  const onOpenPrivacy = options && typeof options.onOpenPrivacy === "function" ? options.onOpenPrivacy : null;
  if (compact) {
    if (!cam.has_camera_story) return null;
    const headingId = `camera-story-compact-${Math.random().toString(36).slice(2, 8)}`;
    const pills = Array.isArray(cam.pills) ? cam.pills : [];
    const compactSummary =
      pills.length > 0
        ? pills.map((p) => p.value).filter(Boolean).join(" · ")
        : cam.subtitle || "Camera EXIF details are stored in this file.";
    const cues = Array.isArray(cam.consistency_cues) ? cam.consistency_cues : [];
    const cameraIcon = svg(
      "svg",
      {
        viewBox: "0 0 24 24",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "1.9",
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
        "aria-hidden": "true",
        class: "camera-story-icon",
      },
      svg("path", { d: "M4 8.5A2.5 2.5 0 0 1 6.5 6h2.1l1.3-2h4.2l1.3 2h2.1A2.5 2.5 0 0 1 20 8.5v9A2.5 2.5 0 0 1 17.5 20h-11A2.5 2.5 0 0 1 4 17.5v-9Z" }),
      svg("circle", { cx: "12", cy: "13", r: "3.4" }),
    );
    return h(
      "section",
      { class: "camera-story-card camera-story-card-compact", "aria-labelledby": headingId },
      h(
        "div",
        { class: "camera-story-compact-main" },
        h("span", { class: "camera-story-icon-wrap", "aria-hidden": "true" }, cameraIcon),
        h(
          "div",
          { class: "camera-story-compact-copy" },
          h("span", { class: "camera-story-eyebrow" }, "Editable camera metadata — not proof"),
          h("h4", { id: headingId, class: "camera-story-compact-title" }, cam.title || "Camera story"),
          h("p", { class: "camera-story-compact-summary" }, compactSummary),
          cues.length > 0
            ? h(
                "ul",
                { class: "camera-story-compact-cues", "aria-label": "Metadata consistency notes" },
                cues.slice(0, 2).map((cue) =>
                  h(
                    "li",
                    {
                      class: "camera-story-compact-cue",
                      dataset: { tone: String(cue.tone || "Info").toLowerCase() },
                    },
                    cue.message || "",
                  ),
                ),
              )
            : null,
        ),
      ),
      onOpenPrivacy
        ? h(
            "div",
            { class: "camera-story-compact-actions" },
            h(
              "button",
              {
                type: "button",
                class: "camera-story-privacy-btn",
                onClick: onOpenPrivacy,
              },
              icon("lock", "camera-story-btn-icon"),
              "Privacy & clean copy",
            ),
          )
        : null,
    );
  }
  return card(
    cam.title || "Camera story",
    "Editable metadata — not proof",
    [
      cam.subtitle ? h("p", { class: "section-sub" }, cam.subtitle) : null,
      (cam.pills || []).length > 0
        ? h(
            "div",
            { class: "pill-grid" },
            cam.pills.map((p) =>
              h("div", { class: "spec-pill" }, h("span", { class: "spec-pill-label" }, p.label || humanEnum(p.id || "")), h("strong", {}, p.value || "")),
            ),
          )
        : null,
      (cam.consistency_cues || []).length > 0
        ? h(
            "ul",
            { class: "camera-story-cues-list" },
            cam.consistency_cues.map((cue) =>
              h(
                "li",
                { class: "camera-story-cue", dataset: { tone: String(cue.tone || "Info").toLowerCase() } },
                h("div", { class: "camera-story-cue-body" }, h("p", { class: "camera-story-cue-detail" }, cue.message || "")),
              ),
            ),
          )
        : null,
      cam.caveat ? h("p", { class: "small muted" }, cam.caveat) : null,
    ],
    badge(cam.has_camera_story ? "Camera clues found" : "No camera tags", cam.has_camera_story ? "caution" : "neutral"),
  );
}

function generatorStatusKebab(status) {
  const map = {
    AttributedVerified: "attributed-verified",
    AttributedClue: "attributed-clue",
    UnknownUnmarked: "unknown-unmarked",
    None: "none",
  };
  return map[status] || "none";
}

function renderGeneratorAttributionCard(report, options = {}) {
  const attr = report && report.generator_attribution;
  if (!attr || !attr.status || attr.status === "None") return null;
  const compact = Boolean(options && options.compact);
  const statusKebab = generatorStatusKebab(attr.status);
  const statusLabels = {
    "attributed-verified": "Verified attribution",
    "attributed-clue": "Unverified clue",
    "unknown-unmarked": "Unknown tool",
    none: "None",
  };
  const statusSymbols = {
    "attributed-verified": "✓",
    "attributed-clue": "~",
    "unknown-unmarked": "?",
    none: "—",
  };
  const headline = attr.primary_generator
    ? attr.status === "AttributedVerified"
      ? `Declared by ${attr.primary_generator}`
      : `Clues point to ${attr.primary_generator}`
    : attr.status === "UnknownUnmarked"
      ? "AI tool not identified"
      : "Generator attribution";
  const entries = Array.isArray(attr.entries) ? attr.entries : [];
  const headingId = `gen-attr-${Math.random().toString(36).slice(2, 8)}`;

  return h(
    "section",
    {
      class: `generator-attribution-card${compact ? " generator-attribution-card-compact" : ""}`,
      dataset: { status: statusKebab },
      "aria-labelledby": headingId,
    },
    h(
      "div",
      { class: "generator-attribution-head" },
      h(
        "div",
        { class: "generator-attribution-title-group" },
        h("span", { class: "generator-attribution-eyebrow" }, "Generator & Tool Attribution"),
        h("h4", { id: headingId, class: "generator-attribution-heading" }, headline),
      ),
      h(
        "span",
        { class: "generator-attribution-status-pill", dataset: { status: statusKebab } },
        h("span", { class: "generator-attribution-symbol", "aria-hidden": "true" }, statusSymbols[statusKebab] || "—"),
        h("span", {}, statusLabels[statusKebab] || humanEnum(attr.status)),
      ),
    ),
    attr.summary ? h("p", { class: "generator-attribution-summary" }, attr.summary) : null,
    entries.length > 0
      ? h(
          "ul",
          { class: "generator-attribution-list", role: "list" },
          entries.map((entry) => {
            const trust = entry.trust_level === "Verified" ? "verified" : "clue";
            return h(
              "li",
              { class: "generator-attribution-item", dataset: { trust } },
              h(
                "div",
                { class: "generator-attribution-item-top" },
                h(
                  "div",
                  { class: "generator-attribution-tool" },
                  h("span", { class: "generator-attribution-tool-name" }, entry.tool_name || "Unknown"),
                  entry.family && entry.family !== entry.tool_name
                    ? h("span", { class: "generator-attribution-family" }, entry.family)
                    : null,
                ),
                h(
                  "div",
                  { class: "generator-attribution-pills" },
                  h(
                    "span",
                    { class: "generator-attribution-trust-pill", dataset: { trust } },
                    h("span", { "aria-hidden": "true" }, trust === "verified" ? "✓" : "~"),
                    h("span", {}, trust === "verified" ? "Verified" : "Clue"),
                  ),
                  entry.source_field
                    ? h("span", { class: "generator-attribution-evidence-pill" }, entry.source_field)
                    : null,
                ),
              ),
              entry.summary ? h("p", { class: "generator-attribution-detail" }, entry.summary) : null,
            );
          }),
        )
      : null,
    attr.status === "UnknownUnmarked"
      ? h(
          "details",
          { class: "generator-attribution-explain" },
          h("summary", {}, "Why can't the visual scan identify the generator brand?"),
          h(
            "p",
            {},
            "The on-device visual model looks for general AI image patterns across many tools. Once a file loses its signed Content Credentials, open watermark, or embedded generator tags (for example after a screenshot or social-media re-save), visual clues alone cannot reliably separate one brand from another.",
          ),
        )
      : null,
    h(
      "p",
      { class: "generator-attribution-caveat" },
      "Unsigned metadata tags can be edited or stripped; only trusted signed credentials cryptographically bind a claim to these exact bytes.",
    ),
  );
}

function formatEmptyDiagnosticClue(clue) {
  if (!clue) return "";
  const id = String(clue.id || "").toLowerCase();
  if (id === "retina-screenshot" || id === "screenshot") {
    return "This looks like a Retina or device screenshot — screenshots create a fresh image file without original camera details or digital history.";
  }
  if (id === "stripped-reencode" || /messaging|reencode|social/i.test(id)) {
    return "No camera or app tags remain inside this file — messaging apps and social media usually re-encode uploads and strip provenance tags.";
  }
  if (/screen/i.test(id)) {
    return "This appears to be a screen capture — capturing a display removes the original file's provenance record.";
  }
  return clue.summary || clue.label || "No camera or app tags are inside this file — messaging apps and screenshots usually strip them.";
}

function renderEmptyDiagnostic(clues) {
  if (!Array.isArray(clues) || clues.length === 0) return null;
  const headingId = `empty-diag-${Math.random().toString(36).slice(2, 8)}`;
  return h(
    "aside",
    { class: "empty-diagnostic", "aria-labelledby": headingId, dataset: { detailMode: "simple" } },
    h("div", { class: "diagnostic-head" }, icon("info"), h("h4", { id: headingId }, "Why is this blank?")),
    h("p", { class: "diagnostic-lede" }, "Screenshots, screen captures, and messaging apps usually strip image metadata and digital history."),
    h(
      "ul",
      { class: "diagnostic-clues", role: "list" },
      clues.map((clue) => h("li", {}, formatEmptyDiagnosticClue(clue))),
    ),
  );
}

function renderActionCards(cards, busyCardId = null) {
  if (!Array.isArray(cards) || cards.length === 0) return null;
  return h(
    "section",
    { class: "action-cards", "aria-label": "Suggested next steps" },
    h(
      "ul",
      { class: "action-cards-list", role: "list" },
      cards.slice(0, 2).map((itemCard) => {
        const isBusy = busyCardId === itemCard.id;
        const btnClass =
          itemCard.emphasis === "primary"
            ? "action-card-btn action-card-btn-primary"
            : itemCard.emphasis === "caution"
              ? "action-card-btn action-card-btn-caution"
              : "action-card-btn";
        const iconName =
          itemCard.id === "gps-privacy-scrubber"
            ? "pin"
            : itemCard.id === "run-deep-scan"
              ? "eye"
              : "info";
        return h(
          "li",
          {
            class: "action-card",
            dataset: { cardId: itemCard.id, emphasis: itemCard.emphasis || "secondary", kind: "action" },
          },
          h(
            "div",
            { class: "action-card-body" },
            h(
              "div",
              { class: "action-card-top" },
              h("span", { class: "action-card-icon-wrap", "aria-hidden": "true" }, icon(iconName, "action-card-icon")),
              h(
                "div",
                { class: "action-card-titles" },
                h("span", { class: "action-card-title" }, itemCard.title),
                itemCard.badge
                  ? h("span", { class: "action-card-badge", dataset: { emphasis: itemCard.emphasis || "secondary" } }, itemCard.badge)
                  : null,
              ),
            ),
            h("p", { class: "action-card-desc" }, itemCard.description),
          ),
          itemCard.ctaLabel && typeof itemCard.onClick === "function"
            ? h(
                "div",
                { class: "action-card-cta-wrap" },
                h(
                  "button",
                  {
                    type: "button",
                    class: btnClass,
                    disabled: isBusy,
                    "aria-busy": isBusy ? "true" : undefined,
                    onClick: itemCard.onClick,
                  },
                  isBusy ? "Working…" : itemCard.ctaLabel,
                ),
              )
            : null,
        );
      }),
    ),
  );
}

function deriveRecordedHistory(c2pa) {
  if (!c2pa || !c2pa.manifest_present) return null;
  const actions = Array.isArray(c2pa.actions) ? c2pa.actions : [];
  const ingredients = Array.isArray(c2pa.ingredients) ? c2pa.ingredients : [];
  if (actions.length === 0 && ingredients.length === 0) return null;
  const trust = c2pa.trust_status;
  const verification =
    trust === "Trusted"
      ? "From a record with a verified signature and trusted signer."
      : trust === "ValidUntrusted"
        ? "The record's signature is valid, but its signer is not trusted by the local policy."
        : trust === "Invalid"
          ? "This record failed verification. Treat these as unverified declarations."
          : "This record could not be fully verified. Treat these as unverified declarations.";
  return {
    verification,
    disclosure:
      "These are declarations in the active record, not a complete or independently verified history. Their order does not establish when they happened.",
    entries: actions.slice(0, 20).map((action) => ({
      label: C2PA_ACTION_LABELS[action.action] || action.action || "Other recorded action",
      description: action.ai_related
        ? action.scope === "Generation"
          ? "The source type declares AI-generated media."
          : "The source type declares AI-assisted editing."
        : action.scope === "Capture"
          ? "The source type declares capture by a device. This does not prove the scene is authentic."
          : "This action alone does not establish whether AI was used.",
    })),
    omittedActions: Math.max(0, actions.length - 20),
    sourceCount: ingredients.length,
    aiSourceCount: ingredients.filter((ing) => ing && ing.ai_related).length,
  };
}

function renderRecordedHistory(report) {
  const history = deriveRecordedHistory(report && report.c2pa_report);
  if (!history) return null;
  return h(
    "details",
    { class: "recorded-history" },
    h("summary", {}, "Recorded image history"),
    h("p", { class: "history-verification" }, history.verification),
    h("p", {}, history.disclosure),
    history.entries.length > 0
      ? h(
          "ul",
          { class: "history-actions" },
          history.entries.map((entry) =>
            h("li", {}, h("strong", {}, entry.label), h("p", {}, entry.description)),
          ),
        )
      : null,
    history.omittedActions > 0
      ? h(
          "p",
          {},
          `Showing the first 20 declarations. ${history.omittedActions} additional actions are omitted from this history summary.`,
        )
      : null,
    history.sourceCount > 0
      ? h(
          "p",
          {},
          `${history.sourceCount} source ${history.sourceCount === 1 ? "item is" : "items are"} listed in this record.${
            history.aiSourceCount > 0
              ? ` ${history.aiSourceCount} explicitly ${history.aiSourceCount === 1 ? "declares" : "declare"} AI-related material.`
              : " Their presence does not establish AI involvement."
          } Source files are not downloaded.`,
        )
      : null,
  );
}

function renderImageJourney(report) {
  const journey = report.image_journey || {};
  const steps = journey.steps || [];
  if (steps.length === 0) return null;
  return card(
    "Image journey",
    "Embedded declarations and unverified clues",
    [
      h("p", { class: "small muted" }, journey.summary || ""),
      h(
        "ol",
        { class: "journey-list" },
        steps.map((step) =>
          h(
            "li",
            { class: "journey-step", dataset: { tone: String(step.tone || "").toLowerCase() } },
            h("span", { class: "journey-node", "aria-hidden": "true" }),
            h(
              "div",
              { class: "journey-card" },
              h(
                "div",
                { class: "journey-head" },
                h("strong", {}, step.title || ""),
                badge(humanEnum(step.badge || ""), step.tone === "Verified" ? "ok" : step.tone === "Ai" ? "ai" : "caution"),
              ),
              h("p", { class: "small" }, step.detail || ""),
            ),
          ),
        ),
      ),
    ],
    badge(`${steps.length} entries`, "neutral"),
  );
}

function renderFindings(report) {
  const checks = Array.isArray(report.checks) ? report.checks : [];
  const flatFindings = [];
  for (const chk of checks) {
    const list = Array.isArray(chk.findings) ? chk.findings : [];
    for (const f of list) {
      flatFindings.push({ checkerId: chk.checker_id || "checker", checkerStatus: chk.status || "", finding: f });
    }
  }
  const total = flatFindings.length;
  const pageCount = Math.max(1, Math.ceil(total / FINDINGS_PER_PAGE));
  let currentPage = 0;

  const headingEl = h(
    "h4",
    { id: "evidence-findings-heading", class: "findings-subhead", tabindex: "-1" },
    `Findings (${total})`,
  );
  const listHost = h("div", { class: "findings-page-host" });
  const navHost = h("div", { class: "findings-nav-host" });

  function renderPage(focusHeading = false) {
    clear(listHost);
    clear(navHost);
    const start = currentPage * FINDINGS_PER_PAGE;
    const slice = flatFindings.slice(start, start + FINDINGS_PER_PAGE);
    if (slice.length === 0) {
      listHost.appendChild(h("p", { class: "small muted" }, "No findings from local checkers."));
    } else {
      listHost.appendChild(
        h(
          "ul",
          { class: "finding-list" },
          slice.map(({ checkerId, finding: f }) =>
            h(
              "li",
              { class: "finding-item", dataset: { detection: String(f.detection || "").toLowerCase() } },
              h(
                "div",
                { class: "finding-head" },
                h("strong", {}, humanEnum(f.kind || "finding")),
                h("span", { class: "small muted" }, checkerId),
                f.technique ? h("code", {}, f.technique) : null,
                badge(
                  humanEnum(f.detection || ""),
                  f.detection === "Detected" ? (f.ai_related ? "ai" : "caution") : "neutral",
                ),
              ),
              f.summary ? h("p", { class: "small" }, f.summary) : null,
            ),
          ),
        ),
      );
    }

    if (pageCount > 1) {
      const from = start + 1;
      const to = Math.min(start + FINDINGS_PER_PAGE, total);
      navHost.appendChild(
        h(
          "nav",
          { class: "evidence-pagination", "aria-label": "Evidence pages" },
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              disabled: currentPage === 0,
              onClick: () => {
                if (currentPage > 0) {
                  currentPage -= 1;
                  renderPage(true);
                }
              },
            },
            "Previous findings",
          ),
          h(
            "span",
            { id: "evidence-page-status", role: "status", "aria-live": "polite" },
            `Showing ${from}–${to} of ${total} findings`,
          ),
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              disabled: currentPage + 1 >= pageCount,
              onClick: () => {
                if (currentPage + 1 < pageCount) {
                  currentPage += 1;
                  renderPage(true);
                }
              },
            },
            "Next findings",
          ),
        ),
      );
    }

    if (focusHeading) {
      headingEl.focus();
    }
  }

  renderPage(false);

  const checkerCoverage =
    checks.length > 0
      ? h(
          "ul",
          { class: "checker-coverage-pills", role: "list", "aria-label": "Checker statuses" },
          checks.map((chk) =>
            h(
              "li",
              { class: "checker-coverage-pill" },
              h("span", {}, chk.checker_id || "checker"),
              badge(humanEnum(chk.status || ""), chk.status === "Completed" ? "ok" : "warn"),
            ),
          ),
        )
      : null;

  return card(
    "Evidence & coverage",
    "All local checker outcomes",
    [checkerCoverage, headingEl, listHost, navHost],
    badge(`${checks.length} checkers · ${total} findings`, "neutral"),
  );
}

function buildMetadataRows(report) {
  const rows = [];
  const safe = report.forensic_context?.safe_inventory || [];
  safe.forEach((entry, i) => {
    rows.push({
      id: entry.id || `inv-${i}`,
      category: humanEnum(entry.category || "File"),
      label: entry.label || "",
      value: entry.value || "",
      source: entry.source || "",
      redacted: false,
    });
  });
  const entries = report.metadata_summary?.entries || [];
  entries.forEach((entry, i) => {
    rows.push({
      id: `meta-entry-${i}`,
      category: humanEnum(entry.source || "Metadata"),
      label: entry.key || entry.field_path || "Metadata entry",
      value: entry.redacted ? entry.value || "[Redacted for privacy]" : entry.value || "",
      source: humanEnum(entry.source || ""),
      redacted: Boolean(entry.redacted),
    });
  });
  return rows;
}

function renderMetadataCard(item) {
  const report = item.report;
  const rows = buildMetadataRows(report);
  const copyStatus = h("p", { class: "inline-status", role: "status", "aria-live": "polite" });
  const searchInput = h("input", {
    type: "search",
    id: "metadata-search",
    placeholder: "Search labels, values, sources…",
    "aria-label": "Search metadata",
  });
  const categories = Array.from(new Set(rows.map((r) => r.category))).sort();
  const filterSelect = h(
    "select",
    { id: "metadata-filter", "aria-label": "Filter metadata by category" },
    h("option", { value: "all" }, `All categories (${rows.length})`),
    categories.map((c) => h("option", { value: c }, `${c} (${rows.filter((r) => r.category === c).length})`)),
  );
  const tbody = h("tbody");

  function renderRows() {
    const needle = searchInput.value.trim().toLowerCase();
    const activeCat = filterSelect.value;
    const filtered = rows.filter((row) => {
      if (activeCat !== "all" && row.category !== activeCat) return false;
      if (!needle) return true;
      return [row.label, row.value, row.source, row.category].some((part) => String(part).toLowerCase().includes(needle));
    });
    clear(tbody);
    for (const row of filtered) {
      tbody.appendChild(
        h(
          "tr",
          {},
          h("td", {}, h("span", { class: "pill" }, row.category || "Metadata")),
          h("td", {}, h("strong", {}, row.label), row.redacted ? badge("Redacted", "caution") : null),
          h("td", { class: "mono metadata-value" }, row.value),
          h("td", {}, row.source || ""),
          h(
            "td",
            {},
            h(
              "button",
              {
                type: "button",
                class: "button button-small copy-btn",
                disabled: row.redacted || !row.value || row.value === "[Redacted for privacy]",
                onClick: async () => {
                  const ok = await copyText(row.value);
                  setStatus(copyStatus, ok ? `Copied ${row.label}.` : "Clipboard unavailable.", ok ? "ok" : "error");
                },
              },
              icon("copy"),
              "Copy",
            ),
          ),
        ),
      );
    }
    if (filtered.length === 0) {
      tbody.appendChild(h("tr", {}, h("td", { colspan: "5", class: "muted" }, "No metadata entries match your filter.")));
    }
  }
  searchInput.addEventListener("input", renderRows);
  filterSelect.addEventListener("change", renderRows);
  renderRows();

  return card(
    "Metadata table",
    "Searchable, sanitised EXIF / XMP / IPTC / PNG text",
    [
      h("div", { class: "metadata-controls" }, h("div", { class: "field-grow" }, searchInput), filterSelect),
      copyStatus,
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          { class: "data-table metadata-table" },
          h("thead", {}, h("tr", {}, h("th", {}, "Category"), h("th", {}, "Label"), h("th", {}, "Value"), h("th", {}, "Source"), h("th", {}, "Copy"))),
          tbody,
        ),
      ),
    ],
    badge(`${rows.length} entries`, "neutral"),
    "metadata-card",
  );
}

function normalizeSegmentKind(kind) {
  const k = String(kind || "unknown").toLowerCase();
  return CONTAINER_KIND_META[k] ? k : "unknown";
}

function buildContainerProportionalBar(cs, onSelectKind) {
  const segments = Array.isArray(cs?.segments) ? cs.segments : [];
  if (segments.length === 0) return null;

  const totals = new Map();
  let sumBytes = 0;
  for (const seg of segments) {
    const k = normalizeSegmentKind(seg.kind);
    const len = Math.max(0, Number(seg.length) || 0);
    totals.set(k, (totals.get(k) || 0) + len);
    sumBytes += len;
  }
  const trailing = Math.max(0, Number(cs.trailing_bytes) || 0);
  if (trailing > 0 && !totals.has("trailer")) {
    totals.set("trailer", trailing);
    sumBytes += trailing;
  }
  const denom = Math.max(1, sumBytes, Number(cs.total_bytes) || 0);

  const orderedKinds = Array.from(totals.entries())
    .filter(([, bytes]) => bytes > 0)
    .sort((a, b) => (CONTAINER_KIND_META[a[0]]?.order ?? 9) - (CONTAINER_KIND_META[b[0]]?.order ?? 9));

  if (orderedKinds.length === 0) return null;

  // Compute proportional widths in SVG 0..1000 coordinate space (min 14 units so small headers/C2PA stay visible).
  const VIEW_W = 1000;
  const MIN_W = 14;
  const rawWidths = orderedKinds.map(([, bytes]) => Math.max(MIN_W, (bytes / denom) * VIEW_W));
  const rawSum = rawWidths.reduce((a, b) => a + b, 0);
  const scale = rawSum > 0 ? VIEW_W / rawSum : 1;

  let cursor = 0;
  const rects = orderedKinds.map(([kind, bytes], idx) => {
    const isLast = idx === orderedKinds.length - 1;
    const w = isLast ? Math.max(1, VIEW_W - cursor) : Math.max(1, Math.round(rawWidths[idx] * scale));
    const pct = ((bytes / denom) * 100).toFixed(1);
    const meta = CONTAINER_KIND_META[kind] || CONTAINER_KIND_META.unknown;
    const rectEl = svg(
      "rect",
      {
        x: String(cursor),
        y: "0",
        width: String(w),
        height: "28",
        class: "container-bar-seg",
        "data-kind": kind,
        tabindex: "0",
        role: "button",
        "aria-label": `${meta.label}: ${formatBytes(bytes)} (${pct}%)`,
        onClick: () => onSelectKind(kind),
      },
      svg("title", {}, `${meta.label}: ${formatBytes(bytes)} (${pct}%)`),
    );
    rectEl.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        onSelectKind(kind);
      }
    });
    cursor += w;
    return rectEl;
  });

  const barSvg = svg(
    "svg",
    {
      class: "container-bar-svg",
      viewBox: `0 0 ${VIEW_W} 28`,
      preserveAspectRatio: "none",
      role: "img",
      "aria-label": `Proportional file byte layout: ${orderedKinds
        .map(([k, b]) => `${(CONTAINER_KIND_META[k] || CONTAINER_KIND_META.unknown).label} ${((b / denom) * 100).toFixed(1)}%`)
        .join(", ")}`,
    },
    ...rects,
  );

  const legendButtons = new Map();
  const allBtn = h(
    "button",
    {
      type: "button",
      class: "container-legend-btn",
      dataset: { kind: "all" },
      "aria-pressed": "true",
      onClick: () => onSelectKind("all"),
    },
    h("span", { class: "container-legend-name" }, "All"),
    h("span", { class: "container-legend-val mono" }, formatBytes(denom)),
  );
  legendButtons.set("all", allBtn);

  const legendItems = orderedKinds.map(([kind, bytes]) => {
    const meta = CONTAINER_KIND_META[kind] || CONTAINER_KIND_META.unknown;
    const pct = ((bytes / denom) * 100).toFixed(1);
    const btn = h(
      "button",
      {
        type: "button",
        class: "container-legend-btn",
        dataset: { kind },
        "aria-pressed": "false",
        onClick: () => onSelectKind(kind),
      },
      h("span", { class: "container-swatch", dataset: { kind }, "aria-hidden": "true" }),
      h("span", { class: "container-legend-name" }, meta.label),
      h("span", { class: "container-legend-val mono" }, `${formatBytes(bytes)} · ${pct}%`),
    );
    legendButtons.set(kind, btn);
    return h("li", {}, btn);
  });

  const wrap = h(
    "div",
    { class: "container-bar-wrap" },
    barSvg,
    h("ul", { class: "container-bar-legend", role: "list", "aria-label": "Filter segments by category" }, h("li", {}, allBtn), ...legendItems),
  );

  return {
    el: wrap,
    setActiveKind(activeKind) {
      for (const [k, btn] of legendButtons) {
        btn.setAttribute("aria-pressed", k === activeKind ? "true" : "false");
      }
      for (const r of rects) {
        const rk = r.getAttribute("data-kind");
        if (activeKind === "all" || rk === activeKind) r.removeAttribute("data-dimmed");
        else r.setAttribute("data-dimmed", "true");
      }
    },
  };
}

function renderContainerAndExportsCard(ctx, item) {
  const report = item.report;
  const cs = report.container_structure;
  const flags = item.deep ? 2 : 0;
  const statusEl = h("p", { class: "inline-status", role: "status", "aria-live": "polite" });

  const mkBtn = (id, label, handler) =>
    h(
      "button",
      {
        type: "button",
        class: "button button-small",
        id,
        onClick: async () => {
          try {
            await handler();
          } catch (err) {
            setStatus(statusEl, err && err.message ? err.message : "Export failed.", "error");
          }
        },
      },
      icon("download"),
      label,
    );

  const segments = Array.isArray(cs?.segments) ? cs.segments : [];
  let activeKind = "all";
  let showAllSegments = false;
  const segmentHost = h("div", { class: "container-segment-host" });
  let barHandle = null;

  function renderSegmentList() {
    clear(segmentHost);
    if (!cs) {
      segmentHost.appendChild(h("p", { class: "small muted" }, "Container structure not reported."));
      return;
    }
    const filtered =
      activeKind === "all"
        ? segments
        : segments.filter((seg) => normalizeSegmentKind(seg.kind) === activeKind);
    const limit = showAllSegments ? filtered.length : Math.min(filtered.length, 60);
    if (filtered.length === 0) {
      segmentHost.appendChild(h("p", { class: "small muted" }, "No segments in this category."));
      return;
    }
    segmentHost.appendChild(
      h(
        "ol",
        { class: "container-tree", "aria-label": "Container segment tree" },
        filtered.slice(0, limit).map((seg, idx) =>
          h(
            "li",
            { class: "container-node", dataset: { kind: normalizeSegmentKind(seg.kind) } },
            h("span", { class: "container-offset mono" }, `0x${Number(seg.offset || 0).toString(16).toUpperCase().padStart(6, "0")}`),
            h("span", { class: "container-tag mono" }, seg.tag || `#${idx}`),
            h("span", { class: "container-label" }, seg.label || ""),
            h("span", { class: "container-length mono" }, `${formatNumber(seg.length || 0)} B`),
          ),
        ),
      ),
    );
    if (filtered.length > limit) {
      segmentHost.appendChild(
        h(
          "button",
          {
            type: "button",
            class: "button button-small container-more-btn",
            onClick: () => {
              showAllSegments = true;
              renderSegmentList();
            },
          },
          `Show all ${filtered.length} segments`,
        ),
      );
    }
  }

  if (cs && segments.length > 0) {
    barHandle = buildContainerProportionalBar(cs, (kind) => {
      activeKind = activeKind === kind && kind !== "all" ? "all" : kind;
      if (barHandle) barHandle.setActiveKind(activeKind);
      renderSegmentList();
    });
  }
  renderSegmentList();

  const trailingCallout =
    cs && Number(cs.trailing_bytes || 0) > 0
      ? h(
          "div",
          { class: "container-trailing-callout", role: "note", "aria-label": "Trailing bytes warning" },
          h(
            "div",
            { class: "container-trailing-head" },
            icon("alert", "container-trailing-icon"),
            h(
              "p",
              { class: "container-trailing-title" },
              `${formatNumber(cs.trailing_bytes)} trailing ${Number(cs.trailing_bytes) === 1 ? "byte" : "bytes"} found after end-of-image marker — unusual appended data (clue, not proof).`,
            ),
          ),
        )
      : null;

  return card(
    "Container structure & raw exports",
    "Original byte layout & sanitised Blood Wasm downloads",
    [
      barHandle ? barHandle.el : null,
      trailingCallout,
      segmentHost,
      h(
        "div",
        { class: "export-button-grid" },
        mkBtn("export-json-btn", "Download JSON", () => {
          downloadText(JSON.stringify(report, null, 2) + "\n", "slop-check-report.json", "application/json;charset=utf-8");
          setStatus(statusEl, "Downloaded sanitised JSON report.", "ok");
        }),
        mkBtn("export-md-btn", "Download Markdown", () => {
          const md = ctx.wasm.exportMarkdown(item.bytes, flags);
          downloadText(md, "slop-check-report.md", "text/markdown;charset=utf-8");
          setStatus(statusEl, "Downloaded Markdown report.", "ok");
        }),
        mkBtn("export-svg-btn", "Download Verdict Card SVG", () => {
          const svgOut = buildVerdictCardSvg(ctx, item);
          downloadText(svgOut, "slop-check-card.svg", "image/svg+xml;charset=utf-8");
          setStatus(statusEl, "Downloaded Verdict Card SVG.", "ok");
        }),
        mkBtn("export-html-btn", "Download Printable HTML", () => {
          const htmlOut = ctx.wasm.exportPrintableHtml(item.bytes, flags);
          downloadText(htmlOut, "slop-check-report.html", "text/html;charset=utf-8");
          setStatus(statusEl, "Downloaded printable HTML report.", "ok");
        }),
      ),
      statusEl,
    ],
    badge(cs ? `${segments.length} segments` : "Exports", "neutral"),
  );
}

function renderCheckingSkeleton(item) {
  const skeletonLayers = [
    "Digital signature & watermarks",
    "File info & software tags",
    "Pixel check",
    "Visual AI scan",
  ];
  return h(
    "article",
    { class: "result result-checking", id: "result-region", dataset: { outcome: "checking" } },
    h(
      "div",
      { class: "sunny-reply pf-res-grid" },
      h(
        "div",
        { class: "sunny-friend pf-res-left" },
        h(
          "figure",
          { class: "result-photo-card pf-specimen" },
          h("span", { class: "pf-tape", "aria-hidden": "true" }),
          item.previewUrl
            ? h("img", { src: item.previewUrl, alt: "Preview of image being checked", class: "pf-skeleton-img" })
            : h("div", { class: "pf-skeleton-photo", "aria-hidden": "true" }),
          h(
            "figcaption",
            { class: "result-photo-meta" },
            h("span", {}, sourceKindLabel(item.sourceKind)),
            item.bytes ? [h("span", { "aria-hidden": "true" }, "·"), h("span", {}, formatBytes(item.bytes.length))] : null,
          ),
        ),
        h(
          "p",
          { class: "pf-orig-note" },
          h("b", {}, "Original bytes, untouched."),
          " Every check reads the exact file you gave us. Nothing leaves your device.",
        ),
      ),
      h(
        "div",
        { class: "sunny-speech pf-label-sheet pf-label-skeleton headline", role: "status", "aria-live": "polite" },
        h(
          "div",
          { class: "pf-lbl-head" },
          h("h2", { class: "pf-lbl-h" }, "Image Facts"),
          h("span", { class: "pf-skeleton-pill" }, "Checking…"),
        ),
        h(
          "div",
          { class: "pf-lbl-serving" },
          h("b", {}, "Serving"),
          " ",
          h("span", { class: "source-label" }, sourceKindLabel(item.sourceKind)),
          " · Reading local bytes…",
        ),
        h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
        h(
          "div",
          { class: "pf-answer pf-skeleton-answer" },
          h(
            "div",
            { class: "speech-meta pf-answer-k" },
            h("span", { class: "spinner", "aria-hidden": "true" }),
            h("span", { class: "pf-answer-kicker" }, "Inspecting locally"),
          ),
          h("h3", {}, "Checking this image on your device…"),
          h(
            "p",
            { class: "speech-answer" },
            "Reading signatures, container metadata, watermarks, and pixel patterns in WebAssembly. No bytes are uploaded.",
          ),
        ),
        h("div", { class: "pf-rule-m", "aria-hidden": "true" }),
        h(
          "ul",
          { class: "signal-simple-list pf-facts-list", role: "list" },
          skeletonLayers.map((title) =>
            h(
              "li",
              { class: "signal-simple-row pf-fact-row pf-skeleton-row" },
              h(
                "div",
                { class: "pf-fact-main" },
                h("span", { class: "pf-row-name" }, title),
                h("span", { class: "pf-skeleton-bar", "aria-hidden": "true" }),
              ),
              h("div", { class: "pf-fact-val" }, h("span", { class: "pf-skeleton-bar pf-skeleton-bar-sm", "aria-hidden": "true" })),
            ),
          ),
        ),
      ),
    ),
  );
}

// ---------- Main ResultView (1:1 slop.maybalco.com Nutrition Label + 4-Tab Workbench) ----------

export function renderResultView(container, ctx, item) {
  clear(container);
  const report = item.report;
  if (!report) {
    if (item.status === "error") {
      container.appendChild(
        h(
          "section",
          { class: "card", role: "alert" },
          h("h2", { class: "section-title" }, "Image could not be inspected"),
          h("p", { class: "section-sub" }, item.error || "This file could not be read locally."),
        ),
      );
    } else {
      container.appendChild(renderCheckingSkeleton(item));
    }
    return { destroy() {} };
  }

  const info = report.image_info || {};
  const fc = report.forensic_context || {};
  const hasGpsTag = Boolean(fc.has_gps || (report.metadata_summary && report.metadata_summary.has_gps));
  const captureCtx = extractCaptureContext(report);
  const smartState = getSmartFlowState(item);
  let activeTab = TABS.some((t) => t.id === item.uiTab) ? item.uiTab : "overview";
  let labelDensity = item.labelDensity === "full" ? "full" : "plain";
  let forensicsHandle = null;
  let compactVisualHandle = null;
  let techVisualHandle = null;
  let destroyed = false;

  function canAutoStraightenPoster() {
    return Boolean(
      captureCtx.recapture &&
        captureCtx.recapture.likelihoodTier === "likely-print-recapture" &&
        smartState.posterQuad &&
        smartState.posterQuad.detected &&
        Array.isArray(smartState.posterQuad.tl),
    );
  }

  function showRecaptureBanner() {
    return Boolean(captureCtx.recapture);
  }

  function showScreenshotBanner() {
    return Boolean(
      !showRecaptureBanner() &&
        smartState.screenshotCrop &&
        smartState.screenshotCrop.detected &&
        smartState.screenshotCrop.crop_rect,
    );
  }

  function runSmartVisualScan(tier = "standard") {
    if (canAutoStraightenPoster() && ctx.wasm && typeof ctx.wasm.rectifyPosterPng === "function") {
      try {
        const pq = smartState.posterQuad;
        const coords = { tl: pq.tl, tr: pq.tr, br: pq.br, bl: pq.bl };
        const png = ctx.wasm.rectifyPosterPng(item.bytes, coords, 1);
        void triggerVisualScan(ctx, item, tier === "deep" ? "deep" : "poster", false, {
          rectifiedBytes: png,
          descreen: true,
        });
        return;
      } catch {
        openPosterDrawer(ctx, item);
        return;
      }
    }
    if (showScreenshotBanner()) {
      const cr = smartState.screenshotCrop.crop_rect;
      void triggerVisualScan(ctx, item, tier, false, {
        cropRect: {
          x: Number(cr.x) || 0,
          y: Number(cr.y) || 0,
          width: Number(cr.width) || 1,
          height: Number(cr.height) || 1,
        },
        cropSource: "auto-screenshot",
      });
      return;
    }
    const existingOpts = getVisualScanState(item).lastScanOpts;
    void triggerVisualScan(ctx, item, tier, false, tier === "deep" ? existingOpts : null);
  }

  function destroyLabHandles() {
    if (forensicsHandle) {
      try {
        forensicsHandle.destroy();
      } catch {}
      forensicsHandle = null;
    }
    if (techVisualHandle) {
      try {
        techVisualHandle.destroy();
      } catch {}
      techVisualHandle = null;
    }
  }

  function destroyCompactVisual() {
    if (compactVisualHandle) {
      try {
        compactVisualHandle.destroy();
      } catch {}
      compactVisualHandle = null;
    }
  }

  // Dynamic hosts inside the Nutrition Label so visual scan & density toggle update cleanly without rebuilding the whole page
  const labelSheet = h("div", { class: "sunny-speech pf-label-sheet headline" });
  const bannerHost = h("div", { class: "capture-banner-host" });
  const copyStatusEl = h("p", { class: "copy-status", id: "result-copy-status", role: "status", "aria-live": "polite", hidden: true });
  const copyFallbackHost = h("div", { class: "copy-fallback-host", hidden: true });
  const tabPanelHost = h("div", { class: "workbench-panel-host", id: "workbench-panel" });
  const tabButtons = new Map();

  function renderCaptureBanner() {
    clear(bannerHost);
    if (showRecaptureBanner()) {
      const rc = captureCtx.recapture;
      const autoReady = canAutoStraightenPoster();
      const chipText =
        rc.likelihoodTier === "likely-print-recapture"
          ? "Printed poster detected"
          : rc.surfaceClassification === "likely-screen"
            ? "Screen photo detected"
            : "Photo of a print or screen";
      const copyTextBanner = autoReady
        ? "We spotted a printed poster and found its corners. Straightening the edges and smoothing printer dots gives a clearer visual check on your device — original bytes stay untouched."
        : rc.note ||
          "Printing or photographing a screen strips original digital labels. Straighten the artwork corners before running a visual scan.";
      bannerHost.appendChild(
        h(
          "aside",
          {
            class: "recapture-banner",
            "aria-label": "Printed poster or screen capture notice",
            dataset: {
              recaptureTier: rc.likelihoodTier,
              surface: rc.surfaceClassification,
            },
          },
          h(
            "div",
            { class: "recapture-banner-body" },
            h("span", { class: "recapture-banner-chip" }, chipText),
            h("p", { class: "recapture-banner-copy" }, copyTextBanner),
          ),
          h(
            "button",
            {
              type: "button",
              class: autoReady ? "button button-small recapture-banner-btn" : "button-primary recapture-banner-btn",
              id: "recapture-banner-btn",
              onClick: () => openPosterDrawer(ctx, item),
            },
            autoReady ? "Adjust corners" : "Straighten poster & scan artwork",
          ),
        ),
      );
      return;
    }

    if (showScreenshotBanner()) {
      const sc = smartState.screenshotCrop;
      const trimmedPct = Math.round((Number(sc.removed_area_fraction) || 0) * 100);
      const chipText =
        sc.kind === "letterbox"
          ? trimmedPct > 0
            ? `Letterbox screenshot · ${trimmedPct}% borders`
            : "Letterbox screenshot"
          : trimmedPct > 0
            ? `Phone screenshot · ${trimmedPct}% UI bars`
            : "Phone screenshot detected";
      const copyTextBanner =
        sc.summary ||
        "App bars, status bars, or borders can distract visual checks. Auto-crop trims them on a temporary copy without modifying your original bytes.";
      bannerHost.appendChild(
        h(
          "aside",
          {
            class: "screenshot-banner",
            "aria-label": "Phone screenshot auto-crop notice",
            dataset: {
              layoutKind: sc.kind || "screenshot",
              chromeTheme: sc.chrome_theme || "unknown",
            },
          },
          h(
            "div",
            { class: "screenshot-banner-body" },
            h("span", { class: "screenshot-banner-chip" }, chipText),
            h("p", { class: "screenshot-banner-copy" }, copyTextBanner),
          ),
          h(
            "button",
            {
              type: "button",
              class: "button button-small screenshot-banner-btn",
              id: "screenshot-banner-btn",
              onClick: () => openScreenshotDrawer(ctx, item),
            },
            "Adjust crop",
          ),
        ),
      );
    }
  }

  function scrollToEl(el) {
    if (!el) return;
    const reduced =
      typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
  }

  function renderNutritionLabel() {
    destroyCompactVisual();
    clear(labelSheet);
    const vState = getVisualScanState(item);
    const meta = deriveEvidenceMeta(report, vState.result, item.fusedSignalFusion || null);
    labelSheet.className = `sunny-speech pf-label-sheet headline headline-${meta.kindKebab}`;
    labelSheet.dataset.tone = meta.tone;

    const plainBtn = h(
      "button",
      {
        type: "button",
        "aria-pressed": labelDensity === "plain" ? "true" : "false",
        onClick: () => {
          if (labelDensity !== "plain") {
            labelDensity = "plain";
            item.labelDensity = "plain";
            renderNutritionLabel();
          }
        },
      },
      "Plain",
    );
    const fullBtn = h(
      "button",
      {
        type: "button",
        "aria-pressed": labelDensity === "full" ? "true" : "false",
        onClick: () => {
          if (labelDensity !== "full") {
            labelDensity = "full";
            item.labelDensity = "full";
            renderNutritionLabel();
          }
        },
      },
      "Full label",
    );

    const pillIcon =
      meta.tone === "verified"
        ? icon("check", "verdict-pill-icon")
        : meta.tone === "ai" || meta.tone === "conflict" || meta.tone === "caution"
          ? icon("alert", "verdict-pill-icon")
          : icon("info", "verdict-pill-icon");

    // 4-Layer Nutrition Table rows
    const autoPosterReady = canAutoStraightenPoster();
    const autoShotReady = showScreenshotBanner();
    const showTopSmartCta =
      !vState.result &&
      vState.status !== "running" &&
      report.signal_fusion?.tier !== "VerifiedAi" &&
      (autoPosterReady || autoShotReady);

    const layers = Array.isArray(report.signal_fusion?.layers) ? report.signal_fusion.layers : [];
    const layerItems = layers.map((layer) => {
      const lMeta = SIMPLE_LAYER_META[layer.id] || { title: layer.title || humanEnum(layer.id), kebab: String(layer.id).toLowerCase() };
      const stKebab = effectiveLayerStatus(layer, vState, report);
      const strength = deriveNutritionStrength(layer.id, stKebab);
      const summary = simpleSummaryForLayer(layer, vState, report);
      const showInlineRun =
        layer.id === "VisualModel" && stKebab === "not-run" && vState.status !== "running" && !showTopSmartCta;

      let subAction = null;
      if (layer.id === "PixelForensics" && stKebab !== "not-run") {
        subAction = h(
          "div",
          { class: "signal-layer-action" },
          h(
            "button",
            {
              type: "button",
              class: "signal-action-link",
              onClick: () => selectTab("technical", "pixels"),
            },
            "View heatmap",
          ),
        );
      } else if (layer.id === "VisualModel" && vState.status === "running") {
        subAction = h(
          "div",
          { class: "signal-layer-action" },
          h(
            "span",
            { class: "signal-layer-running", role: "status" },
            h("span", { class: "signal-mini-spinner", "aria-hidden": "true" }),
            vState.progress ? `Scanning (${Math.round(vState.progress.percent || 0)}%)…` : "Running Visual AI Scan…",
          ),
          h(
            "button",
            {
              type: "button",
              class: "signal-action-link",
              onClick: () => cancelVisualScan(item),
            },
            "Cancel",
          ),
        );
      } else if (layer.id === "VisualModel" && vState.result) {
        subAction = h(
          "div",
          { class: "signal-layer-action" },
          h(
            "button",
            {
              type: "button",
              class: "signal-action-link",
              onClick: () => selectTab("technical", "visual"),
            },
            "View scan",
          ),
        );
      }

      return h(
        "li",
        {
          class: "signal-simple-row pf-fact-row",
          dataset: { layer: lMeta.kebab, status: stKebab },
        },
        h(
          "div",
          { class: "pf-fact-main" },
          h("span", { class: "signal-simple-title pf-row-name" }, lMeta.title),
          h(
            "div",
            { class: "pf-fact-sub" },
            h("p", { class: "signal-layer-summary pf-row-note" }, summary),
            subAction,
          ),
        ),
        h(
          "div",
          { class: "pf-fact-val" },
          showInlineRun
            ? h(
                "button",
                {
                  type: "button",
                  class: "pf-run-btn sunny-ai-cta-btn",
                  id: "inline-visual-run-btn",
                  onClick: () => runSmartVisualScan("standard"),
                },
                "Run Visual AI Scan",
              )
            : h(
                "span",
                {
                  class: "pf-str signal-status-badge",
                  dataset: { k: strength.kind, status: stKebab },
                  title: layer.badge || strength.label,
                },
                strength.label,
              ),
        ),
      );
    });

    // Extra nutrition rows: AI tool named + Location tag
    const gen = report.generator_attribution || {};
    const primaryGen = (gen.entries && gen.entries[0]) || null;
    const aiToolNote =
      gen.status === "AttributedVerified" && primaryGen
        ? `${primaryGen.tool_name} · verified in signed record`
        : gen.status === "AttributedClue" && primaryGen
          ? `${primaryGen.tool_name} · stated in an unsigned tag`
          : gen.status === "UnknownUnmarked"
            ? "Unknown — pixels can't tell us which tool"
            : "None stated in the file";
    const aiToolKind =
      gen.status === "AttributedVerified" ? "proof" : gen.status === "AttributedClue" ? "clue" : "none";
    const aiToolLabel = aiToolKind === "proof" ? "Proof" : aiToolKind === "clue" ? "Clue" : "None";

    const extraRows = h(
      "div",
      { class: "pf-extra-rows" },
      h(
        "div",
        { class: "pf-fact-row pf-extra-row" },
        h(
          "div",
          { class: "pf-fact-main" },
          h("span", { class: "pf-row-name" }, "AI tool named"),
          h("p", { class: "pf-row-note" }, aiToolNote),
        ),
        h("div", { class: "pf-fact-val" }, h("span", { class: "pf-str", dataset: { k: aiToolKind } }, aiToolLabel)),
      ),
      h(
        "div",
        { class: "pf-fact-row pf-extra-row" },
        h(
          "div",
          { class: "pf-fact-main" },
          h("span", { class: "pf-row-name" }, "Location tag"),
          h(
            "div",
            { class: "pf-fact-sub" },
            h(
              "p",
              { class: "pf-row-note" },
              hasGpsTag
                ? "GPS coordinates stored inside this file (kept hidden until revealed)."
                : "None in this file",
            ),
            hasGpsTag
              ? h(
                  "button",
                  {
                    type: "button",
                    class: "signal-action-link",
                    onClick: () => selectTab("privacy"),
                  },
                  "Reveal or strip",
                )
              : null,
          ),
        ),
        h(
          "div",
          { class: "pf-fact-val" },
          h("span", { class: "pf-str", dataset: { k: hasGpsTag ? "record" : "none" } }, hasGpsTag ? "Found" : "None"),
        ),
      ),
    );

    // Optional Full Label details block
    let fullBlock = null;
    if (labelDensity === "full") {
      const fullRows = [];
      if (report.sha256) fullRows.push({ label: "SHA-256", value: report.sha256, mono: true });
      const blocks = fc.blocks || {};
      const blockNames = [
        blocks.has_exif ? "EXIF" : null,
        blocks.has_xmp ? "XMP" : null,
        blocks.has_iptc ? "IPTC" : null,
        blocks.has_icc ? "ICC" : null,
        blocks.has_png_text ? "PNG text" : null,
        report.c2pa_report && report.c2pa_report.manifest_present ? "C2PA" : null,
      ].filter(Boolean);
      fullRows.push({
        label: "Container",
        value: `${fileTypeLabel(info)} · ${formatDimensions(info.width, info.height)} · ${formatBytes(info.bytes || item.bytes.length)}${blockNames.length ? ` · ${blockNames.join(", ")}` : ""}`,
      });
      if (fc.camera) {
        const camParts = [fc.camera.make, fc.camera.model].filter(Boolean).join(" ").trim();
        if (camParts) fullRows.push({ label: "Camera (editable)", value: camParts });
      }
      if (report.c2pa_report && report.c2pa_report.manifest_present) {
        const sig = report.c2pa_report.signature || {};
        const signerName = sig.issuer || sig.common_name || "Signed record";
        const signerText =
          report.c2pa_report.trust_status === "Trusted"
            ? `${signerName} — verified on trust list`
            : report.c2pa_report.trust_status === "ValidUntrusted"
              ? `${signerName} — outside the trust list`
              : "Signature validation failed";
        fullRows.push({ label: "Signer", value: signerText });
      } else {
        fullRows.push({ label: "Signer", value: "None attached" });
      }
      fullBlock = h(
        "div",
        { class: "pf-full-block", "aria-label": "Full image facts details" },
        fullRows.map((row) =>
          h(
            "div",
            { class: "pf-fact-row pf-full-row" },
            h(
              "div",
              { class: "pf-fact-main" },
              h("span", { class: "pf-row-name" }, row.label),
              h("p", { class: row.mono ? "pf-row-note pf-mono" : "pf-row-note" }, row.value),
            ),
          ),
        ),
      );
    }

    const afterListHost = h("div", { class: "pf-after-list" });
    const showCompactVisual =
      vState.result !== null || vState.status === "error" || vState.status === "running";

    const smartCtaBlock = showTopSmartCta
      ? h(
          "div",
          { class: "sunny-ai-cta pf-inline-cta" },
          h(
            "div",
            { class: "sunny-ai-cta-main" },
            h(
              "p",
              { class: "sunny-ai-cta-copy" },
              autoPosterReady
                ? "Printed poster found — straightens and de-screens the artwork on a temporary copy before scanning on your device."
                : "Phone screenshot found — crops out app bars on a temporary copy before scanning on your device.",
            ),
            h(
              "button",
              {
                type: "button",
                class: "button-primary sunny-ai-cta-btn",
                id: "inline-visual-run-btn",
                onClick: () => runSmartVisualScan("standard"),
              },
              autoPosterReady ? "Auto-straighten & scan poster" : "Auto-crop & scan with AI",
            ),
          ),
        )
      : null;

    labelSheet.append(
      ...[
        h(
          "div",
          { class: "pf-lbl-head" },
          h("h2", { class: "pf-lbl-h" }, "Image Facts"),
          h("div", { class: "pf-density", role: "group", "aria-label": "Label detail" }, plainBtn, fullBtn),
        ),
        h(
          "div",
          { class: "pf-lbl-serving" },
          h("b", {}, "Serving"),
          " ",
          h("span", { class: "source-label" }, sourceKindLabel(item.sourceKind)),
          ` · ${fileTypeLabel(info)} · ${formatDimensions(info.width, info.height)} · ${formatBytes(info.bytes || item.bytes.length)}`,
        ),
        h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
        h(
          "div",
          { class: "pf-answer" },
          h(
            "div",
            { class: "speech-meta pf-answer-k" },
            h("i", { class: "pf-tone-sq", "aria-hidden": "true" }),
            h("span", { class: "pf-answer-kicker" }, "The answer"),
            h(
              "span",
              { class: "verdict-pill", dataset: { kind: meta.kindKebab, tone: meta.tone } },
              pillIcon,
              h("span", {}, meta.pillLabel),
            ),
          ),
          h("h3", {}, h("mark", {}, meta.title)),
          h("p", { class: "speech-answer" }, meta.detail),
        ),
        h("div", { class: "pf-rule-m", "aria-hidden": "true" }),
        h(
          "div",
          {
            class: "evidence-guide evidence-guide-inline pf-todo",
            "aria-label": "Understanding this result",
            dataset: { strength: meta.strength },
          },
          h("span", { class: "evidence-strength visually-hidden" }, meta.pillLabel),
          h("b", {}, "Do this"),
          h("p", { class: "evidence-next" }, meta.nextStep),
        ),
        renderForensicLedger(report),
        smartCtaBlock,
        h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
        h(
          "section",
          {
            class: "signal-breakdown signal-breakdown-nutrition",
            "aria-label": "4-layer check overview",
            dataset: { tier: String(report.signal_fusion?.tier || "").toLowerCase(), mode: "simple" },
          },
          h("div", { class: "pf-tbl-head" }, h("span", {}, "Checked on this device"), h("span", {}, "Strength*")),
          h("ul", { class: "signal-simple-list pf-facts-list", role: "list" }, layerItems),
          extraRows,
          fullBlock,
          afterListHost,
          h(
            "aside",
            { class: "signal-trust-ladder pf-foot", "aria-label": "How much to trust each check" },
            h(
              "p",
              { class: "pf-foot-lead" },
              "* ",
              h("b", {}, "Strength is a kind of evidence, not a probability."),
              " Proof = a signed record we could verify. Record = signed, but the signer isn't trusted. Clue = easy to fake, or a model's guess.",
            ),
            h("p", { class: "caveat" }, NEGATIVE_CAVEAT),
          ),
        ),
      ].filter(Boolean),
    );

    if (showCompactVisual) {
      compactVisualHandle = mountVisualModelPanel(afterListHost, ctx, item, {
        compact: true,
        onRun: () => runSmartVisualScan("standard"),
        onRunDeep: () => runSmartVisualScan("deep"),
      });
    }
  }

  function renderOverviewTabPanel() {
    clear(tabPanelHost);
    const panel = h("div", { class: "workbench-panel" });
    const vState = getVisualScanState(item);
    const vResult = vState.result;
    const visualFlaggedAi = Boolean(
      vResult && (vResult.bandKey === "strong_ai_clue" || vResult.bandKey === "moderate_ai_clue"),
    );

    const genCard = renderGeneratorAttributionCard(report, { compact: true });
    if (genCard) panel.append(genCard);

    const camCard = renderCameraStory(report, { compact: true, onOpenPrivacy: () => selectTab("privacy") });
    if (camCard) panel.append(camCard);

    if (report.headline?.kind === "NoSignals" && !visualFlaggedAi && captureCtx.deliveryClues.length > 0) {
      const diag = renderEmptyDiagnostic(captureCtx.deliveryClues);
      if (diag) panel.append(diag);
    }

    const followUpCards = [];
    if (
      vResult &&
      vResult.tier !== "deep" &&
      (vResult.bandKey === "inconclusive" || vResult.bandKey === "moderate_ai_clue")
    ) {
      followUpCards.push({
        id: "run-deep-scan",
        emphasis: vResult.bandKey === "inconclusive" ? "primary" : "secondary",
        badge: "Closer inspection",
        title: "Run Detail Multi-View Scan (1:1 patches)",
        description:
          "Re-checks high-detail native 1:1 image patches using the same verified on-device model to inspect borderline regions privately.",
        ctaLabel: "Run Detail Multi-View Scan",
        onClick: () => runSmartVisualScan("deep"),
      });
    }
    if (hasGpsTag) {
      followUpCards.push({
        id: "gps-privacy-scrubber",
        emphasis: "caution",
        badge: "Privacy alert",
        title: "Strip GPS metadata before sharing",
        description:
          "Hidden location tags are stored inside this file (kept hidden here). Save a clean copy with metadata removed.",
        ctaLabel: "Strip GPS metadata",
        onClick: () => selectTab("privacy"),
      });
    }

    if (followUpCards.length > 0) {
      panel.append(
        renderActionCards(
          followUpCards.slice(0, 2),
          vState.status === "running" ? "run-deep-scan" : null,
        ),
      );
    } else if (hasGpsTag) {
      panel.append(
        h(
          "div",
          { class: "overview-nudge overview-nudge-warn" },
          icon("pin"),
          h(
            "p",
            {},
            h("strong", {}, "GPS location tag found"),
            " in this photo. Strip metadata before sharing publicly.",
          ),
          h(
            "button",
            { type: "button", class: "button button-small", onClick: () => selectTab("privacy") },
            "Clean copy",
          ),
        ),
      );
    }

    if (isRemoteEnabled(ctx.capabilities)) {
      panel.append(
        h(
          "section",
          { class: "remote-check remote-prompt-card", "aria-label": "Optional remote checks" },
          h(
            "div",
            { class: "remote-prompt-copy" },
            h("h4", {}, "Optional external provider checks available"),
            h(
              "p",
              {},
              "Nothing is uploaded automatically. Review provider disclosures and explicit per-scan opt-in in Privacy & Clean.",
            ),
          ),
          h(
            "button",
            {
              type: "button",
              class: "button button-small",
              id: "overview-remote-prompt-btn",
              onClick: () => selectTab("privacy"),
            },
            icon("lock"),
            "Open Privacy & Clean",
          ),
        ),
      );
    }

    panel.append(
      h(
        "div",
        { class: "overview-footer-links" },
        h(
          "button",
          {
            type: "button",
            class: "overview-link-btn",
            id: "overview-open-guide-btn",
            onClick: () => selectTab("guide"),
          },
          icon("eye"),
          h("span", {}, "Not sure? Check with your own eyes (6-point guide) →"),
        ),
        h(
          "button",
          {
            type: "button",
            class: "overview-link-btn",
            id: "overview-open-lab-btn",
            onClick: () => selectTab("technical", "pixels"),
          },
          icon("sliders"),
          h("span", {}, "Open Forensic Lab, heatmaps & raw evidence →"),
        ),
      ),
    );
    tabPanelHost.appendChild(panel);
  }

  function renderGuideTabPanel() {
    clear(tabPanelHost);
    const spotterHost = h("div", { class: "spotter-host" });
    renderSpotterChecklist(spotterHost, item.id, { defaultOpen: true });
    const vResult = getVisualScanState(item).result;
    const visualFlaggedAi = Boolean(
      vResult && (vResult.bandKey === "strong_ai_clue" || vResult.bandKey === "moderate_ai_clue"),
    );
    const emptyDiag =
      report.headline?.kind === "NoSignals" && !visualFlaggedAi && captureCtx.deliveryClues.length > 0
        ? renderEmptyDiagnostic(captureCtx.deliveryClues)
        : null;
    const panel = h(
      "div",
      { class: "workbench-panel" },
      emptyDiag ||
        h(
          "section",
          { class: "guide-context-card", "aria-labelledby": "guide-why-heading" },
          h("h4", { id: "guide-why-heading" }, "Why digital tags are often missing"),
          h(
            "ul",
            { class: "guide-context-list" },
            h(
              "li",
              {},
              h("strong", {}, "Social media & messaging apps"),
              " (WhatsApp, Messenger, Instagram, Facebook, X) usually strip camera details and AI tags automatically.",
            ),
            h(
              "li",
              {},
              h("strong", {}, "Screenshots & photos of screens"),
              " create a brand-new image file with none of the original history attached.",
            ),
            h(
              "li",
              {},
              h("strong", {}, "Tip:"),
              " When tags are missing, run the free ",
              h("strong", {}, "Visual AI scan"),
              " above and use the visual checklist below together.",
            ),
          ),
        ),
      spotterHost,
    );
    tabPanelHost.appendChild(panel);
  }

  function renderTechnicalTabPanel(initialSection = "pixels") {
    clear(tabPanelHost);
    const vState = getVisualScanState(item);
    const pixelsAnchor = h("div", { id: "forensic-lab-section", class: "detection-layer-anchor" });
    const visualAnchor = h("div", { id: "visual-ai-section", class: "detection-layer-anchor" });
    const signalsAnchor = h("div", { id: "signals-section", class: "detection-layer-anchor" });
    const evidenceAnchor = h("div", { id: "evidence-section", class: "detection-layer-anchor" });
    const fingerprintAnchor = h("div", { id: "fingerprint-section", class: "detection-layer-anchor" });
    const metadataAnchor = h("div", { id: "metadata-section", class: "detection-layer-anchor" });
    const rawAnchor = h("div", { id: "raw-section", class: "detection-layer-anchor" });

    const anchors = {
      pixels: pixelsAnchor,
      visual: visualAnchor,
      signals: signalsAnchor,
      evidence: evidenceAnchor,
      fingerprint: fingerprintAnchor,
      metadata: metadataAnchor,
      raw: rawAnchor,
    };

    const navBtns = new Map();
    function mkNavBtn(id, num, label, targetTab = null) {
      const btn = h(
        "button",
        {
          type: "button",
          "aria-pressed": !targetTab && id === initialSection ? "true" : "false",
          onClick: () => {
            if (targetTab) {
              selectTab(targetTab);
              return;
            }
            for (const [k, b] of navBtns) b.setAttribute("aria-pressed", k === id ? "true" : "false");
            scrollToEl(anchors[id]);
          },
        },
        h("span", {}, num),
        h("span", {}, label),
      );
      if (!targetTab) navBtns.set(id, btn);
      return btn;
    }

    const labNav = h(
      "nav",
      { class: "pf-lab-index", "aria-label": "Lab sheet sections" },
      h(
        "div",
        { class: "pf-lab-group" },
        h("p", { class: "pf-lab-group-title" }, "Look at the pixels"),
        mkNavBtn("pixels", "01", "Forensic Lab"),
        mkNavBtn("visual", "02", "Visual AI & Hotspots"),
      ),
      h(
        "div",
        { class: "pf-lab-group" },
        h("p", { class: "pf-lab-group-title" }, "Read the file"),
        mkNavBtn("signals", "03", "4-Layer Matrix"),
        mkNavBtn("evidence", "04", "Evidence & Coverage"),
        mkNavBtn("fingerprint", "05", "Fingerprint & pHash"),
        mkNavBtn("metadata", "06", "Camera & Metadata"),
        mkNavBtn("raw", "07", "Structure & Raw"),
      ),
      h(
        "div",
        { class: "pf-lab-group" },
        h("p", { class: "pf-lab-group-title" }, "Protect & check"),
        mkNavBtn("privacy-link", "08", "Privacy & Clean Copy", "privacy"),
        mkNavBtn("guide-link", "09", "Spot-AI Checklist", "guide"),
      ),
    );

    forensicsHandle = mountForensics(pixelsAnchor, item, ctx);
    techVisualHandle = mountVisualModelPanel(visualAnchor, ctx, item, {
      compact: false,
      onRun: () => runSmartVisualScan("standard"),
      onRunDeep: () => runSmartVisualScan("deep"),
    });
    signalsAnchor.append(renderSignalFusionCard(item.fusedSignalFusion || report.signal_fusion || {}, vState));
    const fullGenCard = renderGeneratorAttributionCard(report, { compact: false });
    const recordedHistoryBlock = renderRecordedHistory(report);
    evidenceAnchor.append(
      ...[
        fullGenCard,
        renderC2paCard(report),
        renderCredentialChecks(report),
        recordedHistoryBlock,
        renderImageJourney(report),
        renderFindings(report),
      ].filter(Boolean),
    );
    fingerprintAnchor.append(renderFingerprintCard(report));
    metadataAnchor.append(...[renderCameraStory(report), renderMetadataCard(item)].filter(Boolean));
    rawAnchor.append(renderContainerAndExportsCard(ctx, item));

    const layout = h(
      "div",
      { class: "workbench-panel workbench-panel-technical pf-lab-layout" },
      labNav,
      h(
        "div",
        { class: "pf-lab-main" },
        pixelsAnchor,
        visualAnchor,
        signalsAnchor,
        evidenceAnchor,
        fingerprintAnchor,
        metadataAnchor,
        rawAnchor,
      ),
    );
    tabPanelHost.appendChild(layout);

    if (initialSection && anchors[initialSection] && initialSection !== "pixels") {
      requestAnimationFrame(() => scrollToEl(anchors[initialSection]));
    }
  }

  function selectTab(tabId, technicalSection = null) {
    if (!TABS.some((t) => t.id === tabId)) return;
    destroyLabHandles();
    activeTab = tabId;
    item.uiTab = tabId;
    for (const [id, btn] of tabButtons) {
      btn.setAttribute("aria-pressed", id === tabId ? "true" : "false");
    }
    if (tabId === "overview") renderOverviewTabPanel();
    else if (tabId === "privacy") renderPrivacyTab(tabPanelHost, ctx, item);
    else if (tabId === "guide") renderGuideTabPanel();
    else if (tabId === "technical") renderTechnicalTabPanel(technicalSection || "pixels");
  }

  // Subscribe to visual scan state updates so the Nutrition Label and 4-Layer Signal Matrix update live
  let lastVisualStatus = getVisualScanState(item).status;
  let lastVisualResult = getVisualScanState(item).result;
  let lastVisualPct = getVisualScanState(item).progress ? getVisualScanState(item).progress.percent : -1;
  const unsubVisual = subscribeVisualState(item, (st) => {
    if (destroyed) return;
    const pct = st.progress ? Math.round(st.progress.percent || 0) : -1;
    // Update Nutrition Label when status/result changes or running percent ticks
    if (st.status !== lastVisualStatus || st.result !== lastVisualResult || (st.status === "running" && pct !== lastVisualPct)) {
      const statusOrResultChanged = st.status !== lastVisualStatus || st.result !== lastVisualResult;
      const resultChanged = st.result !== lastVisualResult;
      lastVisualStatus = st.status;
      lastVisualResult = st.result;
      lastVisualPct = pct;
      if (resultChanged) {
        if (st.result && ctx && ctx.wasm && typeof ctx.wasm.fuseVisualJson === "function") {
          try {
            item.fusedSignalFusion = ctx.wasm.fuseVisualJson(report, st.result, captureCtx);
          } catch {
            item.fusedSignalFusion = null;
          }
        } else {
          item.fusedSignalFusion = null;
        }
      }
      if (statusOrResultChanged) {
        renderNutritionLabel();
        if (activeTab === "overview") {
          renderOverviewTabPanel();
        } else if (activeTab === "technical") {
          const sigEl = tabPanelHost.querySelector("#lab-signals");
          if (sigEl) {
            clear(sigEl);
            sigEl.append(renderSignalFusionCard(item.fusedSignalFusion || report.signal_fusion || {}, st));
          }
        }
      } else {
        const runningSpan = labelSheet.querySelector(".signal-layer-running");
        if (runningSpan && st.progress) {
          runningSpan.textContent = `Scanning (${pct}%)…`;
        }
      }
    }
  });

  // Action bar handlers
  function showCopyStatus(msg) {
    copyFallbackHost.hidden = true;
    clear(copyFallbackHost);
    copyStatusEl.hidden = false;
    copyStatusEl.textContent = msg;
  }

  function showManualCopyFallback(text) {
    copyStatusEl.hidden = true;
    clear(copyFallbackHost);
    const textarea = h("textarea", {
      id: "manual-summary",
      readonly: true,
      rows: "8",
      onFocus: (event) => event.target.select(),
    });
    textarea.value = String(text || "");
    copyFallbackHost.appendChild(
      h(
        "div",
        { class: "copy-fallback" },
        h("label", { for: "manual-summary" }, "Copy your result summary"),
        h("p", {}, "Clipboard unavailable. Select and copy below."),
        textarea,
        h(
          "button",
          {
            type: "button",
            class: "button button-small",
            onClick: () => {
              copyFallbackHost.hidden = true;
              clear(copyFallbackHost);
            },
          },
          "Close summary",
        ),
      ),
    );
    copyFallbackHost.hidden = false;
    textarea.focus();
  }

  const actionsBar = h(
    "div",
    { class: "actions" },
    h(
      "div",
      { class: "actions-primary" },
      h(
        "button",
        {
          type: "button",
          class: "button-primary",
          id: "check-another-btn",
          onClick: () => ctx.clearSession(),
        },
        icon("refresh"),
        "Check another image",
      ),
      h(
        "button",
        {
          type: "button",
          class: "button",
          id: "copy-chat-btn",
          onClick: async () => {
            const text = buildChatSummaryText(report, getVisualScanState(item).result);
            const ok = await copyText(text);
            if (ok) {
              showCopyStatus(
                "Plain-English chat summary copied (excludes image, filename, GPS & fingerprint).",
              );
            } else {
              showManualCopyFallback(text);
            }
          },
        },
        icon("copy"),
        "Copy for chat",
      ),
      h(
        "button",
        {
          type: "button",
          class: "button",
          id: "save-card-btn",
          onClick: async () => {
            try {
              await exportVerdictPng(ctx, item);
              showCopyStatus("Summary card PNG saved (excludes photo, filename, GPS & prompts).");
            } catch (err) {
              showCopyStatus(err && err.message ? err.message : "Could not save summary card.");
            }
          },
        },
        icon("image"),
        "Save card",
      ),
    ),
    h(
      "div",
      { class: "actions-quiet", "aria-label": "More export options" },
      h(
        "button",
        {
          type: "button",
          class: "action-subtle-btn",
          id: "copy-summary-btn",
          onClick: async () => {
            const text = buildPlainSummaryText(report, getVisualScanState(item).result);
            const ok = await copyText(text);
            if (ok) {
              showCopyStatus("Summary copied (excludes image and fingerprint).");
            } else {
              showManualCopyFallback(text);
            }
          },
        },
        "Copy summary",
      ),
      h(
        "button",
        {
          type: "button",
          class: "action-subtle-btn",
          id: "save-readable-btn",
          onClick: () => {
            const htmlOut = ctx.wasm.exportPrintableHtml(item.bytes, item.deep ? 2 : 0);
            downloadText(htmlOut, "slop-check-report.html", "text/html;charset=utf-8");
            showCopyStatus("Readable HTML report saved.");
          },
        },
        icon("download"),
        "Save readable report",
      ),
    ),
  );

  const tabList = h(
    "nav",
    { class: "workbench-tabs", "aria-label": "Result sections" },
    TABS.map((tab) => {
      const btn = h(
        "button",
        {
          type: "button",
          class: "workbench-tab",
          id: `tab-${tab.id}`,
          dataset: { tab: tab.id },
          "aria-pressed": activeTab === tab.id ? "true" : "false",
          onClick: () => selectTab(tab.id),
        },
        icon(tab.icon),
        h("span", {}, tab.label),
        tab.id === "privacy" && hasGpsTag
          ? h("span", { class: "workbench-tab-badge", "aria-label": "Location tag found" }, "GPS")
          : null,
      );
      tabButtons.set(tab.id, btn);
      return btn;
    }),
  );

  // Left Taped Polaroid Specimen Column
  const specimenCol = h(
    "div",
    { class: "sunny-friend pf-res-left" },
    h(
      "figure",
      { class: "result-photo-card pf-specimen" },
      h("span", { class: "pf-tape", "aria-hidden": "true" }),
      buildImagePreview(item.previewUrl, info),
      h(
        "figcaption",
        { class: "result-photo-meta" },
        h("span", {}, fileTypeLabel(info)),
        h("span", { "aria-hidden": "true" }, "·"),
        h("span", {}, formatDimensions(info.width, info.height)),
        h("span", { "aria-hidden": "true" }, "·"),
        h("span", {}, formatBytes(info.bytes || item.bytes.length)),
      ),
    ),
    h(
      "p",
      { class: "pf-orig-note" },
      h("b", {}, "Original bytes, untouched."),
      " Every check reads the exact file you gave us. The picture above is only a preview.",
    ),
    h(
      "div",
      { class: "sunny-helper-chips pf-specimen-helpers" },
      h(
        "button",
        {
          type: "button",
          class: "sunny-poster-link",
          id: "open-screenshot-drawer",
          onClick: () => openScreenshotDrawer(ctx, item),
        },
        "Crop screenshot?",
      ),
      h(
        "button",
        {
          type: "button",
          class: "sunny-poster-link",
          id: "open-poster-drawer",
          onClick: () => openPosterDrawer(ctx, item),
        },
        "Photo of a printed poster?",
      ),
    ),
  );

  const sampleNotice =
    item.sourceKind === "example"
      ? h("p", { class: "sample-notice" }, icon("info"), "Bundled sample — demonstrates local checks only.")
      : null;

  const article = h(
    "article",
    {
      class: "result",
      id: "result-region",
      tabindex: "-1",
      dataset: { scanId: item.id, outcome: "done", detailMode: activeTab === "technical" ? "technical" : "simple" },
    },
    h("div", { class: "sunny-reply pf-res-grid" }, specimenCol, labelSheet),
    bannerHost,
    sampleNotice,
    actionsBar,
    copyStatusEl,
    copyFallbackHost,
    h("div", { class: "sunny-details-stack" }, tabList, tabPanelHost),
  );

  container.appendChild(article);
  renderNutritionLabel();
  renderCaptureBanner();
  selectTab(activeTab);

  // Run lightweight smart capture detectors asynchronously (cached per item; never mutates item.bytes).
  if (captureCtx.recapture && !smartState.posterChecked && ctx.wasm && typeof ctx.wasm.detectPosterQuadJson === "function") {
    smartState.posterChecked = true;
    (async () => {
      try {
        const weights = typeof ctx.wasm.loadPosterWeights === "function" ? await ctx.wasm.loadPosterWeights() : new Uint8Array(0);
        if (destroyed) return;
        const pq = ctx.wasm.detectPosterQuadJson(item.bytes, weights);
        if (destroyed) return;
        smartState.posterQuad = pq && pq.detected ? pq : null;
        if (smartState.posterQuad) {
          renderNutritionLabel();
          renderCaptureBanner();
        }
      } catch {
        // Ignore detector failure; manual poster tool remains available.
      }
    })();
  } else if (
    !captureCtx.recapture &&
    !smartState.screenshotChecked &&
    ctx.wasm &&
    typeof ctx.wasm.detectScreenshotCropJson === "function"
  ) {
    smartState.screenshotChecked = true;
    setTimeout(() => {
      if (destroyed) return;
      try {
        const sc = ctx.wasm.detectScreenshotCropJson(item.bytes);
        if (destroyed) return;
        smartState.screenshotCrop = sc && sc.detected && sc.crop_rect ? sc : null;
        if (smartState.screenshotCrop) {
          renderNutritionLabel();
          renderCaptureBanner();
        }
      } catch {
        // Ignore detector failure; manual crop tool remains available.
      }
    }, 0);
  }

  return {
    destroy() {
      destroyed = true;
      unsubVisual();
      destroyCompactVisual();
      destroyLabHandles();
    },
  };
}
