import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicCamera, ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import { metadataFindings } from "../analysis/metadataRules";

export type CameraStoryInput = {
  forensics?: ForensicContext | null;
  metadata?: MetadataReport | null;
  c2pa?: C2paReport | null;
};

export type CameraSpecPillId =
  | "focal-length"
  | "aperture"
  | "shutter"
  | "iso"
  | "flash"
  | "white-balance"
  | "exposure-bias"
  | "metering";

export type CameraSpecPill = {
  id: CameraSpecPillId;
  /** Short technical EXIF value, e.g. "24 mm", "f/1.8", "1/1000 s", "ISO 80". */
  rawValue: string;
  /** Everyday translation, e.g. "Wide-angle", "Bright lens / blurred background". */
  friendlyLabel: string;
  /** Human category title, e.g. "Lens view", "Aperture", "Shutter speed". */
  category: string;
  /** Plain-English explanation revealed interactively. */
  explanation: string;
};

export type CameraConsistencyCueId =
  | "modified-before-captured"
  | "edited-after-capture"
  | "camera-and-ai-mix";

export type CameraConsistencyCueTone = "info" | "caution";

export type CameraConsistencyCue = {
  id: CameraConsistencyCueId;
  tone: CameraConsistencyCueTone;
  title: string;
  detail: string;
};

export type CameraStory = {
  hasCameraStory: boolean;
  /** Explicit non-proof framing required whenever camera metadata is displayed. */
  framingNotice: string;
  cameraName: string | null;
  headline: string;
  lensName: string | null;
  plainSummary: string;
  compactSummary: string;
  capturedAt: string | null;
  modifiedAt: string | null;
  softwareNames: string[];
  specs: CameraSpecPill[];
  consistencyCues: CameraConsistencyCue[];
  hasPrivacyTags: boolean;
};

export const CAMERA_FRAMING_NOTICE = "What the file claims (editable metadata, not proof)" as const;

const EDITING_SOFTWARE_RE =
  /\b(?:adobe\s+(?:photoshop|lightroom|camera\s+raw|illustrator|express|bridge|premiere)|photoshop|lightroom|capture[\s_-]+one|gimp|affinity(?:\s+photo|\s+designer)?|pixelmator|photomator|darktable|rawtherapee|canva|figma|snapseed|vsco|procreate|dxo\s*photolab|luminar|polarr|krita|paint\.net|corel|acdsee|facetune|picsart|meitu)\b/i;

const AI_GENERATOR_SOFTWARE_RE =
  /\b(?:dall[-·\s]?e|midjourney|stable[-_\s]+diffusion|sdxl|comfyui|invokeai|automatic1111|novelai|adobe[\s_-]+firefly|firefly[\s._-]+(?:image|ai|gen(?:erative)?|model|v?[1-9]\d?(?:\.\d+)?)|google[\s_-]+imagen|imagen[\s._-]*(?:[1-9]\d?(?:\.\d+)?|fast|ultra)|google[\s_-]+gemini|gemini[\s._-]+(?:ai|pro|flash|ultra|nano|image|imagen|exp|live|advanced|[1-9]\d?\.\d+)|xai[\s_-]+grok|grok[\s._-]+(?:ai|imagine|image|aurora|[1-9]\d?(?:\.\d+)?)|leonardo[\s._-]+(?:ai|phoenix|diffusion|kino|vision)|ideogram|flux(?:[._-][1-9]\d?(?:\.\d+)*|[\s_-]+(?:[1-9]\d?(?:\.\d+)*|dev|schnell|pro|kontext|ultra|fill|canny|depth|redux|ai))|black[\s_-]+forest[\s_-]+labs|gpt[-_\s]*image|openai|recraft|playground[\s_-]*ai|krea[\s._-]+(?:ai|realtime|image|video|flux)|bria[\s._-]+(?:ai|fibo|image|diffusion)|luma[\s._-]+(?:ai|labs|dream[\s_-]+machine|photon|ray)|runway[\s._-]*(?:ml|ai|gen[-_\s]*\d+)|sora[\s._-]+(?:ai|video|image|[1-9]\d?(?:\.\d+)?)|dreamstudio|fooocus|swarmui|draw[\s_-]+things|civitai|seedream|qwen[-_\s]*image|nano[-_\s]+banana|bing[\s_-]+image[\s_-]+creator)\b/i;

function formatCameraName(make: string | null, model: string | null): string | null {
  const cleanMake = make?.trim() || null;
  const cleanModel = model?.trim() || null;
  if (cleanMake && cleanModel) {
    const modelLower = cleanModel.toLowerCase();
    const makeLower = cleanMake.toLowerCase();
    const firstWord = makeLower.split(/\s+/)[0] ?? "";
    if (
      modelLower.startsWith(makeLower) ||
      (firstWord.length >= 3 && modelLower.startsWith(firstWord))
    ) {
      return cleanModel;
    }
    return `${cleanMake} ${cleanModel}`;
  }
  return cleanModel ?? cleanMake ?? null;
}

type ParsedExposureFallback = {
  shutterSeconds: number | null;
  apertureFNumber: number | null;
  iso: number | null;
  focalLengthMm: number | null;
};

function parseExposureFallback(exposure: string | null): ParsedExposureFallback {
  if (!exposure) {
    return { shutterSeconds: null, apertureFNumber: null, iso: null, focalLengthMm: null };
  }
  let shutterSeconds: number | null = null;
  const fracMatch = /\b1\/(\d+)\s*s\b/i.exec(exposure);
  if (fracMatch?.[1]) {
    const den = Number(fracMatch[1]);
    if (den > 0) shutterSeconds = 1 / den;
  } else {
    const secMatch = /\b(\d+(?:\.\d+)?)\s*s\b/i.exec(exposure);
    if (secMatch?.[1]) {
      const secs = Number(secMatch[1]);
      if (secs > 0 && secs <= 3600) shutterSeconds = secs;
    }
  }

  let apertureFNumber: number | null = null;
  const fMatch = /\bf\/(\d+(?:\.\d+)?)\b/i.exec(exposure);
  if (fMatch?.[1]) {
    const f = Number(fMatch[1]);
    if (f > 0 && f < 128) apertureFNumber = f;
  }

  let iso: number | null = null;
  const isoMatch = /\bISO\s*(\d+)\b/i.exec(exposure);
  if (isoMatch?.[1]) {
    const parsed = Number(isoMatch[1]);
    if (parsed > 0 && parsed < 1_000_000) iso = parsed;
  }

  let focalLengthMm: number | null = null;
  const mmMatch = /\b(\d+(?:\.\d+)?)\s*mm\b/i.exec(exposure);
  if (mmMatch?.[1]) {
    const mm = Number(mmMatch[1]);
    if (mm > 0 && mm < 5000) focalLengthMm = mm;
  }

  return { shutterSeconds, apertureFNumber, iso, focalLengthMm };
}

function buildFocalLengthPill(
  focalLengthMm: number | null,
  focalLength35mm: number | null,
): CameraSpecPill | null {
  const effectiveMm = focalLength35mm ?? focalLengthMm;
  if (effectiveMm === null || effectiveMm <= 0) return null;

  const isSmallSensorOnly =
    focalLength35mm === null && focalLengthMm !== null && focalLengthMm < 12;
  const rawValue =
    focalLength35mm !== null
      ? focalLengthMm !== null && Math.abs(focalLengthMm - focalLength35mm) >= 1
        ? `${Math.round(focalLength35mm)} mm eq.`
        : `${Math.round(focalLength35mm)} mm`
      : focalLengthMm !== null && focalLengthMm < 10
        ? `${Number(focalLengthMm.toFixed(1))} mm`
        : `${Math.round(effectiveMm)} mm`;

  const actualSuffix =
    focalLength35mm !== null &&
    focalLengthMm !== null &&
    Math.abs(focalLengthMm - focalLength35mm) >= 1
      ? ` (actual lens ${Number(focalLengthMm.toFixed(1))} mm, ${Math.round(focalLength35mm)} mm in 35 mm terms).`
      : ".";

  if (isSmallSensorOnly) {
    return {
      id: "focal-length",
      rawValue,
      friendlyLabel: "Compact / phone lens",
      category: "Lens view",
      explanation: `Short physical focal lengths like ${rawValue} are typical of small smartphone or compact camera sensors. Without a 35 mm equivalent tag, exact zoom angle depends on the sensor size.`,
    };
  }

  if (effectiveMm < 20) {
    return {
      id: "focal-length",
      rawValue,
      friendlyLabel: "Ultra-wide",
      category: "Lens view",
      explanation: `Captures a sweeping, very wide scene — common for landscapes, tight interiors, and phone ultra-wide cameras${actualSuffix}`,
    };
  }
  if (effectiveMm < 35) {
    return {
      id: "focal-length",
      rawValue,
      friendlyLabel: "Wide-angle",
      category: "Lens view",
      explanation: `Takes in a broad view of the scene — typical of main smartphone cameras, travel, and street photography${actualSuffix}`,
    };
  }
  if (effectiveMm < 70) {
    return {
      id: "focal-length",
      rawValue,
      friendlyLabel: "Standard view",
      category: "Lens view",
      explanation: `Close to natural human perspective — a versatile everyday view for people and documentary photos${actualSuffix}`,
    };
  }
  if (effectiveMm < 135) {
    return {
      id: "focal-length",
      rawValue,
      friendlyLabel: "Zoom / portrait",
      category: "Lens view",
      explanation: `Brings subjects closer and gently compresses backgrounds — a classic focal range for portraits and detail shots${actualSuffix}`,
    };
  }
  return {
    id: "focal-length",
    rawValue,
    friendlyLabel: "Telephoto / strong zoom",
    category: "Lens view",
    explanation: `Strongly magnifies distant subjects — typical of wildlife, sports, or dedicated optical zoom lenses${actualSuffix}`,
  };
}

function buildAperturePill(fNumber: number | null): CameraSpecPill | null {
  if (fNumber === null || fNumber <= 0 || fNumber >= 128) return null;
  const rawValue = `f/${Number(fNumber.toFixed(1))}`;
  if (fNumber <= 2.2) {
    return {
      id: "aperture",
      rawValue,
      friendlyLabel: "Bright lens / blurred background",
      category: "Aperture",
      explanation: `${rawValue} is a wide lens opening that lets in plenty of light and tends to soften or blur the background behind the main subject.`,
    };
  }
  if (fNumber <= 4.5) {
    return {
      id: "aperture",
      rawValue,
      friendlyLabel: "Balanced aperture",
      category: "Aperture",
      explanation: `${rawValue} lets in moderate light while keeping subjects clear with gentle background softness.`,
    };
  }
  if (fNumber <= 9) {
    return {
      id: "aperture",
      rawValue,
      friendlyLabel: "Crisp everyday focus",
      category: "Aperture",
      explanation: `${rawValue} keeps most of the scene sharp from front to back — common for daytime shots and group photos.`,
    };
  }
  return {
    id: "aperture",
    rawValue,
    friendlyLabel: "Deep focus (everything sharp)",
    category: "Aperture",
    explanation: `${rawValue} is a narrow opening that keeps both foreground and distant scenery sharp — often used for bright landscapes.`,
  };
}

function buildShutterPill(shutterSeconds: number | null): CameraSpecPill | null {
  if (shutterSeconds === null || shutterSeconds <= 0 || shutterSeconds > 3600) return null;
  const rawValue =
    shutterSeconds < 0.5
      ? `1/${Math.max(1, Math.round(1 / shutterSeconds))} s`
      : `${Number(shutterSeconds.toFixed(1))} s`;

  if (shutterSeconds <= 1 / 500 + 1e-9) {
    return {
      id: "shutter",
      rawValue,
      friendlyLabel: "Fast action shutter",
      category: "Shutter speed",
      explanation: `At ${rawValue}, the shutter opened for a split second — fast enough to freeze quick movement like sports, pets, or bright outdoor motion.`,
    };
  }
  if (shutterSeconds <= 1 / 100 + 1e-9) {
    return {
      id: "shutter",
      rawValue,
      friendlyLabel: "Everyday handheld shutter",
      category: "Shutter speed",
      explanation: `At ${rawValue}, the shutter is quick enough for sharp handheld photos of everyday scenes and normal movement.`,
    };
  }
  if (shutterSeconds < 1 / 15 - 1e-9) {
    return {
      id: "shutter",
      rawValue,
      friendlyLabel: "Slower handheld shutter",
      category: "Shutter speed",
      explanation: `At ${rawValue}, the shutter stayed open longer for indoor or dimmer light — fast-moving subjects may show slight motion blur.`,
    };
  }
  return {
    id: "shutter",
    rawValue,
    friendlyLabel: "Long exposure / low light",
    category: "Shutter speed",
    explanation: `At ${rawValue}, the shutter stayed open noticeably long to gather low light or blur motion, usually needing stabilization or a tripod.`,
  };
}

function buildIsoPill(iso: number | null): CameraSpecPill | null {
  if (iso === null || iso <= 0 || iso >= 1_000_000) return null;
  const rawValue = `ISO ${Math.round(iso)}`;
  if (iso <= 160) {
    return {
      id: "iso",
      rawValue,
      friendlyLabel: "Bright daylight",
      category: "Light sensitivity",
      explanation: `${rawValue} is low sensitivity used in bright sun or strong light, giving clean, fine detail with minimal sensor grain.`,
    };
  }
  if (iso <= 640) {
    return {
      id: "iso",
      rawValue,
      friendlyLabel: "Outdoor / bright indoor",
      category: "Light sensitivity",
      explanation: `${rawValue} is moderate sensitivity suited to overcast weather, open shade, or well-lit rooms.`,
    };
  }
  if (iso <= 2400) {
    return {
      id: "iso",
      rawValue,
      friendlyLabel: "Dim indoor / evening",
      category: "Light sensitivity",
      explanation: `${rawValue} boosts sensor brightness for dimmer indoor or evening light, where mild grain or smoothing starts to appear.`,
    };
  }
  return {
    id: "iso",
    rawValue,
    friendlyLabel: "Low-light / night boost",
    category: "Light sensitivity",
    explanation: `${rawValue} is high light sensitivity for dark rooms or night scenes, often accompanied by visible grain or strong noise reduction.`,
  };
}

function buildFlashPill(flash: string | null | undefined): CameraSpecPill | null {
  if (!flash) return null;
  if (flash.startsWith("Fired")) {
    return {
      id: "flash",
      rawValue: flash,
      friendlyLabel: "Flash used",
      category: "Flash",
      explanation: `The file claims the camera fired its flash (${flash}) to light the scene.`,
    };
  }
  if (flash === "No flash function") {
    return {
      id: "flash",
      rawValue: flash,
      friendlyLabel: "No built-in flash",
      category: "Flash",
      explanation: "The camera metadata reports no flash unit available for this shot.",
    };
  }
  return {
    id: "flash",
    rawValue: flash,
    friendlyLabel: "Natural / ambient light",
    category: "Flash",
    explanation: `The file claims no flash fired (${flash}), relying on surrounding light.`,
  };
}

function buildWhiteBalancePill(whiteBalance: string | null | undefined): CameraSpecPill | null {
  if (!whiteBalance) return null;
  const isManual = whiteBalance.toLowerCase() === "manual";
  return {
    id: "white-balance",
    rawValue: whiteBalance,
    friendlyLabel: isManual ? "Custom colour balance" : "Auto colour balance",
    category: "White balance",
    explanation: isManual
      ? "The file claims colour warmth was set manually rather than chosen automatically."
      : "The camera automatically balanced warm and cool colour tones for the lighting.",
  };
}

function buildExposureBiasPill(exposureBias: string | null | undefined): CameraSpecPill | null {
  if (!exposureBias) return null;
  const match = /^([+-]?\d+(?:\.\d+)?)\s*EV$/i.exec(exposureBias.trim());
  const num = match?.[1] ? Number(match[1]) : 0;
  if (num > 0.05) {
    return {
      id: "exposure-bias",
      rawValue: exposureBias,
      friendlyLabel: "Brightened exposure",
      category: "Exposure bias",
      explanation: `Exposure compensation of ${exposureBias} told the camera to expose brighter than its automatic meter reading.`,
    };
  }
  if (num < -0.05) {
    return {
      id: "exposure-bias",
      rawValue: exposureBias,
      friendlyLabel: "Darkened exposure",
      category: "Exposure bias",
      explanation: `Exposure compensation of ${exposureBias} told the camera to expose darker than its automatic meter reading, often to protect bright highlights.`,
    };
  }
  return {
    id: "exposure-bias",
    rawValue: exposureBias,
    friendlyLabel: "Standard exposure",
    category: "Exposure bias",
    explanation: "No manual brightness offset (0 EV) was recorded on top of automatic metering.",
  };
}

function buildMeteringPill(meteringMode: string | null | undefined): CameraSpecPill | null {
  if (!meteringMode) return null;
  const lower = meteringMode.toLowerCase();
  let friendlyLabel = "Custom metering";
  let explanation = `Recorded camera light metering mode: ${meteringMode}.`;
  if (lower.includes("pattern") || lower.includes("multi-segment")) {
    friendlyLabel = "Whole-scene light balance";
    explanation = "Evaluated brightness across multiple zones of the frame to balance exposure.";
  } else if (lower.includes("center")) {
    friendlyLabel = "Center-focused metering";
    explanation = "Prioritized brightness near the center of the frame when picking exposure.";
  } else if (lower.includes("spot")) {
    friendlyLabel = "Pinpoint light metering";
    explanation =
      "Measured light on a tiny spot in the frame — useful for strong backlighting or stage lights.";
  } else if (lower.includes("partial")) {
    friendlyLabel = "Focused area metering";
    explanation = "Measured light mainly from a central region of the frame.";
  } else if (lower.includes("average")) {
    friendlyLabel = "Even frame metering";
    explanation = "Averaged brightness evenly across the entire frame.";
  }
  return {
    id: "metering",
    rawValue: meteringMode,
    friendlyLabel,
    category: "Metering",
    explanation,
  };
}

type ParsedComparableDate = {
  year: number;
  month: number;
  day: number;
  hour: number | null;
  minute: number | null;
};

function parseFormattedDate(value: string | null | undefined): ParsedComparableDate | null {
  if (!value) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})(?:\s+(\d{2}):(\d{2}))?$/.exec(value.trim());
  if (!m) return null;
  return {
    year: Number(m[1]),
    month: Number(m[2]),
    day: Number(m[3]),
    hour: m[4] !== undefined ? Number(m[4]) : null,
    minute: m[5] !== undefined ? Number(m[5]) : null,
  };
}

function isModifiedEarlierThanCaptured(
  capturedAt: string | null | undefined,
  modifiedAt: string | null | undefined,
): boolean {
  const cap = parseFormattedDate(capturedAt);
  const mod = parseFormattedDate(modifiedAt);
  if (!cap || !mod) return false;
  if (cap.hour !== null && cap.minute !== null && mod.hour !== null && mod.minute !== null) {
    const capMs = Date.UTC(cap.year, cap.month - 1, cap.day, cap.hour, cap.minute);
    const modMs = Date.UTC(mod.year, mod.month - 1, mod.day, mod.hour, mod.minute);
    return modMs < capMs;
  }
  const capDay = Date.UTC(cap.year, cap.month - 1, cap.day);
  const modDay = Date.UTC(mod.year, mod.month - 1, mod.day);
  return modDay < capDay;
}

function collectSoftwareNames(input: CameraStoryInput): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  const add = (raw: string | null | undefined) => {
    const trimmed = raw?.trim();
    if (!trimmed) return;
    const key = trimmed.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    out.push(trimmed);
  };

  for (const sw of input.forensics?.software ?? []) add(sw);
  for (const entry of input.metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if ((local === "software" || local === "creatortool" || local === "generator") && entry.value) {
      add(entry.value);
    }
  }
  for (const gen of input.c2pa?.claimGenerator ?? []) add(gen);
  return out;
}

function detectAiGenerationSignals(input: CameraStoryInput, softwareNames: string[]): string[] {
  const signals: string[] = [];
  const add = (label: string) => {
    if (!signals.includes(label)) signals.push(label);
  };

  if (input.forensics?.digitalSourceType?.category === "ai") {
    add(`IPTC ${input.forensics.digitalSourceType.code}`);
  }

  if (input.metadata) {
    const findings = metadataFindings(input.metadata);
    for (const finding of findings) {
      if (finding.aiRelated && finding.scope === "generation") {
        if (finding.fieldPath?.toLowerCase().includes("digitalsourcetype")) {
          add("IPTC AI generation tag");
        } else if (finding.technique === "png-text") {
          add("AI generator PNG parameters/workflow");
        } else if (finding.technique === "iptc") {
          add("IPTC AI generation credit");
        } else {
          add("AI generator software/parameter metadata");
        }
      }
    }
  }

  for (const sw of softwareNames) {
    if (AI_GENERATOR_SOFTWARE_RE.test(sw)) {
      add(`AI tool tag (${sw})`);
    }
  }

  if (input.c2pa?.actions.some((action) => action.aiRelated && action.scope === "generation")) {
    add("C2PA AI generation action");
  }

  return signals;
}

function deriveConsistencyCues(
  camera: ForensicCamera,
  cameraName: string | null,
  softwareNames: string[],
  input: CameraStoryInput,
): CameraConsistencyCue[] {
  const cues: CameraConsistencyCue[] = [];

  // 1. Modified date earlier than original capture date
  if (isModifiedEarlierThanCaptured(camera.capturedAt, camera.modifiedAt)) {
    cues.push({
      id: "modified-before-captured",
      tone: "caution",
      title: "Saved date is earlier than capture date",
      detail: `The file's modified timestamp (${camera.modifiedAt}) is earlier than its recorded capture timestamp (${camera.capturedAt}). This can happen due to timezone offsets, wrong device clocks, or edited metadata.`,
    });
  }

  // 2. Editing software tag present alongside camera capture EXIF
  const editingApps = softwareNames.filter(
    (name) => EDITING_SOFTWARE_RE.test(name) && !AI_GENERATOR_SOFTWARE_RE.test(name),
  );
  if (editingApps.length > 0) {
    const primaryEditor = editingApps[0]!;
    const editorList = editingApps.slice(0, 3).join(", ");
    cues.push({
      id: "edited-after-capture",
      tone: "info",
      title: `Camera tags present, later saved in ${primaryEditor}`,
      detail: `This file carries camera capture tags alongside editing software metadata (${editorList}). Editing or exporting a photo in photo software is normal and does not mean AI was used.`,
    });
  }

  // 3. AI generation metadata coexisting with camera hardware tags
  const hasCameraHardware = Boolean(camera.make || camera.model || camera.lens);
  if (hasCameraHardware) {
    const aiSignals = detectAiGenerationSignals(input, softwareNames);
    if (aiSignals.length > 0) {
      const hwLabel = cameraName ?? camera.lens ?? "camera hardware";
      cues.push({
        id: "camera-and-ai-mix",
        tone: "caution",
        title: "Unusual mix: file claims both camera hardware and AI generation tags",
        detail: `Camera hardware EXIF (${hwLabel}) appears alongside ${aiSignals.slice(0, 2).join(" and ")}. Because EXIF and unsigned tags are editable or can survive re-exports, rely on the full evidence list below rather than camera tags alone.`,
      });
    }
  }

  return cues;
}

/**
 * Pure domain derivation translating raw EXIF camera metadata into warm everyday
 * language plus deterministic, strictly factual consistency cues.
 */
export function deriveCameraStory(input: CameraStoryInput): CameraStory {
  const forensics = input.forensics ?? null;
  const camera = forensics?.camera ?? null;
  const softwareNames = collectSoftwareNames(input);
  const hasPrivacyTags = Boolean(
    forensics?.privacy.hasGps ||
    (forensics?.privacy.piiFieldCount ?? 0) > 0 ||
    forensics?.privacy.hasTimestamps ||
    camera !== null,
  );

  if (!camera) {
    return {
      hasCameraStory: false,
      framingNotice: CAMERA_FRAMING_NOTICE,
      cameraName: null,
      headline: "No camera or lens metadata found",
      lensName: null,
      plainSummary:
        "This file does not include camera hardware or exposure EXIF tags. Absence of camera tags is common after messaging, screenshots, or web downloads and does not prove AI generation.",
      compactSummary: "No camera EXIF tags found in this file.",
      capturedAt: null,
      modifiedAt: null,
      softwareNames,
      specs: [],
      consistencyCues: [],
      hasPrivacyTags,
    };
  }

  const fallback = parseExposureFallback(camera.exposure);
  const focalLengthMm = camera.focalLengthMm ?? fallback.focalLengthMm;
  const focalLength35mm = camera.focalLength35mm ?? null;
  const apertureFNumber = camera.apertureFNumber ?? fallback.apertureFNumber;
  const shutterSeconds = camera.shutterSeconds ?? fallback.shutterSeconds;
  const iso = camera.iso ?? fallback.iso;

  const specs: CameraSpecPill[] = [];
  const pushPill = (pill: CameraSpecPill | null) => {
    if (pill) specs.push(pill);
  };

  pushPill(buildFocalLengthPill(focalLengthMm, focalLength35mm));
  pushPill(buildAperturePill(apertureFNumber));
  pushPill(buildShutterPill(shutterSeconds));
  pushPill(buildIsoPill(iso));
  pushPill(buildFlashPill(camera.flash));
  pushPill(buildWhiteBalancePill(camera.whiteBalance));
  pushPill(buildExposureBiasPill(camera.exposureBias));
  pushPill(buildMeteringPill(camera.meteringMode));

  const cameraName = formatCameraName(camera.make, camera.model);
  const lensName = camera.lens?.trim() || null;
  const headline = cameraName
    ? `Shot on ${cameraName}`
    : lensName
      ? `Lens recorded: ${lensName}`
      : "Camera settings recorded in file";

  const leadSpecs = specs.slice(0, 4).map((spec) => `${spec.friendlyLabel} (${spec.rawValue})`);

  const plainParts: string[] = [];
  if (cameraName && lensName) {
    plainParts.push(`This file claims it was captured on ${cameraName} using ${lensName}.`);
  } else if (cameraName) {
    plainParts.push(`This file claims it was captured on ${cameraName}.`);
  } else if (lensName) {
    plainParts.push(`This file records lens metadata (${lensName}).`);
  } else {
    plainParts.push("This file includes camera exposure settings.");
  }

  if (leadSpecs.length > 0) {
    plainParts.push(`Recorded settings read like: ${leadSpecs.join(" · ")}.`);
  }
  if (camera.capturedAt) {
    plainParts.push(`Claimed capture time: ${camera.capturedAt}.`);
  }

  const compactParts: string[] = [];
  if (specs.length > 0) {
    compactParts.push(
      specs
        .slice(0, 3)
        .map((spec) => `${spec.friendlyLabel} (${spec.rawValue})`)
        .join(" · "),
    );
  } else if (lensName) {
    compactParts.push(lensName);
  }
  if (camera.capturedAt && compactParts.length < 2) {
    compactParts.push(`Claimed ${camera.capturedAt}`);
  }

  const compactSummary =
    compactParts.length > 0
      ? compactParts.join(" · ")
      : "Editable camera EXIF tags are stored inside this file.";

  const consistencyCues = deriveConsistencyCues(camera, cameraName, softwareNames, input);

  return {
    hasCameraStory: true,
    framingNotice: CAMERA_FRAMING_NOTICE,
    cameraName,
    headline,
    lensName,
    plainSummary: plainParts.join(" "),
    compactSummary,
    capturedAt: camera.capturedAt ?? null,
    modifiedAt: camera.modifiedAt ?? null,
    softwareNames,
    specs,
    consistencyCues,
    hasPrivacyTags,
  };
}
