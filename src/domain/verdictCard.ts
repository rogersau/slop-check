import { NEGATIVE_CAVEAT } from "./headline";
import {
  buildPlainExplanation,
  type PlainExplanation,
  type PlainExplanationInput,
  type PlainTone,
} from "./plainExplainer";
import type { SanitisedLayerSummary, SanitisedSignalSummary } from "./report";
import type { FusionLayerId, FusionLayerStatus, SignalFusionSummary } from "./signalFusion";

export const VERDICT_CARD_WIDTH = 1200;
export const VERDICT_CARD_HEIGHT = 630;

export type VerdictCardTheme = "light" | "dark";

export type VerdictCardLayerItem = {
  id: FusionLayerId;
  shortTitle: string;
  trustTag: "PROOF" | "CLUE";
  status: FusionLayerStatus;
  badge: string;
  note: string;
};

export type VerdictCardData = {
  theme: VerdictCardTheme;
  tone: PlainTone;
  badgeLabel: string;
  heading: string;
  takeaway: string;
  utcDate: string;
  layers: [VerdictCardLayerItem, VerdictCardLayerItem, VerdictCardLayerItem, VerdictCardLayerItem];
  caveat: string;
  privacyLine: string;
};

/**
 * Explicitly privacy-safe input allowlist — never accepts raw user photos,
 * filenames, source URLs, GPS coordinates, prompts, or SHA-256 hashes.
 */
export type VerdictCardInput = {
  explanationInput?: PlainExplanationInput;
  explanation?: PlainExplanation;
  fusion?: SignalFusionSummary | SanitisedSignalSummary | null;
  scannedAt?: string | null;
  generatedAt?: Date;
  theme?: VerdictCardTheme;
};

/** Minimal Canvas 2D surface needed to draw the verdict card (works in browser & unit tests). */
export type VerdictCardCanvasContext = {
  fillStyle: string | CanvasGradient | CanvasPattern;
  strokeStyle: string | CanvasGradient | CanvasPattern;
  lineWidth: number;
  font: string;
  textAlign: CanvasTextAlign;
  textBaseline: CanvasTextBaseline;
  beginPath: () => void;
  closePath: () => void;
  moveTo: (x: number, y: number) => void;
  lineTo: (x: number, y: number) => void;
  arc: (x: number, y: number, radius: number, startAngle: number, endAngle: number) => void;
  quadraticCurveTo: (cpx: number, cpy: number, x: number, y: number) => void;
  rect: (x: number, y: number, w: number, h: number) => void;
  fill: () => void;
  stroke: () => void;
  fillRect: (x: number, y: number, w: number, h: number) => void;
  fillText: (text: string, x: number, y: number, maxWidth?: number) => void;
  measureText: (text: string) => { width: number };
  save: () => void;
  restore: () => void;
};

type CardPalette = {
  paper: string;
  surface: string;
  bubble: string;
  ink: string;
  muted: string;
  line: string;
  lineStrong: string;
  coral: string;
  sun: string;
  shadow: string;
  tones: Record<PlainTone, { bg: string; fg: string; bd: string }>;
  proof: { bg: string; fg: string; bd: string };
  clue: { bg: string; fg: string; bd: string };
};

const LIGHT_PALETTE: CardPalette = {
  paper: "#fff9eb",
  surface: "#f7ebd4",
  bubble: "#fffefa",
  ink: "#322419",
  muted: "#685644",
  line: "#e7d8ba",
  lineStrong: "#c9b38c",
  coral: "#fa724c",
  sun: "#ffcf3e",
  shadow: "#322419",
  tones: {
    ai: { bg: "#ffe7bd", fg: "#7c3900", bd: "#efc378" },
    verified: { bg: "#c6f6de", fg: "#075b37", bd: "#7ed8ad" },
    caution: { bg: "#fff0c2", fg: "#724505", bd: "#e3c169" },
    neutral: { bg: "#e7e8fc", fg: "#3f3a75", bd: "#c3c5ef" },
    warning: { bg: "#ffdfd7", fg: "#8c2317", bd: "#f0aba0" },
  },
  proof: { bg: "#c6f6de", fg: "#075b37", bd: "#7ed8ad" },
  clue: { bg: "#fff0c2", fg: "#724505", bd: "#e3c169" },
};

const DARK_PALETTE: CardPalette = {
  paper: "#281f1b",
  surface: "#3c3027",
  bubble: "#342922",
  ink: "#fff3d8",
  muted: "#d9c6ab",
  line: "#544331",
  lineStrong: "#78624a",
  coral: "#ff9576",
  sun: "#ffda59",
  shadow: "#16100d",
  tones: {
    ai: { bg: "#4c3018", fg: "#ffd799", bd: "#7d5127" },
    verified: { bg: "#183d2e", fg: "#a4f0ca", bd: "#2b6b50" },
    caution: { bg: "#483816", fg: "#ffe094", bd: "#785f27" },
    neutral: { bg: "#2e2d48", fg: "#d6d7ff", bd: "#4e4d78" },
    warning: { bg: "#4b221e", fg: "#ffc0b5", bd: "#7d3a33" },
  },
  proof: { bg: "#183d2e", fg: "#a4f0ca", bd: "#2b6b50" },
  clue: { bg: "#483816", fg: "#ffe094", bd: "#785f27" },
};

const LAYER_META: {
  id: FusionLayerId;
  shortTitle: string;
  trustTag: "PROOF" | "CLUE";
}[] = [
  { id: "provenance-watermarks", shortTitle: "Signature & Watermarks", trustTag: "PROOF" },
  { id: "metadata-container", shortTitle: "File Info & Tags", trustTag: "CLUE" },
  { id: "pixel-forensics", shortTitle: "Pixel Check", trustTag: "CLUE" },
  { id: "visual-model", shortTitle: "Visual AI Scan", trustTag: "CLUE" },
];

function stripPercentages(value: string): string {
  return value
    .replace(/\b\d+(?:\.\d+)?\s*%/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function formatCardUtcDate(scannedAt?: string | null, generatedAt?: Date): string {
  const candidates = [scannedAt ? new Date(scannedAt) : null, generatedAt ?? new Date()];
  for (const candidate of candidates) {
    if (candidate && !Number.isNaN(candidate.getTime())) {
      return `${candidate.toISOString().slice(0, 10)} UTC`;
    }
  }
  return "UTC date unavailable";
}

function statusToTone(status: FusionLayerStatus): PlainTone {
  switch (status) {
    case "ai-verified":
    case "ai-clue":
      return "ai";
    case "authentic-signal":
      return "verified";
    case "anomaly":
    case "error":
      return "warning";
    case "inconclusive":
      return "caution";
    case "clean":
    case "not-run":
      return "neutral";
  }
}

function resolveLayerItem(
  meta: { id: FusionLayerId; shortTitle: string; trustTag: "PROOF" | "CLUE" },
  layers: readonly SanitisedLayerSummary[] | undefined,
): VerdictCardLayerItem {
  const found = layers?.find((layer) => layer.id === meta.id);
  if (!found) {
    return {
      id: meta.id,
      shortTitle: meta.shortTitle,
      trustTag: meta.trustTag,
      status: "not-run",
      badge: "Not run",
      note: "Not checked on this scan.",
    };
  }
  return {
    id: meta.id,
    shortTitle: meta.shortTitle,
    trustTag: meta.trustTag,
    status: found.status,
    badge: stripPercentages(found.badge) || "Checked",
    note: stripPercentages(found.summary) || "Check completed.",
  };
}

/**
 * Pure privacy-safe data builder for the 1200×630 shareable PNG verdict card.
 */
export function buildVerdictCardData(input: VerdictCardInput): VerdictCardData {
  const explanation =
    input.explanation ??
    (input.explanationInput
      ? buildPlainExplanation(input.explanationInput)
      : {
          tone: "neutral" as const,
          badgeLabel: "No labels found",
          heading: "No digital labels or tool tags in this file",
          meaning: "This file does not carry a verified camera stamp or AI label.",
          whyBlankNote: null,
          caveat: NEGATIVE_CAVEAT,
          requiresNegativeCaveat: true,
          actionCards: [],
          suggestSpotterChecklist: true,
        });

  const fusionSource = input.fusion ?? input.explanationInput?.fusion ?? null;
  const rawLayers = fusionSource?.layers;
  const resolved = LAYER_META.map((meta) => resolveLayerItem(meta, rawLayers));

  return {
    theme: input.theme ?? "light",
    tone: explanation.tone,
    badgeLabel: stripPercentages(explanation.badgeLabel),
    heading: stripPercentages(explanation.heading),
    takeaway: stripPercentages(explanation.meaning),
    utcDate: formatCardUtcDate(input.scannedAt, input.generatedAt),
    layers: [resolved[0]!, resolved[1]!, resolved[2]!, resolved[3]!],
    caveat: NEGATIVE_CAVEAT,
    privacyLine: "Privacy-safe summary card · Excludes photo, filename, source URL, GPS & prompts.",
  };
}

function drawRoundedRect(
  ctx: VerdictCardCanvasContext,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + r);
  ctx.lineTo(x + width, y + height - r);
  ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  ctx.lineTo(x + r, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function wrapCanvasText(
  ctx: Pick<VerdictCardCanvasContext, "measureText">,
  text: string,
  maxWidth: number,
  maxLines: number,
): string[] {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (words.length === 0 || maxLines <= 0) return [];

  const lines: string[] = [];
  let current = words[0]!;

  for (let i = 1; i < words.length; i += 1) {
    const candidate = `${current} ${words[i]}`;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      lines.push(current);
      current = words[i]!;
      if (lines.length === maxLines - 1) {
        const remaining = [current, ...words.slice(i + 1)].join(" ");
        lines.push(truncateWithEllipsis(ctx, remaining, maxWidth));
        return lines;
      }
    }
  }
  lines.push(truncateWithEllipsis(ctx, current, maxWidth));
  return lines;
}

function truncateWithEllipsis(
  ctx: Pick<VerdictCardCanvasContext, "measureText">,
  text: string,
  maxWidth: number,
): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let cut = text;
  while (cut.length > 1 && ctx.measureText(`${cut}…`).width > maxWidth) {
    cut = cut.slice(0, -1).trimEnd();
  }
  return `${cut}…`;
}

function drawSunEmblem(
  ctx: VerdictCardCanvasContext,
  cx: number,
  cy: number,
  palette: CardPalette,
): void {
  ctx.save();
  ctx.strokeStyle = palette.ink;
  ctx.lineWidth = 2.2;
  for (let i = 0; i < 10; i += 1) {
    const angle = (i * Math.PI * 2) / 10;
    const x1 = cx + Math.cos(angle) * 14;
    const y1 = cy + Math.sin(angle) * 14;
    const x2 = cx + Math.cos(angle) * 18;
    const y2 = cy + Math.sin(angle) * 18;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(cx, cy, 11, 0, Math.PI * 2);
  ctx.fillStyle = palette.sun;
  ctx.fill();
  ctx.strokeStyle = "#322419";
  ctx.lineWidth = 2;
  ctx.stroke();
  // Eyes & smile
  ctx.fillStyle = "#322419";
  ctx.beginPath();
  ctx.arc(cx - 3.5, cy - 1.5, 1.4, 0, Math.PI * 2);
  ctx.arc(cx + 3.5, cy - 1.5, 1.4, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(cx - 4, cy + 2.5);
  ctx.quadraticCurveTo(cx, cy + 6.5, cx + 4, cy + 2.5);
  ctx.stroke();
  ctx.restore();
}

function drawPill(
  ctx: VerdictCardCanvasContext,
  x: number,
  y: number,
  label: string,
  colors: { bg: string; fg: string; bd: string },
  options: { font: string; height: number; padX: number },
): number {
  ctx.save();
  ctx.font = options.font;
  const textWidth = ctx.measureText(label).width;
  const width = Math.ceil(textWidth + options.padX * 2);
  drawRoundedRect(ctx, x, y, width, options.height, options.height / 2);
  ctx.fillStyle = colors.bg;
  ctx.fill();
  ctx.strokeStyle = colors.bd;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = colors.fg;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(label, x + options.padX, y + options.height / 2 + 0.5);
  ctx.restore();
  return width;
}

/**
 * Renders the 1200×630 warm editorial verdict card onto a Canvas 2D context.
 */
export function drawVerdictCard(ctx: VerdictCardCanvasContext, data: VerdictCardData): void {
  const palette = data.theme === "dark" ? DARK_PALETTE : LIGHT_PALETTE;
  const W = VERDICT_CARD_WIDTH;
  const H = VERDICT_CARD_HEIGHT;

  // Outer warm paper background
  ctx.fillStyle = palette.paper;
  ctx.fillRect(0, 0, W, H);

  // Subtle decorative warm header bar behind card
  ctx.fillStyle = palette.surface;
  ctx.fillRect(0, 0, W, 16);

  // Main editorial bubble shadow + container
  const cardX = 36;
  const cardY = 30;
  const cardW = W - 72;
  const cardH = H - 60;

  drawRoundedRect(ctx, cardX, cardY + 6, cardW, cardH, 24);
  ctx.fillStyle = palette.shadow;
  ctx.fill();

  drawRoundedRect(ctx, cardX, cardY, cardW, cardH, 24);
  ctx.fillStyle = palette.bubble;
  ctx.fill();
  ctx.strokeStyle = palette.ink;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Header brand + date
  drawSunEmblem(ctx, cardX + 44, cardY + 42, palette);

  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = palette.ink;
  ctx.font = '700 24px Georgia, "Times New Roman", serif';
  ctx.fillText("Slop Check", cardX + 74, cardY + 38);

  ctx.fillStyle = palette.muted;
  ctx.font = '700 13px "Trebuchet MS", system-ui, sans-serif';
  ctx.fillText("PRIVATE ON-DEVICE SUMMARY", cardX + 74, cardY + 60);

  // Right UTC date pill
  ctx.font = '700 14px "Trebuchet MS", system-ui, sans-serif';
  const dateTextWidth = ctx.measureText(data.utcDate).width;
  const datePillW = Math.ceil(dateTextWidth + 28);
  drawPill(
    ctx,
    cardX + cardW - 32 - datePillW,
    cardY + 28,
    data.utcDate,
    { bg: palette.surface, fg: palette.muted, bd: palette.lineStrong },
    { font: '700 14px "Trebuchet MS", system-ui, sans-serif', height: 30, padX: 14 },
  );

  // Header divider
  ctx.beginPath();
  ctx.moveTo(cardX + 32, cardY + 84);
  ctx.lineTo(cardX + cardW - 32, cardY + 84);
  ctx.strokeStyle = palette.line;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Verdict badge pill
  const toneColors = palette.tones[data.tone];
  drawPill(ctx, cardX + 32, cardY + 102, data.badgeLabel, toneColors, {
    font: '700 16px "Trebuchet MS", system-ui, sans-serif',
    height: 34,
    padX: 16,
  });

  // Main verdict heading (wrapped up to 2 lines)
  const contentMaxW = cardW - 64;
  ctx.fillStyle = palette.ink;
  ctx.font = '700 36px Georgia, "Times New Roman", serif';
  ctx.textBaseline = "top";
  const headingLines = wrapCanvasText(ctx, data.heading, contentMaxW, 2);
  let cursorY = cardY + 148;
  for (const line of headingLines) {
    ctx.fillText(line, cardX + 32, cursorY);
    cursorY += 42;
  }

  // Plain-English takeaway (wrapped up to 2 lines)
  cursorY += 4;
  ctx.fillStyle = palette.muted;
  ctx.font = '400 19px "Trebuchet MS", system-ui, sans-serif';
  const takeawayLines = wrapCanvasText(ctx, data.takeaway, contentMaxW, 2);
  for (const line of takeawayLines) {
    ctx.fillText(line, cardX + 32, cursorY);
    cursorY += 26;
  }

  // 4-Layer Proof vs Clue section
  const gridTop = cardY + 306;
  ctx.fillStyle = palette.muted;
  ctx.font = '700 12px "Trebuchet MS", system-ui, sans-serif';
  ctx.textBaseline = "top";
  ctx.fillText("4-LAYER CHECK SUMMARY · PROOF VS CLUE", cardX + 32, gridTop);

  const gap = 14;
  const colW = Math.floor((contentMaxW - gap * 3) / 4);
  const boxY = gridTop + 22;
  const boxH = 140;

  data.layers.forEach((layer, idx) => {
    const bx = cardX + 32 + idx * (colW + gap);
    const layerTone = palette.tones[statusToTone(layer.status)];

    drawRoundedRect(ctx, bx, boxY, colW, boxH, 14);
    ctx.fillStyle = palette.surface;
    ctx.fill();
    ctx.strokeStyle = layerTone.bd;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Top left accent bar
    drawRoundedRect(ctx, bx + 12, boxY + 12, 4, 22, 2);
    ctx.fillStyle = layerTone.fg;
    ctx.fill();

    // Proof / Clue tag pill
    const tagColors = layer.trustTag === "PROOF" ? palette.proof : palette.clue;
    drawPill(ctx, bx + 24, boxY + 12, layer.trustTag, tagColors, {
      font: '700 11px "Trebuchet MS", system-ui, sans-serif',
      height: 22,
      padX: 9,
    });

    // Layer title
    ctx.fillStyle = palette.ink;
    ctx.font = '700 15px Georgia, "Times New Roman", serif';
    ctx.textBaseline = "top";
    ctx.fillText(truncateWithEllipsis(ctx, layer.shortTitle, colW - 24), bx + 12, boxY + 42);

    // Layer status badge
    const badgeLabel = truncateWithEllipsis(ctx, layer.badge, colW - 44);
    drawPill(ctx, bx + 12, boxY + 66, badgeLabel, layerTone, {
      font: '700 12px "Trebuchet MS", system-ui, sans-serif',
      height: 24,
      padX: 10,
    });

    // Short 2-line note
    ctx.fillStyle = palette.muted;
    ctx.font = '400 12.5px "Trebuchet MS", system-ui, sans-serif';
    ctx.textBaseline = "top";
    const noteLines = wrapCanvasText(ctx, layer.note, colW - 24, 2);
    let ny = boxY + 98;
    for (const nline of noteLines) {
      ctx.fillText(nline, bx + 12, ny);
      ny += 16;
    }
  });

  // Footer divider + mandatory negative caveat + privacy guarantee
  const footerTop = boxY + boxH + 18;
  ctx.beginPath();
  ctx.moveTo(cardX + 32, footerTop);
  ctx.lineTo(cardX + cardW - 32, footerTop);
  ctx.strokeStyle = palette.line;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = palette.ink;
  ctx.font = '700 13.5px "Trebuchet MS", system-ui, sans-serif';
  ctx.textBaseline = "top";
  const caveatLines = wrapCanvasText(ctx, data.caveat, contentMaxW, 2);
  let fy = footerTop + 12;
  for (const cline of caveatLines) {
    ctx.fillText(cline, cardX + 32, fy);
    fy += 18;
  }

  ctx.fillStyle = palette.muted;
  ctx.font = '400 12.5px "Trebuchet MS", system-ui, sans-serif';
  ctx.fillText(data.privacyLine, cardX + 32, Math.min(fy + 4, cardY + cardH - 22));
}

/**
 * Renders the 1200×630 PNG summary card locally via Canvas 2D `toBlob` (CSP-safe:
 * never calls `fetch(dataUrl)` and never touches raw user photo bytes).
 */
export async function renderVerdictCardBlob(input: VerdictCardInput): Promise<Blob> {
  const data = buildVerdictCardData(input);

  if (typeof document !== "undefined" && typeof document.createElement === "function") {
    const canvas = document.createElement("canvas");
    canvas.width = VERDICT_CARD_WIDTH;
    canvas.height = VERDICT_CARD_HEIGHT;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Could not initialize Canvas 2D context for verdict card.");
    }
    drawVerdictCard(ctx, data);
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("Could not encode PNG verdict card."));
        }
      }, "image/png");
    });
  }

  if (typeof OffscreenCanvas !== "undefined") {
    const offscreen = new OffscreenCanvas(VERDICT_CARD_WIDTH, VERDICT_CARD_HEIGHT);
    const ctx = offscreen.getContext("2d");
    if (!ctx) {
      throw new Error("Could not initialize OffscreenCanvas 2D context for verdict card.");
    }
    drawVerdictCard(ctx, data);
    return await offscreen.convertToBlob({ type: "image/png" });
  }

  throw new Error("Canvas export is unavailable in this environment.");
}

/**
 * Downloads a PNG Blob via `URL.createObjectURL` + `<a download>` (strict CSP
 * compliant) and returns a revocation function for immediate unmount cleanup.
 */
export function triggerVerdictCardDownload(
  blob: Blob,
  filename = "slop-check-verdict.png",
): { url: string; revoke: () => void } {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();

  let revoked = false;
  const revoke = () => {
    if (revoked) return;
    revoked = true;
    URL.revokeObjectURL(url);
  };
  const timer = setTimeout(revoke, 1_500);
  return {
    url,
    revoke: () => {
      clearTimeout(timer);
      revoke();
    },
  };
}
