import { h, clear, debounce, blobUrlFromBytes, formatNumber, clamp } from "./dom.js";
import { icon } from "./icons.js";
import { LoupeView } from "./loupe.js";
import { isAvifBytes, decodeImageBytesToRgba } from "./wasm.js";

const mapsCache = new WeakMap();
const derivedRasterCache = new WeakMap();

const BIT_PLANE_CHANNELS = [
  { code: 0, id: "luma", label: "Luma" },
  { code: 1, id: "r", label: "R" },
  { code: 2, id: "g", label: "G" },
  { code: 3, id: "b", label: "B" },
];

const BIT_PLANE_INDICES = [0, 1, 2, 3, 4, 5, 6, 7];

const LEVEL_SWEEP_PRESETS = [
  { label: "Shadows", low: 0, high: 33 },
  { label: "Midtones", low: 33, high: 67 },
  { label: "Highlights", low: 67, high: 100 },
];

function fmtNum(v, digits = 3) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

function pct(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(2)}%`;
}

function bitLabel(bit) {
  if (bit === 0) return "0 · LSB";
  if (bit === 7) return "7 · MSB";
  return String(bit);
}

function bitTag(bit) {
  if (bit === 0) return " (LSB)";
  if (bit === 7) return " (MSB)";
  return "";
}

function hasRenderedMaps(bundle) {
  if (!bundle || typeof bundle !== "object") return false;
  if (bundle.noise && bundle.noise.data_url) return true;
  if (bundle.fft && bundle.fft.data_url) return true;
  if (bundle.sobel && bundle.sobel.data_url) return true;
  if (bundle.ela && bundle.ela.data_url) return true;
  if (Array.isArray(bundle.bit_planes) && bundle.bit_planes.some((bp) => Boolean(bp && bp.data_url))) {
    return true;
  }
  return false;
}

function buildMapCards(maps) {
  const cards = [];
  const push = (id, label, dataUrl, meta, note = "", missingText = "", extra = {}) => {
    cards.push({ id, label, dataUrl: dataUrl || "", meta: meta || "", note, missingText, ...extra });
  };
  push(
    "ela",
    "Error Level Analysis (ELA)",
    maps.ela && maps.ela.data_url,
    maps.ela ? `Q${maps.ela.quality_used} · mean ${fmtNum(maps.ela.mean_diff)} · p95 ${fmtNum(maps.ela.p95_diff)} · regional ratio ${fmtNum(maps.ela.regional_ratio)}` : "ELA unavailable",
    maps.ela ? maps.ela.summary : "",
    "ELA map was not produced for this image.",
  );
  push(
    "noise",
    "SRM Noise (3×3)",
    maps.noise && maps.noise.data_url,
    maps.noise ? `std ${fmtNum(maps.noise.global_std)} · block CV ${fmtNum(maps.noise.block_cv)} · variance ratio ${fmtNum(maps.noise.variance_ratio)}` : "Noise map unavailable",
    maps.noise ? maps.noise.summary : "",
  );
  push(
    "fft",
    "2D FFT Spectrum",
    maps.fft && maps.fft.data_url,
    maps.fft ? `periodic ${fmtNum(maps.fft.periodic_spike_ratio)} · mid/high energy ${fmtNum(maps.fft.mid_high_energy_ratio)} · slope ${fmtNum(maps.fft.high_freq_slope)}` : "FFT map unavailable",
    maps.fft ? `${maps.fft.periodic_summary || ""} ${maps.fft.rolloff_summary || ""}`.trim() : "",
  );
  push(
    "sobel",
    "Sobel Edges",
    maps.sobel && maps.sobel.data_url,
    maps.sobel ? `mean ${fmtNum(maps.sobel.mean_magnitude)} · max ${fmtNum(maps.sobel.max_magnitude)} · strong edges ${pct(maps.sobel.strong_edge_fraction)}` : "Sobel map unavailable",
  );
  push(
    "luminance-gradient",
    "Luminance Gradient (360°)",
    maps.luminance_gradient_data_url,
    "Directional brightness gradient mapped to hue, weighted by edge strength.",
  );
  const channelDefs = [
    ["channel-r", "Channel R (grayscale)", maps.channel_r_data_url],
    ["channel-g", "Channel G (grayscale)", maps.channel_g_data_url],
    ["channel-b", "Channel B (grayscale)", maps.channel_b_data_url],
    ["channel-y", "Luma Y (grayscale)", maps.channel_y_data_url],
    ["channel-cb", "Chroma Cb (isolated 2×)", maps.channel_cb_data_url],
    ["channel-cr", "Chroma Cr (isolated 2×)", maps.channel_cr_data_url],
  ];
  for (const [id, label, url] of channelDefs) {
    push(id, label, url, "Separated colour/luma component rendered on a derived raster.");
  }
  for (const bp of maps.bit_planes || []) {
    const chId = String(bp.channel || "luma").toLowerCase();
    push(
      `bitplane-${bp.bit}`,
      `Bit Plane ${bp.bit} · ${chId.toUpperCase()}`,
      bp.data_url,
      `ones ${pct(bp.ones_fraction)} · transition rate ${pct(bp.transition_rate)}`,
      "",
      "",
      { bitIndex: Number(bp.bit), bitChannel: chId },
    );
  }
  const cm = maps.copy_move || {};
  push(
    "copy-move",
    "Copy-Move Overlay",
    cm.overlay_data_url,
    `textured blocks ${cm.textured_blocks ?? 0} · matched pairs ${cm.matched_block_pairs ?? 0} · clusters ${cm.cluster_count ?? 0} · ${cm.suspicious ? "suspicious" : "no suspicious cluster"}`,
    cm.summary || "",
    "Copy-move overlay was not produced for this image.",
  );
  const ghost = maps.jpeg_ghost || { frames: [] };
  if (ghost.heatmap_data_url) {
    push(
      "jpeg-ghost-heatmap",
      "JPEG Ghost Sweep Heatmap",
      ghost.heatmap_data_url,
      `most uneven quality ${ghost.most_uneven_quality ?? "—"} · ${ghost.summary || ""}`,
    );
  }
  for (const frame of ghost.frames || []) {
    push(
      `jpeg-ghost-q${frame.quality}`,
      `JPEG Ghost Q${frame.quality}`,
      frame.data_url,
      `mean diff ${fmtNum(frame.mean_diff)} · regional variance ${fmtNum(frame.regional_variance)}`,
      "Re-saved local sweep frame across JPEG quality.",
    );
  }
  if ((ghost.frames || []).length === 0) {
    push(
      `jpeg-ghost-q${ghost.most_uneven_quality || 90}`,
      "JPEG Ghost Sweep",
      ghost.heatmap_data_url || "",
      ghost.summary || "JPEG ghost sweep unavailable",
      "",
      "No JPEG ghost frames were produced.",
    );
  }
  const levels = maps.level_sweep || {};
  push("level-shadows", "Level Sweep · Shadows", levels.shadows_data_url, "Stretched luminance slice 0–85.");
  push("level-midtones", "Level Sweep · Midtones", levels.midtones_data_url, "Stretched luminance slice 85–170.");
  push("level-highlights", "Level Sweep · Highlights", levels.highlights_data_url, "Stretched luminance slice 170–255.");
  const thumb = maps.exif_thumbnail || {};
  push(
    "exif-thumbnail",
    "EXIF Embedded Thumbnail",
    thumb.thumbnail_data_url,
    thumb.present
      ? `${thumb.main_width ?? "?"}×${thumb.main_height ?? "?"} main vs ${thumb.width ?? "?"}×${thumb.height ?? "?"} thumbnail · dHash distance ${thumb.report?.dhash_distance ?? "—"}`
      : "No EXIF metadata segment or embedded thumbnail was found in this image.",
    thumb.report?.summary || "",
    "No embedded EXIF thumbnail is present in this file.",
  );
  return cards;
}

export function computeHistogramStats(histogram) {
  if (!histogram || typeof histogram !== "object") return null;
  const binsLuma = Array.isArray(histogram.bins_luma) ? histogram.bins_luma : [];
  let sumBins = 0;
  let weightedSum = 0;
  let minActive = -1;
  let maxActive = -1;
  const count = Math.min(256, binsLuma.length);
  for (let i = 0; i < count; i += 1) {
    const c = Math.max(0, Number(binsLuma[i]) || 0);
    sumBins += c;
    weightedSum += i * c;
    if (c > 0) {
      if (minActive < 0) minActive = i;
      maxActive = i;
    }
  }
  const totalPixels = Math.max(0, Number(histogram.total_pixels) || sumBins);
  const denom = totalPixels > 0 ? totalPixels : 1;

  const shadowFraction = Number.isFinite(Number(histogram.shadow_fraction))
    ? Number(histogram.shadow_fraction)
    : count > 0
      ? Math.max(0, Number(binsLuma[0]) || 0) / denom
      : 0;
  const highlightFraction = Number.isFinite(Number(histogram.highlight_fraction))
    ? Number(histogram.highlight_fraction)
    : count >= 256
      ? Math.max(0, Number(binsLuma[255]) || 0) / denom
      : 0;
  const meanLuma = Number.isFinite(Number(histogram.mean_luma))
    ? Number(histogram.mean_luma)
    : sumBins > 0
      ? weightedSum / sumBins
      : 0;

  const hasRange = minActive >= 0 && maxActive >= minActive;
  const activeSpan = Number.isFinite(Number(histogram.active_luma_span))
    ? Number(histogram.active_luma_span)
    : hasRange
      ? maxActive - minActive
      : 0;

  let combGaps = Number.isFinite(Number(histogram.interior_comb_gaps))
    ? Number(histogram.interior_comb_gaps)
    : 0;
  if (!Number.isFinite(Number(histogram.interior_comb_gaps)) && hasRange && activeSpan >= 16) {
    let gaps = 0;
    for (let i = minActive + 1; i < maxActive; i += 1) {
      if ((Number(binsLuma[i]) || 0) === 0) gaps += 1;
    }
    combGaps = gaps;
  }

  return {
    totalPixels,
    shadowFraction,
    highlightFraction,
    shadowPct: (shadowFraction * 100).toFixed(1),
    highlightPct: (highlightFraction * 100).toFixed(1),
    hasShadowClip: shadowFraction >= 0.05,
    hasHighlightClip: highlightFraction >= 0.05,
    meanLuma,
    minActive: hasRange ? minActive : 0,
    maxActive: hasRange ? maxActive : 0,
    hasRange,
    dynamicRange: activeSpan,
    combGaps,
    hasCombGaps: activeSpan >= 32 && combGaps >= 12,
  };
}

export function drawHistogram(canvas, histogram, options = {}) {
  if (!canvas || !histogram) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const logScale = Boolean(options.logScale);
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const dark = document.documentElement.dataset.theme === "dark";
  ctx.fillStyle = dark ? "#191b18" : "#ffffff";
  ctx.fillRect(0, 0, w, h);
  const padL = 36;
  const padR = 10;
  const padT = 12;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = dark ? "#3a3e36" : "#c2c6bc";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i += 1) {
    const y = padT + (plotH * i) / 4;
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
  }
  for (const bin of [64, 128, 192]) {
    const x = padL + (bin / 255) * plotW;
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
  }
  ctx.stroke();

  ctx.fillStyle = dark ? "#a6aba0" : "#565a52";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText("0", padL, h - 6);
  ctx.fillText("128", padL + plotW / 2 - 10, h - 6);
  ctx.fillText("255", padL + plotW - 20, h - 6);
  ctx.save();
  ctx.translate(11, padT + plotH / 2 + (logScale ? 38 : 26));
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(logScale ? "log(count + 1)" : "pixel count", 0, 0);
  ctx.restore();

  const maxBin = Math.max(
    1,
    Number(histogram.max_rgb) || 0,
    Number(histogram.max_luma) || 0,
    ...(histogram.bins_r || [0]).slice(0, 256),
    ...(histogram.bins_g || [0]).slice(0, 256),
    ...(histogram.bins_b || [0]).slice(0, 256),
    ...(histogram.bins_luma || [0]).slice(0, 256),
  );
  const logDenom = Math.log1p(maxBin) || 1;

  const series = [
    { bins: histogram.bins_r, color: dark ? "#ff8a80" : "#e14d43", width: 1.2, alpha: 0.85, fillAlpha: 0.12 },
    { bins: histogram.bins_g, color: dark ? "#7ce0a3" : "#2f9e5b", width: 1.2, alpha: 0.85, fillAlpha: 0.12 },
    { bins: histogram.bins_b, color: dark ? "#8fb6ff" : "#3b7be6", width: 1.2, alpha: 0.85, fillAlpha: 0.12 },
    { bins: histogram.bins_luma, color: dark ? "#f4f5f0" : "#685644", width: 1.6, alpha: 0.92, fillAlpha: 0.16 },
  ];
  const baseY = padT + plotH;
  for (const s of series) {
    if (!Array.isArray(s.bins) || s.bins.length === 0) continue;
    const count = Math.min(256, s.bins.length);
    ctx.beginPath();
    for (let i = 0; i < count; i += 1) {
      const x = padL + (i / 255) * plotW;
      const val = Math.max(0, Number(s.bins[i]) || 0);
      const ratio = logScale ? Math.log1p(val) / logDenom : Math.min(1, val / maxBin);
      const y = baseY - ratio * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.globalAlpha = s.alpha;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    ctx.stroke();

    ctx.lineTo(padL + ((count - 1) / 255) * plotW, baseY);
    ctx.lineTo(padL, baseY);
    ctx.closePath();
    ctx.globalAlpha = s.fillAlpha;
    ctx.fillStyle = s.color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

export function mountForensics(container, item, ctx) {
  clear(container);
  // Exact original bytes — never mutated.
  const bytes = item.bytes;
  const mime = item.mime || (item.report && item.report.image_info && item.report.image_info.mime) || "application/octet-stream";
  let width = (item.report && item.report.image_info && item.report.image_info.width) || 0;
  let height = (item.report && item.report.image_info && item.report.image_info.height) || 0;

  let destroyed = false;
  let loupe = null;
  let maps = mapsCache.get(item) || null;
  let usedBrowserRgbaFallback = Boolean(maps && maps._browserDecodedAvif);
  let decodedAvifCache = null;
  let activeMapId = "ela";
  let elaQuality = maps && maps.ela_quality ? maps.ela_quality : 90;
  let levelLow = 33;
  let levelHigh = 67;
  let bitPlaneBit = 0;
  let bitPlaneChannel = 0;
  let bitPlaneGeneration = 0;
  let histogramLogScale = false;
  let elaLiveUrl = null;
  let levelLiveUrl = null;
  const mapState = new Map();
  const lumaBitPlaneOriginals = new Map();
  const bitPlaneUrlCache = new Map();
  const objectUrls = new Set();

  const root = h("section", { class: "forensic-lab", id: "forensic-lab", "aria-labelledby": "forensic-lab-title" });
  container.appendChild(root);

  const statusEl = h("p", { class: "inline-status", role: "status", "aria-live": "polite" }, "Preparing forensic visual maps…");
  const galleryGrid = h("div", { class: "forensic-map-grid" });
  const mapCountEl = h("span", { class: "small muted" }, "");
  const stageMapImg = h("img", { class: "forensic-stage-img forensic-stage-map", alt: "Active forensic map", draggable: "false" });
  const stageOrigImg = h("img", { class: "forensic-stage-img forensic-stage-original", alt: "Original image", src: item.previewUrl || "", draggable: "false" });
  const splitValue = h("span", { class: "mono" }, "50%");
  const stageLabel = h("span", { class: "forensic-stage-map-label" }, "ELA");
  const stageOrigTag = h("span", { class: "forensic-stage-tag forensic-stage-tag-left" }, "Original");
  const stageMapTag = h("span", { class: "forensic-stage-tag forensic-stage-tag-right" }, stageLabel);
  const stageSplitLine = h(
    "span",
    { class: "forensic-split-line", "aria-hidden": "true" },
    h("span", { class: "forensic-split-grip" }, "⇔"),
  );
  const stageWrap = h(
    "div",
    { class: "forensic-stage", id: "forensic-stage", dataset: { stageMode: "split" } },
    stageOrigImg,
    stageMapImg,
    stageSplitLine,
    stageOrigTag,
    stageMapTag,
  );
  let splitPct = 50;
  stageWrap.style.setProperty("--split", "50%");

  function setSplitPct(v) {
    splitPct = clamp(Math.round(Number(v)), 0, 100);
    splitSlider.value = String(splitPct);
    if (stageWrap.dataset.stageMode === "split") {
      splitValue.textContent = `${splitPct}%`;
    }
    stageWrap.style.setProperty("--split", `${splitPct}%`);
  }

  let stageDragging = false;
  function updateSplitFromPointer(event) {
    if (stageWrap.dataset.stageMode !== "split") return;
    const rect = stageWrap.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplitPct(((event.clientX - rect.left) / rect.width) * 100);
  }
  stageWrap.addEventListener("pointerdown", (event) => {
    if (stageWrap.dataset.stageMode !== "split") return;
    if (event.button !== undefined && event.button !== 0) return;
    stageDragging = true;
    stageWrap.classList.add("is-dragging");
    try {
      stageWrap.setPointerCapture(event.pointerId);
    } catch {
      // Ignore synthetic events without pointer capture.
    }
    updateSplitFromPointer(event);
  });
  stageWrap.addEventListener("pointermove", (event) => {
    if (stageDragging) updateSplitFromPointer(event);
  });
  const endStageDrag = () => {
    stageDragging = false;
    stageWrap.classList.remove("is-dragging");
  };
  stageWrap.addEventListener("pointerup", endStageDrag);
  stageWrap.addEventListener("pointercancel", endStageDrag);

  const splitSlider = h("input", {
    id: "split-curtain",
    type: "range",
    min: "0",
    max: "100",
    step: "1",
    value: "50",
    "aria-label": "Split curtain between original image and active forensic map",
    onInput: (event) => setSplitPct(event.target.value),
  });
  const splitPresetButtons = [
    [0, "Map 100%"],
    [50, "50 / 50"],
    [100, "Original"],
  ].map(([pctVal, label]) =>
    h(
      "button",
      {
        type: "button",
        class: "forensic-sub-btn forensic-sub-btn-text",
        onClick: () => setSplitPct(pctVal),
      },
      label,
    ),
  );

  function syncStageMode(mode, isFft = false) {
    stageWrap.dataset.stageMode = mode;
    stageMapImg.classList.toggle("forensic-stage-fft", Boolean(isFft));
    const isSplit = mode === "split";
    stageOrigImg.hidden = mode === "standalone";
    stageMapImg.hidden = mode === "original";
    stageOrigTag.hidden = mode === "standalone";
    stageMapTag.hidden = mode === "original";
    stageSplitLine.hidden = !isSplit;
    splitSlider.disabled = !isSplit;
    for (const btn of splitPresetButtons) btn.disabled = !isSplit;
    splitValue.textContent = isSplit ? `${splitPct}%` : mode === "standalone" ? "Standalone" : "Original";
  }

  const elaValue = h("span", { id: "ela-quality-value", class: "mono" }, String(elaQuality));
  const elaStatus = h("span", { class: "small muted", id: "ela-live-status" }, "Live ELA preview");
  const elaSlider = h("input", {
    id: "ela-quality",
    type: "range",
    min: "45",
    max: "98",
    step: "1",
    value: String(elaQuality),
    "aria-label": "ELA JPEG quality (45 to 98)",
    onInput: (event) => {
      elaQuality = clamp(Number(event.target.value), 45, 98);
      elaValue.textContent = String(elaQuality);
      debouncedEla();
    },
    onChange: (event) => {
      elaQuality = clamp(Number(event.target.value), 45, 98);
      elaValue.textContent = String(elaQuality);
      runEla();
    },
  });

  const levelLowValue = h("span", { class: "mono" }, String(levelLow));
  const levelHighValue = h("span", { class: "mono" }, String(levelHigh));
  const levelLowSlider = h("input", {
    id: "level-low",
    type: "range",
    min: "0",
    max: "100",
    step: "1",
    value: String(levelLow),
    "aria-label": "Level sweep low percentage",
    onInput: (event) => {
      levelLow = clamp(Number(event.target.value), 0, 100);
      levelLowValue.textContent = String(levelLow);
      debouncedLevel();
    },
    onChange: (event) => {
      levelLow = clamp(Number(event.target.value), 0, 100);
      levelLowValue.textContent = String(levelLow);
      runLevelSweep();
    },
  });
  const levelHighSlider = h("input", {
    id: "level-high",
    type: "range",
    min: "0",
    max: "100",
    step: "1",
    value: String(levelHigh),
    "aria-label": "Level sweep high percentage",
    onInput: (event) => {
      levelHigh = clamp(Number(event.target.value), 0, 100);
      levelHighValue.textContent = String(levelHigh);
      debouncedLevel();
    },
    onChange: (event) => {
      levelHigh = clamp(Number(event.target.value), 0, 100);
      levelHighValue.textContent = String(levelHigh);
      runLevelSweep();
    },
  });
  const levelStatus = h(
    "span",
    { class: "small muted inline-status", id: "level-sweep-status" },
    `Stretched luminance window ${levelLow}%–${levelHigh}% (L ${Math.round(levelLow * 2.55)}–${Math.round(levelHigh * 2.55)})`,
  );
  const levelPreview = h("img", {
    class: "forensic-live-preview",
    id: "level-sweep-preview",
    alt: "Live level sweep preview",
    hidden: true,
  });
  const levelPresetBar = h(
    "div",
    { class: "forensic-sub-group inline-status", role: "group", "aria-label": "Level sweep presets" },
    ...LEVEL_SWEEP_PRESETS.map((preset) =>
      h(
        "button",
        {
          type: "button",
          class: "forensic-sub-btn forensic-sub-btn-text",
          onClick: () => {
            levelLow = preset.low;
            levelHigh = preset.high;
            levelLowSlider.value = String(levelLow);
            levelHighSlider.value = String(levelHigh);
            levelLowValue.textContent = String(levelLow);
            levelHighValue.textContent = String(levelHigh);
            runLevelSweep({ activateStage: true });
          },
        },
        `${preset.label} (${preset.low}–${preset.high}%)`,
      ),
    ),
    h(
      "button",
      {
        type: "button",
        id: "level-sweep-stage-btn",
        class: "forensic-sub-btn forensic-sub-btn-text forensic-sub-btn-alt",
        onClick: () => runLevelSweep({ activateStage: true }),
      },
      "Show on stage",
    ),
  );
  const levelControls = h(
    "div",
    { class: "forensic-subcontrol" },
    h("label", { for: "level-low" }, "Level low: ", levelLowValue, "%"),
    levelLowSlider,
    h("label", { for: "level-high" }, "Level high: ", levelHighValue, "%"),
    levelHighSlider,
    levelPresetBar,
    levelStatus,
    levelPreview,
  );

  const bitPlaneStatus = h(
    "span",
    { class: "forensic-sub-note", id: "bit-plane-status", role: "status", "aria-live": "polite" },
    "Select a channel (Luma / R / G / B) and bit (0–7) to inspect bit planes live.",
  );
  const bitChannelButtons = BIT_PLANE_CHANNELS.map((ch) =>
    h(
      "button",
      {
        type: "button",
        class: "forensic-sub-btn forensic-sub-btn-alt",
        dataset: { bitChannel: ch.id, bitChannelCode: String(ch.code) },
        "aria-pressed": ch.code === bitPlaneChannel ? "true" : "false",
        onClick: () => {
          bitPlaneChannel = ch.code;
          syncBitPlaneButtons();
          runBitPlaneSelection({ activateStage: true, refreshGallery: true });
        },
      },
      ch.label,
    ),
  );
  const bitIndexButtons = BIT_PLANE_INDICES.map((bit) =>
    h(
      "button",
      {
        type: "button",
        class: "forensic-sub-btn",
        dataset: { bitIndex: String(bit) },
        "aria-pressed": bit === bitPlaneBit ? "true" : "false",
        onClick: () => {
          bitPlaneBit = bit;
          syncBitPlaneButtons();
          runBitPlaneSelection({ activateStage: true, refreshGallery: false });
        },
      },
      bitLabel(bit),
    ),
  );
  const bitPlaneControls = h(
    "div",
    { class: "forensic-sub-bar forensic-sub-bar-stack", id: "bit-plane-controls" },
    h(
      "div",
      { class: "forensic-sub-labeled-group" },
      h("span", { class: "forensic-sub-label" }, "Channel"),
      h(
        "div",
        { class: "forensic-sub-group", role: "group", "aria-label": "Bit-plane source channel" },
        ...bitChannelButtons,
      ),
    ),
    h(
      "div",
      { class: "forensic-sub-labeled-group" },
      h("span", { class: "forensic-sub-label" }, "Bit"),
      h(
        "div",
        { class: "forensic-sub-group", role: "group", "aria-label": "Bit-plane index 0 to 7" },
        ...bitIndexButtons,
      ),
    ),
    bitPlaneStatus,
  );

  const controls = h(
    "div",
    { class: "forensic-controls" },
    h(
      "div",
      { class: "forensic-control-row" },
      h("label", { for: "split-curtain", class: "control-label" }, "Split curtain", splitValue),
      splitSlider,
      h("div", { class: "forensic-sub-group", role: "group", "aria-label": "Split curtain presets" }, ...splitPresetButtons),
    ),
    h(
      "div",
      { class: "forensic-control-row" },
      h("label", { for: "ela-quality", class: "control-label" }, "Live ELA quality (45–98)", elaValue),
      elaSlider,
      elaStatus,
    ),
    h(
      "div",
      { class: "forensic-control-row forensic-control-row-wide" },
      h("span", { class: "control-label" }, "Level Sweep range (0–100%)"),
      levelControls,
    ),
    h(
      "div",
      { class: "forensic-control-row forensic-control-row-wide" },
      h("span", { class: "control-label" }, "Bit Plane inspector"),
      bitPlaneControls,
    ),
  );

  const histogramCanvas = h("canvas", {
    id: "forensic-histogram-canvas",
    class: "forensic-histogram-canvas",
    width: 720,
    height: 220,
    "aria-label": "256-bin RGB and luminance histogram",
  });
  const histogramLegend = h(
    "div",
    { class: "histogram-legend", "aria-hidden": "true" },
    h("span", {}, h("i", { class: "hist-dot hist-luma" }), "Luma"),
    h("span", {}, h("i", { class: "hist-dot hist-r" }), "R"),
    h("span", {}, h("i", { class: "hist-dot hist-g" }), "G"),
    h("span", {}, h("i", { class: "hist-dot hist-b" }), "B"),
  );
  const histLinearBtn = h(
    "button",
    {
      type: "button",
      id: "histogram-scale-linear",
      class: "segmented-btn",
      dataset: { scale: "linear" },
      "aria-pressed": "true",
      onClick: () => setHistogramScale(false),
    },
    "Linear",
  );
  const histLogBtn = h(
    "button",
    {
      type: "button",
      id: "histogram-scale-log",
      class: "segmented-btn",
      dataset: { scale: "log" },
      "aria-pressed": "false",
      onClick: () => setHistogramScale(true),
    },
    "Log",
  );
  const histogramScaleGroup = h(
    "div",
    { class: "segmented-group", role: "group", "aria-label": "Histogram vertical scale" },
    histLinearBtn,
    histLogBtn,
  );
  const histogramAxis = h(
    "div",
    { class: "histogram-axis", "aria-hidden": "true" },
    h("span", {}, "0 · Shadows"),
    h("span", {}, "128 · Midtones"),
    h("span", {}, "255 · Highlights"),
  );
  const histogramStatsList = h("dl", { class: "histogram-stats", id: "forensic-histogram-stats" });
  const histogramCaption = h("p", { class: "histogram-caption" }, "");
  const histogramSection = h(
    "section",
    { class: "forensic-card", "aria-labelledby": "histogram-heading" },
    h(
      "div",
      { class: "forensic-card-head" },
      h("h4", { id: "histogram-heading" }, "256-Bin Channel Histogram"),
      h(
        "div",
        { class: "forensic-sub-actions" },
        histogramScaleGroup,
        histogramLegend,
      ),
    ),
    h("div", { class: "histogram-plot-wrap" }, histogramCanvas, histogramAxis),
    histogramStatsList,
    histogramCaption,
  );

  const loupeMount = h("div", { class: "forensic-loupe-mount" });
  const stageSection = h(
    "section",
    { class: "forensic-card forensic-stage-card", "aria-labelledby": "stage-heading" },
    h(
      "div",
      { class: "forensic-card-head" },
      h("h4", { id: "stage-heading" }, "Original vs Active Forensic Map"),
      h("span", { class: "small muted" }, "Uses a derived raster — original bytes are never modified."),
    ),
    stageWrap,
    controls,
  );

  let debouncedEla = debounce(runEla, 120);
  let debouncedLevel = debounce(() => runLevelSweep(), 100);

  function setBlobUrl(prev, bytesOut, setter) {
    if (prev) {
      URL.revokeObjectURL(prev);
      objectUrls.delete(prev);
    }
    const url = blobUrlFromBytes(bytesOut, "image/png");
    objectUrls.add(url);
    setter(url);
    return url;
  }

  function syncBitPlaneButtons() {
    for (const btn of bitChannelButtons) {
      btn.setAttribute(
        "aria-pressed",
        Number(btn.dataset.bitChannelCode) === bitPlaneChannel ? "true" : "false",
      );
    }
    for (const btn of bitIndexButtons) {
      btn.setAttribute(
        "aria-pressed",
        Number(btn.dataset.bitIndex) === bitPlaneBit ? "true" : "false",
      );
    }
  }

  function setHistogramScale(useLog) {
    histogramLogScale = Boolean(useLog);
    histLinearBtn.setAttribute("aria-pressed", histogramLogScale ? "false" : "true");
    histLogBtn.setAttribute("aria-pressed", histogramLogScale ? "true" : "false");
    if (maps && maps.histogram && !destroyed) {
      drawHistogram(histogramCanvas, maps.histogram, { logScale: histogramLogScale });
    }
  }

  function renderHistogramStats(histogram) {
    clear(histogramStatsList);
    const stats = computeHistogramStats(histogram);
    if (!stats) return;
    const rangeText = stats.hasRange
      ? `${stats.minActive}–${stats.maxActive} (${stats.dynamicRange} lvls${stats.combGaps > 0 ? ` · ${stats.combGaps} gaps` : ""})`
      : "—";
    histogramStatsList.append(
      h(
        "div",
        {
          class: "histogram-stat",
          dataset: stats.hasShadowClip ? { alert: "true" } : {},
        },
        h("dt", {}, "Shadow clip (0)"),
        h("dd", {}, `${stats.shadowPct}%`),
      ),
      h(
        "div",
        {
          class: "histogram-stat",
          dataset: stats.hasHighlightClip ? { alert: "true" } : {},
        },
        h("dt", {}, "Highlight clip (255)"),
        h("dd", {}, `${stats.highlightPct}%`),
      ),
      h(
        "div",
        { class: "histogram-stat" },
        h("dt", {}, "Mean luma"),
        h("dd", {}, `${stats.meanLuma.toFixed(1)} / 255`),
      ),
      h(
        "div",
        {
          class: "histogram-stat",
          dataset: stats.hasCombGaps ? { alert: "true" } : {},
        },
        h("dt", {}, "Dynamic range"),
        h("dd", {}, rangeText),
      ),
    );
  }

  /**
   * Returns bytes suitable for Wasm interactive map exports (ELA, Level Sweep,
   * Bit Plane). For standard formats this is `bytes` directly; for browser-
   * decoded AVIF images where Wasm lacks an AV1 decoder, derives a local
   * lossless PNG raster without ever mutating `item.bytes`.
   */
  async function getInteractiveRasterBytes() {
    if (!usedBrowserRgbaFallback) return bytes;
    const cached = derivedRasterCache.get(item);
    if (cached) return cached;
    const decoded =
      decodedAvifCache ||
      (await decodeImageBytesToRgba(bytes, mime || "image/avif", {
        maxEdge: 4096,
        maxPixels: 16_000_000,
      }));
    decodedAvifCache = decoded;
    if (
      ctx.wasm &&
      typeof ctx.wasm.scrubReencodeRgba === "function" &&
      typeof ctx.wasm.hasExport === "function" &&
      ctx.wasm.hasExport("prov_wasm_scrub_reencode_rgba")
    ) {
      const pngBytes = ctx.wasm.scrubReencodeRgba(decoded.rgba, decoded.width, decoded.height, 0, 100);
      derivedRasterCache.set(item, pngBytes);
      return pngBytes;
    }
    return bytes;
  }

  async function runEla() {
    if (destroyed) return;
    try {
      elaStatus.textContent = `Rendering ELA at Q${elaQuality}…`;
      const inputBytes = await getInteractiveRasterBytes();
      if (destroyed) return;
      const png = ctx.wasm.elaPng(inputBytes, elaQuality);
      if (destroyed) return;
      elaLiveUrl = setBlobUrl(elaLiveUrl, png, (url) => {
        const entry = mapState.get("ela");
        if (entry) {
          entry.dataUrl = url;
          entry.meta = `Q${elaQuality} (live) · ${entry.meta.replace(/^Q\d+( \(live\))? · /, "")}`;
        }
        if (activeMapId === "ela") {
          stageMapImg.src = url;
        }
        const cardImg = galleryGrid.querySelector(`[data-map-id="ela"] img`);
        if (cardImg) cardImg.src = url;
        const card = galleryGrid.querySelector(`[data-map-id="ela"]`);
        if (card) card.dataset.live = "true";
      });
      elaStatus.textContent = `Live ELA rendered at Q${elaQuality} via prov_wasm_ela_png.`;
      if (maps) maps.ela_quality = elaQuality;
    } catch (err) {
      if (!destroyed) elaStatus.textContent = err && err.message ? err.message : "ELA render failed.";
    }
  }

  async function runLevelSweep(options = {}) {
    if (destroyed) return;
    const lo = Math.min(levelLow, levelHigh);
    const hi = Math.max(levelLow, levelHigh);
    const lumaLo = Math.round(lo * 2.55);
    const lumaHi = Math.round(hi * 2.55);
    try {
      levelStatus.textContent = `Rendering stretched luminance window ${lo}%–${hi}% (L ${lumaLo}–${lumaHi})…`;
      const inputBytes = await getInteractiveRasterBytes();
      if (destroyed) return;
      const png = ctx.wasm.levelSweepPng(inputBytes, lo, hi);
      if (destroyed) return;
      levelLiveUrl = setBlobUrl(levelLiveUrl, png, (url) => {
        levelPreview.src = url;
        levelPreview.hidden = false;
        if (options.activateStage || activeMapId === "level-sweep-live") {
          activeMapId = "level-sweep-live";
          stageMapImg.src = url;
          stageLabel.textContent = `Level Sweep ${lo}%–${hi}% (L ${lumaLo}–${lumaHi})`;
          syncStageMode("split", false);
          for (const btn of galleryGrid.querySelectorAll(".forensic-map-card")) {
            btn.setAttribute("aria-pressed", "false");
          }
        }
      });
      levelStatus.textContent = `Stretched luminance window ${lo}%–${hi}% (L ${lumaLo}–${lumaHi}) via prov_wasm_level_sweep_png.`;
    } catch (err) {
      if (!destroyed) levelStatus.textContent = err && err.message ? err.message : "Level sweep failed.";
    }
  }

  function applyBitPlaneCardUpdate(bit, chMeta, url, metaText) {
    const id = `bitplane-${bit}`;
    const label = `Bit Plane ${bit} · ${chMeta.label.toUpperCase()}`;
    const entry = mapState.get(id);
    if (entry) {
      entry.dataUrl = url;
      entry.label = label;
      entry.meta = metaText;
      entry.bitIndex = bit;
      entry.bitChannel = chMeta.id;
    }
    const card = galleryGrid.querySelector(`[data-map-id="${id}"]`);
    if (card) {
      card.dataset.bitChannel = chMeta.id;
      const thumbBox = card.querySelector(".forensic-map-thumb");
      let img = card.querySelector("img");
      if (!img && thumbBox) {
        clear(thumbBox);
        img = h("img", { src: url, alt: "", loading: "lazy", decoding: "async" });
        thumbBox.appendChild(img);
      } else if (img) {
        img.src = url;
      }
      const labelEl = card.querySelector(".forensic-map-label");
      if (labelEl) labelEl.textContent = label;
      const metaEl = card.querySelector(".forensic-map-meta");
      if (metaEl) metaEl.textContent = metaText;
    }
  }

  async function renderSingleBitPlane(bit, chMeta, inputBytes, hasBitPlaneExport) {
    const cacheKey = `${chMeta.id}-${bit}`;
    if (bitPlaneUrlCache.has(cacheKey)) {
      return bitPlaneUrlCache.get(cacheKey);
    }
    if (!hasBitPlaneExport && chMeta.code === 0 && lumaBitPlaneOriginals.has(bit)) {
      return lumaBitPlaneOriginals.get(bit);
    }
    const png = ctx.wasm.bitPlanePng(inputBytes, bit, chMeta.code);
    const url = blobUrlFromBytes(png, "image/png");
    objectUrls.add(url);
    const origLuma = chMeta.code === 0 ? lumaBitPlaneOriginals.get(bit) : null;
    const result = {
      url,
      meta: origLuma
        ? `${origLuma.meta} · live`
        : `Live ${chMeta.label} bit ${bit}${bitTag(bit)} via prov_wasm_bit_plane_png`,
    };
    bitPlaneUrlCache.set(cacheKey, result);
    return result;
  }

  async function runBitPlaneSelection({ activateStage = true, refreshGallery = false } = {}) {
    if (destroyed) return;
    const chMeta = BIT_PLANE_CHANNELS.find((c) => c.code === bitPlaneChannel) || BIT_PLANE_CHANNELS[0];
    const targetBit = clamp(bitPlaneBit, 0, 7);
    const hasBitPlaneExport =
      ctx.wasm &&
      typeof ctx.wasm.bitPlanePng === "function" &&
      typeof ctx.wasm.hasExport === "function" &&
      ctx.wasm.hasExport("prov_wasm_bit_plane_png");

    if (!hasBitPlaneExport && chMeta.code !== 0) {
      bitPlaneStatus.textContent =
        "R / G / B bit-plane extraction requires prov_wasm_bit_plane_png (showing Luma fallback).";
      bitPlaneChannel = 0;
      syncBitPlaneButtons();
      return;
    }

    const gen = ++bitPlaneGeneration;
    try {
      bitPlaneStatus.textContent = `Rendering Bit Plane ${targetBit}${bitTag(targetBit)} · ${chMeta.label}…`;
      let inputBytes = bytes;
      if (hasBitPlaneExport) {
        inputBytes = await getInteractiveRasterBytes();
        if (destroyed || gen !== bitPlaneGeneration) return;
      }

      const selected = await renderSingleBitPlane(targetBit, chMeta, inputBytes, hasBitPlaneExport);
      if (destroyed || gen !== bitPlaneGeneration) return;

      applyBitPlaneCardUpdate(targetBit, chMeta, selected.url, selected.meta);
      if (activateStage) {
        if (mapState.has(`bitplane-${targetBit}`)) {
          setActiveMap(`bitplane-${targetBit}`);
        } else {
          activeMapId = `bitplane-${targetBit}`;
          stageMapImg.src = selected.url;
          for (const btn of galleryGrid.querySelectorAll(".forensic-map-card")) {
            btn.setAttribute("aria-pressed", "false");
          }
        }
        stageLabel.textContent = `Bit Plane ${targetBit}${bitTag(targetBit)} · ${chMeta.label}`;
      }
      bitPlaneStatus.textContent = hasBitPlaneExport
        ? `Bit Plane ${targetBit}${bitTag(targetBit)} · ${chMeta.label} via prov_wasm_bit_plane_png.`
        : `Bit Plane ${targetBit}${bitTag(targetBit)} · ${chMeta.label} (${selected.meta}).`;

      if (refreshGallery) {
        for (const bit of BIT_PLANE_INDICES) {
          if (bit === targetBit) continue;
          await new Promise((resolve) => setTimeout(resolve, 0));
          if (destroyed || gen !== bitPlaneGeneration) return;
          const rendered = await renderSingleBitPlane(bit, chMeta, inputBytes, hasBitPlaneExport);
          if (destroyed || gen !== bitPlaneGeneration) return;
          applyBitPlaneCardUpdate(bit, chMeta, rendered.url, rendered.meta);
        }
      }
    } catch (err) {
      if (!destroyed && gen === bitPlaneGeneration) {
        bitPlaneStatus.textContent = err && err.message ? err.message : "Bit plane render failed.";
      }
    }
  }

  const NON_SPATIAL_MAPS = new Set(["fft", "exif_thumb"]);

  function setActiveMap(id) {
    if (!mapState.has(id)) return;
    activeMapId = id;
    const entry = mapState.get(id);
    stageMapImg.src = entry.dataUrl || "";
    stageLabel.textContent = entry.label;
    const isStandalone = NON_SPATIAL_MAPS.has(id);
    syncStageMode(isStandalone ? "standalone" : "split", id === "fft");
    for (const btn of galleryGrid.querySelectorAll(".forensic-map-card")) {
      btn.setAttribute("aria-pressed", btn.dataset.mapId === id ? "true" : "false");
    }
    if (Number.isInteger(entry.bitIndex)) {
      bitPlaneBit = entry.bitIndex;
      const ch = BIT_PLANE_CHANNELS.find((c) => c.id === entry.bitChannel);
      if (ch) bitPlaneChannel = ch.code;
      syncBitPlaneButtons();
    }
  }

  function renderGallery() {
    clear(galleryGrid);
    const originalCard = h(
      "button",
      {
        type: "button",
        class: "forensic-map-card forensic-map-original",
        dataset: { mapId: "original" },
        "aria-pressed": "false",
        onClick: () => {
          activeMapId = "original";
          stageLabel.textContent = "Original";
          syncStageMode("original", false);
          for (const btn of galleryGrid.querySelectorAll(".forensic-map-card")) {
            btn.setAttribute("aria-pressed", btn === originalCard ? "true" : "false");
          }
        },
      },
      h("div", { class: "forensic-map-thumb" }, h("img", { src: item.previewUrl || "", alt: "Original image thumbnail" })),
      h("span", { class: "forensic-map-label" }, "Original image"),
      h("span", { class: "forensic-map-meta" }, "Reference without forensic processing."),
    );
    galleryGrid.appendChild(originalCard);
    for (const entry of mapState.values()) {
      const thumb = entry.dataUrl
        ? h("img", { src: entry.dataUrl, alt: "", decoding: "async" })
        : h("span", { class: "forensic-map-missing" }, entry.missingText || "Not available for this file.");
      const cardDataset = { mapId: entry.id };
      if (Number.isInteger(entry.bitIndex)) {
        cardDataset.bitIndex = String(entry.bitIndex);
        cardDataset.bitChannel = entry.bitChannel || "luma";
      }
      const card = h(
        "button",
        {
          type: "button",
          class: "forensic-map-card",
          dataset: cardDataset,
          "aria-pressed": entry.id === activeMapId ? "true" : "false",
          title: entry.note || entry.meta,
          onClick: () => setActiveMap(entry.id),
        },
        h("div", { class: "forensic-map-thumb" }, thumb),
        h("span", { class: "forensic-map-label" }, entry.label),
        h("span", { class: "forensic-map-meta" }, entry.meta),
      );
      galleryGrid.appendChild(card);
    }
    mapCountEl.textContent = `${mapState.size} forensic maps rendered from the derived raster`;
  }

  function hydrateMaps(bundle) {
    maps = bundle;
    mapsCache.set(item, bundle);
    usedBrowserRgbaFallback = Boolean(bundle._browserDecodedAvif);
    if (!width && bundle.width) width = bundle.width;
    if (!height && bundle.height) height = bundle.height;
    if (width > 0 && height > 0) {
      const ar = clamp(width / height, 0.55, 2.4);
      stageWrap.style.setProperty("--stage-ar", ar.toFixed(4));
    }
    if (bundle.level_midtones && bundle.level_midtones.data_url && !levelLiveUrl) {
      levelPreview.src = bundle.level_midtones.data_url;
      levelPreview.hidden = false;
    }
    if (bundle.ela_quality) {
      elaQuality = clamp(bundle.ela_quality, 45, 98);
      elaSlider.value = String(elaQuality);
      elaValue.textContent = String(elaQuality);
    }
    lumaBitPlaneOriginals.clear();
    for (const bp of bundle.bit_planes || []) {
      const bit = Number(bp.bit);
      if (Number.isInteger(bit) && bp.data_url) {
        lumaBitPlaneOriginals.set(bit, {
          url: bp.data_url,
          meta: `ones ${pct(bp.ones_fraction)} · transition rate ${pct(bp.transition_rate)}`,
        });
      }
    }
    const cards = buildMapCards(bundle);
    mapState.clear();
    for (const card of cards) mapState.set(card.id, card);
    if (!mapState.has(activeMapId)) activeMapId = cards[0]?.id || "ela";
    renderGallery();
    setActiveMap(activeMapId);
    drawHistogram(histogramCanvas, bundle.histogram, { logScale: histogramLogScale });
    renderHistogramStats(bundle.histogram);
    histogramCaption.textContent = bundle.histogram
      ? `${formatNumber(bundle.histogram.total_pixels)} pixels · mean R ${fmtNum(bundle.histogram.mean_r, 1)} G ${fmtNum(bundle.histogram.mean_g, 1)} B ${fmtNum(bundle.histogram.mean_b, 1)} · ${bundle.histogram.caption}`
      : "Histogram unavailable.";
    const dimLabel = width > 0 && height > 0 ? `${width}×${height}` : `${bundle.width || "?"}×${bundle.height || "?"}`;
    const avifNote = bundle._browserDecodedAvif
      ? bundle._downscaled
        ? `, browser-decoded AVIF RGBA capped to ${bundle._decodedWidth}×${bundle._decodedHeight}`
        : ", browser-decoded AVIF RGBA"
      : "";
    statusEl.textContent = `Rendered ${mapState.size} maps (${dimLabel}${avifNote}) locally — zero network requests.`;
    if (!loupe) {
      loupe = new LoupeView({
        bytes,
        mime,
        width,
        height,
        title: "Forensic Pixel Loupe",
        zoom: 4,
      });
      loupeMount.appendChild(loupe.el);
    }
    // Ensure the canonical map count hint is visible to assistive tech and tests.
    root.dataset.mapCount = String(mapState.size);
  }

  async function loadForensicBundle() {
    let primaryError = null;
    try {
      const bundle = ctx.wasm.forensicMapsJson(bytes, elaQuality);
      if (hasRenderedMaps(bundle)) {
        return bundle;
      }
    } catch (err) {
      primaryError = err;
    }

    const canAvifRgbaFallback =
      isAvifBytes(bytes, mime) &&
      ctx.wasm &&
      typeof ctx.wasm.forensicMapsRgbaJson === "function" &&
      typeof ctx.wasm.hasExport === "function" &&
      ctx.wasm.hasExport("prov_wasm_forensic_maps_rgba_json");

    if (canAvifRgbaFallback) {
      statusEl.textContent = "Decoding AVIF pixels locally in browser for Forensic Lab…";
      const decoded = await decodeImageBytesToRgba(bytes, mime || "image/avif", {
        maxEdge: 4096,
        maxPixels: 16_000_000,
      });
      if (destroyed) return null;
      decodedAvifCache = decoded;
      const bundle = ctx.wasm.forensicMapsRgbaJson(
        decoded.rgba,
        decoded.width,
        decoded.height,
        elaQuality,
      );
      if (!hasRenderedMaps(bundle)) {
        throw new Error("Forensic maps could not be generated from browser-decoded AVIF pixels.");
      }
      bundle._browserDecodedAvif = true;
      bundle._decodedWidth = decoded.width;
      bundle._decodedHeight = decoded.height;
      bundle._downscaled = decoded.downscaled;
      return bundle;
    }

    if (primaryError) throw primaryError;
    throw new Error("Forensic maps were not produced for this image.");
  }

  const header = h(
    "div",
    { class: "forensic-lab-head" },
    h(
      "div",
      { class: "forensic-lab-title-group" },
      h("span", { class: "eyebrow" }, icon("microscope"), "Forensic Lab"),
      h("h3", { id: "forensic-lab-title", class: "section-title" }, "Pixel & Frequency Forensics"),
      h(
        "p",
        { class: "section-sub" },
        "ELA, SRM noise, 2D FFT, Sobel, luminance gradient, RGB/YCbCr channels, 8 bit planes (Luma/R/G/B), copy-move overlay, JPEG ghost sweep, arbitrary level sweep, EXIF thumbnail, and a 256-bin linear/log histogram — all computed locally in Blood Wasm.",
      ),
    ),
    h("div", { class: "forensic-lab-meta" }, mapCountEl),
  );

  root.append(
    header,
    statusEl,
    stageSection,
    h(
      "section",
      { class: "forensic-card", "aria-labelledby": "forensic-gallery-heading" },
      h(
        "div",
        { class: "forensic-card-head" },
        h("h4", { id: "forensic-gallery-heading" }, "Forensic Map Gallery"),
        h("span", { class: "small muted" }, "Click any card to overlay it in the split stage above."),
      ),
      galleryGrid,
    ),
    histogramSection,
    loupeMount,
  );

  if (maps) {
    hydrateMaps(maps);
  } else {
    setTimeout(async () => {
      if (destroyed) return;
      try {
        const bundle = await loadForensicBundle();
        if (destroyed || !bundle) return;
        hydrateMaps(bundle);
      } catch (err) {
        if (destroyed) return;
        statusEl.textContent = err && err.message ? err.message : "Forensic maps could not be rendered.";
        statusEl.dataset.tone = "error";
        root.append(
          h(
            "p",
            { class: "forensic-lab-error" },
            icon("alert"),
            "Forensic maps could not be rendered for this file: ",
            err && err.message ? err.message : "unknown error",
          ),
        );
      }
    }, 0);
  }

  // Theme changes invalidate the fixed-color histogram palette; redraw when mounted.
  const themeListener = () => {
    if (maps && !destroyed) {
      drawHistogram(histogramCanvas, maps.histogram, { logScale: histogramLogScale });
    }
  };
  window.addEventListener("app-theme-change", themeListener);

  return {
    destroy() {
      destroyed = true;
      bitPlaneGeneration += 1;
      debouncedEla.cancel();
      debouncedLevel.cancel();
      window.removeEventListener("app-theme-change", themeListener);
      if (loupe) {
        loupe.destroy();
        loupe = null;
      }
      decodedAvifCache = null;
      bitPlaneUrlCache.clear();
      for (const url of objectUrls) URL.revokeObjectURL(url);
      objectUrls.clear();
    },
  };
}
