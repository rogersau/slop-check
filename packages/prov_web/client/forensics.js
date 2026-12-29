import { h, clear, debounce, blobUrlFromBytes, formatNumber, clamp } from "./dom.js";
import { icon } from "./icons.js";
import { LoupeView } from "./loupe.js";

const mapsCache = new WeakMap();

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

function buildMapCards(maps) {
  const cards = [];
  const push = (id, label, dataUrl, meta, note = "", missingText = "") => {
    cards.push({ id, label, dataUrl: dataUrl || "", meta: meta || "", note, missingText });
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
    `std ${fmtNum(maps.noise.global_std)} · block CV ${fmtNum(maps.noise.block_cv)} · variance ratio ${fmtNum(maps.noise.variance_ratio)}`,
    maps.noise.summary,
  );
  push(
    "fft",
    "2D FFT Spectrum",
    maps.fft && maps.fft.data_url,
    `periodic ${fmtNum(maps.fft.periodic_spike_ratio)} · mid/high energy ${fmtNum(maps.fft.mid_high_energy_ratio)} · slope ${fmtNum(maps.fft.high_freq_slope)}`,
    `${maps.fft.periodic_summary} ${maps.fft.rolloff_summary}`,
  );
  push(
    "sobel",
    "Sobel Edges",
    maps.sobel && maps.sobel.data_url,
    `mean ${fmtNum(maps.sobel.mean_magnitude)} · max ${fmtNum(maps.sobel.max_magnitude)} · strong edges ${pct(maps.sobel.strong_edge_fraction)}`,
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
    push(
      `bitplane-${bp.bit}-${bp.channel}`,
      `Bit Plane ${bp.bit} · ${String(bp.channel).toUpperCase()}`,
      bp.data_url,
      `ones ${pct(bp.ones_fraction)} · transition rate ${pct(bp.transition_rate)}`,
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

function drawHistogram(canvas, histogram) {
  if (!canvas || !histogram) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const dark = document.documentElement.dataset.theme === "dark";
  ctx.fillStyle = dark ? "#191b18" : "#ffffff";
  ctx.fillRect(0, 0, w, h);
  const padL = 34;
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
  ctx.stroke();
  ctx.fillStyle = dark ? "#a6aba0" : "#565a52";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText("255", padL + plotW - 18, h - 6);
  ctx.fillText("0", padL, h - 6);
  ctx.fillText("tone", padL + plotW / 2 - 10, h - 6);
  ctx.save();
  ctx.translate(10, padT + plotH / 2 + 24);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("pixel count", 0, 0);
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
  const series = [
    { bins: histogram.bins_r, color: dark ? "#ff8a80" : "#e14d43", width: 1.2, alpha: 0.8 },
    { bins: histogram.bins_g, color: dark ? "#7ce0a3" : "#2f9e5b", width: 1.2, alpha: 0.8 },
    { bins: histogram.bins_b, color: dark ? "#8fb6ff" : "#3b7be6", width: 1.2, alpha: 0.8 },
    { bins: histogram.bins_luma, color: dark ? "#f4f5f0" : "#685644", width: 1.6, alpha: 0.9 },
  ];
  for (const s of series) {
    if (!Array.isArray(s.bins) || s.bins.length === 0) continue;
    ctx.globalAlpha = s.alpha;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    ctx.beginPath();
    const count = Math.min(256, s.bins.length);
    for (let i = 0; i < count; i += 1) {
      const x = padL + (i / 255) * plotW;
      const val = Math.max(0, Number(s.bins[i]) || 0);
      const y = padT + plotH - (val / maxBin) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

export function mountForensics(container, item, ctx) {
  clear(container);
  const bytes = item.bytes;
  const mime = item.mime || (item.report && item.report.image_info && item.report.image_info.mime) || "application/octet-stream";
  const width = (item.report && item.report.image_info && item.report.image_info.width) || 0;
  const height = (item.report && item.report.image_info && item.report.image_info.height) || 0;

  let destroyed = false;
  let loupe = null;
  let maps = mapsCache.get(item) || null;
  let activeMapId = "ela";
  let elaQuality = maps && maps.ela_quality ? maps.ela_quality : 90;
  let levelLow = 33;
  let levelHigh = 67;
  let elaLiveUrl = null;
  let levelLiveUrl = null;
  const mapState = new Map();
  const objectUrls = new Set();

  const root = h("section", { class: "forensic-lab", id: "forensic-lab", "aria-labelledby": "forensic-lab-title" });
  container.appendChild(root);

  const statusEl = h("p", { class: "inline-status", role: "status", "aria-live": "polite" }, "Preparing forensic visual maps…");
  const galleryGrid = h("div", { class: "forensic-map-grid" });
  const mapCountEl = h("span", { class: "small muted" }, "");
  const stageMapImg = h("img", { class: "forensic-stage-img forensic-stage-map", alt: "Active forensic map" });
  const stageOrigImg = h("img", { class: "forensic-stage-img forensic-stage-original", alt: "Original image", src: item.previewUrl || "" });
  const splitValue = h("span", { class: "mono" }, "50%");
  const stageLabel = h("span", { class: "forensic-stage-map-label" }, "ELA");
  const stageWrap = h(
    "div",
    { class: "forensic-stage", id: "forensic-stage" },
    stageOrigImg,
    stageMapImg,
    h("span", { class: "forensic-stage-tag forensic-stage-tag-left" }, "Original"),
    h("span", { class: "forensic-stage-tag forensic-stage-tag-right" }, stageLabel),
  );
  stageWrap.style.setProperty("--split", "50%");

  const splitSlider = h("input", {
    id: "split-curtain",
    type: "range",
    min: "0",
    max: "100",
    step: "1",
    value: "50",
    "aria-label": "Split curtain between original image and active forensic map",
    onInput: (event) => {
      const v = clamp(Number(event.target.value), 0, 100);
      splitValue.textContent = `${v}%`;
      stageWrap.style.setProperty("--split", `${v}%`);
    },
  });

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
  const levelStatus = h("span", { class: "small muted", id: "level-sweep-status" }, "Level sweep preview");
  const levelPreview = h("img", { class: "forensic-live-preview", id: "level-sweep-preview", alt: "Live level sweep preview" });
  const levelControls = h(
    "div",
    { class: "forensic-subcontrol" },
    h("label", { for: "level-low" }, "Level low: ", levelLowValue, "%"),
    h("input", {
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
    }),
    h("label", { for: "level-high" }, "Level high: ", levelHighValue, "%"),
    h("input", {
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
    }),
    levelStatus,
    levelPreview,
  );

  const controls = h(
    "div",
    { class: "forensic-controls" },
    h(
      "div",
      { class: "forensic-control-row" },
      h("label", { for: "split-curtain", class: "control-label" }, "Split curtain", splitValue),
      splitSlider,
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
  const histogramCaption = h("p", { class: "small muted" }, "");
  const histogramSection = h(
    "section",
    { class: "forensic-card", "aria-labelledby": "histogram-heading" },
    h(
      "div",
      { class: "forensic-card-head" },
      h("h4", { id: "histogram-heading" }, "256-Bin Channel Histogram"),
      histogramLegend,
    ),
    histogramCanvas,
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
  let debouncedLevel = debounce(runLevelSweep, 100);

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

  async function runEla() {
    if (destroyed) return;
    try {
      elaStatus.textContent = `Rendering ELA at Q${elaQuality}…`;
      const png = ctx.wasm.elaPng(bytes, elaQuality);
      if (destroyed) return;
      elaLiveUrl = setBlobUrl(elaLiveUrl, png, (url) => {
        const entry = mapState.get("ela");
        if (entry) {
          entry.dataUrl = url;
          entry.meta = `Q${elaQuality} (live) · ${entry.meta.replace(/^Q\d+( \(live\))? · /, "")}`;
        }
        stageMapImg.src = mapState.get(activeMapId)?.dataUrl || "";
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

  async function runLevelSweep() {
    if (destroyed) return;
    const lo = Math.min(levelLow, levelHigh);
    const hi = Math.max(levelLow, levelHigh);
    try {
      levelStatus.textContent = `Rendering level sweep ${lo}–${hi}%…`;
      const png = ctx.wasm.levelSweepPng(bytes, lo, hi);
      if (destroyed) return;
      const mid = (lo + hi) / 2;
      const band = mid < 34 ? "Shadows" : mid < 67 ? "Midtones" : "Highlights";
      levelLiveUrl = setBlobUrl(levelLiveUrl, png, (url) => {
        levelPreview.src = url;
      });
      levelStatus.textContent = `Band: ${band} (${lo}–${hi}%) via prov_wasm_level_sweep_png.`;
    } catch (err) {
      if (!destroyed) levelStatus.textContent = err && err.message ? err.message : "Level sweep failed.";
    }
  }

  function setActiveMap(id) {
    if (!mapState.has(id)) return;
    activeMapId = id;
    const entry = mapState.get(id);
    stageMapImg.src = entry.dataUrl || "";
    stageLabel.textContent = entry.label;
    for (const btn of galleryGrid.querySelectorAll(".forensic-map-card")) {
      btn.setAttribute("aria-pressed", btn.dataset.mapId === id ? "true" : "false");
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
          stageMapImg.src = "";
          stageLabel.textContent = "Original";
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
        ? h("img", { src: entry.dataUrl, alt: "", loading: "lazy", decoding: "async" })
        : h("span", { class: "forensic-map-missing" }, entry.missingText || "Not available for this file.");
      const card = h(
        "button",
        {
          type: "button",
          class: "forensic-map-card",
          dataset: { mapId: entry.id },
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
    if (bundle.ela_quality) {
      elaQuality = clamp(bundle.ela_quality, 45, 98);
      elaSlider.value = String(elaQuality);
      elaValue.textContent = String(elaQuality);
    }
    const cards = buildMapCards(bundle);
    mapState.clear();
    for (const card of cards) mapState.set(card.id, card);
    if (!mapState.has(activeMapId)) activeMapId = cards[0]?.id || "ela";
    renderGallery();
    setActiveMap(activeMapId);
    drawHistogram(histogramCanvas, bundle.histogram);
    histogramCaption.textContent = bundle.histogram
      ? `${formatNumber(bundle.histogram.total_pixels)} pixels · mean R ${fmtNum(bundle.histogram.mean_r, 1)} G ${fmtNum(bundle.histogram.mean_g, 1)} B ${fmtNum(bundle.histogram.mean_b, 1)} · ${bundle.histogram.caption}`
      : "Histogram unavailable.";
    statusEl.textContent = `Rendered ${mapState.size} maps (${width}×${height}) locally — zero network requests.`;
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
    // Ensure the canonical 24 map hint is visible to assistive tech and tests.
    root.dataset.mapCount = String(mapState.size);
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
        "ELA, SRM noise, 2D FFT, Sobel, luminance gradient, RGB/YCbCr channels, 8 bit planes, copy-move overlay, JPEG ghost sweep, level sweep, EXIF thumbnail, and a 256-bin histogram — all computed locally in Blood Wasm.",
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
    setTimeout(() => {
      if (destroyed) return;
      try {
        const bundle = ctx.wasm.forensicMapsJson(bytes, elaQuality);
        if (destroyed) return;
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
    if (maps && !destroyed) drawHistogram(histogramCanvas, maps.histogram);
  };
  window.addEventListener("app-theme-change", themeListener);

  return {
    destroy() {
      destroyed = true;
      debouncedEla.cancel();
      debouncedLevel.cancel();
      window.removeEventListener("app-theme-change", themeListener);
      if (loupe) {
        loupe.destroy();
        loupe = null;
      }
      for (const url of objectUrls) URL.revokeObjectURL(url);
      objectUrls.clear();
    },
  };
}
