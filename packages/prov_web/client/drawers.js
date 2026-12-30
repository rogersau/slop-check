import {
  h,
  clear,
  debounce,
  clamp,
  blobUrlFromBytes,
  downloadBytes,
  formatBytes,
} from "./dom.js";
import { icon } from "./icons.js";
import { triggerVisualScan } from "./visual-model.js";

const activeDialogs = [];

function openDialog(options) {
  const { title, subtitle, drawerName, onClose } = options;
  const dialog = h("dialog", {
    class: "drawer-dialog",
    dataset: { drawer: drawerName || "drawer" },
    "aria-label": title,
  });
  const titleId = `dialog-title-${Math.random().toString(36).slice(2, 8)}`;
  const titleEl = h("h3", { id: titleId, class: "drawer-title" }, title);
  const subtitleEl = subtitle ? h("p", { class: "drawer-subtitle" }, subtitle) : null;
  const closeBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small drawer-close",
      "aria-label": "Close drawer",
      onClick: () => close(),
    },
    icon("x"),
    "Close",
  );
  const body = h("div", { class: "drawer-body" });
  const head = h(
    "div",
    { class: "drawer-head" },
    h("div", { class: "drawer-title-group" }, h("span", { class: "eyebrow" }, "Forensic Tool"), titleEl, subtitleEl),
    closeBtn,
  );
  dialog.append(head, body);
  let cleaned = false;
  function close() {
    if (cleaned) return;
    cleaned = true;
    const idx = activeDialogs.indexOf(close);
    if (idx >= 0) activeDialogs.splice(idx, 1);
    if (dialog.open) dialog.close();
    dialog.remove();
    if (typeof onClose === "function") onClose();
  }
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    close();
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) close();
  });
  activeDialogs.push(close);
  document.body.appendChild(dialog);
  if (typeof dialog.showModal === "function") dialog.showModal();
  else dialog.setAttribute("open", "");
  setTimeout(() => closeBtn.focus(), 0);
  return { dialog, body, head, close, setBody: (...nodes) => { clear(body); body.append(...nodes.filter(Boolean)); } };
}

export function closeActiveDialog() {
  const top = activeDialogs[activeDialogs.length - 1];
  if (top) {
    top();
    return true;
  }
  return false;
}

function loadImageElement(item) {
  return new Promise((resolve, reject) => {
    let ownedUrl = null;
    let src = item.previewUrl;
    if (!src) {
      ownedUrl = blobUrlFromBytes(item.bytes, item.mime || "application/octet-stream");
      src = ownedUrl;
    }
    const img = new Image();
    img.decoding = "async";
    img.onload = () => resolve({ img, cleanup: () => { if (ownedUrl) URL.revokeObjectURL(ownedUrl); } });
    img.onerror = () => {
      if (ownedUrl) URL.revokeObjectURL(ownedUrl);
      reject(new Error("The image could not be decoded for drawing."));
    };
    img.src = src;
  });
}

function fitCanvasSize(width, height) {
  const maxEdge = 720;
  const w = Math.max(2, Number(width) || 2);
  const hgt = Math.max(2, Number(height) || 2);
  if (w >= hgt) {
    const cw = maxEdge;
    const ch = Math.max(2, Math.round((maxEdge * hgt) / w));
    return { cw, ch };
  }
  const ch = maxEdge;
  const cw = Math.max(2, Math.round((maxEdge * w) / hgt));
  return { cw, ch };
}

function makeHandle(label, badgeText, className, onKeyDown) {
  return h(
    "button",
    {
      type: "button",
      class: `drag-handle ${className}`,
      "aria-label": label,
      title: label,
      tabindex: "0",
      onKeyDown,
    },
    h("span", { "aria-hidden": "true" }, badgeText),
  );
}

// ---------------------------------------------------------------------------
// 1. Poster Perspective Rectify Drawer
// ---------------------------------------------------------------------------

const POSTER_PRESETS = {
  outer: {
    tl: [0.03, 0.03],
    tr: [0.97, 0.03],
    br: [0.97, 0.97],
    bl: [0.03, 0.97],
  },
  center: {
    tl: [0.12, 0.12],
    tr: [0.88, 0.12],
    br: [0.88, 0.88],
    bl: [0.12, 0.88],
  },
  full: {
    tl: [0, 0],
    tr: [1, 0],
    br: [1, 1],
    bl: [0, 1],
  },
};

function cloneQuad(q) {
  return {
    tl: [q.tl[0], q.tl[1]],
    tr: [q.tr[0], q.tr[1]],
    br: [q.br[0], q.br[1]],
    bl: [q.bl[0], q.bl[1]],
  };
}

function quadArea(q) {
  const pts = [q.tl, q.tr, q.br, q.bl];
  let sum = 0;
  for (let i = 0; i < 4; i += 1) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % 4];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) / 2;
}

function validQuad(q) {
  if (quadArea(q) < 0.005) return false;
  const pts = [q.tl, q.tr, q.br, q.bl];
  for (let i = 0; i < 4; i += 1) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % 4];
    if (Math.hypot(x2 - x1, y2 - y1) < 0.01) return false;
  }
  return true;
}

export function openPosterDrawer(ctx, item) {
  const bytes = item.bytes;
  const info = (item.report && item.report.image_info) || {};
  const imgW = info.width || 0;
  const imgH = info.height || 0;
  let destroyed = false;
  let quad = cloneQuad(POSTER_PRESETS.full);
  let detectedQuad = null;
  let activePreset = "full";
  let rectifiedBytes = null;
  let previewUrl = null;
  let imageCleanup = null;
  let imgEl = null;
  let canvas = null;
  let stage = null;
  const handles = {};
  const corners = ["tl", "tr", "br", "bl"];

  const detectionStatus = h(
    "p",
    { class: "inline-status", id: "poster-detect-status", role: "status", "aria-live": "polite" },
    "Detecting poster quadrilateral with PosterQuadNet…",
  );
  const previewStatus = h("p", { class: "inline-status", id: "poster-preview-status", role: "status" });
  const previewImg = h("img", { id: "poster-preview", class: "drawer-preview-img", alt: "Rectified poster preview", hidden: true });
  const descreenCheckbox = h("input", { type: "checkbox", id: "poster-descreen", onChange: () => schedulePreview() });
  const scanAiBtn = h(
    "button",
    {
      type: "button",
      class: "button-primary",
      id: "poster-scan-ai-btn",
      disabled: true,
      onClick: () => {
        if (!rectifiedBytes) return;
        const bytesCopy = rectifiedBytes.slice();
        const descreen = Boolean(descreenCheckbox.checked);
        close();
        void triggerVisualScan(ctx, item, "poster", false, {
          rectifiedBytes: bytesCopy,
          descreen,
        });
      },
    },
    icon("shield"),
    "Scan straightened poster with AI",
  );
  const downloadBtn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "poster-download-btn",
      disabled: true,
      onClick: () => {
        if (rectifiedBytes) downloadBytes(rectifiedBytes, "rectified-poster.png", "image/png");
      },
    },
    icon("download"),
    "Download PNG",
  );
  const inspectBtn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "poster-inspect-btn",
      disabled: true,
      onClick: async () => {
        if (!rectifiedBytes) return;
        const bytesCopy = rectifiedBytes.slice();
        close();
        await ctx.addBytes(bytesCopy, "Rectified poster", "rectified", { mime: "image/png" });
      },
    },
    "Open as separate image",
  );

  const dialog = openDialog({
    title: "Poster Perspective Rectify",
    subtitle: "Drag the four corner handles (or focus one and use arrow keys) to flatten a photographed poster.",
    drawerName: "poster-rectify",
    onClose: () => {
      destroyed = true;
      schedulePreview.cancel();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (imageCleanup) imageCleanup();
    },
  });
  const close = dialog.close;

  canvas = h("canvas", { class: "drawer-canvas", id: "poster-canvas", "aria-label": "Poster image with quadrilateral corner overlay" });
  stage = h("div", { class: "drawer-stage", id: "poster-stage" }, canvas);

  for (const corner of corners) {
    const cornerLabel =
      corner === "tl"
        ? "Top-left"
        : corner === "tr"
          ? "Top-right"
          : corner === "br"
            ? "Bottom-right"
            : "Bottom-left";
    const handle = makeHandle(`${cornerLabel} poster corner (arrow keys nudge)`, corner.toUpperCase(), `quad-handle handle-${corner}`, (event) => {
      const step = event.shiftKey ? 0.05 : 0.01;
      let dx = 0;
      let dy = 0;
      if (event.key === "ArrowLeft") dx = -step;
      else if (event.key === "ArrowRight") dx = step;
      else if (event.key === "ArrowUp") dy = -step;
      else if (event.key === "ArrowDown") dy = step;
      else return;
      event.preventDefault();
      const pt = quad[corner];
      setCorner(corner, [clamp(pt[0] + dx, 0, 1), clamp(pt[1] + dy, 0, 1)]);
    });
    handle.dataset.corner = corner;
    handle.addEventListener("pointerdown", (event) => startDrag(event, corner));
    handles[corner] = handle;
    stage.appendChild(handle);
  }

  function pointerToNormalized(event) {
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return [0, 0];
    return [
      clamp((event.clientX - rect.left) / rect.width, 0, 1),
      clamp((event.clientY - rect.top) / rect.height, 0, 1),
    ];
  }

  function startDrag(event, corner) {
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    const target = event.currentTarget;
    try {
      target.setPointerCapture(event.pointerId);
    } catch {
      // Ignore pointer capture failures in synthetic events.
    }
    const move = (ev) => {
      const [nx, ny] = pointerToNormalized(ev);
      setCorner(corner, [nx, ny]);
    };
    const up = () => {
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", up);
      target.removeEventListener("pointercancel", up);
      try {
        target.releasePointerCapture(event.pointerId);
      } catch {
        // Ignore.
      }
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", up);
    target.addEventListener("pointercancel", up);
  }

  function setCorner(corner, pt) {
    const candidate = cloneQuad(quad);
    candidate[corner] = [Math.round(pt[0] * 10000) / 10000, Math.round(pt[1] * 10000) / 10000];
    quad = candidate;
    activePreset = "custom";
    renderOverlay();
    schedulePreview();
  }

  function renderOverlay() {
    if (!imgEl || !canvas) return;
    const ctx2d = canvas.getContext("2d");
    if (!ctx2d) return;
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    ctx2d.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
    const pts = corners.map((c) => [quad[c][0] * canvas.width, quad[c][1] * canvas.height]);
    ctx2d.save();
    ctx2d.fillStyle = "rgba(255, 77, 0, 0.12)";
    ctx2d.strokeStyle = "#ff4d00";
    ctx2d.lineWidth = 3;
    ctx2d.beginPath();
    ctx2d.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < 4; i += 1) ctx2d.lineTo(pts[i][0], pts[i][1]);
    ctx2d.closePath();
    ctx2d.fill();
    ctx2d.stroke();
    ctx2d.restore();
    for (const corner of corners) {
      const handle = handles[corner];
      handle.style.setProperty("left", `${quad[corner][0] * 100}%`);
      handle.style.setProperty("top", `${quad[corner][1] * 100}%`);
    }
  }

  async function runPreview() {
    if (destroyed) return;
    if (!validQuad(quad)) {
      previewStatus.textContent = "Selected quad is too small or crosses over — spread the corner handles around the artwork.";
      previewStatus.dataset.tone = "error";
      scanAiBtn.disabled = true;
      downloadBtn.disabled = true;
      inspectBtn.disabled = true;
      rectifiedBytes = null;
      return;
    }
    previewStatus.textContent = "Rendering rectified PNG…";
    previewStatus.dataset.tone = "neutral";
    try {
      const coords = {
        tl: quad.tl,
        tr: quad.tr,
        br: quad.br,
        bl: quad.bl,
      };
      const png = ctx.wasm.rectifyPosterPng(bytes, coords, descreenCheckbox.checked ? 1 : 0);
      if (destroyed) return;
      rectifiedBytes = png;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = blobUrlFromBytes(png, "image/png");
      previewImg.src = previewUrl;
      previewImg.hidden = false;
      scanAiBtn.disabled = false;
      downloadBtn.disabled = false;
      inspectBtn.disabled = false;
      previewStatus.textContent = `Rectified PNG ready · ${formatBytes(png.length)} · ${descreenCheckbox.checked ? "FFT de-screen enabled" : "no de-screen"}.`;
      previewStatus.dataset.tone = "ok";
    } catch (err) {
      if (destroyed) return;
      rectifiedBytes = null;
      scanAiBtn.disabled = true;
      downloadBtn.disabled = true;
      inspectBtn.disabled = true;
      previewStatus.textContent = err && err.message ? err.message : "Rectification failed for those corners.";
      previewStatus.dataset.tone = "error";
    }
  }

  const schedulePreview = debounce(runPreview, 120);

  function applyPreset(name) {
    if (name === "auto") {
      if (detectedQuad) {
        quad = cloneQuad(detectedQuad);
        activePreset = "auto";
      } else {
        quad = cloneQuad(POSTER_PRESETS.full);
        activePreset = "full";
      }
    } else if (POSTER_PRESETS[name]) {
      quad = cloneQuad(POSTER_PRESETS[name]);
      activePreset = name;
    }
    renderOverlay();
    schedulePreview.flush();
  }

  const presetButtons = ["auto", "outer", "center", "full"].map((name) =>
    h(
      "button",
      {
        type: "button",
        class: "button button-small",
        dataset: { preset: name },
        onClick: () => applyPreset(name),
      },
      name === "auto" ? "Auto-detected" : name === "outer" ? "Outer frame" : name === "center" ? "Center artwork" : "Full frame",
    ),
  );

  dialog.setBody(
    detectionStatus,
    h(
      "div",
      { class: "drawer-toolbar" },
      h("span", { class: "control-label" }, "Presets"),
      h("div", { class: "button-row" }, ...presetButtons),
    ),
    stage,
    h(
      "label",
      { class: "pf-check-row", for: "poster-descreen" },
      descreenCheckbox,
      h("span", {}, h("strong", {}, "De-screen halftone (FFT notch)"), h("small", {}, "Suppresses print halftone moiré before inspection.")),
    ),
    h(
      "div",
      { class: "drawer-preview" },
      h("div", { class: "drawer-preview-head" }, h("strong", {}, "Live rectified preview")),
      previewImg,
      previewStatus,
    ),
    h("div", { class: "drawer-actions" }, scanAiBtn, downloadBtn, inspectBtn),
  );

  loadImageElement(item)
    .then((loaded) => {
      if (destroyed) {
        loaded.cleanup();
        return;
      }
      imgEl = loaded.img;
      imageCleanup = loaded.cleanup;
      const w = imgW || imgEl.naturalWidth || 2;
      const hgt = imgH || imgEl.naturalHeight || 2;
      const { cw, ch } = fitCanvasSize(w, hgt);
      canvas.width = cw;
      canvas.height = ch;
      renderOverlay();
      schedulePreview.flush();
    })
    .catch((err) => {
      detectionStatus.textContent = err && err.message ? err.message : "Image could not be decoded.";
      detectionStatus.dataset.tone = "error";
    });

  // Run PosterQuadNet detection with the lazily loaded verified weights.
  (async () => {
    try {
      const weights = await ctx.wasm.loadPosterWeights();
      if (destroyed) return;
      const result = ctx.wasm.detectPosterQuadJson(bytes, weights);
      if (destroyed) return;
      if (Array.isArray(result.tl) && Array.isArray(result.tr) && Array.isArray(result.br) && Array.isArray(result.bl)) {
        detectedQuad = {
          tl: [clamp(Number(result.tl[0]) || 0, 0, 1), clamp(Number(result.tl[1]) || 0, 0, 1)],
          tr: [clamp(Number(result.tr[0]) || 0, 0, 1), clamp(Number(result.tr[1]) || 0, 0, 1)],
          br: [clamp(Number(result.br[0]) || 0, 0, 1), clamp(Number(result.br[1]) || 0, 0, 1)],
          bl: [clamp(Number(result.bl[0]) || 0, 0, 1), clamp(Number(result.bl[1]) || 0, 0, 1)],
        };
        quad = cloneQuad(detectedQuad);
        activePreset = "auto";
      }
      const methodLabel = result.method === "cnn" ? "PosterQuadNet CNN" : result.method === "hough" ? "Edge/Hough fallback" : "Full-frame fallback";
      const weightsNote = weights.length > 0 ? ` · weights /app/poster-quad-v1.bin loaded (${weights.length} B)` : " · weights unavailable (Hough fallback)";
      detectionStatus.textContent = `${result.detected ? "Poster boundary detected" : "No clean boundary — using fallback"} · ${methodLabel}${weightsNote} · confidence ${Number(result.confidence || 0).toFixed(3)}${result.fallback_reason ? ` · ${result.fallback_reason}` : ""}`;
      detectionStatus.dataset.tone = result.detected ? "ok" : "caution";
      renderOverlay();
      schedulePreview();
    } catch (err) {
      if (destroyed) return;
      detectionStatus.textContent = `Poster auto-detect unavailable (${err && err.message ? err.message : "unknown error"}); drag the corners manually.`;
      detectionStatus.dataset.tone = "caution";
    }
  })();

  return dialog;
}

// ---------------------------------------------------------------------------
// 2. Screenshot Crop Drawer
// ---------------------------------------------------------------------------

const CROP_PRESETS = {
  center: { x: 0.04, y: 0.16, width: 0.92, height: 0.62 },
  full: { x: 0, y: 0, width: 1, height: 1 },
};

const MIN_CROP_SPAN = 0.1;

export function openScreenshotDrawer(ctx, item) {
  const bytes = item.bytes;
  const info = (item.report && item.report.image_info) || {};
  const imgW = info.width || 0;
  const imgH = info.height || 0;
  let destroyed = false;
  let rect = { ...CROP_PRESETS.center };
  let autoRect = null;
  let activePreset = "center";
  let croppedBytes = null;
  let previewUrl = null;
  let imageCleanup = null;
  let imgEl = null;
  let canvas = null;
  let stage = null;
  const edges = ["top", "right", "bottom", "left"];
  const edgeHandles = {};

  const detectionStatus = h(
    "p",
    { class: "inline-status", id: "crop-detect-status", role: "status", "aria-live": "polite" },
    "Detecting screenshot chrome / letterbox bars…",
  );
  const previewStatus = h("p", { class: "inline-status", id: "crop-preview-status", role: "status" });
  const previewImg = h("img", { id: "crop-preview", class: "drawer-preview-img", alt: "Cropped screenshot preview", hidden: true });
  const scanAiBtn = h(
    "button",
    {
      type: "button",
      class: "button-primary",
      id: "crop-scan-ai-btn",
      disabled: true,
      onClick: () => {
        const cropRect = {
          x: rect.x,
          y: rect.y,
          width: rect.width,
          height: rect.height,
        };
        const cropSource = activePreset === "auto" ? "auto-screenshot" : "manual-crop";
        close();
        void triggerVisualScan(ctx, item, "standard", false, {
          cropRect,
          cropSource,
        });
      },
    },
    icon("shield"),
    "Scan cropped image with AI",
  );
  const downloadBtn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "crop-download-btn",
      disabled: true,
      onClick: () => {
        if (croppedBytes) downloadBytes(croppedBytes, "cropped-screenshot.png", "image/png");
      },
    },
    icon("download"),
    "Download PNG",
  );
  const inspectBtn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "crop-inspect-btn",
      disabled: true,
      onClick: async () => {
        if (!croppedBytes) return;
        const copy = croppedBytes.slice();
        close();
        await ctx.addBytes(copy, "Cropped screenshot", "crop", { mime: "image/png" });
      },
    },
    "Open as separate image",
  );

  const dialog = openDialog({
    title: "Screenshot Crop",
    subtitle: "Drag any of the four edge handles (or focus one and use arrow keys) to crop away phone chrome, letterboxing, or feed borders.",
    drawerName: "screenshot-crop",
    onClose: () => {
      destroyed = true;
      schedulePreview.cancel();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (imageCleanup) imageCleanup();
    },
  });
  const close = dialog.close;

  canvas = h("canvas", { class: "drawer-canvas", id: "crop-canvas", "aria-label": "Screenshot image with crop box overlay" });
  stage = h("div", { class: "drawer-stage", id: "crop-stage" }, canvas);

  for (const edge of edges) {
    const label = `${edge[0].toUpperCase()}${edge.slice(1)} crop edge (arrow keys nudge)`;
    const handle = makeHandle(label, edge[0].toUpperCase(), `crop-handle crop-handle-${edge}`, (event) => {
      const step = event.shiftKey ? 0.05 : 0.01;
      let dx = 0;
      let dy = 0;
      if (event.key === "ArrowLeft") dx = -step;
      else if (event.key === "ArrowRight") dx = step;
      else if (event.key === "ArrowUp") dy = -step;
      else if (event.key === "ArrowDown") dy = step;
      else return;
      event.preventDefault();
      if (edge === "left") setEdge("left", rect.x + dx);
      else if (edge === "right") setEdge("right", rect.x + rect.width + dx);
      else if (edge === "top") setEdge("top", rect.y + dy);
      else if (edge === "bottom") setEdge("bottom", rect.y + rect.height + dy);
    });
    handle.dataset.edge = edge;
    handle.addEventListener("pointerdown", (event) => startEdgeDrag(event, edge));
    edgeHandles[edge] = handle;
    stage.appendChild(handle);
  }

  function pointerToNormalized(event) {
    const r = stage.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return [0, 0];
    return [
      clamp((event.clientX - r.left) / r.width, 0, 1),
      clamp((event.clientY - r.top) / r.height, 0, 1),
    ];
  }

  function startEdgeDrag(event, edge) {
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    const target = event.currentTarget;
    try {
      target.setPointerCapture(event.pointerId);
    } catch {
      // Ignore pointer capture failures.
    }
    const move = (ev) => {
      const [nx, ny] = pointerToNormalized(ev);
      if (edge === "left" || edge === "right") setEdge(edge, nx);
      else setEdge(edge, ny);
    };
    const up = () => {
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", up);
      target.removeEventListener("pointercancel", up);
      try {
        target.releasePointerCapture(event.pointerId);
      } catch {
        // Ignore.
      }
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", up);
    target.addEventListener("pointercancel", up);
  }

  function normalizeRect(r) {
    const x1 = clamp(r.x, 0, 1);
    const y1 = clamp(r.y, 0, 1);
    const x2 = clamp(r.x + r.width, 0, 1);
    const y2 = clamp(r.y + r.height, 0, 1);
    const left = Math.min(x1, x2);
    const top = Math.min(y1, y2);
    const width = Math.max(0, x2 - x1);
    const height = Math.max(0, y2 - y1);
    return {
      x: Math.round(x1 * 10000) / 10000,
      y: Math.round(y1 * 10000) / 10000,
      width: Math.round(width * 10000) / 10000,
      height: Math.round(height * 10000) / 10000,
    };
  }

  function setEdge(edge, value) {
    let left = rect.x;
    let top = rect.y;
    let right = rect.x + rect.width;
    let bottom = rect.y + rect.height;
    if (edge === "left") left = clamp(value, 0, right - MIN_CROP_SPAN);
    else if (edge === "right") right = clamp(value, left + MIN_CROP_SPAN, 1);
    else if (edge === "top") top = clamp(value, 0, bottom - MIN_CROP_SPAN);
    else if (edge === "bottom") bottom = clamp(value, top + MIN_CROP_SPAN, 1);
    rect = normalizeRect({ x: left, y: top, width: right - left, height: bottom - top });
    activePreset = "custom";
    renderOverlay();
    schedulePreview();
  }

  function renderOverlay() {
    if (!imgEl || !canvas) return;
    const ctx2d = canvas.getContext("2d");
    if (!ctx2d) return;
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    ctx2d.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
    const x = rect.x * canvas.width;
    const y = rect.y * canvas.height;
    const w = rect.width * canvas.width;
    const hgt = rect.height * canvas.height;
    ctx2d.save();
    ctx2d.fillStyle = "rgba(14, 14, 12, 0.55)";
    ctx2d.fillRect(0, 0, canvas.width, y);
    ctx2d.fillRect(0, y + hgt, canvas.width, canvas.height - (y + hgt));
    ctx2d.fillRect(0, y, x, hgt);
    ctx2d.fillRect(x + w, y, canvas.width - (x + w), hgt);
    ctx2d.strokeStyle = "#1d44ff";
    ctx2d.lineWidth = 3;
    ctx2d.strokeRect(x, y, w, hgt);
    ctx2d.restore();
    const positions = {
      top: [rect.x + rect.width / 2, rect.y],
      right: [rect.x + rect.width, rect.y + rect.height / 2],
      bottom: [rect.x + rect.width / 2, rect.y + rect.height],
      left: [rect.x, rect.y + rect.height / 2],
    };
    for (const edge of edges) {
      const handle = edgeHandles[edge];
      handle.style.setProperty("left", `${positions[edge][0] * 100}%`);
      handle.style.setProperty("top", `${positions[edge][1] * 100}%`);
    }
  }

  function pixelRect() {
    const W = imgW || imgEl?.naturalWidth || 0;
    const H = imgH || imgEl?.naturalHeight || 0;
    if (W < 2 || H < 2) return null;
    let x = Math.round(rect.x * W);
    let y = Math.round(rect.y * H);
    let w = Math.round(rect.width * W);
    let hgt = Math.round(rect.height * H);
    x = clamp(x, 0, W - 2);
    y = clamp(y, 0, H - 2);
    w = clamp(w, 2, W - x);
    hgt = clamp(hgt, 2, H - y);
    return { x, y, w, h: hgt };
  }

  async function runPreview() {
    if (destroyed) return;
    const px = pixelRect();
    if (!px) return;
    previewStatus.textContent = "Rendering cropped PNG…";
    previewStatus.dataset.tone = "neutral";
    try {
      const png = ctx.wasm.cropRectPng(bytes, px.x, px.y, px.w, px.h);
      if (destroyed) return;
      croppedBytes = png;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = blobUrlFromBytes(png, "image/png");
      previewImg.src = previewUrl;
      previewImg.hidden = false;
      scanAiBtn.disabled = false;
      downloadBtn.disabled = false;
      inspectBtn.disabled = false;
      previewStatus.textContent = `Cropped PNG ready · ${px.w}×${px.h} px at (${px.x}, ${px.y}) · ${formatBytes(png.length)}.`;
      previewStatus.dataset.tone = "ok";
    } catch (err) {
      if (destroyed) return;
      croppedBytes = null;
      scanAiBtn.disabled = true;
      downloadBtn.disabled = true;
      inspectBtn.disabled = true;
      previewStatus.textContent = err && err.message ? err.message : "Crop failed for this rectangle.";
      previewStatus.dataset.tone = "error";
    }
  }

  const schedulePreview = debounce(runPreview, 120);

  function applyPreset(name) {
    if (name === "auto" && autoRect) {
      rect = normalizeRect({ ...autoRect });
      activePreset = "auto";
    } else if (CROP_PRESETS[name]) {
      rect = normalizeRect({ ...CROP_PRESETS[name] });
      activePreset = name;
    }
    renderOverlay();
    schedulePreview.flush();
  }

  const presetButtons = ["auto", "center", "full"].map((name) =>
    h(
      "button",
      {
        type: "button",
        class: "button button-small",
        dataset: { preset: name },
        onClick: () => applyPreset(name),
      },
      name === "auto" ? "Auto-detected" : name === "center" ? "Center box" : "Full frame",
    ),
  );

  dialog.setBody(
    detectionStatus,
    h(
      "div",
      { class: "drawer-toolbar" },
      h("span", { class: "control-label" }, "Presets"),
      h("div", { class: "button-row" }, ...presetButtons),
    ),
    stage,
    h(
      "div",
      { class: "drawer-preview" },
      h("div", { class: "drawer-preview-head" }, h("strong", {}, "Live cropped preview")),
      previewImg,
      previewStatus,
    ),
    h("div", { class: "drawer-actions" }, scanAiBtn, downloadBtn, inspectBtn),
  );

  loadImageElement(item)
    .then((loaded) => {
      if (destroyed) {
        loaded.cleanup();
        return;
      }
      imgEl = loaded.img;
      imageCleanup = loaded.cleanup;
      const w = imgW || imgEl.naturalWidth || 2;
      const hgt = imgH || imgEl.naturalHeight || 2;
      const { cw, ch } = fitCanvasSize(w, hgt);
      canvas.width = cw;
      canvas.height = ch;
      renderOverlay();
      schedulePreview.flush();
    })
    .catch((err) => {
      detectionStatus.textContent = err && err.message ? err.message : "Image could not be decoded.";
      detectionStatus.dataset.tone = "error";
    });

  try {
    const result = ctx.wasm.detectScreenshotCropJson(bytes);
    if (result && result.detected && result.crop_rect) {
      autoRect = {
        x: Number(result.crop_rect.x) || 0,
        y: Number(result.crop_rect.y) || 0,
        width: Number(result.crop_rect.width) || 1,
        height: Number(result.crop_rect.height) || 1,
      };
      rect = normalizeRect({ ...autoRect });
      activePreset = "auto";
      detectionStatus.textContent = `Screenshot chrome detected (${result.kind || "crop"}) · confidence ${Number(result.confidence || 0).toFixed(2)} · removes ${(Number(result.removed_area_fraction || 0) * 100).toFixed(1)}% area. ${result.summary || ""}`;
      detectionStatus.dataset.tone = "ok";
    } else {
      detectionStatus.textContent = result ? `No screenshot chrome detected — using center crop preset. ${result.summary || result.reason || ""}` : "Detection unavailable — using center crop preset.";
      detectionStatus.dataset.tone = "caution";
    }
    renderOverlay();
    schedulePreview();
  } catch (err) {
    detectionStatus.textContent = `Screenshot auto-detect unavailable (${err && err.message ? err.message : "unknown error"}); drag the edges manually.`;
    detectionStatus.dataset.tone = "caution";
    renderOverlay();
    schedulePreview();
  }

  return dialog;
}

// ---------------------------------------------------------------------------
// 3. Keyboard Shortcuts / Help Dialog
// ---------------------------------------------------------------------------

const SHORTCUTS = [
  ["O", "Open image picker"],
  ["S", "Scrub tab (Privacy & clean copy)"],
  ["T", "Toggle Light / Dark theme"],
  ["C", "Compare view"],
  ["[", "Previous image in session queue"],
  ["]", "Next image in session queue"],
  ["?", "Show or hide this shortcuts guide"],
  ["Esc", "Close the active dialog or drawer"],
];

export function openShortcutsDialog() {
  const existing = activeDialogs.find((c) => {
    const dialogs = Array.from(document.querySelectorAll("dialog[data-drawer='shortcuts']"));
    return dialogs.length > 0 && c === activeDialogs[activeDialogs.length - 1];
  });
  if (existing) {
    existing();
    return false;
  }
  const closeBtn = h(
    "button",
    { type: "button", class: "button button-small", id: "shortcuts-close-btn", onClick: () => close() },
    "Close",
  );
  const dialog = h(
    "dialog",
    { class: "modal-dialog", dataset: { drawer: "shortcuts" }, "aria-labelledby": "shortcuts-title" },
    h(
      "div",
      { class: "drawer-head" },
      h(
        "div",
        { class: "drawer-title-group" },
        h("span", { class: "eyebrow" }, "Help"),
        h("h3", { id: "shortcuts-title", class: "drawer-title" }, "Keyboard Shortcuts"),
        h("p", { class: "drawer-subtitle" }, "Shortcuts are paused while typing in inputs, textareas, or selects."),
      ),
      closeBtn,
    ),
    h(
      "div",
      { class: "drawer-body" },
      h(
        "ul",
        { class: "shortcut-list" },
        SHORTCUTS.map(([key, label]) =>
          h("li", { class: "shortcut-row" }, h("kbd", {}, key), h("span", {}, label)),
        ),
      ),
      h(
        "section",
        { class: "info-dialog-section" },
        h("h4", {}, "Honest provenance notes"),
        h(
          "ul",
          { class: "small info-list" },
          h("li", {}, "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."),
          h("li", {}, "A valid C2PA signature only proves the record matches the bytes; it does not establish trusted identity unless the signer is in the local trust snapshot."),
          h("li", {}, "Pixel forensics and metadata clues are editable indicators, not fabricated AI confidence percentages."),
        ),
      ),
    ),
  );
  let cleaned = false;
  function close() {
    if (cleaned) return;
    cleaned = true;
    const idx = activeDialogs.indexOf(close);
    if (idx >= 0) activeDialogs.splice(idx, 1);
    if (dialog.open) dialog.close();
    dialog.remove();
  }
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    close();
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) close();
  });
  activeDialogs.push(close);
  document.body.appendChild(dialog);
  if (typeof dialog.showModal === "function") dialog.showModal();
  else dialog.setAttribute("open", "");
  setTimeout(() => closeBtn.focus(), 0);
  return true;
}
