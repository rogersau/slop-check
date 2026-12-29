import { h, clear, clamp } from "./dom.js";
import { icon } from "./icons.js";

function clampByte(v) {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

export function rgbToHex(r, g, b) {
  const hex = (n) => clampByte(n).toString(16).padStart(2, "0").toUpperCase();
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

export function rgbToYCbCr(r, g, b) {
  const y = clampByte(0.299 * r + 0.587 * g + 0.114 * b);
  const cb = clampByte(128 - 0.168736 * r - 0.331264 * g + 0.5 * b);
  const cr = clampByte(128 + 0.5 * r - 0.418688 * g - 0.081312 * b);
  return { y, cb, cr };
}

async function decodeBitmap(bytes, mime) {
  const copy = bytes instanceof Uint8Array ? bytes.slice() : new Uint8Array(bytes);
  const blob = new Blob([copy], { type: mime || "application/octet-stream" });
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(blob);
    } catch {
      // Fall through to HTMLImageElement decoding.
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Image could not be decoded for the loupe."));
      img.src = url;
    });
    return { source: img, naturalWidth: img.naturalWidth, naturalHeight: img.naturalHeight, revokeUrl: url, close: () => {} };
  } catch (err) {
    URL.revokeObjectURL(url);
    throw err;
  }
}

export class LoupeView {
  constructor(options = {}) {
    this.bytes = options.bytes;
    this.mime = options.mime || "application/octet-stream";
    this.width = options.width || 0;
    this.height = options.height || 0;
    this.zoom = options.zoom || 4;
    this.locked = false;
    this.x = Math.floor(this.width / 2);
    this.y = Math.floor(this.height / 2);
    this.showSource = options.showSource !== false;
    this.compact = Boolean(options.compact);
    this.onPointChange = typeof options.onPointChange === "function" ? options.onPointChange : null;
    this.onReadout = typeof options.onReadout === "function" ? options.onReadout : null;
    this._destroyed = false;
    this._bitmap = null;
    this._decoded = null;
    this._pixelCanvas = document.createElement("canvas");
    this._pixelCanvas.width = 1;
    this._pixelCanvas.height = 1;
    this._pixelCtx = this._pixelCanvas.getContext("2d", { willReadFrequently: true });
    this._sourceLayout = null;
    this._drag = null;

    this.readoutX = h("code", {}, "—");
    this.readoutY = h("code", {}, "—");
    this.readoutRgb = h("code", {}, "—");
    this.readoutHex = h("code", {}, "—");
    this.readoutYcbcr = h("code", {}, "—");
    this.swatch = h("span", { class: "forensic-loupe-swatch", "aria-hidden": "true" });
    this.lockButton = h(
      "button",
      {
        type: "button",
        class: "forensic-loupe-btn",
        "aria-pressed": "false",
        title: "Lock the sampled pixel (click canvas also locks)",
        onClick: () => this.toggleLock(),
      },
      icon("lock"),
      h("span", {}, "Lock"),
    );
    this.zoomButtons = [];
    this.zoomGroup = h("div", { class: "forensic-loupe-zoom", role: "group", "aria-label": "Loupe zoom" });
    for (const z of [2, 4, 8, 16]) {
      const btn = h(
        "button",
        {
          type: "button",
          class: "forensic-loupe-btn",
          "aria-pressed": z === this.zoom ? "true" : "false",
          dataset: { zoom: String(z) },
          onClick: () => this.setZoom(z),
        },
        `${z}×`,
      );
      this.zoomButtons.push({ z, btn });
      this.zoomGroup.appendChild(btn);
    }

    this.sourceCanvas = null;
    this.sourceWrap = null;
    this.zoomCanvas = h("canvas", {
      class: "forensic-loupe-canvas",
      width: 320,
      height: 320,
      tabindex: "0",
      "aria-label": options.zoomLabel || "Forensic pixel loupe canvas. Use arrow keys to nudge one pixel.",
    });
    this.zoomCanvas.addEventListener("keydown", (event) => this._onKeyDown(event));
    this.zoomCanvas.addEventListener("pointerdown", (event) => this._onZoomPointerDown(event));
    this.zoomCanvas.addEventListener("pointermove", (event) => this._onZoomPointerMove(event));
    this.zoomCanvas.addEventListener("pointerup", (event) => this._onZoomPointerUp(event));
    this.zoomCanvas.addEventListener("pointercancel", (event) => this._onZoomPointerUp(event));
    this.zoomCanvas.addEventListener("wheel", (event) => this._onWheel(event), { passive: false });

    const panes = [];
    if (this.showSource) {
      this.sourceCanvas = h("canvas", {
        class: "forensic-loupe-source-canvas",
        width: 480,
        height: 320,
        "aria-label": "Source image preview. Hover to sample a pixel and click to lock.",
      });
      this.sourceCanvas.addEventListener("pointermove", (event) => this._onSourcePointer(event, false));
      this.sourceCanvas.addEventListener("pointerdown", (event) => this._onSourcePointer(event, true));
      this.sourceWrap = h(
        "figure",
        { class: "forensic-loupe-pane forensic-loupe-source-pane" },
        this.sourceCanvas,
        h("figcaption", { class: "forensic-loupe-pane-label" }, "Click or hover to sample"),
      );
      panes.push(this.sourceWrap);
    }
    panes.push(
      h(
        "figure",
        { class: "forensic-loupe-pane" },
        this.zoomCanvas,
        h("figcaption", { class: "forensic-loupe-pane-label" }, `${options.paneLabel || "Zoom"} · nearest-neighbor`),
      ),
    );

    const readout = h(
      "div",
      { class: "forensic-loupe-readout", "aria-live": "polite" },
      h("span", { class: "forensic-loupe-chip" }, h("span", { class: "forensic-loupe-chip-key" }, "X"), this.readoutX),
      h("span", { class: "forensic-loupe-chip" }, h("span", { class: "forensic-loupe-chip-key" }, "Y"), this.readoutY),
      h(
        "span",
        { class: "forensic-loupe-chip" },
        this.swatch,
        h("span", { class: "forensic-loupe-chip-key" }, "RGB"),
        this.readoutRgb,
      ),
      h("span", { class: "forensic-loupe-chip" }, h("span", { class: "forensic-loupe-chip-key" }, "HEX"), this.readoutHex),
      h(
        "span",
        { class: "forensic-loupe-chip" },
        h("span", { class: "forensic-loupe-chip-key" }, "YCbCr"),
        this.readoutYcbcr,
      ),
    );

    const header = h(
      "div",
      { class: "forensic-loupe-head" },
      h(
        "div",
        { class: "forensic-loupe-title-wrap" },
        h("strong", { class: "forensic-loupe-title" }, options.title || "Forensic Pixel Loupe"),
        h(
          "span",
          { class: "forensic-loupe-subtitle" },
          "2×–16× · hover to sample · click to lock · arrows nudge 1 px",
        ),
      ),
      h("div", { class: "forensic-loupe-actions" }, this.zoomGroup, this.lockButton),
    );

    this.el = h(
      "section",
      { class: "forensic-loupe", "aria-label": options.title || "Forensic pixel loupe" },
      header,
      h("div", { class: `forensic-loupe-viewport${this.showSource ? " forensic-loupe-dual" : ""}` }, ...panes),
      readout,
      h(
        "p",
        { class: "forensic-loupe-hint" },
        h("strong", {}, "Exact pixel readout: "),
        "hover or drag over the zoom pane, click to lock, or use arrow keys for 1 px nudges (Shift = 10 px).",
      ),
    );

    this._load();
  }

  async _load() {
    try {
      this._decoded = await decodeBitmap(this.bytes, this.mime);
      if (this._destroyed) {
        this._cleanupDecoded();
        return;
      }
      this._bitmap = this._decoded.source || this._decoded;
      if (!this.width) this.width = this._decoded.naturalWidth || this.width;
      if (!this.height) this.height = this._decoded.naturalHeight || this.height;
      this.x = clamp(this.x, 0, Math.max(0, this.width - 1));
      this.y = clamp(this.y, 0, Math.max(0, this.height - 1));
      this._renderAll();
    } catch (err) {
      this.el.append(
        h("p", { class: "inline-status", dataset: { tone: "error" } }, err && err.message ? err.message : "Loupe could not decode the image."),
      );
    }
  }

  _cleanupDecoded() {
    const dec = this._decoded;
    this._decoded = null;
    this._bitmap = null;
    if (!dec) return;
    if (typeof dec.close === "function") dec.close();
    if (dec.revokeUrl) URL.revokeObjectURL(dec.revokeUrl);
  }

  setZoom(z) {
    const next = [2, 4, 8, 16].includes(z) ? z : 4;
    this.zoom = next;
    for (const { z: val, btn } of this.zoomButtons) {
      btn.setAttribute("aria-pressed", val === next ? "true" : "false");
    }
    this._drawZoom();
  }

  toggleLock(force = null) {
    this.locked = force === null ? !this.locked : Boolean(force);
    this.lockButton.setAttribute("aria-pressed", this.locked ? "true" : "false");
    this.lockButton.lastChild.textContent = this.locked ? "Locked" : "Lock";
    this._updateReadout();
  }

  setPixel(x, y, options = {}) {
    if (!this._bitmap && this._decoded) return;
    const nx = clamp(Math.round(x), 0, Math.max(0, this.width - 1));
    const ny = clamp(Math.round(y), 0, Math.max(0, this.height - 1));
    this.x = nx;
    this.y = ny;
    this._drawAll();
    if (!options.silent && this.onPointChange) {
      this.onPointChange({ x: this.x, y: this.y, nx: this.width > 1 ? this.x / (this.width - 1) : 0, ny: this.height > 1 ? this.y / (this.height - 1) : 0 });
    }
    return { x: this.x, y: this.y };
  }

  setNormalizedPoint(nx, ny, options = {}) {
    const px = Math.round(clamp(nx, 0, 1) * Math.max(0, this.width - 1));
    const py = Math.round(clamp(ny, 0, 1) * Math.max(0, this.height - 1));
    this.setPixel(px, py, { silent: true });
    if (!options.silent && this.onPointChange) {
      this.onPointChange({ x: this.x, y: this.y, nx: this.width > 1 ? this.x / (this.width - 1) : 0, ny: this.height > 1 ? this.y / (this.height - 1) : 0 });
    }
  }

  getNormalizedPoint() {
    return {
      nx: this.width > 1 ? this.x / (this.width - 1) : 0,
      ny: this.height > 1 ? this.y / (this.height - 1) : 0,
    };
  }

  readPixel(x, y) {
    if (!this._bitmap || !this._pixelCtx) return null;
    try {
      this._pixelCtx.clearRect(0, 0, 1, 1);
      this._pixelCtx.drawImage(this._bitmap, x, y, 1, 1, 0, 0, 1, 1);
      const data = this._pixelCtx.getImageData(0, 0, 1, 1).data;
      return { r: data[0], g: data[1], b: data[2], a: data[3] };
    } catch {
      return null;
    }
  }

  _updateReadout() {
    this.readoutX.textContent = String(this.x);
    this.readoutY.textContent = String(this.y);
    const px = this.readPixel(this.x, this.y);
    if (!px) {
      this.readoutRgb.textContent = "—";
      this.readoutHex.textContent = "—";
      this.readoutYcbcr.textContent = "—";
      return;
    }
    const ycc = rgbToYCbCr(px.r, px.g, px.b);
    this.readoutRgb.textContent = `${px.r}, ${px.g}, ${px.b}`;
    this.readoutHex.textContent = rgbToHex(px.r, px.g, px.b);
    this.readoutYcbcr.textContent = `${ycc.y}, ${ycc.cb}, ${ycc.cr}`;
    this.swatch.style.setProperty("background-color", rgbToHex(px.r, px.g, px.b));
    this.el.dataset.loupeX = String(this.x);
    this.el.dataset.loupeY = String(this.y);
    this.el.dataset.loupeRgb = `${px.r},${px.g},${px.b}`;
    this.el.dataset.loupeHex = rgbToHex(px.r, px.g, px.b);
    this.el.dataset.loupeYcbcr = `${ycc.y},${ycc.cb},${ycc.cr}`;
    if (this.onReadout) {
      this.onReadout({ x: this.x, y: this.y, ...px, hex: rgbToHex(px.r, px.g, px.b), ycc });
    }
  }

  _renderAll() {
    this._drawSource();
    this._drawZoom();
    this._updateReadout();
  }

  _drawAll() {
    this._drawSource();
    this._drawZoom();
    this._updateReadout();
  }

  _drawSource() {
    if (!this.sourceCanvas || !this._bitmap) return;
    const canvas = this.sourceCanvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#14110f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const w = this.width || 1;
    const hgt = this.height || 1;
    const scale = Math.min(canvas.width / w, canvas.height / hgt);
    const dw = w * scale;
    const dh = hgt * scale;
    const dx = (canvas.width - dw) / 2;
    const dy = (canvas.height - dh) / 2;
    this._sourceLayout = { dx, dy, dw, dh };
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this._bitmap, dx, dy, dw, dh);
    const px = dx + ((this.x + 0.5) / w) * dw;
    const py = dy + ((this.y + 0.5) / hgt) * dh;
    ctx.strokeStyle = "#ff4d00";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, canvas.height);
    ctx.moveTo(0, py);
    ctx.lineTo(canvas.width, py);
    ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1;
    ctx.strokeRect(px - 4, py - 4, 8, 8);
  }

  _drawZoom() {
    if (!this._bitmap) return;
    const canvas = this.zoomCanvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#14110f";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    const zoom = this.zoom;
    const sw = Math.max(1, Math.floor(canvas.width / zoom));
    const sh = Math.max(1, Math.floor(canvas.height / zoom));
    const sx0 = this.x - Math.floor(sw / 2);
    const sy0 = this.y - Math.floor(sh / 2);
    const cl = Math.max(0, sx0);
    const ct = Math.max(0, sy0);
    const cr = Math.min(this.width || 1, sx0 + sw);
    const cb = Math.min(this.height || 1, sy0 + sh);
    if (cr > cl && cb > ct) {
      ctx.drawImage(
        this._bitmap,
        cl,
        ct,
        cr - cl,
        cb - ct,
        (cl - sx0) * zoom,
        (ct - sy0) * zoom,
        (cr - cl) * zoom,
        (cb - ct) * zoom,
      );
    }
    // Crosshair through the sampled pixel center.
    const cx = (this.x - sx0) * zoom + zoom / 2;
    const cy = (this.y - sy0) * zoom + zoom / 2;
    ctx.strokeStyle = this.locked ? "#ff4d00" : "#ffcf3e";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, canvas.height);
    ctx.moveTo(0, cy);
    ctx.lineTo(canvas.width, cy);
    ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.strokeRect((this.x - sx0) * zoom, (this.y - sy0) * zoom, zoom, zoom);
  }

  _sourcePixelFromEvent(event) {
    if (!this._sourceLayout) return null;
    const rect = this.sourceCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ex = ((event.clientX - rect.left) / rect.width) * this.sourceCanvas.width;
    const ey = ((event.clientY - rect.top) / rect.height) * this.sourceCanvas.height;
    const { dx, dy, dw, dh } = this._sourceLayout;
    if (ex < dx || ey < dy || ex > dx + dw || ey > dy + dh) return null;
    const nx = (ex - dx) / dw;
    const ny = (ey - dy) / dh;
    return {
      x: Math.round(nx * Math.max(0, this.width - 1)),
      y: Math.round(ny * Math.max(0, this.height - 1)),
    };
  }

  _onSourcePointer(event, isDown) {
    if (isDown) event.preventDefault();
    if (this.locked && !isDown) return;
    const pt = this._sourcePixelFromEvent(event);
    if (!pt) return;
    this.setPixel(pt.x, pt.y);
    if (isDown) this.toggleLock(true);
  }

  _zoomPixelFromEvent(event) {
    const canvas = this.zoomCanvas;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ex = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const ey = ((event.clientY - rect.top) / rect.height) * canvas.height;
    const zoom = this.zoom;
    const sw = Math.max(1, Math.floor(canvas.width / zoom));
    const sh = Math.max(1, Math.floor(canvas.height / zoom));
    const sx0 = this.x - Math.floor(sw / 2);
    const sy0 = this.y - Math.floor(sh / 2);
    return {
      x: clamp(sx0 + Math.floor(ex / zoom), 0, Math.max(0, this.width - 1)),
      y: clamp(sy0 + Math.floor(ey / zoom), 0, Math.max(0, this.height - 1)),
    };
  }

  _onZoomPointerDown(event) {
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    this.zoomCanvas.focus();
    try {
      this.zoomCanvas.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture may be unavailable in synthetic events.
    }
    this._drag = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      startX: this.x,
      startY: this.y,
      moved: false,
    };
    if (!this.locked) {
      const pt = this._zoomPixelFromEvent(event);
      if (pt) this.setPixel(pt.x, pt.y);
      else this._updateReadout();
    }
  }

  _onZoomPointerMove(event) {
    if (this._drag) {
      const dx = event.clientX - this._drag.startClientX;
      const dy = event.clientY - this._drag.startClientY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) this._drag.moved = true;
      if (this._drag.moved) {
        const rect = this.zoomCanvas.getBoundingClientRect();
        const scaleX = rect.width > 0 ? this.zoomCanvas.width / rect.width : 1;
        const scaleY = rect.height > 0 ? this.zoomCanvas.height / rect.height : 1;
        const deltaPxX = (dx * scaleX) / this.zoom;
        const deltaPxY = (dy * scaleY) / this.zoom;
        this.setPixel(this._drag.startX - deltaPxX, this._drag.startY - deltaPxY);
      }
      return;
    }
    if (this.locked) return;
    const pt = this._zoomPixelFromEvent(event);
    if (pt) this.setPixel(pt.x, pt.y);
  }

  _onZoomPointerUp(event) {
    if (!this._drag || (event.pointerId !== undefined && this._drag.pointerId !== event.pointerId)) return;
    try {
      this.zoomCanvas.releasePointerCapture(event.pointerId);
    } catch {
      // Ignore.
    }
    const wasClick = !this._drag.moved;
    this._drag = null;
    if (wasClick) this.toggleLock(true);
  }

  _onWheel(event) {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    const order = [2, 4, 8, 16];
    const idx = order.indexOf(this.zoom);
    const next = event.deltaY < 0 ? order[Math.min(order.length - 1, idx + 1)] : order[Math.max(0, idx - 1)];
    this.setZoom(next);
  }

  _onKeyDown(event) {
    const step = event.shiftKey ? 10 : 1;
    let dx = 0;
    let dy = 0;
    if (event.key === "ArrowLeft") dx = -step;
    else if (event.key === "ArrowRight") dx = step;
    else if (event.key === "ArrowUp") dy = -step;
    else if (event.key === "ArrowDown") dy = step;
    else return;
    event.preventDefault();
    this.setPixel(this.x + dx, this.y + dy);
  }

  destroy() {
    this._destroyed = true;
    this._cleanupDecoded();
  }
}

export function createLoupe(options) {
  return new LoupeView(options);
}
