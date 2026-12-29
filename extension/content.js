(() => {
  const ext = globalThis.browser ?? globalThis.chrome;
  const DEFAULT_APP_URL = "https://slop-check-blood.azurewebsites.net/app";
  const APP_URL_STORAGE_KEY = "slopCheckAppUrl";
  const NEGATIVE_CAVEAT =
    "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";
  const HOVER_STORAGE_KEY = "hoverBadgeEnabled";
  const MIN_HOVER_SIZE = 180;
  const MAX_BYTES = 10 * 1024 * 1024;
  const HOST_ID = "slop-check-ext-host";
  const SVG_NS = "http://www.w3.org/2000/svg";

  let hoverEnabled = false;
  let appUrl = DEFAULT_APP_URL;
  let shadowRoot = null;
  let pillEl = null;
  let popoverEl = null;
  let toastEl = null;
  let hoveredImg = null;
  let activePopoverImg = null;
  let hidePillTimer = null;
  let activeInspectSeq = 0;

  function sanitizeAppUrl(value) {
    try {
      const parsed = new URL(String(value));
      if (parsed.protocol === "https:") return parsed.href;
    } catch {
      // Fall back to the documented default app URL.
    }
    return DEFAULT_APP_URL;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "";
    if (bytes < 1024) return `${Math.round(bytes)} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function createSunIcon(size = 16) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 32 32");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", "sc-sun-icon");

    const circle = document.createElementNS(SVG_NS, "circle");
    circle.setAttribute("cx", "16");
    circle.setAttribute("cy", "16");
    circle.setAttribute("r", "9.5");
    circle.setAttribute("fill", "#ffcf3e");
    circle.setAttribute("stroke", "#322419");
    circle.setAttribute("stroke-width", "2");
    svg.appendChild(circle);

    const rays = document.createElementNS(SVG_NS, "path");
    rays.setAttribute(
      "d",
      "M16 1.5v2.2M16 28.3v2.2M1.5 16h2.2M28.3 16h2.2M5.7 5.7l1.6 1.6M24.7 24.7l1.6 1.6M26.3 5.7l-1.6 1.6M7.3 24.7l-1.6 1.6",
    );
    rays.setAttribute("stroke", "#322419");
    rays.setAttribute("stroke-width", "2");
    rays.setAttribute("stroke-linecap", "round");
    svg.appendChild(rays);

    const face = document.createElementNS(SVG_NS, "path");
    face.setAttribute("d", "M13 14v1m6-1v1m-6 3q3 3.6 6 0");
    face.setAttribute("fill", "none");
    face.setAttribute("stroke", "#322419");
    face.setAttribute("stroke-width", "1.9");
    face.setAttribute("stroke-linecap", "round");
    svg.appendChild(face);

    return svg;
  }

  function ensureShadowRoot() {
    if (shadowRoot) return shadowRoot;
    let host = document.getElementById(HOST_ID);
    if (!host) {
      host = document.createElement("div");
      host.id = HOST_ID;
      host.setAttribute("data-slop-check-ext", "true");
      (document.documentElement || document.body).appendChild(host);
    }
    shadowRoot = host.shadowRoot || host.attachShadow({ mode: "open" });

    if (!shadowRoot.querySelector("link[data-sc-style]")) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.setAttribute("data-sc-style", "true");
      if (ext?.runtime?.getURL) {
        link.href = ext.runtime.getURL("content.css");
      }
      shadowRoot.appendChild(link);
    }

    const layer = document.createElement("div");
    layer.className = "sc-layer";
    shadowRoot.appendChild(layer);
    return shadowRoot;
  }

  function getLayer() {
    const root = ensureShadowRoot();
    return root.querySelector(".sc-layer");
  }

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function toneBadgeLabel(result) {
    const kind = result?.verdict?.kind || "";
    if (kind === "ai-clues" || kind === "ai-related" || kind === "ai-provenance") {
      return "AI clues";
    }
    if (result?.ai?.signal) return "AI clues";
    if (result?.c2pa?.present) return "Content Credentials";
    if (kind === "unsupported" || result?.error?.detectedFormat) return "Unsupported";
    if (!result?.ok) return "Check notice";
    return "Local check";
  }

  function renderResultBody(container, result, onClose) {
    clearChildren(container);
    const tone = result?.verdict?.tone || "neutral";

    const bar = document.createElement("div");
    bar.className = `sc-bar sc-tone-${tone}`;
    container.appendChild(bar);

    const header = document.createElement("div");
    header.className = "sc-header";

    const brand = document.createElement("div");
    brand.className = "sc-brand";
    brand.appendChild(createSunIcon(18));
    const titleSpan = document.createElement("span");
    titleSpan.className = "sc-brand-name";
    titleSpan.textContent = "Slop Check";
    brand.appendChild(titleSpan);
    const modeTag = document.createElement("span");
    modeTag.className = "sc-mode-tag";
    modeTag.textContent = "Local Blood Wasm check";
    brand.appendChild(modeTag);
    header.appendChild(brand);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "sc-close-btn";
    closeBtn.setAttribute("aria-label", "Dismiss Slop Check result");
    closeBtn.textContent = "\u00d7";
    closeBtn.addEventListener("click", onClose);
    header.appendChild(closeBtn);
    container.appendChild(header);

    const verdictBox = document.createElement("div");
    verdictBox.className = `sc-verdict sc-tone-${tone}`;

    const pill = document.createElement("span");
    pill.className = `sc-verdict-pill sc-tone-${tone}`;
    pill.textContent = toneBadgeLabel(result);
    verdictBox.appendChild(pill);

    const headline = document.createElement("h2");
    headline.className = "sc-headline";
    headline.textContent = result?.verdict?.headline || "Quick check complete";
    verdictBox.appendChild(headline);

    const summary = document.createElement("p");
    summary.className = "sc-summary";
    summary.textContent = result?.verdict?.summary || "";
    verdictBox.appendChild(summary);
    container.appendChild(verdictBox);

    const metaParts = [];
    if (result?.format) metaParts.push(String(result.format).toUpperCase());
    if (Number.isInteger(result?.width) && Number.isInteger(result?.height)) {
      metaParts.push(`${result.width} \u00d7 ${result.height}`);
    }
    if (Number.isFinite(result?.bytes) && result.bytes > 0) {
      metaParts.push(formatBytes(result.bytes));
    }
    if (result?.sourceLabel) metaParts.push(result.sourceLabel);

    if (metaParts.length > 0) {
      const metaLine = document.createElement("div");
      metaLine.className = "sc-meta-line";
      metaLine.textContent = metaParts.join(" \u00b7 ");
      container.appendChild(metaLine);
    }

    if (typeof result?.sha256 === "string" && result.sha256.length > 0) {
      const shaLine = document.createElement("div");
      shaLine.className = "sc-sha-line";
      shaLine.textContent = `SHA-256 ${result.sha256}`;
      container.appendChild(shaLine);
    }

    if (Array.isArray(result?.clues) && result.clues.length > 0) {
      const list = document.createElement("ul");
      list.className = "sc-clue-list";
      for (const clue of result.clues.slice(0, 8)) {
        const item = document.createElement("li");
        item.className = `sc-clue sc-clue-${clue.tone || "neutral"}`;

        const label = document.createElement("div");
        label.className = "sc-clue-label";
        label.textContent = clue.label || "";
        item.appendChild(label);

        if (clue.detail) {
          const detail = document.createElement("div");
          detail.className = "sc-clue-detail";
          detail.textContent = clue.detail;
          item.appendChild(detail);
        }
        list.appendChild(item);
      }
      container.appendChild(list);
    }

    const caveat = document.createElement("p");
    caveat.className = "sc-caveat";
    caveat.textContent = result?.caveat || NEGATIVE_CAVEAT;
    container.appendChild(caveat);

    const actions = document.createElement("div");
    actions.className = "sc-actions";

    const labLink = document.createElement("a");
    labLink.className = "sc-lab-link";
    labLink.href = appUrl;
    labLink.target = "_blank";
    labLink.rel = "noopener noreferrer";
    labLink.textContent = "Open in Slop Check \u2197";
    actions.appendChild(labLink);

    container.appendChild(actions);
  }

  function renderLoadingBody(container, onClose) {
    clearChildren(container);
    const bar = document.createElement("div");
    bar.className = "sc-bar sc-tone-neutral";
    container.appendChild(bar);

    const header = document.createElement("div");
    header.className = "sc-header";

    const brand = document.createElement("div");
    brand.className = "sc-brand";
    brand.appendChild(createSunIcon(18));
    const titleSpan = document.createElement("span");
    titleSpan.className = "sc-brand-name";
    titleSpan.textContent = "Slop Check";
    brand.appendChild(titleSpan);
    header.appendChild(brand);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "sc-close-btn";
    closeBtn.setAttribute("aria-label", "Cancel");
    closeBtn.textContent = "\u00d7";
    closeBtn.addEventListener("click", onClose);
    header.appendChild(closeBtn);
    container.appendChild(header);

    const status = document.createElement("p");
    status.className = "sc-loading";
    status.textContent = "Inspecting image bytes locally in Blood Wasm\u2026";
    container.appendChild(status);
  }

  // -------------------------------------------------------------------------
  // Right-click inline toast card
  // -------------------------------------------------------------------------

  function dismissToast() {
    if (toastEl) {
      toastEl.remove();
      toastEl = null;
    }
  }

  function ensureToast() {
    if (!toastEl) {
      toastEl = document.createElement("aside");
      toastEl.className = "sc-card sc-toast";
      toastEl.setAttribute("role", "status");
      toastEl.setAttribute("aria-live", "polite");
      getLayer().appendChild(toastEl);
    }
    return toastEl;
  }

  function showToastLoading() {
    const card = ensureToast();
    renderLoadingBody(card, dismissToast);
  }

  function showToastResult(result) {
    const card = ensureToast();
    renderResultBody(card, result, dismissToast);
  }

  // -------------------------------------------------------------------------
  // Opt-in Hover Check Badge + isolated editorial popover
  // -------------------------------------------------------------------------

  function dismissPopover() {
    if (popoverEl) {
      popoverEl.remove();
      popoverEl = null;
    }
    activePopoverImg = null;
  }

  function hidePill() {
    if (pillEl) {
      pillEl.hidden = true;
    }
    hoveredImg = null;
  }

  function scheduleHidePill() {
    clearTimeout(hidePillTimer);
    hidePillTimer = setTimeout(() => {
      if (!pillEl || !pillEl.matches(":hover")) {
        hidePill();
      }
    }, 220);
  }

  function positionPillForImage(img) {
    if (!pillEl || !img) return;
    const rect = img.getBoundingClientRect();
    if (
      rect.width < MIN_HOVER_SIZE ||
      rect.height < MIN_HOVER_SIZE ||
      rect.bottom < 0 ||
      rect.top > window.innerHeight ||
      rect.right < 0 ||
      rect.left > window.innerWidth
    ) {
      hidePill();
      return;
    }
    const pillWidth = 114;
    const left = Math.max(
      8,
      Math.min(window.innerWidth - pillWidth - 8, rect.right - pillWidth - 10),
    );
    const top = Math.max(8, Math.min(window.innerHeight - 40, rect.top + 10));
    pillEl.style.left = `${Math.round(left)}px`;
    pillEl.style.top = `${Math.round(top)}px`;
    pillEl.hidden = false;
  }

  function positionPopoverForImage(img) {
    if (!popoverEl || !img) return;
    const rect = img.getBoundingClientRect();
    const popWidth = Math.min(350, window.innerWidth - 16);
    const estHeight = Math.min(popoverEl.offsetHeight || 320, window.innerHeight - 24);
    let left = rect.right + 12;
    if (left + popWidth > window.innerWidth - 8) {
      left = rect.left - popWidth - 12;
    }
    if (left < 8) {
      left = Math.max(8, Math.min(window.innerWidth - popWidth - 8, rect.right - popWidth));
    }
    let top = rect.top;
    if (top + estHeight > window.innerHeight - 8) {
      top = Math.max(8, window.innerHeight - estHeight - 8);
    }
    if (top < 8) top = 8;

    popoverEl.style.left = `${Math.round(left)}px`;
    popoverEl.style.top = `${Math.round(top)}px`;
  }

  function ensurePill() {
    if (pillEl) return pillEl;
    pillEl = document.createElement("button");
    pillEl.type = "button";
    pillEl.className = "sc-pill";
    pillEl.hidden = true;
    pillEl.setAttribute("aria-label", "Inspect this image locally with Slop Check");

    pillEl.appendChild(createSunIcon(14));
    const txt = document.createElement("span");
    txt.textContent = "Slop Check";
    pillEl.appendChild(txt);

    pillEl.addEventListener("pointerenter", () => {
      clearTimeout(hidePillTimer);
    });
    pillEl.addEventListener("pointerleave", () => {
      scheduleHidePill();
    });
    pillEl.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      const targetImg = hoveredImg;
      if (!targetImg) return;
      const srcUrl = targetImg.currentSrc || targetImg.src || "";
      if (!srcUrl) return;
      void runHoverInspect(targetImg, srcUrl);
    });

    getLayer().appendChild(pillEl);
    return pillEl;
  }

  async function runHoverInspect(img, srcUrl) {
    activeInspectSeq += 1;
    const seq = activeInspectSeq;
    activePopoverImg = img;

    if (!popoverEl) {
      popoverEl = document.createElement("section");
      popoverEl.className = "sc-card sc-popover";
      popoverEl.setAttribute("role", "dialog");
      popoverEl.setAttribute("aria-label", "Slop Check image inspection");
      getLayer().appendChild(popoverEl);
    }

    renderLoadingBody(popoverEl, dismissPopover);
    positionPopoverForImage(img);

    try {
      const response = await ext.runtime.sendMessage({
        type: "SLOP_CHECK_INSPECT_URL",
        srcUrl,
      });
      if (seq !== activeInspectSeq || !popoverEl) return;
      if (response?.result) {
        renderResultBody(popoverEl, response.result, dismissPopover);
        positionPopoverForImage(img);
      } else {
        renderResultBody(
          popoverEl,
          {
            ok: false,
            verdict: {
              kind: "error",
              tone: "caution",
              headline: "Could not finish quick check",
              summary: "Save the image and drop it into the Slop Check popup instead.",
            },
            clues: [],
            caveat: NEGATIVE_CAVEAT,
          },
          dismissPopover,
        );
        positionPopoverForImage(img);
      }
    } catch {
      if (seq !== activeInspectSeq || !popoverEl) return;
      renderResultBody(
        popoverEl,
        {
          ok: false,
          verdict: {
            kind: "error",
            tone: "caution",
            headline: "Extension background worker unavailable",
            summary: "Reload the page or drop the image into the Slop Check popup instead.",
          },
          clues: [],
          caveat: NEGATIVE_CAVEAT,
        },
        dismissPopover,
      );
      positionPopoverForImage(img);
    }
  }

  function handlePointerOver(event) {
    if (!hoverEnabled) return;
    const target = event.target;
    if (!(target instanceof HTMLImageElement)) return;
    const src = target.currentSrc || target.src;
    if (!src) return;
    const rect = target.getBoundingClientRect();
    if (rect.width < MIN_HOVER_SIZE || rect.height < MIN_HOVER_SIZE) return;

    clearTimeout(hidePillTimer);
    hoveredImg = target;
    ensurePill();
    positionPillForImage(target);

    target.addEventListener("pointerleave", scheduleHidePill, { once: true, passive: true });
  }

  function handleViewportMove() {
    if (hoveredImg && pillEl && !pillEl.hidden) {
      positionPillForImage(hoveredImg);
    }
    if (activePopoverImg && popoverEl) {
      positionPopoverForImage(activePopoverImg);
    }
  }

  function handleDocumentKeyDown(event) {
    if (event.key === "Escape") {
      dismissPopover();
      dismissToast();
    }
  }

  function handleDocumentPointerDown(event) {
    if (!popoverEl) return;
    const path = typeof event.composedPath === "function" ? event.composedPath() : [];
    if (path.includes(popoverEl) || (pillEl && path.includes(pillEl))) return;
    dismissPopover();
  }

  function setHoverEnabled(nextValue) {
    const next = Boolean(nextValue);
    if (next === hoverEnabled) return;
    hoverEnabled = next;
    if (hoverEnabled) {
      document.addEventListener("pointerover", handlePointerOver, { passive: true });
      window.addEventListener("scroll", handleViewportMove, { passive: true, capture: true });
      window.addEventListener("resize", handleViewportMove, { passive: true });
    } else {
      document.removeEventListener("pointerover", handlePointerOver);
      window.removeEventListener("scroll", handleViewportMove, { capture: true });
      window.removeEventListener("resize", handleViewportMove);
      hidePill();
      dismissPopover();
    }
  }

  document.addEventListener("keydown", handleDocumentKeyDown, { passive: true });
  document.addEventListener("pointerdown", handleDocumentPointerDown, { passive: true });

  // -------------------------------------------------------------------------
  // Same-origin raw-byte fetch helper (never uses canvas re-encoding!)
  // -------------------------------------------------------------------------

  function bytesToBase64(bytes) {
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.byteLength; i += chunkSize) {
      const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength));
      let part = "";
      for (let j = 0; j < slice.length; j += 1) {
        part += String.fromCharCode(slice[j]);
      }
      binary += part;
    }
    return btoa(binary);
  }

  async function fetchSameOriginBytes(srcUrl) {
    if (typeof srcUrl !== "string" || srcUrl.length === 0) {
      return { ok: false, reason: "invalid" };
    }
    const isBlob = srcUrl.startsWith("blob:");
    if (!isBlob) {
      let parsed;
      try {
        parsed = new URL(srcUrl, window.location.href);
      } catch {
        return { ok: false, reason: "invalid" };
      }
      if (parsed.origin !== window.location.origin) {
        return { ok: false, reason: "cross_origin" };
      }
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15_000);
    try {
      const response = await fetch(srcUrl, {
        method: "GET",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) return { ok: false, reason: "http_error" };
      const declaredLen = Number(response.headers.get("content-length"));
      if (Number.isFinite(declaredLen) && declaredLen > MAX_BYTES) {
        return { ok: false, reason: "too_large" };
      }
      if (!response.body) {
        const buf = await response.arrayBuffer();
        if (buf.byteLength > MAX_BYTES) return { ok: false, reason: "too_large" };
        return { ok: true, base64: bytesToBase64(new Uint8Array(buf)) };
      }
      const reader = response.body.getReader();
      const chunks = [];
      let total = 0;
      try {
        while (true) {
          const next = await reader.read();
          if (next.done) break;
          if (total + next.value.byteLength > MAX_BYTES) {
            try {
              await reader.cancel();
            } catch {
              // Ignore cancel errors.
            }
            return { ok: false, reason: "too_large" };
          }
          chunks.push(next.value);
          total += next.value.byteLength;
        }
      } finally {
        reader.releaseLock();
      }
      const merged = new Uint8Array(total);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return { ok: true, base64: bytesToBase64(merged) };
    } catch {
      return { ok: false, reason: "fetch_failed" };
    } finally {
      clearTimeout(timer);
    }
  }

  // -------------------------------------------------------------------------
  // Storage preference bootstrap & message listener
  // -------------------------------------------------------------------------

  if (ext?.storage?.local?.get) {
    void (async () => {
      try {
        const items = await ext.storage.local.get({
          [HOVER_STORAGE_KEY]: false,
          [APP_URL_STORAGE_KEY]: DEFAULT_APP_URL,
        });
        setHoverEnabled(Boolean(items?.[HOVER_STORAGE_KEY]));
        appUrl = sanitizeAppUrl(items?.[APP_URL_STORAGE_KEY] ?? DEFAULT_APP_URL);
      } catch {
        // Ignore storage access errors on restricted pages.
      }
    })();
  }

  if (ext?.storage?.onChanged) {
    ext.storage.onChanged.addListener((changes, areaName) => {
      if (areaName === "local" && HOVER_STORAGE_KEY in changes) {
        setHoverEnabled(Boolean(changes[HOVER_STORAGE_KEY]?.newValue));
      }
      if (areaName === "local" && APP_URL_STORAGE_KEY in changes) {
        appUrl = sanitizeAppUrl(changes[APP_URL_STORAGE_KEY]?.newValue ?? DEFAULT_APP_URL);
      }
    });
  }

  if (ext?.runtime?.onMessage) {
    ext.runtime.onMessage.addListener((message, _sender, sendResponse) => {
      if (!message || typeof message !== "object") return undefined;

      if (message.type === "SLOP_CHECK_SHOW_LOADING") {
        showToastLoading();
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "SLOP_CHECK_SHOW_RESULT") {
        showToastResult(message.result);
        sendResponse({ ok: true });
        return false;
      }

      if (message.type === "SLOP_CHECK_FETCH_SAME_ORIGIN") {
        void fetchSameOriginBytes(message.srcUrl).then((res) => {
          sendResponse(res);
        });
        return true;
      }

      return undefined;
    });
  }
})();
