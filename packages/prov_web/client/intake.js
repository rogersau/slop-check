import { h, clear, setStatus } from "./dom.js";
import { icon } from "./icons.js";

const MAX_BYTES = 10 * 1024 * 1024;
const MAX_URL_LENGTH = 2048;
const URL_TIMEOUT_MS = 15_000;
const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";

const SAMPLES = [
  {
    name: "signed-photo.jpg",
    shortLabel: "Signed photo",
    hint: "Has a C2PA digital record",
    alt: "Signed photo sample thumbnail",
  },
  {
    name: "ai-metadata.webp",
    shortLabel: "AI tags in file",
    hint: "Stable Diffusion metadata",
    alt: "AI metadata WebP sample thumbnail",
  },
  {
    name: "unmarked-ai.webp",
    shortLabel: "Unmarked AI",
    hint: "No labels at all",
    alt: "Unmarked AI WebP sample thumbnail",
  },
  {
    name: "unmarked-photo.png",
    shortLabel: "Unmarked photo",
    hint: "A real photo, no record",
    alt: "Unmarked photo PNG sample thumbnail",
  },
];

function isEditableTarget(target) {
  if (!(target instanceof Element)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

async function readResponseCapped(response, maxBytes) {
  const lengthHeader = response.headers.get("content-length");
  if (lengthHeader && /^\d+$/.test(lengthHeader) && Number(lengthHeader) > maxBytes) {
    if (response.body) await response.body.cancel().catch(() => undefined);
    throw Object.assign(new Error("That image is too big (over 10 MiB), so the download was stopped."), {
      code: "too_large",
    });
  }
  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    if (buf.byteLength > maxBytes) {
      throw Object.assign(new Error("That image is too big (over 10 MiB)."), { code: "too_large" });
    }
    return buf;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => undefined);
        throw Object.assign(new Error("That image is too big (over 10 MiB), so the download was stopped."), {
          code: "too_large",
        });
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

export function createIntake(ctx) {
  const input = h("input", {
    id: "image-file",
    class: "visually-hidden",
    type: "file",
    accept: "image/jpeg,image/png,image/webp,image/avif",
    multiple: true,
    onChange: (event) => {
      const files = Array.from(event.target.files || []);
      event.target.value = "";
      if (files.length > 0) ctx.ingestFiles(files, "file");
    },
  });

  const chooseButton = h(
    "button",
    {
      type: "button",
      class: "button-primary pf-pick-btn",
      id: "choose-image-btn",
      onClick: () => input.click(),
    },
    icon("image"),
    "Choose image",
  );

  const zone = h(
    "div",
    {
      class: "pf-upload-zone dropzone",
      id: "dropzone",
      role: "region",
      "aria-label": "Image upload and drop zone",
      tabindex: "0",
      onKeyDown: (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          input.click();
        }
      },
    },
    input,
    h(
      "div",
      { class: "pf-cta-row" },
      chooseButton,
      h(
        "span",
        { class: "pf-paste-hint" },
        "or drop an image here · ",
        h("kbd", {}, "Ctrl"),
        " + ",
        h("kbd", {}, "V"),
        " to paste",
      ),
    ),
    h(
      "p",
      { class: "field-help clipboard-warning" },
      "Pasting can strip metadata. Drop the original file for full checks.",
    ),
  );

  const urlInput = h("input", {
    id: "url-input",
    type: "url",
    inputmode: "url",
    autocomplete: "off",
    placeholder: "https://example.com/photo.jpg",
    "aria-label": "Direct image URL",
  });
  const urlStatus = h("p", { class: "inline-status", id: "url-status", role: "status", "aria-live": "polite" });
  const guidanceBox = h("div", { class: "url-guidance", id: "url-guidance", hidden: true });
  const urlButton = h(
    "button",
    { type: "submit", class: "button", id: "url-check-btn" },
    "Fetch & check",
  );
  const urlForm = h(
    "form",
    {
      class: "url-field",
      id: "url-form",
      onSubmit: (event) => {
        event.preventDefault();
        void handleUrlSubmit(urlInput.value);
      },
    },
    h("label", { for: "url-input", class: "field-label" }, "Direct image link (optional)"),
    h("div", { class: "url-row" }, urlInput, urlButton),
    h(
      "p",
      { class: "field-help" },
      "Validated offline first; tried directly in your browser (CORS, 15 s timeout, 10 MiB cap), then fetched via this site's SSRF-hardened same-origin /api/fetch-url proxy only if CORS blocks it. Only exact original image bytes are accepted.",
    ),
    urlStatus,
    guidanceBox,
  );

  function showGuidance(guidance) {
    clear(guidanceBox);
    if (!guidance) {
      guidanceBox.hidden = true;
      return;
    }
    guidanceBox.hidden = false;
    guidanceBox.append(
      h("strong", {}, `${guidance.platform_name || "Social platform"} link`),
      h("p", {}, guidance.message || guidance.tip || "Download the image and drop the file here instead."),
      guidance.tip ? h("p", { class: "small muted" }, `Tip: ${guidance.tip}`) : null,
    );
  }

  async function handleUrlSubmit(rawValue) {
    const raw = String(rawValue || "").trim();
    clear(urlStatus);
    showGuidance(null);
    urlStatus.dataset.tone = "neutral";
    if (!raw) {
      setStatus(urlStatus, "Paste a link to an image first.", "error");
      return;
    }
    if (raw.length > MAX_URL_LENGTH) {
      setStatus(urlStatus, "That link is too long.", "error");
      return;
    }
    if (!ctx.wasm) {
      setStatus(urlStatus, "The local Wasm core is still loading. Try again in a moment.", "error");
      return;
    }
    let check;
    try {
      check = ctx.wasm.validateUrlJson(raw);
    } catch (err) {
      setStatus(urlStatus, err && err.message ? err.message : "That link could not be validated.", "error");
      return;
    }
    if (!check || !check.ok) {
      setStatus(urlStatus, check && check.error_message ? check.error_message : "That link cannot be fetched.", "error");
      if (check && check.social_guidance) showGuidance(check.social_guidance);
      return;
    }
    if (check.social_guidance) {
      setStatus(urlStatus, check.social_guidance.message, "caution");
      showGuidance(check.social_guidance);
      return;
    }
    if (check.normalized_url && check.normalized_url !== raw) urlInput.value = check.normalized_url;

    const targetUrl = check.normalized_url || raw;
    const host = check.host || "link";
    urlButton.disabled = true;
    setStatus(urlStatus, "Fetching image directly in your browser…", "neutral");
    let directBytes = null;
    let directError = null;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), URL_TIMEOUT_MS);
    try {
      const response = await fetch(targetUrl, {
        mode: "cors",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        cache: "no-store",
        redirect: "error",
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(
          "This site does not allow us to read the original image. Download it and drop the file here instead.",
        );
      }
      const bytes = await readResponseCapped(response, MAX_BYTES);
      if (bytes.length === 0) throw new Error("That download was empty.");
      directBytes = bytes;
    } catch (err) {
      directError = err;
    } finally {
      clearTimeout(timer);
    }

    if (directBytes) {
      try {
        setStatus(urlStatus, `Downloaded ${directBytes.length.toLocaleString("en-US")} bytes from ${host} locally.`, "ok");
        await ctx.addBytes(directBytes, "Downloaded image", "url");
      } finally {
        urlButton.disabled = false;
      }
      return;
    }

    if (directError && directError.code === "too_large") {
      setStatus(urlStatus, directError.message || "That image is too big (over 10 MiB).", "error");
      urlButton.disabled = false;
      return;
    }

    // Browser CORS / redirect / network failure: fall back to the same-origin
    // SSRF-hardened server fetch, which returns only exact untouched image bytes.
    setStatus(urlStatus, "Browser CORS blocked direct reading — fetching via same-origin /api/fetch-url…", "neutral");
    const serverController = new AbortController();
    const serverTimer = setTimeout(() => serverController.abort(), URL_TIMEOUT_MS + 5_000);
    try {
      const res = await fetch("/api/fetch-url", {
        method: "POST",
        mode: "same-origin",
        credentials: "same-origin",
        cache: "no-store",
        headers: { "Content-Type": "application/json", Accept: "image/*, application/json" },
        body: JSON.stringify({ url: targetUrl }),
        signal: serverController.signal,
      });
      const ctype = (res.headers.get("content-type") || "").toLowerCase();
      if (res.ok && ctype.startsWith("image/")) {
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (bytes.length === 0) throw new Error("That download was empty.");
        const finalHost = res.headers.get("x-fetched-final-url-host") || host;
        setStatus(
          urlStatus,
          `Fetched ${bytes.length.toLocaleString("en-US")} exact image bytes from ${finalHost} via same-origin proxy.`,
          "ok",
        );
        await ctx.addBytes(bytes, "Downloaded image", "url");
        return;
      }
      let payload = null;
      try {
        payload = await res.json();
      } catch {
        payload = null;
      }
      const message =
        (payload && payload.error) ||
        `That link could not be fetched as an image (HTTP ${res.status}). Download the file and drop it here instead.`;
      if (payload && payload.guidance) {
        showGuidance(payload.guidance);
      }
      setStatus(urlStatus, message, "error");
    } catch (err) {
      if (err && err.name === "AbortError") {
        setStatus(
          urlStatus,
          "That download took too long. Download the file and drop it here instead.",
          "error",
        );
      } else {
        setStatus(
          urlStatus,
          err && err.message ? err.message : "The image could not be fetched from that link.",
          "error",
        );
      }
    } finally {
      clearTimeout(serverTimer);
      urlButton.disabled = false;
    }
  }

  const sampleGrid = h("ul", { class: "sample-grid", role: "list" });
  for (const sample of SAMPLES) {
    const button = h(
      "button",
      {
        type: "button",
        class: "sample-card",
        dataset: { sample: sample.name },
        "aria-label": `${sample.shortLabel} sample: ${sample.hint}`,
        onClick: () => {
          void ctx.loadSample(sample.name, sample.shortLabel);
        },
      },
      h(
        "span",
        { class: "sample-thumb-wrap", "aria-hidden": "true" },
        h("img", {
          src: `/sample-asset?name=${encodeURIComponent(sample.name)}`,
          alt: "",
          class: "sample-thumb",
          loading: "lazy",
          decoding: "async",
        }),
      ),
      h(
        "span",
        { class: "sample-card-body" },
        h("span", { class: "sample-card-title" }, sample.shortLabel),
        h("span", { class: "sample-card-hint" }, sample.hint),
      ),
    );
    sampleGrid.appendChild(h("li", {}, button));
  }

  const card = h(
    "section",
    { class: "intake-card pf-label-blank", "aria-labelledby": "hero-title" },
    h("h1", { id: "hero-title", class: "pf-lbl-h" }, "Provenance Facts"),
    h(
      "div",
      { class: "pf-lbl-serving" },
      h("b", {}, "Serving size"),
      " 1 still image (JPEG, PNG, WebP, AVIF · max 10 MiB, 40 MP) · local only",
    ),
    h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
    h(
      "div",
      { class: "pf-blank-q" },
      h("strong", {}, "Was AI involved?"),
      h(
        "span",
        {},
        "Choose a photo, screenshot, or artwork and inspect it privately on this device — exact received bytes, instant answers, no upload.",
      ),
    ),
    h("div", { class: "pf-rule-m", "aria-hidden": "true" }),
    zone,
    urlForm,
    h("div", { class: "pf-rule-m", "aria-hidden": "true" }),
    h(
      "ul",
      { class: "pf-blank-rows", "aria-hidden": "true" },
      ["Digital signature (C2PA)", "File tags & software clues", "Pixel & frequency forensics", "Location & privacy tags"].map(
        (label) =>
          h(
            "li",
            { class: "pf-row" },
            h("span", { class: "pf-row-name" }, label),
            h("span", { class: "pf-blank-line" }),
          ),
      ),
    ),
    h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
  );

  const sampleSection = h(
    "section",
    { class: "sample-picker", "aria-labelledby": "sample-picker-heading" },
    h(
      "div",
      { class: "sample-header" },
      h("h2", { id: "sample-picker-heading", class: "sample-strip-label" }, "No image handy? Try a real specimen"),
      h("p", { class: "sample-picker-disclosure" }, "Four bundled public samples checked locally in your browser."),
    ),
    sampleGrid,
  );

  const promises = h(
    "ul",
    { class: "pf-promises", "aria-label": "Privacy and honesty guarantees" },
    h("li", { class: "pf-promise" }, h("b", {}, "Private"), "Exact bytes stay on your device. Zero uploads to our server, zero third-party requests for local checks."),
    h("li", { class: "pf-promise" }, h("b", {}, "Honest"), "No fabricated AI percentages. Every line distinguishes verified Proof from editable Clues."),
    h("li", { class: "pf-promise" }, h("b", {}, "Careful"), NEGATIVE_CAVEAT),
  );

  const el = h(
    "section",
    { class: "intake-landing", "aria-label": "Image intake" },
    h("div", { class: "pf-drop-grid" }, card, sampleSection),
    promises,
  );

  // Global drag-and-drop with page-wide overlay feedback.
  let dragDepth = 0;
  const clearDrag = () => {
    dragDepth = 0;
    document.body.classList.remove("image-drop-active");
    zone.classList.remove("drop-zone-active");
  };
  const hasFiles = (event) => {
    const types = event.dataTransfer && event.dataTransfer.types;
    return Boolean(types && Array.from(types).includes("Files"));
  };
  document.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    dragDepth += 1;
    document.body.classList.add("image-drop-active");
    zone.classList.add("drop-zone-active");
  });
  document.addEventListener("dragover", (event) => {
    if (!hasFiles(event) && isEditableTarget(event.target)) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  });
  document.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0 || event.relatedTarget === null) clearDrag();
  });
  document.addEventListener("drop", (event) => {
    const fileDrop = hasFiles(event);
    if (!fileDrop && isEditableTarget(event.target)) return;
    clearDrag();
    if (!fileDrop) return;
    event.preventDefault();
    const files = Array.from((event.dataTransfer && event.dataTransfer.files) || []);
    if (files.length === 0) {
      setStatus(urlStatus, "No image found in that drop.", "error");
      return;
    }
    ctx.ingestFiles(files, "file");
  });
  window.addEventListener("blur", clearDrag);
  document.addEventListener("dragend", clearDrag);

  // Ctrl+V image and URL paste.
  document.addEventListener("paste", (event) => {
    const data = event.clipboardData;
    if (!data) return;
    const files = [];
    if (data.items) {
      for (const item of Array.from(data.items)) {
        if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
          const f = item.getAsFile();
          if (f) files.push(f);
        }
      }
    }
    if (files.length > 0) {
      event.preventDefault();
      ctx.onPasteNotice("Pasted image accepted. Pasting can strip metadata; drop the original file for full checks.");
      ctx.ingestFiles(files, "paste");
      return;
    }
    const text = (data.getData("text/plain") || "").trim();
    if (!text || isEditableTarget(event.target)) return;
    if (/^https?:\/\//i.test(text)) {
      event.preventDefault();
      urlInput.value = text;
      urlInput.focus();
      ctx.onPasteNotice("Link pasted into the URL box. Click Check URL to validate it locally.");
    }
  });

  return {
    el,
    input,
    chooseButton,
    urlInput,
    urlForm,
    openPicker() {
      input.click();
    },
    focusDrop() {
      zone.focus();
    },
  };
}
