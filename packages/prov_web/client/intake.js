import { h, clear, setStatus } from "./dom.js";
import { icon } from "./icons.js";

const MAX_BYTES = 10 * 1024 * 1024;
const MAX_URL_LENGTH = 2048;
const URL_TIMEOUT_MS = 15_000;

const SAMPLES = [
  {
    name: "signed-photo.jpg",
    shortLabel: "Signed photo",
    hint: "Has a digital record",
    alt: "Real photograph with signed Content Credentials and edit history",
  },
  {
    name: "ai-metadata.webp",
    shortLabel: "AI tags in file",
    hint: "Stable Diffusion art",
    alt: "Stable Diffusion artwork with unsigned AI tool metadata",
  },
  {
    name: "unmarked-ai.webp",
    shortLabel: "Unmarked AI",
    hint: "No labels at all",
    alt: "Photorealistic AI image with no embedded credentials or AI metadata",
  },
  {
    name: "unmarked-photo.png",
    shortLabel: "Unmarked photo",
    hint: "A real cat, no record",
    alt: "Real photograph with no Content Credentials or AI metadata",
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

export async function fetchImageFromUrl(ctx, rawValue, onStatus, onGuidance) {
  const raw = String(rawValue || "").trim();
  if (onGuidance) onGuidance(null);
  if (!raw) {
    if (onStatus) onStatus("Paste a link to an image first.", "error");
    return false;
  }
  if (raw.length > MAX_URL_LENGTH) {
    if (onStatus) onStatus("That link is too long.", "error");
    return false;
  }
  if (!ctx.wasm) {
    if (onStatus) onStatus("The local engine is still loading. Try again in a moment.", "error");
    return false;
  }
  let check;
  try {
    check = ctx.wasm.validateUrlJson(raw);
  } catch (err) {
    if (onStatus) onStatus(err && err.message ? err.message : "That link could not be validated.", "error");
    return false;
  }
  if (!check || !check.ok) {
    if (onStatus) onStatus(check && check.error_message ? check.error_message : "That link cannot be fetched.", "error");
    if (check && check.social_guidance && onGuidance) onGuidance(check.social_guidance);
    return false;
  }
  if (check.social_guidance) {
    if (onStatus) onStatus(check.social_guidance.message, "caution");
    if (onGuidance) onGuidance(check.social_guidance);
    return false;
  }

  const targetUrl = check.normalized_url || raw;
  const host = check.host || "link";
  if (onStatus) onStatus("Fetching image directly in your browser…", "neutral");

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
        "This site does not allow us to read the original image directly.",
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
    if (onStatus) onStatus(`Loaded ${host} directly. Running checks…`, "ok");
    await ctx.addBytes(directBytes, `Direct link: ${host}`, "url");
    if (onStatus) onStatus("", "neutral");
    return true;
  }

  if (directError && directError.code === "too_large") {
    if (onStatus) onStatus(directError.message, "error");
    return false;
  }

  // Fallback to SSRF-hardened same-origin /api/fetch-url proxy when browser CORS blocks direct fetch.
  if (onStatus) onStatus("Browser CORS blocked direct fetch — fetching via server…", "neutral");
  const proxyController = new AbortController();
  const proxyTimer = setTimeout(() => proxyController.abort(), URL_TIMEOUT_MS + 3_000);
  try {
    const proxyRes = await fetch("/api/fetch-url", {
      method: "POST",
      mode: "same-origin",
      credentials: "same-origin",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: targetUrl }),
      signal: proxyController.signal,
    });
    if (!proxyRes.ok) {
      let msg = "This site did not return a readable image. Download it and drop the file here instead.";
      let guidance = null;
      try {
        const body = await proxyRes.json();
        if (body && body.error) msg = body.error;
        if (body && body.guidance) guidance = body.guidance;
      } catch {
        // Ignore non-JSON error body.
      }
      if (guidance && onGuidance) onGuidance(guidance);
      if (onStatus) onStatus(msg, "error");
      return false;
    }
    const bytes = await readResponseCapped(proxyRes, MAX_BYTES);
    if (bytes.length === 0) {
      if (onStatus) onStatus("That download was empty.", "error");
      return false;
    }
    const finalHost = proxyRes.headers.get("X-Fetched-Final-Url-Host") || host;
    if (onStatus) onStatus("", "neutral");
    await ctx.addBytes(bytes, `Direct link: ${finalHost}`, "url");
    return true;
  } catch (proxyErr) {
    const msg =
      proxyErr && proxyErr.name === "AbortError"
        ? "That image download timed out after 15 seconds. Download it and drop the file here instead."
        : "This site does not allow us to read the original image. Download it and drop the file here instead.";
    if (onStatus) onStatus(msg, "error");
    return false;
  } finally {
    clearTimeout(proxyTimer);
  }
}

export function createIntake(ctx) {
  const input = h("input", {
    id: "image-input",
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

  const blankSub = h(
    "span",
    {},
    "Drop a photo, screenshot or poster on this label and we'll fill it in — in plain words.",
  );

  const dropZone = h(
    "div",
    {
      class: "drop-zone",
      id: "dropzone",
      role: "region",
      "aria-label": "Image Facts drop zone",
    },
    h(
      "div",
      { class: "pf-blank-label" },
      h("h1", { id: "hero-title", class: "pf-lbl-h" }, "Image Facts"),
      h(
        "div",
        { class: "pf-lbl-serving" },
        h("b", {}, "Serving size"),
        " 1 image (yours) · stays on this device",
      ),
      h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
      h(
        "div",
        { class: "pf-blank-q" },
        h("strong", {}, "Was AI involved?"),
        blankSub,
      ),
      h("div", { class: "pf-rule-m", "aria-hidden": "true" }),
      h(
        "ul",
        { class: "pf-blank-rows", "aria-hidden": "true" },
        ["Digital signature", "File tags", "Pixel check", "Visual AI scan", "Location tag"].map((name) =>
          h(
            "li",
            { class: "pf-row" },
            h("span", { class: "pf-row-name" }, name),
            h("span", { class: "pf-blank-line" }),
          ),
        ),
      ),
      h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
      h(
        "div",
        { class: "pf-cta-row" },
        chooseButton,
        h(
          "span",
          { class: "pf-paste-hint sunny-hint-desktop" },
          "or drop · or paste ",
          h("kbd", {}, "ctrl V"),
        ),
      ),
    ),
    input,
  );

  const urlInput = h("input", {
    id: "url-input",
    type: "url",
    inputmode: "url",
    autocomplete: "off",
    spellcheck: "false",
    placeholder: "…or paste an image link",
    "aria-label": "Or paste a direct image link",
  });
  const urlButton = h(
    "button",
    { type: "submit", class: "button", id: "url-check-btn" },
    "Check",
  );
  const urlStatus = h("p", { class: "inline-status", id: "url-status", role: "status", "aria-live": "polite", hidden: true });
  const guidanceBox = h("p", { class: "clipboard-warning url-social-guidance", id: "url-guidance", role: "status", "aria-live": "polite", hidden: true });

  function showUrlStatus(msg, tone) {
    if (!msg) {
      urlStatus.hidden = true;
      urlStatus.textContent = "";
      return;
    }
    urlStatus.hidden = false;
    setStatus(urlStatus, msg, tone);
  }

  function showGuidance(guidance) {
    clear(guidanceBox);
    if (!guidance) {
      guidanceBox.hidden = true;
      return;
    }
    guidanceBox.hidden = false;
    guidanceBox.append(
      icon("info"),
      h("span", {}, guidance.message || guidance.tip || "Download the image and drop the file here instead."),
    );
  }

  const urlForm = h(
    "form",
    {
      class: "url-field",
      id: "url-form",
      onSubmit: async (event) => {
        event.preventDefault();
        urlButton.disabled = true;
        try {
          await fetchImageFromUrl(ctx, urlInput.value, showUrlStatus, showGuidance);
        } finally {
          urlButton.disabled = false;
        }
      },
    },
    h("label", { for: "url-input", class: "visually-hidden" }, "Or paste a direct image link"),
    h(
      "div",
      { class: "url-row" },
      h("div", { class: "url-input-wrap" }, icon("link"), urlInput),
      urlButton,
    ),
    h(
      "p",
      { id: "url-help", class: "field-help" },
      "Links are only fetched when you press Check. We check exact file bytes — never a resized preview.",
    ),
    urlStatus,
    guidanceBox,
  );

  const labelCard = h(
    "div",
    { id: "compact-intake-fields", class: "intake-card pf-label-blank" },
    dropZone,
    urlForm,
  );

  const sampleList = h(
    "ul",
    { class: "sample-grid", role: "list" },
    SAMPLES.map((sample) =>
      h(
        "li",
        {},
        h(
          "button",
          {
            type: "button",
            class: "sample-card",
            dataset: { sample: sample.name },
            "aria-label": `${sample.shortLabel} example`,
            onClick: () => ctx.loadSample(sample.name, sample.shortLabel),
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
            h("span", { class: "sample-card-title" }, h("span", {}, sample.shortLabel)),
            h("span", { class: "sample-card-hint" }, sample.hint),
          ),
        ),
      ),
    ),
  );

  const samplePicker = h(
    "section",
    { class: "sample-picker", "aria-labelledby": "sample-picker-heading" },
    h(
      "div",
      { class: "sample-header" },
      h("h2", { id: "sample-picker-heading", class: "sample-strip-label" }, "No image handy? Try a real one"),
      h("p", { class: "sample-picker-disclosure" }, "Bundled samples checked locally."),
    ),
    sampleList,
  );

  const promises = h(
    "ul",
    { class: "pf-promises", "aria-label": "Privacy and honesty guarantees" },
    h(
      "li",
      { class: "pf-promise" },
      h("b", {}, "Private"),
      "Checks run in your browser. Nothing is uploaded unless you tick a box asking us to.",
    ),
    h(
      "li",
      { class: "pf-promise" },
      h("b", {}, "Honest"),
      "No made-up accuracy scores. Every line says if it's proof, a clue, or nothing.",
    ),
    h(
      "li",
      { class: "pf-promise" },
      h("b", {}, "Careful"),
      "Finding nothing doesn't mean a person made it. Many AI images carry no labels.",
    ),
  );

  const el = h(
    "section",
    { class: "intake", id: "intake-section", "aria-labelledby": "hero-title" },
    h("div", { class: "pf-drop-grid" }, labelCard, samplePicker),
    promises,
  );

  let dragDepth = 0;
  function setDragging(active) {
    dropZone.dataset.dragging = active ? "true" : "false";
    labelCard.classList.toggle("is-dragging", active);
    blankSub.textContent = active
      ? "Drop your image on this label to fill it in."
      : "Drop a photo, screenshot or poster on this label and we'll fill it in — in plain words.";
  }

  window.addEventListener("dragenter", (event) => {
    if (!event.dataTransfer || !Array.from(event.dataTransfer.types || []).includes("Files")) return;
    event.preventDefault();
    dragDepth += 1;
    setDragging(true);
  });
  window.addEventListener("dragover", (event) => {
    if (!event.dataTransfer || !Array.from(event.dataTransfer.types || []).includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", (event) => {
    if (event.relatedTarget === null) {
      dragDepth = 0;
      setDragging(false);
    } else if (dragDepth > 0) {
      dragDepth -= 1;
      if (dragDepth === 0) setDragging(false);
    }
  });
  window.addEventListener("drop", (event) => {
    if (!event.dataTransfer) return;
    const files = Array.from(event.dataTransfer.files || []);
    dragDepth = 0;
    setDragging(false);
    if (files.length === 0) return;
    event.preventDefault();
    ctx.ingestFiles(files, "file");
  });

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
      const activeUrlIn = document.querySelector("#compact-url-input") || urlInput;
      activeUrlIn.value = text;
      activeUrlIn.focus();
      ctx.onPasteNotice("Link pasted into the URL box. Click Check to validate and fetch it.");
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
      dropZone.focus();
    },
  };
}
