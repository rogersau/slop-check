import {
  APP_URL_STORAGE_KEY,
  DEFAULT_APP_URL,
  NEGATIVE_CAVEAT,
  formatByteSize,
  quickInspect,
  sanitizeAppUrl,
  sanitizeResultForStorage,
} from "./lib/wasmEngine.js";

const ext = globalThis.browser ?? globalThis.chrome;
const SESSION_RESULT_KEY = "lastQuickInspectResult";
const HOVER_STORAGE_KEY = "hoverBadgeEnabled";

const resultSection = document.getElementById("result-section");
const resultBar = document.getElementById("result-bar");
const resultVerdict = document.getElementById("result-verdict");
const resultBadge = document.getElementById("result-badge");
const resultHeadline = document.getElementById("result-headline");
const resultSummary = document.getElementById("result-summary");
const resultMeta = document.getElementById("result-meta");
const resultSha256 = document.getElementById("result-sha256");
const clipboardNote = document.getElementById("clipboard-note");
const clueList = document.getElementById("clue-list");
const resultCaveat = document.getElementById("result-caveat");
const emptyHint = document.getElementById("empty-hint");
const clearBtn = document.getElementById("clear-btn");
const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const dropError = document.getElementById("drop-error");
const hoverToggle = document.getElementById("hover-toggle");
const appLinks = [
  document.getElementById("header-app-link"),
  document.getElementById("result-app-link"),
  document.getElementById("footer-app-link"),
].filter(Boolean);

function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function setDropError(message) {
  if (!message) {
    dropError.textContent = "";
    dropError.hidden = true;
    return;
  }
  dropError.textContent = message;
  dropError.hidden = false;
}

function badgeLabelFor(result) {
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

function renderResult(result) {
  if (!result) {
    resultSection.hidden = true;
    emptyHint.hidden = false;
    return;
  }

  const tone = result.verdict?.tone || "neutral";
  resultBar.className = `result-bar tone-${tone}`;
  resultVerdict.className = `verdict-box tone-${tone}`;
  resultBadge.textContent = badgeLabelFor(result);
  resultHeadline.textContent = result.verdict?.headline || "Quick check complete";
  resultSummary.textContent = result.verdict?.summary || "";

  const metaParts = [];
  if (result.format) metaParts.push(String(result.format).toUpperCase());
  if (Number.isInteger(result.width) && Number.isInteger(result.height)) {
    metaParts.push(`${result.width} \u00d7 ${result.height}`);
  }
  if (Number.isFinite(result.bytes) && result.bytes > 0) {
    metaParts.push(formatByteSize(result.bytes));
  }
  if (result.sourceLabel) metaParts.push(result.sourceLabel);

  if (metaParts.length > 0) {
    resultMeta.textContent = metaParts.join(" \u00b7 ");
    resultMeta.hidden = false;
  } else {
    resultMeta.textContent = "";
    resultMeta.hidden = true;
  }

  if (typeof result.sha256 === "string" && result.sha256.length > 0) {
    resultSha256.textContent = `SHA-256 ${result.sha256}`;
    resultSha256.hidden = false;
  } else {
    resultSha256.textContent = "";
    resultSha256.hidden = true;
  }

  clipboardNote.hidden = !result.clipboardWarning;

  clearChildren(clueList);
  if (Array.isArray(result.clues) && result.clues.length > 0) {
    for (const clue of result.clues) {
      const li = document.createElement("li");
      li.className = `clue-item clue-${clue.tone || "neutral"}`;

      const label = document.createElement("div");
      label.className = "clue-label";
      label.textContent = clue.label || "";
      li.appendChild(label);

      if (clue.detail) {
        const detail = document.createElement("div");
        detail.className = "clue-detail";
        detail.textContent = clue.detail;
        li.appendChild(detail);
      }
      clueList.appendChild(li);
    }
    clueList.hidden = false;
  } else {
    clueList.hidden = true;
  }

  resultCaveat.textContent = result.caveat || NEGATIVE_CAVEAT;
  emptyHint.hidden = true;
  resultSection.hidden = false;
}

async function saveSessionSnapshot(snapshot) {
  if (!ext?.storage?.session?.set) return;
  try {
    await ext.storage.session.set({ [SESSION_RESULT_KEY]: snapshot });
  } catch {
    // Ignore storage unavailability outside extension context.
  }
}

async function clearSessionSnapshot() {
  if (ext?.storage?.session?.remove) {
    try {
      await ext.storage.session.remove(SESSION_RESULT_KEY);
    } catch {
      // Ignore.
    }
  }
  if (ext?.action?.setBadgeText) {
    try {
      ext.action.setBadgeText({ text: "" });
    } catch {
      // Ignore.
    }
  }
}

function applyAppUrl(value) {
  const resolved = sanitizeAppUrl(value ?? DEFAULT_APP_URL);
  for (const link of appLinks) {
    link.href = resolved;
  }
}

const MAX_LOCAL_FILE_BYTES = 10 * 1024 * 1024;

async function inspectLocalFile(file, options = {}) {
  setDropError("");
  if (typeof file?.size === "number" && file.size > MAX_LOCAL_FILE_BYTES) {
    setDropError("That image exceeds the 10 MB quick-inspect limit.");
    return;
  }
  try {
    const buffer = await file.arrayBuffer();
    const raw = await quickInspect(new Uint8Array(buffer));
    const snapshot = sanitizeResultForStorage(raw, {
      sourceLabel: options.clipboardWarning ? "Pasted image" : "Local file",
      sourceKind: options.clipboardWarning ? "paste" : "file",
      checkedAt: new Date().toISOString(),
      clipboardWarning: Boolean(options.clipboardWarning),
    });
    renderResult(snapshot);
    await saveSessionSnapshot(snapshot);
  } catch {
    setDropError("Could not read that file. Please try another image.");
  }
}

fileInput.addEventListener("change", () => {
  const files = fileInput.files;
  if (!files || files.length === 0) return;
  if (files.length > 1) {
    setDropError("Please select one image at a time.");
    fileInput.value = "";
    return;
  }
  const file = files[0];
  fileInput.value = "";
  void inspectLocalFile(file);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("is-dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("is-dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  const files = event.dataTransfer?.files;
  if (!files || files.length === 0) return;
  if (files.length > 1) {
    setDropError("Please drop one image at a time.");
    return;
  }
  void inspectLocalFile(files[0]);
});

document.addEventListener("paste", (event) => {
  const items = event.clipboardData?.items;
  if (!items) return;
  const imageFiles = [];
  for (const item of items) {
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) imageFiles.push(f);
    }
  }
  if (imageFiles.length === 0) return;
  event.preventDefault();
  if (imageFiles.length > 1) {
    setDropError("Please paste one image at a time.");
    return;
  }
  void inspectLocalFile(imageFiles[0], { clipboardWarning: true });
});

clearBtn.addEventListener("click", () => {
  renderResult(null);
  void clearSessionSnapshot();
});

hoverToggle.addEventListener("change", () => {
  const enabled = hoverToggle.checked;
  if (ext?.storage?.local?.set) {
    void ext.storage.local.set({ [HOVER_STORAGE_KEY]: enabled });
  }
});

// Hydrate initial state from chrome.storage.session and chrome.storage.local (Chrome & Firefox MV3).
async function hydratePopup() {
  if (ext?.storage?.session?.get) {
    try {
      const items = await ext.storage.session.get({ [SESSION_RESULT_KEY]: null });
      renderResult(items?.[SESSION_RESULT_KEY] ?? null);
    } catch {
      renderResult(null);
    }
  }
  if (ext?.storage?.local?.get) {
    try {
      const items = await ext.storage.local.get({
        [HOVER_STORAGE_KEY]: false,
        [APP_URL_STORAGE_KEY]: DEFAULT_APP_URL,
      });
      hoverToggle.checked = Boolean(items?.[HOVER_STORAGE_KEY]);
      applyAppUrl(items?.[APP_URL_STORAGE_KEY]);
    } catch {
      hoverToggle.checked = false;
      applyAppUrl(DEFAULT_APP_URL);
    }
  }
}

void hydratePopup();

if (ext?.storage?.onChanged) {
  ext.storage.onChanged.addListener((changes, areaName) => {
    if (areaName === "session" && SESSION_RESULT_KEY in changes) {
      renderResult(changes[SESSION_RESULT_KEY]?.newValue ?? null);
    }
    if (areaName === "local" && HOVER_STORAGE_KEY in changes) {
      hoverToggle.checked = Boolean(changes[HOVER_STORAGE_KEY]?.newValue);
    }
    if (areaName === "local" && APP_URL_STORAGE_KEY in changes) {
      applyAppUrl(changes[APP_URL_STORAGE_KEY]?.newValue ?? DEFAULT_APP_URL);
    }
  });
}
