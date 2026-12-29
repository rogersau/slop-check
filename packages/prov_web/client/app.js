import { h, clear, setStatus } from "./dom.js";
import { icon } from "./icons.js";
import { initTheme, buildThemeToggle, toggleTheme } from "./theme.js";
import { loadProvWasm } from "./wasm.js";
import { createIntake, fetchImageFromUrl } from "./intake.js";
import { SessionStore, renderSessionQueue } from "./session.js";
import { renderResultView } from "./result.js";
import { renderCompareView } from "./compare.js";
import { installKeyboardShortcuts } from "./keyboard.js";
import { initPwa } from "./pwa.js";
import { openShortcutsDialog, closeActiveDialog } from "./drawers.js";
import { createCoverageDialogButton, createPrivacyDialogButton } from "./dialogs.js";

const MAX_BYTES = 10 * 1024 * 1024;

const state = {
  wasmReady: false,
  wasmError: null,
  capabilities: null,
  capabilitiesLoading: true,
  capabilitiesError: null,
  health: null,
  healthError: null,
  viewMode: "dossier",
  batchOpen: false,
  comparePair: [null, null],
  pendingCount: 0,
};

let wasmEngine = null;
let intake = null;
let store = null;
let resultCleanup = null;
let compareCleanup = null;
let renderScheduled = false;
let noticeTimer = null;

const main = document.querySelector("main");
const headerNav = document.getElementById("app-header-nav");
const headerTheme = document.getElementById("app-header-theme");
const brandResetBtn = document.getElementById("brand-reset-btn");
const footerPrivacyLine = document.getElementById("footer-privacy-line");
const themeToggle = buildThemeToggle();

if (footerPrivacyLine) {
  clear(footerPrivacyLine);
  footerPrivacyLine.append(icon("lock"), " Checked locally · never uploaded");
}

if (brandResetBtn) {
  brandResetBtn.addEventListener("click", () => {
    if (store && (store.items.length > 0 || state.viewMode === "compare")) {
      ctx.clearSession();
    }
  });
}

if (headerNav) {
  const shortcutsBtn = h(
    "button",
    {
      type: "button",
      class: "ghost-button shortcuts-trigger",
      id: "shortcuts-btn",
      title: "Keyboard shortcuts (?)",
      "aria-label": "Keyboard shortcuts",
      onClick: () => openShortcutsDialog(),
    },
    "Shortcuts",
  );
  headerNav.append(createCoverageDialogButton(), createPrivacyDialogButton(), shortcutsBtn);
}

if (headerTheme) {
  headerTheme.append(themeToggle.el);
}

clear(main);
const noticeSlot = h("div", { class: "inline-error app-notice", id: "app-notice", role: "status", "aria-live": "polite", hidden: true });
const intakeHost = h("div", { class: "intake-host", id: "intake-host" });
const compactHost = h("div", { class: "compact-host", id: "compact-host" });
const sessionHost = h("div", { class: "session-host", id: "session-host" });
const resultHost = h("div", { class: "result-host", id: "result-host" });
main.append(noticeSlot, intakeHost, compactHost, sessionHost, resultHost);

function showNotice(message, tone = "neutral") {
  if (!message) {
    noticeSlot.hidden = true;
    noticeSlot.textContent = "";
    return;
  }
  noticeSlot.hidden = false;
  noticeSlot.textContent = message;
  noticeSlot.dataset.tone = tone;
  if (noticeTimer !== null) clearTimeout(noticeTimer);
  if (tone !== "error") {
    noticeTimer = setTimeout(() => {
      noticeSlot.hidden = true;
      noticeSlot.textContent = "";
      noticeTimer = null;
    }, 8000);
  }
}

function scheduleRender() {
  if (renderScheduled) return;
  renderScheduled = true;
  queueMicrotask(() => {
    renderScheduled = false;
    render();
  });
}

function destroyActiveViews() {
  if (resultCleanup) {
    try {
      resultCleanup.destroy();
    } catch {
      // Ignore cleanup failures.
    }
    resultCleanup = null;
  }
  if (compareCleanup) {
    try {
      compareCleanup.destroy();
    } catch {
      // Ignore cleanup failures.
    }
    compareCleanup = null;
  }
}

function renderCompactBar() {
  clear(compactHost);
  const compactUrlInput = h("input", {
    id: "compact-url-input",
    type: "url",
    inputmode: "url",
    autocomplete: "off",
    spellcheck: "false",
    placeholder: "…or paste an image link",
    "aria-label": "Or paste a direct image link",
  });
  const compactUrlBtn = h("button", { type: "submit", class: "button", id: "compact-url-btn" }, "Check");
  const compactStatus = h("p", { class: "inline-status", role: "status", "aria-live": "polite", hidden: true });

  const compactUrlForm = h(
    "form",
    {
      class: "url-field",
      onSubmit: async (event) => {
        event.preventDefault();
        compactUrlBtn.disabled = true;
        try {
          await fetchImageFromUrl(
            ctx,
            compactUrlInput.value,
            (msg, tone) => {
              if (!msg) {
                compactStatus.hidden = true;
                return;
              }
              compactStatus.hidden = false;
              setStatus(compactStatus, msg, tone);
            },
            (g) => {
              if (g && g.message) showNotice(g.message, "caution");
            },
          );
        } finally {
          compactUrlBtn.disabled = false;
        }
      },
    },
    h("label", { for: "compact-url-input", class: "visually-hidden" }, "Or paste a direct image link"),
    h(
      "div",
      { class: "url-row" },
      h("div", { class: "url-input-wrap" }, icon("link"), compactUrlInput),
      compactUrlBtn,
    ),
    compactStatus,
  );

  compactHost.appendChild(
    h(
      "section",
      { class: "intake intake-compact", id: "intake-compact", "aria-label": "Slop Check — Check another image" },
      h(
        "div",
        { id: "compact-intake-fields", class: "intake-fields" },
        h(
          "div",
          { class: "drop-zone drop-zone-compact" },
          h(
            "button",
            { type: "button", class: "button-primary", id: "compact-add-btn", onClick: () => ctx.openFilePicker() },
            icon("image"),
            "Choose image",
          ),
          h("span", { class: "drop-compact-note" }, "Drop or paste anywhere"),
        ),
        compactUrlForm,
      ),
    ),
  );
}

function render() {
  destroyActiveViews();
  clear(sessionHost);
  clear(resultHost);
  clear(compactHost);

  if (!state.wasmReady) return;
  const items = store.items;
  const inCompare = state.viewMode === "compare";
  const showLanding = items.length === 0 && !inCompare;

  if (intake) intake.el.hidden = !showLanding;

  if (showLanding) {
    return;
  }

  renderCompactBar();

  // Keep single-image results uncluttered like slop.maybalco.com; show queue bar once 2+ images or comparing.
  if (items.length >= 2 || inCompare) {
    renderSessionQueue(sessionHost, ctx);
  }

  if (inCompare) {
    compareCleanup = renderCompareView(resultHost, ctx);
    return;
  }

  const active = store.active();
  if (active) {
    resultCleanup = renderResultView(resultHost, ctx, active);
  }
}

async function loadCapabilities() {
  state.capabilitiesLoading = true;
  state.capabilitiesError = null;
  try {
    const res = await fetch("/api/capabilities", {
      method: "GET",
      mode: "same-origin",
      credentials: "same-origin",
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`Capabilities request failed (${res.status})`);
    const caps = await res.json();
    state.capabilities = caps;
    state.capabilitiesLoading = false;
    state.capabilitiesError = null;
    ctx.capabilities = caps;
    ctx.capabilitiesLoading = false;
    ctx.capabilitiesError = null;
    try {
      const healthRes = await fetch("/health", {
        method: "GET",
        mode: "same-origin",
        credentials: "same-origin",
        cache: "no-store",
      });
      if (healthRes.ok) {
        state.health = await healthRes.json();
        state.healthError = null;
        ctx.health = state.health;
        ctx.healthError = null;
      }
    } catch {
      state.health = null;
      state.healthError = "Health status unavailable";
      ctx.health = null;
      ctx.healthError = state.healthError;
    }
    const active = store && store.active();
    if (active && active.uiTab === "privacy" && state.viewMode === "dossier") scheduleRender();
  } catch (err) {
    const message = err && err.message ? err.message : "Could not load provider capabilities.";
    state.capabilitiesLoading = false;
    state.capabilitiesError = message;
    ctx.capabilitiesLoading = false;
    ctx.capabilitiesError = message;
  }
}

async function performInspect(item, options = {}) {
  if (!wasmEngine) {
    store.fail(item.id, "The Wasm core is not loaded yet.");
    return;
  }
  // Run deep pixel forensics automatically (matching slop.maybalco.com Layer 3 auto-run).
  const deep = options.deep !== undefined ? Boolean(options.deep) : true;
  item.deep = deep;
  if (!options.rerun) {
    item.status = "checking";
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
  if (!store.get(item.id)) return;
  try {
    const report = wasmEngine.inspectJson(item.bytes, { deep });
    const info = report.image_info || {};
    let previewUrl = null;
    if (!item.previewUrl) {
      previewUrl = URL.createObjectURL(
        new Blob([item.bytes], { type: info.mime || item.mime || "application/octet-stream" }),
      );
    }
    if (!store.get(item.id)) {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      return;
    }
    store.complete(item.id, {
      report,
      previewUrl,
      deep,
    });
  } catch (err) {
    const msg = err && err.message ? err.message : "Image could not be inspected.";
    store.fail(item.id, msg);
    showNotice(msg, "error");
  }
}

const ctx = {
  store: null,
  wasm: null,
  capabilities: null,
  capabilitiesLoading: true,
  capabilitiesError: null,
  health: null,
  healthError: null,

  get viewMode() {
    return state.viewMode;
  },

  get batchOpen() {
    return state.batchOpen;
  },

  getViewMode() {
    return state.viewMode;
  },

  getComparePair() {
    return state.comparePair;
  },

  persistComparePair(pair) {
    state.comparePair = [pair && pair[0] ? pair[0] : null, pair && pair[1] ? pair[1] : null];
  },

  async addBytes(bytes, label, sourceKind = "file", options = {}) {
    if (!wasmEngine) {
      showNotice("The local Wasm core is still loading. Try again in a moment.", "error");
      return null;
    }
    if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
    if (bytes.length === 0) {
      showNotice("That file is empty.", "error");
      return null;
    }
    if (bytes.length > MAX_BYTES) {
      showNotice("File is too big (over 10 MB).", "error");
      return null;
    }
    if (!options.preserveView) state.viewMode = "dossier";
    const item = store.add({ label, sourceKind, bytes });
    if (options.compareSlot === "a" || options.compareSlot === "b") {
      const nextPair = [...state.comparePair];
      nextPair[options.compareSlot === "a" ? 0 : 1] = item.id;
      state.comparePair = nextPair;
    }
    if (!options.noSelect) store.activeId = item.id;
    scheduleRender();
    await performInspect(item, { deep: options.deep !== undefined ? Boolean(options.deep) : true, rerun: false });
    return item.id;
  },

  async ingestFiles(files, kind = "file") {
    const list = Array.from(files || []);
    if (list.length === 0) return;
    for (const file of list) {
      if (!file) continue;
      if (file.size === 0) {
        showNotice(`"${file.name || "file"}" is empty.`, "error");
        continue;
      }
      if (file.size > MAX_BYTES) {
        showNotice(`"${file.name || "file"}" is too big (over 10 MB).`, "error");
        continue;
      }
      let bytes;
      try {
        bytes = new Uint8Array(await file.arrayBuffer());
      } catch {
        showNotice("Couldn't read that file. Try another image.", "error");
        continue;
      }
      const label =
        kind === "paste"
          ? "Pasted image"
          : file.name && file.name.trim().length > 0
            ? file.name.trim()
            : "Selected file";
      if (kind === "paste") {
        showNotice("Pasted image accepted. Pasting can strip metadata; drop the original file for full checks.", "caution");
      }
      await ctx.addBytes(bytes, label, kind, { preserveView: state.viewMode === "compare" });
    }
  },

  onPasteNotice(message) {
    showNotice(message, "caution");
  },

  async loadSample(name, label) {
    if (!wasmEngine) {
      showNotice("The local Wasm core is still loading. Try again in a moment.", "error");
      return;
    }
    try {
      const res = await fetch(`/sample-asset?name=${encodeURIComponent(name)}`, {
        method: "GET",
        mode: "same-origin",
        credentials: "same-origin",
        cache: "no-store",
      });
      if (!res.ok) throw new Error(`Sample request failed (${res.status})`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      await ctx.addBytes(bytes, `${label} sample`, "example");
    } catch (err) {
      showNotice(err && err.message ? err.message : "The bundled sample could not be loaded.", "error");
    }
  },

  rerunInspect(id, options = {}) {
    const item = store.get(id);
    if (!item) return;
    item.deep = options.deep !== undefined ? Boolean(options.deep) : true;
    void performInspect(item, { deep: item.deep, rerun: true });
  },

  selectItem(id) {
    const item = store.select(id);
    if (!item) return;
    state.viewMode = "dossier";
    scheduleRender();
  },

  removeItem(id) {
    store.remove(id);
    if (store.items.length === 0) {
      state.batchOpen = false;
      state.comparePair = [null, null];
      if (state.viewMode === "compare") state.viewMode = "dossier";
    } else {
      state.comparePair = state.comparePair.map((pid) => (pid === id ? null : pid));
    }
    scheduleRender();
  },

  clearSession() {
    store.clear();
    state.viewMode = "dossier";
    state.batchOpen = false;
    state.comparePair = [null, null];
    scheduleRender();
  },

  setViewMode(mode) {
    if (mode === "compare") {
      const items = store.items;
      if (!state.comparePair[0] || !state.comparePair[1]) {
        const activeId = store.activeId;
        let a = state.comparePair[0] || activeId || (items[0] && items[0].id) || null;
        let b = state.comparePair[1] || (items.find((it) => it.id !== a) || {}).id || null;
        state.comparePair = [a, b];
      }
      state.viewMode = "compare";
    } else {
      state.viewMode = "dossier";
    }
    scheduleRender();
  },

  openCompare() {
    ctx.setViewMode("compare");
  },

  toggleBatchSummary() {
    state.batchOpen = !state.batchOpen;
    scheduleRender();
  },

  pickCompareSlot(slot, id) {
    if (!store.get(id)) return;
    const next = [...state.comparePair];
    next[slot === "a" ? 0 : 1] = id;
    state.comparePair = next;
    if (next[0] && next[1] && next[0] !== next[1]) {
      state.viewMode = "compare";
    }
    scheduleRender();
  },

  openFilePicker() {
    if (intake) intake.openPicker();
    else showNotice("The interface is still loading…", "neutral");
  },

  openScrubTab() {
    const active = store.active();
    if (!active) {
      showNotice("Open an image first to use the privacy scrubber.", "caution");
      return;
    }
    state.viewMode = "dossier";
    active.uiTab = "privacy";
    scheduleRender();
  },

  toggleTheme() {
    toggleTheme();
  },

  toggleShortcuts() {
    openShortcutsDialog();
  },

  handleEscape() {
    if (closeActiveDialog()) return true;
    if (state.batchOpen) {
      state.batchOpen = false;
      scheduleRender();
      return true;
    }
    return false;
  },

  prevItem() {
    if (store.items.length === 0) return;
    store.step(-1);
    state.viewMode = "dossier";
    scheduleRender();
  },

  nextItem() {
    if (store.items.length === 0) return;
    store.step(1);
    state.viewMode = "dossier";
    scheduleRender();
  },

  refreshCapabilities() {
    void loadCapabilities();
  },

  forceRender() {
    render();
  },
};

store = new SessionStore(() => scheduleRender());
ctx.store = store;

initTheme();
installKeyboardShortcuts(ctx);
initPwa({
  ingestFiles: (files, kind) => ctx.ingestFiles(files, kind),
});
void loadCapabilities();

(async () => {
  const loadingCard = h(
    "section",
    { class: "status-bar", id: "boot-card", role: "status", "aria-live": "polite" },
    h("span", { class: "spinner", "aria-hidden": "true" }),
    h(
      "div",
      {},
      h("strong", {}, "Starting Image Facts…"),
      h("p", {}, "Loading the local Blood WebAssembly core and trust snapshot."),
    ),
  );
  resultHost.appendChild(loadingCard);
  try {
    const engine = await loadProvWasm({
      wasmUrl: "/app/prov_wasm.wasm",
      trustUrl: "/app/trust.pem",
      weightsUrl: "/app/poster-quad-v1.bin",
    });
    wasmEngine = engine;
    ctx.wasm = engine;
    state.wasmReady = true;
    intake = createIntake(ctx);
    intakeHost.appendChild(intake.el);
    intake.el.hidden = true;
    render();
  } catch (err) {
    state.wasmError = err && err.message ? err.message : "WebAssembly core failed to load.";
    clear(resultHost);
    resultHost.appendChild(
      h(
        "section",
        { class: "card boot-error", role: "alert" },
        h("h2", {}, "The interactive Wasm core could not load"),
        h("p", {}, state.wasmError),
        h("p", {}, h("a", { class: "button-primary", href: "/zero-js" }, "Open the Zero-JS Workbench")),
      ),
    );
  }
})();
