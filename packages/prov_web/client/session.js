import {
  h,
  clear,
  formatBytes,
  formatNumber,
  downloadText,
  badge,
  humanEnum,
} from "./dom.js";
import { icon } from "./icons.js";

export const MAX_SESSION_ITEMS = 12;
export const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";
export const BATCH_PRIVACY_NOTICE =
  "Filenames, source URLs, raw GPS coordinates, and prompt text are omitted by default.";

export class SessionStore {
  constructor(onChange) {
    this.items = [];
    this.activeId = null;
    this.onChange = typeof onChange === "function" ? onChange : null;
    this._seq = 0;
  }

  _emit() {
    if (this.onChange) this.onChange();
  }

  nextId() {
    this._seq += 1;
    const uuid =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID().slice(0, 8)
        : Math.random().toString(36).slice(2, 10);
    return `item-${this._seq}-${uuid}`;
  }

  add({ label, sourceKind, bytes }) {
    if (this.items.length >= MAX_SESSION_ITEMS) {
      const oldest = this.items[0];
      this._disposeItem(oldest);
      this.items.shift();
    }
    const item = {
      id: this.nextId(),
      label: label || "Selected image",
      sourceKind: sourceKind || "file",
      bytes: bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes),
      report: null,
      mime: "",
      width: 0,
      height: 0,
      previewUrl: null,
      status: "checking",
      error: null,
      deep: false,
      forensicMaps: null,
      createdAt: Date.now(),
    };
    this.items.push(item);
    this.activeId = item.id;
    this._emit();
    return item;
  }

  get(id) {
    return this.items.find((it) => it.id === id) || null;
  }

  active() {
    return this.get(this.activeId) || this.items[this.items.length - 1] || null;
  }

  select(id) {
    if (!this.get(id)) return null;
    this.activeId = id;
    this._emit();
    return this.active();
  }

  update(id, patch) {
    const item = this.get(id);
    if (!item) return null;
    Object.assign(item, patch);
    this._emit();
    return item;
  }

  setPreview(id, url) {
    const item = this.get(id);
    if (!item) {
      URL.revokeObjectURL(url);
      return null;
    }
    if (item.previewUrl && item.previewUrl !== url) URL.revokeObjectURL(item.previewUrl);
    item.previewUrl = url;
    return item;
  }

  complete(id, { report, previewUrl, deep }) {
    const item = this.get(id);
    if (!item) {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      return null;
    }
    const info = (report && report.image_info) || {};
    if (item.previewUrl && previewUrl && item.previewUrl !== previewUrl) URL.revokeObjectURL(item.previewUrl);
    if (previewUrl) item.previewUrl = previewUrl;
    item.report = report;
    item.mime = info.mime || item.mime || "application/octet-stream";
    item.width = info.width || item.width || 0;
    item.height = info.height || item.height || 0;
    item.status = "done";
    item.error = null;
    if (deep !== undefined) item.deep = Boolean(deep);
    this._emit();
    return item;
  }

  fail(id, message) {
    const item = this.get(id);
    if (!item) return null;
    item.status = "error";
    item.error = message || "Check failed";
    this._emit();
    return item;
  }

  _disposeItem(item) {
    if (item.previewUrl) {
      URL.revokeObjectURL(item.previewUrl);
      item.previewUrl = null;
    }
  }

  remove(id) {
    const idx = this.items.findIndex((it) => it.id === id);
    if (idx < 0) return;
    const [removed] = this.items.splice(idx, 1);
    this._disposeItem(removed);
    if (this.items.length === 0) {
      this.activeId = null;
    } else if (this.activeId === id || !this.get(this.activeId)) {
      this.activeId = this.items[Math.min(idx, this.items.length - 1)].id;
    }
    this._emit();
  }

  clear() {
    for (const item of this.items) this._disposeItem(item);
    this.items = [];
    this.activeId = null;
    this._emit();
  }

  step(delta) {
    if (this.items.length === 0) return null;
    const idx = this.items.findIndex((it) => it.id === this.activeId);
    const base = idx < 0 ? 0 : idx;
    const next = (base + delta + this.items.length) % this.items.length;
    return this.select(this.items[next].id);
  }
}

export function headlineKindKebab(kind) {
  const map = {
    AiProvenance: "ai-provenance",
    AiRelated: "ai-related",
    Credentials: "credentials",
    UnverifiedCredentials: "unverified-credentials",
    NoSignals: "no-signals",
    Review: "review",
    Incomplete: "incomplete",
  };
  return map[kind] || "no-signals";
}

function verdictToneForKind(kind) {
  if (kind === "AiProvenance") return "ai";
  if (kind === "AiRelated") return "ai";
  if (kind === "Credentials") return "ok";
  if (kind === "UnverifiedCredentials" || kind === "Review") return "warn";
  if (kind === "Incomplete") return "warn";
  return "unk";
}

function verdictLabel(kind) {
  const map = {
    AiProvenance: "Verified AI",
    AiRelated: "AI clues",
    Credentials: "Verified record",
    UnverifiedCredentials: "Unverified",
    NoSignals: "No signals",
    Review: "Conflicting",
    Incomplete: "Incomplete / error",
  };
  return map[kind] || kind || "Unknown";
}

function itemVerdictKind(item) {
  if (item.status === "checking") return "Checking";
  if (item.status === "error" || !item.report) return "Incomplete";
  return item.report.headline?.kind || "Incomplete";
}

function itemVerdictTitle(item) {
  if (item.status === "checking") return "Checking…";
  if (item.status === "error") return item.error || "Check failed";
  return item.report?.headline?.title || "Checked";
}

export function buildBatchSummaryItems(items) {
  return items.map((item, idx) => {
    const report = item.report;
    const oneBased = idx + 1;
    if (!report) {
      return {
        item_index: oneBased,
        label: `Specimen ${String(oneBased).padStart(2, "0")}`,
        sha256: "",
        format: null,
        width: null,
        height: null,
        bytes: item.bytes ? item.bytes.length : 0,
        headline_kind: "Incomplete",
        headline_title: item.status === "checking" ? "Check in progress" : item.error || "Check failed",
        fusion_tier: "Incomplete",
        privacy_risk: "Clear",
        error: item.error || (item.status === "checking" ? "Check in progress" : "Check failed"),
      };
    }
    const info = report.image_info || {};
    return {
      item_index: oneBased,
      label: `Specimen ${String(oneBased).padStart(2, "0")}`,
      sha256: report.sha256 || "",
      format: info.format || null,
      width: info.width || null,
      height: info.height || null,
      bytes: typeof info.bytes === "number" ? info.bytes : item.bytes.length,
      headline_kind: report.headline?.kind || "Incomplete",
      headline_title: report.headline?.title || "",
      fusion_tier: report.signal_fusion?.tier || "Incomplete",
      privacy_risk: report.privacy_summary?.risk_level || "Clear",
      error: null,
    };
  });
}

function computeCounts(summaryItems) {
  const counts = {
    aiProvenance: 0,
    aiRelated: 0,
    credentials: 0,
    unverifiedCredentials: 0,
    noSignals: 0,
    review: 0,
    incomplete: 0,
  };
  for (const row of summaryItems) {
    switch (row.headline_kind) {
      case "AiProvenance":
        counts.aiProvenance += 1;
        break;
      case "AiRelated":
        counts.aiRelated += 1;
        break;
      case "Credentials":
        counts.credentials += 1;
        break;
      case "UnverifiedCredentials":
        counts.unverifiedCredentials += 1;
        break;
      case "NoSignals":
        counts.noSignals += 1;
        break;
      case "Review":
        counts.review += 1;
        break;
      default:
        counts.incomplete += 1;
    }
  }
  return counts;
}

function filterKeyForKind(kind) {
  if (kind === "AiProvenance") return "ai-provenance";
  if (kind === "AiRelated") return "ai-related";
  if (kind === "Credentials") return "credentials";
  if (kind === "UnverifiedCredentials") return "unverified-credentials";
  if (kind === "NoSignals") return "no-signals";
  if (kind === "Review") return "review";
  return "incomplete";
}

function createBatchDrawer(ctx, items, activeId, onClose) {
  const statusEl = h("p", { class: "batch-export-status", id: "batch-export-status", role: "status", "aria-live": "polite" });
  const summaryItems = buildBatchSummaryItems(items);
  const counts = computeCounts(summaryItems);
  let activeFilter = "all";
  const tbody = h("tbody");

  const pills = [
    ["all", "All", items.length],
    ["ai-provenance", "Verified AI", counts.aiProvenance],
    ["ai-related", "AI clues", counts.aiRelated],
    ["credentials", "Verified record", counts.credentials],
    ["unverified-credentials", "Unverified", counts.unverifiedCredentials],
    ["review", "Conflicting", counts.review],
    ["no-signals", "No signals", counts.noSignals],
    ["checking", "Checking", items.filter((it) => it.status === "checking").length],
    ["incomplete", "Incomplete / error", counts.incomplete],
  ].filter(([, , count]) => count > 0);

  const pillRow = h("div", { class: "batch-counts", role: "group", "aria-label": "Filter batch rows by verdict" });

  function renderRows() {
    clear(tbody);
    items.forEach((item, idx) => {
      const row = summaryItems[idx];
      const kind = row.headline_kind;
      const filterKey = item.status === "checking" ? "checking" : filterKeyForKind(kind);
      if (activeFilter !== "all" && filterKey !== activeFilter) return;
      const report = item.report;
      const local = report && report.signal_fusion ? report.signal_fusion.layers || [] : [];
      const layerSummary = (layerId) => {
        const layer = local.find((l) => l.id === layerId);
        return layer ? `${layer.badge}: ${layer.summary}` : "Not run";
      };
      const fileBits = [
        row.format ? humanEnum(row.format) : "",
        row.width && row.height ? `${formatNumber(row.width)} × ${formatNumber(row.height)}` : "",
        formatBytes(row.bytes),
      ]
        .filter(Boolean)
        .join(" · ");
      const active = item.id === activeId;
      const tr = h(
        "tr",
        { dataset: { active: active ? "true" : "false", kind: filterKey }, class: active ? "batch-row-active" : "" },
        h(
          "th",
          { scope: "row" },
          h(
            "button",
            {
              type: "button",
              class: "batch-specimen-btn",
              onClick: () => {
                ctx.selectItem(item.id);
                onClose();
              },
            },
            h(
              "span",
              { class: "batch-specimen-meta" },
              h("span", { class: "batch-specimen-id" }, `Specimen ${String(idx + 1).padStart(2, "0")}`),
              h("span", { class: "batch-specimen-name" }, item.label),
              h("span", { class: "batch-specimen-facts" }, fileBits),
            ),
          ),
        ),
        h(
          "td",
          { dataset: { label: "Verdict" } },
          h(
            "span",
            { class: "batch-verdict-cell" },
            h("span", { class: "verdict-dot", dataset: { kind: headlineKindKebab(kind) }, "aria-hidden": "true" }),
            h(
              "span",
              {},
              h("strong", {}, itemVerdictTitle(item)),
              h("small", {}, verdictLabel(kind)),
            ),
          ),
        ),
        h("td", { dataset: { label: "Credentials & Watermarks" } }, layerSummary("ProvenanceWatermarks")),
        h("td", { dataset: { label: "Metadata & File" } }, layerSummary("MetadataContainer")),
        h("td", { dataset: { label: "Pixel & Visual AI" } }, `${layerSummary("PixelForensics")} · Visual: ${layerSummary("VisualModel")}`),
      );
      tbody.appendChild(tr);
    });
    if (tbody.children.length === 0) {
      tbody.appendChild(h("tr", {}, h("td", { colspan: "5", class: "muted" }, "No images match that filter.")));
    }
  }

  function renderPills() {
    clear(pillRow);
    for (const [key, label, count] of pills) {
      pillRow.appendChild(
        h(
          "button",
          {
            type: "button",
            class: "batch-filter-pill",
            dataset: { filter: key },
            "aria-pressed": activeFilter === key ? "true" : "false",
            onClick: () => {
              activeFilter = key;
              renderPills();
              renderRows();
            },
          },
          `${label}: ${count}`,
        ),
      );
    }
  }

  const csvBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: "batch-export-csv",
      onClick: () => {
        try {
          const csv = ctx.wasm.batchCsvFromJson(JSON.stringify(summaryItems));
          downloadText(csv, "batch-summary.csv", "text/csv;charset=utf-8");
          statusEl.textContent = "Batch CSV downloaded via prov_wasm_batch_csv_from_json (filenames, URLs, GPS, and prompts omitted).";
          statusEl.dataset.tone = "ok";
        } catch (err) {
          statusEl.textContent = `Batch CSV export failed: ${err && err.message ? err.message : "unknown error"}`;
          statusEl.dataset.tone = "error";
        }
      },
    },
    icon("download"),
    "Export CSV",
  );

  const jsonBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: "batch-export-json",
      onClick: () => {
        try {
          const envelope = {
            schema_version: 1,
            app_version: "0.1.0-blood",
            total_count: summaryItems.length,
            counts,
            privacy_notice: BATCH_PRIVACY_NOTICE,
            caveat: NEGATIVE_CAVEAT,
            items: summaryItems,
          };
          downloadText(JSON.stringify(envelope, null, 2) + "\n", "batch-summary.json", "application/json;charset=utf-8");
          statusEl.textContent = "Batch JSON downloaded (filenames, URLs, GPS, and prompts omitted).";
          statusEl.dataset.tone = "ok";
        } catch (err) {
          statusEl.textContent = `Batch JSON export failed: ${err && err.message ? err.message : "unknown error"}`;
          statusEl.dataset.tone = "error";
        }
      },
    },
    icon("download"),
    "Export JSON",
  );

  renderPills();
  renderRows();

  return h(
    "section",
    { class: "batch-drawer", id: "batch-drawer", "aria-label": "Session batch summary and export" },
    h(
      "div",
      { class: "batch-drawer-head" },
      h(
        "div",
        { class: "batch-drawer-title-group" },
        h("span", { class: "eyebrow" }, "Session overview"),
        h("h3", { class: "section-title" }, `Batch summary (${summaryItems.length} ${summaryItems.length === 1 ? "image" : "images"})`),
      ),
      h(
        "div",
        { class: "batch-drawer-actions" },
        csvBtn,
        jsonBtn,
        h(
          "button",
          { type: "button", class: "button button-small", id: "batch-close-btn", onClick: onClose },
          "Close",
        ),
      ),
    ),
    h("p", { class: "small muted" }, BATCH_PRIVACY_NOTICE),
    pillRow,
    statusEl,
    h(
      "div",
      { class: "batch-table-wrap" },
      h(
        "table",
        { class: "batch-table" },
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            h("th", { scope: "col" }, "Image"),
            h("th", { scope: "col" }, "Verdict"),
            h("th", { scope: "col" }, "Credentials & Watermarks"),
            h("th", { scope: "col" }, "Metadata & File"),
            h("th", { scope: "col" }, "Pixel & Visual AI"),
          ),
        ),
        tbody,
      ),
    ),
  );
}

export function renderSessionQueue(container, ctx) {
  clear(container);
  const { store, viewMode, batchOpen } = ctx;
  const items = store.items;
  if (items.length === 0) return;
  const doneCount = items.filter((it) => it.status === "done").length;

  const queueHead = h(
    "div",
    { class: "queue-head" },
    h(
      "h2",
      { id: "queue-heading", class: "queue-title" },
      h("span", {}, viewMode === "compare" ? "Comparing" : "Checked images"),
      " ",
      h("span", { class: "queue-count" }, `${items.length} ${items.length === 1 ? "image" : "images"}`),
    ),
    h(
      "div",
      { class: "queue-actions" },
      h(
        "div",
        { class: "view-switch", role: "group", "aria-label": "View" },
        h(
          "button",
          {
            type: "button",
            dataset: { view: "dossier" },
            "aria-pressed": viewMode === "dossier" ? "true" : "false",
            onClick: () => ctx.setViewMode("dossier"),
          },
          "Result",
        ),
        h(
          "button",
          {
            type: "button",
            dataset: { view: "compare" },
            "aria-pressed": viewMode === "compare" ? "true" : "false",
            onClick: () => ctx.setViewMode("compare"),
          },
          icon("compare"),
          "Compare",
        ),
      ),
      h(
        "button",
        {
          type: "button",
          class: "queue-summary-btn",
          id: "batch-summary-btn",
          "aria-expanded": batchOpen ? "true" : "false",
          "aria-controls": "batch-drawer",
          onClick: () => ctx.toggleBatchSummary(),
        },
        icon("file"),
        "Summary & Export",
      ),
      h(
        "button",
        {
          type: "button",
          class: "button-quiet",
          id: "session-clear-btn",
          onClick: () => ctx.clearSession(),
        },
        "Clear",
      ),
    ),
  );

  const strip = h("ol", { class: "queue-strip", role: "list", "aria-label": "Session image queue" });
  items.forEach((item, idx) => {
    const dotKind =
      item.status === "checking"
        ? "checking"
        : item.status === "error"
          ? "review"
          : headlineKindKebab(item.report?.headline?.kind || "Incomplete");
    const statusTitle = itemVerdictTitle(item);
    const thumbInner = item.previewUrl
      ? h("img", { src: item.previewUrl, alt: "", loading: "lazy", decoding: "async" })
      : h("span", { class: "queue-thumb-empty" }, String(idx + 1));
    const thumb = h(
      "button",
      {
        type: "button",
        class: "queue-thumb",
        "aria-current": item.id === store.activeId && viewMode === "dossier" ? "true" : "false",
        "aria-label": `Image ${idx + 1}: ${item.label}. ${statusTitle}`,
        dataset: { itemId: item.id },
        onClick: () => ctx.selectItem(item.id),
      },
      thumbInner,
      h("span", { class: "verdict-dot", dataset: { kind: dotKind }, "aria-hidden": "true" }),
    );
    const frame = h(
      "li",
      { class: "queue-frame", dataset: { status: item.status, itemId: item.id } },
      thumb,
      h(
        "button",
        {
          type: "button",
          class: "queue-remove-btn",
          "aria-label": `Remove ${item.label} from session`,
          onClick: (event) => {
            event.stopPropagation();
            ctx.removeItem(item.id);
          },
        },
        "×",
      ),
      h(
        "div",
        { class: "queue-ab", role: "group", "aria-label": `Compare slots for image ${idx + 1}` },
        h(
          "button",
          {
            type: "button",
            class: "queue-ab-btn",
            title: "Pick as Compare A",
            "aria-label": `Pick image ${idx + 1} as Compare A`,
            dataset: { pickSlot: "a", itemId: item.id },
            onClick: () => ctx.pickCompareSlot("a", item.id),
          },
          "A",
        ),
        h(
          "button",
          {
            type: "button",
            class: "queue-ab-btn",
            title: "Pick as Compare B",
            "aria-label": `Pick image ${idx + 1} as Compare B`,
            dataset: { pickSlot: "b", itemId: item.id },
            onClick: () => ctx.pickCompareSlot("b", item.id),
          },
          "B",
        ),
      ),
    );
    strip.appendChild(frame);
  });
  strip.appendChild(
    h(
      "li",
      { class: "queue-frame queue-add" },
      h(
        "button",
        {
          type: "button",
          class: "queue-thumb queue-add-btn",
          "aria-label": "Add images",
          onClick: () => ctx.openFilePicker(),
        },
        icon("plus"),
      ),
    ),
  );

  container.appendChild(
    h(
      "section",
      { class: "session-queue", "aria-labelledby": "queue-heading", id: "session-queue" },
      queueHead,
      strip,
      doneCount === 0 && items.length > 0
        ? h("p", { class: "small muted queue-footnote" }, "Inspecting exact bytes locally in your browser…")
        : null,
      batchOpen ? createBatchDrawer(ctx, items, store.activeId, () => ctx.toggleBatchSummary()) : null,
    ),
  );
}
