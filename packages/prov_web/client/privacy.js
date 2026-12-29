import {
  h,
  clear,
  formatBytes,
  downloadBytes,
  badge,
  humanEnum,
  clamp,
} from "./dom.js";
import { icon } from "./icons.js";
import { isAvifBytes } from "./wasm.js";

function detectFormat(bytes) {
  if (!bytes || bytes.length < 4) return { mime: "application/octet-stream", ext: "bin" };
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return { mime: "image/jpeg", ext: "jpg" };
  if (bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return { mime: "image/png", ext: "png" };
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return { mime: "image/webp", ext: "webp" };
  }
  return { mime: "application/octet-stream", ext: "bin" };
}

function riskLabel(risk) {
  const map = {
    High: "High risk",
    Medium: "Medium risk",
    Low: "Low risk",
    Clear: "Looks clean",
  };
  return map[risk] || risk || "Unknown";
}

function riskTone(risk) {
  if (risk === "High") return "warn";
  if (risk === "Medium") return "caution";
  if (risk === "Low") return "unk";
  return "ok";
}

function renderPrivacySummary(report) {
  const summary = report.privacy_summary || {};
  const items = Array.isArray(summary.items) ? summary.items : [];
  return h(
    "section",
    { class: "card privacy-summary-card", "aria-labelledby": "privacy-summary-title" },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        {},
        h("span", { class: "eyebrow" }, icon("shield"), "Privacy summary"),
        h("h3", { id: "privacy-summary-title", class: "section-title" }, summary.title || "Privacy check"),
        h("p", { class: "section-sub" }, summary.summary || "Privacy details were not reported."),
      ),
      badge(riskLabel(summary.risk_level), riskTone(summary.risk_level)),
    ),
    items.length > 0
      ? h(
          "ul",
          { class: "privacy-checklist" },
          items.map((entry) =>
            h(
              "li",
              {
                class: "privacy-check-item",
                dataset: { risk: String(entry.risk || "").toLowerCase(), present: entry.present ? "true" : "false" },
              },
              h(
                "div",
                { class: "privacy-check-top" },
                h(
                  "span",
                  { class: "privacy-check-label" },
                  icon(entry.id === "location" && entry.present ? "pin" : entry.present ? "alert" : "lock"),
                  entry.label,
                ),
                badge(entry.present ? riskLabel(entry.risk) : "Clear", entry.present ? riskTone(entry.risk) : "ok"),
              ),
              h("p", { class: "privacy-check-detail" }, entry.summary || ""),
            ),
          ),
        )
      : null,
    h(
      "p",
      { class: "small muted" },
      report.forensic_context && report.forensic_context.has_gps
        ? "Raw GPS coordinates stay hidden by default and are only decoded when you press the local-only reveal button below."
        : "No raw GPS coordinates are shown in default reports or exports.",
    ),
  );
}

function renderScrubber(ctx, item) {
  // Exact original bytes — never mutated.
  const bytes = item.bytes;
  const itemMime =
    item.mime || (item.report && item.report.image_info && item.report.image_info.mime) || "";
  let method = "lossless";
  let keepIcc = false;
  let targetFmt = 0;
  let quality = 92;
  let cleanBytes = null;
  let cleanMeta = null;
  let busy = false;
  let runSeq = 0;

  const statusEl = h("p", { class: "inline-status", id: "scrub-status", role: "status", "aria-live": "polite" });
  const resultBox = h("div", { class: "scrub-result", id: "scrub-result", hidden: true });
  const downloadBtn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "scrub-download-btn",
      disabled: true,
      onClick: () => {
        if (!cleanBytes || !cleanMeta) return;
        downloadBytes(cleanBytes, `scrubbed.${cleanMeta.ext}`, cleanMeta.mime);
        statusEl.textContent = `Downloaded scrubbed.${cleanMeta.ext} (original file untouched).`;
        statusEl.dataset.tone = "ok";
      },
    },
    icon("download"),
    "Download clean copy",
  );

  const losslessOptions = h(
    "label",
    { class: "pf-check-row", for: "scrub-keep-icc" },
    h("input", {
      type: "checkbox",
      id: "scrub-keep-icc",
      checked: false,
      onChange: (event) => {
        keepIcc = Boolean(event.target.checked);
        invalidate();
      },
    }),
    h("span", {}, h("strong", {}, "Keep ICC colour profile"), h("small", {}, "Lossless mode only; preserves colour profile chunk while stripping EXIF/XMP/IPTC/C2PA.")),
  );

  const qualityValue = h("span", { class: "mono", id: "scrub-quality-value" }, String(quality));
  const reencodeOptions = h(
    "div",
    { class: "scrub-reencode-options", id: "scrub-reencode-options", hidden: true },
    h(
      "label",
      { class: "field-label", for: "scrub-format" },
      "Output format",
      h(
        "select",
        {
          id: "scrub-format",
          onChange: (event) => {
            targetFmt = Number(event.target.value) === 1 ? 1 : 0;
            invalidate();
          },
        },
        h("option", { value: "0", selected: true }, "Clean PNG"),
        h("option", { value: "1" }, "Clean JPEG"),
      ),
    ),
    h(
      "label",
      { class: "field-label", for: "scrub-quality" },
      "JPEG quality: ",
      qualityValue,
      h("input", {
        id: "scrub-quality",
        type: "range",
        min: "1",
        max: "100",
        step: "1",
        value: "92",
        onInput: (event) => {
          quality = clamp(Number(event.target.value), 1, 100);
          qualityValue.textContent = String(quality);
          invalidate();
        },
      }),
    ),
  );

  function invalidate() {
    runSeq += 1;
    cleanBytes = null;
    cleanMeta = null;
    downloadBtn.disabled = true;
    resultBox.hidden = true;
  }

  const runBtn = h(
    "button",
    {
      type: "button",
      class: "button-primary",
      id: "scrub-run-btn",
      onClick: async () => {
        if (busy) return;
        const seq = ++runSeq;
        const runMethod = method;
        const runKeepIcc = keepIcc;
        const runTargetFmt = targetFmt;
        const runQuality = quality;
        const isAvif = isAvifBytes(bytes, itemMime);

        busy = true;
        runBtn.disabled = true;
        downloadBtn.disabled = true;
        statusEl.textContent =
          runMethod === "reencode" && isAvif
            ? "Decoding AVIF locally and re-encoding cleanly in Blood Wasm…"
            : "Scrubbing locally in Blood Wasm…";
        statusEl.dataset.tone = "neutral";
        try {
          let out;
          let usedAvifRgba = false;
          if (runMethod === "lossless") {
            out = ctx.wasm.scrubLossless(bytes, runKeepIcc);
            cleanMeta = detectFormat(out);
            if (cleanMeta.ext === "bin") cleanMeta = { ...detectFormat(bytes) };
          } else {
            if (typeof ctx.wasm.scrubReencodeAuto === "function") {
              out = await ctx.wasm.scrubReencodeAuto(
                bytes,
                itemMime,
                runTargetFmt,
                runQuality,
              );
              usedAvifRgba =
                isAvif &&
                typeof ctx.wasm.hasExport === "function" &&
                ctx.wasm.hasExport("prov_wasm_scrub_reencode_rgba");
            } else {
              out = ctx.wasm.scrubReencode(bytes, runTargetFmt, runQuality);
            }
            cleanMeta =
              runTargetFmt === 0
                ? { mime: "image/png", ext: "png" }
                : { mime: "image/jpeg", ext: "jpg" };
          }
          if (seq !== runSeq) return;
          if (!out || out.length === 0) throw new Error("Scrubber returned no bytes.");
          cleanBytes = out;
          downloadBtn.disabled = false;
          const originalSize = bytes.length;
          const cleanSize = out.length;
          const delta = originalSize - cleanSize;
          const pctText = originalSize > 0 ? `${((delta / originalSize) * 100).toFixed(1)}%` : "0%";
          const deltaText =
            delta >= 0
              ? `Removed ${formatBytes(delta)} (${pctText})`
              : `Added ${formatBytes(Math.abs(delta))} (${pctText.replace("-", "")})`;
          const fmtLabel = runTargetFmt === 0 ? "PNG" : `JPEG Q${runQuality}`;
          const methodNote =
            runMethod === "lossless"
              ? `Lossless byte strip via prov_wasm_scrub_lossless (${runKeepIcc ? "ICC kept" : "ICC stripped"}). Metadata, GPS, XMP, IPTC, and C2PA credentials are removed; pixels are untouched.`
              : usedAvifRgba
                ? `Fresh metadata-free re-encode via browser-decoded AVIF RGBA + prov_wasm_scrub_reencode_rgba (${fmtLabel}). Original AVIF bytes remain untouched; pixels are re-encoded without metadata.`
                : `Fresh metadata-free re-encode via prov_wasm_scrub_reencode (${fmtLabel}). Pixel values are re-encoded without metadata.`;
          clear(resultBox);
          resultBox.hidden = false;
          resultBox.append(
            h(
              "div",
              { class: "scrub-stats" },
              h("div", {}, h("span", { class: "stat-label" }, "Original"), h("strong", {}, formatBytes(originalSize))),
              h("div", {}, h("span", { class: "stat-label" }, "Clean copy"), h("strong", {}, formatBytes(cleanSize))),
              h("div", {}, h("span", { class: "stat-label" }, "Size delta"), h("strong", {}, deltaText)),
            ),
            h("p", { class: "small muted" }, methodNote),
          );
          statusEl.textContent = `Clean copy ready · ${formatBytes(cleanSize)} (${deltaText}). Original remains untouched in memory only.`;
          statusEl.dataset.tone = "ok";
        } catch (err) {
          if (seq !== runSeq) return;
          invalidate();
          statusEl.textContent = err && err.message ? err.message : "Metadata scrubbing is not supported for this file.";
          statusEl.dataset.tone = "error";
          resultBox.hidden = false;
          clear(resultBox);
          resultBox.append(
            h(
              "p",
              { class: "small muted" },
              runMethod === "lossless"
                ? "Lossless stripping supports JPEG, PNG, and WebP. For AVIF files choose Clean pixel re-encode instead."
                : "This file could not be decoded for re-encoding within the safety bounds.",
            ),
          );
        } finally {
          busy = false;
          runBtn.disabled = false;
        }
      },
    },
    icon("scissors"),
    "Create clean copy",
  );

  function setMethod(next) {
    method = next;
    losslessOptions.hidden = method !== "lossless";
    reencodeOptions.hidden = method !== "reencode";
    invalidate();
  }

  const methodGroup = h(
    "fieldset",
    { class: "scrub-method-group" },
    h("legend", { class: "field-label" }, "Scrub method"),
    h(
      "label",
      { class: "pf-check-row" },
      h("input", {
        type: "radio",
        name: "scrub-method",
        value: "lossless",
        checked: true,
        onChange: () => setMethod("lossless"),
      }),
      h("span", {}, h("strong", {}, "Lossless byte strip"), h("small", {}, "JPEG, PNG, WebP — exact pixels preserved, metadata blocks removed.")),
    ),
    h(
      "label",
      { class: "pf-check-row" },
      h("input", {
        type: "radio",
        name: "scrub-method",
        value: "reencode",
        onChange: () => setMethod("reencode"),
      }),
      h("span", {}, h("strong", {}, "Clean pixel re-encode"), h("small", {}, "PNG or JPEG at chosen quality — fresh metadata-free container.")),
    ),
  );

  return h(
    "section",
    { class: "card scrubber-card", id: "scrubber-card", "aria-labelledby": "scrubber-title" },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        {},
        h("span", { class: "eyebrow" }, icon("lock"), "Privacy scrubber"),
        h("h3", { id: "scrubber-title", class: "section-title" }, "Create a clean copy without metadata"),
        h(
          "p",
          { class: "section-sub" },
          "Removing metadata also removes signed Content Credentials (C2PA). The original received bytes in the session queue are never modified.",
        ),
      ),
      badge("Local only", "ok"),
    ),
    methodGroup,
    losslessOptions,
    reencodeOptions,
    h("div", { class: "pf-cta-row" }, runBtn, downloadBtn),
    statusEl,
    resultBox,
  );
}

function renderSensitiveReveal(ctx, item) {
  let revealed = false;
  let loaded = null;
  const panel = h("div", { class: "sensitive-panel", id: "sensitive-panel", hidden: true });
  const statusEl = h("p", { class: "inline-status", id: "sensitive-status", role: "status", "aria-live": "polite" });
  const btn = h(
    "button",
    {
      type: "button",
      class: "button",
      id: "sensitive-reveal-btn",
      "aria-expanded": "false",
      onClick: () => {
        if (revealed) {
          revealed = false;
          panel.hidden = true;
          btn.setAttribute("aria-expanded", "false");
          btn.lastChild.textContent = "Reveal sensitive metadata (local only)";
          return;
        }
        revealed = true;
        panel.hidden = false;
        btn.setAttribute("aria-expanded", "true");
        btn.lastChild.textContent = "Hide sensitive metadata";
        if (loaded) {
          renderSensitiveContent(loaded);
          return;
        }
        statusEl.textContent = "Decoding sensitive local details on this device…";
        statusEl.dataset.tone = "neutral";
        try {
          loaded = ctx.wasm.inspectSensitiveJson(item.bytes);
          renderSensitiveContent(loaded);
          statusEl.textContent = "Decoded locally with prov_wasm_inspect_sensitive_json. Never auto-run; never included in exports.";
          statusEl.dataset.tone = "ok";
        } catch (err) {
          clear(panel);
          panel.append(
            h("p", { class: "inline-status", dataset: { tone: "error" } }, err && err.message ? err.message : "Sensitive metadata could not be decoded."),
          );
          statusEl.textContent = "Sensitive decode failed; no data changed.";
          statusEl.dataset.tone = "error";
        }
      },
    },
    icon("eye"),
    h("span", {}, "Reveal sensitive metadata (local only)"),
  );

  function renderSensitiveContent(data) {
    clear(panel);
    panel.append(
      h(
        "div",
        { class: "sensitive-banner", role: "note" },
        icon("lock"),
        h("span", {}, data.warning || "Local-only sensitive metadata. Never included in default reports or exports."),
      ),
    );
    const details = data.sensitive_details || {};
    const gps = details.gps;
    panel.append(
      h(
        "section",
        { class: "sensitive-section" },
        h("h4", {}, "GPS coordinates"),
        gps
          ? h(
              "dl",
              { class: "kv-grid" },
              h("dt", {}, "Latitude"),
              h("dd", {}, h("code", {}, String(gps.latitude))),
              h("dt", {}, "Longitude"),
              h("dd", {}, h("code", {}, String(gps.longitude))),
              gps.altitude_m !== null && gps.altitude_m !== undefined
                ? [h("dt", {}, "Altitude"), h("dd", {}, `${gps.altitude_m} m`)]
                : null,
              gps.source ? [h("dt", {}, "Source"), h("dd", {}, gps.source)] : null,
            )
          : h("p", { class: "small muted" }, "No raw GPS coordinates were found in this file."),
      ),
    );
    const prompts = Array.isArray(details.prompts) ? details.prompts : [];
    panel.append(
      h(
        "section",
        { class: "sensitive-section" },
        h("h4", {}, `Prompts / AI workflow (${prompts.length})`),
        prompts.length > 0
          ? h(
              "div",
              { class: "sensitive-list" },
              prompts.map((p) =>
                h(
                  "article",
                  { class: "sensitive-item" },
                  h("div", { class: "sensitive-item-head" }, h("strong", {}, p.label || p.id || "Prompt"), h("span", { class: "small muted" }, p.source || "")),
                  h("pre", { class: "sensitive-pre" }, p.text || ""),
                ),
              ),
            )
          : h("p", { class: "small muted" }, "No prompt or workflow text was decoded."),
      ),
    );
    const personal = Array.isArray(details.personal_fields) ? details.personal_fields : [];
    if (personal.length > 0) {
      panel.append(
        h(
          "section",
          { class: "sensitive-section" },
          h("h4", {}, `Personal / device fields (${personal.length})`),
          h(
            "div",
            { class: "table-wrap" },
            h(
              "table",
              { class: "data-table" },
              h("thead", {}, h("tr", {}, h("th", {}, "Field"), h("th", {}, "Value"), h("th", {}, "Source"))),
              h(
                "tbody",
                {},
                personal.map((e) =>
                  h(
                    "tr",
                    {},
                    h("td", {}, e.key || e.field_path || ""),
                    h("td", { class: "mono" }, e.value || ""),
                    h("td", {}, humanEnum(e.source || "")),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    }
    const strings = Array.isArray(data.printable_strings) ? data.printable_strings : [];
    const maxShow = 150;
    panel.append(
      h(
        "section",
        { class: "sensitive-section" },
        h("h4", {}, `Printable strings (${strings.length})`),
        strings.length > 0
          ? h(
              "div",
              { class: "printable-strings" },
              strings.slice(0, maxShow).map((s) =>
                h(
                  "div",
                  { class: "printable-item" },
                  h("span", { class: "mono small muted" }, `@${s.offset} · ${s.encoding || "ascii"}`),
                  h("code", {}, s.text),
                ),
              ),
              strings.length > maxShow
                ? h("p", { class: "small muted" }, `Showing first ${maxShow} of ${strings.length} printable strings.`)
                : null,
            )
          : h("p", { class: "small muted" }, "No printable strings longer than the scan threshold were found."),
      ),
    );
  }

  return h(
    "section",
    { class: "card sensitive-card", "aria-labelledby": "sensitive-title" },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        {},
        h("span", { class: "eyebrow" }, icon("eye"), "Opt-in local reveal"),
        h("h3", { id: "sensitive-title", class: "section-title" }, "Reveal GPS, AI prompts & printable strings"),
        h(
          "p",
          { class: "section-sub" },
          "Never auto-run. Clicking the button calls prov_wasm_inspect_sensitive_json on this device only. These values stay on this screen and are never included in summaries or exports.",
        ),
      ),
      badge("Explicit opt-in", "caution"),
    ),
    h("div", { class: "pf-cta-row" }, btn),
    statusEl,
    panel,
  );
}

function renderRemotePanel(ctx, item, report) {
  const root = h("section", {
    class: "card remote-panel",
    id: "remote-provider-panel",
    "aria-labelledby": "remote-panel-title",
  });
  const caps = ctx.capabilities;
  const header = h(
    "div",
    { class: "card-head" },
    h(
      "div",
      {},
      h("span", { class: "eyebrow" }, icon("shield"), "Optional remote provider checks"),
      h("h3", { id: "remote-panel-title", class: "section-title" }, "Remote providers (fail-closed)"),
      h(
        "p",
        { class: "section-sub" },
        "Remote checks are disabled by default. Local inspection never sends image bytes anywhere. Remote checks require explicit consent, configured activation gates, Turnstile verification, and daily quota.",
      ),
    ),
    badge(caps && caps.remote_enabled ? "Remote enabled" : "Remote disabled", caps && caps.remote_enabled ? "caution" : "ok"),
  );
  root.appendChild(header);

  if (!caps) {
    root.appendChild(
      h(
        "p",
        { class: "small muted", id: "remote-capabilities-status", role: "status" },
        ctx.capabilitiesLoading ? "Loading provider capability status from /api/capabilities…" : "Provider capability status unavailable. Remote checks remain fail-closed.",
      ),
    );
    if (ctx.capabilitiesError) {
      root.appendChild(
        h("p", { class: "inline-status", dataset: { tone: "error" }, id: "remote-capabilities-error" }, ctx.capabilitiesError),
      );
    }
    return root;
  }

  const providers = Array.isArray(caps.providers) ? caps.providers : [];
  root.appendChild(
    h(
      "p",
      { class: "small muted", id: "remote-capabilities-status" },
      `Capabilities loaded from /api/capabilities · schema v${caps.schema_version} · app ${caps.app_version} · policy ${caps.consent?.policy_version || "unknown"}`,
    ),
  );

  const table = h(
    "div",
    { class: "table-wrap" },
    h(
      "table",
      { class: "data-table" },
      h("thead", {}, h("tr", {}, h("th", {}, "Provider"), h("th", {}, "Status"), h("th", {}, "Reason"), h("th", {}, "Techniques"), h("th", {}, "Disclosure"))),
      h(
        "tbody",
        {},
        providers.map((p) =>
          h(
            "tr",
            {},
            h("td", {}, h("strong", {}, p.label || p.id)),
            h("td", {}, badge(p.available ? "Available" : "Disabled", p.available ? "caution" : "neutral")),
            h("td", { class: "mono small" }, p.reason_code || (p.available ? "available" : "disabled_by_default")),
            h("td", {}, (p.techniques || []).join(", ")),
            h("td", { class: "small" }, p.disclosure || ""),
          ),
        ),
      ),
    ),
  );
  root.appendChild(table);

  if (!caps.remote_enabled) {
    root.appendChild(
      h(
        "div",
        { class: "remote-disabled-note", id: "remote-disabled-note", role: "status" },
        h("strong", {}, "Fail-closed: no remote provider is configured on this server."),
        h(
          "p",
          { class: "small muted" },
          "No image bytes, metadata, hashes, or URLs are sent to any external service. You can continue using the local Blood Wasm checks above with zero network egress.",
        ),
      ),
    );
    root.appendChild(
      h(
        "div",
        { class: "pf-cta-row" },
        h(
          "button",
          {
            type: "button",
            class: "button button-small",
            id: "refresh-capabilities-btn",
            onClick: () => ctx.refreshCapabilities(),
          },
          icon("refresh"),
          "Refresh capabilities",
        ),
      ),
    );
    return root;
  }

  const availableProviders = providers.filter((p) => p.available);
  if (availableProviders.length === 0) {
    root.appendChild(
      h("p", { class: "remote-disabled-note", id: "remote-disabled-note" }, "No provider passed activation gates; remote checks remain fail-closed."),
    );
    return root;
  }

  const selected = new Set(availableProviders.slice(0, 1).map((p) => p.id));
  const providerChecks = availableProviders.map((p) => {
    const cb = h("input", {
      type: "checkbox",
      value: p.id,
      checked: selected.has(p.id),
      onChange: (event) => {
        if (event.target.checked) {
          if (selected.size >= 2) {
            event.target.checked = false;
            setStatus("Select at most 2 remote providers.", "error");
            return;
          }
          selected.add(p.id);
        } else {
          selected.delete(p.id);
        }
      },
    });
    return h("label", { class: "pf-check-row" }, cb, h("span", {}, h("strong", {}, p.label), h("small", {}, p.disclosure || "")));
  });
  const consentPolicyVersion = caps.consent?.policy_version || "unknown";
  const consentText = (caps.consent?.disclosures || []).join(" ");
  const consentCb = h("input", { type: "checkbox", id: "remote-consent-check" });
  const statusEl = h("p", { class: "inline-status", id: "remote-check-status", role: "status", "aria-live": "polite" });
  const resultEl = h("div", { class: "remote-result", id: "remote-result", hidden: true });
  let turnstileToken = "";
  let turnstileWidgetId = null;
  let turnstileLoaded = false;

  function setStatus(msg, tone = "neutral") {
    statusEl.textContent = msg || "";
    statusEl.dataset.tone = tone;
  }

  const turnstileBox = h("div", { id: "turnstile-container", class: "turnstile-container" });
  const prepareBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: "remote-prepare-turnstile",
      hidden: !(caps.turnstile && caps.turnstile.enabled),
      onClick: () => {
        if (!caps.turnstile || !caps.turnstile.enabled || !caps.turnstile.site_key) {
          setStatus("Turnstile is not configured for this server.", "error");
          return;
        }
        loadTurnstile(caps.turnstile.site_key);
      },
    },
    icon("shield"),
    "Prepare Turnstile verification",
  );

  function loadTurnstile(siteKey) {
    if (turnstileLoaded) {
      setStatus("Turnstile widget is already loaded.", "neutral");
      return;
    }
    turnstileLoaded = true;
    setStatus("Loading Cloudflare Turnstile script only after your explicit action…", "neutral");
    const script = h("script", {
      src: "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit",
      async: true,
      defer: true,
      onLoad: () => {
        try {
          if (window.turnstile && typeof window.turnstile.render === "function") {
            turnstileWidgetId = window.turnstile.render(turnstileBox, {
              sitekey: siteKey,
              action: "remote_check",
              callback: (token) => {
                turnstileToken = String(token || "");
                setStatus("Turnstile token received. You can now run the consented remote check.", "ok");
              },
              "expired-callback": () => {
                turnstileToken = "";
                setStatus("Turnstile token expired — verify again.", "caution");
              },
              "error-callback": () => {
                turnstileToken = "";
                setStatus("Turnstile verification failed. Remote check not sent.", "error");
              },
            });
            setStatus("Complete the Turnstile challenge above.", "neutral");
          } else {
            setStatus("Turnstile script loaded but widget API is unavailable.", "error");
          }
        } catch (err) {
          setStatus(err && err.message ? err.message : "Turnstile widget failed to render.", "error");
        }
      },
      onError: () => setStatus("Turnstile script could not be loaded. Remote check remains blocked.", "error"),
    });
    document.head.appendChild(script);
  }

  const runBtn = h(
    "button",
    {
      type: "button",
      class: "button-primary",
      id: "remote-run-btn",
      disabled: true,
      onClick: async () => {
        const ids = Array.from(selected);
        if (ids.length === 0) {
          setStatus("Select at least one available remote provider.", "error");
          return;
        }
        if (!consentCb.checked) {
          setStatus("Explicit consent for the current disclosure is required.", "error");
          return;
        }
        const tsEnabled = Boolean(caps.turnstile && caps.turnstile.enabled);
        if (tsEnabled && !turnstileToken) {
          setStatus("Complete the Turnstile verification first.", "error");
          return;
        }
        const scanId = `spa-${String(Date.now())}`;
        runBtn.disabled = true;
        setStatus("Sending exact image bytes to the selected remote provider(s) with explicit consent…", "caution");
        resultEl.hidden = true;
        clear(resultEl);
        try {
          const headers = {
            "Content-Type": item.mime || (report?.image_info?.mime || "application/octet-stream"),
            "X-Consent-Policy": consentPolicyVersion,
            "X-Scan-Id": scanId,
            "X-Providers": ids.join(","),
          };
          if (tsEnabled) headers["X-Turnstile-Token"] = turnstileToken;
          const response = await fetch("/api/check", {
            method: "POST",
            mode: "same-origin",
            credentials: "same-origin",
            headers,
            body: item.bytes,
          });
          const text = await response.text();
          if (!response.ok) {
            let message = text || `Remote check failed (${response.status})`;
            let code = "";
            try {
              const parsed = JSON.parse(text);
              if (parsed && parsed.message) message = parsed.message;
              if (parsed && parsed.code) code = parsed.code;
            } catch {
              // Keep raw text message.
            }
            resultEl.hidden = false;
            resultEl.append(
              h(
                "div",
                { class: "inline-status", dataset: { tone: "error" } },
                `${code ? `[${code}] ` : ""}${message}`,
              ),
            );
            setStatus("Remote provider check did not complete.", "error");
            return;
          }
          const events = text
            .split("\n")
            .map((line) => line.trim())
            .filter(Boolean)
            .map((line) => {
              try {
                return JSON.parse(line);
              } catch {
                return { type: "raw", text: line };
              }
            });
          resultEl.hidden = false;
          resultEl.append(
            h("h4", {}, `Remote check response (${events.length} NDJSON events)`),
            h(
              "ul",
              { class: "remote-event-list" },
              events.map((ev) => {
                if (ev.type === "check_result") {
                  const res = ev.result || {};
                  return h(
                    "li",
                    {},
                    h("strong", {}, `${res.checker_id || "provider"} · ${res.status || "unknown"}`),
                    ` · ${(res.findings || []).length} findings${res.reason_code ? ` · reason ${res.reason_code}` : ""}`,
                    Array.isArray(res.limitations) && res.limitations.length
                      ? h("ul", {}, res.limitations.map((l) => h("li", { class: "small muted" }, l)))
                      : null,
                  );
                }
                if (ev.type === "complete") {
                  return h("li", {}, h("strong", {}, "Complete"), ` · ${ev.caveat || "Remote check complete."}`);
                }
                return h("li", {}, h("code", {}, ev.type || "event"), ev.message || ev.text || "");
              }),
            ),
            h("p", { class: "small muted" }, "Remote findings are supplementary clues and are never mixed silently into local verdicts without labels."),
          );
          setStatus("Remote provider check completed. Response shown below.", "ok");
        } catch (err) {
          setStatus(err && err.message ? err.message : "Remote check request failed.", "error");
        } finally {
          runBtn.disabled = !consentCb.checked || (Boolean(caps.turnstile && caps.turnstile.enabled) && !turnstileToken);
        }
      },
    },
    icon("shield"),
    "Run consented remote check",
  );

  // When Turnstile is required, run is enabled only after token callback; otherwise after consent.
  const syncRun = () => {
    const tsEnabled = Boolean(caps.turnstile && caps.turnstile.enabled);
    runBtn.disabled = !consentCb.checked || (tsEnabled && !turnstileToken);
  };
  consentCb.addEventListener("change", syncRun);
  const tokenObserver = setInterval(() => {
    if (!root.isConnected) {
      clearInterval(tokenObserver);
      return;
    }
    if (!runBtn.disabled) return;
    const tsEnabled = Boolean(caps.turnstile && caps.turnstile.enabled);
    if (consentCb.checked && (!tsEnabled || turnstileToken)) runBtn.disabled = false;
    if (!consentCb.checked || (tsEnabled && !turnstileToken)) runBtn.disabled = true;
  }, 250);

  root.appendChild(
    h(
      "div",
      { class: "remote-consent", id: "remote-consent" },
      h("h4", {}, "Explicit consent (required before any egress)"),
      h("p", { class: "small muted" }, consentText),
      h("div", { class: "remote-provider-choices" }, ...providerChecks),
      h(
        "label",
        { class: "pf-check-row", for: "remote-consent-check" },
        consentCb,
        h(
          "span",
          {},
          h("strong", {}, `I consent to sending this exact image to the selected provider(s) under policy ${consentPolicyVersion}`),
          h("small", {}, "Local checks stay untouched. Remote checks are optional and may be rate-limited or unavailable."),
        ),
      ),
      caps.turnstile && caps.turnstile.enabled
        ? h(
            "p",
            { class: "small muted" },
            "Cloudflare Turnstile is enabled on this server. Click Prepare Turnstile to load the challenges.cloudflare.com widget only on demand.",
          )
        : null,
      h("div", { class: "pf-cta-row" }, prepareBtn, runBtn),
      turnstileBox,
      statusEl,
      resultEl,
    ),
  );
  return root;
}

export function renderPrivacyTab(container, ctx, item) {
  clear(container);
  const report = item.report || {};
  container.append(
    renderPrivacySummary(report),
    renderScrubber(ctx, item),
    renderSensitiveReveal(ctx, item),
    renderRemotePanel(ctx, item, report),
  );
}
