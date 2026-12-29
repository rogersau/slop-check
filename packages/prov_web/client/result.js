import {
  h,
  clear,
  formatBytes,
  formatNumber,
  humanEnum,
  badge,
  downloadText,
  downloadBytes,
  copyText,
  blobUrlFromBytes,
  setStatus,
  clamp,
} from "./dom.js";
import { icon } from "./icons.js";
import { headlineKindKebab } from "./session.js";
import { renderPrivacyTab } from "./privacy.js";
import { mountForensics } from "./forensics.js";
import { openPosterDrawer, openScreenshotDrawer } from "./drawers.js";
import { mountVisualModelPanel } from "./visual-model.js";

const TABS = [
  { id: "overview", label: "Overview", icon: "image" },
  { id: "verdict", label: "Verdict", icon: "shield" },
  { id: "evidence", label: "Evidence", icon: "microscope" },
  { id: "metadata", label: "Metadata", icon: "file" },
  { id: "privacy", label: "Privacy", icon: "lock" },
  { id: "forensics", label: "Forensic Lab", icon: "sliders" },
];

function caveatBox(text, extraClass = "") {
  return h(
    "div",
    { class: `caveat-box ${extraClass}`.trim(), role: "note" },
    icon("alert"),
    h("p", {}, text || "No detection does not prove an image is human-made."),
  );
}

function card(title, eyebrow, bodyNodes, badgeNode, extraClass = "") {
  return h(
    "section",
    { class: `card ${extraClass}`.trim(), "aria-label": title || eyebrow || "Section" },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        { class: "card-head-copy" },
        eyebrow ? h("span", { class: "eyebrow" }, eyebrow) : null,
        title ? h("h3", { class: "section-title" }, title) : null,
      ),
      badgeNode || null,
    ),
    ...(Array.isArray(bodyNodes) ? bodyNodes : [bodyNodes]),
  );
}

function trustStatusLabel(status) {
  const map = {
    Trusted: "Trusted signer",
    ValidUntrusted: "Valid signature · untrusted signer",
    Invalid: "Invalid signature",
    NotPresent: "No C2PA record present",
    Incomplete: "Incomplete verification",
  };
  return map[status] || humanEnum(status || "Not present");
}

function trustTone(status) {
  if (status === "Trusted") return "ok";
  if (status === "Invalid") return "warn";
  if (status === "ValidUntrusted" || status === "Incomplete") return "caution";
  return "neutral";
}

function renderSignalFusion(fusion) {
  const layers = Array.isArray(fusion.layers) ? fusion.layers : [];
  return card(
    "4-Layer Signal Fusion",
    "How the verdict was assembled",
    [
      h("p", { class: "section-sub" }, `${fusion.title || ""} — ${fusion.subtitle || ""}`),
      Array.isArray(fusion.reasons) && fusion.reasons.length > 0
        ? h("ul", { class: "reason-list" }, fusion.reasons.map((r) => h("li", {}, r)))
        : null,
      h(
        "div",
        { class: "signal-grid" },
        layers.map((layer) =>
          h(
            "article",
            { class: "signal-layer-card", dataset: { layer: layer.id || "", status: String(layer.status || "") } },
            h(
              "div",
              { class: "signal-layer-head" },
              h("h4", {}, layer.title || humanEnum(layer.id || "")),
              badge(layer.badge || humanEnum(layer.status || ""), String(layer.status || "").toLowerCase()),
            ),
            h("p", { class: "signal-layer-summary" }, layer.summary || ""),
            Array.isArray(layer.detail_rows) && layer.detail_rows.length > 0
              ? h(
                  "ul",
                  { class: "detail-row-list" },
                  layer.detail_rows.map((row) =>
                    h(
                      "li",
                      { class: "detail-row", dataset: { tone: String(row.tone || "info").toLowerCase() } },
                      h(
                        "div",
                        { class: "detail-row-head" },
                        h("strong", {}, row.label || ""),
                        row.tech ? h("code", {}, row.tech) : null,
                        h("span", { class: "detail-row-status" }, row.status || ""),
                      ),
                      row.note ? h("p", { class: "small muted" }, row.note) : null,
                    ),
                  ),
                )
              : null,
            Array.isArray(layer.details) && layer.details.length > 0
              ? h(
                  "details",
                  { class: "layer-details" },
                  h("summary", {}, `Layer notes (${layer.details.length})`),
                  h("ul", { class: "small" }, layer.details.map((d) => h("li", {}, d))),
                )
              : null,
            layer.caveat ? h("p", { class: "layer-caveat small muted" }, layer.caveat) : null,
          ),
        ),
      ),
      caveatBox(fusion.caveat),
    ],
    badge(fusion.strength_label || humanEnum(fusion.tier || ""), "neutral"),
  );
}

function renderC2paCard(report, compact = false) {
  const c2pa = report.c2pa_report;
  const trust = c2pa ? c2pa.trust_status : "NotPresent";
  if (!c2pa || !c2pa.manifest_present) {
    return card(
      "C2PA Content Credentials",
      "Signed digital record",
      [
        h("p", { class: "small muted" }, "No C2PA manifest was found in this file. An absent record is not proof of human authorship or AI generation."),
        c2pa && Array.isArray(c2pa.limitations) && c2pa.limitations.length
          ? h("ul", { class: "small muted" }, c2pa.limitations.map((l) => h("li", {}, l)))
          : null,
      ],
      badge("No C2PA record", "neutral"),
      "c2pa-card",
    );
  }
  const sig = c2pa.signature || {};
  const codes = c2pa.validation_codes || { success: [], informational: [], failure: [] };
  const body = [
    h(
      "div",
      { class: "trust-callout", dataset: { tone: trustTone(trust) } },
      icon(trust === "Trusted" ? "shield" : trust === "Invalid" ? "alert" : "info"),
      h(
        "div",
        {},
        h("strong", {}, trustStatusLabel(trust)),
        h(
          "p",
          { class: "small" },
          "A valid signature only proves the record matches these exact bytes. It does not establish trusted identity or prove who created the image — valid signature ≠ trusted identity.",
        ),
      ),
    ),
    h(
      "dl",
      { class: "kv-grid" },
      h("dt", {}, "Active manifest"),
      h("dd", { class: "mono small" }, c2pa.active_label || "Present"),
      h("dt", {}, "Claim generator"),
      h("dd", {}, (c2pa.claim_generators || []).join(", ") || "Not declared"),
      h("dt", {}, "Signer certificate"),
      h("dd", {}, sig.common_name || sig.issuer || "Not available"),
      h("dt", {}, "Signer issuer"),
      h("dd", {}, sig.issuer || "Not available"),
      h("dt", {}, "Signature algorithm"),
      h("dd", {}, sig.alg || "Not reported"),
      h("dt", {}, "Signed at"),
      h("dd", {}, sig.time || "Not reported"),
      h("dt", {}, "Trust snapshot"),
      h(
        "dd",
        {},
        `${report.trust_snapshot?.certificate_count ?? c2pa.trust_snapshot?.certificate_count ?? 0} certificates · ${report.trust_snapshot?.retrieved_at ?? c2pa.trust_snapshot?.retrieved_at ?? "unknown date"}`,
      ),
      c2pa.remote_manifest_referenced
        ? [h("dt", {}, "Remote manifest reference"), h("dd", {}, "Referenced but never fetched (offline only)")]
        : null,
    ),
  ];
  if (!compact) {
    body.push(
      h(
        "div",
        { class: "split-list-grid" },
        h(
          "section",
          {},
          h("h4", {}, "Validation codes"),
          h(
            "div",
            { class: "code-lists" },
            h(
              "div",
              {},
              h("strong", { class: "small" }, `Success (${(codes.success || []).length})`),
              (codes.success || []).length
                ? h("ul", { class: "small mono" }, codes.success.map((c) => h("li", {}, c)))
                : h("p", { class: "small muted" }, "None"),
            ),
            h(
              "div",
              {},
              h("strong", { class: "small" }, `Failure (${(codes.failure || []).length})`),
              (codes.failure || []).length
                ? h("ul", { class: "small mono" }, codes.failure.map((c) => h("li", {}, c)))
                : h("p", { class: "small muted" }, "None"),
            ),
            (codes.informational || []).length
              ? h(
                  "div",
                  {},
                  h("strong", { class: "small" }, `Informational (${codes.informational.length})`),
                  h("ul", { class: "small mono" }, codes.informational.map((c) => h("li", {}, c))),
                )
              : null,
          ),
        ),
        h(
          "section",
          {},
          h("h4", {}, `Signed actions (${(c2pa.actions || []).length})`),
          (c2pa.actions || []).length
            ? h(
                "ul",
                { class: "action-list" },
                c2pa.actions.map((a) =>
                  h(
                    "li",
                    {},
                    h("strong", {}, a.action || "action"),
                    a.ai_related ? badge("AI-related", "ai") : null,
                    h("span", { class: "small muted" }, ` · ${humanEnum(a.scope || "unknown")}${a.software_agent ? ` · ${a.software_agent}` : ""}`),
                  ),
                ),
              )
            : h("p", { class: "small muted" }, "No actions declared."),
        ),
      ),
      h("h4", {}, `Assertions (${(c2pa.assertions || []).length})`),
      (c2pa.assertions || []).length
        ? h(
            "ul",
            { class: "assertion-list" },
            c2pa.assertions.map((a) =>
              h("li", {}, h("strong", {}, a.label || ""), a.kind ? h("span", { class: "small muted" }, ` · ${humanEnum(a.kind)}`) : null, a.summary ? h("span", { class: "small" }, ` — ${a.summary}`) : null),
            ),
          )
        : h("p", { class: "small muted" }, "No assertions listed."),
      (c2pa.ingredients || []).length
        ? [
            h("h4", {}, `Ingredients (${c2pa.ingredients.length})`),
            h(
              "ul",
              { class: "small" },
              c2pa.ingredients.map((ing) =>
                h(
                  "li",
                  {},
                  ing.title || "Untitled ingredient",
                  ing.relationship ? ` · ${ing.relationship}` : "",
                  ing.digital_source_type ? ` · ${ing.digital_source_type}` : "",
                  ing.ai_related ? " · AI-related" : "",
                ),
              ),
            ),
          ]
        : null,
      (c2pa.limitations || []).length
        ? [
            h("h4", {}, "Limitations"),
            h("ul", { class: "small muted" }, c2pa.limitations.map((l) => h("li", {}, l))),
          ]
        : null,
    );
  } else {
    body.push(
      h(
        "p",
        { class: "small muted" },
        `Recorded actions: ${(c2pa.actions || []).length} · Assertions: ${(c2pa.assertions || []).length} · Validation failures: ${(codes.failure || []).length}. Open the Evidence tab for validation codes, assertions, and limitations.`,
      ),
    );
  }
  return card("C2PA Content Credentials", "Signed digital record", body, badge(trustStatusLabel(trust), trustTone(trust)), "c2pa-card");
}

function renderCredentialChecks(report) {
  const checks = report.credential_checks;
  if (!checks || !checks.present) {
    return card(
      "Credential checks",
      "C2PA verification breakdown",
      [h("p", { class: "small muted" }, "No signed credential checks were available for this file.")],
      badge("Not present", "neutral"),
    );
  }
  return card(
    "Credential checks",
    "C2PA verification breakdown",
    [
      h("p", { class: "small muted" }, checks.summary || ""),
      h(
        "ul",
        { class: "credential-check-list" },
        (checks.checks || []).map((c) =>
          h(
            "li",
            { class: "credential-check-item", dataset: { status: String(c.status || "") } },
            h("strong", {}, c.label || humanEnum(c.id || "")),
            badge(humanEnum(c.status || ""), c.status === "Passed" ? "ok" : c.status === "Failed" ? "warn" : "caution"),
            h("p", { class: "small muted" }, c.detail || ""),
          ),
        ),
      ),
    ],
    badge(checks.checks?.some((c) => c.status === "Passed") ? "Checks recorded" : "Incomplete", "neutral"),
  );
}

function renderCameraStory(report) {
  const cam = report.camera_story || {};
  return card(
    cam.title || "Camera story",
    "What the file claims (editable metadata, not proof)",
    [
      cam.subtitle ? h("p", { class: "section-sub" }, cam.subtitle) : null,
      (cam.pills || []).length > 0
        ? h(
            "div",
            { class: "pill-grid" },
            cam.pills.map((p) => h("div", { class: "spec-pill" }, h("span", { class: "spec-pill-label" }, p.label || humanEnum(p.id || "")), h("strong", {}, p.value || ""))),
          )
        : null,
      (cam.consistency_cues || []).length > 0
        ? h(
            "ul",
            { class: "small cue-list" },
            cam.consistency_cues.map((cue) => h("li", { dataset: { tone: String(cue.tone || "").toLowerCase() } }, cue.message || "")),
          )
        : null,
      cam.caveat ? h("p", { class: "small muted" }, cam.caveat) : null,
    ],
    badge(cam.has_camera_story ? "Camera clues found" : "No camera tags", cam.has_camera_story ? "caution" : "neutral"),
  );
}

function renderGeneratorAttribution(report) {
  const gen = report.generator_attribution || {};
  const entries = gen.entries || [];
  const tone = gen.status === "AttributedVerified" ? "ai" : gen.status === "AttributedClue" ? "caution" : gen.status === "UnknownUnmarked" ? "warn" : "neutral";
  return card(
    "Generator attribution",
    "AI tool or generator clues",
    [
      h("p", { class: "section-sub" }, gen.summary || "No AI generator attribution was found."),
      gen.primary_generator
        ? h(
            "dl",
            { class: "kv-grid" },
            h("dt", {}, "Primary generator"),
            h("dd", {}, gen.primary_generator),
            h("dt", {}, "Family"),
            h("dd", {}, gen.primary_family || "Unknown"),
            h("dt", {}, "Status"),
            h("dd", {}, humanEnum(gen.status || "")),
          )
        : null,
      entries.length > 0
        ? h(
            "ul",
            { class: "entry-list" },
            entries.map((e) =>
              h(
                "li",
                {},
                h("strong", {}, e.tool_name || "Generator"),
                e.family ? ` · ${e.family}` : "",
                e.trust_level ? ` · ${humanEnum(e.trust_level)}` : "",
                e.summary ? h("p", { class: "small muted" }, e.summary) : null,
              ),
            ),
          )
        : null,
    ],
    badge(humanEnum(gen.status || "None"), tone),
  );
}

function renderImageJourney(report) {
  const journey = report.image_journey || {};
  const steps = journey.steps || [];
  return card(
    "Image journey",
    "Embedded declarations and unverified clues",
    [
      h("p", { class: "small muted" }, journey.summary || "No journey entries were found."),
      steps.length > 0
        ? h(
            "ol",
            { class: "journey-list" },
            steps.map((step) =>
              h(
                "li",
                { class: "journey-step", dataset: { tone: String(step.tone || "").toLowerCase(), kind: String(step.kind || "") } },
                h("span", { class: "journey-node", "aria-hidden": "true" }),
                h(
                  "div",
                  { class: "journey-card" },
                  h(
                    "div",
                    { class: "journey-head" },
                    h("strong", {}, step.title || ""),
                    badge(humanEnum(step.badge || ""), step.tone === "Verified" ? "ok" : step.tone === "Ai" ? "ai" : step.tone === "Warn" ? "warn" : "caution"),
                  ),
                  h("p", { class: "small" }, step.detail || ""),
                  step.timestamp ? h("span", { class: "mono small muted" }, step.timestamp) : null,
                ),
              ),
            ),
          )
        : h("p", { class: "small muted" }, "No signed actions or file clues were recorded."),
    ],
    badge(journey.has_any_steps ? `${steps.length} entries` : "No entries", "neutral"),
  );
}

function renderFindings(report) {
  const checks = report.checks || [];
  return card(
    "Checks, findings & limitations",
    "Evidence ledger",
    checks.length === 0
      ? [h("p", { class: "small muted" }, "No check results were returned.")]
      : checks.map((chk) =>
          h(
            "section",
            { class: "check-block" },
            h(
              "div",
              { class: "check-block-head" },
              h("h4", {}, chk.checker_id || "checker"),
              badge(humanEnum(chk.status || ""), chk.status === "Completed" ? "ok" : "warn"),
            ),
            (chk.findings || []).length > 0
              ? h(
                  "ul",
                  { class: "finding-list" },
                  chk.findings.map((f) =>
                    h(
                      "li",
                      { class: "finding-item", dataset: { detection: String(f.detection || "").toLowerCase() } },
                      h(
                        "div",
                        { class: "finding-head" },
                        h("strong", {}, humanEnum(f.kind || "finding")),
                        f.technique ? h("code", {}, f.technique) : null,
                        badge(humanEnum(f.detection || ""), f.detection === "Detected" ? (f.ai_related ? "ai" : "caution") : "neutral"),
                        f.validation ? badge(humanEnum(f.validation), f.validation === "Trusted" ? "ok" : f.validation === "Invalid" ? "warn" : "neutral") : null,
                      ),
                      f.summary ? h("p", { class: "small" }, f.summary) : null,
                      f.field_path ? h("span", { class: "mono small muted" }, f.field_path) : null,
                    ),
                  ),
                )
              : h("p", { class: "small muted" }, "No findings from this checker."),
            chk.reason_code ? h("p", { class: "small muted" }, `Reason code: ${chk.reason_code}`) : null,
            (chk.limitations || []).length
              ? h("ul", { class: "small muted limitation-list" }, chk.limitations.map((l) => h("li", {}, l)))
              : null,
          ),
        ),
    badge(`${checks.length} checkers`, "neutral"),
  );
}

function renderPixelForensicsCard(report) {
  const px = report.pixel_forensics;
  if (!px) {
    return card(
      "Pixel & frequency forensics",
      "Deep layer (opt-in)",
      [
        h("p", { class: "small muted" }, "Deep pixel forensics have not been run for this image. Toggle “Run deep pixel forensics” above to re-analyze locally with FLAG_DEEP_FORENSICS=2, or open the Forensic Lab tab for visual maps."),
      ],
      badge("Not run", "neutral"),
    );
  }
  return card(
    "Pixel & frequency forensics",
    "Deep layer (FLAG_DEEP_FORENSICS=2)",
    [
      px.analyzed
        ? h("p", { class: "small muted" }, `Analyzed locally on a ${px.width}×${px.height} derived raster. Original bytes were never modified.`)
        : h("p", { class: "small muted" }, "Pixel forensics were not analyzed for this image."),
      (px.indicators || []).length > 0
        ? h(
            "ul",
            { class: "indicator-list" },
            px.indicators.map((ind) =>
              h(
                "li",
                { class: "indicator-item", dataset: { status: String(ind.status || "") } },
                h("strong", {}, ind.label || ind.id || "Indicator"),
                badge(humanEnum(ind.status || ""), ind.status === "Elevated" ? "warn" : ind.status === "Typical" ? "ok" : "unk"),
                h("p", { class: "small muted" }, ind.summary || ""),
              ),
            ),
          )
        : null,
      h(
        "dl",
        { class: "kv-grid compact-kv" },
        px.ela ? [h("dt", {}, "ELA mean / max"), h("dd", {}, `${Number(px.ela.mean_error).toFixed(3)} / ${Number(px.ela.max_error).toFixed(1)} (Q${px.ela.quality_used})`)] : null,
        px.noise ? [h("dt", {}, "Noise std / block CV"), h("dd", {}, `${Number(px.noise.global_std).toFixed(3)} / ${Number(px.noise.block_cv).toFixed(3)}`)] : null,
        px.fft ? [h("dt", {}, "FFT high-freq / peak"), h("dd", {}, `${Number(px.fft.high_freq_ratio).toFixed(4)} / ${Number(px.fft.peak_ratio).toFixed(4)}`)] : null,
        px.cfa ? [h("dt", {}, "CFA demosaic / green corr"), h("dd", {}, `${Number(px.cfa.demosaic_score).toFixed(3)} / ${Number(px.cfa.green_channel_corr).toFixed(3)}`)] : null,
      ),
      (px.limitations || []).length
        ? h("ul", { class: "small muted" }, px.limitations.map((l) => h("li", {}, l)))
        : null,
    ],
    badge("Deep pixels", "caution"),
  );
}

function renderTechnicalExtras(report) {
  const nodes = [];
  const wm = report.watermark_report;
  if (wm) {
    nodes.push(
      card(
        "Local watermarks & hashes",
        "Watermark decoders and perceptual fingerprints",
        [
          h(
            "dl",
            { class: "kv-grid" },
            h("dt", {}, "Checked decoders"),
            h("dd", {}, (wm.checked || []).map(humanEnum).join(", ") || "None"),
            h("dt", {}, "Watermark hits"),
            h("dd", {}, (wm.hits || []).length > 0 ? `${wm.hits.length} hit(s)` : "No embedded watermark matched"),
            report.perceptual_hashes
              ? [h("dt", {}, "pHash"), h("dd", { class: "mono" }, report.perceptual_hashes.phash)] : null,
            report.perceptual_hashes
              ? [h("dt", {}, "dHash"), h("dd", { class: "mono" }, report.perceptual_hashes.dhash)] : null,
          ),
          (wm.hits || []).length > 0
            ? h(
                "ul",
                { class: "small" },
                wm.hits.map((hit) => h("li", {}, `${humanEnum(hit.technique)} · ${hit.variant || ""} — ${hit.summary || ""}`)),
              )
            : null,
          (wm.limitations || []).length
            ? h("ul", { class: "small muted" }, wm.limitations.map((l) => h("li", {}, l)))
            : null,
        ],
        badge(wm.hits?.length ? "Watermark found" : "No watermark hit", wm.hits?.length ? "ai" : "ok"),
      ),
    );
  }
  const exif = report.exif_thumbnail;
  if (exif) {
    nodes.push(
      card(
        "EXIF embedded thumbnail",
        "Container snapshot check",
        [
          h(
            "dl",
            { class: "kv-grid" },
            h("dt", {}, "Present"),
            h("dd", {}, exif.present ? "Yes" : "No"),
            h("dt", {}, "Verdict"),
            h("dd", {}, humanEnum(exif.verdict || "NotPresent")),
            exif.present
              ? [h("dt", {}, "Dimensions"), h("dd", {}, `${exif.width ?? "?"}×${exif.height ?? "?"} · ${formatBytes(exif.byte_length || 0)}`)] : null,
            exif.present && exif.dhash_distance !== null && exif.dhash_distance !== undefined
              ? [h("dt", {}, "dHash distance"), h("dd", {}, String(exif.dhash_distance))]
              : null,
          ),
          h("p", { class: "small muted" }, exif.summary || ""),
        ],
        badge(exif.present ? humanEnum(exif.verdict || "") : "Not present", exif.verdict === "Matches" ? "ok" : exif.verdict === "Mismatch" ? "warn" : "neutral"),
      ),
    );
  }
  const jpeg = report.jpeg_fingerprint;
  if (jpeg) {
    nodes.push(
      card(
        "JPEG encoding fingerprint",
        "Container & quantization clues",
        [
          h(
            "dl",
            { class: "kv-grid" },
            h("dt", {}, "Estimated quality"),
            h("dd", {}, jpeg.estimated_quality !== null && jpeg.estimated_quality !== undefined ? `~Q${jpeg.estimated_quality}` : "Unknown"),
            h("dt", {}, "Subsampling"),
            h("dd", {}, humanEnum(jpeg.subsampling || "Unknown")),
            h("dt", {}, "Encoder hint"),
            h("dd", {}, humanEnum(jpeg.encoder_hint || "Unknown")),
            h("dt", {}, "Progressive"),
            h("dd", {}, jpeg.is_progressive ? "Yes" : "No"),
            h("dt", {}, "Quantization tables"),
            h("dd", {}, String(jpeg.quant_table_count ?? 0)),
          ),
          (jpeg.notes || []).length
            ? h("ul", { class: "small muted" }, jpeg.notes.map((n) => h("li", {}, n)))
            : null,
        ],
        badge("Editable clue", "neutral"),
      ),
    );
  }
  return nodes;
}

function buildMetadataRows(report) {
  const rows = [];
  const safe = report.forensic_context?.safe_inventory || [];
  safe.forEach((entry, i) => {
    rows.push({
      id: entry.id || `inv-${i}`,
      category: humanEnum(entry.category || "File"),
      label: entry.label || "",
      value: entry.value || "",
      source: entry.source || "",
      redacted: false,
    });
  });
  const entries = report.metadata_summary?.entries || [];
  entries.forEach((entry, i) => {
    rows.push({
      id: `meta-entry-${i}`,
      category: humanEnum(entry.source || "Metadata"),
      label: entry.key || entry.field_path || "Metadata entry",
      value: entry.redacted ? entry.value || "[Redacted for privacy]" : entry.value || "",
      source: humanEnum(entry.source || ""),
      redacted: Boolean(entry.redacted),
    });
  });
  return rows;
}

function renderMetadataTab(container, item) {
  clear(container);
  const report = item.report;
  const rows = buildMetadataRows(report);
  const metaSummary = report.metadata_summary || {};
  const forensics = report.forensic_context || {};
  const copyStatus = h("p", { class: "inline-status", id: "metadata-copy-status", role: "status", "aria-live": "polite" });

  const categories = Array.from(new Set(rows.map((r) => r.category))).sort();
  const searchInput = h("input", {
    type: "search",
    id: "metadata-search",
    placeholder: "Search labels, values, sources…",
    "aria-label": "Search metadata",
  });
  const filterSelect = h(
    "select",
    { id: "metadata-filter", "aria-label": "Filter metadata by category" },
    h("option", { value: "all" }, `All categories (${rows.length})`),
    categories.map((c) => h("option", { value: c }, `${c} (${rows.filter((r) => r.category === c).length})`)),
  );
  const countEl = h("span", { class: "small muted", id: "metadata-count" }, `${rows.length} entries`);
  const tbody = h("tbody");

  function renderRows() {
    const needle = searchInput.value.trim().toLowerCase();
    const activeCat = filterSelect.value;
    const filtered = rows.filter((row) => {
      if (activeCat !== "all" && row.category !== activeCat) return false;
      if (!needle) return true;
      return [row.label, row.value, row.source, row.category].some((part) => String(part).toLowerCase().includes(needle));
    });
    clear(tbody);
    for (const row of filtered) {
      tbody.appendChild(
        h(
          "tr",
          {},
          h("td", {}, h("span", { class: "pill" }, row.category || "Metadata")),
          h("td", {}, h("strong", {}, row.label), row.redacted ? badge("Redacted", "caution") : null),
          h("td", { class: "mono metadata-value" }, row.value),
          h("td", {}, row.source || ""),
          h(
            "td",
            {},
            h(
              "button",
              {
                type: "button",
                class: "button button-small copy-btn",
                disabled: row.redacted || !row.value || row.value === "[Redacted for privacy]",
                title: row.redacted ? "Hidden for privacy — opt-in local reveal is in the Privacy tab" : "Copy value",
                onClick: async () => {
                  const ok = await copyText(row.value);
                  copyStatus.textContent = ok ? `Copied ${row.label}.` : "Clipboard unavailable; select the value manually.";
                  copyStatus.dataset.tone = ok ? "ok" : "error";
                },
              },
              icon("copy"),
              "Copy",
            ),
          ),
        ),
      );
    }
    if (filtered.length === 0) {
      tbody.appendChild(h("tr", {}, h("td", { colspan: "5", class: "muted" }, "No metadata entries match your filter.")));
    }
    countEl.textContent = `${filtered.length} of ${rows.length} entries`;
  }

  searchInput.addEventListener("input", renderRows);
  filterSelect.addEventListener("change", renderRows);
  renderRows();

  const metadataTableCard = card(
    "File & metadata table",
    "Searchable, filterable, copyable",
    [
      h(
        "div",
        { class: "metadata-flags" },
        badge(`GPS: ${forensics.has_gps || metaSummary.has_gps ? "present (hidden)" : "none found"}`, metaSummary.has_gps ? "caution" : "ok"),
        badge(`Personal info: ${forensics.has_pii || metaSummary.has_personal_info ? "present (hidden)" : "none found"}`, metaSummary.has_personal_info ? "caution" : "ok"),
        badge(`Prompts redacted: ${metaSummary.redacted_prompt_count ?? forensics.redacted_prompt_count ?? 0}`, (metaSummary.redacted_prompt_count ?? 0) > 0 ? "caution" : "neutral"),
        badge(`Total metadata read: ${formatBytes(metaSummary.total_bytes_read || 0)}`, "neutral"),
      ),
      h(
        "div",
        { class: "metadata-controls" },
        h("div", { class: "field-grow" }, searchInput),
        filterSelect,
        countEl,
      ),
      copyStatus,
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          { class: "data-table metadata-table" },
          h(
            "thead",
            {},
            h("tr", {}, h("th", {}, "Category"), h("th", {}, "Label"), h("th", {}, "Value"), h("th", {}, "Source"), h("th", {}, "Copy")),
          ),
          tbody,
        ),
      ),
      (metaSummary.rule_matches || []).length > 0
        ? h(
            "section",
            { class: "metadata-rules" },
            h("h4", {}, `Metadata rule matches (${metaSummary.rule_matches.length})`),
            h(
              "ul",
              { class: "small" },
              metaSummary.rule_matches.map((m) =>
                h("li", {}, h("strong", {}, m.title || m.rule_id), m.tool_name ? ` · ${m.tool_name}` : "", ` — ${m.summary || m.field_path || ""}`),
              ),
            ),
          )
        : null,
      (metaSummary.entries || []).some((e) => e.redacted)
        ? h("p", { class: "small muted" }, "Redacted metadata values can only be decoded locally via the explicit opt-in reveal in the Privacy tab.")
        : null,
    ],
    badge(`${rows.length} entries`, "neutral"),
    "metadata-card",
  );

  const cs = report.container_structure;
  const containerNodes = [];
  if (cs) {
    containerNodes.push(
      h(
        "dl",
        { class: "kv-grid compact-kv" },
        h("dt", {}, "Format"),
        h("dd", {}, humanEnum(cs.format || "Unknown")),
        h("dt", {}, "Total bytes"),
        h("dd", {}, formatBytes(cs.total_bytes || 0)),
        h("dt", {}, "Segments"),
        h("dd", {}, `${cs.segments?.length || 0} of ${cs.total_segment_count || cs.segments?.length || 0}${cs.truncated ? " (truncated)" : ""}`),
        h("dt", {}, "C2PA marker"),
        h("dd", {}, cs.has_c2pa_marker ? "Present" : "Absent"),
        h("dt", {}, "Trailing bytes"),
        h("dd", {}, formatBytes(cs.trailing_bytes || 0)),
      ),
      h(
        "ol",
        { class: "container-tree", "aria-label": "Container segment tree" },
        (cs.segments || []).map((seg, idx) =>
          h(
            "li",
            { class: "container-node", dataset: { kind: String(seg.kind || "Unknown").toLowerCase() } },
            h("span", { class: "container-offset mono" }, `0x${Number(seg.offset || 0).toString(16).toUpperCase().padStart(6, "0")}`),
            h("span", { class: "container-tag mono" }, seg.tag || `#${idx}`),
            h("span", { class: "container-kind" }, humanEnum(seg.kind || "")),
            h("span", { class: "container-label" }, seg.label || ""),
            h("span", { class: "container-length mono" }, `${formatNumber(seg.length || 0)} B`),
            seg.detail ? h("span", { class: "container-detail small muted" }, seg.detail) : null,
          ),
        ),
      ),
      (cs.limitations || []).length
        ? h("ul", { class: "small muted" }, cs.limitations.map((l) => h("li", {}, l)))
        : null,
    );
  } else {
    containerNodes.push(h("p", { class: "small muted" }, "Container structure was not reported."));
  }
  const containerCard = card(
    "Container tree",
    "Original file byte layout",
    containerNodes,
    badge(cs ? `${cs.segments?.length || 0} segments` : "Unavailable", "neutral"),
  );

  container.append(
    metadataTableCard,
    containerCard,
    ...renderTechnicalExtras(report),
    renderPixelForensicsCard(report),
  );
}

async function exportVerdictPng(ctx, item, statusEl) {
  const svg = ctx.wasm.verdictCardSvg(item.bytes);
  const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Verdict card SVG could not be rendered to canvas."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = 1200;
    canvas.height = 630;
    const c2d = canvas.getContext("2d");
    if (!c2d) throw new Error("Canvas 2D is unavailable for PNG export.");
    c2d.fillStyle = "#ffffff";
    c2d.fillRect(0, 0, canvas.width, canvas.height);
    c2d.drawImage(img, 0, 0, 1200, 630);
    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!pngBlob) throw new Error("PNG encoding failed.");
    const pngBytes = new Uint8Array(await pngBlob.arrayBuffer());
    downloadBytes(pngBytes, "verdict-card.png", "image/png");
    setStatus(statusEl, "Downloaded verdict-card.png (1200×630 canvas export from prov_wasm_verdict_card_svg).", "ok");
  } finally {
    URL.revokeObjectURL(url);
  }
}

function buildSummaryText(report) {
  const lines = [];
  lines.push(`Slop Check — Provenance Facts summary`);
  lines.push(`Headline: ${report.headline?.title || ""}`);
  lines.push(`Detail: ${report.headline?.detail || ""}`);
  lines.push(`Caveat: ${report.headline?.caveat || report.caveat || ""}`);
  const info = report.image_info || {};
  lines.push(`File: ${humanEnum(info.format || "unknown")} · ${info.width || "?"}×${info.height || "?"} px · ${formatBytes(info.bytes || 0)}`);
  lines.push(`SHA-256: ${report.sha256 || ""}`);
  if (report.c2pa_report) {
    lines.push(`C2PA: ${trustStatusLabel(report.c2pa_report.trust_status)} (validation is not trusted identity)`);
  }
  if (report.signal_fusion) {
    lines.push(`Signal fusion: ${report.signal_fusion.title || ""} — ${report.signal_fusion.strength_label || humanEnum(report.signal_fusion.tier || "")}`);
    for (const layer of report.signal_fusion.layers || []) {
      lines.push(`- ${layer.title}: ${layer.badge} — ${layer.summary}`);
    }
  }
  if (report.privacy_summary) {
    lines.push(`Privacy: ${report.privacy_summary.title || ""} (${humanEnum(report.privacy_summary.risk_level || "")})`);
  }
  return lines.join("\n");
}

function renderExportsCard(ctx, item, statusEl) {
  const flags = item.deep ? 2 : 0;
  const mkBtn = (id, label, handler, primary = false) =>
    h(
      "button",
      {
        type: "button",
        class: primary ? "button-primary" : "button",
        id,
        onClick: async () => {
          try {
            await handler();
          } catch (err) {
            setStatus(statusEl, err && err.message ? err.message : "Export failed.", "error");
          }
        },
      },
      icon("download"),
      label,
    );

  return card(
    "Exports & verdict card",
    "Generated locally in Blood Wasm",
    [
      h(
        "p",
        { class: "small muted" },
        "Exports use the exact received bytes, exclude raw GPS/prompts/filenames, and never leave your device.",
      ),
      h(
        "div",
        { class: "export-button-grid" },
        mkBtn("export-svg-btn", "Export Verdict Card SVG", () => {
          const svg = ctx.wasm.verdictCardSvg(item.bytes);
          downloadText(svg, "verdict-card.svg", "image/svg+xml;charset=utf-8");
          setStatus(statusEl, "Downloaded verdict-card.svg from prov_wasm_verdict_card_svg.", "ok");
        }, true),
        mkBtn("export-png-btn", "Export Verdict Card PNG", () => exportVerdictPng(ctx, item, statusEl)),
        mkBtn("export-json-btn", "Export JSON", () => {
          downloadText(JSON.stringify(item.report, null, 2) + "\n", "provenance-report.json", "application/json;charset=utf-8");
          setStatus(statusEl, "Downloaded provenance-report.json (sanitised report).", "ok");
        }),
        mkBtn("export-md-btn", "Export Markdown", () => {
          const md = ctx.wasm.exportMarkdown(item.bytes, flags);
          downloadText(md, "provenance-report.md", "text/markdown;charset=utf-8");
          setStatus(statusEl, "Downloaded provenance-report.md from prov_wasm_export_markdown.", "ok");
        }),
        mkBtn("export-html-btn", "Export Printable HTML", () => {
          const htmlOut = ctx.wasm.exportPrintableHtml(item.bytes, flags);
          downloadText(htmlOut, "provenance-report.html", "text/html;charset=utf-8");
          setStatus(statusEl, "Downloaded provenance-report.html from prov_wasm_export_printable_html.", "ok");
        }),
        mkBtn("copy-summary-btn", "Copy Summary", async () => {
          const ok = await copyText(buildSummaryText(item.report));
          setStatus(statusEl, ok ? "Copied plain-text summary to clipboard." : "Clipboard unavailable; use Export JSON or Markdown instead.", ok ? "ok" : "error");
        }),
      ),
      statusEl,
      h(
        "div",
        { class: "verdict-card-preview-wrap" },
        h(
          "p",
          { class: "small muted" },
          "Verdict Card: 1200×630 Swiss specimen SVG / canvas PNG generated by prov_wasm_verdict_card_svg.",
        ),
      ),
    ],
    badge("SVG · PNG · JSON · MD · HTML", "neutral"),
  );
}

function renderVerdictTab(container, ctx, item) {
  clear(container);
  const report = item.report;
  const exportStatus = h("p", { class: "inline-status", id: "export-status", role: "status", "aria-live": "polite" });
  container.append(
    h(
      "section",
      { class: "card verdict-detail-card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          { class: "card-head-copy" },
          h("span", { class: "eyebrow" }, "Headline verdict"),
          h("h3", { class: "section-title" }, report.headline.title || "Verdict"),
          h("p", { class: "section-sub" }, report.headline.detail || ""),
        ),
        badge(humanEnum(report.headline.tone || ""), String(report.headline.tone || "").toLowerCase()),
      ),
      caveatBox(report.headline.caveat || report.caveat),
      h(
        "dl",
        { class: "kv-grid" },
        h("dt", {}, "Verdict kind"),
        h("dd", {}, humanEnum(report.headline.kind || "")),
        h("dt", {}, "Coverage completed"),
        h("dd", {}, (report.headline.coverage?.completed || []).join(", ") || "None"),
        h("dt", {}, "Unavailable"),
        h("dd", {}, (report.headline.coverage?.unavailable || []).join(", ") || "None"),
        h("dt", {}, "Failed"),
        h("dd", {}, (report.headline.coverage?.failed || []).join(", ") || "None"),
        h("dt", {}, "Skipped"),
        h("dd", {}, (report.headline.coverage?.skipped || []).join(", ") || "None"),
      ),
    ),
    renderExportsCard(ctx, item, exportStatus),
    renderSignalFusion(report.signal_fusion || {}),
  );
}

function renderOverviewTab(container, ctx, item) {
  clear(container);
  const report = item.report;
  const topGrid = h(
    "div",
    { class: "overview-grid" },
    renderC2paCard(report, true),
    renderCredentialChecks(report),
    renderCameraStory(report),
    renderGeneratorAttribution(report),
    renderImageJourney(report),
    renderPixelForensicsCard(report),
  );
  container.append(
    renderSignalFusion(report.signal_fusion || {}),
    topGrid,
    renderFindings(report),
  );
}

function renderEvidenceTab(container, ctx, item) {
  clear(container);
  const report = item.report;
  container.append(
    renderC2paCard(report, false),
    renderCredentialChecks(report),
    renderCameraStory(report),
    renderGeneratorAttribution(report),
    renderImageJourney(report),
    renderFindings(report),
    renderPixelForensicsCard(report),
    ...renderTechnicalExtras(report),
  );
}

function renderTabContent(container, ctx, item, tabId, setForensicsHandle) {
  if (tabId === "overview") renderOverviewTab(container, ctx, item);
  else if (tabId === "verdict") renderVerdictTab(container, ctx, item);
  else if (tabId === "evidence") renderEvidenceTab(container, ctx, item);
  else if (tabId === "metadata") renderMetadataTab(container, item);
  else if (tabId === "privacy") renderPrivacyTab(container, ctx, item);
  else if (tabId === "forensics") {
    clear(container);
    setForensicsHandle(mountForensics(container, item, ctx));
  }
}

export function renderResultView(container, ctx, item) {
  clear(container);
  const report = item.report;
  if (!report) {
    container.appendChild(
      h(
        "section",
        { class: "card" },
        h("h2", { class: "section-title" }, item.status === "error" ? "Image could not be inspected" : "Inspecting image locally…"),
        h("p", { class: "section-sub" }, item.error || "Running pure-Blood Wasm checks in your browser. No bytes leave this device."),
      ),
    );
    return { destroy() {} };
  }
  const info = report.image_info || {};
  let activeTab = TABS.some((t) => t.id === item.uiTab) ? item.uiTab : "overview";
  let forensicsHandle = null;
  let destroyed = false;

  function destroyForensics() {
    if (forensicsHandle) {
      try {
        forensicsHandle.destroy();
      } catch {
        // Ignore cleanup failures.
      }
      forensicsHandle = null;
    }
  }

  const tabPanel = h("div", { class: "workbench-panel", id: "workbench-panel", role: "tabpanel" });
  const tabButtons = new Map();

  function setTab(tabId) {
    if (!TABS.some((t) => t.id === tabId)) return;
    destroyForensics();
    activeTab = tabId;
    item.uiTab = tabId;
    for (const [id, btn] of tabButtons) {
      btn.setAttribute("aria-selected", id === tabId ? "true" : "false");
      btn.setAttribute("aria-pressed", id === tabId ? "true" : "false");
    }
    renderTabContent(tabPanel, ctx, item, tabId, (handle) => {
      forensicsHandle = handle;
    });
  }

  const tabList = h(
    "div",
    { class: "workbench-tabs", role: "tablist", "aria-label": "Result sections" },
    TABS.map((tab) => {
      const btn = h(
        "button",
        {
          type: "button",
          class: "workbench-tab",
          role: "tab",
          id: `tab-${tab.id}`,
          dataset: { tab: tab.id },
          "aria-selected": activeTab === tab.id ? "true" : "false",
          "aria-pressed": activeTab === tab.id ? "true" : "false",
          "aria-controls": "workbench-panel",
          onClick: () => setTab(tab.id),
        },
        icon(tab.icon),
        h("span", {}, tab.label),
      );
      tabButtons.set(tab.id, btn);
      return btn;
    }),
  );

  const tone = String(report.headline.tone || "Neutral").toLowerCase();
  const kindKebab = headlineKindKebab(report.headline.kind || "Incomplete");
  const caveatText = report.headline.caveat || report.caveat || "No detection does not prove an image is human-made.";

  const previewImg = item.previewUrl
    ? h("img", { src: item.previewUrl, alt: `Preview of ${item.label}`, class: "specimen-img", decoding: "async" })
    : h("div", { class: "specimen-missing" }, "Preview unavailable");

  const deepCheckbox = h("input", {
    type: "checkbox",
    id: "deep-forensics-toggle",
    checked: Boolean(item.deep),
    onChange: (event) => {
      const deep = Boolean(event.target.checked);
      ctx.rerunInspect(item.id, { deep });
    },
  });

  const header = h(
    "section",
    { class: "result-region", id: "result-region", tabindex: "-1" },
    h(
      "div",
      { class: "result-grid" },
      h(
        "aside",
        { class: "specimen-card" },
        h(
          "figure",
          { class: "specimen-photo-wrap" },
          previewImg,
          h(
            "figcaption",
            { class: "specimen-caption" },
            h("strong", {}, item.label),
            h(
              "span",
              { class: "small muted" },
              `${humanEnum(info.format || "image")} · ${formatNumber(info.width || 0)} × ${formatNumber(info.height || 0)} px · ${formatBytes(info.bytes || item.bytes.length)}`,
            ),
          ),
        ),
        h(
          "p",
          { class: "small muted specimen-note" },
          "Exact received bytes preserved · preview transformations never feed detectors",
        ),
        h(
          "dl",
          { class: "kv-grid compact-kv" },
          h("dt", {}, "Source"),
          h("dd", {}, item.sourceKind === "paste" ? "Pasted image" : item.sourceKind === "url" ? "Downloaded from a link" : item.sourceKind === "rectified" ? "Rectified poster PNG" : item.sourceKind === "crop" ? "Cropped screenshot PNG" : "Your file"),
          h("dt", {}, "SHA-256"),
          h("dd", { class: "mono small sha-line" }, report.sha256 || ""),
          h("dt", {}, "Deep forensics"),
          h("dd", {}, item.deep ? "Completed (FLAG_DEEP_FORENSICS=2)" : "Not run yet"),
        ),
      ),
      h(
        "section",
        { class: "verdict-sheet", dataset: { tone, kind: kindKebab } },
        h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
        h(
          "div",
          { class: "verdict-kicker-row" },
          h("span", { class: "eyebrow" }, "Slop Check · Provenance Facts"),
          h(
            "span",
            { class: "verdict-pill", dataset: { kind: kindKebab, tone } },
            h("span", { class: "verdict-dot", dataset: { kind: kindKebab }, "aria-hidden": "true" }),
            humanEnum(report.headline.kind || "Verdict"),
          ),
        ),
        h("h2", { class: "verdict-title", id: "verdict-title" }, report.headline.title || "Verdict"),
        h("p", { class: "verdict-detail", id: "verdict-detail" }, report.headline.detail || ""),
        caveatBox(caveatText, "caveat-primary"),
        h(
          "div",
          { class: "verdict-facts" },
          h("span", {}, h("strong", {}, "Signal fusion: "), report.signal_fusion?.title || "—"),
          h("span", {}, h("strong", {}, "Privacy: "), report.privacy_summary?.title || "—"),
          h("span", {}, h("strong", {}, "C2PA: "), report.c2pa_report ? trustStatusLabel(report.c2pa_report.trust_status) : "Not present"),
        ),
        h(
          "div",
          { class: "verdict-tools" },
          h(
            "label",
            { class: "pf-check-row deep-toggle", for: "deep-forensics-toggle" },
            deepCheckbox,
            h(
              "span",
              {},
              h("strong", {}, "Run deep pixel forensics"),
              h("small", {}, "Re-analyzes locally with FLAG_DEEP_FORENSICS=2 for ELA, SRM noise, 2D FFT, CFA, recapture & screenshot clues."),
            ),
          ),
          h(
            "div",
            { class: "tool-button-row" },
            h(
              "button",
              {
                type: "button",
                class: "button button-small",
                id: "open-poster-drawer",
                onClick: () => openPosterDrawer(ctx, item),
              },
              icon("crop"),
              "Poster Perspective Rectify",
            ),
            h(
              "button",
              {
                type: "button",
                class: "button button-small",
                id: "open-screenshot-drawer",
                onClick: () => openScreenshotDrawer(ctx, item),
              },
              icon("scan"),
              "Screenshot Crop",
            ),
          ),
        ),
        h("div", { class: "pf-rule-xl", "aria-hidden": "true" }),
      ),
    ),
    tabList,
    tabPanel,
  );

  container.appendChild(header);
  const visualHandle = mountVisualModelPanel(container, ctx, item);
  header.insertBefore(visualHandle.el, tabList);
  setTab(activeTab);

  return {
    destroy() {
      destroyed = true;
      destroyForensics();
      if (visualHandle) {
        try {
          visualHandle.destroy();
        } catch {
          // Ignore cleanup failures.
        }
      }
    },
  };
}
