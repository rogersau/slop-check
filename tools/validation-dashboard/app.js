(() => {
  "use strict";

  const state = {
    offline: false,
    latest: null,
    history: [],
    runState: { running: false, mode: null, steps: {} },
    logs: [],
    selectedSuite: null,
    selectedTransformCell: null,
    selectedBenchmarkModelId: null,
    expandedCoverageIds: new Set(),
    showAllCerts: false,
    filters: {
      container: "All",
      layer: "All",
      status: "All",
      search: "",
    },
  };

  function esc(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtMs(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "—";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    return `${(ms / 1000).toFixed(1)} s`;
  }

  function fmtBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
  }

  function fmtShortTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return d.toISOString().slice(5, 16).replace("T", " ");
  }

  function statusPillClass(status) {
    const s = String(status || "").toLowerCase();
    if (s === "passed" || s === "pass" || s === "verified" || s === "active" || s === "recommended")
      return "pill-pass";
    if (s === "synthetic" || s === "partial_pass" || s === "local_dev_only" || s === "baseline")
      return "pill-info";
    if (s === "optional_cached" || s === "warn" || s === "running" || s === "experimental")
      return "pill-warn";
    if (s === "failed" || s === "fail" || s === "rejected") return "pill-fail";
    if (s === "blocked_deferred" || s === "disabled" || s === "deferred") return "pill-violet";
    return "pill-muted";
  }

  function suiteStatusLabel(status) {
    switch (status) {
      case "passed":
        return "Passed";
      case "failed":
        return "Failed";
      case "not_run":
        return "Not Run";
      case "not_present":
        return "Pending";
      case "running":
        return "Running";
      default:
        return String(status || "Unknown");
    }
  }

  // Theme management
  function initTheme() {
    const saved = (() => {
      try {
        return localStorage.getItem("sc-val-theme");
      } catch {
        return null;
      }
    })();
    const prefersLight =
      window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
    const theme = saved === "light" || saved === "dark" ? saved : prefersLight ? "light" : "dark";
    applyTheme(theme);

    const btn = document.getElementById("btn-theme");
    if (btn) {
      btn.addEventListener("click", () => {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(next);
        try {
          localStorage.setItem("sc-val-theme", next);
        } catch {
          // ignore storage failure in private/file modes
        }
      });
    }
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const btn = document.getElementById("btn-theme");
    if (btn) {
      btn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    }
  }

  // Logs drawer
  function renderLogs() {
    const countEl = document.getElementById("log-count");
    const logEl = document.getElementById("console-log");
    const stepsEl = document.getElementById("console-steps");
    if (countEl) countEl.textContent = String(state.logs.length);
    if (logEl) {
      if (state.logs.length === 0) {
        logEl.textContent = state.offline
          ? "Offline static snapshot — live run logs are only captured when running via `pnpm validate:dashboard`."
          : "No live logs captured in this session yet. Click Run Quick Check or Run Full Suite.";
      } else {
        logEl.textContent = state.logs
          .map((e) => `[${e.ts.slice(11, 19)}] [${e.stream}] ${e.line}`)
          .join("\n");
        logEl.scrollTop = logEl.scrollHeight;
      }
    }
    if (stepsEl) {
      const entries = Object.entries(state.runState.steps || {});
      stepsEl.innerHTML = entries
        .map(([key, info]) => {
          const st = info.status || "running";
          return `<span class="pill ${statusPillClass(st)}">${esc(key)}: ${esc(st)}</span>`;
        })
        .join("");
    }
  }

  function setLogsDrawerOpen(open) {
    const drawer = document.getElementById("console-drawer");
    const btn = document.getElementById("btn-toggle-logs");
    if (!drawer || !btn) return;
    drawer.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function updateRunControls() {
    const btnQuick = document.getElementById("btn-run-quick");
    const btnFull = document.getElementById("btn-run-full");
    const dot = document.getElementById("live-dot");
    const text = document.getElementById("live-status-text");
    const modeBadge = document.getElementById("mode-badge");

    if (modeBadge) modeBadge.hidden = !state.offline;

    if (state.offline) {
      if (btnQuick) {
        btnQuick.disabled = true;
        btnQuick.title = "Start local server (`pnpm validate:dashboard`) to trigger runs.";
      }
      if (btnFull) {
        btnFull.disabled = true;
        btnFull.title = "Start local server (`pnpm validate:dashboard`) to trigger runs.";
      }
      if (dot) dot.className = "status-dot offline";
      if (text) text.textContent = "Offline Snapshot";
      return;
    }

    const busy = Boolean(state.runState.running);
    if (btnQuick) btnQuick.disabled = busy;
    if (btnFull) btnFull.disabled = busy;
    if (dot) {
      dot.className = busy
        ? "status-dot running"
        : state.runState.lastExitCode && state.runState.lastExitCode !== 0
          ? "status-dot error"
          : "status-dot";
    }
    if (text) {
      if (busy) {
        const step = state.runState.currentStep ? ` (${state.runState.currentStep})` : "";
        text.textContent = `Running --${state.runState.mode || "quick"}${step}`;
      } else {
        text.textContent = "Live Server Ready";
      }
    }
  }

  // Render Panel 1: Executive Overview
  function renderOverview(snap) {
    const metaEl = document.getElementById("run-meta");
    if (metaEl) {
      const dirty = snap.git?.dirty ? " · uncommitted changes" : "";
      metaEl.textContent = `Mode: --${snap.mode} · Snapshot: ${fmtTime(snap.generatedAt)} · Git: ${snap.git?.branch || "?"}@${snap.git?.commit || "?"}${dirty} · Duration: ${fmtMs(snap.durationMs)}`;
    }

    const caveatEl = document.getElementById("caveat-text");
    if (caveatEl && Array.isArray(snap.caveats) && snap.caveats.length > 0) {
      caveatEl.textContent = snap.caveats.slice(0, 2).join(" ");
    }

    const overviewMeta = document.getElementById("overview-meta-pills");
    if (overviewMeta) {
      const overallLabel =
        snap.overview.overallStatus === "pass"
          ? "All Suites Passed"
          : snap.overview.overallStatus === "partial_pass"
            ? "Executed Suites Passed (--quick)"
            : "Failures Detected";
      overviewMeta.innerHTML = `
        <span class="pill ${statusPillClass(snap.overview.overallStatus)}">${esc(overallLabel)}</span>
        <span class="pill">Suites run: ${snap.overview.suitesCompleted} / ${snap.overview.suitesTotal}</span>
        <span class="pill ${snap.overview.buildIsolated ? "pill-pass" : "pill-fail"}">${snap.overview.buildIsolated ? "dist/ Isolated" : "dist/ Leak Detected"}</span>
      `;
    }

    // SVG Ring
    const ringEl = document.getElementById("hero-pass-ring");
    if (ringEl) {
      const pct = Number(snap.overview.passRatePct ?? 0);
      const r = 56;
      const circ = 2 * Math.PI * r;
      const offset = circ * (1 - Math.max(0, Math.min(100, pct)) / 100);
      const stroke =
        snap.overview.failedAssertions > 0
          ? "var(--fail)"
          : snap.overview.overallStatus === "pass"
            ? "var(--pass)"
            : "var(--info)";

      ringEl.innerHTML = `
        <div class="ring-wrap" role="img" aria-label="Executed assertion pass rate ${esc(pct)} percent">
          <svg viewBox="0 0 140 140">
            <circle cx="70" cy="70" r="${r}" fill="none" stroke="var(--border)" stroke-width="11" />
            <circle
              cx="70"
              cy="70"
              r="${r}"
              fill="none"
              stroke="${stroke}"
              stroke-width="11"
              stroke-linecap="round"
              stroke-dasharray="${circ.toFixed(2)}"
              stroke-dashoffset="${offset.toFixed(2)}"
            />
          </svg>
          <div class="ring-center">
            <span class="ring-pct">${esc(pct.toFixed(1))}%</span>
            <span class="ring-sub">Assertions</span>
          </div>
        </div>
        <p class="hero-caption">
          Suite verification pass rate across executed local checks (never an authorship probability).
        </p>
        <div class="hero-stats-row">
          <div class="hero-stat">
            <strong class="text-pass">${esc(snap.overview.passedAssertions)}</strong>
            <span>Passed</span>
          </div>
          <div class="hero-stat">
            <strong class="${snap.overview.failedAssertions > 0 ? "text-fail" : ""}">${esc(snap.overview.failedAssertions)}</strong>
            <span>Failed</span>
          </div>
          <div class="hero-stat">
            <strong>${esc(snap.overview.skippedAssertions)}</strong>
            <span>Skipped</span>
          </div>
        </div>
      `;
    }

    // 8 Suite KPI Cards
    const s = snap.suites;
    const cards = [
      {
        key: "unit",
        title: "Unit Tests",
        status: s.unit.status,
        value: `${s.unit.passed}/${s.unit.total}`,
        sub: `${s.unit.files} test files · ${fmtMs(s.unit.durationMs)}`,
      },
      {
        key: "workers",
        title: "Worker Tests",
        status: s.workers.status,
        value: `${s.workers.passed}/${s.workers.total}`,
        sub: `${s.workers.files} workerd specs · ${fmtMs(s.workers.durationMs)}`,
      },
      {
        key: "e2e",
        title: "E2E Browser",
        status: s.e2e.status,
        value: s.e2e.total > 0 ? `${s.e2e.passed}/${s.e2e.total}` : "Not Run",
        sub:
          s.e2e.total > 0
            ? `${s.e2e.files} Chromium specs · ${fmtMs(s.e2e.durationMs)}`
            : "Run --full for Chromium E2E",
      },
      {
        key: "preview",
        title: "Preview Smoke",
        status: s.preview.status,
        value: s.preview.total > 0 ? `${s.preview.passed}/${s.preview.total}` : "Not Run",
        sub:
          s.preview.total > 0
            ? `Built Worker + CSP · ${fmtMs(s.preview.durationMs)}`
            : "Run --full for built preview smoke",
      },
      {
        key: "fuzz",
        title: "Parser Fuzz",
        status: s.fuzz.status,
        value: s.fuzz.total > 0 ? `${s.fuzz.passed}/${s.fuzz.total}` : "Pending",
        sub:
          s.fuzz.total > 0
            ? `fuzz.test.ts · ${fmtMs(s.fuzz.durationMs)}`
            : "Awaiting src/analysis/fuzz.test.ts",
      },
      {
        key: "corpus",
        title: "Fixture Corpus",
        status: s.corpus.status,
        value: `${s.corpus.passed}/${s.corpus.total}`,
        sub: `${s.corpus.falsePositives} FP · ${s.corpus.redactionLeaks} leaks · ${s.corpus.source}`,
      },
      {
        key: "transforms",
        title: "Transform Survival",
        status: s.transforms.status,
        value: s.transforms.survivalPct !== null ? `${s.transforms.survivalPct}%` : "Not Run",
        sub:
          s.transforms.total > 0
            ? `${s.transforms.passed}/${s.transforms.total} matrix cells`
            : "Run --full or validate:transforms",
      },
      {
        key: "buildIsolation",
        title: "Build Isolation",
        status: s.buildIsolation.status,
        value: `${s.buildIsolation.passed}/${s.buildIsolation.total}`,
        sub: `${s.buildIsolation.distStats?.totalFiles ?? 0} dist files · ${fmtBytes(s.buildIsolation.distStats?.totalBytes ?? 0)}`,
      },
    ];

    const grid = document.getElementById("suite-kpi-grid");
    if (grid) {
      grid.innerHTML = cards
        .map(
          (card) => `
          <button
            type="button"
            class="kpi-card ${state.selectedSuite === card.key ? "active" : ""}"
            data-suite-key="${esc(card.key)}"
          >
            <div class="kpi-top">
              <span class="kpi-title">${esc(card.title)}</span>
              <span class="pill ${statusPillClass(card.status)}">${esc(suiteStatusLabel(card.status))}</span>
            </div>
            <div class="kpi-value">${esc(card.value)}</div>
            <div class="kpi-sub">${esc(card.sub)}</div>
          </button>
        `,
        )
        .join("");

      grid.querySelectorAll(".kpi-card").forEach((el) => {
        el.addEventListener("click", () => {
          const key = el.getAttribute("data-suite-key");
          state.selectedSuite = state.selectedSuite === key ? null : key;
          renderOverview(snap);
        });
      });
    }

    renderSuiteDetail(snap);
  }

  function renderSuiteDetail(snap) {
    const drawer = document.getElementById("suite-detail-drawer");
    if (!drawer) return;
    if (!state.selectedSuite) {
      drawer.hidden = true;
      drawer.innerHTML = "";
      return;
    }

    const key = state.selectedSuite;
    const suite = snap.suites[key];
    drawer.hidden = false;

    if (key === "buildIsolation") {
      const checksHtml = (suite.checks || [])
        .map(
          (c) => `
          <div class="detail-item">
            <span><strong>${esc(c.label)}</strong><br/><span class="text-dim">${esc(c.detail)}</span></span>
            <span class="pill ${c.passed ? "pill-pass" : "pill-fail"}">${c.passed ? "Pass" : "Fail"}</span>
          </div>
        `,
        )
        .join("");
      drawer.innerHTML = `
        <div class="panel-header detail-header">
          <strong>Build Isolation Breakdown (${esc(suite.filesChecked)} dist files scanned)</strong>
          <span class="mono detail-meta-sm">
            Client JS: ${esc(fmtBytes(suite.distStats?.clientJsBytes))} · WASM: ${esc(fmtBytes(suite.distStats?.wasmBytes))} · Worker: ${esc(fmtBytes(suite.distStats?.workerBytes))}
          </span>
        </div>
        <div class="detail-list">${checksHtml}</div>
      `;
      return;
    }

    if (key === "corpus") {
      const itemsHtml = (snap.corpus?.items || [])
        .map((item) => {
          const isSkipped = item.passed === null || item.passed === undefined;
          const badgeClass = isSkipped
            ? "pill-muted"
            : item.passed && item.redactionClean !== false
              ? "pill-pass"
              : "pill-fail";
          const badgeText = isSkipped
            ? "Skipped"
            : item.passed && item.redactionClean !== false
              ? "Pass"
              : "Fail";
          const actualLabel = item.actualHeadline ?? (isSkipped ? "skipped" : "unknown");
          return `
          <div class="detail-item">
            <span>
              <strong class="mono">${esc(item.file || item.id)}</strong>
              <span class="pill detail-pill-gap">${esc(item.format)}</span>
              <br/>
              <span class="text-dim">${esc(actualLabel)} · expected: ${esc(item.expectedHeadline)}</span>
            </span>
            <span class="pill ${badgeClass}">
              ${badgeText}
            </span>
          </div>
        `;
        })
        .join("");
      drawer.innerHTML = `
        <div class="panel-header detail-header">
          <strong>Fixture Corpus Items (${esc(snap.corpus?.source)})</strong>
          <span class="pill">Items: ${esc((snap.corpus?.items || []).length)}</span>
        </div>
        <div class="detail-list">${itemsHtml || '<p class="text-dim">No items recorded.</p>'}</div>
      `;
      return;
    }

    const files = Array.isArray(suite?.testFiles) ? suite.testFiles : [];
    if (files.length > 0) {
      const filesHtml = files
        .map(
          (f) => `
          <div class="detail-item">
            <span class="mono">${esc(f.file)}</span>
            <span class="pill ${statusPillClass(f.status)}">${esc(f.passed)}/${esc(f.total)} · ${esc(fmtMs(f.durationMs))}</span>
          </div>
        `,
        )
        .join("");
      drawer.innerHTML = `
        <div class="panel-header detail-header">
          <strong>Suite Breakdown: ${esc(key)}</strong>
          <span class="pill ${statusPillClass(suite.status)}">${esc(suite.passed)}/${esc(suite.total)} passed</span>
        </div>
        <div class="detail-list">${filesHtml}</div>
      `;
      return;
    }

    drawer.innerHTML = `
      <div class="panel-header detail-header-tight">
        <strong>Suite: ${esc(key)}</strong>
        <span class="pill ${statusPillClass(suite?.status)}">${esc(suiteStatusLabel(suite?.status))}</span>
      </div>
      <p class="detail-note">${esc(suite?.note || suite?.error || "No per-file records for this suite in the current run.")}</p>
    `;
  }

  // Render Panel 2: Run-over-Run SVG Trend Charts
  function renderSvgTrendChart({
    title,
    points,
    valueFn,
    unit,
    maxY,
    strokeColor,
    toneClass,
    caption,
  }) {
    const validPairs = points.map((p, idx) => ({ idx, p, val: valueFn(p) }));
    const defined = validPairs.filter((x) => typeof x.val === "number" && Number.isFinite(x.val));
    const latestDefined = defined.length > 0 ? defined[defined.length - 1] : null;
    const currentDisplay = latestDefined
      ? `${unit === "%" ? latestDefined.val.toFixed(1) : latestDefined.val}${unit}`
      : "Not Run";

    const W = 540;
    const H = 150;
    const padL = 42;
    const padR = 16;
    const padT = 16;
    const padB = 28;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const computedMax = maxY ?? Math.max(10, ...defined.map((d) => d.val * 1.15));
    const yScale = (v) =>
      padT + plotH - (Math.max(0, Math.min(computedMax, v)) / computedMax) * plotH;
    const xScale = (i) =>
      points.length <= 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW;

    const gridTicks = [0, 0.5, 1];
    const gridSvg = gridTicks
      .map((ratio) => {
        const val = Math.round(computedMax * ratio);
        const y = yScale(val);
        return `
          <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="3 3" />
          <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-dim)" font-size="10" class="mono">${esc(val)}${unit === "%" ? "%" : ""}</text>
        `;
      })
      .join("");

    let linePath = "";
    let areaPath = "";
    if (defined.length >= 2) {
      linePath = defined
        .map(
          (d, i) => `${i === 0 ? "M" : "L"}${xScale(d.idx).toFixed(1)},${yScale(d.val).toFixed(1)}`,
        )
        .join(" ");
      const firstX = xScale(defined[0].idx).toFixed(1);
      const lastX = xScale(defined[defined.length - 1].idx).toFixed(1);
      const baseY = yScale(0).toFixed(1);
      areaPath = `${linePath} L${lastX},${baseY} L${firstX},${baseY} Z`;
    }

    const dotsSvg = validPairs
      .map(({ idx, p, val }) => {
        const x = xScale(idx);
        const label = `${fmtShortTime(p.generatedAt)} (--${p.mode})`;
        if (typeof val !== "number" || !Number.isFinite(val)) {
          const y = yScale(0) - 8;
          return `
            <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="var(--bg-surface)" stroke="var(--muted)" stroke-width="1.5">
              <title>${esc(label)}: Not run</title>
            </circle>
          `;
        }
        const y = yScale(val);
        return `
          <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="${strokeColor}" stroke="var(--bg-elevated)" stroke-width="2">
            <title>${esc(label)}: ${esc(val)}${esc(unit)}</title>
          </circle>
        `;
      })
      .join("");

    const xLabels = (() => {
      if (points.length === 0) return "";
      const indices =
        points.length === 1
          ? [0]
          : points.length === 2
            ? [0, 1]
            : [0, Math.floor((points.length - 1) / 2), points.length - 1];
      return indices
        .map((idx) => {
          const x = xScale(idx);
          const anchor =
            idx === 0 && points.length > 1
              ? "start"
              : idx === points.length - 1 && points.length > 1
                ? "end"
                : "middle";
          return `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="${anchor}" fill="var(--text-dim)" font-size="10" class="mono">${esc(fmtShortTime(points[idx].generatedAt))}</text>`;
        })
        .join("");
    })();

    const emptyNotice =
      defined.length === 0
        ? `<text x="${(padL + plotW / 2).toFixed(1)}" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" fill="var(--text-dim)" font-size="12">Not executed yet (hollow markers = --quick runs)</text>`
        : "";

    return `
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">${esc(title)}</span>
          <span class="chart-current ${esc(toneClass || "")}">${esc(currentDisplay)}</span>
        </div>
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} trend chart">
          ${gridSvg}
          ${areaPath ? `<path d="${areaPath}" fill="${strokeColor}" opacity="0.12" />` : ""}
          ${linePath ? `<path d="${linePath}" fill="none" stroke="${strokeColor}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />` : ""}
          ${dotsSvg}
          ${xLabels}
          ${emptyNotice}
        </svg>
        <p class="chart-caption">${esc(caption)}</p>
      </div>
    `;
  }

  function renderTrends(history, snap) {
    const points =
      Array.isArray(history) && history.length > 0
        ? history
        : snap
          ? [
              {
                generatedAt: snap.generatedAt,
                mode: snap.mode,
                passRatePct: snap.overview.passRatePct,
                passedAssertions: snap.overview.passedAssertions,
                totalAssertions: snap.overview.totalAssertions,
                corpusPassed: snap.overview.corpusPassed,
                corpusTotal: snap.overview.corpusTotal,
                transformSurvivalPct: snap.overview.transformSurvivalPct,
                durationMs: snap.durationMs,
              },
            ]
          : [];

    const meta = document.getElementById("trends-meta");
    if (meta) {
      meta.textContent = `${points.length} saved run${points.length === 1 ? "" : "s"} in .cache/validation-results/history/`;
    }

    const grid = document.getElementById("trends-grid");
    if (!grid) return;

    grid.innerHTML = [
      renderSvgTrendChart({
        title: "Executed Assertion Pass Rate (%)",
        points,
        valueFn: (p) => p.passRatePct,
        unit: "%",
        maxY: 100,
        strokeColor: "var(--pass)",
        toneClass: "text-pass",
        caption:
          "Percentage of executed unit, worker, browser, corpus, and isolation assertions passing.",
      }),
      renderSvgTrendChart({
        title: "Total Verified Assertions",
        points,
        valueFn: (p) => p.passedAssertions,
        unit: "",
        maxY: null,
        strokeColor: "var(--info)",
        toneClass: "text-info",
        caption:
          "Total assertions verified per snapshot (expands in --full runs with E2E & preview).",
      }),
      renderSvgTrendChart({
        title: "Corpus Fixtures Passing",
        points,
        valueFn: (p) => p.corpusPassed,
        unit: "",
        maxY: null,
        strokeColor: "var(--violet)",
        toneClass: "text-violet",
        caption: "Verified fixtures passing hash, container, metadata, and redaction invariants.",
      }),
      renderSvgTrendChart({
        title: "Transform Survival Rate (%)",
        points,
        valueFn: (p) => p.transformSurvivalPct,
        unit: "%",
        maxY: 100,
        strokeColor: "var(--warn)",
        toneClass: "text-warn",
        caption:
          "Survival checks across 8 transforms (recorded on --full / validate:transforms runs).",
      }),
    ].join("");
  }

  // Render Panel 3: AI Detection Coverage Matrix
  function renderCoverageFilters(rows) {
    const containers = ["All", "PNG", "JPEG", "WebP", "AVIF"];
    const layers = ["All", "C2PA", "IPTC", "EXIF/XMP/PNG Metadata", "Watermark", "Forensic Clues"];
    const statuses = [
      { key: "All", label: "All" },
      { key: "verified", label: "Verified" },
      { key: "synthetic", label: "Synthetic" },
      { key: "optional_cached", label: "Optional Cached" },
      { key: "blocked_deferred", label: "Blocked / Deferred" },
      { key: "failed", label: "Failed" },
    ];

    const bindChips = (id, list, filterKey) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.innerHTML = list
        .map((item) => {
          const key = typeof item === "string" ? item : item.key;
          const label = typeof item === "string" ? item : item.label;
          const active = state.filters[filterKey] === key ? "active" : "";
          return `<button type="button" class="chip ${active}" data-val="${esc(key)}">${esc(label)}</button>`;
        })
        .join("");
      el.querySelectorAll(".chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.filters[filterKey] = btn.getAttribute("data-val") || "All";
          renderCoverage(rows);
        });
      });
    };

    bindChips("filter-containers", containers, "container");
    bindChips("filter-layers", layers, "layer");
    bindChips("filter-statuses", statuses, "status");
  }

  function renderCoverage(rows) {
    const allRows = Array.isArray(rows) ? rows : [];
    renderCoverageFilters(allRows);

    const search = state.filters.search.trim().toLowerCase();
    const filtered = allRows.filter((row) => {
      if (state.filters.container !== "All") {
        const target = state.filters.container.toLowerCase();
        const tokens = String(row.container || "")
          .split(/[/,|]+/)
          .map((tok) => tok.trim().toLowerCase())
          .filter(Boolean);
        if (!tokens.includes(target) && !tokens.includes("all")) {
          return false;
        }
      }
      if (state.filters.layer !== "All" && row.layer !== state.filters.layer) return false;
      if (state.filters.status !== "All" && row.status !== state.filters.status) return false;
      if (search) {
        const hay =
          `${row.family} ${row.container} ${row.layer} ${row.detail} ${(row.evidence || []).join(" ")}`.toLowerCase();
        if (!hay.includes(search)) return false;
      }
      return true;
    });

    const summaryEl = document.getElementById("coverage-summary-pills");
    if (summaryEl) {
      const counts = {
        verified: 0,
        synthetic: 0,
        optional_cached: 0,
        blocked_deferred: 0,
        failed: 0,
      };
      for (const r of allRows) {
        if (counts[r.status] !== undefined) counts[r.status] += 1;
      }
      summaryEl.innerHTML = `
        <span>Showing ${filtered.length} of ${allRows.length}</span>
        <span class="pill pill-pass">Verified: ${counts.verified}</span>
        <span class="pill pill-info">Synthetic: ${counts.synthetic}</span>
        <span class="pill pill-warn">Optional Cached: ${counts.optional_cached}</span>
        <span class="pill pill-violet">Blocked / Deferred: ${counts.blocked_deferred}</span>
        <span class="pill ${counts.failed > 0 ? "pill-fail" : "pill-muted"}">Failed: ${counts.failed}</span>
      `;
    }

    const tbody = document.getElementById("coverage-tbody");
    if (!tbody) return;

    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No coverage rows match the active filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((row) => {
        const expanded = state.expandedCoverageIds.has(row.id);
        const evidenceHtml = (row.evidence || [])
          .map((item) => `<span class="evidence-tag mono">${esc(item)}</span>`)
          .join("");
        return `
          <tr class="matrix-row" data-row-id="${esc(row.id)}" tabindex="0" aria-expanded="${expanded ? "true" : "false"}">
            <td><strong>${esc(row.family)}</strong></td>
            <td><span class="pill mono">${esc(row.container)}</span></td>
            <td>${esc(row.layer)}</td>
            <td><span class="pill ${statusPillClass(row.status)}">${esc(row.statusLabel)}</span></td>
            <td class="mono col-source">${esc(row.evidenceSource)}</td>
            <td class="col-action">${expanded ? "Hide ▴" : "Inspect ▾"}</td>
          </tr>
          ${
            expanded
              ? `<tr class="detail-row">
                  <td colspan="6">
                    <div>${esc(row.detail)}</div>
                    ${evidenceHtml ? `<div class="evidence-pills">${evidenceHtml}</div>` : ""}
                  </td>
                </tr>`
              : ""
          }
        `;
      })
      .join("");

    tbody.querySelectorAll("tr.matrix-row").forEach((tr) => {
      const toggle = () => {
        const id = tr.getAttribute("data-row-id");
        if (!id) return;
        if (state.expandedCoverageIds.has(id)) state.expandedCoverageIds.delete(id);
        else state.expandedCoverageIds.add(id);
        renderCoverage(allRows);
      };
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggle();
        }
      });
    });
  }

  // Render Panel 4: Transformation Survival Heatmap
  function renderTransformMatrix(tm) {
    const metaEl = document.getElementById("transforms-meta");
    const calloutEl = document.getElementById("transforms-callout");
    const wrapEl = document.getElementById("transforms-heatmap-wrap");
    const inspectorEl = document.getElementById("transform-inspector");
    if (!wrapEl) return;

    const transforms = Array.isArray(tm?.transforms) ? tm.transforms : [];
    const headerCells = transforms
      .map((t) => `<th scope="col">${esc(t.label || t.key)}</th>`)
      .join("");

    if (metaEl) {
      if (tm?.available) {
        metaEl.innerHTML = `
          <span class="pill ${tm.summary.failed === 0 ? "pill-pass" : "pill-fail"}">
            ${esc(tm.summary.passed)}/${esc(tm.summary.totalChecks)} Expected (${esc(tm.summary.survivalPct)}%)
          </span>
          <span class="pill">${tm.cached ? "Cached" : "Fresh"} · ${esc(fmtTime(tm.generatedAt))}</span>
        `;
      } else {
        metaEl.innerHTML = `<span class="pill pill-muted">Browser Matrix Not Run (--quick)</span>`;
      }
    }

    if (calloutEl) {
      if (tm?.note) {
        calloutEl.hidden = false;
        calloutEl.textContent = tm.note;
      } else {
        calloutEl.hidden = true;
      }
    }

    if (tm?.available && Array.isArray(tm.cases) && tm.cases.length > 0) {
      const rowsHtml = tm.cases
        .map((c, cIdx) => {
          const cells = transforms
            .map((t) => {
              const res = c.results?.[t.key];
              if (!res) {
                return `<td><div class="hm-cell hm-muted"><span class="hm-label">N/A</span></div></td>`;
              }
              const cls =
                !res.expectedMatch || !res.redactionClean
                  ? "hm-fail"
                  : res.headlineKind === "ai-provenance" || res.headlineKind === "credentials"
                    ? "hm-pass"
                    : res.headlineKind === "unverified-credentials" ||
                        res.headlineKind === "ai-related"
                      ? "hm-warn"
                      : "hm-info";
              const clueCount = Array.isArray(res.deliveryClues) ? res.deliveryClues.length : 0;
              const subParts = [
                res.c2paState && res.c2paState !== "absent" && res.c2paState !== "not_present"
                  ? `C2PA:${res.c2paState}`
                  : null,
                clueCount > 0 ? `${clueCount} clue${clueCount > 1 ? "s" : ""}` : null,
                res.redactionClean ? "Clean" : "LEAK",
              ]
                .filter(Boolean)
                .join(" · ");
              return `
                <td>
                  <button
                    type="button"
                    class="hm-cell hm-cell-btn ${cls}"
                    data-case-idx="${cIdx}"
                    data-tf-key="${esc(t.key)}"
                  >
                    <span class="hm-label">${esc(res.headlineKind || "unknown")}</span>
                    <span class="hm-sub">${esc(subParts || "—")}</span>
                  </button>
                </td>
              `;
            })
            .join("");

          return `
            <tr>
              <td>
                <strong class="mono">${esc(c.fixtureId)}</strong>
                <div class="hm-row-sub">${esc(c.category)} · ${esc(c.format)}</div>
              </td>
              ${cells}
            </tr>
          `;
        })
        .join("");

      wrapEl.innerHTML = `
        <table class="heatmap-table">
          <thead>
            <tr>
              <th scope="col">Fixture / Category</th>
              ${headerCells}
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;

      wrapEl.querySelectorAll("button.hm-cell").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cIdx = Number(btn.getAttribute("data-case-idx"));
          const tfKey = btn.getAttribute("data-tf-key");
          const caseObj = tm.cases[cIdx];
          const res = caseObj?.results?.[tfKey];
          if (!caseObj || !res || !inspectorEl) return;
          inspectorEl.hidden = false;
          inspectorEl.innerHTML = `
            <div class="panel-header detail-header">
              <strong>${esc(caseObj.fixtureId)} → ${esc(tfKey)}</strong>
              <span class="pill ${res.expectedMatch ? "pill-pass" : "pill-fail"}">${res.expectedMatch ? "Matches Expected" : "Mismatch"}</span>
            </div>
            <div class="inspector-grid">
              <div><span class="mini-stat-label">Headline</span><strong>${esc(res.headlineKind)}</strong></div>
              <div><span class="mini-stat-label">C2PA State</span><strong>${esc(res.c2paState || "absent")}</strong></div>
              <div><span class="mini-stat-label">Metadata / AI Findings</span><strong>${esc(res.metadataFindings ?? 0)} / ${esc(res.aiRelatedFindings ?? 0)}</strong></div>
              <div><span class="mini-stat-label">Delivery Clues</span><strong>${esc((res.deliveryClues || []).join(", ") || "None")}</strong></div>
              <div><span class="mini-stat-label">Redaction Clean</span><strong>${res.redactionClean ? "Yes" : "NO — LEAK"}</strong></div>
              <div><span class="mini-stat-label">Duration</span><strong>${esc(fmtMs(res.durationMs))}</strong></div>
            </div>
            ${res.notes ? `<p class="inspector-note">${esc(res.notes)}</p>` : ""}
          `;
        });
      });
      return;
    }

    // Honest baseline view when full browser transform matrix hasn't run yet
    const baselineRows = Array.isArray(tm?.baselineRows) ? tm.baselineRows : [];
    const rowsHtml = baselineRows
      .map((row) => {
        const cells = transforms
          .map((t) => {
            if (t.key === "original") {
              if (row.originalVerified === null || row.originalVerified === undefined) {
                return `
                  <td>
                    <div class="hm-cell hm-muted">
                      <span class="hm-label">${esc(row.originalOutcome || "Skipped")}</span>
                      <span class="hm-sub">Run --full</span>
                    </div>
                  </td>
                `;
              }
              return `
                <td>
                  <div class="hm-cell ${row.originalVerified ? "hm-pass" : "hm-fail"}">
                    <span class="hm-label">${esc(row.originalOutcome || "unknown")}</span>
                    <span class="hm-sub">${row.redactionClean ? "SHA+Clean" : "LEAK"}</span>
                  </div>
                </td>
              `;
            }
            if (t.key === "tamper-1byte" && row.isTamperBaseline) {
              return `
                <td>
                  <div class="hm-cell hm-warn">
                    <span class="hm-label">asset-mismatch</span>
                    <span class="hm-sub">Fixture verified</span>
                  </div>
                </td>
              `;
            }
            return `
              <td>
                <div class="hm-cell hm-muted">
                  <span class="hm-label">Not Run</span>
                  <span class="hm-sub">Run --full</span>
                </div>
              </td>
            `;
          })
          .join("");
        return `
          <tr>
            <td>
              <strong class="mono">${esc(row.fixtureId)}</strong>
              <div class="hm-row-sub">${esc(row.category)} · ${esc(row.format)}</div>
            </td>
            ${cells}
          </tr>
        `;
      })
      .join("");

    wrapEl.innerHTML = `
      <table class="heatmap-table">
        <thead>
          <tr>
            <th scope="col">Representative Fixture</th>
            ${headerCells}
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
    if (inspectorEl) inspectorEl.hidden = true;
  }

  // Render Panel 5: Guardrails
  function renderGuardrails(g) {
    const metaEl = document.getElementById("guardrails-meta");
    if (metaEl) {
      const ok = g.falsePositives.status === "passed" && g.redaction.status === "passed";
      metaEl.innerHTML = `
        <span class="pill ${ok ? "pill-pass" : "pill-fail"}">${ok ? "0 False Positives · 0 Redaction Leaks" : "Guardrail Violation"}</span>
      `;
    }

    const grid = document.getElementById("guardrails-grid");
    if (!grid) return;

    const fp = g.falsePositives;
    const red = g.redaction;
    const fuzz = g.fuzz;

    const controlsHtml = (fp.controls || [])
      .slice(0, 6)
      .map((c) => {
        const isSkipped = c.passed === null || c.passed === undefined;
        const iconClass = isSkipped ? "pending" : c.passed ? "ok" : "bad";
        const iconChar = isSkipped ? "○" : c.passed ? "✓" : "✕";
        const outcome = c.actualHeadline ?? (isSkipped ? "skipped" : "unknown");
        return `
        <li>
          <span class="check-icon ${iconClass}">${iconChar}</span>
          <span><code class="mono">${esc(c.id)}</code> → ${esc(outcome)}</span>
        </li>
      `;
      })
      .join("");

    const redactionList = (red.invariants || [])
      .map(
        (inv) => `
        <li>
          <span class="check-icon ${inv.passed ? "ok" : "bad"}">${inv.passed ? "✓" : "✕"}</span>
          <span>${esc(inv.label)}</span>
        </li>
      `,
      )
      .join("");

    const limitsList = (fuzz.boundedLimits || [])
      .map(
        (lim) => `
        <li>
          <span class="check-icon ok">✓</span>
          <span>${esc(lim)}</span>
        </li>
      `,
      )
      .join("");

    grid.innerHTML = `
      <article class="guard-card">
        <div class="guard-head">
          <div>
            <span class="mini-stat-label">False-Positive Controls</span>
            <div class="guard-metric ${fp.count === 0 ? "text-pass" : "text-fail"}">${esc(fp.count)} FP</div>
          </div>
          <span class="pill ${statusPillClass(fp.status)}">${esc(fp.controlsChecked)} controls${fp.controlsSkipped > 0 ? ` (${esc(fp.controlsSkipped)} skipped)` : ""} · ${esc(fp.ruleTestsPassed)}/${esc(fp.ruleTestsTotal)} rule tests</span>
        </div>
        <ul class="check-list">${controlsHtml}</ul>
        <p class="guard-footnote">${esc(fp.note)}</p>
      </article>

      <article class="guard-card">
        <div class="guard-head">
          <div>
            <span class="mini-stat-label">Prompt, GPS &amp; XSS Redaction</span>
            <div class="guard-metric ${red.leaks === 0 ? "text-pass" : "text-fail"}">${esc(red.leaks)} Leaks</div>
          </div>
          <span class="pill ${statusPillClass(red.status)}">${esc(red.corpusItemsChecked)} fixtures checked</span>
        </div>
        <ul class="check-list">${redactionList}</ul>
        <p class="guard-footnote">
          Backed by ${esc(red.metadataTestsPassed)} metadata, ${esc(red.forensicTestsPassed)} forensic, and ${esc(red.reportTestsPassed)} report unit tests.
        </p>
      </article>

      <article class="guard-card">
        <div class="guard-head">
          <div>
            <span class="mini-stat-label">Parser Fuzz &amp; Hard Bounds</span>
            <div class="guard-metric">${fuzz.present ? `${esc(fuzz.passed)}/${esc(fuzz.total)}` : `${esc(fuzz.parserLimitTestsPassed)} Bound Tests`}</div>
          </div>
          <span class="pill ${statusPillClass(fuzz.status)}">${fuzz.present ? "fuzz.test.ts active" : "Awaiting fuzz.test.ts"}</span>
        </div>
        <ul class="check-list">${limitsList}</ul>
        <p class="guard-footnote">
          ${fuzz.present ? `Seeded adversarial parser fuzz suite passed in ${fmtMs(fuzz.durationMs)}.` : "Adversarial limit & malformed-container tests currently verified in metadata.test.ts and imageInfo.test.ts."}
        </p>
      </article>
    `;
  }

  // Render Panel 6: Trust List Health, Provider Gates & Experimental Pilot
  function renderTrustAndProviders(snap) {
    const trust = snap.trustHealth;
    const trustMeta = document.getElementById("trust-meta");
    if (trustMeta && trust) {
      trustMeta.innerHTML = `
        <span class="pill ${trust.ok ? "pill-pass" : "pill-fail"}">${trust.ok ? "Trust List Verified" : "Trust Check Failed"}</span>
        <span class="pill">Snapshot ${esc(trust.snapshotDate)}</span>
      `;
    }

    const trustEl = document.getElementById("trust-health-card");
    if (trustEl && trust) {
      const certs = Array.isArray(trust.certificates)
        ? [...trust.certificates].sort(
            (a, b) => Number(a?.daysRemaining ?? Infinity) - Number(b?.daysRemaining ?? Infinity),
          )
        : [];
      const visibleCerts = state.showAllCerts ? certs : certs.slice(0, 8);
      const maxDays = Math.max(365, ...certs.map((c) => Number(c.daysRemaining || 0)));

      const barsHtml = visibleCerts
        .map((c) => {
          const days = Number(c.daysRemaining ?? 0);
          const pct = Math.max(3, Math.min(100, (Math.max(0, days) / maxDays) * 100));
          const cls = c.expired ? "fail" : days <= 90 ? "warn" : "";
          const cn = /CN=([^,]+)/.exec(c.subject)?.[1] || c.subject;
          return `
            <div class="cert-bar-row">
              <div class="cert-bar-head">
                <span class="cert-subject" title="${esc(c.subject)}">${esc(cn)}</span>
                <span class="mono text-muted">${c.expired ? "EXPIRED" : `${days.toLocaleString()}d · ${String(c.validTo).slice(0, 10)}`}</span>
              </div>
              <svg class="cert-svg" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
                <rect x="0.4" y="0.4" width="99.2" height="7.2" rx="3.6" class="cert-track-rect" />
                <rect x="0.4" y="0.4" width="${Math.max(2, pct * 0.992).toFixed(1)}" height="7.2" rx="3.6" class="cert-fill-rect ${cls}" />
              </svg>
            </div>
          `;
        })
        .join("");

      trustEl.innerHTML = `
        <h3>
          <span>C2PA Trust List (<code>c2pa-trust-list.pem</code>)</span>
          <span class="pill ${trust.sha256Match ? "pill-pass" : "pill-fail"}">
            ${trust.sha256Match ? "SHA-256 Match" : "SHA-256 Mismatch"}
          </span>
        </h3>
        <div class="trust-metrics">
          <div class="mini-stat">
            <span class="mini-stat-label">Certificates</span>
            <span class="mini-stat-val">${esc(trust.actualCount)} / ${esc(trust.expectedCount)}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-stat-label">Expired / ≤90d</span>
            <span class="mini-stat-val ${trust.expiredCount > 0 ? "text-fail" : "text-pass"}">${esc(trust.expiredCount)} / ${esc(trust.expiringWithin90Days)}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-stat-label">Soonest Expiry</span>
            <span class="mini-stat-val">${trust.soonestExpiry ? esc(trust.soonestExpiry.slice(0, 10)) : "—"}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-stat-label">Test Roots Guard</span>
            <span class="mini-stat-val ${trust.containsTestRoot ? "text-fail" : "text-pass"}">${trust.containsTestRoot ? "LEAKED" : "Clean (0)"}</span>
          </div>
        </div>
        <div class="sha-box mono">SHA-256: ${esc(trust.actualSha256)}</div>
        <div class="trust-list-header">
          <span class="filter-label">Soonest Expiring Trust Anchors (${esc(visibleCerts.length)} of ${esc(certs.length)})</span>
          ${
            certs.length > 8
              ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-certs">${state.showAllCerts ? "Show Top 8" : `Show All ${certs.length}`}</button>`
              : ""
          }
        </div>
        <div>${barsHtml}</div>
      `;

      const toggleBtn = document.getElementById("btn-toggle-certs");
      if (toggleBtn) {
        toggleBtn.addEventListener("click", () => {
          state.showAllCerts = !state.showAllCerts;
          renderTrustAndProviders(snap);
        });
      }
    }

    // Provider Activation Gates
    const providersEl = document.getElementById("provider-gates-card");
    if (providersEl) {
      const gates = Array.isArray(snap.providerGates) ? snap.providerGates : [];
      providersEl.innerHTML = `
        <h3>
          <span>Provider Activation Gates</span>
          <span class="pill">All Remote Fail-Closed</span>
        </h3>
        <div class="provider-stack">
          ${gates
            .map(
              (gate) => `
              <div class="provider-card">
                <div class="provider-card-head">
                  <span class="provider-name">${esc(gate.name)}</span>
                  <span class="pill ${statusPillClass(gate.status)}">${esc(gate.statusLabel)}</span>
                </div>
                <p class="provider-meta">${esc(gate.costPosition)}</p>
                <ul class="check-list">
                  ${(gate.checklist || [])
                    .map(
                      (item) => `
                      <li>
                        <span class="check-icon ${item.done ? "ok" : "pending"}">${item.done ? "✓" : "○"}</span>
                        <span>${esc(item.label)}</span>
                      </li>
                    `,
                    )
                    .join("")}
                </ul>
                ${
                  gate.liveCacheNote
                    ? `<p class="provider-live-note">${esc(gate.liveCacheNote)}</p>`
                    : ""
                }
              </div>
            `,
            )
            .join("")}
        </div>
      `;
    }

    // Experimental Visual-Clues Pilot
    const pilotEl = document.getElementById("visual-clues-pilot-card");
    const pilot = snap.visualCluesPilot;
    if (pilotEl && pilot) {
      const reports = Array.isArray(pilot.reports) ? pilot.reports : [];
      const firstReport = reports[0];
      const variantKeys = ["original", "jpeg-65", "resize-128", "center-crop-70"];

      const variantRows = variantKeys
        .map((vk) => {
          const sum = firstReport?.summary?.[vk];
          if (!sum) return "";
          const chromMs = reports.find((r) => r.browser === "chromium")?.summary?.[vk]
            ?.medianInferenceMs;
          const ffMs = reports.find((r) => r.browser === "firefox")?.summary?.[vk]
            ?.medianInferenceMs;
          return `
            <tr>
              <td class="mono">${esc(vk)}</td>
              <td>${esc(sum.argmaxAtHalf?.truePositive ?? 0)} / ${esc(sum.generated ?? 0)}</td>
              <td>${esc(sum.argmaxAtHalf?.falsePositive ?? 0)} / ${esc(sum.nonGenerated ?? 0)}</td>
              <td>${esc(sum.exploratoryBands?.inconclusive ?? 0)} / ${esc(sum.samples ?? 0)}</td>
              <td class="mono">${chromMs ? `${Math.round(chromMs)} ms` : "—"}</td>
              <td class="mono">${ffMs ? `${Math.round(ffMs)} ms` : "—"}</td>
            </tr>
          `;
        })
        .join("");

      const browserPills = reports
        .map(
          (r) =>
            `<span class="pill">${esc(r.browser)} ${esc(r.browserVersion)} · init ${esc(fmtMs(r.initLoadMs))} · ${esc(r.externalRequestsCount)} ext req</span>`,
        )
        .join("");

      const limitsHtml = (firstReport?.limitations || [])
        .map((lim) => `<li><span class="check-icon pending">!</span><span>${esc(lim)}</span></li>`)
        .join("");

      pilotEl.innerHTML = `
        <div class="pilot-head">
          <div>
            <h3>Experimental Visual-Clues Browser Pilot (<code>experiments/visual-clues/</code>)</h3>
            <p class="pilot-title-sub">${esc(pilot.headline)}</p>
          </div>
          <div class="pilot-pills">
            <span class="pill pill-warn">Decision: Keep Experimental</span>
            <span class="pill pill-pass">Excluded from dist/ (${esc(fmtBytes(pilot.totalAssetBytes))} weights+WASM)</span>
          </div>
        </div>
        <div class="pilot-browser-row">${browserPills}</div>
        <div class="pilot-grid">
          <div class="table-wrap">
            <table class="data-table pilot-table">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th>Gen ≥0.5</th>
                  <th>Non-Gen ≥0.5</th>
                  <th>Inconclusive</th>
                  <th>Chromium</th>
                  <th>Firefox</th>
                </tr>
              </thead>
              <tbody>${variantRows}</tbody>
            </table>
          </div>
          <div>
            <span class="filter-label pilot-limits-label">Recorded Pilot Limitations</span>
            <ul class="check-list">${limitsHtml}</ul>
            <p class="pilot-footnote">
              Model: <code>${esc(firstReport?.model?.id || "onnx-community/ai-image-detect-distilled-ONNX")}</code> (${esc(firstReport?.model?.dtype || "q8")}) · Raw model scores are NOT calibrated authorship probabilities.
            </p>
          </div>
        </div>
      `;
    }
  }

  function fmtPct(val) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
    return `${Number(val).toFixed(1)}%`;
  }

  function fmtAuc(val) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
    return Number(val).toFixed(3);
  }

  function renderHorizontalBarChartSvg({
    title,
    subtitle,
    items,
    valueKey,
    countFn,
    barToneFn,
    thresholdPct,
    thresholdLabel,
    emptyText,
  }) {
    if (!Array.isArray(items) || items.length === 0) {
      return `
        <div class="chart-card">
          <div class="chart-head">
            <span class="chart-title">${esc(title)}</span>
          </div>
          <p class="benchmark-chart-empty">${esc(emptyText)}</p>
        </div>
      `;
    }

    const rowH = 32;
    const padL = 156;
    const padR = 98;
    const padT = 18;
    const padB = 26;
    const W = 560;
    const plotW = W - padL - padR;
    const H = padT + items.length * rowH + padB;

    const gridTicks = [0, 25, 50, 75, 100];
    const gridSvg = gridTicks
      .map((pct) => {
        const x = padL + (pct / 100) * plotW;
        return `
          <line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${H - padB + 4}" stroke="var(--border)" stroke-dasharray="3 3" />
          <text x="${x.toFixed(1)}" y="${H - 7}" text-anchor="middle" fill="var(--text-dim)" font-size="10" class="mono">${pct}%</text>
        `;
      })
      .join("");

    const thresholdSvg =
      typeof thresholdPct === "number" && Number.isFinite(thresholdPct)
        ? (() => {
            const tx = padL + (Math.max(0, Math.min(100, thresholdPct)) / 100) * plotW;
            return `
              <line x1="${tx.toFixed(1)}" y1="${padT - 6}" x2="${tx.toFixed(1)}" y2="${H - padB + 4}" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="4 2" />
              <text x="${(tx + 4).toFixed(1)}" y="${padT - 6}" fill="var(--warn)" font-size="9.5" class="mono">${esc(thresholdLabel || `${thresholdPct}% target`)}</text>
            `;
          })()
        : "";

    const barsSvg = items
      .map((item, idx) => {
        const val = Math.max(0, Math.min(100, Number(item[valueKey] ?? 0)));
        const y = padT + idx * rowH;
        const barW = (val / 100) * plotW;
        const color = barToneFn(val, item);
        const countLabel = countFn(item);
        const label = String(item.label || item.key || "");
        const clippedLabel = label.length > 20 ? `${label.slice(0, 19)}…` : label;

        return `
          <g>
            <text x="${padL - 8}" y="${(y + 16).toFixed(1)}" text-anchor="end" fill="var(--text)" font-size="11.5" font-weight="600">${esc(clippedLabel)}</text>
            <rect x="${padL}" y="${y + 4}" width="${plotW}" height="16" rx="4" fill="var(--bg-elevated)" stroke="var(--border)" stroke-width="0.8" />
            <rect x="${padL}" y="${y + 4}" width="${Math.max(val > 0 ? 3 : 0, barW).toFixed(1)}" height="16" rx="4" fill="${color}">
              <title>${esc(label)}: ${esc(val.toFixed(1))}%${countLabel ? ` (${esc(countLabel)})` : ""}</title>
            </rect>
            <text x="${(padL + plotW + 8).toFixed(1)}" y="${(y + 16).toFixed(1)}" fill="var(--text-muted)" font-size="10.5" class="mono">${esc(val.toFixed(1))}%${countLabel ? ` · ${esc(countLabel)}` : ""}</text>
          </g>
        `;
      })
      .join("");

    return `
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">${esc(title)}</span>
          ${subtitle ? `<span class="detail-meta-sm">${esc(subtitle)}</span>` : ""}
        </div>
        <svg class="benchmark-bar-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} bar chart">
          ${gridSvg}
          ${thresholdSvg}
          ${barsSvg}
        </svg>
      </div>
    `;
  }

  // Render Panel 7: Real-World AI Detection Leaderboard & Generator Breakdown
  function renderAiBenchmark(bench) {
    const metaEl = document.getElementById("ai-benchmark-meta");
    const pendingEl = document.getElementById("ai-benchmark-pending");
    const contentEl = document.getElementById("ai-benchmark-content");
    const tableWrap = document.getElementById("ai-benchmark-table-wrap");
    const chartsEl = document.getElementById("ai-benchmark-charts");
    const localEl = document.getElementById("ai-benchmark-local");
    const limitsEl = document.getElementById("ai-benchmark-limitations");

    if (!pendingEl || !contentEl) return;

    if (!bench || !bench.available) {
      if (metaEl) {
        metaEl.innerHTML = `<span class="pill pill-muted">Awaiting Benchmark JSON</span>`;
      }
      pendingEl.hidden = false;
      contentEl.hidden = true;
      const limits = Array.isArray(bench?.limitations)
        ? bench.limitations
        : [
            "No real-world AI detection benchmark JSON found yet at `.cache/validation-results/ai-detection-benchmark.json` or `experiments/visual-clues/results/latest-benchmark.json`.",
          ];
      pendingEl.innerHTML = `
        <div class="benchmark-pending-head">
          <div>
            <h3>Real-World AI Detection Benchmark Not Generated Yet</h3>
            <p class="detail-note">
              Panel 07 automatically lights up once multi-model evaluation results land in
              <code>.cache/validation-results/ai-detection-benchmark.json</code> (or committed fallback
              <code>experiments/visual-clues/results/latest-benchmark.json</code>). No placeholder numbers are invented.
            </p>
          </div>
          <span class="pill pill-info">Ready for Ingestion</span>
        </div>
        <div class="benchmark-pending-slots">
          <div class="mini-stat">
            <span class="mini-stat-label">Tracked AI Generator Families</span>
            <span class="benchmark-slot-list">FLUX · Midjourney · SD 3.5 · SDXL · OpenAI · Firefly</span>
          </div>
          <div class="mini-stat">
            <span class="mini-stat-label">Tracked Non-AI False-Positive Categories</span>
            <span class="benchmark-slot-list">Photos · Artwork · Screenshots · Recompressed JPEG-65</span>
          </div>
          <div class="mini-stat">
            <span class="mini-stat-label">Tracked Model Leaderboard Metrics</span>
            <span class="benchmark-slot-list">Size · Backend · AI Recall · Non-AI FPR · TPR @ ≤5% FPR · ROC-AUC · Inference ms</span>
          </div>
        </div>
        <ul class="check-list benchmark-pending-notes">
          ${limits.map((lim) => `<li><span class="check-icon pending">○</span><span>${esc(lim)}</span></li>`).join("")}
        </ul>
      `;
      return;
    }

    pendingEl.hidden = true;
    contentEl.hidden = false;

    const models = Array.isArray(bench.models) ? bench.models : [];
    const activeModel =
      models.find((m) => m.id === state.selectedBenchmarkModelId) ??
      models.find((m) => m.id === bench.recommendedModelId) ??
      models.find((m) => m.status === "recommended") ??
      models[0] ??
      null;

    if (metaEl) {
      const corpusLabel =
        bench.corpus?.total > 0
          ? `Corpus: ${bench.corpus.total} (${bench.corpus.aiCount} AI / ${bench.corpus.nonAiCount} Non-AI)`
          : `${models.length} model${models.length === 1 ? "" : "s"}`;
      metaEl.innerHTML = `
        <span class="pill pill-pass">${esc(corpusLabel)}</span>
        <span class="pill mono">${esc(bench.source)}</span>
        ${bench.generatedAt ? `<span class="pill">${esc(fmtTime(bench.generatedAt))}</span>` : ""}
      `;
    }

    if (tableWrap) {
      if (models.length === 0) {
        tableWrap.innerHTML = `<p class="table-empty">No model entries present in benchmark snapshot.</p>`;
      } else {
        const rowsHtml = models
          .map((m) => {
            const isSelected = activeModel && activeModel.id === m.id;
            const sizeText = m.sizeLabel || (m.sizeBytes ? fmtBytes(m.sizeBytes) : "—");
            const fprClass =
              m.nonAiFprPct === null
                ? ""
                : m.nonAiFprPct <= 5
                  ? "text-pass"
                  : m.nonAiFprPct <= 15
                    ? "text-warn"
                    : "text-fail";
            const recallClass =
              m.overallAiRecallPct === null
                ? ""
                : m.overallAiRecallPct >= 75
                  ? "text-pass"
                  : m.overallAiRecallPct >= 50
                    ? "text-warn"
                    : "text-fail";
            const subMeta = [m.dtype, m.preprocessing, m.license].filter(Boolean).join(" · ");
            return `
              <tr
                class="matrix-row ${isSelected ? "benchmark-row-active" : ""}"
                data-model-id="${esc(m.id)}"
                tabindex="0"
                aria-selected="${isSelected ? "true" : "false"}"
              >
                <td>
                  <strong>${esc(m.label)}</strong>
                  ${subMeta ? `<div class="hm-row-sub">${esc(subMeta)}</div>` : ""}
                </td>
                <td class="mono">${esc(sizeText)}</td>
                <td><span class="pill mono">${esc(m.backend)}</span></td>
                <td class="mono ${recallClass}"><strong>${esc(fmtPct(m.overallAiRecallPct))}</strong></td>
                <td class="mono ${fprClass}"><strong>${esc(fmtPct(m.nonAiFprPct))}</strong></td>
                <td class="mono">${esc(fmtPct(m.tprAt5FprPct))}</td>
                <td class="mono">${esc(fmtAuc(m.rocAuc))}</td>
                <td class="mono">${esc(fmtMs(m.medianInferenceMs))}</td>
                <td><span class="pill ${statusPillClass(m.status)}">${esc(m.statusLabel)}</span></td>
              </tr>
            `;
          })
          .join("");

        tableWrap.innerHTML = `
          <table class="data-table" id="ai-benchmark-table">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Size</th>
                <th scope="col">Backend</th>
                <th scope="col">Overall AI Recall</th>
                <th scope="col">Non-AI FPR</th>
                <th scope="col">TPR @ ≤5% FPR</th>
                <th scope="col">ROC-AUC</th>
                <th scope="col">Median Inference</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        `;

        tableWrap.querySelectorAll("tr[data-model-id]").forEach((tr) => {
          const select = () => {
            const id = tr.getAttribute("data-model-id");
            if (!id) return;
            state.selectedBenchmarkModelId = id;
            renderAiBenchmark(bench);
          };
          tr.addEventListener("click", select);
          tr.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              select();
            }
          });
        });
      }
    }

    if (chartsEl) {
      const genItems =
        activeModel && activeModel.perGenerator.length > 0
          ? activeModel.perGenerator
          : bench.perGenerator || [];
      const negItems =
        activeModel && activeModel.negativeCategories.length > 0
          ? activeModel.negativeCategories
          : bench.negativeCategories || [];
      const activeLabel = activeModel ? `Model: ${activeModel.label}` : "";

      const genChart = renderHorizontalBarChartSvg({
        title: "Per-Generator AI Detection Rate (TPR %)",
        subtitle: activeLabel,
        items: genItems,
        valueKey: "ratePct",
        countFn: (item) =>
          item.detected !== null && item.total !== null ? `${item.detected}/${item.total}` : "",
        barToneFn: (val) =>
          val >= 75
            ? "var(--pass)"
            : val >= 50
              ? "var(--info)"
              : val >= 25
                ? "var(--warn)"
                : "var(--fail)",
        thresholdPct: null,
        thresholdLabel: null,
        emptyText: "No per-generator TPR breakdown recorded for this model yet.",
      });

      const negChart = renderHorizontalBarChartSvg({
        title: "Non-AI False-Positive Rate (FPR %)",
        subtitle: activeLabel,
        items: negItems,
        valueKey: "fprPct",
        countFn: (item) =>
          item.falsePositives !== null && item.total !== null
            ? `${item.falsePositives}/${item.total}`
            : "",
        barToneFn: (val) => (val <= 5 ? "var(--pass)" : val <= 15 ? "var(--warn)" : "var(--fail)"),
        thresholdPct: 5,
        thresholdLabel: "≤5% FPR target",
        emptyText: "No per-category non-AI false-positive breakdown recorded for this model yet.",
      });

      chartsEl.innerHTML = `${genChart}${negChart}`;
    }

    if (localEl) {
      const localDetectors = Array.isArray(bench.localDetectors) ? bench.localDetectors : [];
      if (localDetectors.length === 0) {
        localEl.hidden = true;
        localEl.innerHTML = "";
      } else {
        localEl.hidden = false;
        localEl.innerHTML = `
          <span class="filter-label benchmark-sub-label">Deterministic Local Watermark &amp; Pixel-Forensic Benchmark Rates</span>
          <div class="benchmark-local-grid">
            ${localDetectors
              .map(
                (det) => `
                <div class="mini-stat">
                  <div class="provider-card-head">
                    <strong>${esc(det.label)}</strong>
                    <span class="pill">${esc(det.layer)}</span>
                  </div>
                  <div class="benchmark-local-metrics mono">
                    <span>Recall: <strong>${esc(fmtPct(det.recallPct))}</strong></span>
                    <span>FPR: <strong class="${det.fprPct !== null && det.fprPct <= 1 ? "text-pass" : "text-warn"}">${esc(fmtPct(det.fprPct))}</strong></span>
                    ${det.medianMs !== null ? `<span>Median: <strong>${esc(fmtMs(det.medianMs))}</strong></span>` : ""}
                  </div>
                  ${det.summary ? `<p class="detail-note">${esc(det.summary)}</p>` : ""}
                </div>
              `,
              )
              .join("")}
          </div>
        `;
      }
    }

    if (limitsEl) {
      const limits = Array.isArray(bench.limitations) ? bench.limitations : [];
      limitsEl.innerHTML = `
        <span class="filter-label benchmark-sub-label">Measured Benchmark Limitations &amp; Calibration Boundary</span>
        <ul class="check-list">
          ${limits.map((lim) => `<li><span class="check-icon pending">!</span><span>${esc(lim)}</span></li>`).join("")}
        </ul>
      `;
    }
  }

  function renderAll() {
    updateRunControls();
    renderLogs();

    const empty = document.getElementById("empty-state");
    const panels = document.querySelectorAll("main .panel");
    if (!state.latest) {
      if (empty) empty.hidden = false;
      panels.forEach((p) => {
        p.hidden = true;
      });
      return;
    }

    if (empty) empty.hidden = true;
    panels.forEach((p) => {
      p.hidden = false;
    });

    const snap = state.latest;
    renderOverview(snap);
    renderTrends(state.history, snap);
    renderCoverage(snap.coverageMatrix);
    renderTransformMatrix(snap.transformMatrix);
    renderGuardrails(snap.guardrails);
    renderTrustAndProviders(snap);
    renderAiBenchmark(snap.aiDetectionBenchmark);

    const footerRt = document.getElementById("footer-runtime");
    if (footerRt) {
      footerRt.textContent = `Node ${snap.runtime?.node || "?"} (${snap.runtime?.platform || "?"}) · Schema v${snap.schemaVersion}`;
    }
  }

  async function triggerRun(mode) {
    if (state.offline || state.runState.running) return;
    setLogsDrawerOpen(true);
    try {
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      const body = await res.json();
      if (!res.ok) {
        state.logs.push({
          ts: new Date().toISOString(),
          stream: "stderr",
          line: body.error || `Run request rejected (HTTP ${res.status})`,
        });
        renderLogs();
      }
    } catch (err) {
      state.logs.push({
        ts: new Date().toISOString(),
        stream: "stderr",
        line: `Failed to reach local server: ${err instanceof Error ? err.message : String(err)}`,
      });
      renderLogs();
    }
  }

  function connectEvents() {
    if (state.offline || typeof EventSource === "undefined") return;
    const es = new EventSource("/api/events");

    es.addEventListener("state", (evt) => {
      try {
        const data = JSON.parse(evt.data);
        state.runState = {
          running: Boolean(data.running),
          mode: data.mode,
          runId: data.runId,
          currentStep: data.currentStep,
          lastExitCode: data.lastExitCode,
          steps: data.steps || {},
        };
        if (Array.isArray(data.logs)) {
          state.logs = data.logs;
        }
        updateRunControls();
        renderLogs();
      } catch {
        // ignore malformed event
      }
    });

    es.addEventListener("run_start", (evt) => {
      try {
        const data = JSON.parse(evt.data);
        state.runState = {
          running: true,
          mode: data.mode,
          runId: data.runId,
          currentStep: "initializing",
          lastExitCode: null,
          steps: {},
        };
        state.logs = [];
        updateRunControls();
        renderLogs();
      } catch {
        // ignore
      }
    });

    es.addEventListener("step", (evt) => {
      try {
        const data = JSON.parse(evt.data);
        if (data.step) {
          state.runState.currentStep = data.step;
          state.runState.steps[data.step] = data;
        }
        updateRunControls();
        renderLogs();
      } catch {
        // ignore
      }
    });

    es.addEventListener("log", (evt) => {
      try {
        const entry = JSON.parse(evt.data);
        state.logs.push(entry);
        if (state.logs.length > 400) state.logs.shift();
        renderLogs();
      } catch {
        // ignore
      }
    });

    es.addEventListener("run_complete", (evt) => {
      try {
        const data = JSON.parse(evt.data);
        state.runState.running = false;
        state.runState.currentStep = null;
        state.runState.lastExitCode = data.exitCode;
        if (data.latest) state.latest = data.latest;
        if (Array.isArray(data.history)) state.history = data.history;
        renderAll();
      } catch {
        // ignore
      }
    });
  }

  async function bootstrap() {
    initTheme();

    const btnQuick = document.getElementById("btn-run-quick");
    const btnFull = document.getElementById("btn-run-full");
    const btnLogs = document.getElementById("btn-toggle-logs");
    const btnCloseLogs = document.getElementById("btn-close-logs");
    const searchInput = document.getElementById("coverage-search");

    if (btnQuick) {
      btnQuick.addEventListener("click", () => {
        void triggerRun("quick");
      });
    }
    if (btnFull) {
      btnFull.addEventListener("click", () => {
        void triggerRun("full");
      });
    }
    if (btnLogs) {
      btnLogs.addEventListener("click", () => {
        const drawer = document.getElementById("console-drawer");
        setLogsDrawerOpen(Boolean(drawer?.hidden));
      });
    }
    if (btnCloseLogs) btnCloseLogs.addEventListener("click", () => setLogsDrawerOpen(false));
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        state.filters.search = e.target.value || "";
        if (state.latest) renderCoverage(state.latest.coverageMatrix);
      });
    }

    // Offline static snapshot hydration (`.cache/validation-results/dashboard.html`)
    const embeddedEl = document.getElementById("validation-snapshot-data");
    if (embeddedEl && embeddedEl.textContent) {
      try {
        const payload = JSON.parse(embeddedEl.textContent);
        state.offline = Boolean(payload.offline);
        state.latest = payload.latest ?? null;
        state.history = Array.isArray(payload.history) ? payload.history : [];
        renderAll();
        return;
      } catch {
        // fallback to API fetch if embedded JSON was invalid
      }
    }

    try {
      const res = await fetch("/api/latest", { cache: "no-store" });
      if (res.ok) {
        const body = await res.json();
        state.latest = body.latest ?? null;
        state.history = Array.isArray(body.history) ? body.history : [];
        if (body.runState) state.runState = body.runState;
      }
    } catch {
      // keep empty state if API unreachable
    }

    renderAll();
    connectEvents();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      void bootstrap();
    });
  } else {
    void bootstrap();
  }
})();
