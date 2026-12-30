#!/usr/bin/env node
/**
 * End-to-end Playwright test suite for Slop Check · Image Facts (Blood edition).
 *
 * Zero repo-level npm lockfile required: dynamically loads `playwright-core`
 * (or `playwright`) from `PLAYWRIGHT_MODULE`, standard Node resolution, or the
 * local developer fallback path, and either targets `TARGET_URL` or spawns the
 * freshly built Blood server on an ephemeral `127.0.0.1` port.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";

const LOCAL_PW_FALLBACK = "/home/james/git/t3code/scripts/node_modules/playwright-core/index.mjs";
const LOCAL_CHROME_FALLBACK =
  "/home/james/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome";

async function loadPlaywright() {
  const envMod = process.env.PLAYWRIGHT_MODULE;
  if (envMod) {
    const target = existsSync(envMod) ? pathToFileURL(resolve(envMod)).href : envMod;
    return import(target);
  }
  for (const pkg of ["playwright-core", "playwright"]) {
    try {
      return await import(pkg);
    } catch {
      // Try next candidate.
    }
  }
  if (existsSync(LOCAL_PW_FALLBACK)) {
    return import(pathToFileURL(LOCAL_PW_FALLBACK).href);
  }
  throw new Error(
    "Could not load playwright-core or playwright. Set PLAYWRIGHT_MODULE=/path/to/playwright-core/index.mjs or install playwright-core.",
  );
}

function resolveChromiumExecutable(chromium) {
  const envPath =
    process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || process.env.CHROME_PATH || "";
  if (envPath) {
    if (!existsSync(envPath)) {
      throw new Error(`Configured Chromium executable does not exist: ${envPath}`);
    }
    return envPath;
  }
  try {
    const bundled = chromium.executablePath();
    if (bundled && existsSync(bundled)) return bundled;
  } catch {
    // Fall through to cache lookup.
  }
  if (existsSync(LOCAL_CHROME_FALLBACK)) {
    return LOCAL_CHROME_FALLBACK;
  }
  const cacheDir = join(homedir(), ".cache/ms-playwright");
  if (existsSync(cacheDir)) {
    const dirs = readdirSync(cacheDir)
      .filter((d) => /^chromium-\d+$/.test(d))
      .sort()
      .reverse();
    for (const dir of dirs) {
      const candidate = join(cacheDir, dir, "chrome-linux64/chrome");
      if (existsSync(candidate)) return candidate;
    }
  }
  return undefined;
}

function resolveServerBinary() {
  const candidates = [
    process.env.BLOOD_SERVER_BIN,
    resolve(REPO_ROOT, "target/release/blood-provenance"),
    "/tmp/blood-provenance-e2e",
    resolve(REPO_ROOT, "blood-provenance"),
    "/app/blood-provenance",
  ].filter(Boolean);
  for (const candidate of candidates) {
    if (existsSync(candidate)) return candidate;
  }
  throw new Error(
    `Blood server binary not found. Build it first:\n` +
      `  blood build --frozen --release -o target/release/blood-provenance prov_cli.main\n` +
      `or set BLOOD_SERVER_BIN=/path/to/blood-provenance (or TARGET_URL=http://127.0.0.1:8080).`,
  );
}

function getFreePort() {
  return new Promise((resolvePort, rejectPort) => {
    const srv = createServer();
    srv.unref();
    srv.on("error", rejectPort);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => rejectPort(new Error("Could not allocate ephemeral TCP port.")));
        return;
      }
      const { port } = addr;
      srv.close((err) => (err ? rejectPort(err) : resolvePort(port)));
    });
  });
}

async function waitForHealth(baseUrl, timeoutMs = 15_000, getLogs = () => "") {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`, {
        signal: AbortSignal.timeout(2_000),
      });
      if (res.ok) {
        const body = await res.json();
        if (body && body.ok === true) return body;
      }
      lastErr = new Error(`HTTP ${res.status}`);
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  const logs = getLogs();
  throw new Error(
    `Server at ${baseUrl}/health did not become ready within ${timeoutMs}ms (${lastErr}).${logs ? `\nServer logs:\n${logs}` : ""}`,
  );
}

async function startLocalServer() {
  const wasmPath = resolve(REPO_ROOT, "assets/wasm/prov_wasm.wasm");
  if (!existsSync(wasmPath)) {
    throw new Error(
      `Missing ${wasmPath}. Build Wasm first:\n` +
        `  blood build --frozen --release --target wasm32-unknown-unknown --emit cdylib -o assets/wasm/prov_wasm.wasm prov_wasm`,
    );
  }
  const uiWasmPath = resolve(REPO_ROOT, "assets/wasm/prov_ui.wasm");
  if (!existsSync(uiWasmPath)) {
    throw new Error(
      `Missing ${uiWasmPath}. Build UI island Wasm first:\n` +
        `  blood build --frozen --release --target wasm32-unknown-unknown --emit cdylib -o assets/wasm/prov_ui.wasm prov_ui_wasm.bw_call`,
    );
  }
  const bin = resolveServerBinary();
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const logs = [];
  const child = spawn(bin, ["serve", "--host", "127.0.0.1", "--port", String(port)], {
    cwd: REPO_ROOT,
    stdio: ["ignore", "pipe", "pipe"],
  });
  child.stdout.on("data", (chunk) => logs.push(chunk.toString("utf8")));
  child.stderr.on("data", (chunk) => logs.push(chunk.toString("utf8")));

  const stop = async () => {
    if (child.exitCode !== null || child.killed) return;
    child.kill("SIGTERM");
    await new Promise((done) => {
      const timer = setTimeout(() => {
        if (child.exitCode === null) child.kill("SIGKILL");
        done();
      }, 3_000);
      child.once("exit", () => {
        clearTimeout(timer);
        done();
      });
    });
  };

  try {
    await waitForHealth(baseUrl, 15_000, () => logs.join(""));
    return { baseUrl, stop, bin };
  } catch (err) {
    await stop();
    throw err;
  }
}

function attachErrorTracker(page) {
  const errors = {
    consoleErrors: [],
    pageErrors: [],
    httpErrors: [],
    requestFailures: [],
  };

  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => {
    errors.pageErrors.push(err instanceof Error ? err.message : String(err));
  });
  page.on("response", (res) => {
    if (res.status() >= 400) {
      errors.httpErrors.push(`${res.status()} ${res.request().method()} ${res.url()}`);
    }
  });
  page.on("requestfailed", (req) => {
    const reason = req.failure()?.errorText || "failed";
    errors.requestFailures.push(`${req.method()} ${req.url()} (${reason})`);
  });

  return {
    assertClean(stepLabel) {
      const problems = [
        ...errors.consoleErrors.map((e) => `console.error: ${e}`),
        ...errors.pageErrors.map((e) => `pageerror: ${e}`),
        ...errors.httpErrors.map((e) => `http>=400: ${e}`),
        ...errors.requestFailures.map((e) => `requestfailed: ${e}`),
      ];
      assert.equal(
        problems.length,
        0,
        `Unexpected runtime/network errors during "${stepLabel}":\n  - ${problems.join("\n  - ")}`,
      );
    },
  };
}

async function waitForLanding(page) {
  await page.locator("#intake-section").waitFor({ state: "visible", timeout: 20_000 });
}

async function resetToLanding(page) {
  const intakeVisible = await page.locator("#intake-section").isVisible().catch(() => false);
  if (intakeVisible) return;
  const brandBtn = page.locator("#brand-reset-btn");
  await brandBtn.click();
  await waitForLanding(page);
}

async function waitForResultDone(page) {
  const region = page.locator('#result-region[data-outcome="done"]');
  await region.waitFor({ state: "visible", timeout: 25_000 });
  return region;
}

async function run() {
  const targetEnv = (process.env.TARGET_URL || "").trim().replace(/\/+$/, "");
  let server = null;
  let browser = null;

  const cleanupSignal = async () => {
    if (browser) await browser.close().catch(() => {});
    if (server) await server.stop().catch(() => {});
    process.exit(130);
  };
  process.once("SIGINT", cleanupSignal);
  process.once("SIGTERM", cleanupSignal);

  const results = [];
  let passed = 0;
  let failed = 0;

  try {
    const pw = await loadPlaywright();
    const chromium = pw.chromium;
    assert.ok(chromium, "Playwright module did not expose chromium.");
    const executablePath = resolveChromiumExecutable(chromium);

    let baseUrl;
    if (targetEnv) {
      baseUrl = targetEnv;
      await waitForHealth(baseUrl, 15_000);
      console.log(`E2E target: ${baseUrl} (external TARGET_URL)`);
    } else {
      server = await startLocalServer();
      baseUrl = server.baseUrl;
      console.log(`E2E target: ${baseUrl} (spawned ${server.bin})`);
    }

    browser = await chromium.launch({
      headless: true,
      executablePath,
      args: ["--no-sandbox", "--disable-dev-shm-usage"],
    });

    const context = await browser.newContext({
      viewport: { width: 1366, height: 900 },
    });
    const page = await context.newPage();
    page.setDefaultTimeout(20_000);
    const tracker = attachErrorTracker(page);

    async function test(name, fn) {
      const t0 = Date.now();
      try {
        await fn();
        tracker.assertClean(name);
        const ms = Date.now() - t0;
        passed += 1;
        results.push({ name, ok: true, ms });
        console.log(`  PASS  ${name} (${ms}ms)`);
      } catch (err) {
        const ms = Date.now() - t0;
        failed += 1;
        results.push({ name, ok: false, ms, err });
        console.error(`  FAIL  ${name} (${ms}ms)`);
        console.error(`        ${err instanceof Error ? err.message : String(err)}`);
      }
    }

    // 1. Home page, header dialogs, and Auto|Light|Dark theme toggle
    await test("Home / loads with 0 errors, What we check & Privacy dialogs, and Auto|Light|Dark theme toggle", async () => {
      const res = await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });
      assert.ok(res && res.status() === 200, `Expected HTTP 200 at /, got ${res?.status()}`);
      assert.equal(await page.title(), "Slop Check · Image Facts");
      await waitForLanding(page);

      const stamp = await page.locator("#app-status-stamp").innerText();
      assert.match(stamp, /On this device/i);
      assert.match(stamp, /0 bytes sent/i);

      // "What we check" dialog
      await page.locator("#app-header-nav button", { hasText: "What we check" }).click();
      const coverageDialog = page.locator('dialog[aria-label="What we check"]');
      await coverageDialog.waitFor({ state: "visible" });
      assert.match(await coverageDialog.innerText(), /C2PA/);
      await coverageDialog.locator("button", { hasText: "Close" }).click();
      await coverageDialog.waitFor({ state: "hidden" });

      // "Privacy" dialog
      await page.locator("#app-header-nav button", { hasText: "Privacy" }).click();
      const privacyDialog = page.locator('dialog[aria-label="Your privacy"]');
      await privacyDialog.waitFor({ state: "visible" });
      assert.match(await privacyDialog.innerText(), /Blood WebAssembly/);
      await privacyDialog.locator("button", { hasText: "Close" }).click();
      await privacyDialog.waitFor({ state: "hidden" });

      // Theme toggle: Light -> Dark -> Auto
      for (const pref of ["light", "dark", "auto"]) {
        await page
          .locator(`fieldset.theme-toggle label.theme-option:has(input[value="${pref}"])`)
          .click();
        const themeState = await page.evaluate(() => ({
          pref: document.documentElement.dataset.themePref,
          theme: document.documentElement.dataset.theme,
        }));
        assert.equal(themeState.pref, pref);
        if (pref === "light" || pref === "dark") {
          assert.equal(themeState.theme, pref);
        } else {
          assert.ok(themeState.theme === "light" || themeState.theme === "dark");
        }
      }
    });

    // 2. All 4 bundled samples, exact verdicts, mandatory caveat, and Plain | Full label toggle
    const SAMPLES = [
      {
        name: "signed-photo.jpg",
        title: "Image history found",
        pillKind: "credentials",
        pillLabel: "Signed record, signer unverified",
        fullCheck: /cafc48c53e651f7ba4622d1f72783827074211e42b9634cc863ec3be3c7651b3/i,
      },
      {
        name: "ai-metadata.webp",
        title: "Possible AI involvement",
        pillKind: "ai-related",
        pillLabel: "Unverified AI clue",
        fullCheck: /WEBP/i,
      },
      {
        name: "unmarked-ai.webp",
        title: "No background information found",
        pillKind: "no-signals",
        pillLabel: "No supported signal found",
        fullCheck: /None attached/i,
      },
      {
        name: "unmarked-photo.png",
        title: "No background information found",
        pillKind: "no-signals",
        pillLabel: "No supported signal found",
        fullCheck: /PNG/i,
      },
    ];

    await test("All 4 bundled samples verify exact verdicts, caveat, and Plain | Full label toggle", async () => {
      for (const sample of SAMPLES) {
        await waitForLanding(page);
        await page.locator(`button.sample-card[data-sample="${sample.name}"]`).click();
        await waitForResultDone(page);

        const title = (await page.locator(".pf-answer h3").innerText()).trim();
        assert.equal(title, sample.title, `${sample.name} headline title mismatch`);

        const pill = page.locator(".verdict-pill");
        assert.equal(
          await pill.getAttribute("data-kind"),
          sample.pillKind,
          `${sample.name} verdict pill kind mismatch`,
        );
        assert.equal(
          (await pill.textContent() || "").trim(),
          sample.pillLabel,
          `${sample.name} verdict pill label mismatch`,
        );

        const caveat = (await page.locator(".pf-foot .caveat").innerText()).trim();
        assert.equal(caveat, NEGATIVE_CAVEAT, `${sample.name} missing mandatory caveat`);

        // Plain | Full label toggle
        const plainBtn = page.locator(".pf-density button", { hasText: "Plain" });
        const fullBtn = page.locator(".pf-density button", { hasText: "Full label" });
        assert.equal(await plainBtn.getAttribute("aria-pressed"), "true");
        assert.equal(await page.locator(".pf-full-block").count(), 0);

        await fullBtn.click();
        assert.equal(await fullBtn.getAttribute("aria-pressed"), "true");
        const fullText = await page.locator(".pf-full-block").innerText();
        assert.match(fullText, /SHA-256/);
        assert.match(fullText, sample.fullCheck, `${sample.name} Full label detail mismatch`);

        await plainBtn.click();
        assert.equal(await plainBtn.getAttribute("aria-pressed"), "true");
        assert.equal(await page.locator(".pf-full-block").count(), 0);

        await page.locator("#check-another-btn").click();
      }
      await waitForLanding(page);
    });

    // 3. P-521 / ES512 C2PA JPEG verified directly in browser Blood Wasm
    await test("P-521/ES512 C2PA JPEG verifies directly in browser Blood Wasm", async () => {
      await resetToLanding(page);
      const p521Path = resolve(REPO_ROOT, "tests/fixtures/images/p521-es512-c2pa.jpg");
      await page.locator("#image-input").setInputFiles(p521Path);
      await waitForResultDone(page);

      assert.equal((await page.locator(".pf-answer h3").innerText()).trim(), "Image history found");
      assert.equal(await page.locator(".verdict-pill").getAttribute("data-kind"), "credentials");
      assert.equal(
        (await page.locator(".verdict-pill").textContent() || "").trim(),
        "Signed record, signer unverified",
      );

      // Verify ES512 + signer details in Full label and Technical C2PA card
      await page.locator(".pf-density button", { hasText: "Full label" }).click();
      const fullText = await page.locator(".pf-full-block").innerText();
      assert.match(fullText, /Blood P521 Test/);
      assert.match(fullText, /outside the trust list/i);

      await page.locator("#tab-technical").click();
      const c2paCard = page.locator(".c2pa-card");
      await c2paCard.waitFor({ state: "visible" });
      const c2paText = await c2paCard.innerText();
      assert.match(c2paText, /Valid signature · untrusted signer/i);
      assert.match(c2paText, /P521 Leaf Signer/);
      assert.match(c2paText, /Blood P521 Test/);
      assert.match(c2paText, /Es512/i);
    });

    // 4. Spot AI Guide (6 interactive checkboxes)
    await test("Spot AI Guide provides 6 interactive checkboxes with live count and clear", async () => {
      await page.locator("#tab-guide").click();
      const checklist = page.locator(".spotter-checklist");
      await checklist.waitFor({ state: "visible" });
      const boxes = checklist.locator('input[type="checkbox"]');
      assert.equal(await boxes.count(), 6, "Expected exactly 6 Spot AI Guide checkboxes");
      assert.match(
        await checklist.locator(".spotter-takeaway").innerText(),
        /Tick anything that looks unusual/i,
      );

      await boxes.nth(0).check();
      assert.equal((await checklist.locator(".spotter-count").innerText()).trim(), "1 spotted");
      assert.match(
        await checklist.locator(".spotter-takeaway").innerText(),
        /You spotted 1 unusual detail/i,
      );

      await boxes.nth(2).check();
      await boxes.nth(5).check();
      assert.equal((await checklist.locator(".spotter-count").innerText()).trim(), "3 spotted");
      assert.match(
        await checklist.locator(".spotter-takeaway").innerText(),
        /You spotted 3 unusual details/i,
      );

      await checklist.locator(".spotter-clear-btn").click();
      assert.equal(await checklist.locator(".spotter-count").count(), 0);
      for (let i = 0; i < 6; i += 1) {
        assert.equal(await boxes.nth(i).isChecked(), false);
      }
    });

    // 5. Privacy & Clean (lossless clean copy + opt-in sensitive reveal on jpeg-camera-leica-gps.jpg)
    await test("Privacy & Clean scrubs losslessly and gates GPS reveal behind opt-in on jpeg-camera-leica-gps.jpg", async () => {
      await resetToLanding(page);
      const gpsPath = resolve(REPO_ROOT, "tests/fixtures/images/jpeg-camera-leica-gps.jpg");
      await page.locator("#image-input").setInputFiles(gpsPath);
      await waitForResultDone(page);

      // GPS badge present, raw coordinates NOT leaked by default
      assert.equal((await page.locator("#tab-privacy .workbench-tab-badge").innerText()).trim(), "GPS");
      const defaultText = await page.locator("main").innerText();
      assert.equal(/-33\.86|151\.20/.test(defaultText), false, "Raw GPS leaked before opt-in reveal");

      await page.locator("#tab-privacy").click();
      await page.locator(".privacy-summary-card").waitFor({ state: "visible" });
      assert.match(await page.locator(".privacy-summary-card").innerText(), /High risk/i);

      // Lossless clean copy
      assert.equal(await page.locator("#scrub-download-btn").isDisabled(), true);
      await page.locator("#scrub-run-btn").click();
      await page.locator("#scrub-result").waitFor({ state: "visible" });
      const scrubStatus = await page.locator("#scrub-status").innerText();
      assert.match(scrubStatus, /Clean copy ready/i);
      assert.equal(await page.locator("#scrub-download-btn").isDisabled(), false);

      // Opt-in sensitive reveal
      assert.equal(await page.locator("#sensitive-panel").isHidden(), true);
      await page.locator("#sensitive-reveal-btn").click();
      await page.locator("#sensitive-panel").waitFor({ state: "visible" });
      assert.match(
        await page.locator("#sensitive-status").innerText(),
        /prov_wasm_inspect_sensitive_json/i,
      );
      const sensitiveText = await page.locator("#sensitive-panel").innerText();
      assert.match(sensitiveText, /Latitude/i);
      assert.match(sensitiveText, /Longitude/i);
      assert.match(sensitiveText, /-33\.86|33\.86/);
      assert.match(sensitiveText, /151\.20/);

      // Hide again
      await page.locator("#sensitive-reveal-btn").click();
      assert.equal(await page.locator("#sensitive-panel").isHidden(), true);
    });

    // 6. Technical Forensic Lab (maps, histogram, ELA slider, Loupe click readout)
    await test("Technical Forensic Lab renders maps, histogram, live ELA slider, and Loupe pixel readout", async () => {
      await resetToLanding(page);
      await page.locator('button.sample-card[data-sample="signed-photo.jpg"]').click();
      await waitForResultDone(page);

      await page.locator("#tab-technical").click();
      const lab = page.locator("#forensic-lab[data-map-count]");
      await lab.waitFor({ state: "visible", timeout: 25_000 });
      const mapCount = Number(await lab.getAttribute("data-map-count"));
      assert.ok(mapCount >= 20, `Expected >= 20 forensic maps, got ${mapCount}`);

      const cardCount = await page.locator(".forensic-map-card").count();
      assert.ok(cardCount >= 20, `Expected >= 20 map cards, got ${cardCount}`);

      // Select SRM Noise map and confirm stage label updates, split curtain clips right half, and no broken images/giant SVGs
      await page.locator('.forensic-map-card[data-map-id="noise"]').click();
      assert.equal(
        (await page.locator(".forensic-stage-map-label").textContent() || "").trim(),
        "SRM Noise (3×3)",
      );
      await page.locator("#split-curtain").evaluate((el) => {
        el.value = "30";
        el.dispatchEvent(new Event("input", { bubbles: true }));
      });
      const stageCheck = await page.evaluate(() => {
        const st = document.getElementById("forensic-stage");
        const mapImg = st?.querySelector(".forensic-stage-map");
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        const nullTexts = [];
        let node;
        while ((node = walker.nextNode())) {
          const t = node.textContent.trim();
          if (t === "null" || t === "undefined") nullTexts.push(t);
        }
        const giantIcons = Array.from(document.querySelectorAll("svg.icon")).filter((s) => {
          const r = s.getBoundingClientRect();
          return r.width > 64 || r.height > 64;
        }).length;
        const brokenVisibleImgs = Array.from(document.querySelectorAll("img")).filter(
          (i) => !i.hidden && getComputedStyle(i).display !== "none" && (!i.complete || i.naturalWidth === 0),
        ).length;
        return {
          mode: st?.dataset.stageMode,
          mapClip: mapImg ? getComputedStyle(mapImg).clipPath : "",
          nullTexts: nullTexts.length,
          giantIcons,
          brokenVisibleImgs,
        };
      });
      assert.equal(stageCheck.mode, "split");
      assert.equal(stageCheck.mapClip, "inset(0px 0px 0px 30%)");
      assert.equal(stageCheck.nullTexts, 0, "Unexpected literal null/undefined text in DOM");
      assert.equal(stageCheck.giantIcons, 0, "Unconstrained SVG icon exceeded 64px");
      assert.equal(stageCheck.brokenVisibleImgs, 0, "Visible broken <img> found");

      // Non-spatial 2D FFT spectrum switches to standalone mode without split overlay
      await page.locator('.forensic-map-card[data-map-id="fft"]').click();
      const fftCheck = await page.evaluate(() => ({
        mode: document.getElementById("forensic-stage")?.dataset.stageMode,
        origHidden: Boolean(document.querySelector(".forensic-stage-original")?.hidden),
        sliderDisabled: Boolean(document.getElementById("split-curtain")?.disabled),
      }));
      assert.equal(fftCheck.mode, "standalone");
      assert.equal(fftCheck.origHidden, true);
      assert.equal(fftCheck.sliderDisabled, true);
      await page.locator('.forensic-map-card[data-map-id="ela"]').click();

      // Verify histogram canvas rendered non-uniform pixels
      const histStats = await page.evaluate(() => {
        const c = document.getElementById("forensic-histogram-canvas");
        if (!c || !(c instanceof HTMLCanvasElement)) return null;
        const c2d = c.getContext("2d");
        const data = c2d.getImageData(0, 0, c.width, c.height).data;
        const distinct = new Set();
        for (let i = 0; i < data.length; i += 64) {
          distinct.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
          if (distinct.size > 10) break;
        }
        return { width: c.width, height: c.height, distinctColors: distinct.size };
      });
      assert.ok(histStats && histStats.width > 0 && histStats.height > 0);
      assert.ok(histStats.distinctColors > 3, "Histogram canvas appears blank");

      // Adjust ELA quality slider to 72 and verify live prov_wasm_ela_png render
      await page.locator("#ela-quality").evaluate((el) => {
        el.value = "72";
        el.dispatchEvent(new Event("input", { bubbles: true }));
        el.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await page.waitForFunction(
        () =>
          document.getElementById("ela-quality-value")?.textContent?.trim() === "72" &&
          /Live ELA rendered at Q72/i.test(
            document.getElementById("ela-live-status")?.textContent || "",
          ),
      );

      // Loupe click readout on source canvas
      const loupe = page.locator("#forensic-lab .forensic-loupe");
      await loupe.waitFor({ state: "visible" });
      await page.waitForFunction(() => {
        const el = document.querySelector("#forensic-lab .forensic-loupe");
        return Boolean(el && /^#[0-9A-F]{6}$/.test(el.dataset.loupeHex || ""));
      });

      const sourceCanvas = loupe.locator(".forensic-loupe-source-canvas");
      await sourceCanvas.scrollIntoViewIfNeeded();
      const box = await sourceCanvas.boundingBox();
      assert.ok(box && box.width > 20 && box.height > 20, "Loupe source canvas has no bounding box");

      await sourceCanvas.click({
        position: { x: Math.round(box.width * 0.25), y: Math.round(box.height * 0.25) },
      });
      const pt1 = await loupe.evaluate((el) => ({
        x: el.dataset.loupeX,
        y: el.dataset.loupeY,
        rgb: el.dataset.loupeRgb,
        hex: el.dataset.loupeHex,
        ycbcr: el.dataset.loupeYcbcr,
      }));
      assert.match(pt1.hex || "", /^#[0-9A-F]{6}$/);
      assert.match(pt1.rgb || "", /^\d+,\d+,\d+$/);
      assert.match(pt1.ycbcr || "", /^\d+,\d+,\d+$/);

      await sourceCanvas.click({
        position: { x: Math.round(box.width * 0.75), y: Math.round(box.height * 0.75) },
      });
      const pt2 = await loupe.evaluate((el) => ({
        x: el.dataset.loupeX,
        y: el.dataset.loupeY,
        hex: el.dataset.loupeHex,
      }));
      assert.match(pt2.hex || "", /^#[0-9A-F]{6}$/);
      assert.ok(
        pt1.x !== pt2.x || pt1.y !== pt2.y,
        `Loupe click did not move sampled pixel (${pt1.x},${pt1.y} vs ${pt2.x},${pt2.y})`,
      );
    });

    // 7. Compare mode (side-by-side, split curtain, pixel diff, synchronized loupe)
    await test("Compare mode renders A/B comparison, pHash/dHash, split curtain, pixel diff, and synced loupe", async () => {
      // Add a second image to the active session queue
      const secondImg = resolve(REPO_ROOT, "public/examples/ai-metadata.webp");
      await page.locator("#image-input").setInputFiles(secondImg);
      await page.locator("#session-queue").waitFor({ state: "visible" });
      await page.waitForFunction(
        () => document.querySelectorAll('#session-queue .queue-frame[data-status="done"]').length >= 2,
      );

      await page.locator('#session-queue button[data-view="compare"]').click();
      await page.locator("#compare-view").waitFor({ state: "visible" });
      await page.locator("#compare-summary").waitFor({ state: "visible" });

      const summaryText = await page.locator("#compare-summary").innerText();
      assert.match(summaryText, /pHash distance/i);
      assert.match(summaryText, /dHash distance/i);
      assert.ok((await page.locator(".compare-table tbody tr").count()) > 0);
      assert.equal(await page.locator("#compare-loupe-card .forensic-loupe").count(), 2);

      // Split curtain mode
      await page.locator('button[data-compare-mode="split"]').click();
      await page.locator("#compare-split-stage").waitFor({ state: "visible" });
      await page.locator("#compare-split").waitFor({ state: "visible" });

      // Pixel diff mode
      await page.locator('button[data-compare-mode="diff"]').click();
      await page.locator("#compare-diff-panel").waitFor({ state: "visible" });

      // Return to dossier view
      await page.locator('#session-queue button[data-view="dossier"]').click();
      await waitForResultDone(page);
    });

    // 8. Screenshot Crop & Poster Rectify drawers
    await test("Screenshot Crop and Poster Rectify drawers open, process via Blood Wasm, and close cleanly", async () => {
      await resetToLanding(page);
      const shotPath = resolve(REPO_ROOT, "tests/fixtures/images/png-retina-screenshot.png");
      await page.locator("#image-input").setInputFiles(shotPath);
      await waitForResultDone(page);

      // Screenshot Crop drawer
      await page.locator("#open-screenshot-drawer").click();
      const cropDialog = page.locator('dialog[data-drawer="screenshot-crop"][open]');
      await cropDialog.waitFor({ state: "visible" });
      await cropDialog.locator("#crop-canvas").waitFor({ state: "visible" });
      await cropDialog.locator("#crop-preview").waitFor({ state: "visible", timeout: 20_000 });
      await page.waitForFunction(
        () => !document.getElementById("crop-inspect-btn")?.disabled,
        null,
        { timeout: 20_000 },
      );
      assert.equal(await cropDialog.locator("#crop-download-btn").isDisabled(), false);
      await cropDialog.locator(".drawer-close").click();
      await cropDialog.waitFor({ state: "hidden" });

      // Poster Rectify drawer
      await page.locator("#open-poster-drawer").click();
      const posterDialog = page.locator('dialog[data-drawer="poster-rectify"][open]');
      await posterDialog.waitFor({ state: "visible" });
      await posterDialog.locator("#poster-canvas").waitFor({ state: "visible" });
      await page.waitForFunction(
        () =>
          !/Detecting poster quadrilateral/i.test(
            document.getElementById("poster-detect-status")?.textContent || "",
          ),
        null,
        { timeout: 20_000 },
      );
      await posterDialog.locator("#poster-preview").waitFor({ state: "visible", timeout: 20_000 });
      await page.waitForFunction(
        () => !document.getElementById("poster-inspect-btn")?.disabled,
        null,
        { timeout: 20_000 },
      );
      assert.equal(await posterDialog.locator("#poster-download-btn").isDisabled(), false);
      await posterDialog.locator(".drawer-close").click();
      await posterDialog.waitFor({ state: "hidden" });
    });

    // 9. /zero-js route (0 scripts, script-src 'none')
    await test("/zero-js serves zero scripts and strict script-src 'none' CSP", async () => {
      const res = await page.goto(`${baseUrl}/zero-js`, { waitUntil: "domcontentloaded" });
      assert.ok(res && res.status() === 200, `Expected HTTP 200 at /zero-js, got ${res?.status()}`);
      const headers = res.headers();
      const csp = headers["content-security-policy"] || "";
      assert.match(csp, /script-src 'none'/, `Expected script-src 'none' in CSP, got: ${csp}`);
      assert.equal(headers["x-content-type-options"], "nosniff");

      const scriptCount = await page.evaluate(() => document.querySelectorAll("script").length);
      assert.equal(scriptCount, 0, `Expected 0 <script> tags on /zero-js, found ${scriptCount}`);

      const inlineHandlers = await page.evaluate(
        () =>
          document.querySelectorAll("[onclick],[onload],[onerror],[onchange],[onsubmit]").length,
      );
      assert.equal(inlineHandlers, 0, `Expected 0 inline event handlers on /zero-js`);

      await page.locator('form[action="/inspect"]').waitFor({ state: "visible" });
    });

    await context.close();
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (server) await server.stop().catch(() => {});
  }

  console.log(`\nE2E summary: ${passed} passed, ${failed} failed (${results.length} total)`);
  process.exit(failed === 0 && passed > 0 ? 0 : 1);
}

run().catch((err) => {
  console.error(err instanceof Error ? err.stack || err.message : String(err));
  process.exit(2);
});
