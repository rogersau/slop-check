import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";

import {
  NEGATIVE_CAVEAT,
  PROV_WASM_ABI_VERSION,
  fullInspect,
  initWasm,
  probeBytes,
  quickInspect,
  sanitizeResultForStorage,
} from "./lib/wasmEngine.js";

const EXTENSION_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(EXTENSION_DIR, "..");
const FIXTURES_DIR = resolve(REPO_ROOT, "tests/fixtures/images");
const EXAMPLES_DIR = resolve(REPO_ROOT, "public/examples");
const TRUST_PEM_PATH = resolve(REPO_ROOT, "assets/trust/c2pa-trust-list.pem");
const WASM_PATH = process.env.PROV_WASM_PATH || "/tmp/prov_wasm_ext_test.wasm";

function readBytes(path) {
  return new Uint8Array(readFileSync(path));
}

const wasmBytes = readFileSync(WASM_PATH);
const trustPemBytes = readFileSync(TRUST_PEM_PATH);

describe("MV3 manifest, CSP, and static XSS guardrails", () => {
  const manifestPath = resolve(EXTENSION_DIR, "manifest.json");
  const manifestRaw = readFileSync(manifestPath, "utf8");
  const manifest = JSON.parse(manifestRaw);

  it("is valid Manifest V3 with minimal permissions and no host permissions", () => {
    assert.equal(manifest.manifest_version, 3);
    assert.match(manifest.name, /Slop Check/);
    assert.deepEqual(manifest.permissions, ["contextMenus", "storage", "activeTab"]);
    assert.equal(manifest.host_permissions, undefined);
    assert.equal(manifest.optional_host_permissions, undefined);
    assert.equal(manifestRaw.includes("<all_urls>"), false);
    for (const permission of manifest.permissions) {
      assert.equal(String(permission).includes("://"), false);
      assert.equal(String(permission).includes("*"), false);
    }
    assert.equal(manifest.background?.service_worker, "background.js");
    assert.equal(manifest.background?.type, "module");
    assert.equal(manifest.action?.default_popup, "popup.html");
  });

  it("enforces a strict MV3 CSP with wasm-unsafe-eval and no unsafe-eval/unsafe-inline", () => {
    const csp = manifest.content_security_policy?.extension_pages ?? "";
    assert.equal(
      csp,
      "script-src 'self' 'wasm-unsafe-eval'; object-src 'none'; base-uri 'none'; form-action 'none'; style-src 'self'",
    );
    assert.equal(csp.includes("'wasm-unsafe-eval'"), true);
    assert.equal(csp.includes("object-src 'none'"), true);
    assert.equal(csp.includes("base-uri 'none'"), true);
    assert.equal(csp.includes("form-action 'none'"), true);
    assert.equal(csp.includes("style-src 'self'"), true);
    assert.equal(csp.split(/\s+/).includes("'unsafe-eval'"), false);
    assert.equal(csp.includes("'unsafe-inline'"), false);
    assert.equal(manifestRaw.includes("unsafe-inline"), false);
  });

  it("references only files that exist under extension/", () => {
    const referenced = [
      manifest.background?.service_worker,
      manifest.action?.default_popup,
      ...(manifest.content_scripts ?? []).flatMap((cs) => [
        ...(cs.js ?? []),
        ...(cs.css ?? []),
      ]),
      ...(manifest.web_accessible_resources ?? []).flatMap((r) => r.resources),
      "lib/wasmEngine.js",
      "build.sh",
      "README.md",
    ].filter(Boolean);

    assert.ok(referenced.length >= 5);
    for (const relPath of referenced) {
      assert.equal(existsSync(resolve(EXTENSION_DIR, relPath)), true, relPath);
    }
  });

  it("contains zero HTML-string DOM injection, eval, or credentialed fetches", () => {
    const popupHtml = readFileSync(resolve(EXTENSION_DIR, "popup.html"), "utf8");
    assert.equal(/<script(?![^>]*\bsrc=)[^>]*>/i.test(popupHtml), false);
    assert.equal(/\bon\w+\s*=/i.test(popupHtml), false);
    assert.equal(/\bstyle\s*=/i.test(popupHtml), false);

    const jsFiles = [
      ...readdirSync(EXTENSION_DIR)
        .filter((file) => file.endsWith(".js"))
        .map((file) => join(EXTENSION_DIR, file)),
      ...readdirSync(join(EXTENSION_DIR, "lib"))
        .filter((file) => file.endsWith(".js"))
        .map((file) => join(EXTENSION_DIR, "lib", file)),
    ];
    assert.ok(jsFiles.some((file) => file.endsWith("background.js")));
    assert.ok(jsFiles.some((file) => file.endsWith("content.js")));
    assert.ok(jsFiles.some((file) => file.endsWith("popup.js")));
    assert.ok(jsFiles.some((file) => file.endsWith("wasmEngine.js")));

    for (const file of jsFiles) {
      const src = readFileSync(file, "utf8");
      assert.equal(src.includes("innerHTML"), false, file);
      assert.equal(src.includes("outerHTML"), false, file);
      assert.equal(src.includes("insertAdjacentHTML"), false, file);
      assert.equal(/\beval\s*\(/.test(src), false, file);
      assert.equal(/\bnew\s+Function\s*\(/.test(src), false, file);
      assert.equal(/credentials:\s*["']include["']/.test(src), false, file);
    }
  });

  it("ships executable build.sh and ignores built Wasm/PEM artifacts", () => {
    const buildPath = resolve(EXTENSION_DIR, "build.sh");
    const buildSrc = readFileSync(buildPath, "utf8");
    assert.equal((statSync(buildPath).mode & 0o111) !== 0, true);
    assert.match(buildSrc, /blood build prov_wasm/);
    assert.match(buildSrc, /--target wasm32-unknown-unknown/);
    assert.match(buildSrc, /--emit cdylib/);
    assert.match(buildSrc, /prov_wasm\.wasm/);
    assert.match(buildSrc, /c2pa-trust-list\.pem/);

    const gitignore = readFileSync(resolve(EXTENSION_DIR, ".gitignore"), "utf8");
    assert.equal(gitignore.includes("wasm/*.wasm"), true);
    assert.equal(gitignore.includes("wasm/*.pem"), true);
  });
});

describe("Blood prov_wasm ABI v2 engine", () => {
  it("instantiates zero-host-import Wasm ABI v2 with bundled trust list", async () => {
    assert.equal(existsSync(WASM_PATH), true, `Missing built Wasm at ${WASM_PATH}`);
    const module = new WebAssembly.Module(wasmBytes);
    assert.equal(WebAssembly.Module.imports(module).length, 0);

    const info = await initWasm({ wasmBytes, trustPemBytes });
    assert.equal(info.abiVersion, PROV_WASM_ABI_VERSION);
    assert.equal(info.abiVersion, 2);
    assert.equal(info.importCount, 0);
    assert.ok(info.trustPemBytes > 0);
  });

  it("probeBytes reports valid container, C2PA manifest, and dimension bits", async () => {
    const signed = readBytes(resolve(EXAMPLES_DIR, "signed-photo.jpg"));
    const signedMask = await probeBytes(signed);
    assert.equal(signedMask & 1, 1);
    assert.equal(signedMask & 2, 2);
    assert.equal(signedMask & 4, 4);

    const plain = readBytes(resolve(FIXTURES_DIR, "no-manifest.png"));
    const plainMask = await probeBytes(plain);
    assert.equal(plainMask & 1, 1);
    assert.equal(plainMask & 2, 0);
    assert.equal(plainMask & 4, 4);
    assert.equal(await probeBytes(new Uint8Array(0)), 0);
  });

  it("quickInspect verifies signed-photo.jpg locally and keeps signature distinct from trust", async () => {
    const bytes = readBytes(resolve(EXAMPLES_DIR, "signed-photo.jpg"));
    const original = bytes.slice();
    const result = await quickInspect(bytes);

    assert.equal(result.ok, true);
    assert.equal(result.abiVersion, 2);
    assert.equal(result.format, "jpeg");
    assert.equal(result.width, 1024);
    assert.equal(result.height, 683);
    assert.equal(
      result.sha256,
      "cafc48c53e651f7ba4622d1f72783827074211e42b9634cc863ec3be3c7651b3",
    );
    assert.equal(result.c2pa.present, true);
    assert.equal(result.c2pa.status, "ValidUntrusted");
    assert.equal(result.c2pa.statusLabel, "Valid (untrusted signer)");
    assert.equal(result.c2pa.signatureValid, true);
    assert.equal(result.c2pa.trusted, false);
    assert.equal(result.c2pa.signerName, "C2PA Signer");
    assert.equal(result.c2pa.signerIssuer, "C2PA Test Signing Cert");
    assert.match(result.c2pa.label, /untrusted/i);
    assert.ok(result.clues.some((clue) => clue.kind === "c2pa"));
    assert.equal(result.caveat, NEGATIVE_CAVEAT);
    assert.deepEqual(bytes, original);

    const serialized = JSON.stringify(result);
    assert.equal(serialized.includes("100% authentic"), false);
    assert.equal(/\b100%\s*(?:human|authentic|real)/i.test(serialized), false);
  });

  it("quickInspect on jpeg-camera-leica-gps.jpg never leaks GPS/PII coordinates", async () => {
    const bytes = readBytes(resolve(FIXTURES_DIR, "jpeg-camera-leica-gps.jpg"));
    const result = await quickInspect(bytes);

    assert.equal(result.ok, true);
    assert.equal(result.format, "jpeg");
    assert.equal(result.c2pa.present, false);
    assert.equal(result.privacyRisk, "high");
    assert.equal(result.privacy.risk, "high");
    assert.ok(result.clues.some((clue) => clue.id === "privacy-risk"));
    assert.equal(result.caveat, NEGATIVE_CAVEAT);

    const serialized = JSON.stringify(result);
    assert.equal(
      /33\.86|151\.20|33°|151°|52'|latitude|longitude|openstreetmap|google\.com\/maps/i.test(
        serialized,
      ),
      false,
    );
    assert.equal(serialized.includes("-33.868"), false);
    assert.equal(serialized.includes("151.209"), false);
    assert.equal(/\b100%\s*(?:human|authentic|real)/i.test(serialized), false);
  });

  it("quickInspect on png-invokeai-metadata.png detects AI generator without leaking prompt", async () => {
    const bytes = readBytes(resolve(FIXTURES_DIR, "png-invokeai-metadata.png"));
    const result = await quickInspect(bytes);

    assert.equal(result.ok, true);
    assert.equal(result.format, "png");
    assert.equal(result.ai.signal, true);
    assert.equal(result.ai.generator, "InvokeAI");
    assert.equal(result.ai.family, "InvokeAI");
    assert.equal(result.ai.status, "AttributedClue");
    assert.equal(result.verdict.kind, "ai-related");
    assert.equal(result.verdict.tone, "ai");
    assert.ok(result.clues.some((clue) => clue.kind === "ai-metadata"));
    assert.equal(result.caveat, NEGATIVE_CAVEAT);

    const serialized = JSON.stringify(result);
    assert.equal(serialized.includes("SECRET_INVOKEAI_PROMPT_TOKEN"), false);
    assert.equal(serialized.includes("positive_prompt"), false);
    assert.equal(serialized.includes("<script>"), false);
    assert.equal(serialized.includes("window.__invoke_xss"), false);
    assert.equal(serialized.includes("sdxl"), false);
  });

  it("handles corrupt, empty, and unsupported bytes cleanly without leaking input", async () => {
    const corrupt = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4, 5, 6, 7, 8]);
    const corruptResult = await quickInspect(corrupt);
    assert.equal(corruptResult.ok, false);
    assert.equal(corruptResult.format, null);
    assert.equal(corruptResult.c2pa.present, false);
    assert.equal(corruptResult.verdict.headline.length > 0, true);
    assert.equal(corruptResult.verdict.summary.length > 0, true);
    assert.equal(corruptResult.caveat, NEGATIVE_CAVEAT);
    assert.equal(JSON.stringify(corruptResult).includes("deadbeef"), false);

    const emptyResult = await quickInspect(new Uint8Array(0));
    assert.equal(emptyResult.ok, false);
    assert.equal(emptyResult.error.code, "empty");
    assert.match(emptyResult.verdict.headline, /empty/i);
    assert.equal(emptyResult.caveat, NEGATIVE_CAVEAT);

    const gif = new TextEncoder().encode("GIF89a\x01\x00\x01\x00\x00\x00\x00");
    const gifResult = await quickInspect(gif);
    assert.equal(gifResult.ok, false);
    assert.equal(gifResult.verdict.kind, "unsupported");
    assert.match(gifResult.verdict.headline, /Unsupported/i);
    assert.equal(gifResult.caveat, NEGATIVE_CAVEAT);
  });

  it("fullInspect calls prov_wasm_inspect_json with flags and returns sanitized report", async () => {
    const bytes = readBytes(resolve(FIXTURES_DIR, "no-manifest.png"));
    const report = await fullInspect(bytes, { deep: false, skipC2pa: true });
    assert.equal(report.ok, true);
    assert.equal(report.schema_version, 1);
    assert.equal(
      report.sha256,
      "3883ded45e3230e120d4b0c1f94fc724271ca876b841ed03344f9feed819ed52",
    );
    assert.equal(report.caveat, NEGATIVE_CAVEAT);

    const bad = await fullInspect(new Uint8Array(0));
    assert.equal(bad.ok, false);
    assert.equal(bad.error.code, "empty");
  });

  it("sanitizeResultForStorage keeps only whitelisted text fields and mandatory caveat", async () => {
    const raw = await quickInspect(readBytes(resolve(FIXTURES_DIR, "jpeg-camera-leica-gps.jpg")));
    const dirty = {
      ...raw,
      rawBuffer: new Uint8Array(16),
      secretPrompt: "hidden prompt",
    };
    const clean = sanitizeResultForStorage(dirty, {
      sourceLabel: "example.com",
      sourceKind: "context-menu",
    });

    assert.equal("rawBuffer" in clean, false);
    assert.equal("secretPrompt" in clean, false);
    assert.equal(clean.c2pa.trusted, false);
    assert.equal(clean.privacyRisk, "high");
    assert.equal(clean.sourceLabel, "example.com");
    assert.equal(clean.caveat, NEGATIVE_CAVEAT);
    assert.equal(JSON.stringify(clean).includes("hidden prompt"), false);
    assert.equal(JSON.stringify(clean).includes("rawBuffer"), false);
  });
});
