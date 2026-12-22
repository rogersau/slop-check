import { test, expect } from "@playwright/test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { VisualResult } from "../../experiments/visual-clues/types";

const fixture = join(import.meta.dirname, "../fixtures/images/no-manifest.png");
const expectedHash = createHash("sha256").update(readFileSync(fixture)).digest("hex");

test("real inference stays local, loads on demand, reuses the model and preserves original bytes", async ({ page, context }) => {
  const external: string[] = [];
  const assets: string[] = [];
  await context.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== "http://127.0.0.1:4176") {
      external.push(url.href);
      return route.abort();
    }
    if (/^\/(models|wasm)\//.test(url.pathname)) assets.push(url.href);
    if (route.request().method() !== "GET") {
      external.push(`Unexpected upload: ${url.href}`);
      return route.abort();
    }
    return route.fallback();
  });
  await page.goto("/");
  await expect(page.locator("#run")).toBeEnabled();
  expect(assets).toHaveLength(0);
  await page.setInputFiles("#image", fixture);
  const first: VisualResult = await page.evaluate(() => {
    const file = document.querySelector<HTMLInputElement>("#image")!.files![0]!;
    return window.visualClues.evaluate(file);
  });
  expect(first.hashSha256).toBe(expectedHash);
  expect(first.loadMs).toBeGreaterThan(0);
  expect(first.score).toBeGreaterThanOrEqual(0);
  expect(first.score).toBeLessThanOrEqual(1);
  const second = await page.evaluate(() => {
    const file = document.querySelector<HTMLInputElement>("#image")!.files![0]!;
    return window.visualClues.evaluate(file);
  });
  expect(second.hashSha256).toBe(expectedHash);
  expect(second.loadMs).toBe(0);
  expect(second.score).toBeCloseTo(first.score, 5);
  expect(assets.some((url) => url.endsWith("model_quantized.onnx"))).toBe(true);
  expect(assets.some((url) => url.endsWith(".wasm"))).toBe(true);
  expect(external).toEqual([]);
  await expect(page.locator("#verdict")).toBeFocused();
  await page.setViewportSize({ width: 320, height: 800 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("model failure and cancellation remain unavailable and can recover", async ({ page }) => {
  await page.route("**/models/**", (route) => route.abort());
  await page.goto("/");
  await page.setInputFiles("#image", fixture);
  await page.getByRole("button", { name: "Run local visual check" }).click();
  await expect(page.locator("#status")).toContainText("could not complete", { timeout: 30_000 });
  await expect(page.locator("#result")).toBeHidden();
  await page.unroute("**/models/**");

  let release!: () => void;
  let requested = false;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/models/**", async (route) => {
    requested = true;
    await gate;
    await route.continue().catch(() => {});
  });
  await page.getByRole("button", { name: "Run local visual check" }).click();
  await expect.poll(() => requested).toBe(true);
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  release();
  await page.unroute("**/models/**");
  await expect(page.locator("#status")).toContainText("cancelled");
  await expect(page.locator("#result")).toBeHidden();
  await page.getByRole("button", { name: "Run local visual check" }).click();
  await expect(page.locator("#status")).toHaveText("Experimental check complete.", { timeout: 60_000 });
});

test("unsupported or oversized input is rejected before model loading", async ({ page }) => {
  const assets: string[] = [];
  page.on("request", (request) => {
    if (/\/(models|wasm)\//.test(request.url())) assets.push(request.url());
  });
  await page.goto("/");
  const messages = await page.evaluate(async () => {
    const errors: string[] = [];
    for (const blob of [new Blob(["not an image"]), new Blob([new Uint8Array(10 * 1024 * 1024 + 1)])]) {
      try { await window.visualClues.evaluate(blob); }
      catch (error) { errors.push(error instanceof Error ? error.message : "error"); }
    }
    return errors;
  });
  expect(messages).toHaveLength(2);
  expect(assets).toEqual([]);
  await expect(page.locator("#result")).toBeHidden();
});
