import { test, expect, type BrowserContext, type Page } from "@playwright/test";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

const BASE_URL = "http://127.0.0.1:4173";
const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const AI_FIXTURE = join(FIXTURES, "metadata-ai-tool.png");
const NO_MANIFEST_FIXTURE = join(FIXTURES, "no-manifest.png");

async function preparePage(page: Page, context: BrowserContext): Promise<string[]> {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));
  await context.route("**/*", (route) => {
    if (!route.request().url().startsWith(BASE_URL)) return route.abort();
    return route.continue();
  });
  await page.route("**/api/check**", (route) => route.abort());
  await page.goto("/");
  return requests;
}

async function waitForCompleted(page: Page, previousScanId: string | null = null): Promise<string> {
  const article = page.locator("article[data-scan-id]");
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === previousScanId) return "waiting";
        return (await article.getAttribute("data-outcome").catch(() => null)) ?? "waiting";
      },
      { timeout: 30_000 },
    )
    .toBe("completed");
  const scanId = await article.getAttribute("data-scan-id");
  if (!scanId) throw new Error("completed scan did not expose a scan ID");
  return scanId;
}

function assertLocalOnly(requests: string[]): void {
  expect(
    requests.filter((url) => !url.startsWith(BASE_URL) && !url.startsWith(`blob:${BASE_URL}/`)),
  ).toEqual([]);
  expect(requests.filter((url) => url.includes("/api/check"))).toEqual([]);
}

test("opens the same preview image from the keyboard and restores focus on Escape", async ({
  page,
  context,
}) => {
  const requests = await preparePage(page, context);
  await page.setInputFiles("#image-input", AI_FIXTURE);
  await waitForCompleted(page);

  const trigger = page.getByRole("button", { name: "Enlarge image preview" });
  await expect(trigger).toHaveCount(1);
  await expect(trigger.locator("img")).toHaveAttribute("alt", "Preview of the checked image");
  const thumbnailSrc = await trigger.locator("img").getAttribute("src");
  if (!thumbnailSrc) throw new Error("thumbnail did not expose its blob URL");

  await trigger.focus();
  await page.keyboard.press("Enter");
  const dialog = page.locator("dialog.image-preview-dialog");
  await expect(dialog).toHaveJSProperty("open", true);
  await expect(dialog.locator("img.image-preview-large")).toHaveAttribute("src", thumbnailSrc);
  await expect(dialog.getByRole("button", { name: "Close" })).toBeFocused();

  await page.keyboard.press("Escape");
  await expect(dialog).toHaveJSProperty("open", false);
  await expect(trigger).toBeFocused();
  assertLocalOnly(requests);
});

test("previews the verified format while preserving a file with an incorrect declared type", async ({
  page,
  context,
}) => {
  const requests = await preparePage(page, context);
  const bytes = await readFile(AI_FIXTURE);
  await page.setInputFiles("#image-input", {
    name: "original.data",
    mimeType: "text/html",
    buffer: bytes,
  });
  await waitForCompleted(page);
  const preview = page.locator(".image-preview-trigger img");
  await expect(preview).toHaveJSProperty("naturalWidth", 64);
  const displayed = await preview.evaluate(async (element: HTMLImageElement) => {
    const response = await fetch(element.src);
    const digest = await crypto.subtle.digest("SHA-256", await response.arrayBuffer());
    return {
      type: response.headers.get("content-type"),
      hash: Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join(
        "",
      ),
    };
  });
  const originalHash = createHash("sha256").update(bytes).digest("hex");
  expect(displayed).toEqual({ type: "image/png", hash: originalHash });
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".fingerprint code")).toHaveText(originalHash);
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  assertLocalOnly(requests);
});

test("a failed preview keeps the evidence and fingerprint and recovers for the next image", async ({
  page,
  context,
}) => {
  const requests = await preparePage(page, context);
  await page.setInputFiles("#image-input", AI_FIXTURE);
  const scanId = await waitForCompleted(page);
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  const fingerprint = await page.locator(".fingerprint code").textContent();
  const evidence = await page.locator(".findings").textContent();
  await page.getByRole("button", { name: "Enlarge image preview" }).click();
  // Simulate a browser decode failure independently of the provenance worker.
  await page.locator(".image-preview-trigger img").dispatchEvent("error");
  await expect(
    page.getByText("Preview unavailable. The original file is still checked."),
  ).toBeVisible();
  await expect(page.locator("dialog.image-preview-dialog")).toHaveCount(0);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-scan-id", scanId);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");
  await expect(page.locator(".fingerprint code")).toHaveText(fingerprint!);
  await expect(page.locator(".findings")).toHaveText(evidence!);

  await page.setInputFiles("#image-input", NO_MANIFEST_FIXTURE);
  await waitForCompleted(page, scanId);
  await expect(page.locator(".image-preview-trigger img")).toHaveJSProperty("naturalWidth", 64);
  await expect(
    page.getByText("Preview unavailable. The original file is still checked."),
  ).toHaveCount(0);
  assertLocalOnly(requests);
});

test("fits a narrow viewport and closes a stale preview when the image changes", async ({
  page,
  context,
}) => {
  await page.setViewportSize({ width: 320, height: 900 });
  const requests = await preparePage(page, context);
  await page.setInputFiles("#image-input", AI_FIXTURE);
  await waitForCompleted(page);

  const trigger = page.getByRole("button", { name: "Enlarge image preview" });
  await trigger.click();
  const dialog = page.locator("dialog.image-preview-dialog");
  await expect(dialog).toHaveJSProperty("open", true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  expect(
    await dialog.evaluate((element) => element.scrollWidth <= document.documentElement.clientWidth),
  ).toBe(true);

  await page.setInputFiles("#image-input", NO_MANIFEST_FIXTURE);
  await expect(dialog).toHaveJSProperty("open", false);
  await waitForCompleted(page);
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
  assertLocalOnly(requests);
});
