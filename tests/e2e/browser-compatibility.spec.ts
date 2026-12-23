import { test, expect, type BrowserContext, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { env } from "node:process";

const BASE_URL = env.COMPAT_BASE_URL ?? "http://127.0.0.1:4173";
const BASE_ORIGIN = new URL(BASE_URL).origin;
const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const TRUST_ANCHORS = readFileSync(
  join(import.meta.dirname, "..", "fixtures", "trust", "test-roots.pem"),
  "utf8",
);

type Network = {
  requests: string[];
  external: string[];
  provider: string[];
};

function isLocalRequest(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.origin === BASE_ORIGIN || parsed.protocol === "data:";
  } catch {
    return false;
  }
}

async function preparePage(page: Page, context: BrowserContext): Promise<Network> {
  const network: Network = { requests: [], external: [], provider: [] };
  page.on("request", (request) => network.requests.push(request.url()));
  await context.route("**/*", (route) => {
    const url = route.request().url();
    if (!isLocalRequest(url)) {
      network.external.push(url);
      return route.abort();
    }
    if (url.startsWith("blob:") || url.startsWith("data:")) return route.fallback();
    return route.continue();
  });
  await page.route("**/api/check**", (route) => {
    network.provider.push(route.request().url());
    return route.abort();
  });
  await page.addInitScript((anchors) => {
    (
      window as unknown as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: string }
    ).__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors;
  }, TRUST_ANCHORS);
  await page.goto("/");
  return network;
}

async function waitForScan(page: Page, previousScanId: string | null = null): Promise<string> {
  const article = page.locator("article[data-scan-id]");
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === previousScanId) return "waiting";
        return (await article.getAttribute("data-outcome").catch(() => null)) ?? "waiting";
      },
      { timeout: 90_000 },
    )
    .toMatch(/^(completed|error)$/);
  await expect(article).toHaveAttribute("data-outcome", "completed");
  const scanId = await article.getAttribute("data-scan-id");
  if (!scanId) throw new Error("completed scan did not expose a scan ID");
  return scanId;
}

async function scanFixture(
  page: Page,
  file: string,
  previousScanId: string | null = null,
): Promise<string> {
  await page.setInputFiles("#image-input", join(FIXTURES, file));
  return waitForScan(page, previousScanId);
}

function assertLocalOnly(network: Network): void {
  expect(network.external).toEqual([]);
  expect(network.provider).toEqual([]);
  expect(network.requests.filter((url) => !isLocalRequest(url))).toEqual([]);
  expect(network.requests.filter((url) => url.includes("/api/check"))).toEqual([]);
}

test("real metadata and signed C2PA checks work without provider requests", async ({
  page,
  context,
}) => {
  const network = await preparePage(page, context);
  let scanId = await scanFixture(page, "metadata-ai-tool.png");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");

  scanId = await scanFixture(page, "ai-claim-test-root.png", scanId);
  await expect(page.locator(".headline h3")).toHaveText("Made with AI");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
  await expect(page.locator(".coverage")).toContainText("File details: checked");
  assertLocalOnly(network);
});

test("keyboard file selection and image preview work at 320px", async ({ page, context }) => {
  await page.setViewportSize({ width: 320, height: 900 });
  const network = await preparePage(page, context);

  const chooser = page.waitForEvent("filechooser");
  const choose = page.locator(".drop-zone button").filter({ hasText: "Choose image" });
  await choose.focus();
  await page.keyboard.press("Enter");
  await (await chooser).setFiles(join(FIXTURES, "metadata-ai-tool.png"));
  await waitForScan(page);

  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Digital fingerprint · SHA-256", { exact: true }).click();
  const hash = (await page.locator(".fingerprint code").textContent())!;
  const compareField = page.getByRole("textbox", { name: "Compare with a report fingerprint" });
  await compareField.fill(hash);
  await page.getByRole("button", { name: "Compare fingerprints" }).click();
  await expect(page.locator(".fingerprint")).toContainText("Fingerprints match.");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );

  const trigger = page.getByRole("button", { name: "Enlarge image preview" });
  await trigger.focus();
  await page.keyboard.press("Enter");
  const dialog = page.locator("dialog.image-preview-dialog");
  await expect(dialog).toHaveJSProperty("open", true);
  await expect(dialog.getByRole("heading", { name: "Image preview" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveJSProperty("open", false);
  await expect(trigger).toBeFocused();
  assertLocalOnly(network);
});

test("local result exports remain browser-only", async ({ page, context }) => {
  const network = await preparePage(page, context);
  await scanFixture(page, "metadata-ai-tool.png");

  const readableDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save readable report" }).click();
  expect((await readableDownload).suggestedFilename()).toBe("slop-check-report.html");

  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Report options", { exact: true }).click();
  const jsonDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download report" }).click();
  expect((await jsonDownload).suggestedFilename()).toBe("slop-check-report.json");
  assertLocalOnly(network);
});
