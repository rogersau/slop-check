import { test, expect } from "@playwright/test";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const NO_PROVENANCE_FIXTURE = join(FIXTURES, "no-manifest.png");
const AI_METADATA_FIXTURE = join(FIXTURES, "metadata-ai-tool.png");

test("sample picker runs all bundled examples through local detectors", async ({ page }) => {
  let providerRequests = 0;
  await page.route("**/api/check", async (route) => {
    providerRequests += 1;
    await route.abort();
  });

  await page.goto("/");
  await expect(page.getByText("Bundled samples checked locally.", { exact: true })).toBeVisible();
  await expect(page.locator(".sample-card img")).toHaveCount(4);

  const cases = [
    { button: "Signed photo example", headline: "Image history found" },
    { button: "AI art with metadata example", headline: "Possible AI involvement" },
    { button: "Unmarked AI image example", headline: "No background information found" },
    { button: "Unmarked photo example", headline: "No background information found" },
  ];

  for (const item of cases) {
    await page.getByRole("button", { name: item.button, exact: true }).click();
    const article = page.locator("article[data-scan-id]");
    await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
    await expect(page.locator(".source-label")).toHaveText(/Sample image · bundled/);
    await expect(page.locator(".sample-notice")).toHaveText(
      "Bundled sample — demonstrates local checks only.",
    );
    await expect(page.locator(".headline h3")).toHaveText(item.headline);

    await page.getByRole("button", { name: "Check another image", exact: true }).click();
    await expect(page.getByRole("button", { name: item.button, exact: true })).toBeVisible();
  }

  expect(providerRequests).toBe(0);
});

test("replacing a delayed sample keeps the newer local result", async ({ page }) => {
  let releaseSample: (() => void) | undefined;
  let sampleRequested!: () => void;
  let sampleFinished!: () => void;
  const requested = new Promise<void>((resolve) => {
    sampleRequested = resolve;
  });
  const gate = new Promise<void>((resolve) => {
    releaseSample = resolve;
  });
  const finished = new Promise<void>((resolve) => {
    sampleFinished = resolve;
  });

  await page.goto("/");

  await page.route("**/examples/ai-metadata.webp", async (route) => {
    if (route.request().resourceType() !== "fetch") {
      await route.continue();
      return;
    }
    sampleRequested();
    try {
      await gate;
      await route
        .fulfill({ status: 200, contentType: "image/png", path: AI_METADATA_FIXTURE })
        .catch(() => undefined);
    } finally {
      sampleFinished();
    }
  });

  await page.getByRole("button", { name: "AI art with metadata example", exact: true }).click();
  await requested;
  await expect(page.getByRole("status")).toContainText(/Reading image|Checking locally/);

  await page.setInputFiles("#image-input", NO_PROVENANCE_FIXTURE);
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
  const replacementScanId = await article.getAttribute("data-scan-id");
  await expect(page.locator(".headline h3")).toHaveText("No background information found");

  releaseSample?.();
  await finished;
  await expect(article).toHaveAttribute("data-scan-id", replacementScanId ?? "");
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
});
