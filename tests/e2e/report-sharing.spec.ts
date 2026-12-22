import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const fixture = join(import.meta.dirname, "..", "fixtures", "images", "metadata-ai-tool.png");

test.beforeEach(async ({ page }) => {
  await page.route("**/api/check", (route) => route.abort());
});

test("a readable report can be saved and read offline with no embedded image", async ({
  page,
  context,
}) => {
  await page.goto("/");
  await page.setInputFiles("#image-input", fixture);
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save readable report" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("image-provenance-report.html");
  const path = await download.path();
  const html = await readFile(path!, "utf8");
  expect(html).not.toContain("metadata-ai-tool.png");
  await context.setOffline(true);
  const offline = await context.newPage();
  await offline.setContent(html);
  await expect(offline.getByRole("heading", { name: "Possible AI involvement" })).toBeVisible();
  await expect(
    offline.getByRole("heading", { name: "Evidence strength: Unverified AI clue" }),
  ).toBeVisible();
  await expect(offline.locator("body")).toContainText("No detection does not prove");
  await expect(offline.locator("img, script, iframe, link")).toHaveCount(0);
});

test("copying a summary includes its limits and offers manual copy when permission is denied", async ({
  page,
}) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: () => Promise.reject(new Error("blocked")) },
    });
  });
  await page.goto("/");
  await page.setInputFiles("#image-input", fixture);
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  await page.getByRole("button", { name: "Copy summary" }).click();
  const summary = page.getByRole("textbox", { name: "Copy your result summary" });
  await expect(summary).toBeVisible();
  await expect(summary).toHaveValue(/Possible AI involvement/);
  await expect(summary).toHaveValue(/does not prove/);
  await expect(summary).not.toHaveValue(/[a-f0-9]{64}/);
  await page.getByRole("button", { name: "Close summary" }).click();
  await expect(summary).toHaveCount(0);
});
