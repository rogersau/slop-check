import { test, expect, type Page } from "@playwright/test";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");

test.beforeEach(async ({ context }) => {
  await context.route("**/api/check", (route) => route.abort());
});

function fixture(name: string): string {
  return join(FIXTURES, name);
}

async function completeFixture(page: Page, name: string): Promise<void> {
  await page.setInputFiles("#image-input", fixture(name));
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 60_000,
  });
}

test("evidence guide explains qualitative strength for real local findings", async ({ page }) => {
  await page.goto("/");

  const cases = [
    {
      file: "no-manifest.png",
      strength: "none",
      label: "No supported signal found",
      next: /unknown, not proof of human authorship/i,
    },
    {
      file: "metadata-ai-tool.png",
      strength: "limited",
      label: "Unverified AI clue",
      next: /lead and check the original file/i,
    },
  ];

  for (const item of cases) {
    await completeFixture(page, item.file);
    const guide = page.locator(".evidence-guide");
    await expect(guide).toHaveAttribute("data-strength", item.strength);
    await expect(guide.locator(".evidence-strength")).toHaveText(item.label);
    await expect(guide).toContainText(item.next);
    await expect(guide).not.toContainText(/\d+\s*%/);
  }
});

test("keyboard file selection, evidence details, result focus and reset remain usable", async ({
  page,
}) => {
  await page.goto("/");

  const choose = page.locator(".drop-zone button");
  await choose.focus();
  await expect(choose).toBeFocused();
  const chooserPromise = page.waitForEvent("filechooser");
  await choose.press("Enter");
  await (await chooserPromise).setFiles(fixture("no-manifest.png"));

  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 60_000,
  });
  await expect(page.locator(".result-region")).toBeFocused();

  await page.getByRole("button", { name: "Technical", exact: true }).click();
  const details = page.locator(".finding-card details").first();
  const summary = details.locator("summary");
  await summary.focus();
  await summary.press("Enter");
  await expect(details).toHaveJSProperty("open", true);
  await expect(details).toContainText("Verification");

  await page.getByRole("button", { name: "Check another image", exact: true }).click();
  await expect(page.locator("article[data-scan-id]")).toHaveCount(0);
  await expect(choose).toBeFocused();
});

test("coverage and privacy dialogs close with Escape and restore trigger focus", async ({
  page,
}) => {
  await page.goto("/");

  for (const item of [
    { trigger: "What we check", dialog: "What we check" },
    { trigger: "Privacy", dialog: "Your privacy" },
  ]) {
    const trigger = page.getByRole("button", { name: item.trigger, exact: true });
    const dialog = page.locator(`dialog[aria-label="${item.dialog}"]`);
    await trigger.focus();
    await trigger.press("Enter");
    await expect(dialog).toHaveJSProperty("open", true);
    await expect(dialog.getByRole("button", { name: "Close", exact: true })).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveJSProperty("open", false);
    await expect(trigger).toBeFocused();
  }
});

test("320px light and dark results have no horizontal overflow and make no provider request", async ({
  page,
  context,
}) => {
  const externalRequests: string[] = [];
  let providerRequests = 0;
  await context.route("**/*", async (route) => {
    const url = route.request().url();
    if (url.startsWith("blob:") || url.startsWith("data:")) {
      await route.continue();
      return;
    }
    if (!url.startsWith("http://127.0.0.1:4173")) {
      externalRequests.push(url);
      await route.abort();
      return;
    }
    if (url.endsWith("/api/check")) {
      providerRequests += 1;
      await route.abort();
      return;
    }
    await route.continue();
  });

  for (const colorScheme of ["light", "dark"] as const) {
    await page.setViewportSize({ width: 320, height: 844 });
    await page.emulateMedia({ colorScheme });
    await page.goto("/");
    await completeFixture(page, "no-manifest.png");
    await expect(page.locator(".evidence-guide")).toBeVisible();

    const dimensions = await page.evaluate(() => ({
      viewport: window.innerWidth,
      document: document.documentElement.scrollWidth,
      body: document.body.scrollWidth,
    }));
    expect(dimensions.document).toBeLessThanOrEqual(dimensions.viewport);
    expect(dimensions.body).toBeLessThanOrEqual(dimensions.viewport);
  }

  expect(providerRequests).toBe(0);
  expect(externalRequests).toEqual([]);
});
