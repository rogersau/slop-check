import { test, expect } from "@playwright/test";
import { join } from "node:path";

const fixtures = join(import.meta.dirname, "..", "fixtures", "images");

test("compares a report fingerprint locally and clears comparisons for a replacement image", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 900 });
  const external: string[] = [];
  await page.route("**/*", (route) => {
    const url = route.request().url();
    if (url.includes("/api/check") || !url.startsWith("http://127.0.0.1:4173")) {
      external.push(url);
      return route.abort();
    }
    return route.continue();
  });
  await page.goto("/");
  await page.setInputFiles("#image-input", join(fixtures, "metadata-ai-tool.png"));
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Digital fingerprint · SHA-256", { exact: true }).click();
  const hash = (await page.locator(".fingerprint code").textContent())!;
  const field = page.getByRole("textbox", { name: "Compare with a report fingerprint" });
  await field.fill("invalid");
  await field.press("Enter");
  await expect(field).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator(".fingerprint")).toContainText("64 hex characters");

  await field.fill(`  ${hash.toUpperCase()}  `);
  await field.press("Enter");
  await expect(page.locator(".fingerprint")).toContainText("Fingerprints match.");
  await expect(field).toHaveAttribute("aria-invalid", "false");
  await expect(page.locator(".fingerprint")).toContainText("check if the bytes match");
  await field.fill("0".repeat(64));
  await expect(page.locator(".fingerprint")).not.toContainText("Fingerprints match.");
  await page.getByRole("button", { name: "Compare fingerprints" }).click();
  await expect(page.locator(".fingerprint")).toContainText("Fingerprints differ.");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );

  await page.setInputFiles("#image-input", join(fixtures, "no-manifest.png"));
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Digital fingerprint · SHA-256", { exact: true }).click();
  await expect(field).toHaveValue("");
  await expect(page.locator(".fingerprint")).not.toContainText("Fingerprints differ.");
  expect(external).toEqual([]);
});

test("copies only the fingerprint and offers selected manual text when clipboard access fails", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const target = window as unknown as {
      __COPIED_FINGERPRINT__?: string;
      __DENY_COPY__?: boolean;
    };
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: async (text: string) => {
          if (target.__DENY_COPY__) throw new Error("Test clipboard denied");
          target.__COPIED_FINGERPRINT__ = text;
        },
      },
    });
  });
  await page.route("**/api/check**", (route) => route.abort());
  await page.goto("/");
  await page.setInputFiles("#image-input", join(fixtures, "metadata-ai-tool.png"));
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Digital fingerprint · SHA-256", { exact: true }).click();
  const hash = (await page.locator(".fingerprint code").textContent())!;
  await page.getByRole("button", { name: "Copy fingerprint", exact: true }).click();
  await expect(page.getByText("Fingerprint copied.", { exact: true })).toBeVisible();
  expect(
    await page.evaluate(
      () => (window as unknown as { __COPIED_FINGERPRINT__?: string }).__COPIED_FINGERPRINT__,
    ),
  ).toBe(hash);
  await page.evaluate(() => {
    (window as unknown as { __DENY_COPY__?: boolean }).__DENY_COPY__ = true;
  });
  await page.getByRole("button", { name: "Copy fingerprint", exact: true }).click();
  const manual = page.getByRole("textbox", { name: "Copy fingerprint manually" });
  await expect(manual).toHaveValue(hash);
  await expect(manual).toBeFocused();
  expect(
    await manual.evaluate((input: HTMLInputElement) => input.selectionEnd! - input.selectionStart!),
  ).toBe(64);
});
