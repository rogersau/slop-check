import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const fixture = join(import.meta.dirname, "..", "fixtures", "images", "no-manifest.png");

function textChunk(value: string): Buffer {
  const body = Buffer.from(`tEXtSoftware\0${value}`, "latin1");
  let crc = ~0;
  for (const byte of body) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  const size = Buffer.alloc(4);
  size.writeUInt32BE(body.length - 4);
  const checksum = Buffer.alloc(4);
  checksum.writeUInt32BE(~crc >>> 0);
  return Buffer.concat([size, body, checksum]);
}

test("pages long evidence lists without changing the full export and resets for a new scan", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 900 });
  await page.route("**/api/check**", (route) => route.abort());
  const original = await readFile(fixture);
  const entries = Array.from({ length: 30 }, (_, index) =>
    textChunk(`DALL-E 3 synthetic record ${index + 1}`),
  );
  // Insert valid text chunks after IHDR, preserving the fixture's image data.
  const buffer = Buffer.concat([original.subarray(0, 33), ...entries, original.subarray(33)]);
  const input = { name: "many-details.png", mimeType: "image/png", buffer };
  await page.goto("/");
  await page.setInputFiles("#image-input", input);
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".finding-card")).toHaveCount(20);
  const pages = page.getByRole("navigation", { name: "Evidence pages" });
  await expect(pages.getByRole("button", { name: "Previous findings" })).toBeDisabled();
  const firstPage = await page.locator(".findings").textContent();
  await pages.getByRole("button", { name: "Next findings" }).click();
  await expect(
    page.getByRole("heading", { name: "The evidence behind this result" }),
  ).toBeFocused();
  await expect(pages.getByRole("button", { name: "Next findings" })).toBeDisabled();
  await expect(page.locator(".finding-card")).toHaveCount(11);
  await expect(pages.getByRole("status")).toHaveText("Showing 21–31 of 31 findings");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );

  await page.getByText("Report options", { exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download report", exact: true }).click();
  const download = await downloadPromise;
  const report = JSON.parse(await readFile((await download.path())!, "utf8")) as {
    findings: unknown[];
  };
  expect(report.findings).toHaveLength(31);

  await pages.getByRole("button", { name: "Previous findings" }).click();
  await expect(page.locator(".findings")).toHaveText(firstPage!);
  await pages.getByRole("button", { name: "Next findings" }).click();
  const scanId = await page.locator("article[data-scan-id]").getAttribute("data-scan-id");
  await page.setInputFiles("#image-input", input);
  await expect(page.locator("article[data-scan-id]")).not.toHaveAttribute("data-scan-id", scanId!);
  await expect(page.locator("article[data-outcome=completed]")).toBeVisible();
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".finding-card")).toHaveCount(20);
  await expect(pages.getByRole("status")).toHaveText("Showing 1–20 of 31 findings");
});
