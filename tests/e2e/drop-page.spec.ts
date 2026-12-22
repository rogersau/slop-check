import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const AI_IMAGE = readFileSync(join(FIXTURES, "metadata-ai-tool.png"));
const NO_MANIFEST = readFileSync(join(FIXTURES, "no-manifest.png"));

type DropFile = { base64: string; name: string; type: string };

function dropFile(bytes: Buffer, name: string): DropFile {
  return { base64: bytes.toString("base64"), name, type: "image/png" };
}

async function dispatchDrop(
  page: Page,
  selector: string,
  type: "dragenter" | "drop",
  files: DropFile[],
): Promise<void> {
  await page.evaluate(
    ({ selector, type, files }) => {
      const target = document.querySelector(selector);
      if (!target) throw new Error(`drop target not found: ${selector}`);
      const transfer = new DataTransfer();
      for (const file of files) {
        const binary = atob(file.base64);
        const bytes = new Uint8Array(binary.length);
        for (let index = 0; index < binary.length; index += 1) {
          bytes[index] = binary.charCodeAt(index);
        }
        transfer.items.add(new File([bytes], file.name, { type: file.type }));
      }
      target.dispatchEvent(
        new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer }),
      );
    },
    { selector, type, files },
  );
}

async function dispatchTextDrop(page: Page): Promise<boolean> {
  return page.evaluate(() => {
    const target = document.querySelector("main");
    if (!target) throw new Error("page drop target not found");
    const transfer = new DataTransfer();
    transfer.setData("text/uri-list", "https://fixture.example.org/image.png");
    transfer.setData("text/html", '<img src="https://fixture.example.org/image.png">');
    const event = new DragEvent("drop", {
      bubbles: true,
      cancelable: true,
      dataTransfer: transfer,
    });
    target.dispatchEvent(event);
    return event.defaultPrevented;
  });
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

test.beforeEach(async ({ page }) => {
  await page.route("**/api/check**", (route) => route.abort());
});

test("accepts one image dropped on the page with visible drag feedback", async ({ page }) => {
  await page.goto("/");
  const beforeUrl = page.url();
  const image = dropFile(AI_IMAGE, "metadata-ai-tool.png");

  await dispatchDrop(page, "main", "dragenter", [image]);
  await expect(page.locator("body")).toHaveClass(/image-drop-active/);
  await dispatchDrop(page, "main", "drop", [image]);
  await expect(page.locator("body")).not.toHaveClass(/image-drop-active/);

  await waitForCompleted(page);
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  expect(page.url()).toBe(beforeUrl);
});

test("a drop inside the zone starts exactly one scan", async ({ page }) => {
  await page.addInitScript(() => {
    const target = window as unknown as { __IMAGE_PROVENANCE_SCAN_STARTS__?: number };
    target.__IMAGE_PROVENANCE_SCAN_STARTS__ = 0;
    const original = crypto.randomUUID.bind(crypto);
    Object.defineProperty(crypto, "randomUUID", {
      configurable: true,
      value: () => {
        target.__IMAGE_PROVENANCE_SCAN_STARTS__ =
          (target.__IMAGE_PROVENANCE_SCAN_STARTS__ ?? 0) + 1;
        return original();
      },
    });
  });

  await page.goto("/");
  await dispatchDrop(page, "[data-testid=drop-zone]", "dragenter", [
    dropFile(NO_MANIFEST, "no-manifest.png"),
  ]);
  await dispatchDrop(page, "[data-testid=drop-zone]", "drop", [
    dropFile(NO_MANIFEST, "no-manifest.png"),
  ]);

  await waitForCompleted(page);
  expect(
    await page.evaluate(
      () =>
        (window as unknown as { __IMAGE_PROVENANCE_SCAN_STARTS__?: number })
          .__IMAGE_PROVENANCE_SCAN_STARTS__ ?? 0,
    ),
  ).toBe(1);
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
});

test("a page drop replaces an existing result", async ({ page }) => {
  await page.goto("/");
  const firstScanId = await (async () => {
    const image = dropFile(AI_IMAGE, "metadata-ai-tool.png");
    await dispatchDrop(page, "main", "drop", [image]);
    return waitForCompleted(page);
  })();

  await dispatchDrop(page, ".result-region", "drop", [dropFile(NO_MANIFEST, "no-manifest.png")]);
  await waitForCompleted(page, firstScanId);
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
});

test("ignores dropped URLs and queues multiple dropped files in the session tray", async ({
  page,
}) => {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));
  await page.goto("/");

  expect(await dispatchTextDrop(page)).toBe(true);
  expect(await page.locator("article[data-scan-id]").count()).toBe(0);
  expect(requests.some((url) => url.includes("fixture.example.org"))).toBe(false);
  expect(page.url()).toBe("http://127.0.0.1:4173/");

  await dispatchDrop(page, "main", "drop", [
    dropFile(AI_IMAGE, "one.png"),
    dropFile(NO_MANIFEST, "two.png"),
  ]);
  await expect(page.locator(".queue-count")).toHaveText("2 images", { timeout: 60_000 });
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 60_000,
  });
  await expect(page.getByRole("button", { name: /Compare/ })).toBeEnabled();
});
