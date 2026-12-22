import { test, expect, type Page } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const REJECTS = join(tmpdir(), "image-provenance-rejects");
const BASE_URL = "http://127.0.0.1:4173";

const NO_MANIFEST = readFileSync(join(FIXTURES, "no-manifest.png"));
const AI_FIXTURE = join(FIXTURES, "ai-claim-test-root.png");

function crc32(buf: Buffer): number {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const typed = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(typed));
  return Buffer.concat([len, typed, crc]);
}

function png(width: number, height: number, animated: boolean): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const parts = [
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
  ];
  if (animated) parts.push(pngChunk("acTL", Buffer.alloc(8)));
  parts.push(pngChunk("IDAT", Buffer.from([0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])));
  parts.push(pngChunk("IEND", Buffer.alloc(0)));
  return Buffer.concat(parts);
}

test.beforeAll(() => {
  mkdirSync(REJECTS, { recursive: true });
  writeFileSync(join(REJECTS, "spoofed.png"), "This is text, not an image.");
  writeFileSync(join(REJECTS, "animated.png"), png(64, 64, true));
  writeFileSync(join(REJECTS, "truncated.png"), png(64, 64, false).subarray(0, 20));
  const oversized = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    Buffer.alloc(10 * 1024 * 1024 + 1),
  ]);
  writeFileSync(join(REJECTS, "oversized.png"), oversized);
});

async function currentScanId(page: Page): Promise<string | null> {
  const article = page.locator("article[data-scan-id]");
  if ((await article.count()) === 0) return null;
  return article.getAttribute("data-scan-id");
}

async function waitForSettled(page: Page, previousScanId: string | null): Promise<string> {
  const article = page.locator("article[data-scan-id]");
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === previousScanId) return "waiting";
        const outcome = await article.getAttribute("data-outcome").catch(() => null);
        return outcome && outcome !== "acquiring" && outcome !== "analyzing" ? outcome : "waiting";
      },
      { timeout: 30_000 },
    )
    .not.toBe("waiting");
  return (await article.getAttribute("data-outcome")) ?? "";
}

async function dispatchPaste(
  page: Page,
  target: "document" | "url-input",
  payload: { text?: string; fileBase64?: string; fileName?: string },
): Promise<void> {
  await page.evaluate(
    ({ target, payload }) => {
      const event = new Event("paste", { bubbles: true, cancelable: true });
      const items = payload.fileBase64
        ? [
            {
              kind: "file",
              type: "image/png",
              getAsFile: () => {
                const binary = atob(payload.fileBase64 as string);
                const bytes = new Uint8Array(binary.length);
                for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                return new File([bytes], payload.fileName ?? "pasted.png", { type: "image/png" });
              },
            },
          ]
        : [];
      Object.defineProperty(event, "clipboardData", {
        value: {
          items,
          getData: () => payload.text ?? "",
        },
      });
      const host = target === "document" ? document.body : document.querySelector("#url-input");
      host?.dispatchEvent(event);
    },
    { target, payload },
  );
}

test("file chooser starts checks without a second click", async ({ page }) => {
  await page.goto("/");
  const chooser = page.waitForEvent("filechooser");
  await page.getByText("Choose image").click();
  const fileChooser = await chooser;
  await fileChooser.setFiles(AI_FIXTURE);
  const outcome = await waitForSettled(page, null);
  expect(outcome).toBe("completed");
});

test("paste is never read at load and only runs on a real paste event", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));
  await page.goto("/");
  await page.waitForTimeout(500);
  expect(await currentScanId(page)).toBeNull();
  expect(requests.some((url) => url.includes("fixture.example.org"))).toBe(false);

  await dispatchPaste(page, "document", {
    text: "https://fixture.example.org/photo.png",
  });
  await expect(page.locator("#url-input")).toHaveValue("https://fixture.example.org/photo.png");
  const focused = await page.evaluate(() => document.activeElement?.textContent?.trim());
  expect(focused).toBe("Check");
  expect(requests.some((url) => url.includes("fixture.example.org"))).toBe(false);
  expect(await currentScanId(page)).toBeNull();

  await dispatchPaste(page, "document", {
    fileBase64: NO_MANIFEST.toString("base64"),
    fileName: "pasted.png",
  });
  expect(await waitForSettled(page, null)).toBe("completed");
});

test("paste inside the link field is not hijacked", async ({ page }) => {
  await page.goto("/");
  await page.locator("#url-input").fill("https://images.example.org/keep.png");
  await dispatchPaste(page, "url-input", { text: "https://other.example.org/ignored.png" });
  await expect(page.locator("#url-input")).toHaveValue("https://images.example.org/keep.png");
  expect(await currentScanId(page)).toBeNull();
});

test("multiple pasted files are queued in the session tray for comparison", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(
    ({ first, second }) => {
      function toFile(base64: string, name: string) {
        const binary = atob(base64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
        return new File([bytes], name, { type: "image/png" });
      }
      const event = new Event("paste", { bubbles: true, cancelable: true });
      Object.defineProperty(event, "clipboardData", {
        value: {
          items: [
            { kind: "file", type: "image/png", getAsFile: () => toFile(first, "one.png") },
            { kind: "file", type: "image/png", getAsFile: () => toFile(second, "two.png") },
          ],
          getData: () => "",
        },
      });
      document.body.dispatchEvent(event);
    },
    {
      first: NO_MANIFEST.toString("base64"),
      second: readFileSync(join(FIXTURES, "metadata-ai-tool.png")).toString("base64"),
    },
  );
  await expect(page.locator(".queue-count")).toHaveText("2 images", { timeout: 60_000 });
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 60_000,
  });
  await page.getByRole("button", { name: /Compare/ }).click();
  await expect(page.locator(".compare-table")).toBeVisible();
});

test("drag and drop accepts one image and never navigates", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(
    ({ base64 }) => {
      const binary = atob(base64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      const transfer = new DataTransfer();
      transfer.items.add(new File([bytes], "dropped.png", { type: "image/png" }));
      const zone = document.querySelector("[data-testid=drop-zone]");
      zone?.dispatchEvent(
        new DragEvent("dragenter", { bubbles: true, cancelable: true, dataTransfer: transfer }),
      );
      zone?.dispatchEvent(
        new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: transfer }),
      );
    },
    { base64: NO_MANIFEST.toString("base64") },
  );

  expect(await waitForSettled(page, null)).toBe("completed");
  expect(page.url()).toBe(`${BASE_URL}/`);
});

test("malformed, spoofed, oversized and animated images are rejected", async ({ page }) => {
  await page.goto("/");

  const cases: { file: string; pattern: RegExp }[] = [
    { file: "spoofed.png", pattern: /isn't supported\. Please use a JPEG, PNG, WebP or AVIF/ },
    { file: "truncated.png", pattern: /incomplete|damaged/i },
    { file: "animated.png", pattern: /Animated images aren't supported/ },
    { file: "oversized.png", pattern: /too big/ },
  ];

  for (const item of cases) {
    await page.setInputFiles("#image-input", join(REJECTS, item.file));
    await expect(page.getByTestId("scan-error")).toContainText(item.pattern);
    expect(await page.locator("article[data-scan-id]").count()).toBe(0);
  }
});

test("URL acquisition handles success, blocked, redirect and non-image responses", async ({
  page,
}) => {
  // Playwright's route.fulfill bypasses the browser CORS check, so the blocked
  // cross-origin case is injected through fetch; redirect handling
  // (redirect: "error") and non-image bodies remain genuine browser behaviour.
  await page.addInitScript(() => {
    const original = window.fetch.bind(window);
    window.fetch = (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/blocked.png")) {
        return Promise.reject(new TypeError("Failed to fetch"));
      }
      return original(input, init);
    };
  });

  await page.route("https://fixture.example.org/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/ok.png") {
      await route.fulfill({
        status: 200,
        contentType: "image/png",
        body: NO_MANIFEST,
      });
      return;
    }
    if (path === "/redirect.png") {
      await route.fulfill({
        status: 302,
        headers: { location: "https://fixture.example.org/ok.png" },
      });
      return;
    }
    if (path === "/page.html") {
      await route.fulfill({
        status: 200,
        contentType: "text/html",
        body: "<html><body>not an image</body></html>",
      });
      return;
    }
    await route.fulfill({ status: 404, body: "" });
  });

  await page.goto("/");

  await page.locator("#url-input").fill("https://fixture.example.org/ok.png");
  await page.getByRole("button", { name: "Check", exact: true }).click();
  expect(await waitForSettled(page, null)).toBe("completed");

  const fallback = "Download it and drop the file here instead";

  for (const path of ["blocked.png", "redirect.png", "page.html"]) {
    await page.locator("#url-input").fill(`https://fixture.example.org/${path}`);
    await page.getByRole("button", { name: "Check", exact: true }).click();
    await expect(page.getByTestId("scan-error")).toContainText(fallback);
    expect(await currentScanId(page)).toBeNull();
  }
});

test("cancel and replace never leave stale results", async ({ page }) => {
  const slowRoute: { release: (() => void) | null } = { release: null };
  await page.route("https://fixture.example.org/slow.png", async (route) => {
    await new Promise<void>((resolve) => {
      slowRoute.release = resolve;
    });
    await route
      .fulfill({ status: 200, contentType: "image/png", body: NO_MANIFEST })
      .catch(() => undefined);
  });

  await page.goto("/");
  await page.locator("#url-input").fill("https://fixture.example.org/slow.png");
  await page.getByRole("button", { name: "Check", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Reading the image");
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("status")).toContainText("Cancelled");
  expect(await currentScanId(page)).toBeNull();

  await page.setInputFiles("#image-input", AI_FIXTURE);
  const outcome = await waitForSettled(page, null);
  expect(outcome).toBe("completed");
  const scanId = await currentScanId(page);
  expect(scanId).not.toBeNull();

  slowRoute.release?.();
  await page.waitForTimeout(500);
  expect(await currentScanId(page)).toBe(scanId);
});
