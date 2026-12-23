import { test, expect, type Page } from "@playwright/test";
import { join } from "node:path";

const AI_FIXTURE = join(import.meta.dirname, "..", "fixtures", "images", "metadata-ai-tool.png");

async function currentScanId(page: Page): Promise<string | null> {
  return page
    .locator("article[data-scan-id]")
    .getAttribute("data-scan-id")
    .catch(() => null);
}

test.beforeEach(async ({ page }) => {
  // The default test path is local-only. A remote request would send the image
  // outside the browser and must never be part of these recovery checks.
  await page.route("**/api/check**", (route) => route.abort());
});

test("SDK failures do not echo embedded private text into results or technical output", async ({
  page,
}) => {
  const privateText = "private-file.jpg https://private.example.test/personal-record";
  await page.route(/\/src\/analysis\/local\.worker\.ts\?/, async (route) => {
    const response = await route.fetch();
    const source = await response.text();
    await route.fulfill({
      response,
      body: `if (typeof document === 'undefined') {
        globalThis.fetch = () => Promise.reject(new Error(${JSON.stringify(privateText)}));
      }\n${source}`,
    });
  });
  await page.goto("/");
  await page.setInputFiles("#image-input", AI_FIXTURE);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".coverage")).toContainText("The signed record could not be checked.");
  await page.getByText("Technical details", { exact: true }).click();
  const technical = page.locator(".technical-details pre");
  await expect(technical).toContainText("The signed record could not be checked.");
  await expect(page.locator("article[data-scan-id]")).not.toContainText(privateText);
});

test("keeps metadata evidence visible through a C2PA timeout and retries the same image", async ({
  page,
}) => {
  await page.addInitScript(() => {
    (
      window as unknown as { __IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__?: number }
    ).__IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__ = 300;
  });

  let releaseWasm!: () => void;
  const wasmGate = new Promise<void>((resolve) => {
    releaseWasm = resolve;
  });
  let wasmRequests = 0;
  await page.route("**/*.wasm", async (route) => {
    wasmRequests += 1;
    try {
      await wasmGate;
      await route.continue();
    } catch {
      // The timed-out worker can cancel its request before the gate opens.
    }
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", AI_FIXTURE);

  const article = page.locator("article[data-scan-id]");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".coverage")).toContainText(/Content Credentials: checking/);
  await expect
    .poll(() => wasmRequests, { timeout: 10_000, message: "expected the C2PA WASM request" })
    .toBeGreaterThan(0);

  const timedOutScanId = await currentScanId(page);
  if (!timedOutScanId) throw new Error("expected a result while metadata progress was visible");
  await expect(article).toHaveAttribute("data-outcome", "error", { timeout: 10_000 });
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await expect(page.getByRole("button", { name: "Retry local checks" })).toBeVisible();

  releaseWasm();
  await page.evaluate(() => {
    (
      window as unknown as { __IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__?: number }
    ).__IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__ = 30_000;
  });
  await page.getByRole("button", { name: "Retry local checks" }).click();

  await expect.poll(() => currentScanId(page), { timeout: 10_000 }).not.toBe(timedOutScanId);
  await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 90_000 });
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
});

test("recovers when the local Worker constructor is unavailable", async ({ page }) => {
  await page.addInitScript(() => {
    const target = window as unknown as {
      __IMAGE_PROVENANCE_ORIGINAL_WORKER__?: typeof Worker;
    };
    const original = window.Worker;
    target.__IMAGE_PROVENANCE_ORIGINAL_WORKER__ = original;
    window.Worker = new Proxy(original, {
      construct(worker, args, newTarget) {
        const options = args[1];
        if (options && typeof options === "object" && options.name === "local-analysis") {
          throw new Error("test Worker constructor failure");
        }
        return Reflect.construct(worker, args, newTarget);
      },
    });
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", AI_FIXTURE);
  await expect(page.getByTestId("scan-error")).toContainText(/couldn't start local checks/i);
  await expect(page.getByRole("button", { name: "Retry local checks" })).toBeVisible();
  const failedScanId = await currentScanId(page);
  if (!failedScanId) throw new Error("expected a result for the failed Worker check");

  await page.evaluate(() => {
    const target = window as unknown as {
      __IMAGE_PROVENANCE_ORIGINAL_WORKER__?: typeof Worker;
    };
    if (!target.__IMAGE_PROVENANCE_ORIGINAL_WORKER__) {
      throw new Error("original Worker was not saved");
    }
    window.Worker = target.__IMAGE_PROVENANCE_ORIGINAL_WORKER__;
  });
  await page.getByRole("button", { name: "Retry local checks" }).click();

  await expect.poll(() => currentScanId(page), { timeout: 10_000 }).not.toBe(failedScanId);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 90_000,
  });
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
});

test("keeps local evidence when fingerprinting fails", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(SubtleCrypto.prototype, "digest", {
      configurable: true,
      value: function digestFailure() {
        return Promise.reject(new Error("test digest failure"));
      },
    });
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", AI_FIXTURE);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed", {
    timeout: 90_000,
  });
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".fingerprint code")).toHaveText("Unavailable");
  await expect(page.getByTestId("scan-error")).toHaveCount(0);
  await expect(page.locator(".limitations")).toContainText(/fingerprint couldn't be calculated/i);
});

test("rejects an oversized file before reading Blob bytes", async ({ page }) => {
  await page.addInitScript(() => {
    const target = window as unknown as { __IMAGE_PROVENANCE_BLOB_READS__?: number };
    target.__IMAGE_PROVENANCE_BLOB_READS__ = 0;
    const originalArrayBuffer = Object.getOwnPropertyDescriptor(Blob.prototype, "arrayBuffer")!
      .value as (this: Blob) => Promise<ArrayBuffer>;
    Object.defineProperty(Blob.prototype, "arrayBuffer", {
      configurable: true,
      value: function trackedArrayBuffer(this: Blob) {
        target.__IMAGE_PROVENANCE_BLOB_READS__ = (target.__IMAGE_PROVENANCE_BLOB_READS__ ?? 0) + 1;
        return originalArrayBuffer.call(this);
      },
    });
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", {
    name: "over-limit.png",
    mimeType: "image/png",
    buffer: Buffer.alloc(10 * 1024 * 1024 + 1),
  });
  await expect(page.getByTestId("scan-error")).toContainText(/too big/i);
  expect(await page.locator("article[data-scan-id]").count()).toBe(0);
  expect(
    await page.evaluate(
      () =>
        (window as unknown as { __IMAGE_PROVENANCE_BLOB_READS__?: number })
          .__IMAGE_PROVENANCE_BLOB_READS__ ?? 0,
    ),
  ).toBe(0);
});
