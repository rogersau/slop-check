import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const TEST_ANCHORS = readFileSync(
  join(import.meta.dirname, "..", "fixtures", "trust", "test-roots.pem"),
  "utf8",
);

async function runFixture(
  page: Page,
  file: string,
  options: { testAnchors?: boolean } = {},
): Promise<void> {
  const article = page.locator("article[data-scan-id]");
  const before = (await article.count()) > 0 ? await article.getAttribute("data-scan-id") : null;

  await page.evaluate(
    ([anchors, enable]) => {
      const target = window as unknown as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: string };
      if (enable) {
        target.__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors as string;
      } else {
        delete target.__IMAGE_PROVENANCE_TEST_TRUST_PEM__;
      }
    },
    [TEST_ANCHORS, options.testAnchors === true] as const,
  );

  await page.setInputFiles("#image-input", join(FIXTURES, file));
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === before) return "waiting";
        return (await article.getAttribute("data-outcome").catch(() => null)) ?? "waiting";
      },
      { timeout: 30_000 },
    )
    .not.toBe("waiting");
  await expect(article).toHaveAttribute("data-outcome", "completed");
}

test("every headline path is reachable through real local checks", async ({ page }) => {
  await page.goto("/");

  const cases: { file: string; testAnchors: boolean; headline: string }[] = [
    { file: "ai-claim-test-root.png", testAnchors: true, headline: "Made with AI" },
    {
      file: "ai-claim-test-root.png",
      testAnchors: false,
      headline: "Possible AI involvement",
    },
    {
      file: "capture-claim-test-root.png",
      testAnchors: true,
      headline: "Image history found",
    },
    {
      file: "corrupted-asset.png",
      testAnchors: true,
      headline: "Image history couldn't be verified",
    },
    {
      file: "no-manifest.png",
      testAnchors: false,
      headline: "No background information found",
    },
    { file: "metadata-ai-tool.png", testAnchors: false, headline: "Possible AI involvement" },
    {
      file: "metadata-edit-tool.png",
      testAnchors: false,
      headline: "No background information found",
    },
    {
      file: "contradictory-claim-test-root.png",
      testAnchors: true,
      headline: "Conflicting information found",
    },
  ];

  for (const item of cases) {
    await runFixture(page, item.file, { testAnchors: item.testAnchors });
    await expect(page.locator(".headline h3")).toHaveText(item.headline);
  }
});

test("positive evidence stays visible with partial coverage", async ({ page }) => {
  await page.goto("/");
  await runFixture(page, "ai-claim-test-root.png", { testAnchors: true });
  await expect(page.locator(".headline h3")).toHaveText("Made with AI");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  const coverage = page.locator(".coverage");
  await expect(coverage).toContainText("Content Credentials: checked");
  const capabilities = (await (await page.request.get("/api/capabilities")).json()) as {
    checkers: { id: string; available: boolean }[];
  };
  const openai = capabilities.checkers.find((checker) => checker.id === "openai-provenance");
  if (openai?.available) {
    await expect(coverage).toContainText("OpenAI: not run");
  } else {
    await expect(coverage).toContainText("Extra services: Not included in this version.");
  }
  await expect(page.locator(".caveat")).toContainText("does not prove");
});

test("the per-check deadline stops a hung check and the worker recovers", async ({ page }) => {
  await page.addInitScript(() => {
    (
      window as unknown as { __IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__?: number }
    ).__IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__ = 1;
  });
  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));

  const article = page.locator("article[data-scan-id]");
  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        return scanId ? await article.getAttribute("data-outcome") : null;
      },
      { timeout: 30_000 },
    )
    .toBe("error");
  await expect(page.getByTestId("scan-error")).toContainText(/took too long/i);

  await page.evaluate(() => {
    (
      window as unknown as { __IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__?: number }
    ).__IMAGE_PROVENANCE_CHECK_TIMEOUT_MS__ = 30_000;
  });
  await runFixture(page, "ai-claim-test-root.png", { testAnchors: true });
  await expect(page.locator(".headline h3")).toHaveText("Made with AI");
});

test("large images keep byte-level checks without a preview", async ({ page }) => {
  await page.goto("/");
  await runFixture(page, "large-dimensions.png");
  await expect(page.locator(".preview-skipped")).toContainText("Preview skipped");
  await expect(page.locator(".headline h3")).toHaveText("No background information found");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  const facts = page.locator(".image-facts");
  await expect(facts).toContainText("6,000 × 3,000");
  await expect(facts).toContainText("Digital fingerprint");
});

test("hostile metadata strings are inert and redacted", async ({ page }) => {
  await page.goto("/");

  await runFixture(page, "metadata-unsigned-software.png");
  await runFixture(page, "metadata-params.png");
  await page.getByRole("button", { name: "Technical", exact: true }).click();

  const injected = await page.evaluate(() => {
    const scope = window as unknown as { __pwned?: unknown };
    return {
      pwned: scope.__pwned !== undefined,
      injectedImg: document.querySelector("img[src='x']") !== null,
    };
  });
  expect(injected.pwned).toBe(false);
  expect(injected.injectedImg).toBe(false);

  const raw = await page.evaluate(
    () => document.querySelector("article[data-scan-id] pre")?.textContent ?? "",
  );
  expect(raw).toContain('"value": null');
  expect(raw).not.toContain("<script>");
});

test("downloaded report is sanitised", async ({ page }) => {
  await page.goto("/");
  await runFixture(page, "metadata-ai-tool.png", { testAnchors: true });

  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await page.getByText("Report options", { exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download report" }).click();
  const download = await downloadPromise;
  const path = await download.path();
  expect(path).not.toBeNull();
  const report = JSON.parse(readFileSync(path as string, "utf8")) as {
    schemaVersion: number;
    appVersion: string;
    inputMethod: string;
    image: { sha256: string | null; width: number } | null;
    headline: { kind: string };
    findings: unknown[];
    caveats: string[];
  };

  expect(report.schemaVersion).toBe(1);
  expect(report.appVersion).toMatch(/^\d+\.\d+\.\d+/);
  expect(report.inputMethod).toBe("file");
  expect(report.image?.width).toBe(64);
  expect(report.image?.sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(report.headline.kind).toBe("ai-related");
  expect(report.findings.length).toBeGreaterThan(0);
  expect(report.caveats.join(" ")).toMatch(/does not prove/i);

  const serialised = JSON.stringify(report);
  expect(serialised).not.toMatch(/metadata-ai-tool|\.png"/);
  expect(serialised).not.toContain("https://");
  expect(serialised).not.toContain("synthetic fixture");
});
