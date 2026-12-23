import { test, expect, type BrowserContext, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const BASE_URL = "http://127.0.0.1:4173";
const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const TRUST_ANCHORS = readFileSync(
  join(import.meta.dirname, "..", "fixtures", "trust", "test-roots.pem"),
  "utf8",
);

async function preparePage(
  page: Page,
  context: BrowserContext,
  trusted: boolean,
): Promise<{ requests: string[] }> {
  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));

  await context.route("**/*", (route) => {
    const url = route.request().url();
    if (!url.startsWith(BASE_URL)) return route.abort();
    return route.continue();
  });
  await page.route("**/api/check**", (route) => route.abort());

  if (trusted) {
    await page.addInitScript((anchors) => {
      (
        window as unknown as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: string }
      ).__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors;
    }, TRUST_ANCHORS);
  }

  await page.goto("/");
  return { requests };
}

async function scanFixture(page: Page, file: string): Promise<void> {
  await page.setInputFiles("#image-input", join(FIXTURES, file));
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 90_000 });
  await page.getByRole("button", { name: "Technical", exact: true }).click();
}

function assertLocalOnly(requests: string[]): void {
  expect(requests.filter((url) => !url.startsWith(BASE_URL))).toEqual([]);
  expect(requests.filter((url) => url.includes("/api/check"))).toEqual([]);
}

async function openPanel(page: Page, summary: string): Promise<void> {
  const panel = page.locator(`details:has(> summary:text-is("${summary}"))`);
  await expect(panel).toHaveCount(1);
  if (!(await panel.evaluate((element) => (element as HTMLDetailsElement).open))) {
    await panel.locator("summary").click();
  }
  await expect(panel).toHaveJSProperty("open", true);
}

test("trusted generation shows credential checks and recorded history without overflow", async ({
  page,
  context,
}) => {
  await page.setViewportSize({ width: 320, height: 900 });
  const { requests } = await preparePage(page, context, true);
  await scanFixture(page, "ai-claim-test-root.png");

  await expect(page.locator(".headline h3")).toHaveText("Made with AI");
  await openPanel(page, "Credential verification");
  const credentials = page.locator("details.credential-checks");
  await expect(credentials.locator(".credential-check-passed")).toHaveCount(3);
  await expect(
    credentials.locator(".credential-check").filter({ hasText: "Image binding" }),
  ).toContainText("Image bindingPassed");
  await expect(
    credentials.locator(".credential-check").filter({ hasText: "Signature" }),
  ).toContainText("SignaturePassed");
  await expect(
    credentials.locator(".credential-check").filter({ hasText: "Trusted signer" }),
  ).toContainText("Trusted signerPassed");

  await openPanel(page, "Recorded image history");
  const history = page.locator("details.recorded-history");
  await expect(history.locator(".history-verification")).toContainText(
    "verified signature and trusted signer",
  );
  await expect(history).toContainText("Image created");

  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  for (const selector of [".credential-checks", ".recorded-history"]) {
    expect(
      await page
        .locator(selector)
        .evaluate((element) => element.scrollWidth <= element.clientWidth),
    ).toBe(true);
  }
  assertLocalOnly(requests);
});

test("unknown signer stays untrusted in both panels", async ({ page, context }) => {
  const { requests } = await preparePage(page, context, false);
  await scanFixture(page, "ai-claim-test-root.png");

  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await openPanel(page, "Credential verification");
  const credentials = page.locator("details.credential-checks");
  await expect(credentials.locator(".credential-check-passed")).toHaveCount(2);
  const signerCheck = credentials
    .locator(".credential-check")
    .filter({ hasText: "Trusted signer" });
  await expect(signerCheck).toContainText("Failed");
  await expect(signerCheck).toContainText("not trusted");

  await openPanel(page, "Recorded image history");
  await expect(page.locator(".history-verification")).toContainText(
    "signature is valid, but its signer is not trusted",
  );
  assertLocalOnly(requests);
});

test("corrupted binding keeps the unverified declaration warning", async ({ page, context }) => {
  const { requests } = await preparePage(page, context, true);
  await scanFixture(page, "corrupted-asset.png");

  await expect(page.locator(".headline h3")).toHaveText("Image history couldn't be verified");
  await openPanel(page, "Credential verification");
  const credentials = page.locator("details.credential-checks");
  await expect(credentials).toContainText("failed verification overall");
  await expect(credentials.getByLabel("Signature: Passed")).toBeVisible();
  await expect(credentials.getByLabel("Trusted signer: Passed")).toBeVisible();
  await expect(
    credentials.locator(".credential-check").filter({ hasText: "Image binding" }),
  ).toContainText("Failed");

  await openPanel(page, "Recorded image history");
  await expect(page.locator(".history-verification")).toContainText(
    "failed verification. Treat these as unverified declarations",
  );
  await expect(page.locator(".recorded-history")).toContainText(
    "not a complete or independently verified history",
  );
  assertLocalOnly(requests);
});
