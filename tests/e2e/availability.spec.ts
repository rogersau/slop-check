import { test, expect } from "@playwright/test";
import { join } from "node:path";
import { REMOTE_CONSENT_POLICY_VERSION, REMOTE_PROVIDERS } from "../../shared/remote";

test("service availability can recover without replacing local evidence or uploading an image", async ({
  page,
}) => {
  let requests = 0;
  let available = false;
  let uploads = 0;
  await page.route("**/api/check", async (route) => {
    uploads += 1;
    await route.abort();
  });
  await page.route("**/api/capabilities", async (route) => {
    requests += 1;
    if (!available) {
      await route.abort();
      return;
    }
    await route.fulfill({
      json: {
        schemaVersion: 1,
        generatedAt: "2026-09-18T00:00:00Z",
        documentationReviewedAt: "2026-09-14",
        checkers: [
          {
            id: "openai-provenance",
            kind: "remote",
            available: true,
            reasonCode: null,
            techniques: ["c2pa", "synthid"],
          },
        ],
        consent: { policyVersion: REMOTE_CONSENT_POLICY_VERSION, providers: REMOTE_PROVIDERS },
      },
    });
  });
  await page.goto("/");
  await page.setInputFiles(
    "#image-input",
    join(import.meta.dirname, "..", "fixtures", "images", "metadata-ai-tool.png"),
  );
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".coverage")).toContainText("Availability could not be checked");
  const scanId = await article.getAttribute("data-scan-id");
  const requestsBeforeRetry = requests;
  available = true;
  await page.getByRole("button", { name: "Refresh service availability" }).click();
  await expect(
    page.getByRole("checkbox", { name: "Allow OpenAI to check this image" }),
  ).not.toBeChecked();
  await expect(page.getByRole("button", { name: "Send to OpenAI and check" })).toBeDisabled();
  await expect(article).toHaveAttribute("data-scan-id", scanId!);
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  expect(requests).toBe(requestsBeforeRetry + 1);
  expect(uploads).toBe(0);
});
