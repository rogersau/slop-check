import { expect, test } from "@playwright/test";
import { join } from "node:path";
import {
  REMOTE_CONSENT_POLICY_VERSION,
  REMOTE_PROVIDERS,
  TURNSTILE_ACTION,
  TURNSTILE_TOKEN_HEADER,
} from "../../shared/remote";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");

test("Turnstile widget loads lazily only after consent, gates sending, and attaches a fresh token", async ({
  page,
}) => {
  const turnstileRequests: string[] = [];
  const sentHeaders: Record<string, string>[] = [];

  await page.route("https://challenges.cloudflare.com/**", async (route) => {
    turnstileRequests.push(route.request().url());
    await route.fulfill({
      contentType: "application/javascript",
      body: `
        window.__turnstileRenders = [];
        window.turnstile = {
          render(container, options) {
            window.__turnstileRenders.push({ sitekey: options.sitekey, action: options.action });
            const btn = document.createElement("button");
            btn.type = "button";
            btn.textContent = "Complete mock Turnstile";
            btn.addEventListener("click", () => options.callback("0.mock-turnstile-token-" + window.__turnstileRenders.length));
            container.replaceChildren(btn);
            return "widget-" + window.__turnstileRenders.length;
          },
          reset() {},
          remove() {},
        };
      `,
    });
  });

  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        schemaVersion: 1,
        generatedAt: "2026-09-20T00:00:00Z",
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
        turnstile: { required: true, siteKey: "0x4AAAAAAA_e2e_site_key" },
        consent: {
          policyVersion: REMOTE_CONSENT_POLICY_VERSION,
          providers: [...REMOTE_PROVIDERS],
        },
      },
    }),
  );

  await page.route("**/api/check", async (route) => {
    sentHeaders.push(route.request().headers());
    const scanId = route.request().headers()["x-scan-id"] ?? "";
    const result = {
      scanId,
      checkerId: "openai-provenance",
      location: "provider",
      status: "completed",
      findings: [],
      reasonCode: null,
      durationMs: 1,
      limitations: ["Mocked Turnstile-gated transport."],
    };
    await route.fulfill({
      contentType: "application/x-ndjson",
      body:
        [
          { type: "started", version: 1, sequence: 1, scanId },
          { type: "check_result", version: 1, sequence: 2, scanId, result },
          { type: "complete", version: 1, sequence: 3, scanId },
        ]
          .map((event) => JSON.stringify(event))
          .join("\n") + "\n",
    });
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");

  // Turnstile must NOT load during local-only checks before explicit consent.
  expect(turnstileRequests).toEqual([]);

  const section = page.locator(".remote-check");
  const checkbox = section.getByRole("checkbox", { name: "Allow OpenAI to check this image" });
  const send = section.getByRole("button", { name: "Send to OpenAI and check" });
  await expect(send).toBeDisabled();

  await checkbox.check();
  const solveButton = section.getByRole("button", { name: "Complete mock Turnstile" });
  await expect(solveButton).toBeVisible();
  expect(turnstileRequests).toHaveLength(1);
  // Still disabled until Turnstile produces a token.
  await expect(send).toBeDisabled();

  const renders = await page.evaluate(
    () =>
      (window as typeof window & { __turnstileRenders?: { sitekey: string; action: string }[] })
        .__turnstileRenders ?? [],
  );
  expect(renders).toEqual([{ sitekey: "0x4AAAAAAA_e2e_site_key", action: TURNSTILE_ACTION }]);

  await solveButton.click();
  await expect(send).toBeEnabled();
  await send.click();
  await expect(section).toContainText("Additional check complete.");
  expect(sentHeaders).toHaveLength(1);
  expect(sentHeaders[0]?.[TURNSTILE_TOKEN_HEADER]).toBe("0.mock-turnstile-token-1");
});

test("fails closed in UI when Turnstile is required but no site key is configured", async ({
  page,
}) => {
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        schemaVersion: 1,
        generatedAt: "2026-09-20T00:00:00Z",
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
        turnstile: { required: true, siteKey: null },
        consent: {
          policyVersion: REMOTE_CONSENT_POLICY_VERSION,
          providers: [...REMOTE_PROVIDERS],
        },
      },
    }),
  );

  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");

  const section = page.locator(".remote-check");
  await section.getByRole("checkbox", { name: "Allow OpenAI to check this image" }).check();
  await expect(section).toContainText("Human verification is not configured");
  await expect(section.getByRole("button", { name: "Send to OpenAI and check" })).toBeDisabled();
});
