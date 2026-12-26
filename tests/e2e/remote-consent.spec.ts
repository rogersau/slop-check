import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { REMOTE_CONSENT_POLICY_VERSION, REMOTE_PROVIDERS } from "../../shared/remote";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");

test("mocked remote transport requires consent for the displayed provider and resets for a new image", async ({
  page,
  browserName,
}) => {
  const uploads: Buffer[] = [];
  const headers: Record<string, string>[] = [];
  await page.addInitScript(() => {
    const target = window as typeof window & { __IMAGE_PROVENANCE_UPLOAD_BYTES__?: number[] };
    target.__IMAGE_PROVENANCE_UPLOAD_BYTES__ = undefined;
    const originalFetch = window.fetch.bind(window);
    window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      const body = init?.body;
      if (url.endsWith("/api/check") && body && typeof body !== "string" && "arrayBuffer" in body) {
        target.__IMAGE_PROVENANCE_UPLOAD_BYTES__ = [
          ...new Uint8Array(await (body as Blob).arrayBuffer()),
        ];
      }
      return originalFetch(input, init);
    }) as typeof window.fetch;
  });
  await page.route("**/api/check", async (route) => {
    uploads.push(route.request().postDataBuffer() ?? Buffer.alloc(0));
    headers.push(route.request().headers());
    const scanId = route.request().headers()["x-scan-id"];
    const result = {
      scanId,
      checkerId: "openai-provenance",
      location: "provider",
      status: "completed",
      findings: [],
      reasonCode: null,
      durationMs: 1,
      limitations: ["Mocked transport; not a live provider result."],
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
  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        schemaVersion: 1,
        generatedAt: "2026-09-17T00:00:00Z",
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
        consent: {
          policyVersion: REMOTE_CONSENT_POLICY_VERSION,
          providers: [
            { id: "other-provider", label: "Other", disclosure: "Not selected." },
            ...REMOTE_PROVIDERS,
          ],
        },
      },
    }),
  );
  await page.goto("/");
  const file = join(FIXTURES, "no-manifest.png");
  await page.setInputFiles("#image-input", file);
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");

  const section = page.locator(".remote-check");
  const checkbox = section.getByRole("checkbox", { name: "Allow OpenAI to check this image" });
  const send = section.getByRole("button", { name: "Send to OpenAI and check" });
  await expect(section).toContainText("not eligible for Zero Data Retention");
  await expect(checkbox).not.toBeChecked();
  await expect(send).toBeDisabled();
  await checkbox.check();
  await expect(send).toBeEnabled();
  await checkbox.uncheck();
  await expect(send).toBeDisabled();
  expect(uploads).toHaveLength(0);

  await checkbox.check();
  await send.click();
  await expect(section).toContainText("Additional check complete.");
  expect(uploads).toHaveLength(1);
  const uploadBytes = await page.evaluate(
    () =>
      (window as typeof window & { __IMAGE_PROVENANCE_UPLOAD_BYTES__?: number[] })
        .__IMAGE_PROVENANCE_UPLOAD_BYTES__,
  );
  expect(Buffer.from(uploadBytes ?? [])).toEqual(await readFile(file));
  // This WPE WebKit build omits File bodies from intercepted request metadata.
  // Keep the wire-body assertion where available, plus the fetch-input check above.
  if (browserName !== "webkit") expect(uploads[0]).toEqual(await readFile(file));
  expect(headers[0]?.["x-provider"]).toBe("openai-provenance");
  expect(headers[0]?.["x-consent-policy"]).toBe(REMOTE_CONSENT_POLICY_VERSION);

  await page.setInputFiles("#image-input", join(FIXTURES, "metadata-ai-tool.png"));
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await expect(checkbox).not.toBeChecked();
  await expect(send).toBeDisabled();
  expect(uploads).toHaveLength(1);
});

test("supports switching between OpenAI and Google Verify AI with independent consent and disclosure", async ({
  page,
}) => {
  const sentProviders: string[] = [];
  await page.route("**/api/check", async (route) => {
    const reqHeaders = route.request().headers();
    const providerId = reqHeaders["x-provider"] ?? "";
    const scanId = reqHeaders["x-scan-id"] ?? "";
    sentProviders.push(providerId);
    const result = {
      scanId,
      checkerId: providerId,
      location: "provider",
      status: "completed",
      findings: [
        {
          kind: "unknown",
          technique: "google-verify-ai",
          detection: "detected",
          validation: "not_applicable",
          scope: "generation",
          aiRelated: true,
          issuer: "Google Cloud Verify AI",
          model: "ai-content-detection@001",
          generatedAt: null,
          fieldPath: "aiGeneratedLikelihood:HIGH",
          summary:
            "Google Verify AI reported a high statistical AI-generation likelihood (HIGH). Statistical signal — not cryptographic proof.",
        },
      ],
      reasonCode: null,
      durationMs: 2,
      limitations: ["Mocked transport; not a live Google Cloud result."],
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

  await page.route("**/api/capabilities", (route) =>
    route.fulfill({
      json: {
        schemaVersion: 1,
        generatedAt: "2026-12-26T00:00:00Z",
        documentationReviewedAt: "2026-12-26",
        checkers: [
          {
            id: "openai-provenance",
            kind: "remote",
            available: true,
            reasonCode: null,
            techniques: ["c2pa", "synthid"],
          },
          {
            id: "google-watermark-check",
            kind: "remote",
            available: true,
            reasonCode: null,
            techniques: ["ai-detection", "c2pa"],
          },
        ],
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
  const googleTab = section.getByRole("button", { name: "Google Verify AI" });
  await expect(googleTab).toBeVisible();
  await googleTab.click();

  await expect(section).toContainText("processes media in memory without storing");
  const checkbox = section.getByRole("checkbox", {
    name: "Allow Google Verify AI to check this image",
  });
  const send = section.getByRole("button", { name: "Send to Google Verify AI and check" });
  await expect(checkbox).not.toBeChecked();
  await expect(send).toBeDisabled();
  expect(sentProviders).toHaveLength(0);

  await checkbox.check();
  await send.click();
  await expect(section).toContainText("Additional check complete.");
  expect(sentProviders).toEqual(["google-watermark-check"]);
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
});
