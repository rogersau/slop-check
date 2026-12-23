import { test, expect, type Page } from "@playwright/test";
import { join } from "node:path";
import { REMOTE_CONSENT_POLICY_VERSION, REMOTE_PROVIDERS } from "../../shared/remote";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const POSITIVE_SUMMARY = "Synthetic provider positive that must wait for the complete event.";

function capabilities() {
  return {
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
    consent: {
      policyVersion: REMOTE_CONSENT_POLICY_VERSION,
      providers: [...REMOTE_PROVIDERS],
    },
  };
}

function checkResult(scanId: string) {
  return {
    scanId,
    checkerId: "openai-provenance",
    location: "provider" as const,
    status: "completed" as const,
    findings: [
      {
        kind: "watermark" as const,
        technique: "synthid",
        detection: "detected" as const,
        validation: "not_applicable" as const,
        scope: "unknown" as const,
        aiRelated: true,
        issuer: null,
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary: POSITIVE_SUMMARY,
      },
    ],
    reasonCode: null,
    durationMs: 1,
    limitations: [],
  };
}

async function preparePage(page: Page) {
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: capabilities() }));
  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
  await expect(page.locator("article[data-scan-id]")).toHaveAttribute("data-outcome", "completed");
  const section = page.locator(".remote-check");
  await section.getByRole("checkbox", { name: "Allow OpenAI to check this image" }).check();
  return section;
}

test("keeps a stalled remote stream running without publishing buffered positives", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const nativeFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const url =
        typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (!url.endsWith("/api/check")) return nativeFetch(input, init);

      const headers = new Headers(init?.headers);
      const scanId = headers.get("x-scan-id") ?? "";
      const result = {
        scanId,
        checkerId: "openai-provenance",
        location: "provider",
        status: "completed",
        findings: [
          {
            kind: "watermark",
            technique: "synthid",
            detection: "detected",
            validation: "not_applicable",
            scope: "unknown",
            aiRelated: true,
            issuer: null,
            model: null,
            generatedAt: null,
            fieldPath: null,
            summary: "Synthetic provider positive that must wait for the complete event.",
          },
        ],
        reasonCode: null,
        durationMs: 1,
        limitations: [],
      };
      const firstChunk =
        [
          { type: "started", version: 1, sequence: 1, scanId },
          { type: "check_result", version: 1, sequence: 2, scanId, result },
        ]
          .map((event) => JSON.stringify(event))
          .join("\n") + "\n";

      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(firstChunk));
          const signal = init?.signal;
          signal?.addEventListener(
            "abort",
            () => controller.error(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "content-type": "application/x-ndjson" },
      });
    };
  });
  const section = await preparePage(page);
  await section.getByRole("button", { name: "Send to OpenAI and check" }).click();

  await expect(section).toContainText("Checking with OpenAI");
  await expect(section).not.toContainText(POSITIVE_SUMMARY);
  await section.getByRole("button", { name: "Cancel" }).click();
  await expect(section).toContainText("The additional check was cancelled.");
  await expect(section).not.toContainText(POSITIVE_SUMMARY);
});

test("clears a truncated remote stream without showing its buffered findings", async ({ page }) => {
  await page.route("**/api/check", async (route) => {
    const scanId = route.request().headers()["x-scan-id"] ?? "";
    const body =
      [
        { type: "started", version: 1, sequence: 1, scanId },
        { type: "check_result", version: 1, sequence: 2, scanId, result: checkResult(scanId) },
      ]
        .map((event) => JSON.stringify(event))
        .join("\n") + "\n";
    await route.fulfill({ contentType: "application/x-ndjson", body });
  });
  const section = await preparePage(page);
  await section.getByRole("button", { name: "Send to OpenAI and check" }).click();

  await expect(section).toContainText("invalid check result");
  await expect(section).not.toContainText("Additional check complete.");
  await expect(section).not.toContainText(POSITIVE_SUMMARY);
});

test("cancelling and retrying an optional check preserves the pending fingerprint and local evidence", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const target = window as unknown as { __RELEASE_FINGERPRINT__?: () => void };
    const fingerprintGate = new Promise<void>((resolve) => {
      target.__RELEASE_FINGERPRINT__ = resolve;
    });
    const digest = crypto.subtle.digest.bind(crypto.subtle);
    crypto.subtle.digest = async (algorithm, data) => {
      await fingerprintGate;
      return digest(algorithm, data);
    };

    const nativeFetch = window.fetch.bind(window);
    let requests = 0;
    window.fetch = async (input, init) => {
      const url =
        typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (!url.endsWith("/api/check")) return nativeFetch(input, init);
      requests += 1;
      const scanId = new Headers(init?.headers).get("x-scan-id") ?? "";
      const started = { type: "started", version: 1, sequence: 1, scanId };
      if (requests === 1) {
        return new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(new TextEncoder().encode(JSON.stringify(started) + "\n"));
              init?.signal?.addEventListener(
                "abort",
                () => controller.error(new DOMException("Aborted", "AbortError")),
                { once: true },
              );
            },
          }),
          { headers: { "content-type": "application/x-ndjson" } },
        );
      }
      const result = {
        scanId,
        checkerId: "openai-provenance",
        location: "provider",
        status: "completed",
        findings: [],
        reasonCode: null,
        durationMs: 1,
        limitations: ["Mocked retry; no provider contacted."],
      };
      return new Response(
        [
          started,
          { type: "check_result", version: 1, sequence: 2, scanId, result },
          { type: "complete", version: 1, sequence: 3, scanId },
        ]
          .map((event) => JSON.stringify(event))
          .join("\n") + "\n",
        { headers: { "content-type": "application/x-ndjson" } },
      );
    };
  });
  await page.route("**/api/check**", (route) => route.abort());
  await page.route("**/api/capabilities", (route) => route.fulfill({ json: capabilities() }));
  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "metadata-ai-tool.png"));
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  await expect(page.locator(".fingerprint code")).toHaveText("calculating…");
  const scanId = await article.getAttribute("data-scan-id");
  const section = page.locator(".remote-check");
  await section.getByRole("checkbox", { name: "Allow OpenAI to check this image" }).check();
  await section.getByRole("button", { name: "Send to OpenAI and check" }).click();
  await expect(section).toContainText("Checking with OpenAI");
  await section.getByRole("button", { name: "Cancel" }).click();
  await expect(section).toContainText("The additional check was cancelled.");
  await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
  await section.getByRole("button", { name: "Send to OpenAI and check" }).click();
  await expect(section).toContainText("Additional check complete.");

  await page.evaluate(() =>
    (window as unknown as { __RELEASE_FINGERPRINT__?: () => void }).__RELEASE_FINGERPRINT__?.(),
  );
  await expect(article).toHaveAttribute("data-outcome", "completed");
  await expect(article).toHaveAttribute("data-scan-id", scanId!);
  await expect(page.locator(".fingerprint code")).toHaveText(/^[a-f0-9]{64}$/);
  await expect(page.locator(".coverage")).toContainText("Content Credentials: checked");
  await expect(page.locator(".headline h3")).toHaveText("Possible AI involvement");
  await expect(section).toContainText("Additional check complete.");
});
