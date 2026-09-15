import { test, expect } from "@playwright/test";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");

test("built Worker serves the app, security headers and fail-closed API", async ({
  page,
  request,
}) => {
  const consoleErrors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => consoleErrors.push(error.message));

  const external: string[] = [];
  page.on("request", (requestEvent) => {
    const url = requestEvent.url();
    if (url.startsWith("blob:") || url.startsWith("data:")) return;
    if (!url.startsWith("http://127.0.0.1:4175")) external.push(url);
  });

  const response = await page.goto("/");
  expect(response?.status()).toBe(200);
  const headers = response?.headers() ?? {};
  expect(headers["content-security-policy"]).toContain("wasm-unsafe-eval");
  expect(headers["x-content-type-options"]).toBe("nosniff");
  expect(headers["referrer-policy"]).toBe("no-referrer");

  const capabilities = await request.get("/api/capabilities");
  expect(capabilities.status()).toBe(200);
  const body = (await capabilities.json()) as {
    schemaVersion: number;
    checkers: { kind: string; available: boolean; reasonCode: string | null }[];
  };
  expect(body.schemaVersion).toBe(1);
  const remote = body.checkers.filter((checker) => checker.kind === "remote");
  expect(remote.length).toBeGreaterThan(0);
  expect(remote.every((checker) => !checker.available && checker.reasonCode !== null)).toBe(true);

  const check = await request.post("/api/check", {
    headers: { Origin: "http://127.0.0.1:4175" },
    data: "not an image",
  });
  expect(check.status()).toBe(503);

  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });
  await expect(page.locator(".headline h3")).toHaveText("No supported provenance signals found");

  expect(consoleErrors).toEqual([]);
  expect(external).toEqual([]);
});
