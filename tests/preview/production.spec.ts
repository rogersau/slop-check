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
  await expect(page.locator(".headline h3")).toHaveText("No background information found");

  expect(consoleErrors).toEqual([]);
  expect(external).toEqual([]);
});

test("built Worker serves sharded same-origin visual model and runs real on-device ONNX scan with zero Hugging Face requests", async ({
  page,
}) => {
  const consoleErrors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => consoleErrors.push(error.message));

  const modelPartResponses: Array<{ url: string; status: number; cacheControl: string }> = [];
  const dinoPartResponses: Array<{ url: string; status: number }> = [];
  const huggingFaceRequests: string[] = [];
  page.on("request", (req) => {
    const url = req.url();
    if (/huggingface\.co|hf\.co/i.test(url)) huggingFaceRequests.push(url);
  });
  page.on("response", (resp) => {
    const url = resp.url();
    if (url.includes("/models/slop-check-vit384-v10-fp16/")) {
      modelPartResponses.push({
        url,
        status: resp.status(),
        cacheControl: resp.headers()["cache-control"] ?? "",
      });
    } else if (url.includes("/models/slop-check-siglip2-srm-v7-q4/")) {
      dinoPartResponses.push({ url, status: resp.status() });
    }
  });

  await page.goto("/");
  await page.setInputFiles("#image-input", join(FIXTURES, "no-manifest.png"));
  const article = page.locator("article[data-scan-id]");
  await expect(article).toHaveAttribute("data-outcome", "completed", { timeout: 60_000 });

  // Switch to Technical view so the full VisualModelPanel controls are visible
  const techBtn = page
    .getByRole("tab", { name: /technical/i })
    .or(page.getByRole("button", { name: /technical/i }));
  if ((await techBtn.count()) > 0) {
    await techBtn.first().click();
  }

  const runBtn = page
    .locator("#visual-model-panel")
    .getByRole("button", { name: /run visual ai scan/i });
  await expect(runBtn).toBeVisible({ timeout: 15_000 });
  await runBtn.click();

  const resultCard = page.locator("#visual-model-panel .visual-result-card");
  await expect(resultCard).toBeVisible({ timeout: 90_000 });
  await expect(resultCard.locator(".visual-meter-caption code")).toHaveText(/0\.\d{3}|1\.000/);

  // Open details and verify our newly trained model label & revision rendered
  await resultCard.locator("details.visual-details summary").click();
  await expect(resultCard.locator("details.visual-details")).toContainText(
    "Slop Check ViT-384 v10 (Spatial-Distilled · FP16)",
  );
  await expect(resultCard.locator("details.visual-details")).toContainText("6bb662ca1ff2");

  expect(modelPartResponses.map((r) => r.status)).toEqual([200, 200]);
  expect(modelPartResponses.some((r) => r.url.endsWith(".part0"))).toBe(true);
  expect(modelPartResponses.some((r) => r.url.endsWith(".part1"))).toBe(true);

  // Now click opt-in Deep Scan (+64.2 MB once) and verify real 2-model orthogonal inference (ViT-384 v10 + SigLIP2-SRM 384 v7 Q4)
  const deepBtn = page
    .locator("#visual-model-panel")
    .getByRole("button", { name: /run deep scan/i });
  await expect(deepBtn).toBeVisible({ timeout: 10_000 });
  await deepBtn.click();

  await expect(
    resultCard.locator(".visual-mode-badge", { hasText: "Deep Scan (2 models)" }),
  ).toBeVisible({
    timeout: 90_000,
  });
  await expect(resultCard.locator(".visual-ensemble-breakdown")).toContainText(
    "Slop Check ViT-384 v10",
  );
  await expect(resultCard.locator(".visual-ensemble-breakdown")).toContainText(
    "Slop Check SigLIP2-SRM 384 v7",
  );

  // Only the 3 new SigLIP shards should be downloaded; ViT-384 stayed warm in memory (still 2 responses)!
  expect(modelPartResponses).toHaveLength(2);
  expect(dinoPartResponses.map((r) => r.status)).toEqual([200, 200, 200]);
  expect(dinoPartResponses.some((r) => r.url.endsWith(".part0"))).toBe(true);
  expect(dinoPartResponses.some((r) => r.url.endsWith(".part1"))).toBe(true);
  expect(dinoPartResponses.some((r) => r.url.endsWith(".part2"))).toBe(true);
  expect(huggingFaceRequests).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
