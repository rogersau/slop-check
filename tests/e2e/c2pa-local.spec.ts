import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const FIXTURES = join(import.meta.dirname, "..", "fixtures", "images");
const TEST_ANCHORS = readFileSync(
  join(import.meta.dirname, "..", "fixtures", "trust", "test-roots.pem"),
  "utf8",
);

type Report = {
  manifestPresent: boolean;
  validationState: string | null;
  validationCodes: { success: string[]; informational: string[]; failure: string[] };
  signature: { issuer: string | null } | null;
  actions: { action: string; aiRelated: boolean }[];
  findings: {
    technique: string;
    detection: string;
    validation: string;
    scope: string;
  }[];
  trustSnapshot: { retrievedAt: string; sha256: string };
  limitations: string[];
};

async function checkFixture(page: Page, file: string): Promise<Report> {
  const article = page.locator("article[data-scan-id]");
  const before = (await article.count()) > 0 ? await article.getAttribute("data-scan-id") : null;

  await page.setInputFiles("#image-input", join(FIXTURES, file));

  await expect
    .poll(
      async () => {
        const scanId = await article.getAttribute("data-scan-id").catch(() => null);
        if (!scanId || scanId === before) return "waiting";
        return (await article.getAttribute("data-outcome").catch(() => null)) ?? "waiting";
      },
      { timeout: 90_000 },
    )
    .not.toBe("waiting");

  await expect(article).toHaveAttribute("data-outcome", "completed");
  await page.getByRole("button", { name: "Technical", exact: true }).click();
  const text = await page.evaluate(
    () => document.querySelector("article[data-scan-id] pre")?.textContent ?? "",
  );
  const local = JSON.parse(text) as { c2pa: Report | null; c2paError: string | null };
  expect(local.c2paError).toBeNull();
  if (!local.c2pa) throw new Error("expected a C2PA report");
  return local.c2pa;
}

test.describe("local C2PA verification", () => {
  test("distinguishes structural outcomes with networking blocked", async ({ page, context }) => {
    const observed: string[] = [];
    page.on("request", (request) => observed.push(request.url()));
    await context.route("**/*", (route) => {
      observed.push(route.request().url());
      return route.continue();
    });

    await page.addInitScript((anchors) => {
      (
        window as unknown as { __IMAGE_PROVENANCE_TEST_TRUST_PEM__?: string }
      ).__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors;
    }, TEST_ANCHORS);

    await page.goto("/");

    const trusted = await checkFixture(page, "ai-claim-test-root.png");
    expect(trusted.manifestPresent).toBe(true);
    expect(trusted.validationState).toBe("Trusted");
    expect(trusted.validationCodes.success).toContain("signingCredential.trusted");
    expect(trusted.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.actions",
        detection: "detected",
        validation: "trusted",
        scope: "generation",
      }),
    );

    const requestsBeforeOffline = observed.length;
    await context.setOffline(true);

    const capture = await checkFixture(page, "capture-claim-test-root.png");
    expect(capture.validationState).toBe("Trusted");
    expect(capture.findings).toContainEqual(
      expect.objectContaining({ scope: "capture", detection: "detected", validation: "trusted" }),
    );
    expect(capture.findings.some((finding) => finding.scope === "generation")).toBe(false);

    const corrupted = await checkFixture(page, "corrupted-asset.png");
    expect(corrupted.validationState).toBe("Invalid");
    expect(corrupted.validationCodes.failure).toContain("assertion.dataHash.mismatch");
    expect(corrupted.findings[0]).toMatchObject({ detection: "detected", validation: "invalid" });

    const remote = await checkFixture(page, "remote-manifest.png");
    expect(remote.manifestPresent).toBe(false);
    expect(remote.findings[0]).toMatchObject({
      detection: "inconclusive",
      validation: "incomplete",
    });
    expect(remote.limitations.join(" ")).toMatch(/online record/i);

    const absent = await checkFixture(page, "no-manifest.png");
    expect(absent.manifestPresent).toBe(false);
    expect(absent.findings[0]).toMatchObject({
      detection: "not_detected",
      validation: "not_present",
    });

    expect(observed.length).toBe(requestsBeforeOffline);

    const external = observed.filter((url) => !url.startsWith("http://127.0.0.1:4173"));
    expect(external).toEqual([]);
    expect(observed.some((url) => url.includes("example.invalid"))).toBe(false);
  });

  test("valid signature with unknown trust stays unverified", async ({ page, context }) => {
    const external: string[] = [];
    await context.route("**/*", (route) => {
      const url = route.request().url();
      if (!url.startsWith("http://127.0.0.1:4173")) external.push(url);
      return route.continue();
    });

    await page.goto("/");
    const report = await checkFixture(page, "ai-claim-test-root.png");

    expect(report.validationState).toBe("Valid");
    expect(report.validationCodes.failure).toContain("signingCredential.untrusted");
    expect(report.signature?.issuer).toBe("C2PA Test Signing Cert");
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.actions",
        detection: "detected",
        validation: "valid_untrusted",
        scope: "generation",
      }),
    );
    expect(report.trustSnapshot.retrievedAt).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    expect(external).toEqual([]);
  });
});
