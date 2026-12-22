import { defineConfig } from "@playwright/test";
import { env } from "node:process";

const baseURL = env.COMPAT_BASE_URL ?? "http://127.0.0.1:4173";
const localTls = /^https:\/\/(?:127\.0\.0\.1|localhost):/.test(baseURL);

export default defineConfig({
  testDir: "tests/e2e",
  testMatch: /(?:browser-compatibility|remote-consent)\.spec\.ts/,
  outputDir: "test-results/compatibility",
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  timeout: 120_000,
  use: {
    baseURL,
    ignoreHTTPSErrors: localTls,
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "firefox",
      use: { browserName: "firefox", viewport: { width: 1280, height: 900 } },
    },
    {
      name: "webkit",
      use: { browserName: "webkit", viewport: { width: 1280, height: 900 } },
    },
  ],
  webServer: {
    command: "vp dev --host 127.0.0.1 --port 4173 --strictPort",
    url: "http://127.0.0.1:4173",
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
