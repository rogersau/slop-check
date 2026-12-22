import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests/visual",
  outputDir: "test-results/visual",
  workers: 1,
  timeout: 90_000,
  use: { baseURL: "http://127.0.0.1:4176", trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "firefox", use: { browserName: "firefox" } },
    { name: "webkit", use: { browserName: "webkit" } },
  ],
  webServer: {
    command: "pnpm visual:dev",
    url: "http://127.0.0.1:4176",
    reuseExistingServer: true,
  },
});
