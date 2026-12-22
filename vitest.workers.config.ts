import { cloudflareTest } from "@cloudflare/vitest-pool-workers";
import { defineConfig } from "vite-plus";

export default defineConfig({
  plugins: [
    cloudflareTest({
      wrangler: { configPath: "./wrangler.jsonc" },
      // Deterministic closed gates: tests must never inherit a developer's
      // .dev.vars, which would otherwise enable real provider traffic.
      miniflare: {
        bindings: {
          ENVIRONMENT: "",
          ALLOWED_ORIGINS: "",
          OPENAI_PUBLIC_APPROVED: "false",
          OPENAI_API_KEY: "",
          OPENAI_FEATURE_FLAG: "false",
          OPENAI_DAILY_QUOTA: "0",
          TURNSTILE_SITE_KEY: "",
          TURNSTILE_SECRET_KEY: "",
        },
      },
    }),
  ],
  test: {
    include: ["tests/workers/**/*.spec.ts"],
  },
});
