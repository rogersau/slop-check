import { cloudflare } from "@cloudflare/vite-plugin";
import react from "@vitejs/plugin-react";
import { defineConfig, lazyPlugins } from "vite-plus";

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
  staged: {
    "*": "vp check --fix",
  },
  test: {
    include: ["src/**/*.test.ts", "tests/unit/**/*.test.ts"],
  },
  fmt: {},
  lint: {
    plugins: ["react", "typescript", "oxc"],
    rules: {
      "react/rules-of-hooks": "error",
      "react/only-export-components": [
        "warn",
        {
          allowConstantExport: true,
        },
      ],
      "vite-plus/prefer-vite-plus-imports": "error",
    },
    options: {
      typeAware: true,
      typeCheck: true,
    },
    jsPlugins: [
      {
        name: "vite-plus",
        specifier: "vite-plus/oxlint-plugin",
      },
    ],
  },
  // The Cloudflare plugin rejects Vitest's Node resolution settings, and pure
  // logic tests do not need the Workers runtime.
  plugins: lazyPlugins(() => (mode === "test" ? [react()] : [react(), cloudflare()])),
}));
