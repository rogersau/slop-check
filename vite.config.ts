import { cloudflare } from "@cloudflare/vite-plugin";
import react from "@vitejs/plugin-react";
import { defineConfig, lazyPlugins } from "vite-plus";

/**
 * `@huggingface/transformers` overrides `ONNX_ENV.wasm.wasmPaths` to jsDelivr
 * on opt-in click, leaving onnxruntime-web's static `new URL("ort-wasm-*.wasm")`
 * fallback unused while exceeding Cloudflare Workers' 25 MiB static asset cap.
 */
const dropUnusedOrtWasm = {
  name: "drop-unused-ort-wasm",
  generateBundle(_options: unknown, bundle: Record<string, unknown>) {
    for (const fileName of Object.keys(bundle)) {
      if (/(?:^|\/)ort-wasm[^/]*\.wasm$/.test(fileName)) {
        delete bundle[fileName];
      }
    }
  },
};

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
  worker: {
    plugins: () => [dropUnusedOrtWasm],
  },
  // The Cloudflare plugin rejects Vitest's Node resolution settings, and pure
  // logic tests do not need the Workers runtime.
  plugins: lazyPlugins(() =>
    mode === "test" ? [react()] : [react(), cloudflare(), dropUnusedOrtWasm],
  ),
}));
