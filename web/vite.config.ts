import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// The page is static: `base: "./"` lets it run from any path (GitHub Pages project site, a static
// Hugging Face Space). webslm and the poucet-web module are built from source into target/ by
// scripts/build_webslm.sh and scripts/build_wasm.sh; nothing of them is committed here.
export default defineConfig({
  base: "./",
  resolve: {
    alias: {
      webslm: here("../target/webslm/packages/webslm/dist/index.js"),
      "@poucet/web": here("../target/wasm-pkg/poucet_web.js"),
    },
  },
  optimizeDeps: { exclude: ["webslm", "@poucet/web"] },
  worker: { format: "es" },
  build: { target: "es2022", outDir: "dist", assetsInlineLimit: 0 },
  server: { fs: { allow: [here(".."), here("../target")] } },
});
