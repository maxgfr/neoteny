import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// The page is static: `base: "./"` lets it run from any path (its own domain on GitHub Pages, a
// static Hugging Face Space). webslm is the npm package (exact version in package.json and the lockfile);
// the poucet-web module is built from source into target/ by scripts/build_wasm.sh and is not
// committed here.
export default defineConfig({
  base: "./",
  resolve: {
    alias: {
      "@poucet/web": here("../target/wasm-pkg/poucet_web.js"),
    },
  },
  optimizeDeps: { exclude: ["webslm", "@poucet/web"] },
  worker: { format: "es" },
  build: { target: "es2022", outDir: "dist", assetsInlineLimit: 0 },
  server: { fs: { allow: [here(".."), here("../target")] } },
});
