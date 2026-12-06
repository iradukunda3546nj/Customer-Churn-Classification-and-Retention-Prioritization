import { defineConfig } from "vite";

// Static build for Cloudflare Pages: everything (model, data, code) ships as files in dist/.
export default defineConfig({
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
  },
  preview: { port: 4173, strictPort: true },
});
