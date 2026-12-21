import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /api to the Bun+Hono backend on 127.0.0.1:8012.
// Production: `bun run start` serves both the API and dist/ on :8012.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist" },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8012",
    },
  },
});
