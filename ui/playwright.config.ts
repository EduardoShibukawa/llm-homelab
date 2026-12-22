import { defineConfig } from "@playwright/test";

/**
 * playwright.config.ts — e2e do dashboard (ui/) 100% localhost.
 *
 * O webServer sobe o backend Bun+Hono (server/index.ts) na porta de teste com:
 *   - LLMH_SERVE_LOG apontando para um fixture determinístico (LogTail/métricas);
 *   - LLMH_ENGINE_URL em porta morta (engine offline de propósito — os controles
 *     devem refletir esse estado, sem tocar no serve real :8011);
 *   - LLMH_AGENTSVIEW_URL no mock local (global-setup.ts), sem rede externa.
 *
 * O build (vite) roda antes via script `bun run e2e` — o backend serve ui/dist.
 */
const PORT = 8123;

export default defineConfig({
  testDir: "./e2e",
  testMatch: "**/*.e2e.ts",
  globalSetup: "./e2e/global-setup.ts",
  outputDir: "./test-results",
  timeout: 30_000,
  fullyParallel: false,
  workers: 1,
  retries: 0,
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    screenshot: "off",
    trace: "retain-on-failure",
    video: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { browserName: "chromium", viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: {
    command: "bun run server/index.ts",
    url: `http://127.0.0.1:${PORT}`,
    reuseExistingServer: false,
    timeout: 30_000,
    env: {
      PORT: String(PORT),
      LLMH_SERVE_LOG: "e2e/fixtures/serve.log",
      LLMH_ENGINE_URL: "http://127.0.0.1:9",
      LLMH_AGENTSVIEW_URL: `http://127.0.0.1:8790`,
      LLMH_BENCH_DIR: "e2e/fixtures/bench-empty",
    },
  },
});