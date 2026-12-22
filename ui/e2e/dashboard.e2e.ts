/**
 * dashboard.e2e.ts — e2e reais do dashboard (100% localhost).
 *
 * Cenário determinístico: engine offline de propósito (porta morta), log de
 * serve fixture e mock local de agentsview. Os testes verificam comportamento
 * de verdade: KPIs/controles refletem o estado, tabs renderizam grupos e
 * guidance, filtro/pausa do LogTail funcionam (inclusive com linha nova via
 * SSE durante a pausa) e o drill-down de Sessões abre o painel com transcript.
 *
 * Screenshots ficam em e2e/artifacts/ (gitignored).
 */
import { expect, test } from "@playwright/test";
import { appendFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const FIXTURE_LOG = join(process.cwd(), "e2e", "fixtures", "serve.log");
const FIXTURE_LOG_ORIGINAL = `spec_prof: steps=10 emitted=24 decode_tok_s=42.5 rollbacks=1 fallback_ar=0.8
ttft_prof: prefill_ms=310.5 prompt_tokens=1024
ttft_prof: prefix_cache=store prefix_tokens=512 slots=3 has_kv=true cache_mb=1024.0
aviso: swap usage rising
erro: gpu oom detected
`;

test.describe("dashboard llm-homelab", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await expect(page.locator(".topbar h1", { hasText: "llm-homelab" })).toBeVisible();
  });

  test("Overview: 4 KPIs, 'O que fazer agora' e controles refletem o estado do engine", async ({ page }) => {
    // 4 KPI cards presentes.
    const kpis = page.locator(".kpis-4 .kpi");
    await expect(kpis).toHaveCount(4);
    await expect(page.locator(".kpi-label", { hasText: "decode tok/s" })).toBeVisible();
    await expect(page.locator(".kpi-label", { hasText: "TTFT / prefill" })).toBeVisible();
    await expect(page.locator(".kpi-label", { hasText: "cache KV" })).toBeVisible();
    await expect(page.locator(".kpi-label", { hasText: "memória / pressão" })).toBeVisible();

    // KPI de decode vem do fixture de log (não está vazio).
    await expect(kpis.nth(0).locator(".kpi-value")).not.toHaveText("—");
    await expect(kpis.nth(0).locator(".kpi-value")).toContainText("42.5");

    // Guidance "O que fazer agora" reflete engine offline (porta morta de propósito).
    await expect(page.locator(".kpi-label", { hasText: "O que fazer agora" })).toBeVisible();
    await expect(page.locator(".guidance-title")).toHaveText("Suba o engine");

    // Controles refletem o estado: engine offline → start habilitado, stop/restart desabilitados.
    const start = page.getByRole("button", { name: "start", exact: true });
    const stop = page.getByRole("button", { name: "stop", exact: true });
    const restart = page.getByRole("button", { name: "restart", exact: true });
    await expect(start).toBeEnabled();
    await expect(stop).toBeDisabled();
    await expect(restart).toBeDisabled();
    await expect(page.locator(".status-pill")).toHaveText("offline");

    await page.screenshot({ path: "e2e/artifacts/01-overview.png", fullPage: true });
  });

  test("Tab Métricas: mostra grupos e texto 'O que fazer'", async ({ page }) => {
    await page.getByRole("button", { name: "Métricas" }).click();
    await expect(page.locator(".metrics-tab")).toBeVisible();
    await expect(page.locator("h2", { hasText: "Desempenho" })).toBeVisible();
    await expect(page.locator("h2", { hasText: "Cache & Memória" })).toBeVisible();
    await expect(page.locator("h2", { hasText: "GPU & Sistema" })).toBeVisible();
    // Cada métrica traz guidance "O que fazer:".
    await expect(page.locator(".metric-help-key", { hasText: "O que fazer:" }).first()).toBeVisible();
    expect(await page.locator(".metric-help-key", { hasText: "O que fazer:" }).count()).toBeGreaterThan(3);

    await page.screenshot({ path: "e2e/artifacts/02-metricas.png", fullPage: true });
  });

  test("Tab Sessões: lista do mock local e drill-down abre painel com transcript", async ({ page }) => {
    await page.getByRole("button", { name: "Sessões" }).click();
    // Fonte determinística: mock agentsview localhost (sem depender de serviço externo).
    const row = page.locator("tr.clickable-row", { hasText: "e2e-session" });
    await expect(row).toBeVisible();

    // Drill-down: clique na linha abre o drawer com métricas e transcript.
    await row.click();
    const drawer = page.locator(".drawer");
    await expect(drawer).toBeVisible();
    await expect(drawer.locator("h3", { hasText: "e2e-session" })).toBeVisible();
    await expect(drawer.locator(".session-metric", { hasText: "TTFT" })).toBeVisible();
    await expect(drawer.getByText("ping do e2e")).toBeVisible();
    await expect(drawer.getByText("pong do e2e")).toBeVisible();

    // Fechar o drawer volta para a lista.
    await drawer.getByRole("button", { name: "fechar" }).click();
    await expect(drawer).toBeHidden();

    await page.screenshot({ path: "e2e/artifacts/03-sessoes-drilldown.png", fullPage: true });
  });

  test("LogTail: filtro por texto funciona e pausar/retomar preserva linhas novas", async ({ page }) => {
    const logView = page.locator(".log-view").first();
    await expect(logView.locator(".log-line")).toHaveCount(5);

    // Filtro por texto: apenas a linha com "swap" permanece.
    const search = page.getByLabel("Filtrar logs por texto");
    await search.fill("swap");
    await expect(logView.locator(".log-line")).toHaveCount(1);
    await expect(logView.locator(".log-line").first()).toContainText("aviso: swap usage rising");
    await expect(page.locator(".log-count")).toHaveText("1 linhas");

    // Limpar o filtro restaura todas as linhas.
    await search.fill("");
    await expect(logView.locator(".log-line")).toHaveCount(5);

    // Pausar: linha nova chega via SSE mas fica bufferizada (contador de pendentes).
    await page.getByRole("button", { name: "pausar", exact: true }).click();
    await expect(page.locator(".log-status")).toContainText("pausado");
    const marker = `aviso: pause-marker-${Date.now()}`;
    appendFileSync(FIXTURE_LOG, `${marker}\n`);
    // Aguarda o SSE entregar a linha (poll de 400ms no backend) sem flush.
    await expect(page.locator(".log-status")).toContainText("1 novas", { timeout: 5_000 });
    await expect(logView.locator(".log-line", { hasText: "pause-marker" })).toHaveCount(0);

    // Retomar: a linha bufferizada aparece no view.
    await page.getByRole("button", { name: "retomar", exact: true }).click();
    await expect(logView.locator(".log-line", { hasText: "pause-marker" })).toHaveCount(1);
    await expect(logView.locator(".log-line")).toHaveCount(6);

    // Restaura o fixture para não afetar outras execuções.
    writeFileSync(FIXTURE_LOG, FIXTURE_LOG_ORIGINAL);

    await page.screenshot({ path: "e2e/artifacts/04-logtail.png", fullPage: true });
  });
});