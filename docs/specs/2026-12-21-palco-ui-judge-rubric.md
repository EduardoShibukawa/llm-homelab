# Rubrica de Judge — Palco UI (por milestone)

O judge NÃO só tira print. Ele **testa** a UI contra a spec.

## Dois eixos (avaliar separado)
1. **UX/Produto (experiência):** é limpo, guiado, sem ruído, hierarquia clara, dá pra usar em 5s; "o que fazer agora" é óbvio. (se está "bosta", falha aqui)
2. **Visão/spec (conteúdo):** tem o que prometemos? educativo (o que é/quando preocupar/o que fazer), estados reais, realtime, fonte própria, replay/artefatos etc., por milestone.

## Evidência obrigatória (toda fatia)
1. Ler a spec da fatia (`docs/specs/2026-12-21-palco-ui-v3-spec.md`) e listar critérios.
2. Rodar `cd ui && bun test && bunx tsc --noEmit && bun run build`.
3. Subir UI (`bun run server/index.ts`) e **exercitar** (não só olhar): clicar abas, filtrar logs, pausar/retomar, abrir sessão, acionar start/stop (confirmar estado), redimensionar mobile.
4. Screenshots desktop (1280x800) + mobile (390x844) **após interação** (ex.: filtro aplicado, drawer aberto, estado rodando/offline).
5. Apontar `file:line` para cada problema.

## Ferramenta (agent-friendly)
Preferir **Playwright** (`ui/e2e/`) para verificação reproduzível: sobe a UI, clica, filtra, abre drawer, asserta texto/estado e tira screenshots. O judge usa Playwright quando existir; até lá, exercita manualmente + screenshots com evidência.

## Nota (0–2 cada). PASS >= 8/10 e NENHUM 0 em A/B/C.
- **A. Estado/controle (obrigatório):** Start desabilitado se rodando; Stop/Restart coerentes; loading/erro visíveis; ações impossíveis bloqueadas.
- **B. Hierarquia/clareza:** em 5s dá pra entender o estado do engine e o próximo passo; sem ruído.
- **C. Educativo:** cada métrica-chave tem “o que é / quando preocupar / o que fazer” em linguagem simples.
- **D. Realtime/dados:** logs SSE ao vivo com estado (conectado/reconectando/pausado), filtro e pausa funcionam; dados mostram idade/frescor.
- **E. Layout/responsivo:** desktop+mobile sem overflow/quebra; alvos clicáveis.

## Critérios por milestone
### V3.0 Overview
- 4 KPIs só (tok/s, TTFT/prefill, cache KV, memória/pressão) com texto educativo.
- Controles refletem `/health` real; Start desabilitado quando rodando.
- LogTail SSE realtime (onopen/onerror, pausa, autoscroll, filtro texto/nível) visível no Overview.
- Sem aba "AgentsView".

### V3.1 Métricas
- Grupos Desempenho/Cache & Memória/GPU & Sistema/Erros.
- Cada card: valor + “o que é/quando preocupar/o que fazer” + estado ok/warn/bad.
- Config ativa read-only (LLMH_*) com selo otimizado/padrão/ajustar. Sem aplicar/restart.

### V3.2 Sessões
- Lista vem do nosso backend (`/metrics/sessions`/`/api/sessions`), **não depende de agentsview**.
- Drill-down: métricas da sessão + transcript (ChatTranscript compartilhado) + artefatos; estados vazios claros.

### V3.3 Benchmarks
- Runner unificado (greenfield/coding/quality/real-batch) com presets.
- Botão desabilitado quando GPU ocupada/fila não drenada (mostra motivo). Fail-closed.
- Progresso ao vivo + replay via ChatTranscript; comparador Visual integrado (entrada vs saída).

### V3.4 Insights
- Regras determinísticas primeiro + explicação pelo modelo local (`:8011`), prompt bounded, fila drenada.
- Rótulo “sugestão (pode errar)”; nunca auto-aplicar.

## Veredito
- PASS/FAIL + nota por item + lista de correções ordenada por impacto + "o que falta vs visão".
