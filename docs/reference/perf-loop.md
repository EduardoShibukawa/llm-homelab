# Perf Loop — medir, entender, mudar (choro)

Loop obrigatório para qualquer mudança de desempenho/concorrência. Sem delta de métrica, não promove.

## Loop
1. **Instrumentar** — expor a métrica que responde a pergunta (log/`/metrics`/UI). Se não dá pra medir, primeiro passo é M2/observabilidade.
2. **Analisar** — reproduzir (de preferência com carga real) e localizar o gargalo (prefill? decode/accept? fila? cache? swap/pressure? onda 0-tok?).
3. **Hipóteses (nossas)** — o que no nosso código explica (com `file:line`).
4. **Hipóteses (referências + científicas)** — como SGLang/vLLM/llama.cpp/mlx-lm resolveram e o que dizem **papers/artigos científicos** de inference serving. Para cada paper/ideia: extrair a *alegação*, a *condição* (hardware/carga/modelo) e *como testar aqui*; anotar trade-off. Não adotar por fama — só se o mecanismo bate no gargalo medido.
5. **Priorizar** — impacto no gargalo medido × risco × esforço. Registrar o porquê.
6. **Spec + task** — fatia pequena, critério de aceite, gates (0 warnings).
7. **Executar** — worker, sem mascarar (`#[allow]`/`--skip`).
8. **Verificar e explicar** — rodar o MESMO workload (baseline vs depois), registrar delta e **teoria** (por que melhorou/piorou). Decidir: manter / ajustar / reverter. Voltar ao 1.

## Registro de experimento (colar no PR/spec/bench)
- Hipótese:
- Workload (comando, concorrência, prompt sizes, AC/lockf):
- Baseline (métrica + números):
- Mudança (commit/flag):
- Resultado (números):
- Delta (%/ms/tok/s):
- Teoria (por que):
- Decisão: manter | ajustar | reverter
- Riscos/efeitos colaterais:

## Métricas mínimas (caso batch/real)
`decode_tok_s`, `accept_rate`, `rollbacks`, `prefill_ms` (e tok/s), `queue_wait_ms`/`queue_depth`, `active/free_slots`, `cache_hit` ram/disk, `disk_spill_count`, `cache_mb/%`, `ms_since_last_token`, `wave_wall_ms` com `batch_toks==0`, `swap_used/pressure`, `rss_mb`, `gpu_oom_errors`.

## Regras inegociáveis
- **Documentar sempre**: cada change de perf registra DECISÃO + PORQUÊ + RESULTADO (números/delta) + teoria. Sem isso, regressão vira invisível.
- **Toggle primeiro**: mudança incerta entra atrás de flag (`LLMH_*`/toggle), default preservando o comportamento atual; mede A/B. Depois de validada, **remover o toggle** se não houver motivo pra manter.
- **Nunca aceitar regressão**: se piorou, não promover. Iterar/otimizar até atingir o nível alvo (como nos loops anteriores). Regressão só com decisão explícita do owner.
- **Regra de ouro**: benchmark de GPU só com dono único (`lockf`), fila drenada, AC — mede, não compete. Carga real multi-agente é o gate definitivo.
