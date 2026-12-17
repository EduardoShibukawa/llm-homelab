# Worker IDXv — fatia de verificação (fecha os itens abertos do ratchet e das decisões de 2026-12-17)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md` (inclui as guardas da ARQ0b), `docs/tasks/_runner/DECISIONS.md` (seção "2026-12-17 — Lote de decisões do owner"), `docs/reference/rust-perf-conventions.md` e os relatórios `docs/tasks/_worker_reports/IDXm2.md`, `IDXp.md`, `IDXq.md`, `ARQ0b.md`. Base: commit `08b9ffe`.

## Regras de medição (decisão do owner, item 4)
- Métrica de tempo dependente de clock só bloqueia em A/B na mesma janela: N ≥ 5 por braço, alternado, com controle A/A ≤ 1%. Grave `pmset` e clock (`python3 bench/tools/gpufreq.py <csv> 250`) em toda janela e exporte `LLMH_BENCH_GPU_MHZ` com a média ativa da janela.
- A máquina precisa estar em AC (`bench_guard` aborta em bateria). Se estiver em bateria, espere (cheque `pmset -g batt` a cada 5 min) e não use `LLMH_ALLOW_BATTERY`.
- Janela estrangulada (< 1,2 GHz): não regrave `bench_V*.json`/`compare_V*.json`; guarde em `/tmp/idxv/gate_artifacts` e declare.

## Itens (faça na ordem; cada um com evidência no relatório)
1. **V9 `startup_s`** (ratchet falha hoje, best 0,0514 s): mediana N ≥ 7 processos frios com o protocolo do V9. Só regrave `bench_V9.json` se a mediana for ≤ 0,081 s (item 3); senão relate os N valores e a causa provável (perfil de `MetalEngine::open`).
2. **`V15.spec.tokens_per_step_thinking`** (best 2,198; correctness, eps 0): reproduza o valor atual em HEAD e faça bisseção entre o commit do best (ache-o pelo histórico de `bench_V15.json`) e HEAD para achar o commit que mudou. Relate se é mudança numérica aceita (E1(b)) ou regressão; não mude código de produção para "consertar" sem `ask`.
3. **1K 4 ULP** (item 5): remeça `idxg_long_mtp` com `LLMH_IDXG_PROMPT=decode_1k` em HEAD e registre margem/ULP da primeira divergência.
4. **`idxb_sparse`** (item 5): aperte `engine/crates/gpu/tests/idxb_sparse.rs:138` de `l2 < 1e-2` para `l2 <= 4e-3` depois de medir o valor real (relate o valor medido; se passar de 4e-3, pare e `ask`).
5. **`k_index` timing** (item 6): mova os dois asserts de custo de `engine/crates/gpu/src/k_index.rs` (~linhas 1212–1219, `score_bf16_us`/`sparse2_opt_us`) para um teste `#[ignore = "GPU timing; lockf, AC"]` separado; os asserts de paridade ficam onde estão.
6. **V14 critério (d)** (item 4): troque o limite absoluto por razão pareada novo/base no mesmo processo (verify(3)/decode(1) medido alternado, N ≥ 5); mantenha o limite atual ≤ 1,35× como teto da razão e registre a razão no JSON.
7. **Memória por chunk** (item 1): pico de memória do prefill 8K/32K com chunk 1024/2048/4096 pelo protocolo da V16a (`docs/tasks/_worker_specs/V16a.md`). Só medição; sirva de base para a IDXr.
8. **`LLMH_IDXP_PREFILL_PIPE`**: A/B na mesma janela (N ≥ 5, alternado, A/A) do TTFT 8K e 32K no servidor, PIPE=1 × PIPE=0, com clock gravado. Se PIPE ganhar ≥ 2% em 8K e 32K sem perder em nenhum, troque o default em `idxp_prefill_pipe_default()` (`metal_engine.rs`) para ligado com `LLMH_IDXP_PREFILL_PIPE=0` desligando; senão deixe desligado. Rode os gates de paridade em ambos os defaults.

## Paridade
`idxk_spec_identity` padrão `f3fdf74321a79fb7`, legado (`LLMH_IDXM_LEGACY_QSA=1`) `56e71f8c2d52a7a1`; `idxj_verify_identity` `f33bb1fa13d4e76b`. Nenhum hash pode mudar nesta fatia.

## Posse de arquivos
Você é o único worker de GPU. Seus: `tests/idxb_sparse.rs`, `src/k_index.rs` (só os testes), `tests/v14_verify.rs`, `tests/v9_bench.rs`, `tests/v15_spec.rs` (só instrumentação), `idxp_prefill_pipe_default()` em `metal_engine.rs`, testes novos `tests/idxv_*`, artefatos `docs/tasks/TASK-003-artifacts/bench_V9.json`/`bench_V14.json`/`compare_V14.json`/`bench_V15.json` (só em janela ≥ 1,2 GHz). Não toque em `docs/benchmarks/ratchet.json`, `docs/reference/`, `AGENTS.md`, nem em kernels.

## Gate próprio
- Gates do TIDX-COMMON sob `lockf`, hashes acima, `python3 docs/tasks/_runner/ratchet.py check` (relate o que ainda falha e por quê).
- Relatório `docs/tasks/_worker_reports/IDXv.md`, doc `docs/benchmarks/2026-12-17-idxv-verificacao.md`, métricas `ratchet_pending/IDXv.json`. Dados brutos em `/tmp/idxv/`. Porta 8122.
- Sem commit, push ou deploy; o coordenador integra. `sudo`/powermetrics não funcionam no ambiente do agente.
