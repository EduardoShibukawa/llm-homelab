# ARQ0b — Guardas de benchmark

Leia `ARQ-COMMON.md`. Recurso: GPU quieta para validar.

## Motivo
Em 2026-12-15 medimos ~1h30 na bateria sem perceber (verify 25–30 ms em vez de 15–16). Os scripts devem recusar condições inválidas, em vez de depender de alguém olhar.

## Alvo
1. `bench/decode_bench/run_decode.py`:
   - aborta com erro claro se `pmset -g batt` não contém `AC Power`;
   - grava no JSON: `power`, horário de início e fim, `git rev-parse HEAD`, hostname e se o lock estava com o processo.
2. Testes de tempo (`v9_bench`, `v11b_fused`, `v14_verify`, `v15_spec`, `idxg_long_mtp`):
   - um helper comum em Rust (ex.: `harness::bench_guard()`) que falha cedo fora de AC;
   - o mesmo helper registra `power` no JSON de bench.
   - `LLMH_ALLOW_BATTERY=1` libera só para depuração, e o JSON marca `"valid": false`.
3. Documentar no `TIDX-COMMON.md`.

## Posse
`bench/decode_bench/run_decode.py`; o helper novo em `engine/crates/gpu/src/harness.rs` (ou módulo próprio); só a chamada ao helper nos testes de tempo; `TIDX-COMMON.md`.

## Gates
G-build, G-pack. Demonstração: uma execução com `LLMH_ALLOW_BATTERY` ausente simulando bateria (função de detecção testável com entrada injetada) falha. Os números de tempo não mudam (G-perf leve: 1K N=3).

## Adendo do coordenador (2026-12-17, decisão do owner item 4)
- Clock registrado: copie `/tmp/idxl/gpufreq.py` (amostragem IOReport sem root) para `bench/tools/gpufreq.py` (posse sua). `run_decode.py` roda o amostrador durante a medição e grava no JSON `gpu_mhz_active_mean` (média ponderada pela fração ativa) e `gpu_active_frac`; sem o amostrador disponível, grava `null` e um aviso, sem abortar.
- O helper Rust grava `power` e, se a variável `LLMH_BENCH_GPU_MHZ` estiver definida pelo chamador, também a copia para o JSON (não amostre clock dentro do Rust).
- Base: commit `ad4bc83`. Sem commit; o coordenador integra. Não toque em `docs/benchmarks/ratchet.json`. Relatório em `docs/tasks/_worker_reports/ARQ0b.md`.
- G-pack completo é caro: rode só `v14_verify` e `v15_spec` (que passam a chamar o helper) mais `cargo test --workspace --release`, e a demonstração de falha fora de AC.
