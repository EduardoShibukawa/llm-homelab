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
