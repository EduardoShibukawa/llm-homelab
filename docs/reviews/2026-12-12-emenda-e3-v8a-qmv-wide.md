---
id: EMENDA-E3
title: "Emenda E3 — critério de desempenho q4 da V8a (qmv_wide) transferido para V11a/V11b"
date: 2026-12-12
status: aprovada pelo coordenador (dentro da diretriz do owner: medir, nunca piorar, comparar contra o MLX no mesmo protocolo)
---

# Emenda E3 — V8a qmv_wide

## Evidência
Relatório `docs/tasks/_worker_reports/V8a.md`, rodadas 1 e 2, mais as medições do coordenador:
- **T0 atingido:** 30/30 casos reais com mismatch 0 e sintéticos com mismatch 0; workspace verde.
- **lm_head q8:** razão M3/M1 = **0,960** (≥ 0,9 OK).
- **Cadeia q4 8192×2048** (31 matrizes distintas, dependentes): razão **0,663** (205 vs 309 GB/s).
- **MLX 0.32.2 no mesmo protocolo:** cadeia 0,897; independentes 0,933. A medida inicial de 0,969 do coordenador estava inflada por cache (matriz única).
- O kernel literal do MLX no nosso harness dá 0,66–0,77. A diferença vem do `Recorder` serial (o MLX sobrepõe dispatches) e das ativações em f32. Os dois pontos são escopo da **V11a** (sincronização/encode, encoder concorrente) e da **V11b** (fusões; ativações bf16 nos consumidores).

## Decisão
1. **Gate da V8a:** T0 + determinismo + lm_head q8 M3/M1 ≥ 0,9 + **cadeia q4 M3/M1 ≥ 0,6**. Constante `MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A` em `engine/crates/gpu/tests/v8a_qmv_wide.rs`.
2. **Ratchet:** `V8a.qmv_wide_m3_q4_gbps` (205,1) e `V8a.qmv_wide_m3_gbps` entram com o valor medido, e nunca podem piorar.
3. **Transferência:** a meta **q4 M3/M1 ≥ 0,9** (referência MLX 0,897 no protocolo de cadeia) passa a ser critério de aceite da **V11a/V11b**, medida com o mesmo harness da V8a.
