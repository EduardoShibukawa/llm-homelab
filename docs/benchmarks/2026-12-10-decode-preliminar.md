---
id: BENCH-2026-12-10-DECODE-PRELIM
title: "decode_bench — preliminar 2026-12-10"
type: benchmark
status: approved
layer: "8. Benchmarks & Empirical Performance"
updated: 2026-12-10
---

# decode_bench — preliminar 2026-12-10

Fonte: `decode_bench_20261210T045143Z_preliminar-v2-servidor-quente.json`.

**Ressalva:** o MTPLX não foi reiniciado antes desta rodada e o decode_bench usa
o mesmo prompt entre runs; o TTFT de decode (~0,01 s) é cache de prefixo e não
serve de referência. O prefill usa nonce por run e mede prefill real. A
referência do item 16 exige servidor recém-iniciado (ver `CHECKLIST.md`).

| Variante | decode 1K (tok/s) | TTFT 1K (s) | TTFT 8K (s) | TTFT 32K (s) |
|---|---:|---:|---:|---:|
| thinking off | 92,34 | 0,895 | 6,98 | 35,35 |
| reasoning_effort=low | 100,59 | 0,935 | 7,12 | 41,46 |

- Mediana de 5 runs após 1 descarte; `temperature 0`; 256 tokens no decode.
- Tokens reais dos prompts: 1.053 / 8.107 / 32.280.
- `/health`: contexto 65.536, depth 2, thermal nominal, AC power, nenhum outro
  servidor na porta.
- Números de decode ficam na faixa do "110 tok/s" do plano; ainda não substituem
  a referência.
