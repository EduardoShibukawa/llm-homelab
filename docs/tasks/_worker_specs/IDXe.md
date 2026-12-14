# Worker IDXe — T-IDX parte 4: otimização de memória do MoE e contexto 32K

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` e `docs/specs/SPEC-003-context-long-and-perf.md`.

## Contexto

Após IDXc-fix, o engine tem 8K de contexto com indexer ligado. Decode 8K = 38,6 tok/s. MTPLX = ~97,9 tok/s. Meta stretch = 130 tok/s.

O bloqueio para 32K é a memória do MoE (256 experts, top-8). O phys_footprint_peak precisa ficar < 2,5 GiB com 8K antes de subir para 32K.

## Escopo

1. **Otimizar memória do MoE:** expert caching, evicção de experts não usados, reduzir footprint. Meta: phys_footprint_peak < 2,5 GiB com 8K.
2. **Subir contexto para 32K:** LONG_CONTEXT = 32768, MAX_KV_CAP = 32768. Validar k_attn_sparse com 32K (top_k=512, ratio=4 → 8192 blocos).
3. **Medir:** prefill 32K e decode tok/s. Texto coerente, sem NaN.
4. **Não faça:** editar ratchet.json sem decisão; rodar GPU sem lockf.

## Gate

- cargo test --workspace verde.
- ratchet.py check OK.
- idxb_sparse verde (rel_l2 <= 3,633e-3).
- idxc_plan verde (bit-exato).
- Medição 32K: prefill sem NaN, decode tok/s medido.
- phys_footprint_peak < 2,5 GiB com 8K.

## Artefatos

- Relatório `docs/tasks/_worker_reports/IDXe.md` (o que mediu, o que não mediu, riscos).
- Benchmark 32K em docs/benchmarks/.
EOF