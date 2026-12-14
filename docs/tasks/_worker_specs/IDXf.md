# Worker IDXf — T-IDX parte 5: fusão de kernels, MTP depth 2/3 e performance

Leia primeiro `docs/tasks/_worker_specs/COMMON.md` e `docs/specs/SPEC-003-context-long-and-perf.md`.

## Contexto

Após IDXe, o engine tem 32K de contexto com indexer. Decode 32K = 58,2 tok/s. MTPLX = ~97,9 tok/s. Meta stretch = 130 tok/s. Gap = ~1,7x.

## Escopo

1. **Fusão de kernels:** fundir mais dispatches no plano (split_qk+prepare+pool já fundido). Meta: reduzir dispatches por token de 946 para < 500.
2. **MTP depth 2/3:** ativar speculative decoding com MTP depth 2 ou 3. Medir ganho de tok/s.
3. **Otimizar k_index_score e k_attn_sparse:** reduzir custo do indexer sobre 8192 blocos.
4. **Medir:** decode tok/s em 1K, 8K, 32K. Meta: >= 100 tok/s em 1K/8K.
5. **Não faça:** editar ratchet.json sem decisão; rodar GPU sem lockf.

## Gate

- cargo test --workspace verde.
- ratchet.py check OK.
- idxb_sparse verde (rel_l2 <= 3,633e-3).
- idxc_plan verde (bit-exato).
- Medição decode: tok/s em 1K, 8K, 32K medido e documentado.
- Sem NaN, texto coerente.

## Artefatos

- Relatório `docs/tasks/_worker_reports/IDXf.md`.
- Benchmark em docs/benchmarks/.
EOF