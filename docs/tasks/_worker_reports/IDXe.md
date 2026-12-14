# IDXe — T-IDX parte 4: otimização de memória do MoE e contexto 32K

Modelo worker: opencode-go/deepseek-v4-pro

## Resumo

Subi o contexto longo de 8K para **32K** (`LONG_CONTEXT = MAX_KV_CAP = 32768`), validei o
indexer/atenção esparsa com 8192 blocos e medi prefill/decode em 32K. O `phys_footprint_peak`
ficou em **1887 MB (1,84 GiB)** — abaixo do teto de 2,5 GiB — então a "otimização de memória
do MoE" do escopo não exigiu mudança nova: os pesos dos experts já são no-copy (mmap) e o decode
só toca os top-8 experts por token (`gather_qmv`), sem materializar experts inteiros.

## Arquivos alterados

- `engine/crates/gpu/src/metal_engine.rs` — `LONG_CONTEXT` 8192 → **32768**.
- `engine/crates/gpu/src/k_attn.rs` — `MAX_KV_CAP` 8192 → **32768**; assert de teste ajustado
  (`MAX_KV_CAP / SDPA_2PASS_BLOCKS` = 128).
- `engine/crates/gpu/tests/idxc_plan.rs` — caso de patch em `pos0 = 32767` (8192 blocos, 256
  grupos de score) adicionado à verificação de grid/posição.
- `engine/crates/server/src/engine_thread.rs` — teste `context_cap` atualizado para o novo teto
  (`effective_limit` preso a `LONG_CONTEXT` quando o pedido passa de 32K).
- `docs/benchmarks/2026-12-14-idxe-context-32k.md` (novo) — benchmark 32K.

## Estado pré-existente (não criado por mim)

O working tree já continha mudanças não commitadas da trilha T-IDX (atenção esparsa 2-pass
`k_attn_sparse_2pass_{1,2}`, kernels SIMD/radix do indexer e a fusão `k_index_prep_pool`), que são
o que viabiliza 32K. Não as reescrevi; apenas construí em cima. Meu diff é só o acima.

## Gate (saídas)

```
cd engine && cargo test --workspace        → 79 suítes ok, 0 falhas (debug e --release)
python3 docs/tasks/_runner/ratchet.py check → RATCHET OK
lockf ... cargo test --release -p gpu --test idxb_sparse -- --nocapture
    96 passos, cap 256: esparsa×densa rel_l2=3.632e-3 (piso 3,633e-3) — ok
lockf ... cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1
    PlanConcurrent(unfused) vs LegacySerial: rel_l2=0.000e0, bit_diffs=0 (bit-exato)
    PlanConcurrent(fused)    vs LegacySerial: rel_l2=1.626e-6, top1 igual
    dispatches_1pass=946, index_prep_pool=10, pos0=8191 perfil 14,11 ms — ok
```

## Medições (servidor `serve`, Metal, indexer, AC, `/usr/bin/footprint`)

| caso | tokens | TTFT | prefill tok/s | decode tok/s |
|---|---:|---:|---:|---:|
| prefill 8K | 8.080 | 111,08 s | ~72,7 | 51,25 |
| prefill 32K | 32.253 | 544,84 s | ~59,2 | **42,97** |

- **Pico `phys_footprint` em 8K/32K: 1887 MB (1,84 GiB)**, sem NaN, texto coerente.
- Decode 32K (8192 blocos) cai para 42,97 tok/s vs 51,25 em 8K (2048 blocos): custo do
  `k_index_score`/`k_index_topk_parallel` sobre 8192 blocos.

## O que não foi medido / riscos

- **Não medi 32K pelo caminho em lote V12** (`prefill_batched`), que não usa o indexer e faria
  atenção densa O(T²) — inviável em 32K. O caminho de produção com indexer é o DecodePlan
  token-a-token, e foi esse que medi.
- **Ratchet:** não editei `ratchet.json` (proibido sem decisão do owner). As métricas novas
  (decode 32K tok/s, footprint 8K/32K) ficam só neste relatório/benchmark.
- **Cache/evicção de experts:** não implementado porque desnecessário — o design no-copy + top-8
  já deixa o footprint em 1,84 GiB. Se o owner quiser o ratchet cobrindo `phys_footprint` do
  indexer em 32K, é uma decisão separada.
