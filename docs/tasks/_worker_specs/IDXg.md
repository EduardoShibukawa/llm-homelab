# Worker IDXg — MTP em contexto longo (8K/32K)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`.

## Alvo
- Especulação MTP (depth 2, padrão) **ativa** em 8K e 32K (hoje desliga acima de 2048 porque o cache KV denso da cabeça MTP tem 2048 e cai no AR esparso).
- **decode 8K ≥ 95 tok/s** (hoje 47,5 AR). Reporte também 32K (hoje 49,9 AR) e confirme que 1K não regrediu (hoje 95,9).

## Fatos úteis (não prescritivos)
- AR fica ~45–50 tok/s em 1K/8K/32K; MTP depth 2 deu 1,9× em 1K. Logo o alvo de 8K exige MTP com aceitação parecida com a de 1K e verify barato em contexto longo.
- O pack já traz `mtp.layers.0.self_attn.indexer.*`. O verify do modelo principal com rows=r>1 precisa da atenção esparsa do indexer (sparse 2-pass rows=3 medido em ~55 µs a 8192 blocos).
- Exatidão da saída é garantida pelo verify; o desenho da atenção da cabeça MTP afeta só a taxa de aceite. Escolha o desenho (indexer na cabeça MTP como na referência, ou outro) pelo que você medir — documente taxa de aceite e tok/s de cada alternativa testada.
- Arquivos prováveis: `engine/crates/gpu/src/spec.rs`, `blk_qsa.rs`, `k_index.rs`, `k_attn.rs`, `metal_engine.rs`, `plan.rs`. Referência MTPLX read-only em `/tmp/mtplx-clean-v2`.

## Posse de arquivos
Seus: `spec.rs`, `mtp.rs`, `verify.rs`, `blk_qsa.rs`, `k_index.rs`, `k_attn.rs`, `metal_engine.rs`, `kernels/k_index.metal`, `kernels/` de atenção, testes novos `engine/crates/gpu/tests/idxg_*.rs`, `engine/crates/server/**`.
Da IDXh (não edite sem `ask`): `plan.rs`, `k_fused.rs`, kernels de fusão. Se precisar de um gancho em `plan.rs`, peça por `ask` descrevendo a mudança mínima.

## Gate próprio (além do comum)
- Teste novo (ignored, release, lockf) que roda prompt de ≥ 8K tokens com MTP depth 2 e confere a saída greedy contra depth 0 pela regra E1(b)/E9 do comum (≥ 64 tokens), e reporta taxa de aceite.
- Medição de decode pelo protocolo comum em 1K/8K/32K, com MTP confirmado ativo (log/contador de aceites) em 8K/32K.
- Memória: reporte `phys_footprint`/pico do servidor em 32K antes/depois (hoje ~1,84 GiB MoE).
