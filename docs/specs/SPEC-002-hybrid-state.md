---
id: SPEC-002
title: "SPEC-002: Estado e Topologia do Qwen4-35B-A3B"
type: spec
status: approved
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# SPEC-002: Estado e Topologia do Qwen4-35B-A3B

## Contexto

O Qwen4-35B-A3B é um modelo **híbrido** com 4 componentes:

1. **GatedDeltaNet (GDN)**: linear attention com estado recorrente (30 camadas)
2. **QSA (Qwen Sparse Attention)**: sparse attention com indexer (10 camadas, índices 3, 7, ..., 39)
3. **PLE (Per-Layer Embeddings)**: módulo **dentro** da camada GDN 1 (camada 2, one-indexed), antes do HC
4. **HC (Hyper-Connections)**: 4 fluxos residuais (resíduo = 4 × hidden = 8192)

## Topologia

- 40 camadas, padrão `LLLF` × 10 (30 GDN + 10 QSA)
- hidden = 2048, 16 cabeças de atenção, 2 cabeças KV, head_dim = 256
- 256 experts, top-8 ativos, intermediate = 512, expert compartilhado = 512
- hc_count = 4, hc_lowrank = 256
- indexer_budget = 2048, compress_ratio = 4, indexer_head_dim = 128, 1 cabeça KV no indexer
- mtp_num_hidden_layers = 1, mtp_depth_max = 3 (profundidade d, padrão do backend 3, máximo 3 (`--depth`); o serviço de referência usa 2, ASR-001)
- mRoPE intercalado (mrope_section [11, 11, 10], partial_rotary_factor 0.25)
- max_position_embeddings = 1.048.576 (config do pack, rope_type: default)

## Camadas

| Tipo | Quantidade | Índices (0-based) | Estado |
|---|---|---|---|
| GDN (linear attention) | 30 | todos exceto 3,7,...,39 | 2 slots (4 na camada da PLE) |
| QSA (sparse attention) | 10 | 3, 7, 11, ..., 39 | KV cache + cache do indexer (raw_keys + pooled) |
| PLE (dentro da GDN 1) | 1 | camada 1 (0-based) | conv dilatada + histórico de n-gramas |

Nota: a PLE é um módulo dentro da camada GDN 1, não uma camada separada. A tabela não soma 41.

## Cache da camada GDN (2 slots; 4 na camada da PLE)

A camada GDN com PLE (índice 1) tem 4 slots; as outras 29 têm 2:

| Slot | Conteúdo | Forma | Descrição |
|---|---|---|---|
| 0 | GDN conv | (B, 3, 8192) | Estado conv1d (kernel 4, C_conv = 8192) |
| 1 | GDN recorrente | (B, 32, 128, 128) fp32 | Estado recorrente (2 MiB/camada; ~63 MB nas 30 camadas) |
| 2 | PLE conv | (B, 9, 8192) | Conv dilatada (dilation = ngram_size = 3, 9 posições) |
| 3 | Histórico de n-gramas | (B, 2) int | IDs de contexto dos n-gramas (histórico de tokens) |

A camada PLE (dentro da GDN 1) roda antes do HC.

## KV Cache (QSA layers)

- Paginado (blocos de N tokens)
- Quantizável (int8, q4_0 com Hadamard rotation)
- Prefix cache: reuso de blocos compartilhados
- **Cache do indexer** (QSACache, 3 partes):
  1. KV (quantizável)
  2. `raw_keys` em comprimento total (1 × 128 por token, **não comprimido**, buffer posicional indexado por `kv.offset`)
  3. `pooled` (comprimido 4×, blocos de 4 tokens)
- Seleção: top `budget/ratio` blocos completos + cauda incompleta
- **Invariante posicional**: buffers indexados por `kv.offset`. `trim` só ajusta `pooled_len = min(pooled_len, offset // ratio)`. A cauda incompleta não é agrupada. Restore recalcula `pooled_len` a partir do KV restaurado.
- **Falhas históricas (casos de teste obrigatórios)**:
  1. Append-only saiu de sincronia com o KV (crash de 2026-08-27)
  2. Restore de sub-prefixo herdava `pooled` do doador

## Estado GDN (Linear Attention)

- 30 camadas
- Estado recorrente: 32 cabeças v × 128 × 128 em fp32 ≈ **2 MiB por camada** (≈ 63 MB nas 30 camadas)
- Estado conv1d: kernel 4 por camada
- Snapshot/restore por sequência (2 slots; 4 na camada da PLE)
- Rollback no MTP: ~126 MB (snapshot + restore) ≈ 0.3 ms a 400 GB/s

## Estado PLE (camada 2, dentro da GDN 1)

- `ple_conv_kernel_size` = 4, `conv_dilation` = `ngram_size` = 3
- Estado conv: 9 posições ( (4-1) × 3 )
- Histórico de n-gramas: ids de contexto (slot 3)
- `ngram_size` = 3, `heads_per_ngram` = 8, `split_ngram_parts` = 128
- Hash por multiplicadores (`_build_layer_multipliers`)
- Snapshot/restore/rollback do histórico de n-gramas (senão o lookup usa tokens rejeitados)

## Cabeça MTP

- `mtp_num_hidden_layers` = 1, `mtp_depth_max` = 3 (profundidade d, padrão do backend 3, máximo 3 (`--depth`); o serviço de referência usa 2, ASR-001)
- Topologia: DecoderLayer completa (QSA + MoE + HC) com `QSACache` próprio
- Pesos: q4/g32
- Cache próprio: KV + raw_keys + pooled (mesmo que QSA)
- Rollback: snapshot/restore do cache QSA da cabeça MTP

## PLE + N-gram Table

- Embeddings por camada — **apenas na camada 2** (one-indexed)
- Tabela de n-gramas: base de **10M** entradas (pack), sidecar de **12.8 GB** (q4/g32)
- Lida do SSD sob demanda (mmap ou pread)
- I/O do sidecar: parâmetro de desempenho (`MTPLX_NGRAM_HOT_MB`, `MTPLX_NGRAM_PREFETCH`)
- Páginas tocadas: medido à parte (ASR-001)

## Formato e quantização

| Tensor | Quantização |
|---|---|
| Routed experts | q4/g64 |
| Expert compartilhado | q8/g64 |
| Roteador (mlp.gate) | q8/g64 |
| Projeções q/k/v/o | q8/g64 |
| index_qk_proj | q8/g64 |
| out_proj (GDN) | q8/g64 |
| embed_tokens | q8/g64 |
| lm_head | q8/g64 |
| MTP | q4/g32 |
| n-gram table | q4/g32 |

## HC (Hyper-Connections)

- 4 fluxos residuais (resíduo = 4 × hidden = 8192)
- `hc_lowrank` = 256
- Afeta toda a cadeia de kernels
- Memória de ativações: 4× hidden por camada
- Fórmula e tensores: ver função de referência em `qwen4_exp.py` (HC block) e inventário de ops (TASK-000 item 19)

## MoE

- 256 experts, top-8 ativos
- `norm_topk_prob=True`
- Expert compartilhado com gate próprio
- Roteador q8/g64

## RoPE

- mRoPE intercalado: mrope_section [11, 11, 10], partial_rotary_factor 0.25, θ = 1e7
- Em texto puro: equivale a RoPE simples
- Indexer tem RoPE próprio
- Visão (`model-vision.safetensors`, 0.9 GB): encoding **implementado separadamente** (S10a/S10b) — Accelerate `cblas_sgemm` (encode `1280×800`: `51–65s → ~4.6s`) + `prefill_vision` em lote (`21,025 → 1,350 ms`, `15.6×`); S10c (Metal `VisionEncoder::encode`) adiado como baixo ROI

## Memória

- KV: ~20 KB/token (QSA) + 2.5 KB (raw_keys) + 0.6 KB (pooled) + cabeça MTP ≈ **25.5 KB/token**
- Em 262K: ~6.6 GB
- Em 1M: ~25,5 GiB (requer KV q4)
- Pesos: ~21 GB
- MTP: ~0.6 GB
- Sidecar n-gram: 12.8 GB (acesso preguiçoso)

## Snapshot de Estado (Prefix Cache + MTP)

Para prefix cache e MTP speculative decoding, é necessário:
1. **Capturar** estado GDN (2 slots; 4 na camada da PLE: conv, recorrente, PLE conv, histórico de n-gramas) + cache do indexer (KV + raw_keys + pooled) + cache QSA da cabeça MTP
2. **Restaurar** ao rejeitar tokens (MTP) ou reusar prefixo (recalcular pooled_len a partir do KV)
3. **Rollback** do estado GDN + PLE + cache do indexer + cache QSA da cabeça MTP ao truncar tokens

## Kernels adicionais

- GDN: conv1d causal, gated norm, scan do delta rule
- QSA: projeção do indexer, RMSNorm q/k, RoPE próprio, scoring, top-k de blocos, gather do KV
- PLE: lookup de n-gramas (hash por multiplicadores), conv dilatada, embeddings por camada
- HC: 4 fluxos residuais
- MoE: gather_qmm, fused

## Referência: MTPLX

- `mtplx/models/qwen4_exp.py` (7.647 linhas) — implementação de referência
- `mtplx/gdn_capture.py` (3.276 linhas) — GDN state-capture verify
- `mtplx/kernels/qwen4_m4_geometry.py` — geometria do modelo
- 184 usos de `metal_kernel` no MTPLX
- Pack: `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`

## Critérios de aceite

Verificados em `main` (2026-12-21). Evidência: `docs/architecture/llm-homelab-engine-guide.md` (otimizações verificadas, §2 e §5.6) e `CONTRIBUTING.md` (gates obrigatórios, §2.1).

- [x] Estado GDN capturado e restaurado corretamente (2 slots; 4 na camada da PLE: conv, recorrente, PLE conv, histórico de n-gramas) — `metal_engine` snapshot/restore + R1 resident prefix restore; gates `v11b_fused`, `v14_verify`
- [x] Estado PLE (conv dilatada + histórico de n-gramas) capturado e restaurado corretamente — incluído no snapshot/restore do prefix cache (`PREFIX_CACHE=exact`)
- [x] Cache do indexer (KV + raw_keys + pooled) capturado e restaurado corretamente — gates `idxg_long_mtp`, `idxc_plan`
- [x] Cache QSA da cabeça MTP capturado e restaurado corretamente — gate `v13b_mtp`
- [x] Rollback no meio de um bloco de 4 funciona (invariante posicional) — gates `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity`
- [x] Restore de sub-prefixo recalcula pooled_len (caso de teste histórico) — `restore_prefix_snapshot` (R1, zero-copy, `gpu --lib` 146/146 PASS)
- [x] Prefix cache funciona com estado GDN + PLE + QSA — `PREFIX_CACHE=exact` + `LLMH_PREFIX_CACHE_MAX_MB=6144` (guia §5.1/§5.6)
- [x] MTP rollback funciona com estado GDN + PLE + QSA + cabeça MTP — gates `v15_spec`, `idxk_spec_identity`; S4a batch spec
- [x] Paridade numérica contra MTPLX (tolerâncias do ASR-002) — tiers T0/T1/T2 (`engine/crates/gpu/src/harness.rs`)
- [x] Golden tests para estado GDN (snapshot/restore/rollback, 2 slots; 4 na camada da PLE) — `v11b_fused`, `v14_verify`
- [x] Golden tests para cache do indexer (snapshot/restore/rollback, incluindo meio de bloco) — `idxg_long_mtp`, `idxc_plan`, `idxj_verify_identity`, `idxk_spec_identity`
- [x] Golden tests para PLE (conv dilatada + histórico de n-gramas) — cobertos por `v13b_mtp`, `v15_spec` (rollback inclui estado PLE)