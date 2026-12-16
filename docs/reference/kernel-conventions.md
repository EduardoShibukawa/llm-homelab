# Convenções de kernel

Onde vive o MSL, como os kernels se chamam, como os threadgroups são
dimensionados e qual teste de paridade cobre cada família. Verificado contra o
código no commit `b023566b27893bbb1105e3bea7683f3d8b6eba0a` e revalidado
contra `5140c27b10afbad57b60d1bd74839e066be2c578` (HEAD no fim da fatia); cada
afirmação sobre código traz `arquivo:linha`.

Documento companheiro: [`numeric-conventions.md`](./numeric-conventions.md)
(tolerâncias, precisões, determinismo).

---

## 1. Onde vive o MSL

### 1.1 Arquivos `.metal`

A fonte Metal Shading Language de cada família está em
`engine/crates/gpu/kernels/*.metal` e é embutida no binário com `include_str!`.
O inventário completo (verificado por `git grep -n 'include_str!' HEAD --
engine/crates/gpu/src`) é:

| Fonte MSL | `include_str!` em | Linha |
|---|---|---|
| `kernels/blk_hc.metal` | `engine/crates/gpu/src/blk_hc.rs` | `:54` |
| `kernels/blk_moe.metal` | `engine/crates/gpu/src/blk_moe.rs` | `:42` |
| `kernels/blk_top.metal` | `engine/crates/gpu/src/blk_top.rs` | `:43` |
| `kernels/k_attn.metal` | `engine/crates/gpu/src/k_attn.rs` | `:48` |
| `kernels/k_dense.metal` | `engine/crates/gpu/src/k_dense.rs` | `:30` |
| `kernels/k_elem.metal` | `engine/crates/gpu/src/k_elem.rs` | `:29` |
| `kernels/k_gather.metal` | `engine/crates/gpu/src/k_gather.rs` | `:39` |
| `kernels/k_gdn_pre.metal` | `engine/crates/gpu/src/k_gdn.rs` | `:22` |
| `kernels/k_gdn_rec.metal` | `engine/crates/gpu/src/blk_gdn.rs` | `:35` |
| `kernels/k_index.metal` | `engine/crates/gpu/src/k_index.rs` | `:20` |
| `kernels/k_ple.metal` | `engine/crates/gpu/src/blk_ple.rs` | `:23` |
| `kernels/k_prefill_attn.metal` | `engine/crates/gpu/src/prefill.rs` | `:45` |
| `kernels/k_qmm.metal` | `engine/crates/gpu/src/k_qmm.rs` | `:18` |
| `kernels/k_qmv.metal` | `engine/crates/gpu/src/k_qmv.rs` | `:26` |
| `kernels/k_qmv_wide.metal` | `engine/crates/gpu/src/k_qmv_wide.rs` | `:30` |
| `kernels/v0_infra.metal` | `engine/crates/gpu/src/v0_infra.rs` | `:23` |
| `kernels/fused_e3_qmv_wide.metal` | `engine/crates/gpu/src/k_fused.rs` | `:16` |
| `kernels/fused_gdn.metal` | `engine/crates/gpu/src/k_fused.rs` | `:17` |
| `kernels/fused_hc.metal` | `engine/crates/gpu/src/k_fused.rs` | `:18` |
| `kernels/fused_moe.metal` | `engine/crates/gpu/src/k_fused.rs` | `:19` |
| `kernels/fused_moe_shared.metal` | `engine/crates/gpu/src/k_fused.rs` | `:20` |
| `kernels/fused_top.metal` | `engine/crates/gpu/src/k_fused.rs` | `:21` |

### 1.2 MSL embutido em Rust (fontes inline)

Cinco kernels/grupos **não** vivem em `.metal`; a fonte é uma string literal
Rust:

| Fonte inline | Onde | Linha |
|---|---|---|
| `MTP_KERNEL_SOURCE` | `engine/crates/gpu/src/mtp.rs` | `:65` |
| `FRSPEC_KERNEL_SOURCE` | `engine/crates/gpu/src/spec.rs` | `:1139` |
| `WIDE_QMV_KERNEL_SOURCE` | `engine/crates/gpu/src/verify.rs` | `:111` |
| `KERNEL_SOURCE` (verify) | `engine/crates/gpu/src/verify.rs` | `:413` |
| `SRC_IDXF_STRICT` | `engine/crates/gpu/src/k_fused.rs` | `:514` |
| `SRC_IDXF_QMV` | `engine/crates/gpu/src/k_fused.rs` | `:1403` |

Consequência prática: `engine/crates/gpu/kernels/mtp.metal`, `spec.metal`,
`verify.metal` e `metal_engine.metal` **existem no disco mas não são
referenciados** por nenhum `include_str!` — o MTP, o spec e o verify usam
fonte inline. Editar esses `.metal` não muda o comportamento.

### 1.3 `.metal` órfãos (sem referência de runtime)

Além dos quatro acima, os arquivos `blk_gdn.metal`, `blk_ple.metal`,
`blk_qsa.metal`, `k_fused.metal`, `k_gdn.metal` e `prefill.metal` existem em
`engine/crates/gpu/kernels/` mas **não** são carregados por `include_str!` no
HEAD. Eles são arquivos deMSL antigos ousupersedidos; o runtime usa os
equivalentes `k_gdn_pre.metal`, `k_gdn_rec.metal`, `k_ple.metal` e
`k_prefill_attn.metal`.

### 1.4 Composição: `kernel_source()`

O runtime não compila arquivo por arquivo: ele **concatena** várias fontes em
uma translation unit.

- `metal_engine::kernel_source()` (`engine/crates/gpu/src/metal_engine.rs:2092`–`:2113`)
  começa por `blk_moe_source()` e então concatena, nesta ordem:
  `k_dense`, `blk_hc`, `k_gdn` (`k_gdn_pre.metal`), `blk_gdn::REC_KERNEL_SOURCE`
  (`k_gdn_rec.metal`), `k_attn`, `k_index`, `k_qmv_wide`, `blk_ple`, `blk_top`,
  `k_qmm`, `prefill` e, por último, `fused_src`
  (`engine/crates/gpu/src/metal_engine.rs:2095`–`:2111`).
- `verify::combined_kernel_source()` compõe `WIDE_QMV` + `k_elem` + `k_attn` +
  `k_index` + `blk_hc` + `blk_ple` + `blk_top` + `verify`
  (`engine/crates/gpu/src/verify.rs:2032`–`:2059`).
- `k_fused::kernel_source()` concatena `SRC_E3`, `SRC_GDN`, `SRC_HC`, `SRC_MOE`,
  `SRC_TOP`, `SRC_IDXF_STRICT`, `SRC_MOE_SHARED`, `SRC_IDXF_QMV`
  (`engine/crates/gpu/src/k_fused.rs:194`–`:223`).
- `mtp::kernel_source()` = `metal_engine::kernel_source()` + `MTP_KERNEL_SOURCE`
  (`engine/crates/gpu/src/mtp.rs:625`–`:630`).

**A ordem de concatenação é semântica, não estética.** As transcendenciais do
GDN são sensíveis ao contexto da translation unit, e é por isso que o teste de
paridade da fusão exige o mesmo conjunto e a mesma ordem
(`engine/crates/gpu/src/k_fused.rs:206`–`:208`).

### 1.5 Renomeações file-scope

Para que as translation units concatenadas não colidam, os helpers são
renomeados por região:

- `blk_gdn::kernel_source()` renomeia `bf16_element` por região
  (`#define bf16_element gdn_qmv_bf16_element` /
  `gdn_elem_bf16_element` + `#undef`), entre as regiões `gdn_qmv` e `gdn_elem`
  (`engine/crates/gpu/src/blk_gdn.rs:587`–`:602`).
- `blk_moe::kernel_source()` aplica um rename **mecânico** (definição e usos) às
  listas `KQMV_FILE_SCOPE`, `KGATHER_FILE_SCOPE` e `KELEM_FILE_SCOPE`
  (`engine/crates/gpu/src/blk_moe.rs:785`–`:820`), com as quatro regiões
  `kqmv`/`kgather`/`kelem`/`blkmoe`
  (`engine/crates/gpu/src/blk_moe.rs:830`–`:841`).

Se você criar um helper novo, ele precisa de um nome único ou de uma
renomeação — senão o teste de "sem atômicas"/"fonte única" falha na
compilação da translation unit.

---

## 2. Nomenclatura dos kernels

### 2.1 A forma canônica

A convenção do projeto é:

```
k_<op>_<dtype>_<variant>
```

- **op** — a operação: `qmv`, `qmm`, `gather`, `elem`, `attn`, `sdpa`, `router`,
  `argmax`, `gdn`, `hc`, `moe`, `ple`, `index`, `mtp`, `frspec`, `qsa`, `prefill`.
- **dtype** — a precisão/quantização dos **pesos** consumidos: `q4`, `q8`,
  `bf16`, `f32`.
- **variant** — a variante algorítmica: `fast`, `slow`, `2pass`, `splitk`,
  `wide`, `shared`, `strict`.

### 2.2 Exemplos canônicos

| Kernel | Op | dtype | variant | Fonte |
|---|---|---|---|---|
| `k_qmv_fast_q4` | `qmv` | `q4` | `fast` | `engine/crates/gpu/src/k_qmv.rs:29` |
| `k_qmv_slow_q8` | `qmv` | `q8` | `slow` | `engine/crates/gpu/src/k_qmv.rs:33` |
| `k_gather_qmv_fast_q4` | `gather`+`qmv` | `q4` | `fast` | `engine/crates/gpu/src/k_qmv_wide.rs:31` |
| `k_qmm_splitk_reduce` | `qmm` | — | `splitk` | `engine/crates/gpu/src/k_qmm.rs:23` |
| `k_qsa_qmm` | `qsa`+`qmm` | — | — | `engine/crates/gpu/src/k_attn.rs:66` |
| `k_index_score_bf16` | `index` | `bf16` | — | `engine/crates/gpu/src/k_index.rs:25` |
| `k_frspec_lm_head_argmax_q8` | `frspec`+`argmax` | `q8` | — | `engine/crates/gpu/src/spec.rs:1130` |
| `k_mtp_qmv_fast_q4` | `mtp`+`qmv` | `q4` | `fast` | `engine/crates/gpu/src/mtp.rs:47` |
| `k_fused_qmv_quad_q4` | `fused`+`qmv` | `q4` | `quad` | `engine/crates/gpu/src/k_fused.rs:39` |

### 2.3 Onde a nomenclatura real foge do padrão (registrado, não corrigido)

O código **não** segue a forma canônica de forma uniforme. As exceções
observadas, para quem precisar procurar um kernel pelo nome:

| Padrão real | Exemplos | Observação |
|---|---|---|
| `<família>_<op>_<dtype>` sem prefixo `k_` | `dense_gemv_bn1`, `dense_gemv_bn8`, `dense_steel` (`engine/crates/gpu/src/k_dense.rs:32`–`34`) | família `dense`, sem `k_` |
| `k_<op>_<variant>` sem dtype | `k_sdpa_vector`, `k_sdpa_unfused`, `k_attn_sparse` (`engine/crates/gpu/src/k_attn.rs:53`–`58`) | dtype implícito (bf16) |
| `k_<op>_<variant>_<n>` | `k_sdpa_vector_2pass_1`, `k_sdpa_vector_2pass_2`, `k_attn_sparse_2pass_1`, `k_attn_sparse_2pass_2` (`engine/crates/gpu/src/k_attn.rs:54`–`61`) | a última parte é a **metade** do 2-pass, não um dtype |
| prefixo de fatia | `v0_noop`, `v0_gemv_naive`, `v0_scale_f32`, `v0_gemv_4bit` (`engine/crates/gpu/kernels/v0_infra.metal:26`, `:35`, `:66`, `:73`) | herança dos testes de infraestrutura (`v0`) |
| `k_argmax_<fase>` | `k_argmax_block`, `k_argmax_reduce` (`engine/crates/gpu/src/blk_top.rs:45`–`46`) | `block` = passagem 1, `reduce` = passagem 2 |
| `k_router_<op>` | `k_router_softmax`, `k_router_topk`, `k_router_norm` (`engine/crates/gpu/src/k_gather.rs:41`–`43`) | |
| `k_gather_<op>_<dtype>` | `k_gather_fast_q4`, `k_gather_fast_q8`, `k_gather_slow_q4`, `k_gather_slow_q8` (`engine/crates/gpu/src/k_gather.rs:44`–`47`) | |
| `k_elem_<op>` | `k_round_bf16`, `k_add_rp`, `k_mul_rp`, `k_sigmoid_bf16`, `k_sigmoid_compiled`, `k_silu_compiled`, `k_silu_eager`, `k_rms_norm_row`, `k_mean_streams` (`engine/crates/gpu/src/k_elem.rs:31`–`39`) | |
| `k_<bloco>_<op>` | `k_hc_down_silu`, `k_hc_sigmoid`, `k_hc_inject`, `k_hc_write` (`engine/crates/gpu/src/blk_hc.rs:56`–`59`); `k_ple_gate`, `k_ple_conv1d` (`engine/crates/gpu/src/blk_ple.rs:24`–`25`) | prefixo do bloco |
| `k_moe_<op>` | `k_moe_repeat_row`, `k_moe_combine` (`engine/crates/gpu/src/blk_moe.rs:44`–`45`) | |
| `k_prefill_<op>` | `k_prefill_moe_sort`, `k_prefill_moe_combine`, `k_prefill_gather_rows`, `k_prefill_qmv_batch_q4` (`engine/crates/gpu/src/prefill.rs:47`–`50`) | |
| `k_fused_<bloco>_<op>` | `k_fused_gdn_pre`, `k_fused_hc_read_down`, `k_fused_router_select`, `k_fused_lm_head_argmax` (`engine/crates/gpu/src/k_fused.rs:24`–`34`) | |
| `k_gdn_<op>` | `k_gdn_conv1d`, `k_gdn_split_l2norm`, `k_gdn_gates` (`engine/crates/gpu/src/k_gdn.rs:24`–`26`); `k_gdn_recurrence`, `k_gdn_compute_g_precise`, `k_gdn_l2norm_precise`, `k_gdn_conv_checkpoints`, `k_gdn_sigmoid_gate` (`engine/crates/gpu/src/blk_gdn.rs:36`–`40`) | |

**Regra prática**: o nome do kernel aparece **literalmente** na MSL e é
repetido como constante `pub const KERNEL_*` no módulo Rust. Para achar um
kernel, grep pelo prefixo `k_` no `.metal` e pelo `KERNEL_` no `.rs`:

```
grep -rn "kernel void k_" engine/crates/gpu/kernels/*.metal
grep -rn "pub const KERNEL" engine/crates/gpu/src/*.rs
```

### 2.4 Nomes declarados por módulo

| Módulo | Constantes de nome | Linhas |
|---|---|---|
| `k_qmv.rs` | `k_qmv_fast_q4`, `k_qmv_fast_q8`, `k_qmv_slow_q4`, `k_qmv_slow_q8` | `:29`–`:33` |
| `k_qmv_wide.rs` | `k_gather_qmv_fast_q4`, `k_gather_qmv_fast_q8`, `k_gather_qmv_slow_q4`, `k_gather_qmv_slow_q8` | `:31`–`:34` |
| `k_qmm.rs` | `k_qmm_q4`, `k_qmm_q8`, `k_qmm_splitk_q4`, `k_qmm_splitk_q8`, `k_qmm_splitk_reduce`, `k_gather_qmm_rhs_q4`, `k_gather_qmm_rhs_q8` | `:19`–`:25` |
| `k_dense.rs` | `dense_gemv_bn1`, `dense_gemv_bn8`, `dense_steel` | `:32`–`:34` |
| `k_gather.rs` | `k_router_softmax`, `k_router_topk`, `k_router_norm`, `k_gather_fast_q4/q8`, `k_gather_slow_q4/q8` | `:41`–`:47` |
| `k_elem.rs` | `k_round_bf16`, `k_add_rp`, `k_mul_rp`, `k_sigmoid_bf16`, `k_sigmoid_compiled`, `k_silu_compiled`, `k_silu_eager`, `k_rms_norm_row`, `k_mean_streams`, `k_embed_rows`, `k_tile_embed` | `:31`–`:41` |
| `k_attn.rs` | `k_split_q_gate`, `k_rope_partial`, `k_kv_append`, `k_sdpa_vector`, `k_sdpa_vector_2pass_1/_2`, `k_sdpa_unfused`, `k_attn_sparse`, `k_attn_sparse_2pass_1/_2`, `k_qsa_output_gate`, `k_qsa_qmm` | `:50`–`:66` |
| `k_index.rs` | `k_index_pool`, `k_index_pool_bf16`, `k_index_score`, `k_index_score_bf16`, `k_index_topk`, `k_index_topk_parallel`, `k_index_split_qk`, `k_index_prepare`, `k_index_prep_pool`, `k_index_prep_pool_multi`, `k_attn_sparse_gqa`, `k_attn_sparse_2pass_1_opt`, `k_attn_sparse_2pass_2_gate` | `:22`–`:34` |
| `k_gdn.rs` | `k_gdn_conv1d`, `k_gdn_split_l2norm`, `k_gdn_gates` | `:24`–`:26` |
| `blk_gdn.rs` | `k_gdn_recurrence`, `k_gdn_compute_g_precise`, `k_gdn_l2norm_precise`, `k_gdn_conv_checkpoints`, `k_gdn_sigmoid_gate` | `:36`–`:40` |
| `blk_hc.rs` | `k_hc_down_silu`, `k_hc_sigmoid`, `k_hc_inject`, `k_hc_write` | `:56`–`:59` |
| `blk_moe.rs` | `k_moe_repeat_row`, `k_moe_combine` | `:44`–`:45` |
| `blk_ple.rs` | `k_ple_gate`, `k_ple_conv1d` | `:24`–`:25` |
| `blk_top.rs` | `k_argmax_block`, `k_argmax_reduce` | `:45`–`:46` |
| `prefill.rs` | `k_prefill_moe_sort`, `k_prefill_moe_combine`, `k_prefill_gather_rows`, `k_prefill_qmv_batch_q4` | `:47`–`:50` |
| `k_fused.rs` | `k_fused_gdn_pre`, `k_fused_gdn_norm_gate`, `k_fused_gdn_out`, `k_fused_hc_read_down`, `k_fused_hc_read_up`, `k_fused_router_select`, `k_fused_moe_gate_up_swiglu`, `k_fused_shared_gate_up_swiglu`, `k_fused_lm_head_argmax`, `k_fused_lm_head_topk`, `k_fused_topk_reduce` | `:24`–`:34` |
| `mtp.rs` | `k_mtp_rms_norm_shifted`, `k_mtp_qmv_fast_q4/q8`, `k_mtp_sdpa_vector`, `k_mtp_qsa_output_gate` | `:46`–`:50` |
| `spec.rs` | `k_frspec_lm_head_argmax_q8`, `k_frspec_argmax_final` | `:1130`–`:1131` |

Declarações MSL correspondentes (exemplos):
`k_qmv.metal:356` (`k_qmv_fast_q4`), `:373` (`k_qmv_fast_q8`), `:390`
(`k_qmv_slow_q4`), `:407` (`k_qmv_slow_q8`);
`k_qmm.metal:145` (`k_qmm_q4`), `:157` (`k_qmm_q8`), `:201`
(`k_qmm_splitk_q4`), `:214` (`k_qmm_splitk_q8`), `:229`
(`k_qmm_splitk_reduce`), `:320` (`k_gather_qmm_rhs_q4`), `:333`
(`k_gather_qmm_rhs_q8`);
`k_dense.metal:92` (`dense_gemv_bn1`), `:122` (`dense_gemv_bn8`), `:228`
(`dense_steel`).

`k_qmv_wide.metal` usa macro `NAME` para gerar os quatro nomes
(`engine/crates/gpu/kernels/k_qmv_wide.metal:410`–`:411` e `:737`–`:738`).

---

## 3. Threadgroups

### 3.1 Constantes Rust (o lugar autoritativo)

O tamanho de threadgroup **deve** ser uma constante `pub const` nomeada no
módulo Rust — não um literal no dispatch. Inventário:

| Constante | Valor | Arquivo:linha |
|---|---|---|
| `THREADS_PER_THREADGROUP` (qmv) | `64` | `engine/crates/gpu/src/k_qmv.rs:36` |
| `ROWS_PER_THREADGROUP` (qmv) | `8` | `engine/crates/gpu/src/k_qmv.rs:38` |
| `THREADS_PER_THREADGROUP` (gather) | `64` | `engine/crates/gpu/src/k_gather.rs:56` |
| `ROWS_PER_THREADGROUP` (gather) | `8` | `engine/crates/gpu/src/k_gather.rs:58` |
| `THREADS_PER_THREADGROUP` (qmv_wide) | `64` | `engine/crates/gpu/src/k_qmv_wide.rs:37` |
| `WIDE_SIMDGROUPS` (qmv_wide) | `4` | `engine/crates/gpu/src/k_qmv_wide.rs:39` |
| `WIDE_THREADS_PER_THREADGROUP` | `4 × 32 = 128` | `engine/crates/gpu/src/k_qmv_wide.rs:40` |
| `ELEM_THREADS` | `256` | `engine/crates/gpu/src/k_elem.rs:44` |
| `ROW_THREADS` | `256` | `engine/crates/gpu/src/k_elem.rs:46` |
| `EMBED_GROUP_SIZE` | `64` | `engine/crates/gpu/src/k_elem.rs:52` |
| `MAX_NORM_GROUP` | `4096` | `engine/crates/gpu/src/k_elem.rs:48` |
| `HC_ELEM_THREADS` | `256` | `engine/crates/gpu/src/blk_hc.rs:64` |
| `MOE_THREADS` | `256` | `engine/crates/gpu/src/blk_moe.rs:48` |
| `GATE_THREADS` | `PLE_HIDDEN / 4` | `engine/crates/gpu/src/blk_ple.rs:26` |
| `ELEM_THREADS` (PLE) | `256` | `engine/crates/gpu/src/blk_ple.rs:27` |
| `ELEM_THREADS` (GDN) | `256` | `engine/crates/gpu/src/k_gdn.rs:28` |
| `L2_THREADS` | `32` | `engine/crates/gpu/src/k_gdn.rs:29` |
| `MAX_ROWS` (GDN) | `4` | `engine/crates/gpu/src/k_gdn.rs:30` |
| `SDPA_THREADS` | `32` | `engine/crates/gpu/src/k_attn.rs:94` |
| `SDPA_PARALLEL_THREADS` | `256` | `engine/crates/gpu/src/k_attn.rs:96` |
| `SPARSE_2PASS_PARTS` | `32` | `engine/crates/gpu/src/k_attn.rs:63` |
| `QSA_QMM_MAX_SPLIT_K` | `64` | `engine/crates/gpu/src/k_attn.rs:68` |
| `MAX_KV_CAP` | `32768` | `engine/crates/gpu/src/k_attn.rs:90` |
| `SDPA_2PASS_MIN_KEYS` | `1024` | `engine/crates/gpu/src/k_attn.rs:88` |
| `SDPA_2PASS_BLOCKS` | `256` | `engine/crates/gpu/src/k_attn.rs:92` |
| `INDEX_THREADS` | `128` | `engine/crates/gpu/src/k_index.rs:40` |
| `INDEX_SCORE_BLOCKS_PER_TG` | `32` | `engine/crates/gpu/src/k_index.rs:42` |
| `INDEX_SCORE_BF16_BLOCKS_PER_TG` | `64` | `engine/crates/gpu/src/k_index.rs:44` |
| `INDEX_SCORE_BF16_THREADS` | `256` | `engine/crates/gpu/src/k_index.rs:46` |
| `INDEX_SIMD_THREADS` | `32` | `engine/crates/gpu/src/k_index.rs:48` |
| `TOPK_THREADS` | `256` | `engine/crates/gpu/src/k_index.rs:75` |
| `MAX_TOP_K` (index) | `512` | `engine/crates/gpu/src/k_index.rs:37` |
| `QMM_THREADS` | `256` | `engine/crates/gpu/src/k_qmm.rs:30` |
| `MAX_SPLIT_K` | `256` | `engine/crates/gpu/src/k_qmm.rs:32` |
| `STEEL_THREADS` | `STEEL_BM × STEEL_BN = 256` | `engine/crates/gpu/src/k_dense.rs:50` |
| `GEMV_SIMD_WIDTH` | `32` | `engine/crates/gpu/src/k_dense.rs:37` |
| `LM_HEAD_GROUP_SIZE` | `64` | `engine/crates/gpu/src/blk_top.rs:53` |
| `ARGMAX_THREADS` | `256` | `engine/crates/gpu/src/blk_top.rs:58` |
| `ARGMAX_PER_THREAD` | `32` | `engine/crates/gpu/src/blk_top.rs:60` |
| `ARGMAX_CHUNK` | `ARGMAX_THREADS × ARGMAX_PER_THREAD = 8192` | `engine/crates/gpu/src/blk_top.rs:62` |
| `ARGMAX_MAX_CHUNKS` | `256` | `engine/crates/gpu/src/blk_top.rs:64` |
| `TOPK_EXPERTS` (gather) | `256` | `engine/crates/gpu/src/k_gather.rs:52` |
| `PREPARE_THREADS_MAX` (MTP) | `1024` | `engine/crates/gpu/src/mtp.rs:44` |

### 3.2 Constantes MSL (o segundo nível)

Alguns kernels também declaram o tamanho do threadgroup **dentro** do MSL, para
que o compilador Metal possa alinhar o `threadgroup` memory:

| Constante | Valor | Arquivo:linha |
|---|---|---|
| `SIMD_WIDTH` | `32` | `engine/crates/gpu/kernels/k_qmv.metal:33`, `engine/crates/gpu/kernels/k_gather.metal:51` |
| `NUM_SIMDGROUPS` | `2` | `engine/crates/gpu/kernels/k_qmv.metal:34` |
| `RESULTS_PER_SIMDGROUP` | `4` | `engine/crates/gpu/kernels/k_qmv.metal:35` |
| `ROWS_PER_THREADGROUP` | `8` | `engine/crates/gpu/kernels/k_qmv.metal:36`, `engine/crates/gpu/kernels/k_gather.metal:54` |
| `NUM_SIMDGROUPS_PER_TG` | `2` | `engine/crates/gpu/kernels/k_gather.metal:52` |
| `TOPK_EXPERTS` | `256` | `engine/crates/gpu/kernels/k_gather.metal:275` |
| `INDEX_SCORE_BLOCKS_PER_TG` | `32` | `engine/crates/gpu/kernels/k_index.metal:51` |
| `TOPK_THREADS` | `256` | `engine/crates/gpu/kernels/k_index.metal:53` |
| `INDEX_SCORE_BF16_BLOCKS_PER_TG` | `64` | `engine/crates/gpu/kernels/k_index.metal:896` |
| `INDEX_SCORE_BF16_THREADS` | `256` | `engine/crates/gpu/kernels/k_index.metal:897` |
| `IDX_QSA_HEAD_DIM` | `256` | `engine/crates/gpu/kernels/k_index.metal:898` |
| `IDX_SPARSE_2PASS_PARTS` | `32` | `engine/crates/gpu/kernels/k_index.metal:900` |
| `QSA_HEAD_DIM` | `256` | `engine/crates/gpu/kernels/k_attn.metal:51` |
| `QSA_SIMD` | `32` | `engine/crates/gpu/kernels/k_attn.metal:52` |
| `QSA_MAX_KEYS` | `2048` | `engine/crates/gpu/kernels/k_attn.metal:56` |
| `QSA_ATTN_BLOCKS` | `256` | `engine/crates/gpu/kernels/k_attn.metal:59` |
| `QSA_BLOCK_TOKENS` | `8` | `engine/crates/gpu/kernels/k_attn.metal:61` |
| `QSA_ATTN_SG` | `8` | `engine/crates/gpu/kernels/k_attn.metal:63` |
| `QSA_MAX_GQA` | `8` | `engine/crates/gpu/kernels/k_attn.metal:65` |
| `QSA_2PASS_BLOCKS_PER_TG` | `8` | `engine/crates/gpu/kernels/k_attn.metal:68` |
| `QSA_2PASS_TG_TOKENS` | `32` | `engine/crates/gpu/kernels/k_attn.metal:70` |

Os tamanhos em MSL que correspondem a "4 simdgroups / 128 threads" e "5
simdgroups" estão em `engine/crates/gpu/kernels/k_index.metal:164` e `:697`;
"8 simdgroups / 256 threads" em `engine/crates/gpu/kernels/k_index.metal:1128`.

### 3.3 Regra para um kernel novo

1. Declare `pub const <NOME>_THREADS: usize = …;` no módulo Rust.
2. Se o kernel usa `threadgroup` memory, declare também a constante na MSL com
   o mesmo valor.
3. **Não** introduza literal de tamanho de threadgroup no `dispatch`.
4. Se o helper for compartilhado entre translation units, inclua-o na lista de
   renomeação file-scope do módulo (§1.5).

---

## 4. Tabela: família de kernel → teste de paridade

A coluna "teste" é o gate que **cobre** a família. "—" significa que a
família é exercitada por um gate mais geral (tipicamente o de ponta a ponta)
mas não tem um gate de paridade próprio.

| Família | Módulo / MSL | Teste de paridade | Artefato |
|---|---|---|---|
| `qmv` (q4/q8, fast/slow) | `engine/crates/gpu/src/k_qmv.rs` / `kernels/k_qmv.metal` | `engine/crates/gpu/tests/v1_qmv.rs` | `compare_V1.json` |
| `dense` (gemv bn1/bn8, steel) | `engine/crates/gpu/src/k_dense.rs` / `kernels/k_dense.metal` | `engine/crates/gpu/tests/v4a_dense.rs` | `compare_V4a.json` |
| `elem` (round/add/mul/sigmoid/silu/norm/mean) | `engine/crates/gpu/src/k_elem.rs` / `kernels/k_elem.metal` | `engine/crates/gpu/tests/v3_elem.rs` | `compare_V3.json` |
| `router` + `gather` | `engine/crates/gpu/src/k_gather.rs` / `kernels/k_gather.metal` | `engine/crates/gpu/tests/v2a_router_gather.rs` | `compare_V2a.json` |
| `moe` (bloco) | `engine/crates/gpu/src/blk_moe.rs` / `kernels/blk_moe.metal` | `engine/crates/gpu/tests/v2b_moe_block.rs` | `compare_V2b.json` |
| `hc` (hyper-connection) | `engine/crates/gpu/src/blk_hc.rs` / `kernels/blk_hc.metal` | `engine/crates/gpu/tests/v4b_hc_top.rs` | `compare_V4b.json` |
| | | oráculo: `engine/crates/model/tests/parity_s3a_hc.rs` | — |
| `gdn` pré-processamento | `engine/crates/gpu/src/k_gdn.rs` / `kernels/k_gdn_pre.metal` | `engine/crates/gpu/tests/v5a_gdn_pre.rs` | `compare_V5a.json` |
| `gdn` (bloco + recorrência) | `engine/crates/gpu/src/blk_gdn.rs` / `kernels/k_gdn_rec.metal` | `engine/crates/gpu/tests/v5b_gdn_block.rs` | `compare_V5b.json` |
| `ple` (gate + conv) | `engine/crates/gpu/src/blk_ple.rs` / `kernels/k_ple.metal` | `engine/crates/gpu/tests/v6_ple.rs` | `compare_V6.json` |
| `qsa` / `sdpa` (vector, 2pass, unfused, sparse) | `engine/crates/gpu/src/k_attn.rs` / `kernels/k_attn.metal` | `engine/crates/gpu/tests/v7_qsa.rs` | `compare_V7.json` |
| | | oráculo: `engine/crates/model/tests/parity_s4b_qsa.rs` | — |
| `qmv_wide` (E3, BF16-activation) | `engine/crates/gpu/src/k_qmv_wide.rs` / `kernels/k_qmv_wide.metal` | `engine/crates/gpu/tests/v8a_qmv_wide.rs` | `compare_V8a.json` |
| | | meta E3: `engine/crates/gpu/tests/v11a_bench.rs` | `compare_V11a.json` |
| `qmm` (split-k) | `engine/crates/gpu/src/k_qmm.rs` / `kernels/k_qmm.metal` | `engine/crates/gpu/tests/v8b_qmm.rs` | `compare_V8b.json` |
| | | plano de dispatch: `engine/crates/gpu/tests/idxc_plan.rs` | — |
| `index` (indexador esparso) | `engine/crates/gpu/src/k_index.rs` / `kernels/k_index.metal` | `engine/crates/gpu/tests/idxb_indexer.rs`, `idxb_pack.rs`, `idxb_sparse.rs` | — |
| | | oráculo: `engine/crates/model/tests/idxa_indexer_parity.rs` | — |
| `fused` (fusões V11b) | `engine/crates/gpu/src/k_fused.rs` / `kernels/fused_*.metal` | `engine/crates/gpu/tests/v11b_fused.rs` | `compare_V11b.json` |
| `top` (argmax 2-pass GPU) | `engine/crates/gpu/src/blk_top.rs` / `kernels/blk_top.metal` | `engine/crates/gpu/tests/v4b_hc_top.rs` (top-head) | `compare_V4b.json` |
| | | identidade de spec: `engine/crates/gpu/tests/idxk_spec_identity.rs` | — |
| `prefill` (ordenação/combine + atenção) | `engine/crates/gpu/src/prefill.rs` / `kernels/k_prefill_attn.metal` | `engine/crates/gpu/tests/v12_prefill.rs` | `compare_V12.json` |
| | | perf: `engine/crates/gpu/tests/v17_prefill.rs` | — |
| `mtp` | `engine/crates/gpu/src/mtp.rs` (MSL inline `:65`) | `engine/crates/gpu/tests/v13b_mtp.rs` | `compare_V13b.json` |
| | | oráculo: `engine/crates/model/tests/parity_v13a_mtp.rs` | — |
| | | longo: `engine/crates/gpu/tests/idxg_long_mtp.rs` | — |
| `verify` (especulativo) | `engine/crates/gpu/src/verify.rs` (MSL inline `:111`, `:413`) | `engine/crates/gpu/tests/v14_verify.rs` | `compare_V14.json` |
| | | identidade/perfil: `engine/crates/gpu/tests/idxj_verify_identity.rs`, `idxj_verify_profile.rs` | — |
| `spec` (FR-spec) | `engine/crates/gpu/src/spec.rs` (MSL inline `:1139`) | `engine/crates/gpu/tests/v15_spec.rs` | `compare_V15.json` |
| `v0` (infra de GPU) | `engine/crates/gpu/src/v0_infra.rs` / `kernels/v0_infra.metal` | `engine/crates/gpu/tests/v0_infra.rs` | `compare_V0b.json` |
| ponta a ponta (motor) | `engine/crates/gpu/src/metal_engine.rs` | `engine/crates/gpu/tests/v9_e2e.rs` | `compare_V9.json` |
| | | perf: `engine/crates/gpu/tests/v9_bench.rs` | `bench_V9.json` |
| | | oráculo: `engine/crates/model/tests/parity_s5a_full.rs`, `parity_s5b_decode.rs` | — |

Os testes `idxb_pack`, `idxb_sparse` e `idxc_plan` **não** escrevem artefato
`compare_*.json`; eles imprimem os números no log e usam `assert!` diretamente
(`engine/crates/gpu/tests/idxb_pack.rs:211`–`:214`,
`engine/crates/gpu/tests/idxb_sparse.rs:131`–`:138`,
`engine/crates/gpu/tests/idxc_plan.rs:308`–`:312`).

### 4.1 Testes do oráculo CPU (crates `model`)

| Teste | Cobre |
|---|---|
| `engine/crates/model/tests/parity_s1_top_head.rs` | mixer final + `lm_head` (q8, grupo 64) |
| `engine/crates/model/tests/parity_s3a_hc.rs` | hyper-connection |
| `engine/crates/model/tests/parity_s3b_moe.rs` | router + MoE + boundary gap |
| `engine/crates/model/tests/parity_s3d_layer0.rs` | camada 0 ponta a ponta |
| `engine/crates/model/tests/parity_s4b_qsa.rs` | QSA densa |
| `engine/crates/model/tests/parity_s4c_layers04.rs` | camadas 0–4, teacher-forced e free-running |
| `engine/crates/model/tests/parity_s5a_full.rs` | 40 camadas, P1/P2/P3 |
| `engine/crates/model/tests/parity_s5b_decode.rs` | decode incremental + cache + E1(b) |
| `engine/crates/model/tests/parity_v13a_mtp.rs` | cabeça MTP |
| `engine/crates/model/tests/idxa_indexer_parity.rs` | indexador esparso |
| `engine/crates/model/tests/bf16emu_*.rs` | emulação BF16 do oráculo |

---

## 5. Regras que um kernel novo precisa respeitar

1. **Determinismo**: sem atômicas. A MSL de `verify` é compilada sem `atomic_`
   e isso é testado (`engine/crates/gpu/src/verify.rs:3688`–`:3691`); os
   kernels fundidos declaram o mesmo contrato
   (`engine/crates/gpu/src/k_fused.rs:6`); o prefill também exige ausência de
   `atomic_` (`engine/crates/gpu/src/prefill.rs:1759`).
2. **Sem FMA implícita nem transcendental rápida** onde a receita de precisão
   exigir: `#pragma METAL fp contract(off)`, sem `fast::`, sem `rsqrt`
   (`engine/crates/gpu/src/k_elem.rs:540`–`:547`).
3. **Redução em árvore `simd_sum`** quando o MLX também usa árvore
   (`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`).
4. **RNE único na saída**: uma só conversão para BF16 no fim
   (`engine/crates/gpu/kernels/k_qmv.metal:20`–`21`).
5. **Emenda E6**: o `fma` explícito é um trade-off deliberado
   (`docs/reviews/2026-12-13-emenda-e6-v14-fma-tradeoff.md`); o kernel de
   `verify` declara "Zero atomics. All helpers prefixed with `v14_`. Exact M=1
   FP reduction order" (`engine/crates/gpu/src/verify.rs:414`–`415`).
6. **`fp contract(off)` é por-kernel**: o `k_qmv.metal` **não** tem
   `#pragma METAL fp contract(off)`, e por isso o MTP compila sua própria
   `k_mtp_qmv_fast_q4` sob o pragma para evitar "1-ULP FMA flips on MTP's g32
   QSA projections" (`engine/crates/gpu/src/mtp.rs:55`–`58`).

---

## 6. Como rodar os gates

```bash
# um gate específico, com artefato
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  cargo test -p gpu --release --test v1_qmv -- --nocapture

# a suíte completa (o alvo do ratchet)
cargo test --workspace --release
```

Regras operacionais do projeto (`AGENTS.md`):

- GPU sob `lockf -k /tmp/llmh-pack.lock`, sem outro processo de GPU.
- Prefill serial: `--test-threads=1`.
- Sinais no `status.txt` ancorados: `grep -qE "^[0-9-]+ [0-9:]+ <F> PASS$"`.
- Sem push/deploy; `docs/benchmarks/ratchet.json` só muda por decisão do owner.

O protocolo de servidor (com `LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`) está
em `docs/tasks/_worker_specs/TIDX-COMMON.md`.

---

## 7. Referências

- `engine/ARCHITECTURE.md` — codemap e invariantes do runtime.
- `docs/reference/numeric-conventions.md` — tolerâncias, precisões, E1(b).
- `docs/reference/rust-perf-conventions.md` — onde o tempo vai; A/B.
- `docs/ADRs/006-engine-layered-runtime.md` — autoridade do desenho.
- `docs/reviews/` — emendas E1…E9.
