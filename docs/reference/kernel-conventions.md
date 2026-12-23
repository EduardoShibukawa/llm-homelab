# Kernel conventions

Where the MSL lives, how kernels are named, how threadgroups are
sized and which parity test covers each family. Verified against the
code at commit `b023566b27893bbb1105e3bea7683f3d8b6eba0a` and revalidated
against `5140c27b10afbad57b60d1bd74839e066be2c578` (HEAD at the end of the slice); every
claim about code carries `file:line`.

Companion document: [`numeric-conventions.md`](./numeric-conventions.md)
(tolerances, precisions, determinism).

---

## 1. Where the MSL lives

### 1.1 `.metal` files

The Metal Shading Language source of each family is in
`engine/crates/gpu/kernels/*.metal` and is embedded in the binary with `include_str!`.
The complete inventory (verified by `git grep -n 'include_str!' HEAD --
engine/crates/gpu/src`) is:

| MSL source | `include_str!` in | Line |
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

### 1.2 MSL embedded in Rust (inline sources)

Five kernels/groups do **not** live in `.metal`; the source is a Rust
string literal:

| Inline source | Where | Line |
|---|---|---|
| `MTP_KERNEL_SOURCE` | `engine/crates/gpu/src/mtp.rs` | `:65` |
| `FRSPEC_KERNEL_SOURCE` | `engine/crates/gpu/src/spec.rs` | `:1139` |
| `WIDE_QMV_KERNEL_SOURCE` | `engine/crates/gpu/src/verify.rs` | `:111` |
| `KERNEL_SOURCE` (verify) | `engine/crates/gpu/src/verify.rs` | `:413` |
| `SRC_IDXF_STRICT` | `engine/crates/gpu/src/k_fused.rs` | `:514` |
| `SRC_IDXF_QMV` | `engine/crates/gpu/src/k_fused.rs` | `:1403` |

Practical consequence: `engine/crates/gpu/kernels/mtp.metal`, `spec.metal`,
`verify.metal` and `metal_engine.metal` **exist on disk but are not
referenced** by any `include_str!` — MTP, spec and verify use
inline source. Editing those `.metal` files does not change behavior.

### 1.3 Orphan `.metal` files (no runtime reference)

Besides the four above, the files `blk_gdn.metal`, `blk_ple.metal`,
`blk_qsa.metal`, `k_fused.metal`, `k_gdn.metal` and `prefill.metal` exist in
`engine/crates/gpu/kernels/` but are **not** loaded by `include_str!` at
HEAD. They are old or superseded MSL files; the runtime uses the
equivalents `k_gdn_pre.metal`, `k_gdn_rec.metal`, `k_ple.metal` and
`k_prefill_attn.metal`.

### 1.4 Composition: `kernel_source()`

The runtime does not compile file by file: it **concatenates** several sources into
one translation unit.

- `metal_engine::kernel_source()` (`engine/crates/gpu/src/metal_engine.rs:2092`–`:2113`)
  starts with `blk_moe_source()` and then concatenates, in this order:
  `k_dense`, `blk_hc`, `k_gdn` (`k_gdn_pre.metal`), `blk_gdn::REC_KERNEL_SOURCE`
  (`k_gdn_rec.metal`), `k_attn`, `k_index`, `k_qmv_wide`, `blk_ple`, `blk_top`,
  `k_qmm`, `prefill` and, last, `fused_src`
  (`engine/crates/gpu/src/metal_engine.rs:2095`–`:2111`).
- `verify::combined_kernel_source()` composes `WIDE_QMV` + `k_elem` + `k_attn` +
  `k_index` + `blk_hc` + `blk_ple` + `blk_top` + `verify`
  (`engine/crates/gpu/src/verify.rs:2032`–`:2059`).
- `k_fused::kernel_source()` concatenates `SRC_E3`, `SRC_GDN`, `SRC_HC`, `SRC_MOE`,
  `SRC_TOP`, `SRC_IDXF_STRICT`, `SRC_MOE_SHARED`, `SRC_IDXF_QMV`
  (`engine/crates/gpu/src/k_fused.rs:194`–`:223`).
- `mtp::kernel_source()` = `metal_engine::kernel_source()` + `MTP_KERNEL_SOURCE`
  (`engine/crates/gpu/src/mtp.rs:625`–`:630`).

**The concatenation order is semantic, not aesthetic.** The GDN
transcendentals are sensitive to the translation unit context, which is why the fusion
parity test requires the same set and the same order
(`engine/crates/gpu/src/k_fused.rs:206`–`:208`).

### 1.5 File-scope renames

So that the concatenated translation units do not collide, helpers are
renamed per region:

- `blk_gdn::kernel_source()` renames `bf16_element` per region
  (`#define bf16_element gdn_qmv_bf16_element` /
  `gdn_elem_bf16_element` + `#undef`), between the `gdn_qmv` and `gdn_elem` regions
  (`engine/crates/gpu/src/blk_gdn.rs:587`–`:602`).
- `blk_moe::kernel_source()` applies a **mechanical** rename (definition and uses) to the
  lists `KQMV_FILE_SCOPE`, `KGATHER_FILE_SCOPE` and `KELEM_FILE_SCOPE`
  (`engine/crates/gpu/src/blk_moe.rs:785`–`:820`), with the four regions
  `kqmv`/`kgather`/`kelem`/`blkmoe`
  (`engine/crates/gpu/src/blk_moe.rs:830`–`:841`).

If you create a new helper, it needs a unique name or a
rename — otherwise the "no atomics"/"single source" test fails when
compiling the translation unit.

---

## 2. Kernel naming

### 2.1 The canonical form

The project convention is:

```
k_<op>_<dtype>_<variant>
```

- **op** — the operation: `qmv`, `qmm`, `gather`, `elem`, `attn`, `sdpa`, `router`,
  `argmax`, `gdn`, `hc`, `moe`, `ple`, `index`, `mtp`, `frspec`, `qsa`, `prefill`.
- **dtype** — the precision/quantization of the **weights** consumed: `q4`, `q8`,
  `bf16`, `f32`.
- **variant** — the algorithmic variant: `fast`, `slow`, `2pass`, `splitk`,
  `wide`, `shared`, `strict`.

### 2.2 Canonical examples

| Kernel | Op | dtype | variant | Source |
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

### 2.3 Where real naming departs from the pattern (recorded, not fixed)

The code does **not** follow the canonical form uniformly. The exceptions
observed, for anyone who needs to look up a kernel by name:

| Real pattern | Examples | Note |
|---|---|---|
| `<family>_<op>_<dtype>` without the `k_` prefix | `dense_gemv_bn1`, `dense_gemv_bn8`, `dense_steel` (`engine/crates/gpu/src/k_dense.rs:32`–`34`) | `dense` family, no `k_` |
| `k_<op>_<variant>` without dtype | `k_sdpa_vector`, `k_sdpa_unfused`, `k_attn_sparse` (`engine/crates/gpu/src/k_attn.rs:53`–`58`) | implicit dtype (bf16) |
| `k_<op>_<variant>_<n>` | `k_sdpa_vector_2pass_1`, `k_sdpa_vector_2pass_2`, `k_attn_sparse_2pass_1`, `k_attn_sparse_2pass_2` (`engine/crates/gpu/src/k_attn.rs:54`–`61`) | the last part is the **half** of the 2-pass, not a dtype |
| slice prefix | `v0_noop`, `v0_gemv_naive`, `v0_scale_f32`, `v0_gemv_4bit` (`engine/crates/gpu/kernels/v0_infra.metal:26`, `:35`, `:66`, `:73`) | inherited from the infrastructure tests (`v0`) |
| `k_argmax_<phase>` | `k_argmax_block`, `k_argmax_reduce` (`engine/crates/gpu/src/blk_top.rs:45`–`46`) | `block` = pass 1, `reduce` = pass 2 |
| `k_router_<op>` | `k_router_softmax`, `k_router_topk`, `k_router_norm` (`engine/crates/gpu/src/k_gather.rs:41`–`43`) | |
| `k_gather_<op>_<dtype>` | `k_gather_fast_q4`, `k_gather_fast_q8`, `k_gather_slow_q4`, `k_gather_slow_q8` (`engine/crates/gpu/src/k_gather.rs:44`–`47`) | |
| `k_elem_<op>` | `k_round_bf16`, `k_add_rp`, `k_mul_rp`, `k_sigmoid_bf16`, `k_sigmoid_compiled`, `k_silu_compiled`, `k_silu_eager`, `k_rms_norm_row`, `k_mean_streams` (`engine/crates/gpu/src/k_elem.rs:31`–`39`) | |
| `k_<block>_<op>` | `k_hc_down_silu`, `k_hc_sigmoid`, `k_hc_inject`, `k_hc_write` (`engine/crates/gpu/src/blk_hc.rs:56`–`59`); `k_ple_gate`, `k_ple_conv1d` (`engine/crates/gpu/src/blk_ple.rs:24`–`25`) | block prefix |
| `k_moe_<op>` | `k_moe_repeat_row`, `k_moe_combine` (`engine/crates/gpu/src/blk_moe.rs:44`–`45`) | |
| `k_prefill_<op>` | `k_prefill_moe_sort`, `k_prefill_moe_combine`, `k_prefill_gather_rows`, `k_prefill_qmv_batch_q4` (`engine/crates/gpu/src/prefill.rs:47`–`50`) | |
| `k_fused_<block>_<op>` | `k_fused_gdn_pre`, `k_fused_hc_read_down`, `k_fused_router_select`, `k_fused_lm_head_argmax` (`engine/crates/gpu/src/k_fused.rs:24`–`34`) | |
| `k_gdn_<op>` | `k_gdn_conv1d`, `k_gdn_split_l2norm`, `k_gdn_gates` (`engine/crates/gpu/src/k_gdn.rs:24`–`26`); `k_gdn_recurrence`, `k_gdn_compute_g_precise`, `k_gdn_l2norm_precise`, `k_gdn_conv_checkpoints`, `k_gdn_sigmoid_gate` (`engine/crates/gpu/src/blk_gdn.rs:36`–`40`) | |

**Rule of thumb**: the kernel name appears **literally** in the MSL and is
repeated as a `pub const KERNEL_*` constant in the Rust module. To find a
kernel, grep for the `k_` prefix in the `.metal` and for `KERNEL_` in the `.rs`:

```
grep -rn "kernel void k_" engine/crates/gpu/kernels/*.metal
grep -rn "pub const KERNEL" engine/crates/gpu/src/*.rs
```

### 2.4 Names declared per module

| Module | Name constants | Lines |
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

Corresponding MSL declarations (examples):
`k_qmv.metal:356` (`k_qmv_fast_q4`), `:373` (`k_qmv_fast_q8`), `:390`
(`k_qmv_slow_q4`), `:407` (`k_qmv_slow_q8`);
`k_qmm.metal:145` (`k_qmm_q4`), `:157` (`k_qmm_q8`), `:201`
(`k_qmm_splitk_q4`), `:214` (`k_qmm_splitk_q8`), `:229`
(`k_qmm_splitk_reduce`), `:320` (`k_gather_qmm_rhs_q4`), `:333`
(`k_gather_qmm_rhs_q8`);
`k_dense.metal:92` (`dense_gemv_bn1`), `:122` (`dense_gemv_bn8`), `:228`
(`dense_steel`).

`k_qmv_wide.metal` uses a `NAME` macro to generate the four names
(`engine/crates/gpu/kernels/k_qmv_wide.metal:410`–`:411` and `:737`–`:738`).

---

## 3. Threadgroups

### 3.1 Rust constants (the authoritative place)

The threadgroup size **must** be a named `pub const` constant in the
Rust module — not a literal in the dispatch. Inventory:

| Constant | Value | File:line |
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

### 3.2 MSL constants (the second level)

Some kernels also declare the threadgroup size **inside** the MSL, so
that the Metal compiler can align the `threadgroup` memory:

| Constant | Value | File:line |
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

The MSL sizes that correspond to "4 simdgroups / 128 threads" and "5
simdgroups" are at `engine/crates/gpu/kernels/k_index.metal:164` and `:697`;
"8 simdgroups / 256 threads" at `engine/crates/gpu/kernels/k_index.metal:1128`.

### 3.3 Rule for a new kernel

1. Declare `pub const <NAME>_THREADS: usize = …;` in the Rust module.
2. If the kernel uses `threadgroup` memory, also declare the constant in the MSL with
   the same value.
3. Do **not** introduce a threadgroup size literal in the `dispatch`.
4. If the helper is shared across translation units, include it in the module's
   file-scope rename list (§1.5).

---

## 4. Table: kernel family → parity test

The "test" column is the gate that **covers** the family. "—" means the
family is exercised by a more general gate (typically the end-to-end one)
but does not have its own parity gate.

| Family | Module / MSL | Parity test | Artifact |
|---|---|---|---|
| `qmv` (q4/q8, fast/slow) | `engine/crates/gpu/src/k_qmv.rs` / `kernels/k_qmv.metal` | `engine/crates/gpu/tests/v1_qmv.rs` | `compare_V1.json` |
| `dense` (gemv bn1/bn8, steel) | `engine/crates/gpu/src/k_dense.rs` / `kernels/k_dense.metal` | `engine/crates/gpu/tests/v4a_dense.rs` | `compare_V4a.json` |
| `elem` (round/add/mul/sigmoid/silu/norm/mean) | `engine/crates/gpu/src/k_elem.rs` / `kernels/k_elem.metal` | `engine/crates/gpu/tests/v3_elem.rs` | `compare_V3.json` |
| `router` + `gather` | `engine/crates/gpu/src/k_gather.rs` / `kernels/k_gather.metal` | `engine/crates/gpu/tests/v2a_router_gather.rs` | `compare_V2a.json` |
| `moe` (block) | `engine/crates/gpu/src/blk_moe.rs` / `kernels/blk_moe.metal` | `engine/crates/gpu/tests/v2b_moe_block.rs` | `compare_V2b.json` |
| `hc` (hyper-connection) | `engine/crates/gpu/src/blk_hc.rs` / `kernels/blk_hc.metal` | `engine/crates/gpu/tests/v4b_hc_top.rs` | `compare_V4b.json` |
| | | oracle: `engine/crates/model/tests/parity_s3a_hc.rs` | — |
| `gdn` preprocessing | `engine/crates/gpu/src/k_gdn.rs` / `kernels/k_gdn_pre.metal` | `engine/crates/gpu/tests/v5a_gdn_pre.rs` | `compare_V5a.json` |
| `gdn` (block + recurrence) | `engine/crates/gpu/src/blk_gdn.rs` / `kernels/k_gdn_rec.metal` | `engine/crates/gpu/tests/v5b_gdn_block.rs` | `compare_V5b.json` |
| `ple` (gate + conv) | `engine/crates/gpu/src/blk_ple.rs` / `kernels/k_ple.metal` | `engine/crates/gpu/tests/v6_ple.rs` | `compare_V6.json` |
| `qsa` / `sdpa` (vector, 2pass, unfused, sparse) | `engine/crates/gpu/src/k_attn.rs` / `kernels/k_attn.metal` | `engine/crates/gpu/tests/v7_qsa.rs` | `compare_V7.json` |
| | | oracle: `engine/crates/model/tests/parity_s4b_qsa.rs` | — |
| `qmv_wide` (E3, BF16-activation) | `engine/crates/gpu/src/k_qmv_wide.rs` / `kernels/k_qmv_wide.metal` | `engine/crates/gpu/tests/v8a_qmv_wide.rs` | `compare_V8a.json` |
| | | E3 target: `engine/crates/gpu/tests/v11a_bench.rs` | `compare_V11a.json` |
| `qmm` (split-k) | `engine/crates/gpu/src/k_qmm.rs` / `kernels/k_qmm.metal` | `engine/crates/gpu/tests/v8b_qmm.rs` | `compare_V8b.json` |
| | | dispatch plan: `engine/crates/gpu/tests/idxc_plan.rs` | — |
| `index` (sparse indexer) | `engine/crates/gpu/src/k_index.rs` / `kernels/k_index.metal` | `engine/crates/gpu/tests/idxb_indexer.rs`, `idxb_pack.rs`, `idxb_sparse.rs` | — |
| | | oracle: `engine/crates/model/tests/idxa_indexer_parity.rs` | — |
| `fused` (V11b fusions) | `engine/crates/gpu/src/k_fused.rs` / `kernels/fused_*.metal` | `engine/crates/gpu/tests/v11b_fused.rs` | `compare_V11b.json` |
| `top` (GPU 2-pass argmax) | `engine/crates/gpu/src/blk_top.rs` / `kernels/blk_top.metal` | `engine/crates/gpu/tests/v4b_hc_top.rs` (top-head) | `compare_V4b.json` |
| | | spec identity: `engine/crates/gpu/tests/idxk_spec_identity.rs` | — |
| `prefill` (sort/combine + attention) | `engine/crates/gpu/src/prefill.rs` / `kernels/k_prefill_attn.metal` | `engine/crates/gpu/tests/v12_prefill.rs` | `compare_V12.json` |
| | | perf: `engine/crates/gpu/tests/v17_prefill.rs` | — |
| `mtp` | `engine/crates/gpu/src/mtp.rs` (inline MSL `:65`) | `engine/crates/gpu/tests/v13b_mtp.rs` | `compare_V13b.json` |
| | | oracle: `engine/crates/model/tests/parity_v13a_mtp.rs` | — |
| | | long: `engine/crates/gpu/tests/idxg_long_mtp.rs` | — |
| `verify` (speculative) | `engine/crates/gpu/src/verify.rs` (inline MSL `:111`, `:413`) | `engine/crates/gpu/tests/v14_verify.rs` | `compare_V14.json` |
| | | identity/profile: `engine/crates/gpu/tests/idxj_verify_identity.rs`, `idxj_verify_profile.rs` | — |
| `spec` (FR-spec) | `engine/crates/gpu/src/spec.rs` (inline MSL `:1139`) | `engine/crates/gpu/tests/v15_spec.rs` | `compare_V15.json` |
| `v0` (GPU infra) | `engine/crates/gpu/src/v0_infra.rs` / `kernels/v0_infra.metal` | `engine/crates/gpu/tests/v0_infra.rs` | `compare_V0b.json` |
| end to end (engine) | `engine/crates/gpu/src/metal_engine.rs` | `engine/crates/gpu/tests/v9_e2e.rs` | `compare_V9.json` |
| | | perf: `engine/crates/gpu/tests/v9_bench.rs` | `bench_V9.json` |
| | | oracle: `engine/crates/model/tests/parity_s5a_full.rs`, `parity_s5b_decode.rs` | — |

The `idxb_pack`, `idxb_sparse` and `idxc_plan` tests do **not** write a
`compare_*.json` artifact; they print the numbers to the log and use `assert!` directly
(`engine/crates/gpu/tests/idxb_pack.rs:211`–`:214`,
`engine/crates/gpu/tests/idxb_sparse.rs:131`–`:138`,
`engine/crates/gpu/tests/idxc_plan.rs:308`–`:312`).

### 4.1 CPU oracle tests (`model` crates)

| Test | Covers |
|---|---|
| `engine/crates/model/tests/parity_s1_top_head.rs` | final mixer + `lm_head` (q8, group 64) |
| `engine/crates/model/tests/parity_s3a_hc.rs` | hyper-connection |
| `engine/crates/model/tests/parity_s3b_moe.rs` | router + MoE + boundary gap |
| `engine/crates/model/tests/parity_s3d_layer0.rs` | layer 0 end to end |
| `engine/crates/model/tests/parity_s4b_qsa.rs` | dense QSA |
| `engine/crates/model/tests/parity_s4c_layers04.rs` | layers 0–4, teacher-forced and free-running |
| `engine/crates/model/tests/parity_s5a_full.rs` | 40 layers, P1/P2/P3 |
| `engine/crates/model/tests/parity_s5b_decode.rs` | incremental decode + cache + E1(b) |
| `engine/crates/model/tests/parity_v13a_mtp.rs` | MTP head |
| `engine/crates/model/tests/idxa_indexer_parity.rs` | sparse indexer |
| `engine/crates/model/tests/bf16emu_*.rs` | oracle BF16 emulation |

---

## 5. Rules a new kernel must respect

1. **Determinism**: no atomics. The `verify` MSL is compiled without `atomic_`
   and this is tested (`engine/crates/gpu/src/verify.rs:3688`–`:3691`); the
   fused kernels declare the same contract
   (`engine/crates/gpu/src/k_fused.rs:6`); prefill also requires the absence of
   `atomic_` (`engine/crates/gpu/src/prefill.rs:1759`).
2. **No implicit FMA and no fast transcendentals** where the precision recipe
   requires it: `#pragma METAL fp contract(off)`, no `fast::`, no `rsqrt`
   (`engine/crates/gpu/src/k_elem.rs:540`–`:547`).
3. **`simd_sum` tree reduction** when MLX also uses a tree
   (`engine/crates/gpu/kernels/k_qmv.metal:18`–`19`).
4. **Single RNE at the output**: only one conversion to BF16 at the end
   (`engine/crates/gpu/kernels/k_qmv.metal:20`–`21`).
5. **Amendment E6**: the explicit `fma` is a deliberate trade-off
   (`docs/reviews/2026-12-13-emenda-e6-v14-fma-tradeoff.md`); the
   `verify` kernel declares "Zero atomics. All helpers prefixed with `v14_`. Exact M=1
   FP reduction order" (`engine/crates/gpu/src/verify.rs:414`–`415`).
6. **`fp contract(off)` is per kernel**: `k_qmv.metal` does **not** have
   `#pragma METAL fp contract(off)`, and that is why MTP compiles its own
   `k_mtp_qmv_fast_q4` under the pragma to avoid "1-ULP FMA flips on MTP's g32
   QSA projections" (`engine/crates/gpu/src/mtp.rs:55`–`58`).

---

## 6. How to run the gates

```bash
# one specific gate, with artifact
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  cargo test -p gpu --release --test v1_qmv -- --nocapture

# the full suite (the ratchet target)
cargo test --workspace --release
```

Project operational rules (`AGENTS.md`):

- GPU under `lockf -k /tmp/llmh-pack.lock`, with no other GPU process.
- Serial prefill: `--test-threads=1`.
- Anchored signals in `status.txt`: `grep -qE "^[0-9-]+ [0-9:]+ <F> PASS$"`.
- No push/deploy; `docs/benchmarks/ratchet.json` only changes by owner decision.

The server protocol (with `LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`) is
in `docs/tasks/_worker_specs/TIDX-COMMON.md`.

---

## 7. References

- `engine/ARCHITECTURE.md` — codemap and runtime invariants.
- `docs/reference/numeric-conventions.md` — tolerances, precisions, E1(b).
- `docs/reference/rust-perf-conventions.md` — where the time goes; A/B.
- `docs/ADRs/006-engine-layered-runtime.md` — design authority.
- `docs/reviews/` — amendments E1…E9.
