//! V14 verify — nomes de kernel, fonte MSL e wrappers de dispatch.
//!
//! - **Camada:** kernels (fonte MSL em `verify/*.metal`, embutida com
//!   `include_str!`; o texto é byte a byte o das antigas `r#"…"#` de
//!   `verify.rs`) + wrappers finos de dispatch usados por [`super::state`].
//! - **Responsabilidade:** `KERNEL_*`, `WIDE_QMV_KERNEL_SOURCE`,
//!   `KERNEL_SOURCE`, `IDXO_KERNEL_SOURCE`, a ordem de concatenação de
//!   [`combined_kernel_source`] (semântica: não reordenar) e a escolha de
//!   layout do qmv largo.
//! - **Quem pode depender:** `verify::state` e testes de paridade; os nomes
//!   `pub` são reexportados por `crate::verify`.
//! - **Paridade:** `tests/v14_verify.rs`, `tests/idxj_verify_identity.rs`;
//!   compilação sem atômicas em `tests::verify_source_compiles_without_atomics`.

use anyhow::{Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::blk_hc::HC_EPS;
use crate::blk_ple::{self};
use crate::k_attn::{self};
use crate::k_elem::{self};
use crate::k_qmv::Qmat;
use crate::pack::GpuTensor;

// Kernel names registered in `plan::kernel_rw_mask`.
pub const KERNEL_QMV_WIDE_Q4_M2: &str = "k_verify_qmv_wide_q4_m2";
pub const KERNEL_QMV_WIDE_Q4_M3: &str = "k_verify_qmv_wide_q4_m3";
pub const KERNEL_QMV_WIDE_Q4_M4: &str = "k_verify_qmv_wide_q4_m4";
pub const KERNEL_QMV_WIDE_Q8_M2: &str = "k_verify_qmv_wide_q8_m2";
pub const KERNEL_QMV_WIDE_Q8_M3: &str = "k_verify_qmv_wide_q8_m3";
pub const KERNEL_QMV_WIDE_Q8_M4: &str = "k_verify_qmv_wide_q8_m4";
pub const KERNEL_QMV_WIDE_Q4_M2_R8: &str = "k_verify_qmv_wide_q4_m2_r8";
pub const KERNEL_QMV_WIDE_Q4_M3_R8: &str = "k_verify_qmv_wide_q4_m3_r8";
pub const KERNEL_QMV_WIDE_Q4_M4_R8: &str = "k_verify_qmv_wide_q4_m4_r8";
pub const KERNEL_QMV_WIDE_Q8_M2_R8: &str = "k_verify_qmv_wide_q8_m2_r8";
pub const KERNEL_QMV_WIDE_Q8_M3_R8: &str = "k_verify_qmv_wide_q8_m3_r8";
pub const KERNEL_QMV_WIDE_Q8_M4_R8: &str = "k_verify_qmv_wide_q8_m4_r8";
pub const KERNEL_QMV_WIDE_Q4_M2_R2: &str = "k_verify_qmv_wide_q4_m2_r2";
pub const KERNEL_QMV_WIDE_Q4_M3_R2: &str = "k_verify_qmv_wide_q4_m3_r2";
pub const KERNEL_QMV_WIDE_Q4_M4_R2: &str = "k_verify_qmv_wide_q4_m4_r2";
pub const KERNEL_QMV_WIDE_Q8_M2_R2: &str = "k_verify_qmv_wide_q8_m2_r2";
pub const KERNEL_QMV_WIDE_Q8_M3_R2: &str = "k_verify_qmv_wide_q8_m3_r2";
pub const KERNEL_QMV_WIDE_Q8_M4_R2: &str = "k_verify_qmv_wide_q8_m4_r2";
pub const KERNEL_QMV_WIDE_Q4_M2_R1: &str = "k_verify_qmv_wide_q4_m2_r1";
pub const KERNEL_QMV_WIDE_Q4_M3_R1: &str = "k_verify_qmv_wide_q4_m3_r1";
pub const KERNEL_QMV_WIDE_Q4_M4_R1: &str = "k_verify_qmv_wide_q4_m4_r1";
pub const KERNEL_QMV_WIDE_Q8_M2_R1: &str = "k_verify_qmv_wide_q8_m2_r1";
pub const KERNEL_QMV_WIDE_Q8_M3_R1: &str = "k_verify_qmv_wide_q8_m3_r1";
pub const KERNEL_QMV_WIDE_Q8_M4_R1: &str = "k_verify_qmv_wide_q8_m4_r1";
pub const KERNEL_DENSE_GEMV_BN1_M2: &str = "k_verify_dense_gemv_bn1_m2";
pub const KERNEL_DENSE_GEMV_BN1_M3: &str = "k_verify_dense_gemv_bn1_m3";
pub const KERNEL_DENSE_GEMV_BN1_M4: &str = "k_verify_dense_gemv_bn1_m4";
pub const KERNEL_HC_READ_DOWN_M2: &str = "k_verify_hc_read_down_m2";
pub const KERNEL_HC_READ_DOWN_M3: &str = "k_verify_hc_read_down_m3";
pub const KERNEL_HC_READ_DOWN_M4: &str = "k_verify_hc_read_down_m4";
pub const KERNEL_HC_READ_UP_M2: &str = "k_verify_hc_read_up_m2";
pub const KERNEL_HC_READ_UP_M3: &str = "k_verify_hc_read_up_m3";
pub const KERNEL_HC_READ_UP_M4: &str = "k_verify_hc_read_up_m4";
pub const KERNEL_GDN_PRE_CKPT: &str = "k_verify_gdn_pre_ckpt";
pub const KERNEL_GDN_RECURRENCE_CKPT: &str = "k_verify_gdn_recurrence_ckpt";
pub const KERNEL_GDN_RECURRENCE_NORM_GATE: &str = "k_verify_gdn_recurrence_norm_gate";
pub const KERNEL_GDN_NORM_GATE: &str = "k_verify_gdn_norm_gate";
pub const KERNEL_GDN_RESTORE: &str = "k_verify_gdn_restore";
pub const KERNEL_PLE_CONV1D_CKPT: &str = "k_verify_ple_conv1d_ckpt";
pub const KERNEL_ROUTER_SELECT: &str = "k_verify_router_select";
pub const KERNEL_MOE_GATE_UP_SWIGLU: &str = "k_verify_moe_gate_up_swiglu";
pub const KERNEL_MOE_DOWN: &str = "k_verify_moe_down";
pub const KERNEL_SHARED_GATE_UP_M2: &str = "k_verify_shared_gate_up_swiglu_m2";
pub const KERNEL_SHARED_GATE_UP_M3: &str = "k_verify_shared_gate_up_swiglu_m3";
pub const KERNEL_SHARED_GATE_UP_M4: &str = "k_verify_shared_gate_up_swiglu_m4";
pub const KERNEL_MOE_COMBINE: &str = "k_verify_moe_combine";

/// Wide QMV kernels compiled FIRST in `combined_kernel_source` with strict
/// FP contraction (`fp contract(off)` + explicit `fma`), matching `k_qmv.metal`
/// and the CPU oracle `mlx_emu.rs:417`.
pub const WIDE_QMV_KERNEL_SOURCE: &str = include_str!("wide_qmv.metal");

/// Batch wide QMV kernels (`M=5..16`) and AMX SGM kernels (`M=8`), kept out
/// of `combined_kernel_source` so they never perturb `M=2..4` `v14_verify` codegen.
pub const WIDE_QMV_BATCH_KERNEL_SOURCE: &str = include_str!("wide_qmv_batch.metal");

/// Batch-only V14 verify kernels (`M=5..16`, AMX SGM `M=8`, Opt 9C shared,
/// `lowreg8` MoE), kept out of `combined_kernel_source` so `VerifyState` only
/// compiles `M=2..4`.
pub const VERIFY_BATCH_KERNEL_SOURCE: &str = include_str!("verify_batch.metal");

pub const KERNEL_SOURCE: &str = concat!(
    include_str!("verify.metal"),
    include_str!("verify_hc.metal"),
    include_str!("verify_gdn_pre.metal"),
    include_str!("verify_gdn.metal"),
    include_str!("verify_ple_router.metal"),
    include_str!("verify_moe.metal"),
    include_str!("verify_moe_down.metal"),
    include_str!("verify_moe_shared.metal"),
);

/// IDXo: chained verify. Copies the `k` GPU-argmax draft tokens (one u32
/// each, in the MTP draft buffers) into rows `1..=k` of the verify token
/// buffer, so the verify command buffer can be sent before the draft ends.
pub const IDXO_KERNEL_SOURCE: &str = include_str!("idxo.metal");

pub const KERNEL_IDXO_COPY_TOKENS: &str = "k_idxo_verify_copy_tokens";

/// IDXo: chained verify (default on; `LLMH_IDXO_CHAIN=0` disables). On,
/// `VerifyState` also builds plans where the PLE-dependent suffix comes last,
/// and the greedy speculative loop sends the verify before the draft
/// finishes. Read at engine open (not on the hot path).
pub fn idxo_chain_enabled() -> bool {
    crate::config::idxo_chain()
}

/// Combined MSL library for `VerifyState` (compiled lazily on first `verify`).
/// Strictly `M=2..4` kernels — matches the `f0507cc` translation unit.
pub fn combined_kernel_source() -> String {
    let mut out = String::with_capacity(
        WIDE_QMV_KERNEL_SOURCE.len()
            + k_elem::KERNEL_SOURCE.len()
            + k_attn::KERNEL_SOURCE.len()
            + crate::k_index::KERNEL_SOURCE.len()
            + crate::blk_hc::KERNEL_SOURCE.len()
            + blk_ple::KERNEL_SOURCE.len()
            + crate::blk_top::KERNEL_SOURCE.len()
            + KERNEL_SOURCE.len()
            + IDXO_KERNEL_SOURCE.len()
            + 64,
    );
    for src in [
        WIDE_QMV_KERNEL_SOURCE,
        k_elem::KERNEL_SOURCE,
        k_attn::KERNEL_SOURCE,
        crate::k_index::KERNEL_SOURCE,
        crate::blk_hc::KERNEL_SOURCE,
        blk_ple::KERNEL_SOURCE,
        crate::blk_top::KERNEL_SOURCE,
        KERNEL_SOURCE,
        IDXO_KERNEL_SOURCE,
    ] {
        out.push_str(src);
        out.push('\n');
    }
    out
}

/// Combined MSL library for `BatchEngine` (`M=2..16`, AMX SGM `M=8`, MoE batch).
pub fn batch_combined_kernel_source() -> String {
    let mut out = combined_kernel_source();
    out.reserve(VERIFY_BATCH_KERNEL_SOURCE.len() + WIDE_QMV_BATCH_KERNEL_SOURCE.len() + 16);
    for src in [VERIFY_BATCH_KERNEL_SOURCE, WIDE_QMV_BATCH_KERNEL_SOURCE] {
        out.push('\n');
        out.push_str(src);
        out.push('\n');
    }
    out
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &combined_kernel_source())
}

#[cfg(test)]
pub fn batch_pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &batch_combined_kernel_source())
}

// --------------------------------------------------------- dispatch wrappers

fn qmv_wide_kernel(bits: u8, rows: usize, rows_per_sg: usize) -> Result<&'static str> {
    Ok(match (bits, rows, rows_per_sg) {
        (4, 2, 4) => KERNEL_QMV_WIDE_Q4_M2,
        (4, 3, 4) => KERNEL_QMV_WIDE_Q4_M3,
        (4, 4, 4) => KERNEL_QMV_WIDE_Q4_M4,
        (8, 2, 4) => KERNEL_QMV_WIDE_Q8_M2,
        (8, 3, 4) => KERNEL_QMV_WIDE_Q8_M3,
        (8, 4, 4) => KERNEL_QMV_WIDE_Q8_M4,
        (4, 2, 8) => KERNEL_QMV_WIDE_Q4_M2_R8,
        (4, 3, 8) => KERNEL_QMV_WIDE_Q4_M3_R8,
        (4, 4, 8) => KERNEL_QMV_WIDE_Q4_M4_R8,
        (8, 2, 8) => KERNEL_QMV_WIDE_Q8_M2_R8,
        (8, 3, 8) => KERNEL_QMV_WIDE_Q8_M3_R8,
        (8, 4, 8) => KERNEL_QMV_WIDE_Q8_M4_R8,
        (4, 2, 2) => KERNEL_QMV_WIDE_Q4_M2_R2,
        (4, 3, 2) => KERNEL_QMV_WIDE_Q4_M3_R2,
        (4, 4, 2) => KERNEL_QMV_WIDE_Q4_M4_R2,
        (8, 2, 2) => KERNEL_QMV_WIDE_Q8_M2_R2,
        (8, 3, 2) => KERNEL_QMV_WIDE_Q8_M3_R2,
        (8, 4, 2) => KERNEL_QMV_WIDE_Q8_M4_R2,
        (4, 2, 1) => KERNEL_QMV_WIDE_Q4_M2_R1,
        (4, 3, 1) => KERNEL_QMV_WIDE_Q4_M3_R1,
        (4, 4, 1) => KERNEL_QMV_WIDE_Q4_M4_R1,
        (8, 2, 1) => KERNEL_QMV_WIDE_Q8_M2_R1,
        (8, 3, 1) => KERNEL_QMV_WIDE_Q8_M3_R1,
        (8, 4, 1) => KERNEL_QMV_WIDE_Q8_M4_R1,
        // B=5..8 extensions for BatchEngine
        (4, 5, 4) => "k_verify_qmv_wide_q4_m5",
        (4, 6, 4) => "k_verify_qmv_wide_q4_m6",
        (4, 7, 4) => "k_verify_qmv_wide_q4_m7",
        (4, 8, 4) => "k_verify_qmv_wide_q4_m8",
        (8, 5, 4) => "k_verify_qmv_wide_q8_m5",
        (8, 6, 4) => "k_verify_qmv_wide_q8_m6",
        (8, 7, 4) => "k_verify_qmv_wide_q8_m7",
        (8, 8, 4) => "k_verify_qmv_wide_q8_m8",
        (4, 5, 8) => "k_verify_qmv_wide_q4_m5_r8",
        (4, 6, 8) => "k_verify_qmv_wide_q4_m6_r8",
        (4, 7, 8) => "k_verify_qmv_wide_q4_m7_r8",
        (4, 8, 8) => "k_verify_qmv_wide_q4_m8_r8",
        (8, 5, 8) => "k_verify_qmv_wide_q8_m5_r8",
        (8, 6, 8) => "k_verify_qmv_wide_q8_m6_r8",
        (8, 7, 8) => "k_verify_qmv_wide_q8_m7_r8",
        (8, 8, 8) => "k_verify_qmv_wide_q8_m8_r8",
        (4, 5, 2) => "k_verify_qmv_wide_q4_m5_r2",
        (4, 6, 2) => "k_verify_qmv_wide_q4_m6_r2",
        (4, 7, 2) => "k_verify_qmv_wide_q4_m7_r2",
        (4, 8, 2) => "k_verify_qmv_wide_q4_m8_r2",
        (8, 5, 2) => "k_verify_qmv_wide_q8_m5_r2",
        (8, 6, 2) => "k_verify_qmv_wide_q8_m6_r2",
        (8, 7, 2) => "k_verify_qmv_wide_q8_m7_r2",
        (8, 8, 2) => "k_verify_qmv_wide_q8_m8_r2",
        (4, 5, 1) => "k_verify_qmv_wide_q4_m5_r1",
        (4, 6, 1) => "k_verify_qmv_wide_q4_m6_r1",
        (4, 7, 1) => "k_verify_qmv_wide_q4_m7_r1",
        (4, 8, 1) => "k_verify_qmv_wide_q4_m8_r1",
        (8, 5, 1) => "k_verify_qmv_wide_q8_m5_r1",
        (8, 6, 1) => "k_verify_qmv_wide_q8_m6_r1",
        (8, 7, 1) => "k_verify_qmv_wide_q8_m7_r1",
        (8, 8, 1) => "k_verify_qmv_wide_q8_m8_r1",
        // B=9..16 extensions for BatchEngine packed spec (B=4 x K=4 = 16)
        (4, 9, 4) => "k_verify_qmv_wide_q4_m9",
        (4, 10, 4) => "k_verify_qmv_wide_q4_m10",
        (4, 11, 4) => "k_verify_qmv_wide_q4_m11",
        (4, 12, 4) => "k_verify_qmv_wide_q4_m12",
        (4, 13, 4) => "k_verify_qmv_wide_q4_m13",
        (4, 14, 4) => "k_verify_qmv_wide_q4_m14",
        (4, 15, 4) => "k_verify_qmv_wide_q4_m15",
        (4, 16, 4) => "k_verify_qmv_wide_q4_m16",
        (8, 9, 4) => "k_verify_qmv_wide_q8_m9",
        (8, 10, 4) => "k_verify_qmv_wide_q8_m10",
        (8, 11, 4) => "k_verify_qmv_wide_q8_m11",
        (8, 12, 4) => "k_verify_qmv_wide_q8_m12",
        (8, 13, 4) => "k_verify_qmv_wide_q8_m13",
        (8, 14, 4) => "k_verify_qmv_wide_q8_m14",
        (8, 15, 4) => "k_verify_qmv_wide_q8_m15",
        (8, 16, 4) => "k_verify_qmv_wide_q8_m16",
        (4, 9, 8) => "k_verify_qmv_wide_q4_m9_r8",
        (4, 10, 8) => "k_verify_qmv_wide_q4_m10_r8",
        (4, 11, 8) => "k_verify_qmv_wide_q4_m11_r8",
        (4, 12, 8) => "k_verify_qmv_wide_q4_m12_r8",
        (4, 13, 8) => "k_verify_qmv_wide_q4_m13_r8",
        (4, 14, 8) => "k_verify_qmv_wide_q4_m14_r8",
        (4, 15, 8) => "k_verify_qmv_wide_q4_m15_r8",
        (4, 16, 8) => "k_verify_qmv_wide_q4_m16_r8",
        (8, 9, 8) => "k_verify_qmv_wide_q8_m9_r8",
        (8, 10, 8) => "k_verify_qmv_wide_q8_m10_r8",
        (8, 11, 8) => "k_verify_qmv_wide_q8_m11_r8",
        (8, 12, 8) => "k_verify_qmv_wide_q8_m12_r8",
        (8, 13, 8) => "k_verify_qmv_wide_q8_m13_r8",
        (8, 14, 8) => "k_verify_qmv_wide_q8_m14_r8",
        (8, 15, 8) => "k_verify_qmv_wide_q8_m15_r8",
        (8, 16, 8) => "k_verify_qmv_wide_q8_m16_r8",
        (4, 9, 2) => "k_verify_qmv_wide_q4_m9_r2",
        (4, 10, 2) => "k_verify_qmv_wide_q4_m10_r2",
        (4, 11, 2) => "k_verify_qmv_wide_q4_m11_r2",
        (4, 12, 2) => "k_verify_qmv_wide_q4_m12_r2",
        (4, 13, 2) => "k_verify_qmv_wide_q4_m13_r2",
        (4, 14, 2) => "k_verify_qmv_wide_q4_m14_r2",
        (4, 15, 2) => "k_verify_qmv_wide_q4_m15_r2",
        (4, 16, 2) => "k_verify_qmv_wide_q4_m16_r2",
        (8, 9, 2) => "k_verify_qmv_wide_q8_m9_r2",
        (8, 10, 2) => "k_verify_qmv_wide_q8_m10_r2",
        (8, 11, 2) => "k_verify_qmv_wide_q8_m11_r2",
        (8, 12, 2) => "k_verify_qmv_wide_q8_m12_r2",
        (8, 13, 2) => "k_verify_qmv_wide_q8_m13_r2",
        (8, 14, 2) => "k_verify_qmv_wide_q8_m14_r2",
        (8, 15, 2) => "k_verify_qmv_wide_q8_m15_r2",
        (8, 16, 2) => "k_verify_qmv_wide_q8_m16_r2",
        (4, 9, 1) => "k_verify_qmv_wide_q4_m9_r1",
        (4, 10, 1) => "k_verify_qmv_wide_q4_m10_r1",
        (4, 11, 1) => "k_verify_qmv_wide_q4_m11_r1",
        (4, 12, 1) => "k_verify_qmv_wide_q4_m12_r1",
        (4, 13, 1) => "k_verify_qmv_wide_q4_m13_r1",
        (4, 14, 1) => "k_verify_qmv_wide_q4_m14_r1",
        (4, 15, 1) => "k_verify_qmv_wide_q4_m15_r1",
        (4, 16, 1) => "k_verify_qmv_wide_q4_m16_r1",
        (8, 9, 1) => "k_verify_qmv_wide_q8_m9_r1",
        (8, 10, 1) => "k_verify_qmv_wide_q8_m10_r1",
        (8, 11, 1) => "k_verify_qmv_wide_q8_m11_r1",
        (8, 12, 1) => "k_verify_qmv_wide_q8_m12_r1",
        (8, 13, 1) => "k_verify_qmv_wide_q8_m13_r1",
        (8, 14, 1) => "k_verify_qmv_wide_q8_m14_r1",
        (8, 15, 1) => "k_verify_qmv_wide_q8_m15_r1",
        (8, 16, 1) => "k_verify_qmv_wide_q8_m16_r1",
        _ => anyhow::bail!(
            "verify qmv_wide unsupported bits={bits} rows={rows} rows_per_sg={rows_per_sg}"
        ),
    })
}

/// IDXj: output rows per simdgroup for a wide QMV of `out` rows.
///
/// The M=4 layout leaves small/medium projections latency-bound (few
/// simdgroups, each looping over all of K for 4 rows x `rows` vectors). Fewer
/// rows per simdgroup only spreads output rows over more simdgroups; every
/// row keeps the exact same per-lane accumulation and `simd_sum`.
/// `LLMH_VERIFY_QMV_RPS={1,2,4}` forces one layout (A/B).
fn qmv_wide_rows_per_sg(bits: u8, input: usize, out: usize, rows: usize) -> usize {
    match std::env::var("LLMH_VERIFY_QMV_RPS").as_deref() {
        Ok("1") => return 1,
        Ok("2") => return 2,
        Ok("4") => return 4,
        Ok("8") => return 8,
        Ok("q4_8") if bits == 4 && out > 1024 => return 8,
        _ => {}
    }
    // Measured per shape (IDXj, r = 3, isolated replay): small outputs are
    // latency-bound and want 1 row/simdgroup; 4-bit rows are ALU-heavy (x
    // preparation is repeated per simdgroup), so large 4-bit outputs keep 4.
    // Opt 10B (q8_m8_microbench, bit-exact): for rows >= 5, RPS=2 beats RPS=4
    // on all 3 Qwen4 Q8 shapes (4096x2048: 69.6 vs 74.9us, 2048x8192: 119.2 vs
    // 140.3us -15.0%, 512x2048: 14.7 vs 16.6us -11.4%).
    match bits {
        4 if out > 1024 => 4,
        4 => 1,
        _ if out <= 1024 => 1,
        _ if rows >= 5 && out <= 8192 => 2,
        _ if input >= 4096 && out <= 4096 => 2,
        _ => 4,
    }
}

fn q8_sgm_mode() -> &'static str {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    MODE.get_or_init(|| std::env::var("LLMH_Q8_SGM").unwrap_or_else(|_| "lm_head".to_string()))
}

fn q4_sgm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LLMH_Q4_SGM")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

pub(crate) fn dispatch_qmv_wide(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    ensure!(
        mat.is_fast(),
        "verify qmv_wide requires fast matrix {}",
        mat.weight.name
    );
    // Split rows > 8 into proven 2..=8 slices (e.g. 9 -> 7+2, 12 -> 8+4, 16 -> 8+8).
    // Root cause (verified synthetically): Apple Metal miscompiles
    // `v14_qmv_wide_q4_impl<VECS, ROWS_PER_SG=1>` for `VECS >= 9`
    // (m9_r1 max_abs=25.06, m12_r1=15.25, m16_r1=14.08), whereas `m8_r1`,
    // `m9_r4`, and `m16_r4` are 0.000000 bit-exact. Splitting also unlocks
    // AMX `k_verify_qmv_q8_sgm_m8` on lm_head for both halves of B=16.
    if rows > 8 {
        let first = if rows == 9 { 7 } else { 8 };
        let second = rows - first;
        let mut x0 = x.clone();
        x0.rebind(x.offset(), first * mat.input, 4);
        let mut y0 = y.clone();
        y0.rebind(y.offset(), first * mat.out, 4);
        dispatch_qmv_wide(rec, mat, &x0, &y0, first)?;
        let mut x1 = x.clone();
        x1.rebind(x.offset() + first * mat.input * 4, second * mat.input, 4);
        let mut y1 = y.clone();
        y1.rebind(y.offset() + first * mat.out * 4, second * mat.out, 4);
        return dispatch_qmv_wide(rec, mat, &x1, &y1, second);
    }
    if rows == 8 && mat.group_size == 64 && mat.input % 64 == 0 {
        let sgm_kernel = if mat.bits == 8 {
            match q8_sgm_mode() {
                "all" if mat.out >= 1024 => Some("k_verify_qmv_q8_sgm_m8"),
                "ge2048" if mat.out >= 2048 => Some("k_verify_qmv_q8_sgm_m8"),
                "lm_head" if mat.out >= 16384 => Some("k_verify_qmv_q8_sgm_m8"),
                _ => None,
            }
        } else if mat.bits == 4 && mat.out > 4096 && q4_sgm_enabled() {
            Some("k_verify_qmv_q4_sgm_m8")
        } else {
            None
        };
        if let Some(kernel) = sgm_kernel {
            return rec.dispatch(
                &PipelineKey::new(kernel),
                &[
                    (x.buffer(), x.offset()),
                    (mat.weight.buffer(), mat.weight.offset),
                    (mat.scales.buffer(), mat.scales.offset),
                    (mat.biases.buffer(), mat.biases.offset),
                    (y.buffer(), y.offset()),
                ],
                &[mat.input as u32, mat.out as u32, mat.group_size as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: mat.out.div_ceil(16),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            );
        }
    }
    let rows_per_sg = qmv_wide_rows_per_sg(mat.bits, mat.input, mat.out, rows);
    let kernel = qmv_wide_kernel(mat.bits, rows, rows_per_sg)?;
    let rows_per_tg = 2 * rows_per_sg;
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        5,
        DispatchShape {
            threadgroups: MTLSize {
                width: 1,
                height: mat.out.div_ceil(rows_per_tg),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        },
    )
}

pub(crate) fn dispatch_dense_gemv_bn1(
    rec: &mut Recorder<'_>,
    w: &GpuTensor,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let kernel = match rows {
        2 => KERNEL_DENSE_GEMV_BN1_M2,
        3 => KERNEL_DENSE_GEMV_BN1_M3,
        4 => KERNEL_DENSE_GEMV_BN1_M4,
        5 => "k_verify_dense_gemv_bn1_m5",
        6 => "k_verify_dense_gemv_bn1_m6",
        7 => "k_verify_dense_gemv_bn1_m7",
        8 => "k_verify_dense_gemv_bn1_m8",
        9 => "k_verify_dense_gemv_bn1_m9",
        10 => "k_verify_dense_gemv_bn1_m10",
        11 => "k_verify_dense_gemv_bn1_m11",
        12 => "k_verify_dense_gemv_bn1_m12",
        13 => "k_verify_dense_gemv_bn1_m13",
        14 => "k_verify_dense_gemv_bn1_m14",
        15 => "k_verify_dense_gemv_bn1_m15",
        16 => "k_verify_dense_gemv_bn1_m16",
        _ => anyhow::bail!("verify dense_gemv_bn1 unsupported rows={rows}"),
    };
    let out = w.shape[0];
    let k = w.shape[1];
    let rows_per_tg = crate::k_dense::gemv_rows_per_threadgroup(out);
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (w.buffer(), w.offset),
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
        ],
        &[k as u32, out as u32, rows_per_tg as u32],
        3,
        DispatchShape::linear(out.div_ceil(rows_per_tg), rows_per_tg * 32),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_hc_read(
    rec: &mut Recorder<'_>,
    norm_w: &GpuTensor,
    down_w: &GpuTensor,
    up_w: &GpuTensor,
    inject_w: Option<&GpuTensor>,
    hyper: &BufView,
    mix: &BufView,
    inject_out: &BufView,
    rms_scratch: &BufView,
    mixed_out: &BufView,
    rows: usize,
) -> Result<()> {
    let (down_kernel, up_kernel) = match rows {
        2 => (KERNEL_HC_READ_DOWN_M2, KERNEL_HC_READ_UP_M2),
        3 => (KERNEL_HC_READ_DOWN_M3, KERNEL_HC_READ_UP_M3),
        4 => (KERNEL_HC_READ_DOWN_M4, KERNEL_HC_READ_UP_M4),
        5 => ("k_verify_hc_read_down_m5", "k_verify_hc_read_up_m5"),
        6 => ("k_verify_hc_read_down_m6", "k_verify_hc_read_up_m6"),
        7 => ("k_verify_hc_read_down_m7", "k_verify_hc_read_up_m7"),
        8 => ("k_verify_hc_read_down_m8", "k_verify_hc_read_up_m8"),
        9 => ("k_verify_hc_read_down_m9", "k_verify_hc_read_up_m9"),
        10 => ("k_verify_hc_read_down_m10", "k_verify_hc_read_up_m10"),
        11 => ("k_verify_hc_read_down_m11", "k_verify_hc_read_up_m11"),
        12 => ("k_verify_hc_read_down_m12", "k_verify_hc_read_up_m12"),
        13 => ("k_verify_hc_read_down_m13", "k_verify_hc_read_up_m13"),
        14 => ("k_verify_hc_read_down_m14", "k_verify_hc_read_up_m14"),
        15 => ("k_verify_hc_read_down_m15", "k_verify_hc_read_up_m15"),
        16 => ("k_verify_hc_read_down_m16", "k_verify_hc_read_up_m16"),
        _ => anyhow::bail!("verify hc_read unsupported rows={rows}"),
    };
    let has_inject = inject_w.is_some();
    let inj_tensor = inject_w.unwrap_or(down_w);
    let total_rows = if has_inject { 260usize } else { 256usize };
    rec.dispatch(
        &PipelineKey::new(down_kernel),
        &[
            (hyper.buffer(), hyper.offset()),
            (norm_w.buffer(), norm_w.offset),
            (down_w.buffer(), down_w.offset),
            (inj_tensor.buffer(), inj_tensor.offset),
            (mix.buffer(), mix.offset()),
            (inject_out.buffer(), inject_out.offset()),
            (rms_scratch.buffer(), rms_scratch.offset()),
        ],
        &[HC_EPS.to_bits(), u32::from(has_inject)],
        7,
        DispatchShape::linear(total_rows.div_ceil(2), 256),
    )?;
    rec.memory_barrier()?;
    rec.dispatch(
        &PipelineKey::new(up_kernel),
        &[
            (mix.buffer(), mix.offset()),
            (up_w.buffer(), up_w.offset),
            (hyper.buffer(), hyper.offset()),
            (norm_w.buffer(), norm_w.offset),
            (rms_scratch.buffer(), rms_scratch.offset()),
            (mixed_out.buffer(), mixed_out.offset()),
        ],
        &[],
        6,
        DispatchShape::linear(256, 256),
    )
}

/// `LLMH_HC_SGM`: AMX BF16 HC read (`k_batch_hc_norm_m8` + `down_sgm_m8` +
/// `up_sgm_m8`) for `rows == 8`. Default ON; `0`/`false`/`off`/`no` disables.
pub(crate) fn hc_sgm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LLMH_HC_SGM")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_hc_read_sgm_m8(
    rec: &mut Recorder<'_>,
    norm_w: &GpuTensor,
    down_w: &GpuTensor,
    up_w: &GpuTensor,
    inject_w: Option<&GpuTensor>,
    hyper: &BufView,
    normed_t: &BufView,
    mix: &BufView,
    inject_out: &BufView,
    rms_scratch: &BufView,
    mixed_out: &BufView,
) -> Result<()> {
    let has_inject = inject_w.is_some();
    let inj_tensor = inject_w.unwrap_or(down_w);
    let total_rows = if has_inject { 260usize } else { 256usize };
    rec.dispatch(
        &PipelineKey::new("k_batch_hc_norm_m8"),
        &[
            (hyper.buffer(), hyper.offset()),
            (norm_w.buffer(), norm_w.offset),
            (normed_t.buffer(), normed_t.offset()),
            (rms_scratch.buffer(), rms_scratch.offset()),
        ],
        &[HC_EPS.to_bits()],
        4,
        DispatchShape::linear(32, 256),
    )?;
    rec.memory_barrier()?;
    rec.dispatch(
        &PipelineKey::new("k_verify_hc_read_down_sgm_m8"),
        &[
            (normed_t.buffer(), normed_t.offset()),
            (down_w.buffer(), down_w.offset),
            (inj_tensor.buffer(), inj_tensor.offset),
            (mix.buffer(), mix.offset()),
            (inject_out.buffer(), inject_out.offset()),
        ],
        &[u32::from(has_inject)],
        5,
        DispatchShape::linear(total_rows.div_ceil(8), 256),
    )?;
    rec.memory_barrier()?;
    rec.dispatch(
        &PipelineKey::new("k_verify_hc_read_up_sgm_m8"),
        &[
            (mix.buffer(), mix.offset()),
            (up_w.buffer(), up_w.offset),
            (normed_t.buffer(), normed_t.offset()),
            (mixed_out.buffer(), mixed_out.offset()),
        ],
        &[],
        4,
        DispatchShape::linear(32, 256),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_source_compiles_without_atomics() -> Result<()> {
        assert!(!WIDE_QMV_KERNEL_SOURCE.contains("atomic_"));
        assert!(!KERNEL_SOURCE.contains("atomic_"));
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                eprintln!("skip: no Metal device ({err})");
                return Ok(());
            }
        };
        let cache = pipeline_cache(&ctx)?;
        for name in [
            KERNEL_QMV_WIDE_Q4_M2,
            KERNEL_QMV_WIDE_Q4_M3,
            KERNEL_QMV_WIDE_Q4_M4,
            KERNEL_QMV_WIDE_Q8_M2,
            KERNEL_QMV_WIDE_Q8_M3,
            KERNEL_QMV_WIDE_Q8_M4,
            KERNEL_DENSE_GEMV_BN1_M3,
            KERNEL_HC_READ_DOWN_M3,
            KERNEL_HC_READ_UP_M3,
            KERNEL_GDN_PRE_CKPT,
            KERNEL_GDN_RECURRENCE_CKPT,
            KERNEL_GDN_RECURRENCE_NORM_GATE,
            KERNEL_GDN_NORM_GATE,
            KERNEL_GDN_RESTORE,
            KERNEL_PLE_CONV1D_CKPT,
            KERNEL_ROUTER_SELECT,
            KERNEL_MOE_GATE_UP_SWIGLU,
            KERNEL_MOE_DOWN,
            KERNEL_SHARED_GATE_UP_M3,
            KERNEL_MOE_COMBINE,
        ] {
            cache.get(&PipelineKey::new(name))?;
        }
        Ok(())
    }

    #[test]
    fn q4_sgm_m8_matches_wide_q4_m8() -> Result<()> {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return Ok(()),
        };
        let cache = batch_pipeline_cache(&ctx)?;
        let gs = 64usize;
        for (k, out) in [(2048usize, 4096usize), (2048usize, 8192usize)] {
            let words_per_row = k / 8;
            let groups_per_row = k / gs;
            let mut a = crate::arena::Arena::new(&ctx.device);
            let mut x = a.alloc_f32(8 * k)?;
            for (i, v) in x.as_f32_mut().iter_mut().enumerate() {
                *v = (((i % 251) as f32) - 125.0) * 0.008;
            }
            let mut w = a.alloc(out * words_per_row, crate::arena::ElementType::U32)?;
            for (i, b) in w.as_bytes_mut().chunks_exact_mut(4).enumerate() {
                let v = (i as u32).wrapping_mul(0x9E37_79B9) ^ ((i as u32) << 11);
                b.copy_from_slice(&v.to_le_bytes());
            }
            let s_bits = half::bf16::from_f32(0.05).to_bits() as u32;
            let b_bits = half::bf16::from_f32(-0.02).to_bits() as u32;
            let mut sc = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
            let mut bi = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
            for b in sc.as_bytes_mut().chunks_exact_mut(4) {
                b.copy_from_slice(&(s_bits | (s_bits << 16)).to_le_bytes());
            }
            for b in bi.as_bytes_mut().chunks_exact_mut(4) {
                b.copy_from_slice(&(b_bits | (b_bits << 16)).to_le_bytes());
            }
            let y_ref = a.alloc_f32(8 * out)?;
            let y_sgm = a.alloc_f32(8 * out)?;

            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new("k_verify_qmv_wide_q4_m8"),
                &[
                    (x.buffer(), x.offset()),
                    (w.buffer(), w.offset()),
                    (sc.buffer(), sc.offset()),
                    (bi.buffer(), bi.offset()),
                    (y_ref.buffer(), y_ref.offset()),
                ],
                &[k as u32, out as u32, gs as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: out.div_ceil(8),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.dispatch(
                &PipelineKey::new("k_verify_qmv_q4_sgm_m8"),
                &[
                    (x.buffer(), x.offset()),
                    (w.buffer(), w.offset()),
                    (sc.buffer(), sc.offset()),
                    (bi.buffer(), bi.offset()),
                    (y_sgm.buffer(), y_sgm.offset()),
                ],
                &[k as u32, out as u32, gs as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: out.div_ceil(16),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.commit_and_wait()?;

            // Compare every element of both kernels against the exact f64 oracle
            // (using BF16-rounded inputs, exact integers 0..15, BF16 scale/bias).
            let sc_f64 = half::bf16::from_f32(0.05).to_f64();
            let bi_f64 = half::bf16::from_f32(-0.02).to_f64();
            let x_bf: Vec<f64> = x
                .as_f32()
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_f64())
                .collect();
            let mut max_err_sgm = 0.0f64;
            let mut max_err_ref = 0.0f64;
            let mut max_abs_diff = 0.0f32;
            let mut max_ulp_vs_f64 = 0u32;
            let mut exact = 0usize;
            for rv in 0..8usize {
                for ro in 0..out {
                    let mut ref64 = 0.0f64;
                    for grp in 0..groups_per_row {
                        let mut gdot = 0.0f64;
                        let mut gsum = 0.0f64;
                        for i in 0..gs {
                            let col = grp * gs + i;
                            let xv = x_bf[rv * k + col];
                            let w_idx = ro * words_per_row + col / 8;
                            let word = u32::from_le_bytes(
                                w.as_bytes()[w_idx * 4..w_idx * 4 + 4].try_into().unwrap(),
                            );
                            let q = ((word >> ((col % 8) * 4)) & 0xF) as f64;
                            gdot += xv * q;
                            gsum += xv;
                        }
                        ref64 += sc_f64 * gdot + bi_f64 * gsum;
                    }
                    let idx = rv * out + ro;
                    let r = y_ref.as_f32()[idx];
                    let g = y_sgm.as_f32()[idx];
                    assert!(g.is_finite(), "non-finite output in q4_sgm_m8");
                    if r.to_bits() == g.to_bits() {
                        exact += 1;
                    }
                    max_abs_diff = max_abs_diff.max((r - g).abs());
                    max_err_sgm = max_err_sgm.max((g as f64 - ref64).abs());
                    max_err_ref = max_err_ref.max((r as f64 - ref64).abs());
                    let ref_bf16 = half::bf16::from_f64(ref64).to_f32();
                    if ref_bf16.abs() >= 1e-2 {
                        let key = |v: f32| {
                            let bits = (v.to_bits() >> 16) as i32;
                            if bits & 0x8000 != 0 {
                                -(bits & 0x7FFF)
                            } else {
                                bits
                            }
                        };
                        max_ulp_vs_f64 =
                            max_ulp_vs_f64.max((key(g) - key(ref_bf16)).unsigned_abs());
                    }
                }
            }
            eprintln!(
                "q4_sgm_m8 k={k} out={out}: exact_vs_wide={exact}/{} max_abs_diff={max_abs_diff:.6} max_err_sgm={max_err_sgm:.6} max_err_ref={max_err_ref:.6} max_ulp_vs_f64={max_ulp_vs_f64}",
                y_ref.as_f32().len()
            );
            assert!(
                max_ulp_vs_f64 <= 1 && max_err_sgm <= max_err_ref + 1e-3,
                "q4_sgm_m8 oracle fail: max_ulp_vs_f64={max_ulp_vs_f64} err_sgm={max_err_sgm} err_ref={max_err_ref}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU micro-bench: requires idle AC machine and pack lock"]
    fn q4_m8_microbench() -> Result<()> {
        let ctx = MetalContext::new()?;
        let cache = batch_pipeline_cache(&ctx)?;
        let gs = 64usize;
        let run_bench = |name: &str,
                         kernel: &str,
                         k: usize,
                         out: usize,
                         bits: usize,
                         rows_per_tg: usize,
                         iters: usize|
         -> Result<f64> {
            let words_per_row = k / (32 / bits);
            let groups_per_row = k / gs;
            let mut a = crate::arena::Arena::new(&ctx.device);
            let mut x = a.alloc_f32(8 * k)?;
            for (i, v) in x.as_f32_mut().iter_mut().enumerate() {
                *v = (((i % 251) as f32) - 125.0) * 0.008;
            }
            let mut w = a.alloc(out * words_per_row, crate::arena::ElementType::U32)?;
            for (i, b) in w.as_bytes_mut().chunks_exact_mut(4).enumerate() {
                b.copy_from_slice(&((i as u32).wrapping_mul(0x9E37_79B9)).to_le_bytes());
            }
            let mut sc = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
            let mut bi = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
            let s_bits = half::bf16::from_f32(0.05).to_bits() as u32;
            let b_bits = half::bf16::from_f32(-0.02).to_bits() as u32;
            for b in sc.as_bytes_mut().chunks_exact_mut(4) {
                b.copy_from_slice(&(s_bits | (s_bits << 16)).to_le_bytes());
            }
            for b in bi.as_bytes_mut().chunks_exact_mut(4) {
                b.copy_from_slice(&(b_bits | (b_bits << 16)).to_le_bytes());
            }
            let y = a.alloc_f32(8 * out)?;
            let shape = DispatchShape {
                threadgroups: MTLSize {
                    width: 1,
                    height: out.div_ceil(rows_per_tg),
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            };
            let run = |n: usize| -> Result<f64> {
                let mut rec = Recorder::new(&ctx, &cache);
                rec.begin_step()?;
                for _ in 0..n {
                    rec.dispatch(
                        &PipelineKey::new(kernel),
                        &[
                            (x.buffer(), x.offset()),
                            (w.buffer(), w.offset()),
                            (sc.buffer(), sc.offset()),
                            (bi.buffer(), bi.offset()),
                            (y.buffer(), y.offset()),
                        ],
                        &[k as u32, out as u32, gs as u32],
                        5,
                        shape,
                    )?;
                }
                rec.commit_and_wait()?;
                Ok(rec.gpu_seconds().unwrap_or(0.0) * 1e6 / n as f64)
            };
            run(5)?;
            let us = run(iters)?;
            eprintln!("{name:28} K={k:4} out={out:6}: {us:7.1} us/call");
            Ok(us)
        };

        for (k, out) in [(2048usize, 8192usize), (2048usize, 4096usize)] {
            let t_r4 = run_bench(
                "wide_q4_m8 (RPS=4)",
                "k_verify_qmv_wide_q4_m8",
                k,
                out,
                4,
                8,
                50,
            )?;
            let t_r2 = run_bench(
                "wide_q4_m8_r2 (RPS=2)",
                "k_verify_qmv_wide_q4_m8_r2",
                k,
                out,
                4,
                4,
                50,
            )?;
            let t_sgm = run_bench(
                "q4_sgm_m8 (AMX)",
                "k_verify_qmv_q4_sgm_m8",
                k,
                out,
                4,
                16,
                50,
            )?;
            eprintln!(
                "  -> ratio r2/r4={:.3}  sgm/r4={:.3}  sgm/r2={:.3}",
                t_r2 / t_r4,
                t_sgm / t_r4,
                t_sgm / t_r2
            );
        }
        let t_q8_w = run_bench(
            "wide_q8_m8 (RPS=4)",
            "k_verify_qmv_wide_q8_m8",
            2048,
            151936,
            8,
            8,
            20,
        )?;
        let t_q8_s = run_bench(
            "q8_sgm_m8 (AMX 1-bar)",
            "k_verify_qmv_q8_sgm_m8",
            2048,
            151936,
            8,
            16,
            20,
        )?;
        eprintln!("  -> lm_head q8_sgm/wide={:.3}", t_q8_s / t_q8_w);
        Ok(())
    }

    #[test]
    fn hc_sgm_m8_matches_hc_m8() -> Result<()> {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return Ok(()),
        };
        let cache = batch_pipeline_cache(&ctx)?;
        let (rows, streams, hidden, lowrank) = (8usize, 4usize, 2048usize, 256usize);
        let flat = streams * hidden;
        let mut a = crate::arena::Arena::new(&ctx.device);
        let mut hyper = a.alloc_f32(rows * flat)?;
        for (i, v) in hyper.as_f32_mut().iter_mut().enumerate() {
            *v = (((i % 251) as f32) - 125.0) * 0.01;
        }
        let fill_bf16 = |buf: &mut crate::arena::BufView, scale: f32, seed: u32| {
            for (i, b) in buf.as_bytes_mut().chunks_exact_mut(2).enumerate() {
                let x = ((((i as u32).wrapping_mul(seed)) % 199) as f32 - 99.0) * scale;
                b.copy_from_slice(&half::bf16::from_f32(x).to_bits().to_le_bytes());
            }
        };
        let mut norm_w = a.alloc_bf16(flat)?;
        let mut down_w = a.alloc_bf16(lowrank * flat)?;
        let mut inj_w = a.alloc_bf16(streams * flat)?;
        let mut up_w = a.alloc_bf16(flat * lowrank)?;
        fill_bf16(&mut norm_w, 0.01, 2654435761);
        fill_bf16(&mut down_w, 0.002, 2246822519);
        fill_bf16(&mut inj_w, 0.002, 3266489917);
        fill_bf16(&mut up_w, 0.005, 668265263);

        let mix_ref = a.alloc_f32(rows * lowrank)?;
        let inj_ref = a.alloc_f32(rows * streams)?;
        let rms_ref = a.alloc_f32(rows * streams)?;
        let out_ref = a.alloc_f32(rows * hidden)?;

        let normed_t = a.alloc_bf16(rows * flat)?;
        let mix_sgm = a.alloc_f32(rows * lowrank)?;
        let inj_sgm = a.alloc_f32(rows * streams)?;
        let rms_sgm = a.alloc_f32(rows * streams)?;
        let out_sgm = a.alloc_f32(rows * hidden)?;

        let bf16_ulp = |r: f32, g: f32| -> u32 {
            let key = |v: f32| {
                let bits = (v.to_bits() >> 16) as i32;
                if bits & 0x8000 != 0 {
                    -(bits & 0x7FFF)
                } else {
                    bits
                }
            };
            (key(r) - key(g)).unsigned_abs()
        };

        for has_inject in [true, false] {
            let total_rows = if has_inject {
                lowrank + streams
            } else {
                lowrank
            };
            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new("k_verify_hc_read_down_m8"),
                &[
                    (hyper.buffer(), hyper.offset()),
                    (norm_w.buffer(), norm_w.offset()),
                    (down_w.buffer(), down_w.offset()),
                    (inj_w.buffer(), inj_w.offset()),
                    (mix_ref.buffer(), mix_ref.offset()),
                    (inj_ref.buffer(), inj_ref.offset()),
                    (rms_ref.buffer(), rms_ref.offset()),
                ],
                &[HC_EPS.to_bits(), u32::from(has_inject)],
                7,
                DispatchShape::linear(total_rows.div_ceil(2), 256),
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_verify_hc_read_up_m8"),
                &[
                    (mix_ref.buffer(), mix_ref.offset()),
                    (up_w.buffer(), up_w.offset()),
                    (hyper.buffer(), hyper.offset()),
                    (norm_w.buffer(), norm_w.offset()),
                    (rms_ref.buffer(), rms_ref.offset()),
                    (out_ref.buffer(), out_ref.offset()),
                ],
                &[],
                6,
                DispatchShape::linear(256, 256),
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_batch_hc_norm_m8"),
                &[
                    (hyper.buffer(), hyper.offset()),
                    (norm_w.buffer(), norm_w.offset()),
                    (normed_t.buffer(), normed_t.offset()),
                    (rms_sgm.buffer(), rms_sgm.offset()),
                ],
                &[HC_EPS.to_bits()],
                4,
                DispatchShape::linear(32, 256),
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_verify_hc_read_down_sgm_m8"),
                &[
                    (normed_t.buffer(), normed_t.offset()),
                    (down_w.buffer(), down_w.offset()),
                    (inj_w.buffer(), inj_w.offset()),
                    (mix_sgm.buffer(), mix_sgm.offset()),
                    (inj_sgm.buffer(), inj_sgm.offset()),
                ],
                &[u32::from(has_inject)],
                5,
                DispatchShape::linear(total_rows.div_ceil(8), 256),
            )?;
            rec.memory_barrier()?;
            rec.dispatch(
                &PipelineKey::new("k_verify_hc_read_up_sgm_m8"),
                &[
                    (mix_sgm.buffer(), mix_sgm.offset()),
                    (up_w.buffer(), up_w.offset()),
                    (normed_t.buffer(), normed_t.offset()),
                    (out_sgm.buffer(), out_sgm.offset()),
                ],
                &[],
                4,
                DispatchShape::linear(32, 256),
            )?;
            rec.commit_and_wait()?;

            assert_eq!(
                rms_ref.as_f32(),
                rms_sgm.as_f32(),
                "rms mismatch has_inject={has_inject}"
            );
            let check = |label: &str, r: &[f32], g: &[f32]| {
                let mut max_abs = 0.0f32;
                let mut max_mag = 0.0f32;
                let mut max_ulp = 0u32;
                for (&rv, &gv) in r.iter().zip(g) {
                    assert!(gv.is_finite(), "non-finite {label} has_inject={has_inject}");
                    max_abs = max_abs.max((rv - gv).abs());
                    max_mag = max_mag.max(rv.abs());
                    if rv.abs() >= 1e-1 {
                        max_ulp = max_ulp.max(bf16_ulp(rv, gv));
                    }
                }
                eprintln!(
                    "hc_sgm_m8 {label} has_inject={has_inject}: max_abs={max_abs:.6} max_mag={max_mag:.4} max_ulp(|r|>=1e-1)={max_ulp}"
                );
                assert!(
                    max_abs <= 2e-3 && max_ulp <= 1,
                    "hc_sgm_m8 {label} fail: max_abs={max_abs} max_ulp={max_ulp}"
                );
            };
            check("mix", mix_ref.as_f32(), mix_sgm.as_f32());
            if has_inject {
                check("inject", inj_ref.as_f32(), inj_sgm.as_f32());
            }
            check("mixed_out", out_ref.as_f32(), out_sgm.as_f32());
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU micro-bench: requires idle AC machine and pack lock"]
    fn hc_m8_microbench() -> Result<()> {
        let ctx = MetalContext::new()?;
        let cache = batch_pipeline_cache(&ctx)?;
        let (rows, streams, hidden, lowrank) = (8usize, 4usize, 2048usize, 256usize);
        let flat = streams * hidden;
        let mut a = crate::arena::Arena::new(&ctx.device);
        let mut hyper = a.alloc_f32(rows * flat)?;
        for (i, v) in hyper.as_f32_mut().iter_mut().enumerate() {
            *v = (((i % 251) as f32) - 125.0) * 0.01;
        }
        let norm_w = a.alloc_bf16(flat)?;
        let down_w = a.alloc_bf16(lowrank * flat)?;
        let inj_w = a.alloc_bf16(streams * flat)?;
        let up_w = a.alloc_bf16(flat * lowrank)?;
        let normed_t = a.alloc_bf16(rows * flat)?;
        let mix = a.alloc_f32(rows * lowrank)?;
        let inj = a.alloc_f32(rows * streams)?;
        let rms = a.alloc_f32(rows * streams)?;
        let out = a.alloc_f32(rows * hidden)?;

        let run = |sgm: bool, n: usize| -> Result<f64> {
            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            for _ in 0..n {
                if sgm {
                    rec.dispatch(
                        &PipelineKey::new("k_batch_hc_norm_m8"),
                        &[
                            (hyper.buffer(), hyper.offset()),
                            (norm_w.buffer(), norm_w.offset()),
                            (normed_t.buffer(), normed_t.offset()),
                            (rms.buffer(), rms.offset()),
                        ],
                        &[HC_EPS.to_bits()],
                        4,
                        DispatchShape::linear(32, 256),
                    )?;
                    rec.memory_barrier()?;
                    rec.dispatch(
                        &PipelineKey::new("k_verify_hc_read_down_sgm_m8"),
                        &[
                            (normed_t.buffer(), normed_t.offset()),
                            (down_w.buffer(), down_w.offset()),
                            (inj_w.buffer(), inj_w.offset()),
                            (mix.buffer(), mix.offset()),
                            (inj.buffer(), inj.offset()),
                        ],
                        &[1u32],
                        5,
                        DispatchShape::linear(260usize.div_ceil(8), 256),
                    )?;
                    rec.memory_barrier()?;
                    rec.dispatch(
                        &PipelineKey::new("k_verify_hc_read_up_sgm_m8"),
                        &[
                            (mix.buffer(), mix.offset()),
                            (up_w.buffer(), up_w.offset()),
                            (normed_t.buffer(), normed_t.offset()),
                            (out.buffer(), out.offset()),
                        ],
                        &[],
                        4,
                        DispatchShape::linear(32, 256),
                    )?;
                    rec.memory_barrier()?;
                } else {
                    rec.dispatch(
                        &PipelineKey::new("k_verify_hc_read_down_m8"),
                        &[
                            (hyper.buffer(), hyper.offset()),
                            (norm_w.buffer(), norm_w.offset()),
                            (down_w.buffer(), down_w.offset()),
                            (inj_w.buffer(), inj_w.offset()),
                            (mix.buffer(), mix.offset()),
                            (inj.buffer(), inj.offset()),
                            (rms.buffer(), rms.offset()),
                        ],
                        &[HC_EPS.to_bits(), 1u32],
                        7,
                        DispatchShape::linear(260usize.div_ceil(2), 256),
                    )?;
                    rec.memory_barrier()?;
                    rec.dispatch(
                        &PipelineKey::new("k_verify_hc_read_up_m8"),
                        &[
                            (mix.buffer(), mix.offset()),
                            (up_w.buffer(), up_w.offset()),
                            (hyper.buffer(), hyper.offset()),
                            (norm_w.buffer(), norm_w.offset()),
                            (rms.buffer(), rms.offset()),
                            (out.buffer(), out.offset()),
                        ],
                        &[],
                        6,
                        DispatchShape::linear(256, 256),
                    )?;
                    rec.memory_barrier()?;
                }
            }
            rec.commit_and_wait()?;
            Ok(rec.gpu_seconds().unwrap_or(0.0) * 1e3)
        };
        run(false, 5)?;
        run(true, 5)?;
        let t_ref = run(false, 81)?;
        let t_sgm = run(true, 81)?;
        eprintln!(
            "hc_m8 x81: ref={t_ref:.2}ms  sgm={t_sgm:.2}ms  speedup={:.2}x",
            t_ref / t_sgm
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU micro-bench: requires idle AC machine and pack lock"]
    fn q8_m8_microbench() -> Result<()> {
        let ctx = MetalContext::new()?;
        let cache = batch_pipeline_cache(&ctx)?;
        let gs = 64usize;
        let run_one =
            |label: &str, kernel: &str, k: usize, out: usize, rows_per_tg: usize| -> Result<f64> {
                let words_per_row = k / 4;
                let groups_per_row = k / gs;
                let mut a = crate::arena::Arena::new(&ctx.device);
                let mut x = a.alloc_f32(8 * k)?;
                for (i, v) in x.as_f32_mut().iter_mut().enumerate() {
                    *v = (((i % 251) as f32) - 125.0) * 0.008;
                }
                let w = a.alloc(out * words_per_row, crate::arena::ElementType::U32)?;
                let sc = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
                let bi = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
                let y = a.alloc_f32(8 * out)?;
                let shape = DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: out.div_ceil(rows_per_tg),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                };
                let run = |n: usize| -> Result<f64> {
                    let mut rec = Recorder::new(&ctx, &cache);
                    rec.begin_step()?;
                    for _ in 0..n {
                        rec.dispatch(
                            &PipelineKey::new(kernel),
                            &[
                                (x.buffer(), x.offset()),
                                (w.buffer(), w.offset()),
                                (sc.buffer(), sc.offset()),
                                (bi.buffer(), bi.offset()),
                                (y.buffer(), y.offset()),
                            ],
                            &[k as u32, out as u32, gs as u32],
                            5,
                            shape,
                        )?;
                    }
                    rec.commit_and_wait()?;
                    Ok(rec.gpu_seconds().unwrap_or(0.0) * 1e6 / n as f64)
                };
                run(5)?;
                let us = run(50)?;
                eprintln!("{label:22} K={k:4} out={out:4}: {us:7.1} us/call");
                Ok(us)
            };
        for (k, out) in [(4096usize, 2048usize), (2048, 8192), (512, 2048)] {
            eprintln!("--- Q8 M=8 K={k} out={out} ---");
            run_one("r1 (RPS=1, tg=2)", "k_verify_qmv_wide_q8_m8_r1", k, out, 2)?;
            run_one("r2 (RPS=2, tg=4)", "k_verify_qmv_wide_q8_m8_r2", k, out, 4)?;
            run_one("r4 (RPS=4, tg=8)", "k_verify_qmv_wide_q8_m8", k, out, 8)?;
            run_one(
                "r8 (RPS=8, tg=16)",
                "k_verify_qmv_wide_q8_m8_r8",
                k,
                out,
                16,
            )?;
        }
        Ok(())
    }

    #[test]
    fn probe_qmv_wide_m9_r1_vs_m4_r1() -> Result<()> {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(_) => return Ok(()),
        };
        let cache = batch_pipeline_cache(&ctx)?;
        let (k, out, gs) = (2048usize, 32usize, 64usize);
        let words_per_row = k / 8;
        let groups_per_row = k / gs;
        let mut a = crate::arena::Arena::new(&ctx.device);
        let mut x = a.alloc_f32(16 * k)?;
        for (i, v) in x.as_f32_mut().iter_mut().enumerate() {
            *v = (((i % 251) as f32) - 125.0) * 0.01;
        }
        let mut w = a.alloc(out * words_per_row, crate::arena::ElementType::U32)?;
        for (i, b) in w.as_bytes_mut().chunks_exact_mut(4).enumerate() {
            b.copy_from_slice(&((i as u32).wrapping_mul(0x9E37_79B9) & 0xFFFF_FFFF).to_le_bytes());
        }
        let one_bf16 = half::bf16::from_f32(0.05).to_bits();
        let zero_bf16 = half::bf16::from_f32(-0.02).to_bits();
        let mut sc = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
        for b in sc.as_bytes_mut().chunks_exact_mut(4) {
            let word = (one_bf16 as u32) | ((one_bf16 as u32) << 16);
            b.copy_from_slice(&word.to_le_bytes());
        }
        let mut bi = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
        for b in bi.as_bytes_mut().chunks_exact_mut(4) {
            let word = (zero_bf16 as u32) | ((zero_bf16 as u32) << 16);
            b.copy_from_slice(&word.to_le_bytes());
        }
        let mut run = |name: &str, rps: usize| -> Result<Vec<f32>> {
            let y = a.alloc_f32(16 * out)?;
            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new(name),
                &[
                    (x.buffer(), x.offset()),
                    (w.buffer(), w.offset()),
                    (sc.buffer(), sc.offset()),
                    (bi.buffer(), bi.offset()),
                    (y.buffer(), y.offset()),
                ],
                &[k as u32, out as u32, gs as u32],
                5,
                DispatchShape {
                    threadgroups: MTLSize {
                        width: 1,
                        height: out.div_ceil(2 * rps),
                        depth: 1,
                    },
                    threads_per_threadgroup: MTLSize {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                },
            )?;
            rec.commit_and_wait()?;
            Ok(y.as_f32()[..out].to_vec())
        };
        let ref_y = run("k_verify_qmv_wide_q4_m4_r1", 1)?;
        for (name, rps) in [
            ("k_verify_qmv_wide_q4_m8_r1", 1),
            ("k_verify_qmv_wide_q4_m9", 4),
            ("k_verify_qmv_wide_q4_m16", 4),
        ] {
            let got = run(name, rps)?;
            let max_d = ref_y
                .iter()
                .zip(got.iter())
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_d, 0.0, "{name} diverged from m4_r1 by {max_d}");
        }
        Ok(())
    }

    /// S9 parity: the fused `k_verify_gdn_recurrence_norm_gate` must be
    /// bit-exact (`max_abs == 0.0`) against the separate pair
    /// `k_verify_gdn_recurrence_ckpt` + `k_verify_gdn_norm_gate` on
    /// `gated_out`, `state` and `ckpt`, for `keep_slot0` in {0, 1}.
    /// Requires a Metal device, hence `#[ignore]`.
    #[test]
    #[ignore]
    fn synthetic_gdn_rec_norm_gate_matches_separate() -> Result<()> {
        use crate::blk_gdn::{GDN_CHECKPOINT_LEN, GDN_RMS_EPS};
        use model::gdn::{
            GDN_HEAD_DIM, GDN_KEY_DIM, GDN_REC_STATE_LEN, GDN_VALUE_DIM, GDN_VALUE_HEADS,
        };

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                eprintln!("skip: no Metal device ({err})");
                return Ok(());
            }
        };
        let cache = pipeline_cache(&ctx)?;

        const ROWS: usize = 4;
        const KEY_ELEMS: usize = ROWS * GDN_KEY_DIM;
        const VALUE_ELEMS: usize = ROWS * GDN_VALUE_DIM;
        const HEADS_ELEMS: usize = ROWS * GDN_VALUE_HEADS;
        const NORM_W_WORDS: usize = GDN_HEAD_DIM / 2;

        let mut a = crate::arena::Arena::new(&ctx.device);
        // Deterministic synthetic inputs (finite, non-degenerate ranges).
        let mut q = a.alloc_f32(KEY_ELEMS)?;
        let mut k = a.alloc_f32(KEY_ELEMS)?;
        let mut v = a.alloc_f32(VALUE_ELEMS)?;
        let mut g = a.alloc_f32(HEADS_ELEMS)?;
        let mut beta = a.alloc_f32(HEADS_ELEMS)?;
        let mut z = a.alloc_f32(VALUE_ELEMS)?;
        let mut state0 = a.alloc_f32(GDN_REC_STATE_LEN)?;
        let mut ckpt0 = a.alloc_f32(ROWS * GDN_CHECKPOINT_LEN)?;
        let gated_a = a.alloc_f32(VALUE_ELEMS)?;
        let gated_b = a.alloc_f32(VALUE_ELEMS)?;
        let y_a = a.alloc_f32(VALUE_ELEMS)?;
        let mut state_a = a.alloc_f32(GDN_REC_STATE_LEN)?;
        let mut state_b = a.alloc_f32(GDN_REC_STATE_LEN)?;
        let mut ckpt_a = a.alloc_f32(ROWS * GDN_CHECKPOINT_LEN)?;
        let mut ckpt_b = a.alloc_f32(ROWS * GDN_CHECKPOINT_LEN)?;
        let mut norm_w = a.alloc(NORM_W_WORDS, crate::arena::ElementType::U32)?;

        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608.0 - 1.0 // [-1, 1)
        };
        for x in q.as_f32_mut() {
            *x = next();
        }
        for x in k.as_f32_mut() {
            *x = next();
        }
        for x in v.as_f32_mut() {
            *x = next();
        }
        for x in z.as_f32_mut() {
            *x = next();
        }
        for x in state0.as_f32_mut() {
            *x = next();
        }
        for x in ckpt0.as_f32_mut() {
            *x = next() * 0.5;
        }
        for x in g.as_f32_mut() {
            *x = 0.5 + (next() + 1.0) * 0.5; // (0.5, 1.5)
        }
        for x in beta.as_f32_mut() {
            *x = (next() + 1.0) * 0.5; // (0, 1)
        }
        for chunk in norm_w.as_bytes_mut().chunks_exact_mut(4) {
            let lo = half::bf16::from_f32(0.5 + (next() + 1.0) * 0.5).to_bits() as u32;
            let hi = half::bf16::from_f32(0.5 + (next() + 1.0) * 0.5).to_bits() as u32;
            chunk.copy_from_slice(&(lo | (hi << 16)).to_le_bytes());
        }

        let max_abs = |x: &[f32], y: &[f32]| -> f32 {
            x.iter()
                .zip(y)
                .map(|(u, w)| (u - w).abs())
                .fold(0.0f32, f32::max)
        };

        for keep in [0u32, 1u32] {
            // Fresh mutable copies per run (state/ckpt are read-write).
            state_a.as_f32_mut().copy_from_slice(state0.as_f32());
            state_b.as_f32_mut().copy_from_slice(state0.as_f32());
            ckpt_a.as_f32_mut().copy_from_slice(ckpt0.as_f32());
            ckpt_b.as_f32_mut().copy_from_slice(ckpt0.as_f32());

            // Path A: the two separate dispatches.
            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_GDN_RECURRENCE_CKPT),
                &[
                    (q.buffer(), q.offset()),
                    (k.buffer(), k.offset()),
                    (v.buffer(), v.offset()),
                    (g.buffer(), g.offset()),
                    (beta.buffer(), beta.offset()),
                    (state_a.buffer(), state_a.offset()),
                    (y_a.buffer(), y_a.offset()),
                    (ckpt_a.buffer(), ckpt_a.offset()),
                ],
                &[ROWS as u32, GDN_CHECKPOINT_LEN as u32, keep],
                8,
                DispatchShape::linear(GDN_VALUE_HEADS * GDN_HEAD_DIM, 32),
            )?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_GDN_NORM_GATE),
                &[
                    (y_a.buffer(), y_a.offset()),
                    (z.buffer(), z.offset()),
                    (norm_w.buffer(), norm_w.offset()),
                    (gated_a.buffer(), gated_a.offset()),
                ],
                &[GDN_RMS_EPS.to_bits()],
                4,
                DispatchShape::linear(ROWS * GDN_VALUE_HEADS, 32),
            )?;
            rec.commit_and_wait()?;

            // Path B: the fused dispatch.
            let mut rec = Recorder::new(&ctx, &cache);
            rec.begin_step()?;
            rec.dispatch(
                &PipelineKey::new(KERNEL_GDN_RECURRENCE_NORM_GATE),
                &[
                    (q.buffer(), q.offset()),
                    (k.buffer(), k.offset()),
                    (v.buffer(), v.offset()),
                    (g.buffer(), g.offset()),
                    (beta.buffer(), beta.offset()),
                    (state_b.buffer(), state_b.offset()),
                    (z.buffer(), z.offset()),
                    (norm_w.buffer(), norm_w.offset()),
                    (ckpt_b.buffer(), ckpt_b.offset()),
                    (gated_b.buffer(), gated_b.offset()),
                ],
                &[
                    ROWS as u32,
                    GDN_CHECKPOINT_LEN as u32,
                    keep,
                    GDN_RMS_EPS.to_bits(),
                ],
                10,
                DispatchShape::linear(GDN_VALUE_HEADS, 512),
            )?;
            rec.commit_and_wait()?;

            let dg = max_abs(
                &gated_a.as_f32()[..VALUE_ELEMS],
                &gated_b.as_f32()[..VALUE_ELEMS],
            );
            let ds = max_abs(
                &state_a.as_f32()[..GDN_REC_STATE_LEN],
                &state_b.as_f32()[..GDN_REC_STATE_LEN],
            );
            let ckpt_start = if keep == 0 { GDN_CHECKPOINT_LEN } else { 0 };
            let ckpt_end = ROWS * GDN_CHECKPOINT_LEN;
            let dc = max_abs(
                &ckpt_a.as_f32()[ckpt_start..ckpt_end],
                &ckpt_b.as_f32()[ckpt_start..ckpt_end],
            );
            assert_eq!(dg, 0.0, "keep_slot0={keep}: gated_out diverged by {dg}");
            assert_eq!(ds, 0.0, "keep_slot0={keep}: state diverged by {ds}");
            assert_eq!(dc, 0.0, "keep_slot0={keep}: ckpt diverged by {dc}");
        }
        Ok(())
    }

    #[test]
    fn verify_qmv_wide_m2_m4_matches_qmv_fast() -> Result<()> {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(err) => {
                eprintln!("skip: no Metal device ({err})");
                return Ok(());
            }
        };
        let qmv_cache = crate::k_qmv::pipeline_cache(&ctx)?;
        let ver_cache = pipeline_cache(&ctx)?;
        let gs = 64usize;
        let shapes = [(2048usize, 512usize), (8192, 2048), (2048, 256)];
        for bits in [4u8, 8u8] {
            let vpw = 32 / (bits as usize);
            for (k, out) in shapes {
                let words_per_row = k / vpw;
                let groups_per_row = k / gs;
                let mut a = crate::arena::Arena::new(&ctx.device);
                let mut x = a.alloc_f32(4 * k)?;
                let mut seed = 0xCAFE_BABEu32 ^ (bits as u32) ^ (k as u32) ^ ((out as u32) << 8);
                let mut next = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let f = ((seed >> 8) as f32 / 8388608.0 - 1.0) * 0.5;
                    f32::from_bits(
                        ((f.to_bits().wrapping_add(0x7fff + ((f.to_bits() >> 16) & 1))) >> 16)
                            << 16,
                    )
                };
                for v in x.as_f32_mut() {
                    *v = next();
                }
                let mut w = a.alloc(out * words_per_row, crate::arena::ElementType::U32)?;
                let mut wseed = 0xDEAD_BEEFu32 ^ (bits as u32) ^ (k as u32) ^ ((out as u32) << 8);
                for b in w.as_bytes_mut() {
                    wseed = wseed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (wseed >> 24) as u8;
                }
                let mut s = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
                let mut b = a.alloc(out * groups_per_row / 2, crate::arena::ElementType::U32)?;
                for buf in [&mut s, &mut b] {
                    for chunk in buf.as_bytes_mut().chunks_exact_mut(4) {
                        let lo = (next() * 0.05).to_bits() >> 16;
                        let hi = (next() * 0.05).to_bits() >> 16;
                        chunk.copy_from_slice(&(lo | (hi << 16)).to_le_bytes());
                    }
                }
                let y_ref = a.alloc_f32(4 * out)?;
                let fast_name = if bits == 4 {
                    crate::k_qmv::KERNEL_FAST_Q4
                } else {
                    crate::k_qmv::KERNEL_FAST_Q8
                };
                let mut rec = Recorder::new(&ctx, &qmv_cache);
                rec.begin_step()?;
                for row in 0..4 {
                    let mut xr = x.clone();
                    xr.rebind(x.offset() + row * k * 4, k, 4);
                    let mut yr = y_ref.clone();
                    yr.rebind(y_ref.offset() + row * out * 4, out, 4);
                    rec.dispatch(
                        &PipelineKey::new(fast_name),
                        &[
                            (xr.buffer(), xr.offset()),
                            (w.buffer(), w.offset()),
                            (s.buffer(), s.offset()),
                            (b.buffer(), b.offset()),
                            (yr.buffer(), yr.offset()),
                        ],
                        &[k as u32, out as u32, gs as u32],
                        5,
                        DispatchShape {
                            threadgroups: MTLSize {
                                width: 1,
                                height: out.div_ceil(8),
                                depth: 1,
                            },
                            threads_per_threadgroup: MTLSize {
                                width: 32,
                                height: 2,
                                depth: 1,
                            },
                        },
                    )?;
                }
                rec.commit_and_wait()?;

                let y_cand = a.alloc_f32(4 * out)?;
                for rows in [2usize, 3, 4] {
                    for rps in [1usize, 2, 4] {
                        let kname = qmv_wide_kernel(bits, rows, rps)?;
                        let mut rec = Recorder::new(&ctx, &ver_cache);
                        rec.begin_step()?;
                        rec.dispatch(
                            &PipelineKey::new(kname),
                            &[
                                (x.buffer(), x.offset()),
                                (w.buffer(), w.offset()),
                                (s.buffer(), s.offset()),
                                (b.buffer(), b.offset()),
                                (y_cand.buffer(), y_cand.offset()),
                            ],
                            &[k as u32, out as u32, gs as u32],
                            5,
                            DispatchShape {
                                threadgroups: MTLSize {
                                    width: 1,
                                    height: out.div_ceil(2 * rps),
                                    depth: 1,
                                },
                                threads_per_threadgroup: MTLSize {
                                    width: 32,
                                    height: 2,
                                    depth: 1,
                                },
                            },
                        )?;
                        rec.commit_and_wait()?;
                        let mut diffs = 0usize;
                        for i in 0..rows * out {
                            if y_ref.as_f32()[i].to_bits() != y_cand.as_f32()[i].to_bits() {
                                diffs += 1;
                            }
                        }
                        assert_eq!(
                            diffs,
                            0,
                            "{kname} ({k}->{out}) vs {fast_name}: {diffs} bit diffs (first idx={:?})",
                            (0..rows * out)
                                .find(|&i| y_ref.as_f32()[i].to_bits()
                                    != y_cand.as_f32()[i].to_bits())
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
