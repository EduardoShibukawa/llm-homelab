//! V11b — Profile-guided kernel fusions and Emenda E3 (BF16-activation
//! `qmv_wide`).
//!
//! Each fusion is controlled independently by [`FusionConfig`] so the unfused
//! path remains available for A/B benchmarking and per-fusion parity tests.
//! All kernels are strictly deterministic with zero atomics.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::k_qmv::Qmat;
use crate::pack::GpuTensor;

pub const SRC_E3: &str = include_str!("../kernels/fused_e3_qmv_wide.metal");
pub const SRC_GDN: &str = include_str!("../kernels/fused_gdn.metal");
pub const SRC_HC: &str = include_str!("../kernels/fused_hc.metal");
pub const SRC_MOE: &str = include_str!("../kernels/fused_moe.metal");
pub const SRC_MOE_SHARED: &str = include_str!("../kernels/fused_moe_shared.metal");
pub const SRC_TOP: &str = include_str!("../kernels/fused_top.metal");

// Kernel names
pub const KERNEL_GDN_PRE: &str = "k_fused_gdn_pre";
pub const KERNEL_GDN_NORM_GATE: &str = "k_fused_gdn_norm_gate";
pub const KERNEL_GDN_OUT: &str = "k_fused_gdn_out";
pub const KERNEL_HC_READ_DOWN: &str = "k_fused_hc_read_down";
pub const KERNEL_HC_READ_UP: &str = "k_fused_hc_read_up";
pub const KERNEL_ROUTER_SELECT: &str = "k_fused_router_select";
pub const KERNEL_MOE_GATE_UP_SWIGLU: &str = "k_fused_moe_gate_up_swiglu";
pub const KERNEL_SHARED_GATE_UP_SWIGLU: &str = "k_fused_shared_gate_up_swiglu";
pub const KERNEL_LM_HEAD_ARGMAX: &str = "k_fused_lm_head_argmax";
pub const KERNEL_LM_HEAD_TOPK: &str = "k_fused_lm_head_topk";
pub const KERNEL_TOPK_REDUCE: &str = "k_fused_topk_reduce";

// Emenda E3 kernel names (native BF16 activations)
pub const KERNEL_F32_TO_BF16: &str = "k_fused_f32_to_bf16";
pub const KERNEL_BF16_TO_F32: &str = "k_fused_bf16_to_f32";
pub const KERNEL_QMV_FAST_BF16_Q4: &str = "k_fused_qmv_fast_bf16_q4";
pub const KERNEL_QMV_WIDE_BF16_Q4_M2: &str = "k_fused_qmv_wide_bf16_q4_m2";
pub const KERNEL_QMV_WIDE_BF16_Q4_M3: &str = "k_fused_qmv_wide_bf16_q4_m3";
pub const KERNEL_QMV_WIDE_BF16_Q4_M4: &str = "k_fused_qmv_wide_bf16_q4_m4";
pub const KERNEL_QMV_WIDE_QDOT_BF16_Q4_M2: &str = "k_fused_qmv_wide_qdot_bf16_q4_m2";
pub const KERNEL_QMV_WIDE_QDOT_BF16_Q4_M3: &str = "k_fused_qmv_wide_qdot_bf16_q4_m3";
pub const KERNEL_QMV_WIDE_QDOT_BF16_Q4_M4: &str = "k_fused_qmv_wide_qdot_bf16_q4_m4";

/// Rows processed per threadgroup in `k_fused_lm_head_argmax` and
/// `k_fused_lm_head_topk` (`4 simdgroups * 4 rows/sg * 64 subtiles`).
pub const LM_HEAD_FUSED_ROWS_PER_TG: usize = 1024;
/// Maximum supported `top_k` in `k_fused_lm_head_topk` / `k_fused_topk_reduce`.
pub const FUSED_TOPK_MAX_K: usize = 32;

/// Number of chunks produced by `k_fused_lm_head_argmax` for `vocab`.
pub const fn lm_head_fused_chunks(vocab: usize) -> usize {
    vocab.div_ceil(LM_HEAD_FUSED_ROWS_PER_TG)
}

/// Independent feature flags for every V11b fusion (all default to `true` in
/// production; toggle individually for A/B timing and parity verification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionConfig {
    /// GDN conv1d + silu + split/l2norm_precise + gates + compute_g_precise (5 -> 1).
    pub gdn_pre: bool,
    /// GDN per-head RMSNorm + f32 sigmoid gate + out_proj q8 (3 -> 1).
    pub gdn_out: bool,
    /// Hyper-connection read: norm+down+silu+inject and up+sigmoid+mul+mean (9/7 -> 2).
    pub hc_read: bool,
    /// MoE router: softmax + warp top-8 + normalize (3 -> 1).
    pub moe_router: bool,
    /// MoE routed experts: repeat_row + gather gate/up + silu + mul (5 -> 1).
    pub moe_gate_up: bool,
    /// MoE shared expert: gate/up + silu + mul + shared_switch + sigmoid (6 -> 1).
    pub moe_shared: bool,
    /// Top head: lm_head q8 + argmax pass 1 (2 -> 1).
    pub lm_head_argmax: bool,
}

impl FusionConfig {
    pub const fn all_enabled() -> Self {
        Self {
            gdn_pre: true,
            gdn_out: true,
            hc_read: true,
            moe_router: true,
            moe_gate_up: true,
            moe_shared: true,
            lm_head_argmax: true,
        }
    }

    pub const fn all_disabled() -> Self {
        Self {
            gdn_pre: false,
            gdn_out: false,
            hc_read: false,
            moe_router: false,
            moe_gate_up: false,
            moe_shared: false,
            lm_head_argmax: false,
        }
    }

    pub const fn any_enabled(&self) -> bool {
        self.gdn_pre
            || self.gdn_out
            || self.hc_read
            || self.moe_router
            || self.moe_gate_up
            || self.moe_shared
            || self.lm_head_argmax
    }
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self::all_enabled()
    }
}

/// Combined MSL source for all V11b fused kernels (safe to append to
/// `MetalEngine::kernel_source()`).
pub fn kernel_source() -> String {
    let mut out = String::with_capacity(
        SRC_E3.len()
            + SRC_GDN.len()
            + SRC_HC.len()
            + SRC_MOE.len()
            + SRC_MOE_SHARED.len()
            + SRC_TOP.len()
            + 64,
    );
    // Keep the original V11b source order stable: the GDN transcendentals are
    // sensitive to the compiler's translation-unit context. The shared-expert
    // source sets its own explicit FP mode, so it can safely come last.
    for src in [SRC_E3, SRC_GDN, SRC_HC, SRC_MOE, SRC_TOP] {
        out.push_str(src);
        out.push('\n');
    }
    // V14: the shared V1 qmv kernels now disable implicit FMA contraction.
    // Keep the fused A/B path in the same FP mode instead of letting its
    // historical file-scope `contract(fast)` override the corrected oracle.
    out.push_str(&SRC_MOE_SHARED.replace(
        "#pragma METAL fp contract(fast)",
        "#pragma METAL fp contract(off)",
    ));
    out.push('\n');
    out
}

/// Standalone pipeline cache containing all V11b fused + E3 kernels.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

/// Standalone pipeline cache containing only E3 BF16-activation `qmv_wide`
/// kernels (compiled cleanly with default FP contraction).
pub fn e3_pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, SRC_E3)
}

// ------------------------------------------------------------------ Emenda E3

/// Kernel name for BF16-activation `qmv_wide` (MLX literal port or qdot variant).
pub fn qmv_wide_bf16_q4_kernel_name(rows: usize, qdot: bool) -> Result<&'static str> {
    match (rows, qdot) {
        (2, false) => Ok(KERNEL_QMV_WIDE_BF16_Q4_M2),
        (3, false) => Ok(KERNEL_QMV_WIDE_BF16_Q4_M3),
        (4, false) => Ok(KERNEL_QMV_WIDE_BF16_Q4_M4),
        (2, true) => Ok(KERNEL_QMV_WIDE_QDOT_BF16_Q4_M2),
        (3, true) => Ok(KERNEL_QMV_WIDE_QDOT_BF16_Q4_M3),
        (4, true) => Ok(KERNEL_QMV_WIDE_QDOT_BF16_Q4_M4),
        _ => anyhow::bail!("qmv_wide_bf16_q4 supports rows 2..=4, got {rows}"),
    }
}

/// Convert `n` f32 values to packed BF16 (`ushort` buffer of `n` elements).
pub fn f32_to_bf16(rec: &mut Recorder<'_>, x_f32: &BufView, y_bf16: &BufView, n: usize) -> Result<()> {
    ensure!(x_f32.len_bytes() >= n * 4, "f32_to_bf16: x buffer too small");
    ensure!(y_bf16.len_bytes() >= n * 2, "f32_to_bf16: y buffer too small");
    rec.dispatch(
        &PipelineKey::new(KERNEL_F32_TO_BF16),
        &[(x_f32.buffer(), x_f32.offset()), (y_bf16.buffer(), y_bf16.offset())],
        &[n as u32],
        2,
        DispatchShape::linear(n.div_ceil(256), 256),
    )
}

/// Convert `n` packed BF16 values (`ushort` buffer) to f32.
pub fn bf16_to_f32(rec: &mut Recorder<'_>, x_bf16: &BufView, y_f32: &BufView, n: usize) -> Result<()> {
    ensure!(x_bf16.len_bytes() >= n * 2, "bf16_to_f32: x buffer too small");
    ensure!(y_f32.len_bytes() >= n * 4, "bf16_to_f32: y buffer too small");
    rec.dispatch(
        &PipelineKey::new(KERNEL_BF16_TO_F32),
        &[(x_bf16.buffer(), x_bf16.offset()), (y_f32.buffer(), y_f32.offset())],
        &[n as u32],
        2,
        DispatchShape::linear(n.div_ceil(256), 256),
    )
}

/// Emenda E3: M=1 `qmv_fast` (q4) consuming and producing native BF16 buffers.
pub fn qmv_fast_bf16_q4(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x_bf16: &BufView,
    y_bf16: &BufView,
) -> Result<()> {
    ensure!(mat.bits == 4, "qmv_fast_bf16_q4 requires 4-bit Qmat");
    ensure!(
        x_bf16.len_bytes() >= mat.input * 2 && y_bf16.len_bytes() >= mat.out * 2,
        "qmv_fast_bf16_q4: BF16 activation buffers too small"
    );
    let shape = DispatchShape {
        threadgroups: MTLSize {
            width: 1,
            height: mat.out.div_ceil(8),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: 32,
            height: 2,
            depth: 1,
        },
    };
    rec.dispatch(
        &PipelineKey::new(KERNEL_QMV_FAST_BF16_Q4),
        &[
            (x_bf16.buffer(), x_bf16.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y_bf16.buffer(), y_bf16.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        5,
        shape,
    )
}

/// Emenda E3: M=2..=4 `qmv_wide` (q4) consuming and producing native BF16 buffers.
///
/// `qdot = false`: faithful MLX `qmv_wide_impl` (8 k-lanes/row, per-weight dequant).
/// `qdot = true`:  qdot-based wide kernel (32 k-lanes/row, pre-scaled x, zero per-weight dequant).
pub fn qmv_wide_bf16_q4(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x_bf16: &BufView,
    y_bf16: &BufView,
    rows: usize,
    qdot: bool,
) -> Result<()> {
    ensure!(mat.bits == 4, "qmv_wide_bf16_q4 requires 4-bit Qmat");
    ensure!(
        x_bf16.len_bytes() >= rows * mat.input * 2 && y_bf16.len_bytes() >= rows * mat.out * 2,
        "qmv_wide_bf16_q4: BF16 activation buffers too small"
    );
    let name = qmv_wide_bf16_q4_kernel_name(rows, qdot)?;
    let shape = DispatchShape {
        threadgroups: MTLSize {
            width: 1,
            height: mat.out.div_ceil(8),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: 32,
            height: 2,
            depth: 1,
        },
    };
    rec.dispatch(
        &PipelineKey::new(name),
        &[
            (x_bf16.buffer(), x_bf16.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y_bf16.buffer(), y_bf16.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            rows as u32,
            mat.group_size as u32,
        ],
        5,
        shape,
    )
}

// -------------------------------------------------------- Direct fused helpers

/// Fused `lm_head` q8 + deterministic top-k (`1 <= top_k <= 32`, zero atomics).
#[allow(clippy::too_many_arguments)]
pub fn lm_head_topk(
    rec: &mut Recorder<'_>,
    lm_head: &Qmat,
    x: &BufView,
    logits: &BufView,
    tile_vals: &BufView,
    tile_idxs: &BufView,
    out_vals: &BufView,
    out_idxs: &BufView,
    top_k: usize,
    write_logits: bool,
) -> Result<()> {
    ensure!(lm_head.bits == 8, "lm_head_topk requires 8-bit lm_head");
    ensure!(
        (1..=FUSED_TOPK_MAX_K).contains(&top_k),
        "lm_head_topk: top_k {top_k} out of range 1..={FUSED_TOPK_MAX_K}"
    );
    let chunks = lm_head_fused_chunks(lm_head.out);
    ensure!(
        tile_vals.elements() >= chunks * top_k && tile_idxs.elements() >= chunks * top_k,
        "lm_head_topk: tile scratch too small for {chunks} chunks x top_k {top_k}"
    );
    ensure!(
        out_vals.elements() >= top_k && out_idxs.elements() >= top_k,
        "lm_head_topk: output buffers too small for top_k {top_k}"
    );
    rec.dispatch(
        &PipelineKey::new(KERNEL_LM_HEAD_TOPK),
        &[
            (x.buffer(), x.offset()),
            (lm_head.weight.buffer(), lm_head.weight.offset),
            (lm_head.scales.buffer(), lm_head.scales.offset),
            (lm_head.biases.buffer(), lm_head.biases.offset),
            (logits.buffer(), logits.offset()),
            (tile_vals.buffer(), tile_vals.offset()),
            (tile_idxs.buffer(), tile_idxs.offset()),
        ],
        &[
            lm_head.input as u32,
            lm_head.out as u32,
            lm_head.group_size as u32,
            top_k as u32,
            u32::from(write_logits),
        ],
        7,
        DispatchShape::linear(chunks, 128),
    )
    .context("dispatch k_fused_lm_head_topk")?;
    rec.dispatch(
        &PipelineKey::new(KERNEL_TOPK_REDUCE),
        &[
            (tile_vals.buffer(), tile_vals.offset()),
            (tile_idxs.buffer(), tile_idxs.offset()),
            (out_vals.buffer(), out_vals.offset()),
            (out_idxs.buffer(), out_idxs.offset()),
        ],
        &[chunks as u32, top_k as u32],
        4,
        DispatchShape::linear(1, 32),
    )
    .context("dispatch k_fused_topk_reduce")
}

/// Fused `lm_head` q8 + argmax pass 1 (writes full `logits` + 243 candidates).
pub fn lm_head_argmax_pass1(
    rec: &mut Recorder<'_>,
    lm_head: &Qmat,
    x: &BufView,
    logits: &BufView,
    cand_val: &BufView,
    cand_idx: &BufView,
) -> Result<usize> {
    ensure!(lm_head.bits == 8, "lm_head_argmax_pass1 requires 8-bit lm_head");
    let chunks = lm_head_fused_chunks(lm_head.out);
    ensure!(
        cand_val.elements() >= chunks && cand_idx.elements() >= chunks,
        "lm_head_argmax_pass1: candidate scratch needs {chunks} slots"
    );
    rec.dispatch(
        &PipelineKey::new(KERNEL_LM_HEAD_ARGMAX),
        &[
            (x.buffer(), x.offset()),
            (lm_head.weight.buffer(), lm_head.weight.offset),
            (lm_head.scales.buffer(), lm_head.scales.offset),
            (lm_head.biases.buffer(), lm_head.biases.offset),
            (logits.buffer(), logits.offset()),
            (cand_val.buffer(), cand_val.offset()),
            (cand_idx.buffer(), cand_idx.offset()),
        ],
        &[
            lm_head.input as u32,
            lm_head.out as u32,
            lm_head.group_size as u32,
        ],
        7,
        DispatchShape::linear(chunks, 128),
    )?;
    Ok(chunks)
}

/// Direct helper for standalone GDN pre fusion parity tests.
#[allow(clippy::too_many_arguments)]
pub fn gdn_pre(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    conv_w: &GpuTensor,
    conv_state: &BufView,
    a: &BufView,
    b: &BufView,
    a_log: &GpuTensor,
    dt_bias: &GpuTensor,
    q_out: &BufView,
    k_out: &BufView,
    v_out: &BufView,
    g_out: &BufView,
    beta_out: &BufView,
    q_scale: f32,
    eps: f32,
) -> Result<()> {
    rec.dispatch(
        &PipelineKey::new(KERNEL_GDN_PRE),
        &[
            (qkv.buffer(), qkv.offset()),
            (conv_w.buffer(), conv_w.offset),
            (conv_state.buffer(), conv_state.offset()),
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (a_log.buffer(), a_log.offset),
            (dt_bias.buffer(), dt_bias.offset),
            (q_out.buffer(), q_out.offset()),
            (k_out.buffer(), k_out.offset()),
            (v_out.buffer(), v_out.offset()),
            (g_out.buffer(), g_out.offset()),
            (beta_out.buffer(), beta_out.offset()),
        ],
        &[q_scale.to_bits(), eps.to_bits()],
        12,
        DispatchShape::linear(17, 32),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_sources_have_zero_atomics_and_all_kernels() {
        let src = kernel_source();
        let code_only: String = src
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !code_only.contains("atomic"),
            "V11b fused kernels must not use atomics"
        );
        for name in [
            KERNEL_GDN_PRE,
            KERNEL_GDN_NORM_GATE,
            KERNEL_GDN_OUT,
            KERNEL_HC_READ_DOWN,
            KERNEL_HC_READ_UP,
            KERNEL_ROUTER_SELECT,
            KERNEL_MOE_GATE_UP_SWIGLU,
            KERNEL_SHARED_GATE_UP_SWIGLU,
            KERNEL_LM_HEAD_ARGMAX,
            KERNEL_LM_HEAD_TOPK,
            KERNEL_TOPK_REDUCE,
            KERNEL_F32_TO_BF16,
            KERNEL_BF16_TO_F32,
            KERNEL_QMV_FAST_BF16_Q4,
            KERNEL_QMV_WIDE_BF16_Q4_M2,
            KERNEL_QMV_WIDE_BF16_Q4_M3,
            KERNEL_QMV_WIDE_BF16_Q4_M4,
            KERNEL_QMV_WIDE_QDOT_BF16_Q4_M2,
            KERNEL_QMV_WIDE_QDOT_BF16_Q4_M3,
            KERNEL_QMV_WIDE_QDOT_BF16_Q4_M4,
        ] {
            assert_eq!(
                src.matches(&format!("kernel void {name}(")).count()
                    + src.matches(&format!("FE3_WIDE_KERNEL(")).count().min(
                        usize::from(name.starts_with("k_fused_qmv_wide_"))
                    ),
                1,
                "kernel {name} should be defined cleanly once"
            );
        }
    }

    #[test]
    fn fused_metal_library_compiles() -> Result<()> {
        let ctx = match MetalContext::new() {
            Ok(c) => c,
            Err(_) => return Ok(()),
        };
        let cache = pipeline_cache(&ctx)?;
        for name in [
            KERNEL_GDN_PRE,
            KERNEL_GDN_NORM_GATE,
            KERNEL_GDN_OUT,
            KERNEL_HC_READ_DOWN,
            KERNEL_HC_READ_UP,
            KERNEL_ROUTER_SELECT,
            KERNEL_MOE_GATE_UP_SWIGLU,
            KERNEL_SHARED_GATE_UP_SWIGLU,
            KERNEL_LM_HEAD_ARGMAX,
            KERNEL_LM_HEAD_TOPK,
            KERNEL_TOPK_REDUCE,
            KERNEL_F32_TO_BF16,
            KERNEL_BF16_TO_F32,
            KERNEL_QMV_FAST_BF16_Q4,
            KERNEL_QMV_WIDE_BF16_Q4_M3,
            KERNEL_QMV_WIDE_QDOT_BF16_Q4_M3,
        ] {
            cache.get(&PipelineKey::new(name))?;
        }
        Ok(())
    }
}
