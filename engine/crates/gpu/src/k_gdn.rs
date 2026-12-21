//! V5a — GDN pre-recurrence kernels: causal conv1d, split + L2 norm and gates.
//!
//! The wrappers accept one decode row or a verify batch of at most four rows.
//! Activations and the convolution state are f32 `BufView`s; values stored as
//! BF16 by MLX are explicitly rounded in MSL and carried in those f32 views.
//! BF16 parameters are borrowed directly from the no-copy pack as `GpuTensor`s.
//! The recurrent state and scan are deliberately left to V5b.

use anyhow::{Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::DType;
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_KEY_DIM, GDN_KEY_HEADS,
    GDN_VALUE_HEADS,
};
use model::precision::round_bf16 as cpu_round_bf16;

use crate::arena::BufView;
use crate::pack::GpuTensor;

/// MSL compiled once per process (see `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_gdn_pre.metal");

pub const KERNEL_CONV1D: &str = "k_gdn_conv1d";
pub const KERNEL_SPLIT_L2NORM: &str = "k_gdn_split_l2norm";
pub const KERNEL_GATES: &str = "k_gdn_gates";

pub const ELEM_THREADS: usize = 256;
pub const L2_THREADS: usize = 32;
pub const MAX_ROWS: usize = 16;
pub const L2_EPS: f32 = 1e-6;

/// BF16 scalar used by MLX before multiplying the normalized q row.
pub fn q_scale() -> f32 {
    cpu_round_bf16((GDN_HEAD_DIM as f64).powf(-0.5) as f32)
}

pub fn conv1d_key() -> PipelineKey {
    PipelineKey::new(KERNEL_CONV1D)
}

pub fn split_l2norm_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SPLIT_L2NORM)
}

pub fn gates_key() -> PipelineKey {
    PipelineKey::new(KERNEL_GATES)
}

/// Causal depthwise convolution and pre-convolution state update.
///
/// `qkv` and `out` are `[rows, 8192]`, `state` is `[3, 8192]`, and `weight`
/// is the pack tensor `[8192, 4, 1]` in BF16. The output is the raw convolution
/// result (before SiLU), rounded once to BF16 after the ordered four-tap sum.
pub fn conv1d(
    rec: &mut Recorder<'_>,
    qkv: &BufView,
    weight: &GpuTensor,
    state: &BufView,
    out: &BufView,
) -> Result<()> {
    let rows = rows_for(qkv, GDN_CONV_DIM, "GDN conv1d qkv")?;
    ensure_f32(qkv, "GDN conv1d qkv")?;
    ensure_f32(state, "GDN conv1d state")?;
    ensure_f32(out, "GDN conv1d output")?;
    ensure!(
        state.elements() == GDN_CONV_STATE_LEN,
        "GDN conv1d state has {} elements, expected {GDN_CONV_STATE_LEN}",
        state.elements()
    );
    ensure!(
        out.elements() == qkv.elements(),
        "GDN conv1d output has {} elements, expected {}",
        out.elements(),
        qkv.elements()
    );
    ensure_bf16_parameter(
        weight,
        GDN_CONV_DIM * GDN_CONV_KERNEL,
        Some(&[GDN_CONV_DIM, GDN_CONV_KERNEL, 1]),
        "GDN conv1d weight",
    )?;

    rec.dispatch(
        &conv1d_key(),
        &[
            (qkv.buffer(), qkv.offset()),
            (weight.buffer(), weight.offset),
            (state.buffer(), state.offset()),
            (out.buffer(), out.offset()),
        ],
        &[rows as u32],
        4,
        DispatchShape::linear(GDN_CONV_DIM.div_ceil(ELEM_THREADS), ELEM_THREADS),
    )
}

/// Split a SiLU-activated convolution row and apply the reference L2 norm.
///
/// Inputs/outputs use the same row-major layouts as `emu_stages::split_l2norm`:
/// `x=[rows,8192]`, `q_l2/q/k=[rows,2048]`, and `v=[rows,4096]`.
pub fn split_l2norm(
    rec: &mut Recorder<'_>,
    x: &BufView,
    q_l2: &BufView,
    q: &BufView,
    k: &BufView,
    v: &BufView,
) -> Result<()> {
    let rows = rows_for(x, GDN_CONV_DIM, "GDN split_l2norm input")?;
    ensure_f32(x, "GDN split_l2norm input")?;
    for (view, width, label) in [
        (q_l2, GDN_KEY_DIM, "q_l2"),
        (q, GDN_KEY_DIM, "q"),
        (k, GDN_KEY_DIM, "k"),
        (v, model::gdn::GDN_VALUE_DIM, "v"),
    ] {
        ensure_f32(view, "GDN split_l2norm output")?;
        ensure!(
            view.elements() == rows * width,
            "GDN split_l2norm {label} has {} elements, expected {}",
            view.elements(),
            rows * width
        );
    }

    rec.dispatch(
        &split_l2norm_key(),
        &[
            (x.buffer(), x.offset()),
            (q_l2.buffer(), q_l2.offset()),
            (q.buffer(), q.offset()),
            (k.buffer(), k.offset()),
            (v.buffer(), v.offset()),
        ],
        &[q_scale().to_bits(), L2_EPS.to_bits()],
        5,
        DispatchShape::linear(rows * GDN_KEY_HEADS, L2_THREADS),
    )
}

/// Compute `g`, `beta`, `a + dt_bias`, and softplus for `[rows, 32]` inputs.
///
/// `a_log` and `dt_bias` are the original BF16 pack vectors. `g` stays f32;
/// the other three outputs materialize the same BF16 boundaries as the oracle.
#[allow(clippy::too_many_arguments)]
pub fn gates(
    rec: &mut Recorder<'_>,
    a: &BufView,
    b: &BufView,
    a_log: &GpuTensor,
    dt_bias: &GpuTensor,
    g: &BufView,
    beta: &BufView,
    a_plus: &BufView,
    softplus: &BufView,
) -> Result<()> {
    let rows = rows_for(a, GDN_VALUE_HEADS, "GDN gates a")?;
    ensure_f32(a, "GDN gates a")?;
    ensure_f32(b, "GDN gates b")?;
    ensure!(
        b.elements() == a.elements(),
        "GDN gates b has {} elements, expected {}",
        b.elements(),
        a.elements()
    );
    ensure_bf16_parameter(a_log, GDN_VALUE_HEADS, None, "GDN A_log")?;
    ensure_bf16_parameter(dt_bias, GDN_VALUE_HEADS, None, "GDN dt_bias")?;
    for (view, label) in [
        (g, "g"),
        (beta, "beta"),
        (a_plus, "a_plus"),
        (softplus, "softplus"),
    ] {
        ensure_f32(view, "GDN gates output")?;
        ensure!(
            view.elements() == a.elements(),
            "GDN gates {label} has {} elements, expected {}",
            view.elements(),
            a.elements()
        );
    }

    rec.dispatch(
        &gates_key(),
        &[
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (a_log.buffer(), a_log.offset),
            (dt_bias.buffer(), dt_bias.offset),
            (g.buffer(), g.offset()),
            (beta.buffer(), beta.offset()),
            (a_plus.buffer(), a_plus.offset()),
            (softplus.buffer(), softplus.offset()),
        ],
        &[(rows * GDN_VALUE_HEADS) as u32],
        8,
        DispatchShape::linear(
            (rows * GDN_VALUE_HEADS).div_ceil(ELEM_THREADS),
            ELEM_THREADS,
        ),
    )
}

/// Compile the V5a kernels in this context.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

fn rows_for(view: &BufView, width: usize, label: &str) -> Result<usize> {
    ensure!(
        view.elements() > 0 && view.elements().is_multiple_of(width),
        "{label} length {} is not a non-zero multiple of {width}",
        view.elements()
    );
    let rows = view.elements() / width;
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "{label} supports 1..={MAX_ROWS} rows, got {rows}"
    );
    Ok(rows)
}

fn ensure_f32(view: &BufView, label: &str) -> Result<()> {
    ensure!(
        view.len_bytes() == view.elements() * 4 && view.offset().is_multiple_of(4),
        "{label} must be an aligned f32 BufView"
    );
    Ok(())
}

fn ensure_bf16_parameter(
    tensor: &GpuTensor,
    elements: usize,
    shape: Option<&[usize]>,
    label: &str,
) -> Result<()> {
    ensure!(
        tensor.dtype == DType::BF16,
        "{label} {} has dtype {:?}, expected BF16",
        tensor.name,
        tensor.dtype
    );
    ensure!(
        tensor.elements() == elements,
        "{label} {} has {} elements, expected {elements}",
        tensor.name,
        tensor.elements()
    );
    if let Some(expected) = shape {
        ensure!(
            tensor.shape == expected,
            "{label} {} has shape {:?}, expected {expected:?}",
            tensor.name,
            tensor.shape
        );
    }
    ensure!(
        tensor.offset.is_multiple_of(4),
        "{label} {} has byte offset {}, expected 4-byte alignment",
        tensor.name,
        tensor.offset
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_preserves_the_oracle_arithmetic() {
        for kernel in [KERNEL_CONV1D, KERNEL_SPLIT_L2NORM, KERNEL_GATES] {
            assert!(KERNEL_SOURCE.contains(kernel), "missing MSL {kernel}");
        }
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
        assert!(KERNEL_SOURCE.contains("simd_sum"));
        assert!(KERNEL_SOURCE.contains("log1p"));
        assert!(!KERNEL_SOURCE.contains("fast::"));
        assert!(!KERNEL_SOURCE.contains("atomic"));
        assert!(!KERNEL_SOURCE.contains("rsqrt"));
    }

    #[test]
    fn q_scale_is_the_bf16_scalar_from_the_oracle() {
        assert_eq!(q_scale(), cpu_round_bf16(128f32.powf(-0.5)));
        assert_eq!(q_scale().to_bits() & 0xFFFF, 0);
    }

    #[test]
    fn dimensions_match_the_gdn_contract() {
        assert_eq!(GDN_CONV_DIM, 8192);
        assert_eq!(GDN_CONV_STATE_LEN, 3 * 8192);
        assert_eq!(GDN_KEY_HEADS * GDN_HEAD_DIM, GDN_KEY_DIM);
        assert_eq!(GDN_VALUE_HEADS, 2 * GDN_KEY_HEADS);
        assert_eq!(L2_THREADS, GDN_HEAD_DIM / 4);
    }
}
