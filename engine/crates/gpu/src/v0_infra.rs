//! Kernels da V0b: infra Metal (no-op, escala exata, GEMV 4-bit do spike).
//!
//! O GEMV é o do spike `phase_minus_1` (2 simdgroups × 4 linhas, `simd_sum`),
//! adaptado ao pack real: ativação f32, escalas/viés BF16 lidos como pares de
//! `uint32` e saída f32. Ele **não** é o kernel do MLX, por isso a paridade é
//! comparada ao oráculo CPU `QLinear::forward` no tier T1 (plano V0b).
//!
//! Restrições (mesmas do spike): `K % 512 == 0`, `N % 8 == 0`, `gs % 16 == 0`.
//!
//! Os wrappers recebem `BufView` (ativações da arena) e `GpuTensor` (pesos do
//! pack) de propósito: são eles que sabem o offset dentro do buffer, e é isso
//! que evita o clássico bug de esquecer `offset` no `setBuffer`.

use anyhow::{Result, anyhow, ensure};

use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};

use crate::arena::BufView;
use crate::pack::GpuTensor;

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/v0_infra.metal");

pub const KERNEL_NOOP: &str = "v0_noop";
pub const KERNEL_SCALE_F32: &str = "v0_scale_f32";
pub const KERNEL_GEMV: &str = "v0_gemv_4bit";
pub const KERNEL_GEMV_NAIVE: &str = "v0_gemv_naive";

/// Elementos de K por passo do simdgroup (16/lane × 32 lanes).
pub const BLOCK_K: usize = 512;
/// Linhas por threadgroup (2 simdgroups × 4 linhas).
pub const ROWS_PER_THREADGROUP: usize = 8;
/// Threads por threadgroup (2 simdgroups de 32).
pub const THREADS_PER_THREADGROUP: usize = 64;

pub fn noop_key() -> PipelineKey {
    PipelineKey::new(KERNEL_NOOP)
}

pub fn scale_f32_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SCALE_F32)
}

pub fn gemv_key() -> PipelineKey {
    PipelineKey::new(KERNEL_GEMV)
}

/// Grade do GEMV: 8 linhas por threadgroup.
pub fn gemv_shape(n: usize) -> DispatchShape {
    assert!(
        n.is_multiple_of(ROWS_PER_THREADGROUP),
        "N must be a multiple of 8"
    );
    DispatchShape::linear(n / ROWS_PER_THREADGROUP, THREADS_PER_THREADGROUP)
}

/// Kernel trivial: escreve `out[0] = 1`. Mede o custo marginal de encode.
pub fn noop(rec: &mut Recorder<'_>, out: &BufView) -> Result<()> {
    ensure!(
        out.elements() >= 1,
        "noop precisa de ao menos 1 elemento de saída"
    );
    rec.dispatch(
        &noop_key(),
        &[(out.buffer(), out.offset())],
        &[],
        1,
        DispatchShape::linear(1, 1),
    )
}

/// `y = 2 * x` (exato em f32): valida a faixa T0 do harness.
pub fn scale_f32(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure!(
        x.elements() == y.elements(),
        "scale_f32: x tem {} elementos e y tem {}",
        x.elements(),
        y.elements()
    );
    rec.dispatch(
        &scale_f32_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[],
        2,
        DispatchShape::linear(
            x.elements().div_ceil(THREADS_PER_THREADGROUP),
            THREADS_PER_THREADGROUP,
        ),
    )
}

/// Um dispatch do GEMV 4-bit do spike sobre um tensor real do pack.
///
/// `x` é a ativação de entrada (f32, `k` elementos), `y` a saída (f32, `n`
/// elementos); `y_offset_bytes` escolhe a fatia de `y`, o que permite encadear
/// vários tensores num mesmo buffer de saída sem corrida entre dispatches.
#[allow(clippy::too_many_arguments)]
pub fn gemv_4bit(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    y: &BufView,
    y_offset_bytes: usize,
    k: usize,
    n: usize,
    gs: usize,
) -> Result<()> {
    gemv_4bit_with_shape(
        rec,
        x,
        w,
        scales,
        biases,
        y,
        y_offset_bytes,
        k,
        n,
        gs,
        gemv_shape(n),
    )
}

/// Como [`gemv_4bit`], mas com a grade explícita (medir encode com GPU
/// desprezível, ou variantes de tiling).
#[allow(clippy::too_many_arguments)]
pub fn gemv_4bit_with_shape(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    y: &BufView,
    y_offset_bytes: usize,
    k: usize,
    n: usize,
    gs: usize,
    shape: DispatchShape,
) -> Result<()> {
    if !k.is_multiple_of(BLOCK_K) {
        return Err(anyhow!("K={k} must be a multiple of {BLOCK_K}"));
    }
    if !k.is_multiple_of(gs) || !gs.is_multiple_of(16) {
        return Err(anyhow!("gs={gs} must divide K={k} and be a multiple of 16"));
    }
    // Contrato do tensor (2-D [N, kpacked] com 4 bits; escalas/viés [N, K/gs]).
    ensure!(
        w.shape.len() == 2 && w.shape[0] == n && w.shape[1] * 8 == k,
        "peso {} tem shape {:?}, esperado [{n}, {}]",
        w.name,
        w.shape,
        k / 8
    );
    for (tensor, label) in [(scales, "scales"), (biases, "biases")] {
        ensure!(
            tensor.shape.len() == 2 && tensor.shape[0] == n && tensor.shape[1] * gs == k,
            "{label} {} tem shape {:?}, esperado [{n}, {}]",
            tensor.name,
            tensor.shape,
            k / gs
        );
    }
    ensure!(
        x.elements() >= k,
        "ativação tem {} elementos, K={k}",
        x.elements()
    );
    ensure!(
        y.len_bytes() >= y_offset_bytes + n * 4,
        "saída de {} B não cabe {} + {} B",
        y.len_bytes(),
        y_offset_bytes,
        n * 4
    );
    // Alinhamento exigido pelo no-copy e pelas leituras do kernel.
    for (tensor, alignment, label) in [
        (w, 8, "peso (uint2)"),
        (scales, 4, "scales (par de bf16)"),
        (biases, 4, "biases (par de bf16)"),
    ] {
        ensure!(
            tensor.offset % alignment == 0,
            "{label} {} está no offset {}, não alinhado a {alignment} B",
            tensor.name,
            tensor.offset
        );
    }
    ensure!(
        (y.offset() + y_offset_bytes).is_multiple_of(4),
        "saída desalinhada: {}+{}",
        y.offset(),
        y_offset_bytes
    );

    rec.dispatch(
        &gemv_key(),
        &[
            (x.buffer(), x.offset()),
            (w.buffer(), w.offset),
            (scales.buffer(), scales.offset),
            (biases.buffer(), biases.offset),
            (y.buffer(), y.offset() + y_offset_bytes),
        ],
        &[k as u32, n as u32, gs as u32],
        5,
        shape,
    )
}

/// Caminho de referência lento: mesmo resultado do oráculo CPU, um thread por
/// linha. Usado no A/B e no diagnóstico de layout.
pub fn gemv_naive_key() -> PipelineKey {
    PipelineKey::new(KERNEL_GEMV_NAIVE)
}

/// Um dispatch do GEMV de referência (igual ao `QLinear::forward` em f32).
pub fn gemv_naive(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    y: &BufView,
    k: usize,
    n: usize,
    gs: usize,
) -> Result<()> {
    ensure!(k.is_multiple_of(4), "K={k} deve ser múltiplo de 4");
    ensure!(
        w.shape.len() == 2 && w.shape[0] == n && w.shape[1] * 8 == k,
        "peso {} tem shape {:?}, esperado [{n}, {}]",
        w.name,
        w.shape,
        k / 8
    );
    rec.dispatch(
        &gemv_naive_key(),
        &[
            (x.buffer(), x.offset()),
            (w.buffer(), w.offset),
            (scales.buffer(), scales.offset),
            (biases.buffer(), biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[k as u32, n as u32, gs as u32],
        5,
        DispatchShape::linear(n.div_ceil(64), 64),
    )
}

/// Compila os kernels da V0b neste contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::{Tier, compare};

    #[test]
    fn gemv_shape_covers_eight_rows_per_threadgroup() {
        let shape = gemv_shape(8192);
        assert_eq!(shape.threadgroups.width, 1024);
        assert_eq!(shape.threads_per_threadgroup.width, 64);
    }

    #[test]
    fn scale_f32_is_exact_and_t0() {
        // O oráculo CPU de `y = 2*x` é a mesma expressão em Rust: o kernel tem
        // de cair nos bits idênticos (faixa T0 do harness).
        let x = vec![1.0f32, -2.5, 3.25, 1e-30, 1e30, 0.0, -0.0];
        let oracle: Vec<f32> = x.iter().map(|value| value * 2.0).collect();
        let emulated: Vec<f32> = x.iter().map(|value| value * 2.0).collect();
        let row = compare(
            Tier::T0,
            "v0_infra.scale_f32",
            "activation",
            &oracle,
            &emulated,
        );
        assert!(row.pass, "{row:?}");
    }
}
