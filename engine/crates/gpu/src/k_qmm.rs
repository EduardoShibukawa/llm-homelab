//! V8b — MLX 0.32.2 `qmm`, `qmm_splitk` and `gather_qmm_rhs`.
//!
//! These are the prefill paths (`M >= VL`). Weights are dequantized and
//! rounded to BF16, activations are BF16-rounded, and every output keeps a
//! sequential f32 accumulator in increasing k order. Split-k uses a BF16
//! intermediate per partition followed by the exact MLX column reduction.
//! The implementation uses portable scalar/tiled Metal, never NAX or
//! `simdgroup_matrix` (generation 15), and has no atomic reductions.

use anyhow::{Result, anyhow, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::k_qmv::Qmat;
pub use crate::k_qmv_wide::GatherQmat;

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_qmm.metal");
pub const QMM_Q4: &str = "k_qmm_q4";
pub const QMM_Q8: &str = "k_qmm_q8";
pub const QMM_SPLITK_Q4: &str = "k_qmm_splitk_q4";
pub const QMM_SPLITK_Q8: &str = "k_qmm_splitk_q8";
pub const QMM_SPLITK_REDUCE: &str = "k_qmm_splitk_reduce";
pub const GATHER_RHS_Q4: &str = "k_gather_qmm_rhs_q4";
pub const GATHER_RHS_Q8: &str = "k_gather_qmm_rhs_q8";

pub const QMM_BM: usize = 8;
pub const QMM_BN: usize = 32;
pub const QMM_BK: usize = 32;
pub const QMM_THREADS: usize = 256;
pub const GATHER_RHS_BN: usize = 256;
pub const MAX_SPLIT_K: usize = 256;

pub fn choose_split_k(rows: usize, out: usize, input: usize, group_size: usize) -> usize {
    model::mlx_emu::qk::choose_split_k(rows, out, input, group_size)
}

pub fn qmm_kernel_name(bits: u8) -> &'static str {
    match bits {
        4 => QMM_Q4,
        8 => QMM_Q8,
        _ => "<bits não suportado>",
    }
}

pub fn qmm_splitk_kernel_name(bits: u8) -> &'static str {
    match bits {
        4 => QMM_SPLITK_Q4,
        8 => QMM_SPLITK_Q8,
        _ => "<bits não suportado>",
    }
}

pub fn gather_rhs_kernel_name(bits: u8) -> &'static str {
    match bits {
        4 => GATHER_RHS_Q4,
        8 => GATHER_RHS_Q8,
        _ => "<bits não suportado>",
    }
}

pub fn qmm_shape(out: usize, rows: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: out.div_ceil(QMM_BN),
            height: rows.div_ceil(QMM_BM),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: QMM_THREADS,
            height: 1,
            depth: 1,
        },
    }
}

pub fn qmm_splitk_shape(out: usize, rows: usize, split_k: usize) -> DispatchShape {
    let mut shape = qmm_shape(out, rows);
    shape.threadgroups.depth = split_k;
    shape
}

pub fn splitk_reduce_shape(elements: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: elements.div_ceil(QMM_THREADS),
            height: 1,
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: QMM_THREADS,
            height: 1,
            depth: 1,
        },
    }
}

pub fn gather_rhs_shape(out: usize, pairs: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: out.div_ceil(GATHER_RHS_BN),
            height: pairs,
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: GATHER_RHS_BN,
            height: 1,
            depth: 1,
        },
    }
}

fn validate_common(input: usize, out: usize, group_size: usize, name: &str) -> Result<()> {
    ensure!(input > 0 && out > 0, "{name}: shape degenerada");
    ensure!(
        matches!(group_size, 32 | 64) && input.is_multiple_of(group_size),
        "{name}: K={input} e group_size={group_size} incompatíveis"
    );
    ensure!(
        input.is_multiple_of(QMM_BK),
        "{name}: qmm/gather_qmm_rhs exige K múltiplo de BK=32, recebeu K={input}"
    );
    ensure!(
        u32::try_from(input).is_ok() && u32::try_from(out).is_ok(),
        "{name}: shape {out}x{input} não cabe em u32"
    );
    Ok(())
}

fn validate_qmm(mat: &Qmat, x: &BufView, y: &BufView, rows: usize) -> Result<()> {
    let limit = model::mlx_emu::qk::batch_limit(mat.input, mat.out);
    ensure!(
        rows >= limit,
        "{}: qmm exige M >= VL={limit}, recebeu M={rows}",
        mat.weight.name
    );
    validate_common(mat.input, mat.out, mat.group_size, &mat.weight.name)?;
    let x_elements = rows
        .checked_mul(mat.input)
        .ok_or_else(|| anyhow!("{}: M*K estoura", mat.weight.name))?;
    let y_elements = rows
        .checked_mul(mat.out)
        .ok_or_else(|| anyhow!("{}: M*N estoura", mat.weight.name))?;
    ensure!(
        x.elements() >= x_elements,
        "{}: ativação tem {} elementos, precisa de M*K={x_elements}",
        mat.weight.name,
        x.elements()
    );
    ensure!(
        y.elements() >= y_elements,
        "{}: saída tem {} elementos, precisa de M*N={y_elements}",
        mat.weight.name,
        y.elements()
    );
    ensure!(
        x.element_len_bytes() == x.elements() * 4 && y.element_len_bytes() == y.elements() * 4,
        "qmm usa views f32 para x/y"
    );
    ensure!(
        x.offset().is_multiple_of(4) && y.offset().is_multiple_of(4),
        "qmm: ativação/saída desalinhadas"
    );
    for tensor in [&mat.weight, &mat.scales, &mat.biases] {
        ensure!(
            tensor.offset % 4 == 0,
            "{}: offset {} não alinhado a 4 B",
            tensor.name,
            tensor.offset
        );
    }
    ensure!(
        u32::try_from(rows).is_ok() && u32::try_from(mat.group_size).is_ok(),
        "{}: M/group_size não cabe em u32",
        mat.weight.name
    );
    Ok(())
}

fn dispatch_qmm_tiled(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    output: &BufView,
    rows: usize,
    split_k: usize,
) -> Result<()> {
    let partition = mat.input / split_k;
    let kernel = if split_k == 1 {
        qmm_kernel_name(mat.bits)
    } else {
        qmm_splitk_kernel_name(mat.bits)
    };
    let mut params = vec![
        mat.input as u32,
        mat.out as u32,
        rows as u32,
        mat.group_size as u32,
    ];
    if split_k > 1 {
        params.push(partition as u32);
    }
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (output.buffer(), output.offset()),
        ],
        &params,
        5,
        qmm_splitk_shape(mat.out, rows, split_k),
    )
}

/// Direct `affine_qmm_t`: one BF16 output after a sequential f32 k chain.
/// This is the low-level kernel; [`quantized_matmul`] selects split-k when the
/// MLX dispatcher requires it.
pub fn qmm(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    validate_qmm(mat, x, y, rows)?;
    dispatch_qmm_tiled(rec, mat, x, y, rows, 1)
}

/// `affine_qmm_t_splitk` plus `col_reduce`, encoded as two dispatches in the
/// current command buffer. `partials` is f32 storage holding BF16-rounded
/// values in `[split_k, M, N]` layout.
pub fn qmm_splitk(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<usize> {
    validate_qmm(mat, x, y, rows)?;
    let split_k = choose_split_k(rows, mat.out, mat.input, mat.group_size);
    ensure!(
        split_k > 1,
        "{}: dispatcher escolheu qmm direto (split_k=1)",
        mat.weight.name
    );
    ensure!(
        split_k <= MAX_SPLIT_K,
        "{}: split_k={split_k} acima do caminho col_reduce implementado ({MAX_SPLIT_K})",
        mat.weight.name
    );
    let elements = rows
        .checked_mul(mat.out)
        .and_then(|value| value.checked_mul(split_k))
        .ok_or_else(|| anyhow!("{}: split_k*M*N estoura", mat.weight.name))?;
    ensure!(
        partials.elements() >= elements && partials.element_len_bytes() == partials.elements() * 4,
        "{}: scratch split-k tem {} elementos f32, precisa de {elements}",
        mat.weight.name,
        partials.elements()
    );
    ensure!(
        partials.offset().is_multiple_of(4),
        "scratch split-k desalinhado"
    );
    dispatch_qmm_tiled(rec, mat, x, partials, rows, split_k)?;
    let output_elements = rows * mat.out;
    ensure!(
        u32::try_from(output_elements).is_ok() && u32::try_from(split_k).is_ok(),
        "split-k reduction shape não cabe em u32"
    );
    rec.dispatch(
        &PipelineKey::new(QMM_SPLITK_REDUCE),
        &[
            (partials.buffer(), partials.offset()),
            (y.buffer(), y.offset()),
        ],
        &[rows as u32, mat.out as u32, split_k as u32],
        2,
        splitk_reduce_shape(output_elements),
    )?;
    Ok(split_k)
}

/// MLX dispatch for `M >= VL`. Returns the selected split-k count. The scratch
/// may be reused between calls and only needs `choose_split_k(...) * M * N`
/// f32 elements; it is ignored for direct qmm.
pub fn quantized_matmul(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<usize> {
    let split_k = choose_split_k(rows, mat.out, mat.input, mat.group_size);
    if split_k == 1 {
        qmm(rec, mat, x, y, rows)?;
        Ok(1)
    } else {
        qmm_splitk(rec, mat, x, partials, y, rows)
    }
}

/// SwitchGLU `gather_qmm_rhs`. Rows must already be ordered by nondecreasing
/// expert index, exactly as `_gather_sort` produces when `R >= 64`. Both index
/// arrays stay on the GPU; no readback or intermediate command buffer is used.
pub fn gather_qmm_rhs(
    rec: &mut Recorder<'_>,
    mat: &GatherQmat,
    x: &BufView,
    token_indices: &BufView,
    expert_indices: &BufView,
    y: &BufView,
) -> Result<()> {
    let pairs = token_indices.elements();
    ensure!(mat.experts > 0, "{}: zero experts", mat.weight.name);
    ensure!(
        pairs >= 64 && pairs / mat.experts >= 4,
        "gather_qmm_rhs exige R >= 64 e R/E >= 4; recebeu R={pairs}, E={}",
        mat.experts
    );
    ensure!(
        expert_indices.elements() == pairs,
        "token/expert indices têm comprimentos diferentes"
    );
    validate_common(mat.input, mat.out, mat.group_size, &mat.weight.name)?;
    for indices in [token_indices, expert_indices] {
        ensure!(
            indices.element_len_bytes() == indices.elements() * 4 && indices.offset() % 4 == 0,
            "índices gather devem ser u32 alinhados"
        );
    }
    ensure!(
        x.elements() > 0 && x.elements().is_multiple_of(mat.input),
        "{}: x deve conter linhas inteiras de K={}",
        mat.weight.name,
        mat.input
    );
    let y_elements = pairs
        .checked_mul(mat.out)
        .ok_or_else(|| anyhow!("{}: R*N estoura", mat.weight.name))?;
    ensure!(
        y.elements() >= y_elements,
        "{}: saída tem {} elementos, precisa de R*N={y_elements}",
        mat.weight.name,
        y.elements()
    );
    ensure!(
        x.element_len_bytes() == x.elements() * 4 && y.element_len_bytes() == y.elements() * 4,
        "gather_qmm_rhs usa views f32 para x/y"
    );
    ensure!(
        x.offset().is_multiple_of(4) && y.offset().is_multiple_of(4),
        "gather_qmm_rhs: x/y desalinhados"
    );
    for tensor in [&mat.weight, &mat.scales, &mat.biases] {
        ensure!(
            tensor.offset % 4 == 0,
            "{}: offset {} não alinhado a 4 B",
            tensor.name,
            tensor.offset
        );
    }
    ensure!(
        u32::try_from(pairs).is_ok() && u32::try_from(mat.group_size).is_ok(),
        "gather_qmm_rhs: R/group_size não cabe em u32"
    );
    rec.dispatch(
        &PipelineKey::new(gather_rhs_kernel_name(mat.bits)),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (token_indices.buffer(), token_indices.offset()),
            (expert_indices.buffer(), expert_indices.offset()),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, mat.group_size as u32],
        7,
        gather_rhs_shape(mat.out, pairs),
    )
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_k_rule_matches_the_oracle() {
        let cases = [
            (13, 8192, 2048, 64, 2),
            (23, 8192, 2048, 64, 2),
            (64, 8192, 2048, 64, 1),
            (13, 512, 2048, 64, 32),
            (13, 17, 2048, 32, 64),
            (156, 512, 2048, 64, 4),
            (1024, 8192, 2048, 64, 1),
        ];
        for (rows, out, input, gs, expected) in cases {
            assert_eq!(choose_split_k(rows, out, input, gs), expected);
            assert_eq!(
                model::mlx_emu::qk::choose_split_k(rows, out, input, gs),
                expected
            );
        }
    }

    #[test]
    fn grids_cover_tails_and_partitions() {
        let direct = qmm_shape(37, 23);
        assert_eq!(direct.threadgroups.width, 2);
        assert_eq!(direct.threadgroups.height, 3);
        assert_eq!(direct.threadgroups.depth, 1);
        assert_eq!(direct.threads_per_threadgroup.width, 256);
        let split = qmm_splitk_shape(37, 23, 8);
        assert_eq!(split.threadgroups.depth, 8);
        let reduce = splitk_reduce_shape(23 * 37);
        assert_eq!(reduce.threadgroups.width, 4);
        let gather = gather_rhs_shape(513, 1024);
        assert_eq!(gather.threadgroups.width, 3);
        assert_eq!(gather.threadgroups.height, 1024);
    }

    #[test]
    fn source_has_all_paths_and_no_forbidden_hardware_or_atomics() {
        for name in [
            QMM_Q4,
            QMM_Q8,
            QMM_SPLITK_Q4,
            QMM_SPLITK_Q8,
            QMM_SPLITK_REDUCE,
            GATHER_RHS_Q4,
            GATHER_RHS_Q8,
        ] {
            assert!(KERNEL_SOURCE.contains(name), "kernel {name} ausente");
        }
        assert!(KERNEL_SOURCE.contains("#pragma METAL fp contract(off)"));
        assert!(!KERNEL_SOURCE.contains("fp contract(on)"));
        assert!(!KERNEL_SOURCE.contains("atomic_"));
        assert!(!KERNEL_SOURCE.contains("simdgroup_matrix"));
        assert!(!KERNEL_SOURCE.contains("nax"));
    }
}
