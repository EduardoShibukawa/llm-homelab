//! V8a — MLX 0.32.2 `qmv_wide` and per-pair `gather_qmv`.
//!
//! `qmv_wide` is used for `2 <= M < batch_limit(K, N)` on Apple generation 15.
//! It dequantizes `scale*q+bias` in plain f32, assigns groups modulo eight
//! lanes, accumulates sequential eight-value subchunks, and reduces with the
//! `shuffle_down(4/2/1)` ladder. It deliberately does not fall back to qmm.
//!
//! `gather_qmv` handles the SwitchGLU verify regime `R = tokens*top_k < 64`:
//! each `tid.z` is one `(token, expert)` pair, reads both indices on the GPU,
//! and uses the exact M=1 qmv/qmv_fast arithmetic from V1. No index readback
//! or intermediate command buffer is needed.

use anyhow::{Context, Result, anyhow, ensure};
use backend::{ConstValue, DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::k_qmv::{self, Qmat};
use crate::pack::{GpuPack, GpuTensor};

pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_qmv_wide.metal");
pub const KERNEL_GATHER_FAST_Q4: &str = "k_gather_qmv_fast_q4";
pub const KERNEL_GATHER_FAST_Q8: &str = "k_gather_qmv_fast_q8";
pub const KERNEL_GATHER_SLOW_Q4: &str = "k_gather_qmv_slow_q4";
pub const KERNEL_GATHER_SLOW_Q8: &str = "k_gather_qmv_slow_q8";

pub const THREADS_PER_THREADGROUP: usize = 64;
pub const WIDE_ROWS_PER_THREADGROUP: usize = 8;
pub const MAX_VECS_PER_THREADGROUP: usize = 5;

/// MLX `get_qmv_batch_limit` for generation 15, non-'d' architecture.
pub fn batch_limit(input: usize, output: usize) -> usize {
    model::mlx_emu::qk::batch_limit(input, output)
}

/// `n_tiles=ceil(M/5)`, then the smallest equal vector tile that fills them.
/// This is the dispatch in MLX `quantized.cpp:558-562`.
pub fn tile_layout(rows: usize) -> (usize, usize) {
    assert!(rows > 0, "qmv_wide tile layout needs at least one row");
    let tiles = rows.div_ceil(MAX_VECS_PER_THREADGROUP);
    let vecs_per_threadgroup = rows.div_ceil(tiles);
    (tiles, vecs_per_threadgroup)
}

pub fn kernel_name(bits: u8, vecs_per_threadgroup: usize) -> &'static str {
    match (bits, vecs_per_threadgroup) {
        (4, 2) => "k_qmv_wide_q4_v2",
        (4, 3) => "k_qmv_wide_q4_v3",
        (4, 4) => "k_qmv_wide_q4_v4",
        (4, 5) => "k_qmv_wide_q4_v5",
        (8, 2) => "k_qmv_wide_q8_v2",
        (8, 3) => "k_qmv_wide_q8_v3",
        (8, 4) => "k_qmv_wide_q8_v4",
        (8, 5) => "k_qmv_wide_q8_v5",
        _ => "<bits/vecs não suportados>",
    }
}

pub fn qmv_wide_shape(rows: usize, out: usize) -> DispatchShape {
    let (tiles, _) = tile_layout(rows);
    DispatchShape {
        threadgroups: MTLSize {
            width: tiles,
            height: out.div_ceil(WIDE_ROWS_PER_THREADGROUP),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: THREADS_PER_THREADGROUP,
            height: 1,
            depth: 1,
        },
    }
}

/// Weight+scale+bias bytes plus all input rows, matching V1's convention.
pub fn bytes_per_dispatch(mat: &Qmat, rows: usize) -> usize {
    mat.bytes_per_dispatch() + (rows - 1) * mat.input * 4
}

fn validate_wide(mat: &Qmat, x: &BufView, y: &BufView, rows: usize) -> Result<()> {
    let limit = batch_limit(mat.input, mat.out);
    ensure!(
        (2..limit).contains(&rows),
        "{}: qmv_wide exige 2 <= M < VL={limit}, recebeu M={rows}; não cair em qmm para M < VL",
        mat.weight.name
    );
    ensure!(
        mat.input % mat.group_size == 0
            && mat.group_size % 8 == 0
            && mat.group_size <= 64,
        "{}: K={} e group_size={} incompatíveis com sub-blocos de 8/tile compartilhado (máx. 64)",
        mat.weight.name,
        mat.input,
        mat.group_size
    );
    ensure!(
        x.elements() >= rows * mat.input,
        "{}: ativação tem {} elementos, precisa de M*K={}",
        mat.weight.name,
        x.elements(),
        rows * mat.input
    );
    ensure!(
        y.elements() >= rows * mat.out,
        "{}: saída tem {} elementos, precisa de M*N={}",
        mat.weight.name,
        y.elements(),
        rows * mat.out
    );
    ensure!(
        x.element_len_bytes() == x.elements() * 4
            && y.element_len_bytes() == y.elements() * 4,
        "qmv_wide usa views f32 para x/y"
    );
    ensure!(
        x.offset() % 4 == 0 && y.offset() % 4 == 0,
        "qmv_wide: ativação/saída desalinhadas"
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
        u32::try_from(mat.input).is_ok()
            && u32::try_from(mat.out).is_ok()
            && u32::try_from(rows).is_ok()
            && u32::try_from(mat.group_size).is_ok(),
        "{}: shape/group_size não cabe em u32",
        mat.weight.name
    );
    Ok(())
}

/// One `qmv_wide` dispatch. `x` is `[M,K]` and `y` is row-major `[M,N]`.
pub fn qmv_wide(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    validate_wide(mat, x, y, rows)?;
    let (_, vecs_per_threadgroup) = tile_layout(rows);
    let key = PipelineKey::new(kernel_name(mat.bits, vecs_per_threadgroup))
        .with("V8A_GROUP_SIZE", ConstValue::U32(mat.group_size as u32));
    rec.dispatch(
        &key,
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[mat.input as u32, mat.out as u32, rows as u32],
        5,
        qmv_wide_shape(rows, mat.out),
    )
}

/// A 3-D `[experts, N, ...]` quantized projection used by SwitchGLU.
#[derive(Debug, Clone)]
pub struct GatherQmat {
    pub weight: GpuTensor,
    pub scales: GpuTensor,
    pub biases: GpuTensor,
    pub experts: usize,
    pub out: usize,
    pub input: usize,
    pub group_size: usize,
    pub bits: u8,
}

impl GatherQmat {
    pub fn open(pack: &GpuPack, base: &str, group_size: usize) -> Result<Self> {
        let weight = pack
            .tensor(&format!("{base}.weight"))
            .cloned()
            .ok_or_else(|| anyhow!("tensor {base}.weight ausente no pack"))?;
        let scales = pack
            .tensor(&format!("{base}.scales"))
            .cloned()
            .ok_or_else(|| anyhow!("tensor {base}.scales ausente no pack"))?;
        let biases = pack
            .tensor(&format!("{base}.biases"))
            .cloned()
            .ok_or_else(|| anyhow!("tensor {base}.biases ausente no pack"))?;
        Self::from_tensors(weight, scales, biases, group_size)
            .with_context(|| format!("{base}: matriz gather inválida"))
    }

    pub fn from_tensors(
        weight: GpuTensor,
        scales: GpuTensor,
        biases: GpuTensor,
        group_size: usize,
    ) -> Result<Self> {
        ensure!(group_size > 0, "group_size deve ser positivo");
        ensure!(
            weight.shape.len() == 3 && scales.shape.len() == 3 && biases.shape.len() == 3,
            "gather exige pesos/scales/biases 3-D: {:?} {:?} {:?}",
            weight.shape,
            scales.shape,
            biases.shape
        );
        ensure!(
            scales.shape == biases.shape,
            "biases {:?} diferente de scales {:?}",
            biases.shape,
            scales.shape
        );
        let experts = weight.shape[0];
        let out = weight.shape[1];
        let kpacked = weight.shape[2];
        let groups = scales.shape[2];
        ensure!(
            scales.shape[0] == experts && scales.shape[1] == out,
            "scales {:?} incompatíveis com peso {:?}",
            scales.shape,
            weight.shape
        );
        ensure!(experts > 0 && out > 0 && groups > 0, "shape gather degenerado");
        let input = groups
            .checked_mul(group_size)
            .ok_or_else(|| anyhow!("{}: K estoura", weight.name))?;
        let bits = if kpacked * 8 == input {
            4
        } else if kpacked * 4 == input {
            8
        } else {
            return Err(anyhow!(
                "{}: kpacked={kpacked}, groups={groups}, group_size={group_size} não fecham 4 nem 8 bits",
                weight.name
            ));
        };
        Ok(Self {
            weight,
            scales,
            biases,
            experts,
            out,
            input,
            group_size,
            bits,
        })
    }

    pub fn is_fast(&self) -> bool {
        k_qmv::selects_fast(self.out, self.input, self.bits)
    }

    pub fn kernel_name(&self) -> &'static str {
        match (self.is_fast(), self.bits) {
            (true, 4) => KERNEL_GATHER_FAST_Q4,
            (true, 8) => KERNEL_GATHER_FAST_Q8,
            (false, 4) => KERNEL_GATHER_SLOW_Q4,
            (false, 8) => KERNEL_GATHER_SLOW_Q8,
            _ => "<bits não suportado>",
        }
    }
}

pub fn gather_qmv_shape(out: usize, pairs: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: 1,
            height: out.div_ceil(k_qmv::ROWS_PER_THREADGROUP),
            depth: pairs,
        },
        threads_per_threadgroup: MTLSize {
            width: THREADS_PER_THREADGROUP,
            height: 1,
            depth: 1,
        },
    }
}

/// Gather for `R < 64`; `token_indices[r]` selects an x row and
/// `expert_indices[r]` selects a weight expert. Both stay on the GPU.
pub fn gather_qmv(
    rec: &mut Recorder<'_>,
    mat: &GatherQmat,
    x: &BufView,
    token_indices: &BufView,
    expert_indices: &BufView,
    y: &BufView,
) -> Result<()> {
    let pairs = token_indices.elements();
    ensure!(pairs > 0 && pairs < 64, "V8a gather_qmv exige 0 < R < 64, recebeu R={pairs}");
    ensure!(
        expert_indices.elements() == pairs,
        "token/expert indices têm comprimentos {} e {}",
        pairs,
        expert_indices.elements()
    );
    for indices in [token_indices, expert_indices] {
        ensure!(
            indices.element_len_bytes() == indices.elements() * 4 && indices.offset() % 4 == 0,
            "índices gather devem ser u32 alinhados"
        );
    }
    ensure!(
        mat.input % mat.group_size == 0 && mat.group_size >= 4,
        "{}: K/group_size inválidos",
        mat.weight.name
    );
    let fast = mat.is_fast();
    let values_per_thread = k_qmv::values_per_thread(mat.bits, fast);
    ensure!(
        mat.group_size % values_per_thread == 0,
        "{}: group_size={} não é múltiplo de values_per_thread={values_per_thread}",
        mat.weight.name,
        mat.group_size
    );
    ensure!(
        x.elements() % mat.input == 0 && x.elements() > 0,
        "{}: x deve conter linhas inteiras de K={}",
        mat.weight.name,
        mat.input
    );
    ensure!(
        y.elements() >= pairs * mat.out,
        "{}: saída com {} elementos, precisa de R*N={}",
        mat.weight.name,
        y.elements(),
        pairs * mat.out
    );
    ensure!(
        x.element_len_bytes() == x.elements() * 4
            && y.element_len_bytes() == y.elements() * 4,
        "gather_qmv usa views f32 para x/y"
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
        u32::try_from(mat.input).is_ok()
            && u32::try_from(mat.out).is_ok()
            && u32::try_from(mat.group_size).is_ok(),
        "{}: shape/group_size não cabe em u32",
        mat.weight.name
    );
    rec.dispatch(
        &PipelineKey::new(mat.kernel_name()),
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
        gather_qmv_shape(mat.out, pairs),
    )
}

pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_limit_matches_generation_15_mlx() {
        assert_eq!(batch_limit(2048, 2048), 13);
        assert_eq!(batch_limit(4096, 2048), 15);
        assert_eq!(batch_limit(2048, 4096), 15);
        assert_eq!(batch_limit(2048, 8192), 13);
        assert_eq!(batch_limit(4096, 4096), 15);
        assert_eq!(batch_limit(8192, 2048), 13);
    }

    #[test]
    fn vector_tiles_match_mlx_dispatch() {
        let expected = [
            (2, (1, 2)),
            (3, (1, 3)),
            (4, (1, 4)),
            (5, (1, 5)),
            (6, (2, 3)),
            (7, (2, 4)),
            (8, (2, 4)),
            (9, (2, 5)),
            (10, (2, 5)),
            (11, (3, 4)),
            (12, (3, 4)),
        ];
        for (rows, layout) in expected {
            assert_eq!(tile_layout(rows), layout, "M={rows}");
        }
    }

    #[test]
    fn grids_cover_output_and_input_tiles() {
        let shape = qmv_wide_shape(8, 8192);
        assert_eq!(shape.threadgroups.width, 2);
        assert_eq!(shape.threadgroups.height, 1024);
        assert_eq!(shape.threads_per_threadgroup.width, 64);
        let tail = qmv_wide_shape(12, 1);
        assert_eq!(tail.threadgroups.width, 3);
        assert_eq!(tail.threadgroups.height, 1);
        let gather = gather_qmv_shape(512, 24);
        assert_eq!(gather.threadgroups.depth, 24);
        assert_eq!(gather.threadgroups.height, 64);
    }

    #[test]
    fn kernel_source_has_wide_and_all_gather_variants() {
        for bits in [4, 8] {
            for vecs in 2..=MAX_VECS_PER_THREADGROUP {
                let name = kernel_name(bits, vecs);
                assert!(KERNEL_SOURCE.contains(name), "kernel {name} ausente");
            }
        }
        for name in [
            KERNEL_GATHER_FAST_Q4,
            KERNEL_GATHER_FAST_Q8,
            KERNEL_GATHER_SLOW_Q4,
            KERNEL_GATHER_SLOW_Q8,
        ] {
            assert!(KERNEL_SOURCE.contains(name), "kernel {name} ausente");
        }
        for helper in [
            "v8a_dequantize_8",
            "simd_shuffle_down(result[v], 4)",
            "v8a_qdot_full",
            "v8a_qdot_partial",
        ] {
            assert!(KERNEL_SOURCE.contains(helper), "helper {helper} ausente");
        }
        assert!(!KERNEL_SOURCE.contains("atomic_"), "reduções não podem usar atomics");
    }
}
