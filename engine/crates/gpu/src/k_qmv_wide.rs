//! V8a — MLX 0.32.2 `qmv_wide` and per-pair `gather_qmv`.
//!
//! `qmv_wide` is used for `2 <= M < batch_limit(K, N)` on Apple generation 15.
//! It dequantizes `scale*q+bias` in plain f32, assigns groups modulo eight
//! lanes, accumulates sequential eight-value subchunks, and reduces with the
//! `shuffle_down(4/2/1)` ladder. It deliberately does not fall back to qmm.
//!
//! Performance layout (does not change the per-(row, vector) arithmetic):
//! one threadgroup carries ALL M vectors, so each quantized weight is read
//! from memory once per dispatch; each lane carries `WIDE_ROWS_PER_LANE`
//! rows; inputs are BF16-rounded once per threadgroup into double-buffered
//! threadgroup memory with a register prefetch of the next chunk. The
//! sub-block MAC uses `fma` only for groups whose products `x*w` are proven
//! exact (then it is bit-identical to the oracle's rounded mul + add); other
//! groups run the literal mul + add (`#pragma METAL fp contract(off)`).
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

/// gather_qmv threadgroup: 2 simdgroups (MLX qmv layout).
pub const THREADS_PER_THREADGROUP: usize = 64;
/// qmv_wide simdgroups per threadgroup (`V8A_WIDE_SIMDGROUPS` in the MSL).
pub const WIDE_SIMDGROUPS: usize = 4;
pub const WIDE_THREADS_PER_THREADGROUP: usize = WIDE_SIMDGROUPS * 32;
/// Output rows per lane slot (`V8A_WIDE_ROWS_PER_LANE` in the MSL).
pub const WIDE_ROWS_PER_LANE: usize = 2;
/// 4 simdgroups x 4 slots of 8 k-lanes x 2 rows per lane.
pub const WIDE_ROWS_PER_THREADGROUP: usize = WIDE_SIMDGROUPS * 4 * WIDE_ROWS_PER_LANE;
/// Widest M with a compiled kernel: VL is 13 or 15 on generation 15, so M
/// never exceeds 14 in qmv_wide.
pub const MAX_WIDE_ROWS: usize = 14;

/// MLX `get_qmv_batch_limit` for generation 15, non-'d' architecture.
pub fn batch_limit(input: usize, output: usize) -> usize {
    model::mlx_emu::qk::batch_limit(input, output)
}

/// MLX splits M into tiles of at most five vectors (`quantized.cpp:558-562`).
/// The tiling does not change the per-vector arithmetic, so this port keeps
/// all M vectors in one threadgroup and reads each quantized weight once per
/// dispatch. The MLX layout is kept here for documentation/tests only.
pub fn mlx_tile_layout(rows: usize) -> (usize, usize) {
    assert!(rows > 0, "qmv_wide tile layout needs at least one row");
    let tiles = rows.div_ceil(5);
    let vecs_per_threadgroup = rows.div_ceil(tiles);
    (tiles, vecs_per_threadgroup)
}

pub fn kernel_name(bits: u8, rows: usize) -> &'static str {
    const Q4: [&str; 13] = [
        "k_qmv_wide_q4_m2",
        "k_qmv_wide_q4_m3",
        "k_qmv_wide_q4_m4",
        "k_qmv_wide_q4_m5",
        "k_qmv_wide_q4_m6",
        "k_qmv_wide_q4_m7",
        "k_qmv_wide_q4_m8",
        "k_qmv_wide_q4_m9",
        "k_qmv_wide_q4_m10",
        "k_qmv_wide_q4_m11",
        "k_qmv_wide_q4_m12",
        "k_qmv_wide_q4_m13",
        "k_qmv_wide_q4_m14",
    ];
    const Q8: [&str; 13] = [
        "k_qmv_wide_q8_m2",
        "k_qmv_wide_q8_m3",
        "k_qmv_wide_q8_m4",
        "k_qmv_wide_q8_m5",
        "k_qmv_wide_q8_m6",
        "k_qmv_wide_q8_m7",
        "k_qmv_wide_q8_m8",
        "k_qmv_wide_q8_m9",
        "k_qmv_wide_q8_m10",
        "k_qmv_wide_q8_m11",
        "k_qmv_wide_q8_m12",
        "k_qmv_wide_q8_m13",
        "k_qmv_wide_q8_m14",
    ];
    match (bits, rows) {
        (4, 2..=MAX_WIDE_ROWS) => Q4[rows - 2],
        (8, 2..=MAX_WIDE_ROWS) => Q8[rows - 2],
        _ => "<bits/M não suportados>",
    }
}

pub fn qmv_wide_shape(out: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: 1,
            height: out.div_ceil(WIDE_ROWS_PER_THREADGROUP),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: WIDE_THREADS_PER_THREADGROUP,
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
        rows <= MAX_WIDE_ROWS,
        "{}: qmv_wide compilado até M={MAX_WIDE_ROWS}, recebeu M={rows}",
        mat.weight.name
    );
    ensure!(
        mat.input.is_multiple_of(mat.group_size) && matches!(mat.group_size, 32 | 64),
        "{}: K={} e group_size={} incompatíveis (group_size 32/64, K múltiplo do grupo)",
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
        x.element_len_bytes() == x.elements() * 4 && y.element_len_bytes() == y.elements() * 4,
        "qmv_wide usa views f32 para x/y"
    );
    ensure!(
        x.offset().is_multiple_of(16) && y.offset().is_multiple_of(4),
        "qmv_wide: ativação (16 B, lida em float4) ou saída (4 B) desalinhadas"
    );
    for tensor in [&mat.weight, &mat.scales, &mat.biases] {
        ensure!(
            tensor.offset % 4 == 0,
            "{}: offset {} não alinhado a 4 B",
            tensor.name,
            tensor.offset
        );
    }
    // The kernel reads whole groups with 16-byte vector loads.
    ensure!(
        mat.weight.offset.is_multiple_of(16),
        "{}: offset {} do peso não alinhado a 16 B (qmv_wide lê o grupo em uint4)",
        mat.weight.name,
        mat.weight.offset
    );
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
    let key = PipelineKey::new(kernel_name(mat.bits, rows))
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
        qmv_wide_shape(mat.out),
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
        ensure!(
            experts > 0 && out > 0 && groups > 0,
            "shape gather degenerado"
        );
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
    ensure!(
        pairs > 0 && pairs < 64,
        "V8a gather_qmv exige 0 < R < 64, recebeu R={pairs}"
    );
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
        mat.input.is_multiple_of(mat.group_size) && mat.group_size >= 4,
        "{}: K/group_size inválidos",
        mat.weight.name
    );
    let fast = mat.is_fast();
    let values_per_thread = k_qmv::values_per_thread(mat.bits, fast);
    ensure!(
        mat.group_size.is_multiple_of(values_per_thread),
        "{}: group_size={} não é múltiplo de values_per_thread={values_per_thread}",
        mat.weight.name,
        mat.group_size
    );
    ensure!(
        x.elements().is_multiple_of(mat.input) && x.elements() > 0,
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
        x.element_len_bytes() == x.elements() * 4 && y.element_len_bytes() == y.elements() * 4,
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
            assert_eq!(mlx_tile_layout(rows), layout, "M={rows}");
        }
    }

    #[test]
    fn grids_cover_output_rows() {
        let shape = qmv_wide_shape(8192);
        assert_eq!(shape.threadgroups.width, 1);
        assert_eq!(shape.threadgroups.height, 8192 / WIDE_ROWS_PER_THREADGROUP);
        assert_eq!(
            shape.threads_per_threadgroup.width,
            WIDE_THREADS_PER_THREADGROUP
        );
        let tail = qmv_wide_shape(1);
        assert_eq!(tail.threadgroups.width, 1);
        assert_eq!(tail.threadgroups.height, 1);
        let gather = gather_qmv_shape(512, 24);
        assert_eq!(gather.threads_per_threadgroup.width, 64);
        assert_eq!(gather.threadgroups.depth, 24);
        assert_eq!(gather.threadgroups.height, 64);
    }

    #[test]
    fn every_wide_width_has_a_kernel() {
        // VL is at most 15, so M in 2..=14 must all resolve.
        for (k, n) in [(2048, 2048), (2048, 8192), (4096, 2048), (4096, 4096)] {
            assert!(batch_limit(k, n) - 1 <= MAX_WIDE_ROWS);
        }
        for bits in [4u8, 8] {
            for rows in 2..=MAX_WIDE_ROWS {
                assert!(
                    kernel_name(bits, rows).starts_with("k_qmv_wide_q"),
                    "M={rows}"
                );
            }
        }
    }

    #[test]
    fn kernel_source_has_wide_and_all_gather_variants() {
        for bits in [4, 8] {
            for rows in 2..=MAX_WIDE_ROWS {
                let name = kernel_name(bits, rows);
                assert!(
                    KERNEL_SOURCE.contains(&format!("{name},")),
                    "kernel {name} ausente"
                );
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
            "simd_shuffle_down(result[r][v], 4)",
            "v8a_qdot_full",
            "v8a_qdot_partial",
        ] {
            assert!(KERNEL_SOURCE.contains(helper), "helper {helper} ausente");
        }
        assert!(
            !KERNEL_SOURCE.contains("atomic_"),
            "reduções não podem usar atomics"
        );
        assert!(
            KERNEL_SOURCE.contains("#pragma METAL fp contract(off)")
                && !KERNEL_SOURCE.contains("fp contract(on)"),
            "qmv_wide precisa de mul e add arredondados separadamente (sem FMA implícita)"
        );
    }
}
