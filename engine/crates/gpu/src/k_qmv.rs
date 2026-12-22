//! V1 — `qmv`/`qmv_fast` (M = 1) no Metal: porta exata dos kernels do MLX
//! 0.32.2 (`kernels/k_qmv.metal`) com o despacho do `dispatch_qmv`
//! (`Q.cpp:1739-1780`, receita em
//! `docs/reference/mlx-0.32.2-quantized-dispatch.md` §1 e §4).
//!
//! O que este módulo garante, e o que o gate `v1_qmv` mede:
//! - **T0 bit a bit** contra o oráculo CPU `model::mlx_emu::qk::forward` com
//!   `rows = 1` (o `qmv_row` do oráculo e o kernel portam a mesma ordem de
//!   soma: somas parciais bf16 de 4 em 4, `fma(scale, accum, sum*bias)`,
//!   `simd_sum` xor, um único arredondamento na saída);
//! - escolha `fast`/`slow` idêntica à do MLX (`N % 8 == 0` e
//!   `K % (vpt·32) == 0`), com os dois caminhos implementados — o lento cobre
//!   matrizes reais como `mlp.shared_expert_gate` (N = 1) e K não múltiplo do
//!   bloco;
//! - determinismo bit-exato entre execuções (sem atomics, cada linha de saída
//!   tem um único lane escritor).

use anyhow::{Context, Result, anyhow, bail, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::pack::{GpuPack, GpuTensor};

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_qmv.metal");

/// Caminho rápido (`qmv_fast_impl`): 2 packs por lane.
pub const KERNEL_FAST_Q4: &str = "k_qmv_fast_q4";
pub const KERNEL_FAST_Q8: &str = "k_qmv_fast_q8";
/// Caminho lento (`qmv_impl`): 1 pack por lane, bloco parcial protegido.
pub const KERNEL_SLOW_Q4: &str = "k_qmv_slow_q4";
pub const KERNEL_SLOW_Q8: &str = "k_qmv_slow_q8";

/// Threads por threadgroup: 2 simdgroups × 32 lanes ( igual ao MLX).
pub const THREADS_PER_THREADGROUP: usize = 64;
/// Linhas de saída por threadgroup (2 simdgroups × 4 resultados).
pub const ROWS_PER_THREADGROUP: usize = 8;

/// `values_per_thread` do kernel (`pack_factor * packs_per_thread`).
pub fn values_per_thread(bits: u8, fast: bool) -> usize {
    let pack_factor = 32 / bits as usize;
    let packs_per_thread = if fast { 2 } else { 1 };
    pack_factor * packs_per_thread
}

/// `block_size` do kernel: `values_per_thread * 32`.
pub fn block_size(bits: u8, fast: bool) -> usize {
    values_per_thread(bits, fast) * 32
}

/// Despacho do MLX (`Q.cpp:147-149`): `fast` exige `N % 8 == 0` e
/// `K % block == 0`; qualquer outra matriz cai no `qmv` protegido.
pub fn selects_fast(out: usize, input: usize, bits: u8) -> bool {
    out.is_multiple_of(ROWS_PER_THREADGROUP) && input.is_multiple_of(block_size(bits, true))
}

/// Uma matriz quantizada affine `[N, K]` (pesos U32 + escalas/viés BF16).
///
/// `bits` e `K` são derivados dos shapes (`kpacked` e `groups * group_size`),
/// como faz o oráculo `QMat`; `group_size` é explícito porque o tronco usa 64
/// e a MTP usa 32.
#[derive(Debug, Clone)]
pub struct Qmat {
    pub weight: GpuTensor,
    pub scales: GpuTensor,
    pub biases: GpuTensor,
    pub out: usize,
    pub input: usize,
    pub group_size: usize,
    pub bits: u8,
}

impl Qmat {
    /// Abre `base.{weight,scales,biases}` do pack (no-copy).
    /// Se não houver scales/biases e o peso for BF16/F16/F32, quantiza on-the-fly
    /// (q8, group_size fornecido) para suportar modelos HF não-quantizados.
    pub fn open(pack: &GpuPack, base: &str, group_size: usize) -> Result<Self> {
        let weight = pack
            .tensor(&format!("{base}.weight"))
            .or_else(|| pack.tensor(base))
            .cloned()
            .ok_or_else(|| anyhow!("tensor {base}.weight ausente no pack"))?;
        let scales = pack.tensor(&format!("{base}.scales")).cloned();
        let biases = pack.tensor(&format!("{base}.biases")).cloned();
        match (scales, biases) {
            (Some(s), Some(b)) => Self::from_tensors(weight, s, b, group_size)
                .with_context(|| format!("{base}: matriz quantizada inválida")),
            _ => Self::from_dense_weight(weight, group_size)
                .with_context(|| format!("{base}: fallback BF16/F16 sem scales/biases")),
        }
    }

    /// Constrói uma Qmat quantizada (q8) a partir de um peso denso BF16/F16/F32.
    fn from_dense_weight(weight: GpuTensor, group_size: usize) -> Result<Self> {
        use loader::DType;
        use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLResource as _, MTLResourceOptions};
        ensure!(
            weight.shape.len() == 2,
            "{}: peso denso deve ser 2D",
            weight.name
        );
        let out = weight.shape[0];
        let input = weight.shape[1];
        ensure!(
            input % group_size == 0,
            "{}: input {input} não múltiplo de group_size {group_size}",
            weight.name
        );
        let groups = input / group_size;
        // read to f32
        let mut data = vec![0f32; out * input];
        match weight.dtype {
            DType::BF16 => {
                let src = weight.as_bf16_u16();
                for (i, &b) in src.iter().enumerate() {
                    data[i] = f32::from_bits((b as u32) << 16);
                }
            }
            DType::F16 => {
                let ptr = weight.buffer().contents().as_ptr() as *const u16;
                let src = unsafe {
                    std::slice::from_raw_parts(ptr.add(weight.offset / 2), weight.elements())
                };
                for (i, &h) in src.iter().enumerate() {
                    data[i] = half::f16::from_bits(h).to_f32();
                }
            }
            DType::F32 => {
                let ptr = weight.buffer().contents().as_ptr() as *const f32;
                let src = unsafe {
                    std::slice::from_raw_parts(ptr.add(weight.offset / 4), weight.elements())
                };
                data.copy_from_slice(src);
            }
            other => bail!(
                "{}: dtype {:?} não suportado para load denso",
                weight.name,
                other
            ),
        }
        // quantize to q8 (8-bit affine per group): 4 values per u32
        let bits: u8 = 8;
        let vals_per_word = 32 / bits as usize; // 4
        let kpacked = input / vals_per_word;
        let mut w_u32 = vec![0u32; out * kpacked];
        let mut scales_bf16 = vec![0u16; out * groups];
        let mut biases_bf16 = vec![0u16; out * groups];
        for r in 0..out {
            for g in 0..groups {
                let base = r * input + g * group_size;
                let mut minv = f32::INFINITY;
                let mut maxv = f32::NEG_INFINITY;
                for i in 0..group_size {
                    let v = data[base + i];
                    if v < minv {
                        minv = v;
                    }
                    if v > maxv {
                        maxv = v;
                    }
                }
                let mut scale = (maxv - minv) / 255.0;
                if scale == 0.0 {
                    scale = 1.0;
                }
                let bias = minv;
                let s_bits =
                    ((scale.to_bits() + 0x7fff + ((scale.to_bits() >> 16) & 1)) >> 16) as u16;
                let b_bits =
                    ((bias.to_bits() + 0x7fff + ((bias.to_bits() >> 16) & 1)) >> 16) as u16;
                scales_bf16[r * groups + g] = s_bits;
                biases_bf16[r * groups + g] = b_bits;
                let s = f32::from_bits((s_bits as u32) << 16);
                let b = f32::from_bits((b_bits as u32) << 16);
                let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
                for i in 0..group_size {
                    let q = ((data[base + i] - b) * inv).round().clamp(0.0, 255.0) as u32;
                    let col = g * group_size + i;
                    let word_index = r * kpacked + col / vals_per_word;
                    let shift = (col % vals_per_word) * bits as usize;
                    w_u32[word_index] |= (q & 0xFF) << shift;
                }
            }
        }
        let device = weight.buffer().device();
        let mk = |bytes: &[u8], label: &str| -> Result<GpuTensor> {
            let buf = unsafe {
                device.newBufferWithBytes_length_options(
                    std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    bytes.len(),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or_else(|| anyhow!("alloc {label}"))?;
            Ok(GpuTensor::detached(
                label.to_string(),
                "synthetic".to_string(),
                buf,
                0,
                vec![],
                DType::U32,
            ))
        };
        let w_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(w_u32.as_ptr() as *const u8, w_u32.len() * 4) };
        let s_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(scales_bf16.as_ptr() as *const u8, scales_bf16.len() * 2)
        };
        let b_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(biases_bf16.as_ptr() as *const u8, biases_bf16.len() * 2)
        };
        let w_name = weight.name.clone();
        let wt = mk(w_bytes, &w_name)?;
        let st = mk(s_bytes, &format!("{w_name}.scales"))?;
        let bt = mk(b_bytes, &format!("{w_name}.biases"))?;
        // fix shapes/dtypes
        let wt = GpuTensor {
            shape: vec![out, kpacked],
            dtype: DType::U32,
            ..wt
        };
        let st = GpuTensor {
            shape: vec![out, groups],
            dtype: DType::BF16,
            ..st
        };
        let bt = GpuTensor {
            shape: vec![out, groups],
            dtype: DType::BF16,
            ..bt
        };
        Self::from_tensors(wt, st, bt, group_size)
    }

    /// Constrói a partir dos três tensores (pack no-copy ou arena sintética).
    pub fn from_tensors(
        weight: GpuTensor,
        scales: GpuTensor,
        biases: GpuTensor,
        group_size: usize,
    ) -> Result<Self> {
        ensure!(group_size > 0, "group_size deve ser positivo");
        ensure!(
            weight.shape.len() == 2,
            "peso {} tem shape {:?}, esperado 2-D [N, kpacked]",
            weight.name,
            weight.shape
        );
        ensure!(
            scales.shape.len() == 2 && biases.shape.len() == 2,
            "scales/biases de {} devem ser 2-D [N, groups]",
            weight.name
        );
        ensure!(
            scales.shape == biases.shape,
            "biases {:?} diferente de scales {:?} em {}",
            biases.shape,
            scales.shape,
            weight.name
        );
        let out = weight.shape[0];
        let kpacked = weight.shape[1];
        let groups = scales.shape[1];
        ensure!(
            scales.shape[0] == out,
            "scales {} têm {} linhas, esperado {out}",
            scales.name,
            scales.shape[0]
        );
        ensure!(groups > 0 && out > 0, "{}: shape degenerada", weight.name);
        let input = groups
            .checked_mul(group_size)
            .ok_or_else(|| anyhow!("{}: K estoura", weight.name))?;
        // bits: kpacked = K * bits / 32 — exatamente uma das duas possibilidades.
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
            out,
            input,
            group_size,
            bits,
        })
    }

    /// Caminho que o despachador do MLX escolheria para esta matriz.
    pub fn is_fast(&self) -> bool {
        selects_fast(self.out, self.input, self.bits)
    }

    /// Nome do kernel MSL escolhido por [`qmv`] para esta matriz.
    pub fn kernel_name(&self) -> &'static str {
        match (self.is_fast(), self.bits) {
            (true, 4) => KERNEL_FAST_Q4,
            (true, 8) => KERNEL_FAST_Q8,
            (false, 4) => KERNEL_SLOW_Q4,
            (false, 8) => KERNEL_SLOW_Q8,
            _ => "<bits não suportado>",
        }
    }

    /// Bytes lidos por dispatch (pesos + escalas + viés + ativação), mesma
    /// convenção de contagem do microbench da V0b.
    pub fn bytes_per_dispatch(&self) -> usize {
        self.weight.byte_len() + self.scales.byte_len() + self.biases.byte_len() + self.input * 4
    }
}

/// Grade: eixo y cobre as linhas em blocos de 8 (2 simdgroups × 4 resultados).
pub fn qmv_shape(out: usize) -> DispatchShape {
    DispatchShape {
        threadgroups: MTLSize {
            width: 1,
            height: out.div_ceil(ROWS_PER_THREADGROUP),
            depth: 1,
        },
        threads_per_threadgroup: MTLSize {
            width: THREADS_PER_THREADGROUP,
            height: 1,
            depth: 1,
        },
    }
}

/// Um dispatch de `qmv`/`qmv_fast` (M = 1) de `mat` sobre a ativação `x`,
/// escrevendo `y`. `x` e `y` são visões f32 da arena; o kernel arredonda x a
/// bf16 (como o `astype` do op) e guarda a saída bf16 dentro do f32.
pub fn qmv(rec: &mut Recorder<'_>, mat: &Qmat, x: &BufView, y: &BufView) -> Result<()> {
    let fast = mat.is_fast();
    let values_per_thread = values_per_thread(mat.bits, fast);
    let input = mat.input;
    let out = mat.out;

    ensure!(
        input.is_multiple_of(mat.group_size),
        "{}: K={input} não é múltiplo de gs={}",
        mat.weight.name,
        mat.group_size
    );
    ensure!(
        mat.group_size.is_multiple_of(values_per_thread),
        "{}: gs={} não é múltiplo de values_per_thread={values_per_thread} (caminho {})",
        mat.weight.name,
        mat.group_size,
        if fast { "fast" } else { "slow" }
    );
    ensure!(
        input.is_multiple_of(4),
        "{}: K={input} precisa ser múltiplo de 4 (somas de 4 nibbles)",
        mat.weight.name
    );
    ensure!(
        x.elements() >= input,
        "{}: ativação com {} elementos < K={input}",
        mat.weight.name,
        x.elements()
    );
    ensure!(
        y.len_bytes() >= out * 4,
        "{}: saída de {} B não cabe N={out}",
        mat.weight.name,
        y.len_bytes()
    );
    ensure!(
        u32::try_from(input).is_ok() && u32::try_from(out).is_ok(),
        "{}: shapes {}x{} não cabem em u32",
        mat.weight.name,
        out,
        input
    );
    // Alinhamento natural das leituras do kernel (words de 32 bits).
    for (tensor, label) in [
        (&mat.weight, "peso"),
        (&mat.scales, "scales"),
        (&mat.biases, "biases"),
    ] {
        ensure!(
            tensor.offset % 4 == 0,
            "{} {} está no offset {}, não alinhado a 4 B",
            label,
            tensor.name,
            tensor.offset
        );
    }
    ensure!(
        x.offset().is_multiple_of(4) && y.offset().is_multiple_of(4),
        "ativação/saída desalinhadas: x+{} y+{}",
        x.offset(),
        y.offset()
    );

    let kernel = match (fast, mat.bits) {
        (true, 4) => KERNEL_FAST_Q4,
        (true, 8) => KERNEL_FAST_Q8,
        (false, 4) => KERNEL_SLOW_Q4,
        (false, 8) => KERNEL_SLOW_Q8,
        _ => return Err(anyhow!("bits {} não suportado", mat.bits)),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[input as u32, out as u32, mat.group_size as u32],
        5,
        qmv_shape(out),
    )
}

/// Uma projeção quantizada `[rows, K] -> [rows, N]` no despacho do
/// `quantized_matmul` do MLX 0.32.2 (receita §1): `qmv` para M = 1,
/// `qmv_wide` para `2 <= M < VL` e `qmm`/split-k para `M >= VL`.
pub fn project(
    rec: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let limit = crate::k_qmv_wide::batch_limit(mat.input, mat.out);
    let x_rows = crate::k_attn::sub_f32(x, rows * mat.input)?;
    let y_rows = crate::k_attn::sub_f32(y, rows * mat.out)?;
    if rows == 1 {
        qmv(rec, mat, &x_rows, &y_rows)
    } else if rows < limit {
        crate::k_qmv_wide::qmv_wide(rec, mat, &x_rows, &y_rows, rows)
    } else {
        crate::k_attn::qmm_batched(rec, mat, &x_rows, &y_rows, rows)
    }
}

/// Compila os kernels da V1 neste contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_has_all_four_variants() {
        for kernel in [
            KERNEL_FAST_Q4,
            KERNEL_FAST_Q8,
            KERNEL_SLOW_Q4,
            KERNEL_SLOW_Q8,
        ] {
            assert!(
                KERNEL_SOURCE.contains(kernel),
                "kernel {kernel} ausente do MSL"
            );
        }
        for helper in [
            "round_to_bf16",
            "load_qmv_x",
            "qdot_full",
            "qdot_partial",
            "simd_sum",
        ] {
            assert!(
                KERNEL_SOURCE.contains(helper),
                "helper {helper} ausente do MSL"
            );
        }
    }

    #[test]
    fn dispatch_rule_matches_the_mlx_dispatcher() {
        // (N, K, bits) -> fast?
        let cases = [
            // lm_head q8 (248320 x 2048): N % 8 == 0, K % 256 == 0 -> fast
            ((248_320, 2_048, 8u8), true),
            // in_proj_qkv q4 da camada 0 (8192 x 2048): K % 512 == 0 -> fast
            ((8_192, 2_048, 4), true),
            // out_proj q8 de uma GDN (2048 x 4096) -> fast
            ((2_048, 4_096, 8), true),
            // MTP q_proj q4/g32 (8192 x 2048): K % 512 == 0 -> fast
            ((8_192, 2_048, 4), true),
            // shared_expert_gate q8 (N = 1): N % 8 != 0 -> lento
            ((1, 2_048, 8), false),
            // N múltiplo de 8 mas K não múltiplo do bloco -> lento
            ((64, 2_112, 4), false),
            ((64, 2_112, 8), false),
            // N não múltiplo de 8 -> lento (mesmo com K alinhado)
            ((1_004, 2_048, 8), false),
            ((64, 96, 4), false),
            ((64, 96, 8), false),
        ];
        for ((n, k, bits), expected) in cases {
            assert_eq!(
                selects_fast(n, k, bits),
                expected,
                "despacho de N={n} K={k} {bits}bits deveria ser {}",
                if expected { "fast" } else { "slow" }
            );
        }
    }

    #[test]
    fn values_per_thread_and_block_match_the_kernel() {
        assert_eq!((values_per_thread(4, true), block_size(4, true)), (16, 512));
        assert_eq!((values_per_thread(8, true), block_size(8, true)), (8, 256));
        assert_eq!(
            (values_per_thread(4, false), block_size(4, false)),
            (8, 256)
        );
        assert_eq!(
            (values_per_thread(8, false), block_size(8, false)),
            (4, 128)
        );
    }

    #[test]
    fn grid_covers_eight_rows_per_threadgroup() {
        let fast = qmv_shape(8_192);
        assert_eq!(fast.threadgroups.width, 1);
        assert_eq!(fast.threadgroups.height, 1_024);
        assert_eq!(fast.threadgroups.depth, 1);
        assert_eq!(fast.threads_per_threadgroup.width, 64);
        // caminho lento: ceil(N/8) threadgroups, a última tile recuada
        let slow = qmv_shape(1);
        assert_eq!(slow.threadgroups.height, 1);
        let odd = qmv_shape(9);
        assert_eq!(odd.threadgroups.height, 2);
    }
}
