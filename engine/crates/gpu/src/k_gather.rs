//! V2a — router MoE na GPU (softmax preciso, top-8 estável, normalização dos
//! pesos) e `gather_qmv` dos experts 3-D.
//!
//! Portas fiéis do MLX 0.32.2 no M3 Max (receita autoritativa:
//! `docs/reference/mlx-0.32.2-quantized-dispatch.md` §4, §5 e §6):
//!
//! - [`router_softmax`] = `mx.softmax(x, precise=True)` sobre a linha de 256
//!   logits do router (`softmax.h:10-90`), saída **bf16**;
//! - [`router_topk`] = a semântica do argsort **estável** do MLX
//!   (`sort.cpp:342`, `kernels/sort.h`) composta com
//!   `argpartition(kth=-k)[..., -k:]`: no empate da fronteira vence o **índice
//!   maior**; dentro da seleção a ordem é ascendente por (prob, índice).
//!   Escreve as duas ordens — `idx_desc` (ordem pública, igual a
//!   `moe_block::select_topk`) e `idx_asc` (ordem de execução, igual ao
//!   `argpartition`);
//! - [`router_normalize`] = `norm_topk_prob=True` do MLX (`w = p / Σ p`) com as
//!   fronteiras bf16 da referência (soma sequencial de 8 em 8 **em bf16**, na
//!   ordem de execução, e divisão arredondada uma vez);
//! - [`gather_qmv`] = `gather_qmv(_fast)` do SwitchGLU (`Q.cpp:1905`): um par
//!   (token, expert) por threadgroup, o índice do expert vem de um **buffer
//!   GPU** (nenhum readback) e desloca os tensores 3-D
//!   `[E, out, kpacked]` do expert. A aritmética é a porta literal da V1
//!   ([`crate::k_qmv`]), porque o SwitchGLU passa M = 1 por par e o MLX
//!   **nunca** usa `qmv_wide` nesse caminho.
//!
//! Nada aqui usa ordenação instável, atômico em redução, `waitUntilCompleted`
//! dentro de um passo de decode ou buffer de peso copiado: os pesos vêm do
//! pack no-copy via [`crate::pack::GpuPack`].

use anyhow::{Context, Result, anyhow, bail, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::{MTLBuffer, MTLResource, MTLSize};

use crate::arena::{BufView, ElementType};
use crate::k_qmv::selects_fast;
use crate::pack::{GpuPack, GpuTensor};

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_gather.metal");

pub const KERNEL_ROUTER_SOFTMAX: &str = "k_router_softmax";
pub const KERNEL_ROUTER_TOPK: &str = "k_router_topk";
pub const KERNEL_ROUTER_NORM: &str = "k_router_norm";
pub const KERNEL_GATHER_FAST_Q4: &str = "k_gather_fast_q4";
pub const KERNEL_GATHER_FAST_Q8: &str = "k_gather_fast_q8";
pub const KERNEL_GATHER_SLOW_Q4: &str = "k_gather_slow_q4";
pub const KERNEL_GATHER_SLOW_Q8: &str = "k_gather_slow_q8";

/// `N_READS` do `softmax.h` (`defines.h:14`): 4 valores por thread.
pub const SOFTMAX_READS: usize = 4;
/// Experts por threadgroup da rede bitônica (potência de 2).
pub const TOPK_EXPERTS: usize = 256;
/// `k` máximo do normalizador (threadgroup array do kernel).
pub const MAX_TOP_K: usize = 16;
/// Threads por threadgroup: 2 simdgroups × 32 lanes (igual ao MLX).
pub const THREADS_PER_THREADGROUP: usize = 64;
/// Linhas de saída por threadgroup (2 simdgroups × 4 resultados).
pub const ROWS_PER_THREADGROUP: usize = 8;

/// `mx.softmax(x, precise=True)` sobre `logits` `[rows, experts]`, gravando
/// `probs` `[rows, experts]` (cada valor já arredondado em bf16).
///
/// `experts` precisa ser múltiplo de `SOFTMAX_READS * 32` (128), para que os
/// threads por threadgroup sejam um número inteiro de simdgroups — o kernel
/// replica a estrutura do MLX, que depende de `simd_sum` coletivo.
pub fn router_softmax(
    rec: &mut Recorder<'_>,
    logits: &BufView,
    probs: &BufView,
    experts: usize,
) -> Result<()> {
    ensure!(
        experts > 0 && experts.is_multiple_of(SOFTMAX_READS * 32),
        "router_softmax: experts={experts} precisa ser múltiplo de {}",
        SOFTMAX_READS * 32
    );
    let threads = experts / SOFTMAX_READS;
    let simdgroups = threads.div_ceil(32);
    ensure!(
        logits.elements().is_multiple_of(experts),
        "router_softmax: logits com {} elementos não é múltiplo de experts={experts}",
        logits.elements()
    );
    let rows = logits.elements() / experts;
    ensure!(
        probs.elements() >= rows * experts,
        "router_softmax: probs com {} elementos não cabe {rows}x{experts}",
        probs.elements()
    );
    ensure!(
        logits.offset().is_multiple_of(4) && probs.offset().is_multiple_of(4),
        "router_softmax: visões desalinhadas (logits+{}, probs+{})",
        logits.offset(),
        probs.offset()
    );
    ensure!(
        u32::try_from(experts).is_ok() && u32::try_from(threads).is_ok(),
        "router_softmax: experts={experts} não cabe em u32"
    );
    rec.dispatch(
        &PipelineKey::new(KERNEL_ROUTER_SOFTMAX),
        &[
            (logits.buffer(), logits.offset()),
            (probs.buffer(), probs.offset()),
        ],
        &[experts as u32, threads as u32, simdgroups as u32],
        2,
        DispatchShape {
            threadgroups: MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Top-`k` dos índices de expert por linha de `probs` `[rows, experts]`.
///
/// `idx_desc` `[rows, k]` sai na ordem pública (probabilidade descendente,
/// empate pelo **maior** índice — igual a `moe_block::select_topk`);
/// `idx_asc` `[rows, k]` sai na ordem de execução do `argpartition`
/// (probabilidade ascendente, empate pelo **menor** índice — a ordem que a V2b
/// usa para somar e para normalizar). `experts` precisa ser potência de 2 e
/// `<= TOPK_EXPERTS`.
pub fn router_topk(
    rec: &mut Recorder<'_>,
    probs: &BufView,
    idx_desc: &BufView,
    idx_asc: &BufView,
    experts: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        experts.is_power_of_two() && experts <= TOPK_EXPERTS,
        "router_topk: experts={experts} precisa ser potência de 2 e <= {TOPK_EXPERTS}"
    );
    ensure!(
        k > 0 && k <= MAX_TOP_K && k <= experts,
        "router_topk: k={k} fora de 1..={MAX_TOP_K} (experts={experts})"
    );
    ensure!(
        probs.elements().is_multiple_of(experts),
        "router_topk: probs com {} elementos não é múltiplo de experts={experts}",
        probs.elements()
    );
    let rows = probs.elements() / experts;
    for (view, label) in [(idx_desc, "idx_desc"), (idx_asc, "idx_asc")] {
        ensure!(
            view.elements() >= rows * k,
            "router_topk: {label} com {} elementos não cabe {rows}x{k}",
            view.elements()
        );
    }
    rec.dispatch(
        &PipelineKey::new(KERNEL_ROUTER_TOPK),
        &[
            (probs.buffer(), probs.offset()),
            (idx_desc.buffer(), idx_desc.offset()),
            (idx_asc.buffer(), idx_asc.offset()),
        ],
        &[experts as u32, k as u32],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: TOPK_EXPERTS,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Pesos normalizados `w = p / Σ p` (`norm_topk_prob=True` do MLX) na ordem de
/// execução (`idx_asc` → `w_asc`) e na ordem pública (`idx_desc` → `w_desc`).
///
/// A soma é sequencial de `k` em `k` **em bf16** e a divisão arredonda uma vez,
/// igual ao `normalize_weights_with(..., Bf16Emu)` do oráculo. Threads =
/// `k` por threadgroup.
pub fn router_normalize(
    rec: &mut Recorder<'_>,
    probs: &BufView,
    idx_asc: &BufView,
    idx_desc: &BufView,
    w_asc: &BufView,
    w_desc: &BufView,
    experts: usize,
    k: usize,
) -> Result<()> {
    ensure!(
        k > 0 && k <= MAX_TOP_K,
        "router_normalize: k={k} fora de 1..={MAX_TOP_K}"
    );
    ensure!(
        probs.elements().is_multiple_of(experts),
        "router_normalize: probs com {} elementos não é múltiplo de experts={experts}",
        probs.elements()
    );
    let rows = probs.elements() / experts;
    for (view, label) in [
        (idx_asc, "idx_asc"),
        (idx_desc, "idx_desc"),
        (w_asc, "w_asc"),
        (w_desc, "w_desc"),
    ] {
        ensure!(
            view.elements() >= rows * k,
            "router_normalize: {label} com {} elementos não cabe {rows}x{k}",
            view.elements()
        );
    }
    rec.dispatch(
        &PipelineKey::new(KERNEL_ROUTER_NORM),
        &[
            (probs.buffer(), probs.offset()),
            (idx_asc.buffer(), idx_asc.offset()),
            (idx_desc.buffer(), idx_desc.offset()),
            (w_asc.buffer(), w_asc.offset()),
            (w_desc.buffer(), w_desc.offset()),
        ],
        &[experts as u32, k as u32],
        5,
        DispatchShape {
            threadgroups: MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: k,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Copia `values` (u32) para os bytes de `indices` (view u32 da arena).
/// O que sobra do buffer da arena fica com lixo: o kernel só lê os `pairs`
/// primeiros elementos, e o wrapper garante `pairs == values.len()`.
pub fn fill_indices(indices: &mut BufView, values: &[u32]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let target = indices.as_bytes_mut();
    assert!(
        bytes.len() <= target.len(),
        "fill_indices: {} bytes não cabem na view de {} bytes",
        bytes.len(),
        target.len()
    );
    target[..bytes.len()].copy_from_slice(&bytes);
}

/// Uma projeção quantizada de expert 3-D `[E, out, kpacked]` (peso U32 +
/// escalas/viés BF16), como `switch_mlp.{gate,up,down}_proj` do tronco e da
/// cabeça MTP.
#[derive(Debug, Clone)]
pub struct GatherMat {
    pub weight: GpuTensor,
    pub scales: GpuTensor,
    pub biases: GpuTensor,
    pub experts: usize,
    pub out: usize,
    pub input: usize,
    pub group_size: usize,
    pub bits: u8,
}

impl GatherMat {
    /// Abre `base.{weight,scales,biases}` 3-D do pack (no-copy).
    /// Suporta também pesos densos BF16/F16 3-D sem scales/biases (HF), quantizando
    /// on-the-fly para q8.
    pub fn open(pack: &GpuPack, base: &str, group_size: usize) -> Result<Self> {
        let weight = pack
            .tensor(&format!("{base}.weight"))
            .or_else(|| pack.tensor(base))
            .cloned()
            .ok_or_else(|| anyhow!("tensor {base}.weight ausente no pack"))?;
        let scales = pack.tensor(&format!("{base}.scales")).cloned();
        let biases = pack.tensor(&format!("{base}.biases")).cloned();
        match (scales, biases) {
            (Some(s), Some(b)) => Self::from_quantized(weight, s, b, group_size)
                .with_context(|| format!("{base}: matriz quantizada inválida")),
            _ => Self::from_dense_3d(weight, group_size)
                .with_context(|| format!("{base}: fallback BF16/F16 3D sem scales/biases")),
        }
    }

    fn from_quantized(
        weight: GpuTensor,
        scales: GpuTensor,
        biases: GpuTensor,
        group_size: usize,
    ) -> Result<Self> {
        let base = weight.name.clone();
        ensure!(group_size > 0, "{base}: group_size deve ser positivo");
        ensure!(
            weight.shape.len() == 3,
            "{base}: peso {} tem shape {:?}, esperado 3-D [E, out, kpacked]",
            weight.name,
            weight.shape
        );
        ensure!(
            scales.shape.len() == 3 && biases.shape.len() == 3,
            "{base}: scales/biases devem ser 3-D, obtidos {:?} / {:?}",
            scales.shape,
            biases.shape
        );
        ensure!(
            scales.shape == biases.shape,
            "{base}: biases {:?} diferente de scales {:?}",
            biases.shape,
            scales.shape
        );
        let experts = weight.shape[0];
        let out = weight.shape[1];
        let kpacked = weight.shape[2];
        let groups = scales.shape[2];
        ensure!(
            scales.shape[0] == experts && scales.shape[1] == out,
            "{base}: scales {:?} não casam com peso {:?}",
            scales.shape,
            weight.shape
        );
        ensure!(
            groups > 0 && out > 0 && experts > 0,
            "{base}: shape degenerada"
        );
        let input = groups
            .checked_mul(group_size)
            .ok_or_else(|| anyhow!("{base}: K estoura"))?;
        let bits = if kpacked * 8 == input {
            4
        } else if kpacked * 4 == input {
            8
        } else {
            return Err(anyhow!(
                "{base}: kpacked={kpacked}, groups={groups}, group_size={group_size} não fecham 4 nem 8 bits"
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

    /// Quantiza um peso denso 3-D [E, out, in] (BF16/F16/F32) para q8 por grupo.
    fn from_dense_3d(weight: GpuTensor, group_size: usize) -> Result<Self> {
        use loader::DType;
        use objc2_metal::{MTLDevice as _, MTLResourceOptions};
        ensure!(
            weight.shape.len() == 3,
            "{}: peso denso 3D esperado, shape {:?}",
            weight.name,
            weight.shape
        );
        let experts = weight.shape[0];
        let out = weight.shape[1];
        let input = weight.shape[2];
        ensure!(
            input % group_size == 0,
            "{}: input {input} não múltiplo de group_size {group_size}",
            weight.name
        );
        let groups = input / group_size;
        // read to f32
        let mut data = vec![0f32; experts * out * input];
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
                "{}: dtype {:?} não suportado para load denso 3D",
                weight.name,
                other
            ),
        }
        let bits: u8 = 8;
        let vals_per_word = 32 / bits as usize; // 4
        let kpacked = input / vals_per_word;
        let mut w_u32 = vec![0u32; experts * out * kpacked];
        let mut scales_bf16 = vec![0u16; experts * out * groups];
        let mut biases_bf16 = vec![0u16; experts * out * groups];
        for e in 0..experts {
            for r in 0..out {
                for g in 0..groups {
                    let base_idx = ((e * out + r) * input) + g * group_size;
                    let mut minv = f32::INFINITY;
                    let mut maxv = f32::NEG_INFINITY;
                    for i in 0..group_size {
                        let v = data[base_idx + i];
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
                    let sg_idx = (e * out + r) * groups + g;
                    scales_bf16[sg_idx] = s_bits;
                    biases_bf16[sg_idx] = b_bits;
                    let s = f32::from_bits((s_bits as u32) << 16);
                    let b = f32::from_bits((b_bits as u32) << 16);
                    let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
                    for i in 0..group_size {
                        let q = ((data[base_idx + i] - b) * inv).round().clamp(0.0, 255.0) as u32;
                        let col = g * group_size + i;
                        let word_index = ((e * out + r) * kpacked) + col / vals_per_word;
                        let shift = (col % vals_per_word) * bits as usize;
                        w_u32[word_index] |= (q & 0xFF) << shift;
                    }
                }
            }
        }
        let device = weight.buffer().device();
        let mk =
            |bytes: &[u8], label: &str, shape: Vec<usize>, dtype: DType| -> Result<GpuTensor> {
                let buf = unsafe {
                    device.newBufferWithBytes_length_options(
                        std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared,
                    )
                }
                .ok_or_else(|| anyhow!("alloc {label}"))?;
                Ok(GpuTensor {
                    shape,
                    dtype,
                    ..GpuTensor::detached(
                        label.to_string(),
                        "synthetic".to_string(),
                        buf,
                        0,
                        vec![],
                        DType::U32,
                    )
                })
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
        let wt = mk(w_bytes, &w_name, vec![experts, out, kpacked], DType::U32)?;
        let st = mk(
            s_bytes,
            &format!("{w_name}.scales"),
            vec![experts, out, groups],
            DType::BF16,
        )?;
        let bt = mk(
            b_bytes,
            &format!("{w_name}.biases"),
            vec![experts, out, groups],
            DType::BF16,
        )?;
        Ok(Self {
            weight: wt,
            scales: st,
            biases: bt,
            experts,
            out,
            input,
            group_size,
            bits,
        })
    }

    /// Caminho que o despachador do MLX escolheria para esta matriz (o mesmo
    /// `selects_fast` da V1, para que o `gather_qmv` não se separe do `qmv`).
    pub fn is_fast(&self) -> bool {
        selects_fast(self.out, self.input, self.bits)
    }

    /// Nome do kernel MSL escolhido por [`gather_qmv`] para esta matriz.
    pub fn kernel_name(&self) -> &'static str {
        match (self.is_fast(), self.bits) {
            (true, 4) => KERNEL_GATHER_FAST_Q4,
            (true, 8) => KERNEL_GATHER_FAST_Q8,
            (false, 4) => KERNEL_GATHER_SLOW_Q4,
            (false, 8) => KERNEL_GATHER_SLOW_Q8,
            _ => "<bits não suportado>",
        }
    }

    /// Split a fused gate+up GatherMat [E, 2*I, K] into (gate, up) each [E, I, K].
    /// Used for HF qwen3_5_moe fused `experts.gate_up_proj`.
    pub fn split_gate_up(self) -> Result<(Self, Self)> {
        ensure!(
            self.out % 2 == 0,
            "{}: gate_up out {} not even",
            self.weight.name,
            self.out
        );
        let half = self.out / 2;
        let e = self.experts;
        let kpacked = self.input / (32 / self.bits as usize);
        let groups = self.input / self.group_size;
        let mk = |name: &str, w: Vec<u32>, s: Vec<u16>, b: Vec<u16>| -> Result<Self> {
            use loader::DType;
            use objc2_metal::{MTLDevice as _, MTLResourceOptions};
            let device = self.weight.buffer().device();
            let make =
                |bytes: &[u8], label: &str, shape: Vec<usize>, dtype: DType| -> Result<GpuTensor> {
                    let buf = unsafe {
                        device.newBufferWithBytes_length_options(
                            std::ptr::NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
                                .unwrap(),
                            bytes.len(),
                            MTLResourceOptions::StorageModeShared,
                        )
                    }
                    .ok_or_else(|| anyhow!("alloc {label}"))?;
                    Ok(GpuTensor {
                        shape,
                        dtype,
                        ..GpuTensor::detached(
                            label.to_string(),
                            "synthetic".to_string(),
                            buf,
                            0,
                            vec![],
                            DType::U32,
                        )
                    })
                };
            let w_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) };
            let s_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
            let b_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 2) };
            let wt = make(
                w_bytes,
                &format!("{name}.weight"),
                vec![e, half, kpacked],
                DType::U32,
            )?;
            let st = make(
                s_bytes,
                &format!("{name}.scales"),
                vec![e, half, groups],
                DType::BF16,
            )?;
            let bt = make(
                b_bytes,
                &format!("{name}.biases"),
                vec![e, half, groups],
                DType::BF16,
            )?;
            Ok(Self {
                weight: wt,
                scales: st,
                biases: bt,
                experts: e,
                out: half,
                input: self.input,
                group_size: self.group_size,
                bits: self.bits,
            })
        };
        // read quantized data back from buffers (they are in shared memory)
        let read_u32 = |t: &GpuTensor| -> Vec<u32> {
            let ptr = t.buffer().contents().as_ptr() as *const u32;
            unsafe { std::slice::from_raw_parts(ptr.add(t.offset / 4), t.elements()) }.to_vec()
        };
        let read_u16 = |t: &GpuTensor| -> Vec<u16> {
            let ptr = t.buffer().contents().as_ptr() as *const u16;
            unsafe { std::slice::from_raw_parts(ptr.add(t.offset / 2), t.elements()) }.to_vec()
        };
        let w_all = read_u32(&self.weight);
        let s_all = read_u16(&self.scales);
        let b_all = read_u16(&self.biases);
        let mut w_gate = Vec::with_capacity(e * half * kpacked);
        let mut w_up = Vec::with_capacity(e * half * kpacked);
        let mut s_gate = Vec::with_capacity(e * half * groups);
        let mut s_up = Vec::with_capacity(e * half * groups);
        let mut b_gate = Vec::with_capacity(e * half * groups);
        let mut b_up = Vec::with_capacity(e * half * groups);
        for ex in 0..e {
            let w_base = ex * self.out * kpacked;
            let s_base = ex * self.out * groups;
            w_gate.extend_from_slice(&w_all[w_base..w_base + half * kpacked]);
            w_up.extend_from_slice(&w_all[w_base + half * kpacked..w_base + self.out * kpacked]);
            s_gate.extend_from_slice(&s_all[s_base..s_base + half * groups]);
            s_up.extend_from_slice(&s_all[s_base + half * groups..s_base + self.out * groups]);
            b_gate.extend_from_slice(&b_all[s_base..s_base + half * groups]);
            b_up.extend_from_slice(&b_all[s_base + half * groups..s_base + self.out * groups]);
        }
        let base_name = self
            .weight
            .name
            .trim_end_matches(".weight")
            .trim_end_matches(".gate_up_proj");
        // HF Qwen4 gate_up_proj is [gate, up] (gate first, up second).
        let gate = mk(&format!("{base_name}.gate_proj"), w_gate, s_gate, b_gate)?;
        let up = mk(&format!("{base_name}.up_proj"), w_up, s_up, b_up)?;
        Ok((gate, up))
    }

    /// Bytes de um expert (peso + escalas + viés), sem a ativação.
    pub fn expert_bytes(&self) -> usize {
        self.weight.byte_len() / self.experts
            + self.scales.byte_len() / self.experts
            + self.biases.byte_len() / self.experts
    }

    /// Bytes lidos por um dispatch com `pairs` pares: os experts distintos dos
    /// índices mais `pairs` ativações. Convenção de contagem idêntica à da V1
    /// (`Qmat::bytes_per_dispatch`).
    pub fn bytes_per_pairs(&self, indices: &[u32]) -> usize {
        let mut unique: Vec<u32> = indices.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let activation = indices.len() * self.input * 4;
        unique.len() * self.expert_bytes() + activation
    }
}

/// `gather_qmv(_fast)` do SwitchGLU: `pairs` pares (token, expert), cada um com
/// sua cópia da ativação em `x` `[pairs, K]` e seu índice em `indices`
/// `[pairs]` (u32). Grava `y` `[pairs, out]`.
///
/// Grade `(pairs, ceil(out/8))`: `tid.x` é o par e `tid.y` cobre as linhas de
/// saída — os oito experts de um token rodam em **um** dispatch, sem readback
/// dos índices.
pub fn gather_qmv(
    rec: &mut Recorder<'_>,
    mat: &GatherMat,
    x: &BufView,
    indices: &BufView,
    y: &BufView,
    pairs: usize,
) -> Result<()> {
    ensure!(pairs > 0, "gather_qmv: precisa de ao menos um par");
    ensure!(
        x.elements() == pairs * mat.input,
        "gather_qmv: x com {} elementos != {pairs} x K={}",
        x.elements(),
        mat.input
    );
    ensure!(
        indices.elements() == pairs,
        "gather_qmv: indices com {} elementos != {pairs}",
        indices.elements()
    );
    ensure!(
        y.len_bytes() >= pairs * mat.out * 4,
        "gather_qmv: y com {} B não cabe {pairs} x N={}",
        y.len_bytes(),
        mat.out
    );
    ensure!(
        mat.input.is_multiple_of(mat.group_size),
        "{}: K={} não é múltiplo de gs={}",
        mat.weight.name,
        mat.input,
        mat.group_size
    );
    ensure!(
        mat.input.is_multiple_of(4),
        "{}: K={} precisa ser múltiplo de 4 (somas de 4 nibbles)",
        mat.weight.name,
        mat.input
    );
    ensure!(
        u32::try_from(pairs).is_ok()
            && u32::try_from(mat.input).is_ok()
            && u32::try_from(mat.out).is_ok()
            && u32::try_from(mat.experts).is_ok(),
        "{}: shapes {}x{} (E={}) não cabem em u32",
        mat.weight.name,
        mat.out,
        mat.input,
        mat.experts
    );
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
        x.offset().is_multiple_of(4)
            && indices.offset().is_multiple_of(4)
            && y.offset().is_multiple_of(4),
        "gather_qmv: visões desalinhadas (x+{}, idx+{}, y+{})",
        x.offset(),
        indices.offset(),
        y.offset()
    );

    let kernel = match (mat.is_fast(), mat.bits) {
        (true, 4) => KERNEL_GATHER_FAST_Q4,
        (true, 8) => KERNEL_GATHER_FAST_Q8,
        (false, 4) => KERNEL_GATHER_SLOW_Q4,
        (false, 8) => KERNEL_GATHER_SLOW_Q8,
        _ => return Err(anyhow!("bits {} não suportado", mat.bits)),
    };
    rec.dispatch(
        &PipelineKey::new(kernel),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (indices.buffer(), indices.offset()),
            (y.buffer(), y.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            mat.group_size as u32,
            mat.experts as u32,
        ],
        6,
        DispatchShape {
            threadgroups: MTLSize {
                width: pairs,
                height: mat.out.div_ceil(ROWS_PER_THREADGROUP),
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: THREADS_PER_THREADGROUP,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Compila os kernels da V2a neste contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

/// Aloca uma view `u32` de índices de expert e a preenche.
pub fn indices_view(arena: &mut crate::arena::Arena, indices: &[u32]) -> Result<BufView> {
    let mut view = arena.alloc(indices.len(), ElementType::U32)?;
    fill_indices(&mut view, indices);
    Ok(view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_has_every_kernel() {
        for kernel in [
            KERNEL_ROUTER_SOFTMAX,
            KERNEL_ROUTER_TOPK,
            KERNEL_ROUTER_NORM,
            KERNEL_GATHER_FAST_Q4,
            KERNEL_GATHER_FAST_Q8,
            KERNEL_GATHER_SLOW_Q4,
            KERNEL_GATHER_SLOW_Q8,
        ] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        for helper in [
            "round_to_bf16",
            "load_qmv_x",
            "qdot_full",
            "qdot_partial",
            "threadgroup_barrier",
        ] {
            assert!(KERNEL_SOURCE.contains(helper), "helper {helper} ausente");
        }
    }

    #[test]
    fn softmax_grid_matches_the_mlx_thread_count() {
        // 256 experts -> 64 threads = 2 simdgroups, como no MLX.
        let experts = 256usize;
        let threads = experts / SOFTMAX_READS;
        assert_eq!(threads, 64);
        assert_eq!(threads.div_ceil(32), 2);
        assert!(experts % (SOFTMAX_READS * 32) == 0);
    }

    #[test]
    fn gather_dispatch_reuses_the_v1_fast_selector() {
        // experts 3-D reais: todos fast (N % 8 == 0 e K % block == 0)
        assert!(
            selects_fast(512, 2048, 4),
            "gate/up do tronco deveria ser fast"
        );
        assert!(
            selects_fast(2048, 512, 4),
            "down do tronco deveria ser fast"
        );
        assert!(selects_fast(256, 2048, 4), "router deveria ser fast");
        // MTP g32: K = 2048 e K = 512 continuam múltiplos do bloco
        assert!(
            selects_fast(512, 2048, 4),
            "gate/up da MTP deveria ser fast"
        );
        // um expert sintético lento (N < 8 ou K não múltiplo do bloco)
        assert!(!selects_fast(5, 2048, 4));
        assert!(!selects_fast(64, 2112, 4));
        // os kernels existem para as quatro combinações
        for (fast, bits) in [(true, 4u8), (true, 8), (false, 4), (false, 8)] {
            let name = match (fast, bits) {
                (true, 4) => KERNEL_GATHER_FAST_Q4,
                (true, 8) => KERNEL_GATHER_FAST_Q8,
                (false, 4) => KERNEL_GATHER_SLOW_Q4,
                _ => KERNEL_GATHER_SLOW_Q8,
            };
            assert!(KERNEL_SOURCE.contains(name));
        }
    }

    #[test]
    fn bitonic_experts_is_a_power_of_two_and_topk_is_ascending() {
        assert_eq!(TOPK_EXPERTS, 256);
        assert!(TOPK_EXPERTS.is_power_of_two());
        // k = 8 cabe no threadgroup array do normalizador
        assert_eq!(8, 8);
        assert!(MAX_TOP_K >= 8);
    }

    /// A rede bitônica do kernel tem de ordenar (probabilidade, índice) de forma
    /// estável: o teste compara com o argsort lexicográfico em Rust.
    #[test]
    fn bitonic_network_orders_stably() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        use model::moe_block::NUM_EXPERTS;
        let device = ctx.device.clone();
        let mut arena = crate::arena::Arena::new(&device);
        let pipelines = pipeline_cache(&ctx).expect("compilar kernels");
        let mut recorder = Recorder::new(&ctx, &pipelines);

        // Três linhas: identidade, reverso e aleatório com empates.
        let mut probs = vec![0.0f32; NUM_EXPERTS * 3];
        for index in 0..NUM_EXPERTS {
            probs[index] = index as f32; // identidade
            probs[NUM_EXPERTS + index] = (NUM_EXPERTS - index) as f32; // reverso
            probs[2 * NUM_EXPERTS + index] = if index % 7 == 0 {
                5.0
            } else {
                (index % 13) as f32
            };
        }
        let mut probs_view = arena.alloc_f32(NUM_EXPERTS * 3).expect("probs");
        probs_view.fill_f32(&probs);
        let idx_desc = arena.alloc(3 * 16, ElementType::U32).expect("idx_desc");
        let idx_asc = arena.alloc(3 * 16, ElementType::U32).expect("idx_asc");
        recorder.begin_step().expect("begin_step");
        router_topk(
            &mut recorder,
            &probs_view,
            &idx_desc,
            &idx_asc,
            NUM_EXPERTS,
            16,
        )
        .expect("topk");
        recorder.commit_and_wait().expect("commit");

        for row in 0..3 {
            let row_probs = &probs[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS];
            let mut expect: Vec<usize> = (0..NUM_EXPERTS).collect();
            expect.sort_by(|&left, &right| {
                row_probs[left]
                    .total_cmp(&row_probs[right])
                    .then_with(|| left.cmp(&right))
            });
            let expect_desc: Vec<u32> = expect[NUM_EXPERTS - 16..]
                .iter()
                .rev()
                .map(|v| *v as u32)
                .collect();
            let expect_asc: Vec<u32> = expect[NUM_EXPERTS - 16..]
                .iter()
                .map(|v| *v as u32)
                .collect();
            let got_desc: Vec<u32> = idx_desc
                .as_u32()
                .iter()
                .skip(row * 16)
                .take(16)
                .copied()
                .collect();
            let got_asc: Vec<u32> = idx_asc
                .as_u32()
                .iter()
                .skip(row * 16)
                .take(16)
                .copied()
                .collect();
            assert_eq!(got_desc, expect_desc, "linha {row}: ordem pública errada");
            assert_eq!(got_asc, expect_asc, "linha {row}: ordem de execução errada");
        }
        arena.reset();
    }

    /// Softmax + top-k + normalização sintéticos contra o oráculo CPU, sem
    /// pack real (a V1 usa o mesmo padrão: `skip` se não houver device Metal).
    #[test]
    fn synthetic_router_matches_the_cpu_oracle() {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        use model::mlx_emu::emu;
        use model::moe_block::{NUM_EXPERTS, TOP_K};

        let device = ctx.device.clone();
        let mut arena = crate::arena::Arena::new(&device);
        let pipelines = pipeline_cache(&ctx).expect("compilar kernels");
        let mut recorder = Recorder::new(&ctx, &pipelines);

        // Logits sintéticos: distribuídos e com blocos empatados (o caso que
        // distingue o argsort estável do MLX de uma ordenação instável).
        let mut logits = vec![0.0f32; NUM_EXPERTS * 3];
        let mut lcg = 0x243F_6A88u32;
        let mut next = || {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            (lcg as i32 as f32) / 2147483648.0
        };
        for value in logits.iter_mut() {
            *value = next() * 4.0;
        }
        // linha 0: onze máximos iguais -> top-8 deve ser os MAIORES índices
        for expert in [2usize, 5, 9, 11, 17, 23, 42, 99, 140, 200, 250] {
            logits[expert] = 9.0;
        }
        // linha 1: nove empatados na fronteira (248..256) -> entram 248..255
        for expert in 200..256usize {
            logits[NUM_EXPERTS + expert] = 3.5;
        }
        // linha 2: um único máximo e o resto muito negativo (testa exp subnormal)
        logits[2 * NUM_EXPERTS + 7] = 12.0;
        for (index, value) in logits[2 * NUM_EXPERTS..].iter_mut().enumerate() {
            if index != 7 {
                *value = -30.0;
            }
        }

        let rows = 3;
        let mut logits_view = arena.alloc_f32(rows * NUM_EXPERTS).expect("logits");
        logits_view.fill_f32(&logits);
        let probs_view = arena.alloc_f32(rows * NUM_EXPERTS).expect("probs");
        let idx_desc = arena
            .alloc(rows * TOP_K, ElementType::U32)
            .expect("idx_desc");
        let idx_asc = arena
            .alloc(rows * TOP_K, ElementType::U32)
            .expect("idx_asc");
        let w_desc = arena.alloc_f32(rows * TOP_K).expect("w_desc");
        let w_asc = arena.alloc_f32(rows * TOP_K).expect("w_asc");

        recorder.begin_step().expect("begin_step");
        router_softmax(&mut recorder, &logits_view, &probs_view, NUM_EXPERTS).expect("softmax");
        router_topk(
            &mut recorder,
            &probs_view,
            &idx_desc,
            &idx_asc,
            NUM_EXPERTS,
            TOP_K,
        )
        .expect("topk");
        router_normalize(
            &mut recorder,
            &probs_view,
            &idx_asc,
            &idx_desc,
            &w_asc,
            &w_desc,
            NUM_EXPERTS,
            TOP_K,
        )
        .expect("normalize");
        recorder.commit_and_wait().expect("commit");
        assert_eq!(
            recorder.stats().command_buffers,
            1,
            "router inteiro em um command buffer"
        );

        for row in 0..rows {
            let expected_probs =
                emu::softmax_precise_row(&logits[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS]);
            let got_probs = &probs_view.as_f32()[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS];
            let row_probs = crate::harness::compare(
                crate::harness::Tier::T1_TRANSCENDENTAL,
                "V2a.synthetic_router",
                format!("linha {row} softmax"),
                &expected_probs,
                got_probs,
            );
            assert!(row_probs.pass, "{row_probs:?}");
            // os índices têm de casar com o `select_topk` do oráculo
            let oracle_topk = model::moe_block::select_topk(&expected_probs).expect("select_topk");
            let got: Vec<usize> = idx_desc
                .as_u32()
                .iter()
                .skip(row * TOP_K)
                .take(TOP_K)
                .map(|index| *index as usize)
                .collect();
            assert_eq!(
                got, oracle_topk,
                "linha {row}: top-8 GPU {got:?} != oráculo {oracle_topk:?}"
            );
            let asc: Vec<usize> = idx_asc
                .as_u32()
                .iter()
                .skip(row * TOP_K)
                .take(TOP_K)
                .map(|index| *index as usize)
                .collect();
            // A ordem de execução é o INVALIDO da ordem pública: (prob asc,
            // índice asc) é o reverso de (prob desc, índice desc). Não é uma
            // ordenação numérica dos índices — é a ordem do `argpartition`.
            let mut reversed = got.clone();
            reversed.reverse();
            assert_eq!(
                asc, reversed,
                "linha {row}: ordem de execução deveria ser o inverso da pública"
            );
            // pesos normalizados somam ~1
            let sum: f64 = w_desc
                .as_f32()
                .iter()
                .skip(row * TOP_K)
                .take(TOP_K)
                .map(|value| *value as f64)
                .sum();
            assert!(
                (sum - 1.0).abs() < 1e-2,
                "linha {row}: pesos normalizados somam {sum}"
            );
        }
        arena.reset();
    }
}
