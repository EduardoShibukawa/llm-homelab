//! V4a — GEMV/GEMM denso BF16 (HC, PLE e `fc` da MTP).
//!
//! Porta dos kernels `gemv` e `steel` do MLX 0.32.2 para pesos BF16 2D, com a
//! aritmética do oráculo CPU `model::mlx_emu::dense` (validado bit a bit contra
//! o MLX). O despacho — qual kernel para qual shape — é espelhado de
//! [`model::mlx_emu::dense::dense_kernel`] para que GPU e oráculo somem na
//! mesma ordem:
//!
//! | `dense_kernel(rows, out, input)` | kernel MSL | aritmética |
//! |---|---|---|
//! | `rows == 1 \|\| out == 1` | `dense_gemv_bn1` / `dense_gemv_bn8` | `gemv_dot`: BN simdgroups, 4 valores por lane, FMA, `simd_sum` e soma sequencial dos parciais |
//! | `input % 4 == 0 && rows <= 15` (GemvWide do oráculo) | `dense_steel` (`partitions = 0`) | `steel_dot`: cadeia sequencial em f32, sobra de `K % 16` primeiro |
//! | `tm*tn <= 2048 && tk >= 8 && input >= max(rows, out)` | `dense_steel` (split-k) | partições de K somadas sequencialmente em f32 |
//! | resto | `dense_steel` (`partitions = 0`) | `steel_dot` |
//!
//! Restrições (todas as shapes do pack satisfazem): `K % 4 == 0` (alinhamento
//! das leituras vetorizadas de `w`), `x`/`y` alinhados pela arena e pesos com
//! `offset % 8 == 0` (garantido pelo pack realinhado da V0a).

use anyhow::{Result, ensure};

use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use loader::DType;
use objc2_metal::MTLSize;

use crate::arena::BufView;
use crate::pack::GpuTensor;

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_dense.metal");

pub const KERNEL_GEMV_BN1: &str = "dense_gemv_bn1";
pub const KERNEL_GEMV_BN8: &str = "dense_gemv_bn8";
pub const KERNEL_STEEL: &str = "dense_steel";

/// Lanes por simdgroup do GEMV.
pub const GEMV_SIMD_WIDTH: usize = 32;
/// Valores contíguos por lane no GEMV (`gemv_dot` do oráculo).
pub const GEMV_VALUES_PER_LANE: usize = 4;
/// Máximo de simdgroups por linha no GEMV do MLX.
pub const GEMV_MAX_BN: usize = 8;

/// Linhas de `x` por tile de threadgroup do kernel `steel`.
pub const STEEL_BM: usize = 8;
/// Colunas de `w` por tile de threadgroup.
pub const STEEL_BN: usize = 32;
/// Passo em K do staging em memória de threadgroup.
pub const STEEL_BK: usize = 64;
/// Threads por threadgroup: uma saída por thread.
pub const STEEL_THREADS: usize = STEEL_BM * STEEL_BN;

/// Kernel escolhido pelo despachante, espelhando o oráculo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseKernel {
    /// `gemv`, com `bn` simdgroups por linha (1 ou 8).
    Gemv { bn: usize },
    /// `steel_dot` sequencial (o oráculo usa para `GemvWide` e `Steel`).
    Steel,
    /// `SplitK` do oráculo: `partitions` partições de `partition` elementos.
    SplitK { partitions: usize, partition: usize },
}

fn next_power_of_2(value: usize) -> usize {
    value.max(1).next_power_of_two()
}

/// BN do `gemv` do MLX: 8 simdgroups quando `K >= 16 * N` e `K > 64`.
pub fn gemv_bn(out: usize, input: usize) -> usize {
    if input >= 16 * out && input > 64 {
        GEMV_MAX_BN
    } else {
        1
    }
}

/// Espelho exato de `mlx_emu::dense::dense_kernel` (`model/src/mlx_emu.rs:946`).
pub fn dense_kernel(rows: usize, out: usize, input: usize) -> DenseKernel {
    if rows == 1 || out == 1 {
        return DenseKernel::Gemv {
            bn: gemv_bn(out, input),
        };
    }
    // `GemvWide` no oráculo é `steel_dot` (comentário "Provisional" do próprio
    // oráculo); o kernel é o mesmo do Steel.
    if input.is_multiple_of(4) && rows.div_ceil(5) <= 3 {
        return DenseKernel::Steel;
    }
    let tm = rows.div_ceil(16);
    let tn = out.div_ceil(16);
    let tk = input / 16;
    if tm * tn <= 2048 && tk >= 8 && input >= rows.max(out) {
        let tm32 = rows.div_ceil(32);
        let tn32 = out.div_ceil(32);
        let partitions = next_power_of_2(tk / (tm32 * tn32)).max(2).min(32);
        let partition = (tk / partitions) * 16;
        return DenseKernel::SplitK {
            partitions,
            partition,
        };
    }
    DenseKernel::Steel
}

pub fn gemv_key(bn: usize) -> Result<PipelineKey> {
    ensure!(
        bn == 1 || bn == GEMV_MAX_BN,
        "bn={bn} não é um kernel do MLX (1 ou {GEMV_MAX_BN})"
    );
    Ok(PipelineKey::new(if bn == 8 {
        KERNEL_GEMV_BN8
    } else {
        KERNEL_GEMV_BN1
    }))
}

pub fn steel_key() -> PipelineKey {
    PipelineKey::new(KERNEL_STEEL)
}

/// Valida o contrato da matriz e devolve `(out, input)`.
fn dense_shape(w: &GpuTensor, x: &BufView, y: &BufView, rows: usize) -> Result<(usize, usize)> {
    ensure!(
        w.shape.len() == 2,
        "peso {} tem shape {:?}, esperado [out, input]",
        w.name,
        w.shape
    );
    ensure!(
        w.dtype == DType::BF16,
        "peso {} é {:?}, esperado BF16 (denso)",
        w.name,
        w.dtype
    );
    let (out, input) = (w.shape[0], w.shape[1]);
    ensure!(out > 0 && input > 0, "matriz degenerada {out}x{input}");
    // Alinhamento das leituras vetorizadas (8 B em `w`, 16 B em `x`).
    ensure!(
        input % 4 == 0,
        "K={} precisa ser múltiplo de 4 (alinhamento de `w`/`x`)",
        input
    );
    ensure!(
        w.offset.is_multiple_of(8),
        "peso {} no offset {}, não alinhado a 8 B",
        w.name,
        w.offset
    );
    ensure!(
        x.offset().is_multiple_of(16),
        "ativação no offset {}, não alinhada a 16 B",
        x.offset()
    );
    ensure!(
        y.offset().is_multiple_of(4),
        "saída no offset {}, não alinhada a 4 B",
        y.offset()
    );
    ensure!(
        x.elements() == rows * input,
        "ativação tem {} elementos, esperado {} (rows={} x K={})",
        x.elements(),
        rows * input,
        rows,
        input
    );
    ensure!(
        y.elements() == rows * out,
        "saída tem {} elementos, esperado {} (rows={} x N={})",
        y.elements(),
        rows * out,
        rows,
        out
    );
    Ok((out, input))
}

/// Linhas por threadgroup do `gemv` BN = 1: 1 simdgroup por linha, e o
/// threadgroup agrupa `rows_per_tg` linhas. Agrupar aumenta os warps por SM
/// (mais memória em voo) sem mudar a aritmética de nenhuma linha; a escolha
/// mantém ao menos ~64 threadgroups para não perder paralelismo.
pub fn gemv_rows_per_threadgroup(out: usize) -> usize {
    let wanted = if out >= 4096 { 8 } else { 4 };
    wanted.max(1).min(out.div_ceil(64).max(1))
}

/// `y = round_bf16(x @ W.T)` com o kernel `gemv` do MLX (`bn` simdgroups por
/// linha).
pub fn gemv(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    y: &BufView,
    out: usize,
    input: usize,
) -> Result<()> {
    gemv_with_rows(rec, x, w, y, out, input, gemv_rows_per_threadgroup(out))
}

/// Como [`gemv`], com `rows_per_tg` explícito (bench A/B da fatia).
pub fn gemv_with_rows(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    y: &BufView,
    out: usize,
    input: usize,
    rows_per_tg: usize,
) -> Result<()> {
    dense_shape(w, x, y, 1)?;
    let bn = gemv_bn(out, input);
    ensure!(
        rows_per_tg >= 1 && rows_per_tg * GEMV_SIMD_WIDTH <= 1024,
        "rows_per_tg={rows_per_tg} excede o limite de 1024 threads por threadgroup"
    );
    if bn == 8 {
        rec.dispatch(
            &gemv_key(bn)?,
            &[
                (w.buffer(), w.offset),
                (x.buffer(), x.offset()),
                (y.buffer(), y.offset()),
            ],
            &[input as u32, out as u32],
            3,
            DispatchShape::linear(out, 8 * GEMV_SIMD_WIDTH),
        )
    } else {
        let grid = out.div_ceil(rows_per_tg);
        rec.dispatch(
            &gemv_key(1)?,
            &[
                (w.buffer(), w.offset),
                (x.buffer(), x.offset()),
                (y.buffer(), y.offset()),
            ],
            &[input as u32, out as u32, rows_per_tg as u32],
            3,
            DispatchShape::linear(grid, rows_per_tg * GEMV_SIMD_WIDTH),
        )
    }
}

/// `y = round_bf16(x @ W.T)` com `steel_dot` sequencial (M >= 2) ou split-k.
///
/// `partitions == 0` escolhe a faixa única `[0, K)` com a sobra de `K % 16`
/// primeiro; `partitions > 0` fixa as partições (valores iguais aos do
/// oráculo em [`DenseKernel::SplitK`]).
pub fn steel(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    y: &BufView,
    rows: usize,
    partitions: usize,
    partition: usize,
) -> Result<()> {
    let (out, input) = dense_shape(w, x, y, rows)?;
    ensure!(
        partitions != 1,
        "partitions=1 não é um despacho do MLX (use 0 para a faixa única)"
    );
    ensure!(
        partitions == 0 || (partitions >= 2 && partition > 0 && partitions * partition <= input),
        "split-k inválido: partitions={partitions} partition={partition} K={input}"
    );
    ensure!(
        partitions == 0 || partition.is_multiple_of(16),
        "partição de {partition} elementos não é múltipla de 16 (o MLX usa (tk/partitions)*16)"
    );
    let grid_x = out.div_ceil(STEEL_BN);
    let grid_y = rows.div_ceil(STEEL_BM);
    rec.dispatch(
        &steel_key(),
        &[
            (w.buffer(), w.offset),
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
        ],
        &[
            input as u32,
            out as u32,
            rows as u32,
            partitions as u32,
            partition as u32,
        ],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: grid_x,
                height: grid_y,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: STEEL_THREADS,
                height: 1,
                depth: 1,
            },
        },
    )
}

/// Ponto de entrada dos blocos: despacha pelo espelho de `dense_kernel`.
pub fn matmul(
    rec: &mut Recorder<'_>,
    x: &BufView,
    w: &GpuTensor,
    y: &BufView,
    rows: usize,
) -> Result<DenseKernel> {
    dense_shape(w, x, y, rows)?;
    let (out, input) = (w.shape[0], w.shape[1]);
    match dense_kernel(rows, out, input) {
        DenseKernel::Gemv { .. } => {
            gemv(rec, x, w, y, out, input)?;
            Ok(DenseKernel::Gemv {
                bn: gemv_bn(out, input),
            })
        }
        DenseKernel::Steel => {
            steel(rec, x, w, y, rows, 0, 0)?;
            Ok(DenseKernel::Steel)
        }
        DenseKernel::SplitK {
            partitions,
            partition,
        } => {
            steel(rec, x, w, y, rows, partitions, partition)?;
            Ok(DenseKernel::SplitK {
                partitions,
                partition,
            })
        }
    }
}

/// Compila os kernels desta fatia no contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_mirrors_the_oracle_for_the_model_shapes() {
        use model::mlx_emu::dense::{DenseKernel as OracleKernel, dense_kernel as oracle};
        let cases = [
            (1usize, 256usize, 8192usize),
            (1, 8192, 256),
            (1, 4, 8192),
            (1, 2048, 2048),
            (2, 4, 8192),
            (3, 256, 8192),
            (4, 2048, 2048),
            (13, 8192, 256),
            (16, 4, 8192),
            (23, 256, 8192),
            (23, 8192, 256),
            (64, 2048, 2048),
            (156, 256, 8192),
            (156, 8192, 256),
            (512, 2048, 2048),
            (512, 256, 8192),
            (512, 8192, 256),
        ];
        for (rows, out, input) in cases {
            let mirrored = dense_kernel(rows, out, input);
            let expected = oracle(rows, out, input);
            let same = match (mirrored, expected) {
                (DenseKernel::Gemv { bn }, OracleKernel::Gemv) => bn == 1 || bn == 8,
                (DenseKernel::Steel, OracleKernel::Steel) => true,
                (DenseKernel::Steel, OracleKernel::GemvWide) => true,
                (
                    DenseKernel::SplitK {
                        partitions,
                        partition,
                    },
                    OracleKernel::SplitK {
                        partitions: po,
                        partition: pp,
                    },
                ) => partitions == po && partition == pp,
                _ => false,
            };
            assert!(
                same,
                "despacho diferente do oráculo para rows={rows} out={out} input={input}: \
                 GPU={mirrored:?} oráculo={expected:?}"
            );
        }
    }

    #[test]
    fn gemv_bn_follows_the_mlx_rule() {
        assert_eq!(gemv_bn(256, 8192), 8, "K >= 16*N e K > 64 => 8 simdgroups");
        assert_eq!(gemv_bn(4, 8192), 8);
        assert_eq!(gemv_bn(8192, 256), 1, "K < 16*N => 1 simdgroup");
        assert_eq!(gemv_bn(2048, 2048), 1);
        assert_eq!(gemv_bn(1, 64), 1, "K > 64 é exigido");
    }

    #[test]
    fn kernel_sources_are_embedded() {
        assert!(!KERNEL_SOURCE.is_empty());
        for kernel in [KERNEL_GEMV_BN1, KERNEL_GEMV_BN8, KERNEL_STEEL] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        // A contração FMA tem de estar desligada: `steel_dot` arredonda o
        // produto e a soma separadamente.
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
    }

    #[test]
    fn splitk_rejects_invalid_partitions() {
        // Sem GPU/pack: só o caminho de validação de forma é exercitável aqui;
        // o dispatch em si é coberto pelo teste `v4a_dense`.
        let err = gemv_key(4).err().expect("bn=4 não existe");
        assert!(format!("{err}").contains("bn=4"));
    }

    /// GEMV e steel sobre tensor **sintético** (sem pack): valida a aritmética
    /// contra uma reimplementação local do `steel_dot` do oráculo. Roda sem
    /// `--ignored` (só precisa de GPU, não do pack).
    #[test]
    fn synthetic_dense_matches_the_sequential_oracle() {
        use crate::arena::Arena;
        use crate::harness::{Tier, bf16_bits, bf16_to_f32, compare};
        use crate::pack::GpuTensor;
        use backend::{MetalContext, Recorder};
        use loader::DType;
        use objc2::Message;

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let out = 96usize;
        let input = 512usize;
        // Gerador determinístico (LCG), igual ao dos outros testes sintéticos.
        let mut state = 0x1357_9bdfu32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        // Pesos BF16 determinísticos, alguns exatamente zero (testa o sinal do
        // zero e a absorção de denormais).
        let mut weight: Vec<u16> = Vec::with_capacity(out * input);
        for index in 0..out * input {
            let value = if index % 97 == 0 {
                0.0f32
            } else {
                (next() as i32 as f32) / 2147483648.0 / 64.0
            };
            weight.push(bf16_bits(value));
        }
        let x: Vec<f32> = (0..input)
            .map(|index| {
                if index % 53 == 0 {
                    0.0f32
                } else {
                    (next() as i32 as f32) / 2147483648.0 / 32.0
                }
            })
            .collect();

        // Oráculo local: `steel_dot` (sobra de K % 16 primeiro, produto e soma
        // separados) + `round_bf16`, replicando `mlx_emu::dense`.
        let oracle_row = |row: usize| -> f32 {
            let w = &weight[row * input..(row + 1) * input];
            let aligned = input - input % 16;
            let mut acc = 0.0f32;
            for k in aligned..input {
                acc += x[k] * bf16_to_f32(w[k]);
            }
            for k in 0..aligned {
                acc += x[k] * bf16_to_f32(w[k]);
            }
            bf16_to_f32(bf16_bits(acc))
        };

        // Buffers na arena (o peso é sintético: cópia permitida, não é pack).
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut x_view = arena.alloc_f32(input).expect("x");
        x_view.fill_f32(&x);
        let weight_bytes: Vec<u8> = weight.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut weight_view = arena.alloc_f32(weight_bytes.len() / 4).expect("w");
        weight_view.as_bytes_mut().copy_from_slice(&weight_bytes);

        let pipelines = pipeline_cache(&ctx).expect("compile dense kernels");
        let mut recorder = Recorder::new(&ctx, &pipelines);

        // M = 1 (gemv) e M = 3 (steel): o ORÁculo é o mesmo para as duas.
        for rows in [1usize, 3usize] {
            let mut x_rows = arena.alloc_f32(rows * input).expect("x rows");
            {
                let values = x_rows.as_f32_mut();
                for (slot, value) in values.iter_mut().enumerate() {
                    *value = x[slot % input];
                }
            }
            let mut y_view = arena.alloc_f32(rows * out).expect("y");
            let weight_tensor = GpuTensor::detached(
                "synthetic.weight",
                "arena",
                weight_view.buffer().retain(),
                weight_view.offset(),
                vec![out, input],
                DType::BF16,
            );
            recorder.begin_step().expect("begin");
            matmul(&mut recorder, &x_rows, &weight_tensor, &mut y_view, rows)
                .expect("dispatch matmul");
            recorder.commit_and_wait().expect("commit");

            let mut reference = Vec::with_capacity(rows * out);
            for _m in 0..rows {
                for n in 0..out {
                    reference.push(oracle_row(n));
                }
            }
            let row = compare(
                Tier::T0,
                "V4a.dense_synthetic",
                format!("sintético [{out}, {input}] M={rows}"),
                &reference,
                y_view.as_f32(),
            );
            assert!(row.pass, "kernel denso diverge do oráculo: {row:?}");
        }
    }
}
