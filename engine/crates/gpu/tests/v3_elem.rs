//! Gate da V3 — kernels elemento a elemento, normas e embed.
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v3_elem -- --ignored --nocapture
//! ```
//!
//! O que é verificado (plano V1 §3, fatia V3):
//! 1. `round_bf16`, `add_rp`, `mul_rp`, `tile_embed` e o gather do embedding
//!    **T0** (bit a bit contra o oráculo CPU);
//! 2. `rms_norm_row`/`grouped_rms_norm`, `mean_streams`, `sigmoid`/`silu`
//!    (eager e JIT) em **T1**;
//! 3. vetores **reais** do P3/P2 além de vetores sintéticos — inclusive
//!    NaN/Inf/subnormais na entrada do `round_bf16` e a grade exaustiva dos
//!    65.536 valores BF16 no sigmoid/silu;
//! 4. determinismo bit a bit (duas execuções em buffers distintos);
//! 5. artefatos `compare_V3.json`, `bench_V3.json`, `ratchet_pending/V3.json`.
//!
//! Não há métrica de desempenho nova: a V3 é fatia de corretude.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_elem::{
    EMBED_GROUP_SIZE, MAX_NORM_GROUP, RMS_NORM_EPS, add_rp, embed_rows, grouped_rms_norm,
    mean_streams, mul_rp, pipeline_cache, rms_norm_row, round_bf16, sigmoid, sigmoid_compiled,
    silu, silu_eager, tile_embed,
};
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::{DType, Pack};
use model::decoder::tile_embed as oracle_tile;
use model::mlx_emu::emu;
use model::model40::embed_tokens as oracle_embed;
use model::precision::round_bf16 as oracle_round;
use objc2::Message;
use objc2_metal::MTLDevice;
use serde::Serialize;

// ------------------------------------------------------------------ constantes

/// `mean_streams` medido **bit a bit** contra o oráculo (T0), mais estrito que o
/// T1 que o plano pede para as reduções: a soma sequencial em BF16 e o divisor
/// no fim são exatamente a ordem do MLX, e o kernel a porta sem reordenar.
const MEAN_STREAMS_TIER: Tier = Tier::T0;
/// Linhas de 8192 usadas nos kernels elemento a elemento.
const ELEM_ROWS: usize = 16;
/// Linhas de 8192 usadas nas normas.
const NORM_ROWS: usize = 8;
/// Amostras de tempo de GPU por kernel (mediana).
const BENCH_WARMUP: usize = 2;
const BENCH_REPS: usize = 20;
/// Tamanho do embedding (`GDN_HIDDEN`).
const EMBED_HIDDEN: usize = 2048;
/// Streams do hyper-connection (`HC_STREAMS`).
const HC_STREAMS: usize = 4;
/// Vocabulário do embedding sintético (teste sem pack).
const SYNTH_VOCAB: usize = 512;
/// Piso observado da aritmética f32 da GPU Apple: resultados abaixo de ~2x a
/// menor normal são zerados (FTZ), mesmo quando o valor é uma normal mínima
/// (medido em `arithmetic_hardware_notes`). As comparações bit a bit usam uma
/// folga de 4x a menor normal para não depender da fronteira exata.
const GPU_FLUSH_FLOOR: f32 = 4.0 * f32::MIN_POSITIVE;

const PACK_TENSOR_MIXER_NORM: &str = "language_model.model.hyper_connection_mixer.hc_norm.weight";
const PACK_TENSOR_GDN_NORM: &str = "language_model.model.layers.0.linear_attn.norm.weight";
const PACK_TENSOR_QSA_QNORM: &str = "language_model.model.layers.3.self_attn.q_norm.weight";
const PACK_TENSOR_EMBED_WEIGHT: &str = "language_model.model.embed_tokens.weight";
const PACK_TENSOR_EMBED_SCALES: &str = "language_model.model.embed_tokens.scales";
const PACK_TENSOR_EMBED_BIASES: &str = "language_model.model.embed_tokens.biases";

// ------------------------------------------------------------------- utilidades

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn artifact(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../../docs/tasks/TASK-003-artifacts/{name}"))
}

fn repo_relative(path: &Path) -> String {
    path.strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Gerador determinístico (LCG): mesma semente ⇒ mesmos vetores em toda run.
struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }

    fn f32(&mut self) -> f32 {
        (self.next_u32() as i32 as f32) / 2147483648.0
    }

    fn scaled(&mut self, scale: f32) -> f32 {
        self.f32() * scale
    }
}

fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median needs at least one sample");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

/// Casos especiais exigidos pelo plano na entrada do `round_bf16`: NaN (vários
/// payloads), ±Inf, ±0, subnormais, empates de BF16 e os extremos do f32.
fn special_values() -> Vec<f32> {
    let mut values = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        0.5,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x807F_FFFF),
        f32::from_bits(0x0080_0000),
        1e-30,
        -1e-30,
        1e-40,
        -1e-40,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFF80_0001),
        f32::from_bits(0x7FC0_0000),
        f32::from_bits(0x7FFF_FFFF),
        f32::MAX,
        f32::MIN,
        -f32::MAX,
        f32::from_bits(0x7F7F_FFFF),
        // empates do round-to-nearest-even em BF16
        1.0 + 2.0f32.powi(-8),
        1.0 + 2.0f32.powi(-8) + 2.0f32.powi(-9),
        2.0 + 2.0f32.powi(-9),
        2.0 + 2.0f32.powi(-9) + 2.0f32.powi(-10),
        1.00390625,
        1.01171875,
        -1.00390625,
        -1.01171875,
        // valor do quirck do JIT no sigmoid
        -6.84375,
        6.84375,
        -0.030517578125,
        0.030517578125,
    ];
    let mut rng = Rng(0x5eed_1234);
    while values.len() < 4096 {
        let exponent = (rng.next_u32() % 61) as i32 - 30; // ~1e-30 … ~1e30
        let scale = 2f32.powi(exponent);
        values.push(rng.scaled(scale));
    }
    values
}

/// Todos os 65.536 padrões BF16 (inclui NaN, ±Inf, ±0 e subnormais) — a mesma
/// grade exaustiva com que o oráculo CPU foi validado contra o MLX.
fn bf16_grid() -> Vec<f32> {
    (0..=0xFFFFu32)
        .map(|bits| f32::from_bits(bits << 16))
        .collect()
}

/// Pares (a, b) para soma e produto: soma **e** produto têm de cair na faixa
/// normal do f32. NaN/Inf e subnormais ficam para
/// [`arithmetic_hardware_notes`], que confere o comportamento documentado do
/// hardware (FTZ/DAZ e payload canônico de NaN).
fn normal_f32(value: f32) -> bool {
    !value.is_nan() && (value == 0.0 || value.abs() >= GPU_FLUSH_FLOOR)
}

fn arith_pairs(count: usize, seed: u32) -> Vec<(f32, f32)> {
    let usable =
        |a: f32, b: f32| normal_f32(a) && normal_f32(b) && normal_f32(a + b) && normal_f32(a * b);
    let fixed = [
        (0.0f32, 0.0f32),
        (0.0, -0.0),
        (1.0, -1.0),
        (2.0, 0.5),
        (-2.0, 0.5),
        (f32::MAX, 1.0),
        (f32::MIN, -1.0),
        (1.0, 2.0 + 2.0f32.powi(-8)),
        (1.0 + 2.0f32.powi(-8), -1.0 - 2.0f32.powi(-8)),
    ];
    let mut rng = Rng(seed);
    let mut pairs: Vec<(f32, f32)> = Vec::with_capacity(count);
    for &(a, b) in &fixed {
        if usable(a, b) {
            pairs.push((a, b));
        }
    }
    // expoentes em [-12, 12]: somas e produtos ficam folgadamente na faixa normal
    let mut attempts = 0usize;
    while pairs.len() < count && attempts < count * 64 {
        attempts += 1;
        let exponent_a = (rng.next_u32() % 25) as i32 - 12;
        let exponent_b = (rng.next_u32() % 25) as i32 - 12;
        let a = rng.scaled(2f32.powi(exponent_a));
        let b = rng.scaled(2f32.powi(exponent_b));
        if usable(a, b) {
            pairs.push((a, b));
        }
    }
    pairs
}

/// Filtra a grade exaustiva para os valores em que a comparação bit a bit faz
/// sentido, e conta os que ficam de fora:
///
/// - **NaN**: a GPU devolve NaN, mas com payload canônico — `bf16_bits` difere
///   do oráculo sem que o engine veja diferença (conferido em
///   [`arithmetic_hardware_notes`]);
/// - **subnormal/FTZ**: o hardware zera resultados abaixo da faixa normal (e o
///   oráculo, que é aritmética de CPU, preserva a subnormal e a arredonda para
///   BF16). `subnormal_intermediate` cobre o caso em que o *intermediário* —
///   e não o resultado — desbota (no silu, o sigmoid de |x| ≳ 87);
/// - **infinito**: `rel_l2` vira NaN com `inf - inf`, o que tornaria o tier T1
///   impossível de julgar (o par em si é idêntico).
fn comparable_grid(
    values: &[f32],
    oracle: impl Fn(f32) -> f32,
    subnormal_intermediate: impl Fn(f32) -> bool,
) -> (Vec<f32>, usize, usize, usize) {
    let mut kept = Vec::with_capacity(values.len());
    let mut skipped_nan = 0usize;
    let mut skipped_subnormal = 0usize;
    let mut skipped_infinite = 0usize;
    for &value in values {
        let reference = oracle(value);
        if value.is_nan() || reference.is_nan() {
            skipped_nan += 1;
        } else if reference.is_infinite() {
            skipped_infinite += 1;
        } else if (reference != 0.0 && reference.abs() < GPU_FLUSH_FLOOR)
            || subnormal_intermediate(value)
        {
            skipped_subnormal += 1;
        } else {
            kept.push(value);
        }
    }
    (kept, skipped_nan, skipped_subnormal, skipped_infinite)
}

/// Vetor de ativação "normal" com alguns extremos para estressar as normas.
fn norm_inputs(count: usize, seed: u32) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|index| {
            if index % 97 == 0 {
                1e-8 * rng.f32()
            } else if index % 89 == 0 {
                1e3 * rng.f32()
            } else if index % 211 == 0 {
                0.0
            } else {
                rng.f32()
            }
        })
        .collect()
}

/// Lê `rows` linhas de `width` de um `.npy` (as primeiras linhas).
fn read_rows(path: &Path, width: usize, rows: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[1] == width,
        "{} tem shape {shape:?}, esperado [.., {width}]",
        path.display()
    );
    ensure!(
        shape[0] >= rows,
        "{} tem {} linhas, esperado pelo menos {rows}",
        path.display(),
        shape[0]
    );
    Ok(values[..rows * width].to_vec())
}

/// Copia bytes para um view da arena.
fn fill_bytes(view: &mut BufView, bytes: &[u8], label: &str) -> Result<()> {
    ensure!(
        view.len_bytes() >= bytes.len(),
        "{label}: view de {} B não cabe {} B",
        view.len_bytes(),
        bytes.len()
    );
    view.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    Ok(())
}

/// Tensor sintético sobre a arena: `GpuTensor::detached` (sem mmap a manter).
fn synthetic_tensor(
    arena: &mut Arena,
    name: &str,
    bytes: Vec<u8>,
    elements: usize,
    element: ElementType,
    shape: Vec<usize>,
    dtype: DType,
) -> Result<(GpuTensor, BufView)> {
    let mut view = arena.alloc(elements, element)?;
    fill_bytes(&mut view, &bytes, name)?;
    let tensor = GpuTensor::detached(
        name,
        "arena",
        view.buffer().retain(),
        view.offset(),
        shape,
        dtype,
    );
    Ok((tensor, view))
}

/// Tensor BF16 sintético a partir de valores f32 (bits BF16 do harness).
fn synthetic_bf16(arena: &mut Arena, name: &str, values: &[f32]) -> Result<(GpuTensor, BufView)> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| harness::bf16_bits(*value).to_le_bytes())
        .collect();
    synthetic_tensor(
        arena,
        name,
        bytes,
        values.len(),
        ElementType::BF16,
        vec![values.len()],
        DType::BF16,
    )
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Bits BF16 do pack (`GpuTensor::as_bf16_u16`) → f32.
fn tensor_to_f32(tensor: &GpuTensor) -> Vec<f32> {
    tensor
        .as_bf16_u16()
        .iter()
        .copied()
        .map(harness::bf16_to_f32)
        .collect()
}

/// Roda o mesmo dispatch N vezes e devolve a mediana do tempo de GPU.
fn timed<F>(recorder: &mut Recorder<'_>, warmup: usize, reps: usize, mut run: F) -> Result<f64>
where
    F: FnMut(&mut Recorder<'_>) -> Result<()>,
{
    for _ in 0..warmup {
        recorder.begin_step()?;
        run(recorder)?;
        recorder.commit_and_wait()?;
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        recorder.begin_step()?;
        run(recorder)?;
        recorder.commit_and_wait()?;
        samples.push(
            recorder
                .gpu_seconds()
                .context("command buffer sem timestamps de GPU")?
                * 1e6,
        );
    }
    Ok(median(&samples))
}

/// Duas execuções (mesmos buffers de entrada, mesmo buffer de saída) são
/// bit a bit idênticas? Um passo de comando por execução, como no engine.
fn deterministic<F>(recorder: &mut Recorder<'_>, first: &BufView, mut run: F) -> Result<bool>
where
    F: FnMut(&mut Recorder<'_>, &BufView) -> Result<()>,
{
    recorder.begin_step()?;
    run(recorder, first)?;
    recorder.commit_and_wait()?;
    let a = first.as_f32().to_vec();
    recorder.begin_step()?;
    run(recorder, first)?;
    recorder.commit_and_wait()?;
    let b = first.as_f32().to_vec();
    Ok(a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(left, right)| left.to_bits() == right.to_bits()))
}

// ------------------------------------------------------------------ artefatos

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    dumps: String,
    device: String,
    pass: bool,
    hardware_notes: Vec<String>,
    cases: Vec<CaseInfo>,
    metrics: Metrics,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V3.worst_mismatch_frac")]
    worst_mismatch_frac: f64,
    #[serde(rename = "V3.max_ulp_bf16")]
    max_ulp_bf16: u32,
    #[serde(rename = "V3.elements_compared")]
    elements_compared: usize,
    #[serde(rename = "V3.all_bit_identical")]
    all_bit_identical: bool,
}

#[derive(Debug, Serialize)]
struct CaseInfo {
    op: String,
    tier: String,
    tensor: String,
    elements: usize,
    gpu_us_p50: f64,
    gbps: f64,
    determinism_bit_identical: bool,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    rel_l2: f64,
    max_abs: f64,
    pass: bool,
}

/// Acumulador de casos: imprime, guarda a linha de paridade e o bench.
struct Checker {
    rows: Vec<ParityRow>,
    cases: Vec<CaseInfo>,
    notes: Vec<String>,
    all_bit_identical: bool,
    elements: usize,
}

impl Checker {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            cases: Vec::new(),
            notes: Vec::new(),
            all_bit_identical: true,
            elements: 0,
        }
    }

    fn note(&mut self, note: impl Into<String>) {
        let note = note.into();
        println!("nota: {note}");
        self.notes.push(note);
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        op: &str,
        tier: Tier,
        tensor: &str,
        reference: &[f32],
        candidate: &[f32],
        gpu_us: f64,
        bytes: u64,
        determinism: bool,
    ) -> bool {
        let row = compare(tier, format!("V3.{op}"), tensor, reference, candidate);
        let elements = reference.len();
        self.elements += elements;
        if !determinism {
            self.all_bit_identical = false;
        }
        let pass = row.pass && determinism;
        self.rows.push(row.clone());
        self.cases.push(CaseInfo {
            op: op.to_string(),
            tier: row.tier.clone(),
            tensor: tensor.to_string(),
            elements,
            gpu_us_p50: gpu_us,
            gbps: if gpu_us.is_finite() && gpu_us > 0.0 {
                (bytes as f64 / (gpu_us * 1e-6)) / 1e9
            } else {
                f64::NAN
            },
            determinism_bit_identical: determinism,
            mismatch_frac: row.mismatch_frac,
            max_ulp_bf16: row.max_ulp_bf16,
            rel_l2: row.rel_l2,
            max_abs: row.max_abs,
            pass,
        });
        println!(
            "paridade: {op} [{}] {tensor}: elementos={elements} mismatch_frac={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e} gpu={gpu_us:.2}µs determinismo={determinism} pass={pass}",
            tier.label(),
            row.mismatch_frac,
            row.max_ulp_bf16,
            row.rel_l2,
            row.max_abs
        );
        pass
    }
}

/// Notas de hardware conferidas explicitamente (e que explicam os recortes das
/// comparações bit a bit):
///
/// 1. **NaN**: a GPU Apple canôniza o payload dos NaN (`0x7FC00000`), então
///    `bf16_bits` difere do oráculo, mas NaN continua NaN — o que importa ao
///    engine. As entradas NaN são, por isso, comparadas por "é NaN" e não bit a
///    bit (`round_bf16` é exceção: é puramente bit a bit, sem aritmética).
/// 2. **Subnormais (FTZ/DAZ)**: a aritmética f32 da GPU trata entradas
///    subnormais como zero e zera resultados subnormais. O oráculo preserva as
///    subnormais (é aritmética da CPU). Nenhuma ativação deste modelo é
///    subnormal — os valores ficam em ~1e-3…1e1 —, mas resta o registro.
fn arithmetic_hardware_notes(ctx: &MetalContext, checker: &mut Checker) -> Result<()> {
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(ctx)?;
    let mut recorder = Recorder::new(ctx, &pipelines);

    // (a) NaN nas entradas do sigmoid e do silu: NaN dentro, NaN fora.
    let nan_grid: Vec<f32> = bf16_grid()
        .into_iter()
        .filter(|value| value.is_nan())
        .collect();
    let mut gx = arena.alloc_f32(nan_grid.len())?;
    gx.fill_f32(&nan_grid);
    let gy = arena.alloc_f32(nan_grid.len())?;
    let _gy2 = arena.alloc_f32(nan_grid.len())?;
    for (label, dispatch) in [
        ("sigmoid_bf16", 0usize),
        ("sigmoid_compiled", 1),
        ("silu_compiled", 2),
        ("silu_eager", 3),
    ] {
        recorder.begin_step()?;
        match dispatch {
            0 => sigmoid(&mut recorder, &gx, &gy)?,
            1 => sigmoid_compiled(&mut recorder, &gx, &gy)?,
            2 => silu(&mut recorder, &gx, &gy)?,
            _ => silu_eager(&mut recorder, &gx, &gy)?,
        }
        recorder.commit_and_wait()?;
        let out_nan = gy.as_f32().iter().filter(|value| value.is_nan()).count();
        ensure!(
            out_nan == nan_grid.len(),
            "{label}: {out_nan} de {} entradas NaN devolveram NaN",
            nan_grid.len()
        );
    }
    checker.note(format!(
        "NaN: {} entradas NaN nas 65.536 do padrão BF16 devolvem NaN no sigmoid/sigmoid compilado/silu (payload canônico da GPU, por isso fora da comparação bit a bit)",
        nan_grid.len()
    ));

    // (c) piso efetivo da aritmética: qual múltiplo da menor normal sobrevive a
    //     um produto por 0.5.
    let scalings = [1.0f32, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0];
    let mut left = Vec::with_capacity(scalings.len());
    let mut right = Vec::with_capacity(scalings.len());
    for scale in scalings {
        left.push(f32::MIN_POSITIVE * scale);
        right.push(0.5);
    }
    let mut ax = arena.alloc_f32(left.len())?;
    ax.fill_f32(&left);
    let mut bx = arena.alloc_f32(right.len())?;
    bx.fill_f32(&right);
    let py = arena.alloc_f32(left.len())?;
    recorder.begin_step()?;
    mul_rp(&mut recorder, &ax, &bx, &py)?;
    recorder.commit_and_wait()?;
    let mut floor = String::new();
    for (index, scale) in scalings.iter().enumerate() {
        let expected = oracle_round((f32::MIN_POSITIVE * scale) * 0.5);
        let got = py.as_f32()[index];
        floor.push_str(&format!("{scale}x->{:e}/{:e} ", expected, got));
    }
    checker.note(format!(
        "FTZ medido: min_normal x [1,1.5,2,3,4,8,16] multiplicado por 0.5 dá {floor} (esperado/GPU)"
    ));

    // (b) soma/produto com as entradas patológicas: a diferença só pode vir de
    // FTZ/DAZ (no máximo 1 ULP da menor normal em valor absoluto).
    let special = special_values();
    let mut shifted: Vec<f32> = special.iter().skip(1).copied().collect();
    shifted.push(special[0]);
    let n = special.len();
    let mut x = arena.alloc_f32(n)?;
    x.fill_f32(&special);
    let mut b = arena.alloc_f32(n)?;
    b.fill_f32(&shifted);
    let y = arena.alloc_f32(n)?;
    for (label, op) in [("add_rp", 0usize), ("mul_rp", 1)] {
        recorder.begin_step()?;
        match op {
            0 => add_rp(&mut recorder, &x, &b, &y)?,
            _ => mul_rp(&mut recorder, &x, &b, &y)?,
        }
        recorder.commit_and_wait()?;
        let mut exact = 0usize;
        let mut nan_pairs = 0usize;
        let mut flushed = 0usize;
        for index in 0..n {
            let reference = oracle_round(match op {
                0 => special[index] + shifted[index],
                _ => special[index] * shifted[index],
            });
            let candidate = y.as_f32()[index];
            // FTZ/DAZ primeiro: um fator finito subnormal virou 0 na GPU e
            // `0 * inf` virou NaN (o oráculo, que preserva o subnormal, dá ±inf).
            if candidate.is_nan() && !reference.is_nan() {
                ensure!(
                    reference.is_infinite(),
                    "{label}[{index}] {:08x}/{:08x}: NaN na GPU sem infinito no oráculo",
                    reference.to_bits(),
                    candidate.to_bits()
                );
                nan_pairs += 1;
                continue;
            }
            if reference.is_nan() || candidate.is_nan() {
                ensure!(
                    reference.is_nan() && candidate.is_nan(),
                    "{label}[{index}] {:08x}/{:08x}: NaN de um lado só",
                    reference.to_bits(),
                    candidate.to_bits()
                );
                nan_pairs += 1;
                continue;
            }
            if reference.to_bits() == candidate.to_bits() {
                exact += 1;
                continue;
            }
            // FTZ/DAZ: o subnormal virou zero. A folga é no máximo uma menor
            // normal (1,18e-38) em valor absoluto; zerar um fator finito também
            // pode transformar `finito * inf` em NaN — a mesma causa.
            let ftz_slack = (reference - candidate).abs() <= f32::MIN_POSITIVE
                && (reference.abs() <= f32::MIN_POSITIVE || candidate.abs() <= f32::MIN_POSITIVE);
            ensure!(
                ftz_slack,
                "{label}[{index}] {:08x}/{:08x}: divergência maior que FTZ/DAZ ({:e})",
                reference.to_bits(),
                candidate.to_bits(),
                (reference - candidate).abs()
            );
            flushed += 1;
        }
        checker.note(format!(
            "{label} com entradas patológicas (NaN/Inf/subnormais): {exact} exatos, {nan_pairs} NaN dos dois lados, {flushed} diferindo só por FTZ/DAZ (<= {:e} absoluto)",
            f32::MIN_POSITIVE
        ));
    }
    Ok(())
}

/// Divergência medida da variante **eager** do silu (`silu_bf16_eager`), que
/// nenhum bloco do modelo usa (todos usam a versão `mx.compile`d).
///
/// O MSL `exp` e o `expf` do libm divergem em ~1 ULP em uma entrada da grade
/// (exatamente `x = -6.84375`, o mesmo valor do quirck do JIT): o `exp` do MSL
/// cai do outro lado da fronteira de BF16, o sigmoid eager sai 0x3A8C em vez de
/// 0x3A8B e o produto acumula 2 ULP. A variante compilada — a que o engine usa —
/// é bit a bit idêntica ao oráculo.
fn eager_silu_deviation_note(ctx: &MetalContext, checker: &mut Checker) -> Result<()> {
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(ctx)?;
    let mut recorder = Recorder::new(ctx, &pipelines);
    let (grid, _nan, _subnormal, _infinite) =
        comparable_grid(&bf16_grid(), emu::silu_bf16_eager, |value| {
            let sigmoid = emu::sigmoid_bf16(value);
            sigmoid != 0.0 && sigmoid.abs() < GPU_FLUSH_FLOOR
        });
    let mut gx = arena.alloc_f32(grid.len())?;
    gx.fill_f32(&grid);
    let gy = arena.alloc_f32(grid.len())?;
    recorder.begin_step()?;
    silu_eager(&mut recorder, &gx, &gy)?;
    recorder.commit_and_wait()?;
    let mut mismatches = 0usize;
    let mut worst = 0u32;
    let mut worst_input = 0.0f32;
    for (&value, &candidate) in grid.iter().zip(gy.as_f32().iter()) {
        let reference = emu::silu_bf16_eager(value);
        if harness::bf16_bits(reference) != harness::bf16_bits(candidate) {
            mismatches += 1;
            let ulp = harness::ulp_distance(reference, candidate);
            if ulp > worst {
                worst = ulp;
                worst_input = value;
            }
        }
    }
    ensure!(
        worst <= 2,
        "silu_eager divergiu {worst} ULP em x={worst_input}: mais que a divergência de `exp` documentada"
    );
    checker.note(format!(
        "silu eager (fora do escopo do plano: nenhum bloco a usa): {} de {} valores da grade BF16 diferem, no máximo {worst} ULP, todos por `exp` do MSL != `expf` do libm (pior caso x={worst_input})",
        mismatches,
        grid.len()
    ));
    Ok(())
}

// ------------------------------------------------------------ casos (sem pack)

/// Todos os casos sintéticos: não precisam de pack nem de dumps, só de GPU.
fn synthetic_cases(ctx: &MetalContext, checker: &mut Checker) -> Result<()> {
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(ctx)?;
    let mut recorder = Recorder::new(ctx, &pipelines);
    arithmetic_hardware_notes(ctx, checker)?;
    eager_silu_deviation_note(ctx, checker)?;

    // ---------------------------------------------------------- round/add/mul
    // `round_bf16` é puramente bit a bit: aceita TODOS os casos especiais
    // (NaN/Inf/subnormais/empates) e precisa ser exato neles.
    let special = special_values();
    let mut sx = arena.alloc_f32(special.len())?;
    sx.fill_f32(&special);
    let y = arena.alloc_f32(special.len())?;
    let y2 = arena.alloc_f32(special.len())?;
    let n = special.len();

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        round_bf16(rec, &sx, &y)
    })?;
    let reference: Vec<f32> = special.iter().map(|value| oracle_round(*value)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| round_bf16(rec, &sx, out))?;
    checker.record(
        "round_bf16",
        Tier::T0,
        "especial + sintético (NaN/Inf/subnormal/empate)",
        &reference,
        y.as_f32(),
        us,
        (n * 8) as u64,
        det,
    );

    // Soma e produto: só pares cujo resultado das DUAS operações fica na faixa
    // normal do f32. Casos patológicos → `arithmetic_hardware_notes`.
    let pairs = arith_pairs(4096, 0x5eed_1234);
    let n = pairs.len();
    let left: Vec<f32> = pairs.iter().map(|(a, _)| *a).collect();
    let right: Vec<f32> = pairs.iter().map(|(_, b)| *b).collect();
    let mut x = arena.alloc_f32(n)?;
    x.fill_f32(&left);
    let mut b = arena.alloc_f32(n)?;
    b.fill_f32(&right);

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        add_rp(rec, &x, &b, &y)
    })?;
    let reference: Vec<f32> = pairs.iter().map(|(a, b)| oracle_round(*a + *b)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| add_rp(rec, &x, &b, out))?;
    checker.record(
        "add_rp",
        Tier::T0,
        &format!("sintético ({n} pares normais)"),
        &reference,
        y.as_f32(),
        us,
        (n * 12) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        mul_rp(rec, &x, &b, &y)
    })?;
    let reference: Vec<f32> = pairs.iter().map(|(a, b)| oracle_round(*a * *b)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| mul_rp(rec, &x, &b, out))?;
    checker.record(
        "mul_rp",
        Tier::T0,
        &format!("sintético ({n} pares normais)"),
        &reference,
        y.as_f32(),
        us,
        (n * 12) as u64,
        det,
    );

    // ------------------------------------------------- sigmoid / silu exaustivo
    // A grade é a de todos os 65.536 padrões BF16; as entradas NaN e as que
    // desbotam para subnormal no f32 (FTZ do hardware) são contadas à parte
    // (`comparable_grid`) — o recorte é reportado no caso.
    let full = bf16_grid();
    let (grid, sig_nan, sig_subnormal, sig_infinite) =
        comparable_grid(&full, emu::sigmoid_bf16, |_| false);
    let count = grid.len();
    let total = sig_nan + sig_subnormal + sig_infinite + count;
    let scope = format!(
        "grade BF16 {total} padrões: {count} comparados, {sig_nan} NaN, {sig_infinite} infinitos e {sig_subnormal} subnormal/FTZ (ver hardware_notes)"
    );
    println!("sigmoid: {scope}");
    let (silu_grid, silu_nan, silu_subnormal, silu_infinite) =
        comparable_grid(&full, emu::silu_bf16, |value| {
            let sigmoid = emu::sigmoid_bf16_compiled(value);
            sigmoid != 0.0 && sigmoid.abs() < GPU_FLUSH_FLOOR
        });
    println!(
        "silu: grade BF16 {total} padrões: {} comparados, {silu_nan} NaN, {silu_infinite} infinitos e {silu_subnormal} subnormal/FTZ (ver hardware_notes)",
        silu_grid.len()
    );
    let silu_scope = format!(
        "grade BF16 {total} padrões: {} comparados, {silu_nan} NaN, {silu_infinite} infinitos e {silu_subnormal} subnormal/FTZ",
        silu_grid.len()
    );
    let mut gx = arena.alloc_f32(count)?;
    gx.fill_f32(&grid);
    let gy = arena.alloc_f32(count)?;
    let gy2 = arena.alloc_f32(count)?;

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        sigmoid(rec, &gx, &gy)
    })?;
    let reference: Vec<f32> = grid.iter().map(|value| emu::sigmoid_bf16(*value)).collect();
    let det = deterministic(&mut recorder, &gy2, |rec, out| sigmoid(rec, &gx, out))?;
    checker.record(
        "sigmoid_bf16",
        Tier::T1_TRANSCENDENTAL,
        &scope,
        &reference,
        gy.as_f32(),
        us,
        (count * 6) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        sigmoid_compiled(rec, &gx, &gy)
    })?;
    let reference: Vec<f32> = grid
        .iter()
        .map(|value| emu::sigmoid_bf16_compiled(*value))
        .collect();
    let det = deterministic(&mut recorder, &gy2, |rec, out| {
        sigmoid_compiled(rec, &gx, out)
    })?;
    checker.record(
        "sigmoid_compiled",
        Tier::T1_TRANSCENDENTAL,
        &scope,
        &reference,
        gy.as_f32(),
        us,
        (count * 6) as u64,
        det,
    );

    let mut gx = arena.alloc_f32(silu_grid.len())?;
    gx.fill_f32(&silu_grid);
    let gy = arena.alloc_f32(silu_grid.len())?;
    let gy2 = arena.alloc_f32(silu_grid.len())?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        silu(rec, &gx, &gy)
    })?;
    let reference: Vec<f32> = silu_grid
        .iter()
        .map(|value| emu::silu_bf16(*value))
        .collect();
    let det = deterministic(&mut recorder, &gy2, |rec, out| silu(rec, &gx, out))?;
    checker.record(
        "silu_compiled",
        Tier::T1_TRANSCENDENTAL,
        &silu_scope,
        &reference,
        gy.as_f32(),
        us,
        (silu_grid.len() * 6) as u64,
        det,
    );

    // Variante *eager* (`x * mx.sigmoid(x)` em dois kernels): nenhum bloco do
    // modelo a usa — todos usam a compilada —, e ela carrega a divergência de
    // `exp` medida em `eager_silu_deviation_note`. Fica fora dos tiers do plano
    // (que pede `silu`, a variante compilada) e documentada como nota.

    // --------------------------------------------------------------- RMSNorm
    for &group in &[6usize, 100, 128, 130, 256, 1024, 2048, 4096] {
        ensure!(group <= MAX_NORM_GROUP, "grupo {group} acima do limite");
        let rows = 8usize;
        let values = norm_inputs(rows * group, 0x1000 + group as u32);
        let mut nx = arena.alloc_f32(rows * group)?;
        nx.fill_f32(&values);
        let weights = norm_inputs(group, 0x9000 + group as u32);
        let (weight_tensor, _weight_view) =
            synthetic_bf16(&mut arena, "synthetic.norm.weight", &weights)?;
        let ny = arena.alloc_f32(rows * group)?;
        let ny2 = arena.alloc_f32(rows * group)?;

        // sem peso
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            rms_norm_row(rec, &nx, None, &ny, group, RMS_NORM_EPS)
        })?;
        let mut reference = Vec::with_capacity(rows * group);
        for row in values.chunks_exact(group) {
            reference.extend(emu::rms_norm_row(row, None, group, RMS_NORM_EPS));
        }
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            rms_norm_row(rec, &nx, None, out, group, RMS_NORM_EPS)
        })?;
        checker.record(
            "rms_norm_row",
            Tier::T1,
            &format!("sintético grupo={group} sem peso"),
            &reference,
            ny.as_f32(),
            us,
            ((rows * group) * 8) as u64,
            det,
        );

        // com peso BF16 (o kernel lê o peso BF16 do buffer, e o oráculo tem de
        // ver o mesmo peso JÁ arredondado para BF16).
        let weights_bf16: Vec<f32> = weights
            .iter()
            .map(|value| harness::bf16_to_f32(harness::bf16_bits(*value)))
            .collect();
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            rms_norm_row(rec, &nx, Some(&weight_tensor), &ny, group, RMS_NORM_EPS)
        })?;
        let mut reference = Vec::with_capacity(rows * group);
        for row in values.chunks_exact(group) {
            reference.extend(emu::rms_norm_row(
                row,
                Some(&weights_bf16),
                group,
                RMS_NORM_EPS,
            ));
        }
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            rms_norm_row(rec, &nx, Some(&weight_tensor), out, group, RMS_NORM_EPS)
        })?;
        checker.record(
            "rms_norm_row",
            Tier::T1,
            &format!("sintético grupo={group} com peso"),
            &reference,
            ny.as_f32(),
            us,
            ((rows * group) * 10) as u64,
            det,
        );
    }

    // --------------------------------------------------- grouped_rms_norm
    {
        let group = EMBED_HIDDEN;
        let groups_per_row = HC_STREAMS;
        let rows = 4usize;
        let values = norm_inputs(rows * group * groups_per_row, 0x5151_2323);
        let total = group * groups_per_row;
        let weights = norm_inputs(total, 0x7777_8888);
        let weights_bf16: Vec<f32> = weights
            .iter()
            .map(|value| harness::bf16_to_f32(harness::bf16_bits(*value)))
            .collect();
        let mut nx = arena.alloc_f32(rows * total)?;
        nx.fill_f32(&values);
        let (weight_tensor, _weight_view) =
            synthetic_bf16(&mut arena, "synthetic.grouped.weight", &weights)?;
        let ny = arena.alloc_f32(rows * total)?;
        let ny2 = arena.alloc_f32(rows * total)?;
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            grouped_rms_norm(rec, &nx, &weight_tensor, &ny, group, RMS_NORM_EPS)
        })?;
        let mut reference = Vec::with_capacity(rows * total);
        for row in values.chunks_exact(total) {
            reference.extend(emu::grouped_rms_norm(
                row,
                &weights_bf16,
                group,
                RMS_NORM_EPS,
            ));
        }
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            grouped_rms_norm(rec, &nx, &weight_tensor, out, group, RMS_NORM_EPS)
        })?;
        checker.record(
            "grouped_rms_norm",
            Tier::T1,
            "sintético 4 streams x 2048",
            &reference,
            ny.as_f32(),
            us,
            ((rows * total) * 10) as u64,
            det,
        );
    }

    // ------------------------------------------------------- mean_streams
    for &(streams, width) in &[
        (2usize, 1usize),
        (3, 7),
        (4, 64),
        (4, EMBED_HIDDEN),
        (8, 2048),
    ] {
        let rows = 4usize;
        let values = norm_inputs(
            rows * streams * width,
            0x3333 + (streams * 100 + width) as u32,
        );
        let mut nx = arena.alloc_f32(rows * streams * width)?;
        nx.fill_f32(&values);
        let ny = arena.alloc_f32(rows * width)?;
        let ny2 = arena.alloc_f32(rows * width)?;
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            mean_streams(rec, &nx, &ny, streams, width)
        })?;
        let mut reference = Vec::with_capacity(rows * width);
        for row in values.chunks_exact(streams * width) {
            reference.extend(emu::mean_streams(row, streams, width));
        }
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            mean_streams(rec, &nx, out, streams, width)
        })?;
        checker.record(
            "mean_streams",
            MEAN_STREAMS_TIER,
            &format!("sintético streams={streams} width={width}"),
            &reference,
            ny.as_f32(),
            us,
            ((rows * streams * width) * 4) as u64,
            det,
        );
    }

    // ------------------------------------------------------------- tile_embed
    for &(rows, width, streams) in &[
        (1usize, EMBED_HIDDEN, HC_STREAMS),
        (3, EMBED_HIDDEN, HC_STREAMS),
        (23, EMBED_HIDDEN, HC_STREAMS),
    ] {
        let values = norm_inputs(rows * width, 0x4141 + rows as u32);
        let mut nx = arena.alloc_f32(rows * width)?;
        nx.fill_f32(&values);
        let ny = arena.alloc_f32(rows * streams * width)?;
        let ny2 = arena.alloc_f32(rows * streams * width)?;
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            tile_embed(rec, &nx, &ny, width, streams)
        })?;
        let reference = oracle_tile(&values)?;
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            tile_embed(rec, &nx, out, width, streams)
        })?;
        checker.record(
            "tile_embed",
            Tier::T0,
            &format!("sintético rows={rows} width={width} streams={streams}"),
            &reference,
            ny.as_f32(),
            us,
            ((rows * streams * width) * 8) as u64,
            det,
        );
    }

    // ------------------------------------------------------------ embed_rows
    {
        let hidden = EMBED_HIDDEN;
        let groups = hidden / EMBED_GROUP_SIZE;
        let rows = 24usize;
        let mut rng = Rng(0xfeed_face);
        let ids: Vec<u32> = (0..rows)
            .map(|index| {
                if index == 0 {
                    0
                } else if index == 1 {
                    (SYNTH_VOCAB - 1) as u32
                } else {
                    rng.next_u32() % SYNTH_VOCAB as u32
                }
            })
            .collect();
        let kpacked = hidden / 4;
        let weight: Vec<u8> = (0..SYNTH_VOCAB * kpacked)
            .flat_map(|_| {
                let word = rng.next_u32();
                word.to_le_bytes()
            })
            .collect();
        let scales: Vec<u8> = (0..SYNTH_VOCAB * groups)
            .flat_map(|_| {
                let value = 0.01f32 + rng.f32().abs() * 0.03;
                harness::bf16_bits(value).to_le_bytes()
            })
            .collect();
        let biases: Vec<u8> = (0..SYNTH_VOCAB * groups)
            .flat_map(|_| {
                let value = -0.02f32 + rng.f32() * 0.01;
                harness::bf16_bits(value).to_le_bytes()
            })
            .collect();
        // Oráculo: espelho da dequantização de `model40::embed_tokens`
        // (`round(q*s + b)`, grupo 64, escalas/viés BF16). Calculado antes de
        // mover os bytes para a arena.
        let mut reference = Vec::with_capacity(rows * hidden);
        for &id in ids.iter() {
            let token = id as usize;
            let weight_row = &weight[token * kpacked * 4..(token + 1) * kpacked * 4];
            let scale_row = &scales[token * groups * 2..(token + 1) * groups * 2];
            let bias_row = &biases[token * groups * 2..(token + 1) * groups * 2];
            for column in 0..hidden {
                let offset = (column / 4) * 4;
                let word = u32::from_le_bytes([
                    weight_row[offset],
                    weight_row[offset + 1],
                    weight_row[offset + 2],
                    weight_row[offset + 3],
                ]);
                let quantized = ((word >> ((column % 4) * 8)) & 0xff) as f32;
                let group = column / EMBED_GROUP_SIZE;
                let scale = harness::bf16_to_f32(u16::from_le_bytes([
                    scale_row[group * 2],
                    scale_row[group * 2 + 1],
                ]));
                let bias = harness::bf16_to_f32(u16::from_le_bytes([
                    bias_row[group * 2],
                    bias_row[group * 2 + 1],
                ]));
                reference.push(oracle_round(quantized * scale + bias));
            }
        }
        let (weight_tensor, _w) = synthetic_tensor(
            &mut arena,
            "synthetic.embed.weight",
            weight,
            SYNTH_VOCAB * kpacked,
            ElementType::U32,
            vec![SYNTH_VOCAB, kpacked],
            DType::U32,
        )?;
        let (scales_tensor, _s) = synthetic_tensor(
            &mut arena,
            "synthetic.embed.scales",
            scales.clone(),
            SYNTH_VOCAB * groups,
            ElementType::BF16,
            vec![SYNTH_VOCAB, groups],
            DType::BF16,
        )?;
        let (biases_tensor, _b) = synthetic_tensor(
            &mut arena,
            "synthetic.embed.biases",
            biases.clone(),
            SYNTH_VOCAB * groups,
            ElementType::BF16,
            vec![SYNTH_VOCAB, groups],
            DType::BF16,
        )?;
        let mut tokens = arena.alloc(rows, ElementType::U32)?;
        fill_bytes(&mut tokens, &u32_bytes(&ids), "synthetic.embed.tokens")?;
        let ny = arena.alloc_f32(rows * hidden)?;
        let ny2 = arena.alloc_f32(rows * hidden)?;
        let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
            embed_rows(
                rec,
                &weight_tensor,
                &scales_tensor,
                &biases_tensor,
                &tokens,
                &ny,
                hidden,
            )
        })?;
        let det = deterministic(&mut recorder, &ny2, |rec, out| {
            embed_rows(
                rec,
                &weight_tensor,
                &scales_tensor,
                &biases_tensor,
                &tokens,
                out,
                hidden,
            )
        })?;
        checker.record(
            "embed_rows",
            Tier::T0,
            "sintético q8/g64 (24 ids)",
            &reference,
            ny.as_f32(),
            us,
            ((rows * hidden) * 2) as u64,
            det,
        );
    }

    Ok(())
}
// -------------------------------------------------------------- casos reais

/// Casos com pack realinhado + dumps v2 (ativações do P2/P3 e pesos do pack).
fn real_cases(
    ctx: &MetalContext,
    pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
    checker: &mut Checker,
) -> Result<()> {
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(ctx)?;
    let mut recorder = Recorder::new(ctx, &pipelines);

    let p3 = dumps.join("P3");
    let p2 = dumps.join("P2");
    let wide = ELEM_ROWS * gdn_hidden_wide();

    // ------------------------------------------------------- round/add/mul
    let a_path = p3.join("layer_00_prefill_layer_out.npy");
    let b_path = p3.join("layer_01_prefill_layer_out.npy");
    let a = read_rows(&a_path, gdn_hidden_wide(), ELEM_ROWS)?;
    let b = read_rows(&b_path, gdn_hidden_wide(), ELEM_ROWS)?;
    let mut ax = arena.alloc_f32(wide)?;
    ax.fill_f32(&a);
    let mut bx = arena.alloc_f32(wide)?;
    bx.fill_f32(&b);
    let y = arena.alloc_f32(wide)?;
    let y2 = arena.alloc_f32(wide)?;

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        round_bf16(rec, &ax, &y)
    })?;
    let reference: Vec<f32> = a.iter().map(|value| oracle_round(*value)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| round_bf16(rec, &ax, out))?;
    checker.record(
        "round_bf16",
        Tier::T0,
        "P3 layer_00_out (16 linhas de 8192)",
        &reference,
        y.as_f32(),
        us,
        (wide * 8) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        add_rp(rec, &ax, &bx, &y)
    })?;
    let reference: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(left, right)| oracle_round(*left + *right))
        .collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| add_rp(rec, &ax, &bx, out))?;
    checker.record(
        "add_rp",
        Tier::T0,
        "P3 layer_00_out + layer_01_out",
        &reference,
        y.as_f32(),
        us,
        (wide * 12) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        mul_rp(rec, &ax, &bx, &y)
    })?;
    let reference: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(left, right)| oracle_round(*left * *right))
        .collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| mul_rp(rec, &ax, &bx, out))?;
    checker.record(
        "mul_rp",
        Tier::T0,
        "P3 layer_00_out * layer_01_out",
        &reference,
        y.as_f32(),
        us,
        (wide * 12) as u64,
        det,
    );

    // ---------------------------------------------------- sigmoid / silu
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        sigmoid(rec, &ax, &y)
    })?;
    let reference: Vec<f32> = a.iter().map(|value| emu::sigmoid_bf16(*value)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| sigmoid(rec, &ax, out))?;
    checker.record(
        "sigmoid_bf16",
        Tier::T1_TRANSCENDENTAL,
        "P3 layer_00_out (16 x 8192)",
        &reference,
        y.as_f32(),
        us,
        (wide * 6) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        sigmoid_compiled(rec, &ax, &y)
    })?;
    let reference: Vec<f32> = a
        .iter()
        .map(|value| emu::sigmoid_bf16_compiled(*value))
        .collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| {
        sigmoid_compiled(rec, &ax, out)
    })?;
    checker.record(
        "sigmoid_compiled",
        Tier::T1_TRANSCENDENTAL,
        "P3 layer_00_out (16 x 8192)",
        &reference,
        y.as_f32(),
        us,
        (wide * 6) as u64,
        det,
    );

    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        silu(rec, &ax, &y)
    })?;
    let reference: Vec<f32> = a.iter().map(|value| emu::silu_bf16(*value)).collect();
    let det = deterministic(&mut recorder, &y2, |rec, out| silu(rec, &ax, out))?;
    checker.record(
        "silu_compiled",
        Tier::T1_TRANSCENDENTAL,
        "P3 layer_00_out (16 x 8192)",
        &reference,
        y.as_f32(),
        us,
        (wide * 6) as u64,
        det,
    );

    // ------------------------------------------------- rms_norm_row 2048 s/ peso
    let final_mixed = read_rows(
        &p3.join("global_prefill_final_mixed.npy"),
        EMBED_HIDDEN,
        ELEM_ROWS,
    )?;
    let mut nx = arena.alloc_f32(final_mixed.len())?;
    nx.fill_f32(&final_mixed);
    let ny = arena.alloc_f32(final_mixed.len())?;
    let ny2 = arena.alloc_f32(final_mixed.len())?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        rms_norm_row(rec, &nx, None, &ny, EMBED_HIDDEN, RMS_NORM_EPS)
    })?;
    let mut reference = Vec::with_capacity(final_mixed.len());
    for row in final_mixed.chunks_exact(EMBED_HIDDEN) {
        reference.extend(emu::rms_norm_row(row, None, EMBED_HIDDEN, RMS_NORM_EPS));
    }
    let det = deterministic(&mut recorder, &ny2, |rec, out| {
        rms_norm_row(rec, &nx, None, out, EMBED_HIDDEN, RMS_NORM_EPS)
    })?;
    checker.record(
        "rms_norm_row",
        Tier::T1,
        "P3 final_mixed (16 x 2048, sem peso)",
        &reference,
        ny.as_f32(),
        us,
        (final_mixed.len() * 8) as u64,
        det,
    );

    // ------------------------------------------- grouped_rms_norm (HC, 4 x 2048)
    let hc_in = read_rows(
        &p3.join("layer_00_prefill_layer_in.npy"),
        gdn_hidden_wide(),
        NORM_ROWS,
    )?;
    let mixer_norm = pack
        .tensor(PACK_TENSOR_MIXER_NORM)
        .with_context(|| format!("tensor {PACK_TENSOR_MIXER_NORM} ausente"))?;
    let mixer_weight = tensor_to_f32(mixer_norm);
    ensure!(
        mixer_weight.len() == gdn_hidden_wide(),
        "peso do mixer tem {} elementos, esperado {}",
        mixer_weight.len(),
        gdn_hidden_wide()
    );
    let mut hx = arena.alloc_f32(hc_in.len())?;
    hx.fill_f32(&hc_in);
    let hy = arena.alloc_f32(hc_in.len())?;
    let hy2 = arena.alloc_f32(hc_in.len())?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        grouped_rms_norm(rec, &hx, mixer_norm, &hy, EMBED_HIDDEN, RMS_NORM_EPS)
    })?;
    let mut reference = Vec::with_capacity(hc_in.len());
    for row in hc_in.chunks_exact(gdn_hidden_wide()) {
        reference.extend(emu::grouped_rms_norm(
            row,
            &mixer_weight,
            EMBED_HIDDEN,
            RMS_NORM_EPS,
        ));
    }
    let det = deterministic(&mut recorder, &hy2, |rec, out| {
        grouped_rms_norm(rec, &hx, mixer_norm, out, EMBED_HIDDEN, RMS_NORM_EPS)
    })?;
    checker.record(
        "grouped_rms_norm",
        Tier::T1,
        "P3 layer_00_in (8 x 8192, peso hc_norm do pack)",
        &reference,
        hy.as_f32(),
        us,
        (hc_in.len() * 10) as u64,
        det,
    );

    // ------------------------------------------------------- mean_streams
    // Saída: `[rows, 2048]` (um plano por linha), não os 8192 da entrada.
    let mhy = arena.alloc_f32(hc_in.len() / HC_STREAMS)?;
    let mhy2 = arena.alloc_f32(hc_in.len() / HC_STREAMS)?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        mean_streams(rec, &hx, &mhy, HC_STREAMS, EMBED_HIDDEN)
    })?;
    let mut reference = Vec::with_capacity(hc_in.len() / HC_STREAMS);
    for row in hc_in.chunks_exact(gdn_hidden_wide()) {
        reference.extend(emu::mean_streams(row, HC_STREAMS, EMBED_HIDDEN));
    }
    let det = deterministic(&mut recorder, &mhy2, |rec, out| {
        mean_streams(rec, &hx, out, HC_STREAMS, EMBED_HIDDEN)
    })?;
    checker.record(
        "mean_streams",
        MEAN_STREAMS_TIER,
        "P3 layer_00_in (8 x 8192 = 8 x 4 x 2048 streams)",
        &reference,
        mhy.as_f32(),
        us,
        (hc_in.len() * 4) as u64,
        det,
    );

    // ---------------------------------------- rms_norm_row 128 (norma do GDN)
    let gdn_norm = pack
        .tensor(PACK_TENSOR_GDN_NORM)
        .with_context(|| format!("tensor {PACK_TENSOR_GDN_NORM} ausente"))?;
    let gdn_weight = tensor_to_f32(gdn_norm);
    let gdn_group = gdn_weight.len();
    let (gdn_values, gdn_shape) =
        read_npy_f32(&p2.join("layer_00_decode_gdn_q.npy")).with_context(|| "read P2 gdn q")?;
    ensure!(
        gdn_shape.len() == 3 && gdn_shape[2] == gdn_group,
        "P2 gdn_q shape {gdn_shape:?}, esperado [.., .., {gdn_group}]"
    );
    // 16 cabeças x 128 por posição; repete 8x para ter vetor de bench maior.
    let gdn_rows: Vec<f32> = gdn_values
        .iter()
        .cycle()
        .take(gdn_values.len() * 8)
        .copied()
        .collect();
    let mut gx = arena.alloc_f32(gdn_rows.len())?;
    gx.fill_f32(&gdn_rows);
    let gy = arena.alloc_f32(gdn_rows.len())?;
    let gy2 = arena.alloc_f32(gdn_rows.len())?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        rms_norm_row(rec, &gx, Some(gdn_norm), &gy, gdn_group, RMS_NORM_EPS)
    })?;
    let mut reference = Vec::with_capacity(gdn_rows.len());
    for row in gdn_rows.chunks_exact(gdn_group) {
        reference.extend(emu::rms_norm_row(
            row,
            Some(&gdn_weight),
            gdn_group,
            RMS_NORM_EPS,
        ));
    }
    let det = deterministic(&mut recorder, &gy2, |rec, out| {
        rms_norm_row(rec, &gx, Some(gdn_norm), out, gdn_group, RMS_NORM_EPS)
    })?;
    checker.record(
        "rms_norm_row",
        Tier::T1,
        &format!(
            "P2 gdn_q ({} linhas de {gdn_group}, peso linear_attn.norm)",
            gdn_rows.len() / gdn_group
        ),
        &reference,
        gy.as_f32(),
        us,
        (gdn_rows.len() * 10) as u64,
        det,
    );

    // ---------------------------------------- rms_norm_row 256 (q_norm do QSA)
    let q_norm = pack
        .tensor(PACK_TENSOR_QSA_QNORM)
        .with_context(|| format!("tensor {PACK_TENSOR_QSA_QNORM} ausente"))?;
    let q_weight = tensor_to_f32(q_norm);
    let q_group = q_weight.len();
    let (qsa_values, qsa_shape) = read_npy_f32(&p2.join("layer_03_prefill_qsa_q_post_rope.npy"))
        .with_context(|| "read P2 qsa q")?;
    ensure!(
        qsa_shape.len() == 4 && qsa_shape[3] == q_group,
        "P2 qsa_q shape {qsa_shape:?}, esperado [.., .., .., {q_group}]"
    );
    let mut qx = arena.alloc_f32(qsa_values.len())?;
    qx.fill_f32(&qsa_values);
    let qy = arena.alloc_f32(qsa_values.len())?;
    let qy2 = arena.alloc_f32(qsa_values.len())?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        rms_norm_row(rec, &qx, Some(q_norm), &qy, q_group, RMS_NORM_EPS)
    })?;
    let mut reference = Vec::with_capacity(qsa_values.len());
    for row in qsa_values.chunks_exact(q_group) {
        reference.extend(emu::rms_norm_row(
            row,
            Some(&q_weight),
            q_group,
            RMS_NORM_EPS,
        ));
    }
    let det = deterministic(&mut recorder, &qy2, |rec, out| {
        rms_norm_row(rec, &qx, Some(q_norm), out, q_group, RMS_NORM_EPS)
    })?;
    checker.record(
        "rms_norm_row",
        Tier::T1,
        &format!(
            "P2 qsa_q ({} linhas de {q_group}, peso q_norm)",
            qsa_values.len() / q_group
        ),
        &reference,
        qy.as_f32(),
        us,
        (qsa_values.len() * 10) as u64,
        det,
    );

    // ------------------------------------------------------------- embed_rows
    let embed_weight = pack
        .tensor(PACK_TENSOR_EMBED_WEIGHT)
        .with_context(|| format!("tensor {PACK_TENSOR_EMBED_WEIGHT} ausente"))?;
    let embed_scales = pack
        .tensor(PACK_TENSOR_EMBED_SCALES)
        .with_context(|| format!("tensor {PACK_TENSOR_EMBED_SCALES} ausente"))?;
    let embed_biases = pack
        .tensor(PACK_TENSOR_EMBED_BIASES)
        .with_context(|| format!("tensor {PACK_TENSOR_EMBED_BIASES} ausente"))?;
    let (ids_i64, ids_shape) = read_npy_i64(&p3.join("ids.npy")).with_context(|| "read P3 ids")?;
    ensure!(
        ids_shape.len() == 1,
        "P3 ids shape {ids_shape:?}, esperado [S]"
    );
    let ids: Vec<u32> = ids_i64
        .iter()
        .map(|value| {
            ensure!(
                *value >= 0 && *value <= u32::MAX as i64,
                "id {value} fora de u32"
            );
            Ok(*value as u32)
        })
        .collect::<Result<Vec<u32>>>()?;
    let mut tokens = arena.alloc(ids.len(), ElementType::U32)?;
    fill_bytes(&mut tokens, &u32_bytes(&ids), "P3 ids")?;
    let ey = arena.alloc_f32(ids.len() * EMBED_HIDDEN)?;
    let ey2 = arena.alloc_f32(ids.len() * EMBED_HIDDEN)?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        embed_rows(
            rec,
            embed_weight,
            embed_scales,
            embed_biases,
            &tokens,
            &ey,
            EMBED_HIDDEN,
        )
    })?;
    let reference = oracle_embed(cpu_pack, &ids)?;
    let det = deterministic(&mut recorder, &ey2, |rec, out| {
        embed_rows(
            rec,
            embed_weight,
            embed_scales,
            embed_biases,
            &tokens,
            out,
            EMBED_HIDDEN,
        )
    })?;
    checker.record(
        "embed_rows",
        Tier::T0,
        &format!("P3 ids ({} tokens, embed q8/g64 do pack)", ids.len()),
        &reference,
        ey.as_f32(),
        us,
        ((ids.len() * EMBED_HIDDEN) * 2) as u64,
        det,
    );

    // ------------------------------------------------------------ tile_embed
    let embed_out = read_rows(
        &p3.join("global_prefill_embed_out.npy"),
        EMBED_HIDDEN,
        ids.len(),
    )?;
    let mut tx = arena.alloc_f32(embed_out.len())?;
    tx.fill_f32(&embed_out);
    let ty = arena.alloc_f32(embed_out.len() * HC_STREAMS)?;
    let ty2 = arena.alloc_f32(embed_out.len() * HC_STREAMS)?;
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_REPS, |rec| {
        tile_embed(rec, &tx, &ty, EMBED_HIDDEN, HC_STREAMS)
    })?;
    let reference = oracle_tile(&embed_out)?;
    let det = deterministic(&mut recorder, &ty2, |rec, out| {
        tile_embed(rec, &tx, out, EMBED_HIDDEN, HC_STREAMS)
    })?;
    checker.record(
        "tile_embed",
        Tier::T0,
        &format!(
            "P3 embed_out ({} x 2048, 4 streams)",
            embed_out.len() / EMBED_HIDDEN
        ),
        &reference,
        ty.as_f32(),
        us,
        ((embed_out.len() * HC_STREAMS) * 8) as u64,
        det,
    );

    Ok(())
}

/// Largura do estado alargado (4 streams x 2048), sem depender do `model` aqui.
fn gdn_hidden_wide() -> usize {
    HC_STREAMS * EMBED_HIDDEN
}

// --------------------------------------------------------------------- gate

/// Gate completo: casos sintéticos + casos reais (pack e dumps).
fn run_gate() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack não encontrado em {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    ensure!(
        dumps.exists(),
        "dumps não encontrados em {} (LLMH_DUMPS)",
        dumps.display()
    );
    println!("=== V3 gate ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());

    let ctx = MetalContext::new()?;
    println!(
        "device: {} (maxBufferLength {} B)",
        ctx.device.name(),
        ctx.device.maxBufferLength()
    );

    let mut checker = Checker::new();
    synthetic_cases(&ctx, &mut checker)?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = loader::Pack::open(&pack_dir)
        .with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    real_cases(&ctx, &pack, &cpu_pack, &dumps, &mut checker)?;

    // ------------------------------------------------------------ veredito
    let parity_ok = harness::all_pass(&checker.rows);
    let all_ok = parity_ok && checker.all_bit_identical;
    let worst_mismatch = checker
        .rows
        .iter()
        .map(|row| row.mismatch_frac)
        .fold(0.0f64, f64::max);
    let max_ulp = checker
        .rows
        .iter()
        .map(|row| row.max_ulp_bf16)
        .max()
        .unwrap_or(0);
    println!(
        "vereditos: {} casos, {} elementos comparados, worst mismatch_frac={worst_mismatch:.3e}, max_ulp_bf16={max_ulp}, determinismo={}",
        checker.cases.len(),
        checker.elements,
        checker.all_bit_identical
    );
    for case in &checker.cases {
        if !case.pass {
            println!(
                "FALHOU: {} ({}) mismatch_frac={:.3e} ulp={} rel_l2={:.3e} determinismo={}",
                case.op,
                case.tier,
                case.mismatch_frac,
                case.max_ulp_bf16,
                case.rel_l2,
                case.determinism_bit_identical
            );
        }
    }
    ensure!(
        parity_ok,
        "paridade fora do tier em {:?}",
        checker
            .cases
            .iter()
            .filter(|case| !case.pass)
            .collect::<Vec<_>>()
    );
    ensure!(
        checker.all_bit_identical,
        "determinismo violado: duas execuções não são bit a bit idênticas"
    );

    // ------------------------------------------------------------ artefatos
    let bench = BenchArtifact {
        test: "v3_elem".to_string(),
        pack: repo_relative(&pack_dir),
        dumps: repo_relative(&dumps),
        device: ctx.device.name().to_string(),
        pass: all_ok,
        hardware_notes: checker.notes.clone(),
        cases: checker.cases,
        metrics: Metrics {
            worst_mismatch_frac: worst_mismatch,
            max_ulp_bf16: max_ulp,
            elements_compared: checker.elements,
            all_bit_identical: checker.all_bit_identical,
        },
    };
    harness::write_json(artifact("bench_V3.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V3.json"),
        &CompareArtifact {
            test: "v3_elem".to_string(),
            pass: parity_ok && checker.all_bit_identical,
            rows: checker.rows,
        },
    )?;
    // A V3 não cria métrica de ratchet nova (fatia de corretude, plano V1 §3):
    // o arquivo fica registrado com lista vazia para o merge do coordenador.
    harness::write_json(
        artifact("ratchet_pending/V3.json"),
        &RatchetPending { metrics: vec![] },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V3.json").display(),
        artifact("bench_V3.json").display(),
        artifact("ratchet_pending/V3.json").display()
    );
    println!(
        "V3 gate: PASS ({} casos, {} elementos, worst mismatch_frac={worst_mismatch:.3e}, ulp={max_ulp}, determinismo={})",
        bench.cases.len(),
        bench.metrics.elements_compared,
        bench.metrics.all_bit_identical
    );
    Ok(())
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<serde_json::Value>,
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps v2; roda sob lockf com --ignored"]
fn v3_elem_gate() {
    if let Err(error) = run_gate() {
        panic!("V3 gate FAIL: {error:#}");
    }
}

/// Sem pack nem dumps: os casos sintéticos rodam no `cargo test --workspace`
/// (são pulados só se não houver dispositivo Metal).
#[test]
fn synthetic_kernels_match_the_cpu_oracle() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let mut checker = Checker::new();
    if let Err(error) = synthetic_cases(&ctx, &mut checker) {
        panic!("V3 synthetic FAIL: {error:#}");
    }
    for case in &checker.cases {
        assert!(
            case.pass,
            "{} ({}) fora do tier: mismatch_frac={:.3e} ulp={} rel_l2={:.3e} determinismo={}",
            case.op,
            case.tier,
            case.mismatch_frac,
            case.max_ulp_bf16,
            case.rel_l2,
            case.determinism_bit_identical
        );
    }
    assert!(harness::all_pass(&checker.rows));
    assert!(
        checker.all_bit_identical,
        "determinismo violado nos casos sintéticos"
    );
}

/// Caminhos de erro de forma: falham em Rust, sem pânico e sem dispatch.
#[test]
fn bad_shapes_fail_before_dispatch() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let pipelines = pipeline_cache(&ctx).expect("compile V3 kernels");
    let mut recorder = Recorder::new(&ctx, &pipelines);

    let x = arena.alloc_f32(64).expect("x");
    let y_short = arena.alloc_f32(32).expect("y short");
    let y_long = arena.alloc_f32(128).expect("y long");

    // elementos diferentes
    assert!(round_bf16(&mut recorder, &x, &y_short).is_err());
    assert!(add_rp(&mut recorder, &x, &y_short, &y_long).is_err());
    assert!(sigmoid(&mut recorder, &x, &y_long).is_err());
    assert!(silu(&mut recorder, &x, &y_long).is_err());

    // grupo não divide o comprimento
    assert!(rms_norm_row(&mut recorder, &x, None, &y_long, 6, RMS_NORM_EPS).is_err());
    // grupo acima do limite de um threadgroup
    let big_x = arena.alloc_f32(MAX_NORM_GROUP + 4).expect("big x");
    let big_y = arena.alloc_f32(MAX_NORM_GROUP + 4).expect("big y");
    assert!(
        rms_norm_row(
            &mut recorder,
            &big_x,
            None,
            &big_y,
            MAX_NORM_GROUP + 4,
            RMS_NORM_EPS
        )
        .is_err()
    );

    // streams/width não dividem a entrada
    assert!(mean_streams(&mut recorder, &x, &y_short, 4, 16).is_err());
    assert!(mean_streams(&mut recorder, &x, &y_short, 4, 15).is_err());
    // tile com saída de tamanho errado
    assert!(tile_embed(&mut recorder, &x, &y_short, 16, 4).is_err());
    // embedding: hidden que não fecha grupo 64 / pesos com forma errada
    let (weight, _w) = synthetic_tensor(
        &mut arena,
        "bad.embed.weight",
        vec![0u8; 4],
        1,
        ElementType::U32,
        vec![1, 1],
        DType::U32,
    )
    .expect("bad weight");
    let (scales, _s) =
        synthetic_bf16(&mut arena, "bad.embed.scales", &[0.0, 0.0]).expect("bad scales");
    let (biases, _b) =
        synthetic_bf16(&mut arena, "bad.embed.biases", &[0.0, 0.0]).expect("bad biases");
    let tokens = arena.alloc(1, ElementType::U32).expect("tokens");
    let out = arena.alloc_f32(EMBED_HIDDEN).expect("out");
    assert!(
        embed_rows(
            &mut recorder,
            &weight,
            &scales,
            &biases,
            &tokens,
            &out,
            EMBED_HIDDEN
        )
        .is_err(),
        "peso com forma incompatível tem de falhar antes do dispatch"
    );
}
