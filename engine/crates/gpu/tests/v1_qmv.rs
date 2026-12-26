//! Gate da V1 — qmv q4/q8 (M = 1) no Metal: porta exata dos kernels
//! `qmv_fast_impl`/`qmv_impl` do MLX 0.32.2 (`kernels/k_qmv.metal`).
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v1_qmv -- --ignored --nocapture
//! ```
//!
//! O que é medido e verificado:
//! 1. **T0 bit a bit** contra o oráculo CPU (`mlx_emu::qk::forward` /
//!    `mtp::qk32::Mat::forward`, `rows = 1`) em 6 matrizes reais: lm_head q8
//!    (248.320 × 2.048), `in_proj_qkv` q4 da camada 0 (8.192 × 2.048),
//!    `out_proj` q8 de uma GDN (2.048 × 4.096), `q_proj` q8 de uma QSA,
//!    `q_proj` q4/g32 da cabeça MTP e `shared_expert_gate` (N = 1, que força o
//!    caminho lento `qmv_impl` sobre matriz real);
//! 2. **GB/s GPU p50**: lm_head ≥ 250 e matriz 8.192 × 2.048 ≥ 230 — esta
//!    última medida numa cadeia com as 31 matrizes reais desse shape (~290 MB
//!    de footprint, fora de cache), não num único tensor aquecido;
//! 3. **determinismo** bit-exato entre duas execuções em buffers distintos;
//! 4. artefatos `compare_V1.json`, `bench_V1.json` e `ratchet_pending/V1.json`.
//!
//! Protocolo de tempo (plano V1 §2): **N = 3 processos, mediana**. O processo
//! pai sobe 3 filhos (`LLMH_V1_CHILD=1`), cada um com aquecimento próprio e
//! `SAMPLES` amostras por medida; a mediana é o que vale para o gate.
//!
//! O teste não-ignorado `synthetic_qmv_matches_the_cpu_oracle_in_both_paths`
//! cobre os dois caminhos do despacho com matrizes sintéticas pequenas —
//! inclusive K não múltiplo do bloco e N < 8 — sempre contra o mesmo oráculo
//! CPU, sem pack real.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_qmv::{self, Qmat, pipeline_cache, qmv};
use gpu::pack::GpuPack;
use harness_io::npy::read_npy_f32;
use loader::{DType, Pack};
use model::mlx_emu::qk::{self, QMat};
use model::mtp::qk32;
use objc2::Message;
use objc2_metal::MTLDevice;
use serde::Serialize;

/// Grupo de quantização do tronco.
const GROUP_SIZE: usize = 64;
/// Grupo de quantização da cabeça MTP (`mtplx_runtime.json`).
const MTP_GROUP_SIZE: usize = 32;

/// Dispatches do lm_head por amostra de tempo (o tensor tem ~286 MB: uma
/// amostra com 8 dispatches lê ~2,3 GB, o que dá resolução ao timestamp).
const LM_HEAD_DISPATCHES: usize = 8;
/// Amostras de tempo por processo.
const SAMPLES: usize = 15;
/// Aquecimentos antes de cronometrar (pack no page cache, pipelines compilados).
const WARMUP: usize = 2;
/// Processos independentes do protocolo do plano V1 §2.
const RUN_REPETITIONS: usize = 3;
/// Gate do plano (critérios da V1 §3).
const LM_HEAD_TARGET_GBPS: f64 = 250.0;
const WIDE_MATRIX_TARGET_GBPS: f64 = 230.0;

/// Uma matriz real do pack com a entrada real que a alimenta.
struct MatrixCase {
    /// Rótulo legível (vai para o `compare_V1.json`).
    label: &'static str,
    /// Base dos tensores `base.{weight,scales,biases}`.
    base: &'static str,
    group_size: usize,
    /// Dump P3 com a ativação de entrada (linha real).
    npy: &'static str,
    /// Linha do dump usada como entrada.
    row: usize,
}

/// As matrizes do critério da V1 (plano §3) mais um caso real do caminho
/// lento (`N = 1`).
const MATRIX_CASES: &[MatrixCase] = &[
    MatrixCase {
        label: "lm_head q8/g64 (248320x2048)",
        base: "language_model.lm_head",
        group_size: GROUP_SIZE,
        npy: "P3/global_prefill_final_mixed.npy",
        row: 0,
    },
    MatrixCase {
        label: "in_proj_qkv q4/g64 (GDN camada 0, 8192x2048)",
        base: "language_model.model.layers.0.linear_attn.in_proj_qkv",
        group_size: GROUP_SIZE,
        npy: "P3/global_prefill_embed_out.npy",
        row: 0,
    },
    MatrixCase {
        label: "out_proj q8/g64 (GDN camada 0, 2048x4096)",
        base: "language_model.model.layers.0.linear_attn.out_proj",
        group_size: GROUP_SIZE,
        npy: "P3/layer_00_prefill_layer_out.npy",
        row: 0,
    },
    MatrixCase {
        label: "q_proj q8/g64 (QSA camada 11, 8192x2048)",
        base: "language_model.model.layers.11.self_attn.q_proj",
        group_size: GROUP_SIZE,
        npy: "P3/layer_11_prefill_layer_in.npy",
        row: 0,
    },
    MatrixCase {
        label: "q_proj q4/g32 (cabeca MTP, 8192x2048)",
        base: "mtp.layers.0.self_attn.q_proj",
        group_size: MTP_GROUP_SIZE,
        npy: "P3/global_prefill_final_mixed.npy",
        row: 0,
    },
    MatrixCase {
        label: "shared_expert_gate q8/g64 N=1 (caminho lento)",
        base: "language_model.model.layers.0.mlp.shared_expert_gate",
        group_size: GROUP_SIZE,
        npy: "P3/layer_00_prefill_layer_in.npy",
        row: 0,
    },
];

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

/// Linha `row` de um dump f32, truncada nas primeiras `columns` colunas.
fn dump_row(path: &Path, row: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[0] > row,
        "{} tem shape {shape:?}, preciso de ao menos {} linhas",
        path.display(),
        row + 1
    );
    let width = shape[1];
    ensure!(
        columns <= width,
        "{}: linha tem {width} colunas, caso pede {columns}",
        path.display()
    );
    Ok(values[row * width..row * width + columns].to_vec())
}

/// Oráculo CPU da mesma matriz: `qk` para o tronco (g64) e o porte `qk32`
/// (bit a bit idêntico, provado em V13a) para a MTP (g32).
fn oracle_forward(cpu_pack: &Pack, base: &str, group_size: usize, x: &[f32]) -> Result<Vec<f32>> {
    if group_size == GROUP_SIZE {
        let mat = QMat::from_pack(cpu_pack, base)?;
        Ok(qk::forward(&mat, x, 1))
    } else {
        let mat = qk32::Mat::from_pack(cpu_pack, base, group_size)?;
        Ok(mat.forward(x, 1))
    }
}

// ------------------------------------------------------------ artefatos
#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    protocol: ProtocolInfo,
    matrices: Vec<MatrixRun>,
    lm_head: LmHeadBench,
    chain: ChainBench,
    determinism: DeterminismInfo,
    metrics: Metrics,
    runs: Vec<RunMeasurement>,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    samples_per_process: usize,
    dispatches_per_lm_head_sample: usize,
    median_of: Vec<String>,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct MatrixRun {
    label: String,
    base: String,
    bits: u8,
    group_size: usize,
    out: usize,
    input: usize,
    path: String,
    kernel: String,
    values_per_thread: usize,
    bytes_per_dispatch: usize,
    oracle: String,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    rel_l2: f64,
    max_abs: f64,
    pass: bool,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct LmHeadBench {
    bytes_per_dispatch: u64,
    dispatches_per_sample: usize,
    samples: usize,
    gbps_p50: f64,
    gbps_min: f64,
    us_per_dispatch_p50: f64,
    target_gbps: f64,
    pass: bool,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct ChainBench {
    matrices: usize,
    bytes_per_chain: u64,
    chain_ms_p50: f64,
    gbps_p50: f64,
    gbps_min: f64,
    single_tensor_gbps: f64,
    single_tensor_note: String,
    target_gbps: f64,
    pass: bool,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct DeterminismInfo {
    lm_head_bit_identical: bool,
    chain_bit_identical: bool,
    lm_head_values: usize,
    chain_values: usize,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V1.qmv_q8_lm_head_gbps")]
    qmv_q8_lm_head_gbps: f64,
    #[serde(rename = "V1.qmv_q4_8192x2048_gbps")]
    qmv_q4_8192x2048_gbps: f64,
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<RatchetMetric>,
}

#[derive(Debug, Serialize)]
struct RatchetMetric {
    name: String,
    file: String,
    kind: String,
    path: Vec<String>,
    direction: String,
    best: f64,
    eps: f64,
}

/// Medição de um processo (filho): tudo que precisa de GPU/pack.
#[derive(Debug, Serialize, serde::Deserialize)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    matrices: Vec<MatrixRun>,
    lm_head: LmHeadBench,
    chain: ChainBench,
    determinism: DeterminismInfo,
    parity_rows: Vec<ParityRow>,
}

fn main_test(repetition: usize) -> Result<RunMeasurement> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    println!("=== V1 processo {repetition} ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());

    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack =
        Pack::open(&pack_dir).with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);
    println!(
        "device: {} ({} tensores no pack)",
        ctx.device.name(),
        pack.tensors().len()
    );

    // ------------------------------------------------- paridade (T0) vs CPU
    let mut matrices = Vec::new();
    let mut parity_rows = Vec::new();
    for case in MATRIX_CASES {
        let mat = Qmat::open(&pack, case.base, case.group_size)
            .with_context(|| format!("{}: abrir matriz", case.base))?;
        ensure!(
            mat.weight.shape[0] == mat.out && mat.input > 0,
            "{}: shapes inesperados {:?}",
            case.base,
            mat.weight.shape
        );
        let x_row = dump_row(&dumps.join(case.npy), case.row, mat.input)?;
        ensure!(
            x_row.len() == mat.input,
            "{}: entrada de {} elementos != K={}",
            case.base,
            x_row.len(),
            mat.input
        );
        let mut x_view = arena.alloc_f32(mat.input)?;
        x_view.fill_f32(&x_row);
        let y_view = arena.alloc_f32(mat.out)?;

        // aquecimento: a primeira chamada de cada kernel paga a compilação do
        // MTLComputePipelineState (e o pack ainda pode estar frio no cache)
        recorder.begin_step()?;
        qmv(&mut recorder, &mat, &x_view, &y_view)?;
        recorder.commit_and_wait()?;

        recorder.begin_step()?;
        qmv(&mut recorder, &mat, &x_view, &y_view)?;
        recorder.commit_and_wait()?;
        let candidate = y_view.as_f32().to_vec();

        let expected = oracle_forward(&cpu_pack, case.base, case.group_size, &x_row)?;
        ensure!(
            expected.len() == candidate.len(),
            "{}: oráculo devolveu {} valores, GPU {}",
            case.base,
            expected.len(),
            candidate.len()
        );
        let row = compare(Tier::T0, "V1.qmv", case.label, &expected, &candidate);
        println!(
            "paridade: {} [{} {}bits g{} {}x{} -> {}] mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} max_abs={:.3e} pass={}",
            case.label,
            mat.kernel_name(),
            mat.bits,
            mat.group_size,
            mat.out,
            mat.input,
            if mat.is_fast() { "fast" } else { "slow" },
            row.mismatch_frac,
            row.max_ulp_bf16,
            row.rel_l2,
            row.max_abs,
            row.pass
        );
        ensure!(
            row.pass,
            "{}: paridade fora do T0 (mismatch_frac={:.3e}, ulp={})",
            case.label,
            row.mismatch_frac,
            row.max_ulp_bf16
        );
        let path = if mat.is_fast() { "fast" } else { "slow" };
        matrices.push(MatrixRun {
            label: case.label.to_string(),
            base: case.base.to_string(),
            bits: mat.bits,
            group_size: mat.group_size,
            out: mat.out,
            input: mat.input,
            path: path.to_string(),
            kernel: mat.kernel_name().to_string(),
            values_per_thread: k_qmv::values_per_thread(mat.bits, mat.is_fast()),
            bytes_per_dispatch: mat.bytes_per_dispatch(),
            oracle: if case.group_size == GROUP_SIZE {
                "mlx_emu::qk::forward (rows=1)".to_string()
            } else {
                "mtp::qk32::Mat::forward (rows=1)".to_string()
            },
            mismatch_frac: row.mismatch_frac,
            max_ulp_bf16: row.max_ulp_bf16,
            rel_l2: row.rel_l2,
            max_abs: row.max_abs,
            pass: row.pass,
        });
        parity_rows.push(row);
        arena.reset();
    }

    // ---------------------------------------------------------- lm_head: bench
    let lm = Qmat::open(&pack, "language_model.lm_head", GROUP_SIZE)?;
    ensure!(lm.is_fast(), "lm_head deveria usar o caminho rápido");
    let lm_x = dump_row(
        &dumps.join("P3/global_prefill_final_mixed.npy"),
        0,
        lm.input,
    )?;
    let mut lm_x_view = arena.alloc_f32(lm.input)?;
    lm_x_view.fill_f32(&lm_x);
    let lm_y_a = arena.alloc_f32(lm.out)?;
    let lm_y_b = arena.alloc_f32(lm.out)?;
    let lm_bytes = lm.bytes_per_dispatch() as u64;

    // determinismo: mesma entrada, buffers de saída distintos
    recorder.begin_step()?;
    qmv(&mut recorder, &lm, &lm_x_view, &lm_y_a)?;
    recorder.commit_and_wait()?;
    recorder.begin_step()?;
    qmv(&mut recorder, &lm, &lm_x_view, &lm_y_b)?;
    recorder.commit_and_wait()?;
    let lm_bit_identical = lm_y_a
        .as_f32()
        .iter()
        .zip(lm_y_b.as_f32())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "determinismo lm_head: {} valores, bit-idêntico={}",
        lm_y_a.elements(),
        lm_bit_identical
    );
    ensure!(
        lm_bit_identical,
        "duas execuções do lm_head não são bit-idênticas"
    );

    for _ in 0..WARMUP {
        recorder.begin_step()?;
        for _ in 0..LM_HEAD_DISPATCHES {
            qmv(&mut recorder, &lm, &lm_x_view, &lm_y_a)?;
        }
        recorder.commit_and_wait()?;
    }
    let mut lm_samples = Vec::with_capacity(SAMPLES);
    let mut lm_us_samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        recorder.begin_step()?;
        for _ in 0..LM_HEAD_DISPATCHES {
            qmv(&mut recorder, &lm, &lm_x_view, &lm_y_a)?;
        }
        recorder.commit_and_wait()?;
        let seconds = recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")?;
        lm_samples.push((lm_bytes * LM_HEAD_DISPATCHES as u64) as f64 / seconds / 1e9);
        lm_us_samples.push(seconds * 1e6 / LM_HEAD_DISPATCHES as f64);
    }
    let lm_gbps_p50 = median(&lm_samples);
    let lm_us_p50 = median(&lm_us_samples);
    println!(
        "lm_head q8/g64: {lm_bytes} B/dispatch, {LM_HEAD_DISPATCHES} dispatches/amostra x {SAMPLES} amostras -> {lm_gbps_p50:.1} GB/s p50 ({lm_us_p50:.1} µs/dispatch, mín. {:.1} GB/s)",
        lm_samples.iter().copied().fold(f64::INFINITY, f64::min)
    );

    // --------------------------------------- cadeia das q4 8192 x 2048 reais
    // As 31 matrizes reais com esse shape (30 `in_proj_qkv` do tronco em g64 +
    // `q_proj` da MTP em g32): ~290 MB de footprint, acima do cache — mede GB/s
    // de DRAM, não de L2.
    let chain: Vec<Qmat> = pack
        .tensor_names()
        .into_iter()
        .filter(|name| name.ends_with(".weight"))
        .filter_map(|name| {
            let tensor = pack.tensor(&name)?;
            if tensor.dtype != loader::DType::U32
                || tensor.shape.len() != 2
                || tensor.shape != vec![8192usize, 256]
            {
                return None;
            }
            let base = name.trim_end_matches(".weight").to_string();
            let group_size = if base.starts_with("mtp.") {
                MTP_GROUP_SIZE
            } else {
                GROUP_SIZE
            };
            Qmat::open(&pack, &base, group_size)
                .ok()
                .filter(|m| m.bits == 4 && m.input == 2048)
        })
        .collect();
    ensure!(
        chain.len() >= 30,
        "cadeia curta demais: {} matrizes 8192x2048 q4",
        chain.len()
    );
    let chain_bytes: u64 = chain
        .iter()
        .map(|mat| mat.bytes_per_dispatch() as u64)
        .sum();
    let chain_x = dump_row(&dumps.join("P3/global_prefill_embed_out.npy"), 0, 2048)?;
    let mut chain_x_view = arena.alloc_f32(2048)?;
    chain_x_view.fill_f32(&chain_x);
    let mut chain_y_a: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(8192))
        .collect::<Result<Vec<_>>>()?;
    let mut chain_y_b: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(8192))
        .collect::<Result<Vec<_>>>()?;
    let run_chain = |recorder: &mut Recorder<'_>, outs: &mut [BufView]| -> Result<f64> {
        recorder.begin_step()?;
        for (mat, y) in chain.iter().zip(outs.iter_mut()) {
            ensure!(
                y.elements() == mat.out,
                "saída da cadeia com {} elementos != {}",
                y.elements(),
                mat.out
            );
            qmv(recorder, mat, &chain_x_view, y)?;
        }
        recorder.commit_and_wait()?;
        recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")
    };
    for _ in 0..WARMUP {
        run_chain(&mut recorder, &mut chain_y_a)?;
    }
    let mut chain_samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        chain_samples.push(run_chain(&mut recorder, &mut chain_y_a)?);
    }
    let chain_ms_p50 = median(&chain_samples) * 1000.0;
    let chain_gbps_samples: Vec<f64> = chain_samples
        .iter()
        .map(|seconds| chain_bytes as f64 / seconds / 1e9)
        .collect();
    let chain_gbps_p50 = median(&chain_gbps_samples);
    let chain_gbps_min = chain_gbps_samples
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    println!(
        "cadeia q4 8192x2048: {} matrizes, {chain_bytes} B/cadeia, {chain_ms_p50:.3} ms/cadeia -> {chain_gbps_p50:.1} GB/s p50 ({chain_gbps_min:.1} mín.)",
        chain.len()
    );

    // determinismo da cadeia: A vs B em buffers distintos
    run_chain(&mut recorder, &mut chain_y_b)?;
    let mut chain_diff = 0usize;
    let mut chain_values = 0usize;
    for (a, b) in chain_y_a.iter().zip(chain_y_b.iter()) {
        chain_values += a.elements();
        chain_diff += a
            .as_f32()
            .iter()
            .zip(b.as_f32())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    }
    let chain_bit_identical = chain_diff == 0;
    println!(
        "determinismo cadeia: {chain_values} valores, {chain_diff} diferenças (bit-idêntico={chain_bit_identical})"
    );
    ensure!(
        chain_bit_identical,
        "duas execuções da cadeia não são bit-idênticas"
    );

    // info: um único tensor repetido (cache quente) — limite superior, não é a
    // métrica do gate
    let single = &chain[0];
    let single_bytes = single.bytes_per_dispatch() as u64;
    recorder.begin_step()?;
    for _ in 0..LM_HEAD_DISPATCHES {
        qmv(&mut recorder, single, &chain_x_view, &chain_y_a[0])?;
    }
    recorder.commit_and_wait()?;
    let single_gbps = (single_bytes * LM_HEAD_DISPATCHES as u64) as f64
        / recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")?
        / 1e9;

    let lm_pass = lm_gbps_p50 >= LM_HEAD_TARGET_GBPS;
    let chain_pass = chain_gbps_p50 >= WIDE_MATRIX_TARGET_GBPS;
    let matrices_pass = matrices.iter().all(|matrix| matrix.pass);
    let determinism = DeterminismInfo {
        lm_head_bit_identical: lm_bit_identical,
        chain_bit_identical,
        lm_head_values: lm_y_a.elements(),
        chain_values,
    };
    let pass = matrices_pass && lm_pass && chain_pass && lm_bit_identical && chain_bit_identical;
    println!(
        "processo {repetition}: {} em {:.1}s (lm_head {lm_gbps_p50:.1} GB/s, cadeia {chain_gbps_p50:.1} GB/s)",
        if pass { "PASS" } else { "FAIL" },
        started.elapsed().as_secs_f64()
    );
    Ok(RunMeasurement {
        repetition,
        pass,
        matrices,
        lm_head: LmHeadBench {
            bytes_per_dispatch: lm_bytes,
            dispatches_per_sample: LM_HEAD_DISPATCHES,
            samples: SAMPLES,
            gbps_p50: lm_gbps_p50,
            gbps_min: lm_samples.iter().copied().fold(f64::INFINITY, f64::min),
            us_per_dispatch_p50: lm_us_p50,
            target_gbps: LM_HEAD_TARGET_GBPS,
            pass: lm_pass,
        },
        chain: ChainBench {
            matrices: chain.len(),
            bytes_per_chain: chain_bytes,
            chain_ms_p50,
            gbps_p50: chain_gbps_p50,
            gbps_min: chain_gbps_min,
            single_tensor_gbps: single_gbps,
            single_tensor_note:
                "mesmo tensor repetido 8x por amostra (cache quente): limite superior informativo, não é a métrica do gate"
                    .to_string(),
            target_gbps: WIDE_MATRIX_TARGET_GBPS,
            pass: chain_pass,
        },
        determinism,
        parity_rows,
    })
}

/// Processo filho: mede e devolve o resultado ao pai por JSON em /tmp.
fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V1_REPETITION")
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os("LLMH_V1_CHILD_ARTIFACT")
            .context("caminho do artefato do filho ausente")?,
    );
    let measurement = main_test(repetition)?;
    harness::write_json(&output, &measurement)?;
    println!("filho {repetition}: {}", output.display());
    Ok(())
}

/// Processo pai: N = 3 filhos, mediana do protocolo, e só então os artefatos.
fn run_parent() -> Result<()> {
    let executable = std::env::current_exe().context("localizar o executável do teste")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let run_path = temporary.join(format!("llmh-v1-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v1_qmv_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V1_CHILD", "1")
            .env("LLMH_V1_REPETITION", repetition.to_string())
            .env("LLMH_V1_CHILD_ARTIFACT", &run_path)
            .output()
            .with_context(|| format!("spawn V1 repetição {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V1 repetição {repetition} falhou com {}",
            output.status
        );
        let bytes = std::fs::read(&run_path)
            .with_context(|| format!("ler medição {}", run_path.display()))?;
        let measurement: RunMeasurement = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsear medição {}", run_path.display()))?;
        std::fs::remove_file(&run_path)
            .with_context(|| format!("remover medição temporária {}", run_path.display()))?;
        ensure!(measurement.repetition == repetition);
        ensure!(measurement.pass, "medição {repetition} reportou falha");
        runs.push(measurement);
    }

    let pick = |select: &dyn Fn(&RunMeasurement) -> f64| -> f64 {
        median(&runs.iter().map(select).collect::<Vec<f64>>())
    };
    let lm_gbps = pick(&|run| run.lm_head.gbps_p50);
    let chain_gbps = pick(&|run| run.chain.gbps_p50);
    let chain_ms = pick(&|run| run.chain.chain_ms_p50);
    let lm_us = pick(&|run| run.lm_head.us_per_dispatch_p50);
    let lm_bytes = runs[0].lm_head.bytes_per_dispatch;
    let chain_bytes = runs[0].chain.bytes_per_chain;
    let chain_matrices = runs[0].chain.matrices;
    let matrices = runs[0].matrices.clone();
    let matrix_count = matrices.len();
    let determinism = DeterminismInfo {
        lm_head_bit_identical: runs.iter().all(|run| run.determinism.lm_head_bit_identical),
        chain_bit_identical: runs.iter().all(|run| run.determinism.chain_bit_identical),
        lm_head_values: runs[0].determinism.lm_head_values,
        chain_values: runs[0].determinism.chain_values,
    };
    let parity_rows = runs[0].parity_rows.clone();
    let matrices_pass = matrices.iter().all(|matrix| matrix.pass);
    let lm_pass = lm_gbps >= LM_HEAD_TARGET_GBPS;
    let chain_pass = chain_gbps >= WIDE_MATRIX_TARGET_GBPS;
    let pass = matrices_pass
        && lm_pass
        && chain_pass
        && determinism.lm_head_bit_identical
        && determinism.chain_bit_identical;

    println!(
        "=== V1 gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         lm_head q8/g64     : {lm_gbps:.1} GB/s p50 ({lm_us:.1} µs/dispatch, {lm_bytes} B/dispatch, alvo {LM_HEAD_TARGET_GBPS} GB/s)\n\
         cadeia q4 8192x2048: {chain_gbps:.1} GB/s p50 ({chain_ms:.3} ms/cadeia, {chain_matrices} matrizes, {chain_bytes} B/cadeia, alvo {WIDE_MATRIX_TARGET_GBPS} GB/s)\n\
         paridade T0        : {matrix_count} matrizes reais, todas bit a bit iguais ao oráculo CPU = {matrices_pass}\n\
         determinismo       : lm_head={} cadeia={}",
        determinism.lm_head_bit_identical, determinism.chain_bit_identical
    );
    for matrix in &matrices {
        println!(
            "  {:<44} {:>2}bits g{:<3} {:>7}x{:<5} {:<4} mismatch_frac={:.3e} ulp={} rel_l2={:.3e}",
            matrix.label,
            matrix.bits,
            matrix.group_size,
            matrix.out,
            matrix.input,
            matrix.path,
            matrix.mismatch_frac,
            matrix.max_ulp_bf16,
            matrix.rel_l2
        );
    }
    ensure!(matrices_pass, "paridade fora do T0 em alguma matriz");
    ensure!(
        lm_gbps >= LM_HEAD_TARGET_GBPS,
        "lm_head {lm_gbps:.1} GB/s abaixo do alvo {LM_HEAD_TARGET_GBPS} GB/s"
    );
    ensure!(
        chain_gbps >= WIDE_MATRIX_TARGET_GBPS,
        "cadeia 8192x2048 {chain_gbps:.1} GB/s abaixo do alvo {WIDE_MATRIX_TARGET_GBPS} GB/s"
    );
    ensure!(
        determinism.lm_head_bit_identical && determinism.chain_bit_identical,
        "determinismo violado em algum processo"
    );

    let bench = BenchArtifact {
        test: "v1_qmv".to_string(),
        pack: repo_relative(&pack_path()?),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            samples_per_process: SAMPLES,
            dispatches_per_lm_head_sample: LM_HEAD_DISPATCHES,
            median_of: vec![
                "lm_head.gbps_p50".to_string(),
                "chain.gbps_p50".to_string(),
                "chain.chain_ms_p50".to_string(),
                "lm_head.us_per_dispatch_p50".to_string(),
            ],
        },
        matrices,
        lm_head: LmHeadBench {
            bytes_per_dispatch: lm_bytes,
            dispatches_per_sample: LM_HEAD_DISPATCHES,
            samples: SAMPLES,
            gbps_p50: lm_gbps,
            gbps_min: pick(&|run| run.lm_head.gbps_min),
            us_per_dispatch_p50: lm_us,
            target_gbps: LM_HEAD_TARGET_GBPS,
            pass: lm_pass,
        },
        chain: ChainBench {
            matrices: chain_matrices,
            bytes_per_chain: chain_bytes,
            chain_ms_p50: chain_ms,
            gbps_p50: chain_gbps,
            gbps_min: pick(&|run| run.chain.gbps_min),
            single_tensor_gbps: pick(&|run| run.chain.single_tensor_gbps),
            single_tensor_note:
                "mesmo tensor repetido 8x por amostra (cache quente): limite superior informativo, não é a métrica do gate"
                    .to_string(),
            target_gbps: WIDE_MATRIX_TARGET_GBPS,
            pass: chain_pass,
        },
        determinism,
        metrics: Metrics {
            qmv_q8_lm_head_gbps: lm_gbps,
            qmv_q4_8192x2048_gbps: chain_gbps,
        },
        runs,
    };
    harness::write_json(artifact("bench_V1.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V1.json"),
        &CompareArtifact {
            test: "v1_qmv".to_string(),
            pass: harness::all_pass(&parity_rows),
            rows: parity_rows,
        },
    )?;
    let bench_rel = repo_relative(&artifact("bench_V1.json"));
    harness::write_json(
        artifact("ratchet_pending/V1.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V1.qmv_q8_lm_head_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V1.qmv_q8_lm_head_gbps".to_string()],
                    direction: "max".to_string(),
                    best: lm_gbps,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V1.qmv_q4_8192x2048_gbps".to_string(),
                    file: bench_rel,
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V1.qmv_q4_8192x2048_gbps".to_string(),
                    ],
                    direction: "max".to_string(),
                    best: chain_gbps,
                    eps: 0.0,
                },
            ],
        },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V1.json").display(),
        artifact("bench_V1.json").display(),
        artifact("ratchet_pending/V1.json").display()
    );
    println!(
        "V1 gate: PASS (lm_head {lm_gbps:.1} GB/s p50, cadeia 8192x2048 {chain_gbps:.1} GB/s p50, T0 em {matrix_count} matrizes)"
    );
    Ok(())
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v1_qmv_gate() {
    if std::env::var_os("LLMH_V1_CHILD").is_some() {
        if let Err(error) = run_child() {
            panic!("V1 gate FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
        panic!("V1 gate FAIL: {error:#}");
    }
}

// ------------------------------------------------------------ testes sintéticos
// Matrizes pequenas escritas em disco (safetensors) para que o MESMO oráculo
// CPU (`loader::Pack` + `mlx_emu::qk`/`mtp::qk32`) seja usado nos dois caminhos
// do despacho, sem pack real e sem GPU de produção.

struct SyntheticSpec {
    base: &'static str,
    n: usize,
    k: usize,
    gs: usize,
    bits: u8,
    fast: bool,
}

const SYNTHETIC_CASES: &[SyntheticSpec] = &[
    // caminho rápido: N % 8 == 0 e K % block == 0
    SyntheticSpec {
        base: "synthetic_q4_fast",
        n: 64,
        k: 512,
        gs: 64,
        bits: 4,
        fast: true,
    },
    SyntheticSpec {
        base: "synthetic_q8_fast",
        n: 64,
        k: 256,
        gs: 32,
        bits: 8,
        fast: true,
    },
    // caminho lento: K não múltiplo do bloco (8 blocos inteiros + parcial de 64)
    SyntheticSpec {
        base: "synthetic_q4_slow",
        n: 5,
        k: 2112,
        gs: 64,
        bits: 4,
        fast: false,
    },
    // caminho lento, N = 8 (segunda ramificação de qmv_impl)
    SyntheticSpec {
        base: "synthetic_q4_slow_n8",
        n: 8,
        k: 96,
        gs: 32,
        bits: 4,
        fast: false,
    },
    // caminho lento, N = 1 (primeira ramificação: linhas protegidas) — o mesmo
    // formato do shared_expert_gate real
    SyntheticSpec {
        base: "synthetic_q8_slow_n1",
        n: 1,
        k: 96,
        gs: 32,
        bits: 8,
        fast: false,
    },
];

/// LCG determinístico (mesmo do teste sintético da V0b).
struct Lcg(u32);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    /// Valor em [-1, 1).
    fn signed_unit(&mut self) -> f32 {
        (self.next_u32() as i32 as f32) / 2147483648.0
    }
}

/// Escreve `dir/model.safetensors` com `base.{weight,scales,biases}` e devolve
/// o vetor de ativação determinístico usado pelos dois lados.
fn write_synthetic_pack(dir: &Path, spec: &SyntheticSpec) -> Result<Vec<f32>> {
    let kpacked = spec.k * spec.bits as usize / 32;
    let groups = spec.k / spec.gs;
    let mut weight = vec![0u32; spec.n * kpacked];
    let mut scales = vec![0u16; spec.n * groups];
    let mut biases = vec![0u16; spec.n * groups];
    let mut rng = Lcg(0x1234_5678);
    for word in weight.iter_mut() {
        *word = rng.next_u32();
    }
    for index in 0..spec.n * groups {
        let scale = 0.004 + (rng.next_u32() >> 16) as f32 / 65536.0 / 20.0;
        let bias = -0.01 + (rng.next_u32() & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = gpu::harness::bf16_bits(scale);
        biases[index] = gpu::harness::bf16_bits(bias);
    }
    // ativação com magnitudes espalhadas por ~19 ordens de grandeza: é o que
    // faz a soma de 4 em bf16 (4 bits) divergir de uma soma em f32 — o
    // discriminador do T0. Também inclui alguns valores exatamente grandes.
    let mut x = vec![0f32; spec.k];
    let mut rng = Lcg(0xdead_beef);
    for (index, value) in x.iter_mut().enumerate() {
        let exponent = -11 + (rng.next_u32() % 19) as i32; // 2^-11 .. 2^7
        *value = rng.signed_unit() * 2f32.powi(exponent);
        if index % 97 == 0 {
            *value = rng.signed_unit() * 256.0;
        }
    }

    // header safetensors: os três tensores, um após o outro
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let biases_bytes: Vec<u8> = biases.iter().flat_map(|b| b.to_le_bytes()).collect();
    let entries: Vec<(String, DType, Vec<usize>, Vec<u8>)> = vec![
        (
            format!("{}.weight", spec.base),
            DType::U32,
            vec![spec.n, kpacked],
            weight_bytes,
        ),
        (
            format!("{}.scales", spec.base),
            DType::BF16,
            vec![spec.n, groups],
            scales_bytes,
        ),
        (
            format!("{}.biases", spec.base),
            DType::BF16,
            vec![spec.n, groups],
            biases_bytes,
        ),
    ];
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (name, dtype, shape, bytes) in &entries {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, cursor + bytes.len()],
            }),
        );
        cursor += bytes.len();
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    std::fs::create_dir_all(dir)?;
    let mut file = File::create(dir.join("model.safetensors"))?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for (_, _, _, bytes) in &entries {
        file.write_all(bytes)?;
    }
    Ok(x)
}

/// Bytes crus de um tensor do pack sintético (para copiar à arena).
fn synthetic_tensor_bytes(pack: &Pack, name: &str) -> Result<Vec<u8>> {
    let (file, _meta) = pack
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("tensor {name} ausente do pack sintético"))?;
    Ok(file.view_bytes(name)?.to_vec())
}

/// Um caso sintético ponta a ponta: GPU (`k_qmv::qmv`) × oráculo CPU, T0.
fn run_synthetic_case(spec: &SyntheticSpec) -> Result<()> {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return Ok(());
        }
    };
    let dir = std::env::temp_dir().join(format!("llmh-v1-{}-{}", spec.base, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let x = write_synthetic_pack(&dir, spec)?;
    let result = (|| -> Result<()> {
        // oráculo CPU sobre o mesmo arquivo
        let cpu_pack = Pack::open(&dir)?;
        let expected = oracle_forward(&cpu_pack, spec.base, spec.gs, &x)?;
        ensure!(
            expected.len() == spec.n,
            "oráculo devolveu {} valores, esperado {}",
            expected.len(),
            spec.n
        );

        // GPU: mesmos bytes em buffers da arena
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let pipelines = pipeline_cache(&ctx)?;
        let kpacked = spec.k * spec.bits as usize / 32;
        let groups = spec.k / spec.gs;
        let weight_bytes = synthetic_tensor_bytes(&cpu_pack, &format!("{}.weight", spec.base))?;
        let scales_bytes = synthetic_tensor_bytes(&cpu_pack, &format!("{}.scales", spec.base))?;
        let biases_bytes = synthetic_tensor_bytes(&cpu_pack, &format!("{}.biases", spec.base))?;
        ensure!(
            weight_bytes.len() == spec.n * kpacked * 4
                && scales_bytes.len() == spec.n * groups * 2
                && biases_bytes.len() == spec.n * groups * 2,
            "tensores sintéticos com tamanhos inesperados"
        );
        let mut x_view = arena.alloc_f32(spec.k)?;
        x_view.fill_f32(&x);
        // views de bytes: a arena arredonda a alocação para 256 B, por isso a
        // cópia é sempre do prefixo exato dos bytes do tensor
        let mut weight_view = arena.alloc_f32(weight_bytes.len().div_ceil(4))?;
        let mut scales_view = arena.alloc_f32(scales_bytes.len().div_ceil(4))?;
        let mut biases_view = arena.alloc_f32(biases_bytes.len().div_ceil(4))?;
        weight_view.as_bytes_mut()[..weight_bytes.len()].copy_from_slice(&weight_bytes);
        scales_view.as_bytes_mut()[..scales_bytes.len()].copy_from_slice(&scales_bytes);
        biases_view.as_bytes_mut()[..biases_bytes.len()].copy_from_slice(&biases_bytes);
        let y_view = arena.alloc_f32(spec.n)?;
        let detached = |name: String, view: &BufView, shape: Vec<usize>, dtype: DType| {
            gpu::pack::GpuTensor::detached(
                name,
                "synthetic",
                view.buffer().retain(),
                view.offset(),
                shape,
                dtype,
            )
        };
        let weight_tensor = detached(
            format!("{}.weight", spec.base),
            &weight_view,
            vec![spec.n, kpacked],
            DType::U32,
        );
        let scales_tensor = detached(
            format!("{}.scales", spec.base),
            &scales_view,
            vec![spec.n, groups],
            DType::BF16,
        );
        let biases_tensor = detached(
            format!("{}.biases", spec.base),
            &biases_view,
            vec![spec.n, groups],
            DType::BF16,
        );
        let mat = Qmat::from_tensors(weight_tensor, scales_tensor, biases_tensor, spec.gs)?;
        ensure!(
            mat.is_fast() == spec.fast,
            "{} deveria usar o caminho {} (usou {})",
            spec.base,
            if spec.fast { "fast" } else { "slow" },
            mat.kernel_name()
        );

        let mut recorder = Recorder::new(&ctx, &pipelines);
        recorder.begin_step()?;
        qmv(&mut recorder, &mat, &x_view, &y_view)?;
        recorder.commit_and_wait()?;
        let row = compare(
            Tier::T0,
            "V1.qmv_synthetic",
            spec.base,
            &expected,
            y_view.as_f32(),
        );
        println!(
            "synthetic {}: {}x{} {}bits g{} via {} -> mismatch_frac={:.3e} ulp={} rel_l2={:.3e} pass={}",
            spec.base,
            spec.n,
            spec.k,
            spec.bits,
            spec.gs,
            mat.kernel_name(),
            row.mismatch_frac,
            row.max_ulp_bf16,
            row.rel_l2,
            row.pass
        );
        ensure!(row.pass, "{}: GPU != oráculo no T0 ({row:?})", spec.base);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn synthetic_qmv_matches_the_cpu_oracle_in_both_paths() {
    for spec in SYNTHETIC_CASES {
        run_synthetic_case(spec).expect("caso sintético da V1");
    }
}
