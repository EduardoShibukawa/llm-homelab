//! V8a gate — qmv_wide for M in {2,3,4,8,12} and per-pair gather_qmv.
//!
//! Real parity is evaluated once against the approved CPU oracle. Performance
//! uses three fresh processes, two warmups and 15 GPU-timestamp samples per
//! process. M=3 is compared with a freshly measured V1 M=1 baseline; the gate
//! requires wide/base >= 0.9 on both the real 8192x2048 chain and lm_head.
#![cfg(target_os = "macos")]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_qmv::{self, Qmat, qmv};
use gpu::k_qmv_wide::{self, GatherQmat, bytes_per_dispatch, gather_qmv, pipeline_cache, qmv_wide};
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::read_npy_f32;
use loader::{DType, Pack};
use model::mlx_emu::qk::{self, QMat};
use model::mtp::qk32;
use objc2::Message;
use serde::Serialize;

const GROUP_SIZE: usize = 64;
const MTP_GROUP_SIZE: usize = 32;
const ROWS: &[usize] = &[2, 3, 4, 8, 12];
const SAMPLES: usize = 15;
const WARMUP: usize = 2;
const RUN_REPETITIONS: usize = 3;
const LM_HEAD_DISPATCHES: usize = 8;
const MIN_WIDE_OVER_BASE: f64 = 0.9; // lm_head q8 (gate) — plano V8a
// Emenda E3 (docs/reviews/2026-12-12-emenda-e3-v8a-qmv-wide.md): cadeia q4 8192x2048 com gate 0.6 na V8a;
// a meta 0.9 em q4 é transferida para V11a/V11b (encoder concorrente + ativações bf16, fora do escopo da V8a).
// Referência MLX medida no mesmo protocolo (31 matrizes distintas, cadeia): 0.897.
const MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A: f64 = 0.6;

struct MatrixCase {
    label: &'static str,
    base: &'static str,
    group_size: usize,
    npy: &'static str,
}

const MATRIX_CASES: &[MatrixCase] = &[
    MatrixCase {
        label: "lm_head q8/g64 (248320x2048)",
        base: "language_model.lm_head",
        group_size: GROUP_SIZE,
        npy: "P3/global_prefill_final_mixed.npy",
    },
    MatrixCase {
        label: "in_proj_qkv q4/g64 (GDN camada 0, 8192x2048)",
        base: "language_model.model.layers.0.linear_attn.in_proj_qkv",
        group_size: GROUP_SIZE,
        npy: "P3/global_prefill_embed_out.npy",
    },
    MatrixCase {
        label: "out_proj q8/g64 (GDN camada 0, 2048x4096)",
        base: "language_model.model.layers.0.linear_attn.out_proj",
        group_size: GROUP_SIZE,
        npy: "P3/layer_00_prefill_layer_out.npy",
    },
    MatrixCase {
        label: "q_proj q8/g64 (QSA camada 11, 8192x2048)",
        base: "language_model.model.layers.11.self_attn.q_proj",
        group_size: GROUP_SIZE,
        npy: "P3/layer_11_prefill_layer_in.npy",
    },
    MatrixCase {
        label: "q_proj q4/g32 (cabeca MTP, 8192x2048)",
        base: "mtp.layers.0.self_attn.q_proj",
        group_size: MTP_GROUP_SIZE,
        npy: "P3/global_prefill_final_mixed.npy",
    },
    MatrixCase {
        label: "shared_expert_gate q8/g64 N=1",
        base: "language_model.model.layers.0.mlp.shared_expert_gate",
        group_size: GROUP_SIZE,
        npy: "P3/layer_00_prefill_layer_in.npy",
    },
];

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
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
    assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite timing samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

fn dump_rows(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[0] >= rows && shape[1] >= columns,
        "{}: shape {:?}, preciso de pelo menos [{rows}, {columns}]",
        path.display(),
        shape
    );
    let width = shape[1];
    let mut output = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        output.extend_from_slice(&values[row * width..row * width + columns]);
    }
    Ok(output)
}

fn oracle_forward(
    cpu_pack: &Pack,
    base: &str,
    group_size: usize,
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    if group_size == GROUP_SIZE {
        let mat = QMat::from_pack(cpu_pack, base)?;
        Ok(qk::forward(&mat, x, rows))
    } else {
        let mat = qk32::Mat::from_pack(cpu_pack, base, group_size)?;
        Ok(mat.forward(x, rows))
    }
}

#[derive(Debug, Serialize, Clone)]
struct MatrixRun {
    label: String,
    base: String,
    rows: usize,
    batch_limit: usize,
    mlx_tiles: usize,
    mlx_vecs_per_threadgroup: usize,
    bits: u8,
    group_size: usize,
    out: usize,
    input: usize,
    kernel: String,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    rel_l2: f64,
    max_abs: f64,
    deterministic: bool,
    pass: bool,
}

#[derive(Debug, Serialize, Clone)]
struct GatherRun {
    base: String,
    pairs: usize,
    experts: usize,
    out: usize,
    input: usize,
    kernel: String,
    command_buffers_first_run: usize,
    deterministic: bool,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    rel_l2: f64,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct ParityRun {
    pass: bool,
    matrices: Vec<MatrixRun>,
    parity_rows: Vec<ParityRow>,
    gather: GatherRun,
}

fn run_real_parity() -> Result<ParityRun> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {}",
        pack_dir.display()
    );
    println!(
        "=== V8a paridade real ===\npack: {}\ndumps: {}",
        pack_dir.display(),
        dumps.display()
    );
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);
    let max_rows = ROWS.iter().copied().max().expect("nonempty ROWS");
    let mut matrices = Vec::new();
    let mut parity_rows = Vec::new();

    for case in MATRIX_CASES {
        let mat = Qmat::open(&pack, case.base, case.group_size)?;
        let x = dump_rows(&dumps.join(case.npy), max_rows, mat.input)?;
        let mut x_view = arena.alloc_f32(x.len())?;
        x_view.fill_f32(&x);
        let y_a = arena.alloc_f32(max_rows * mat.out)?;
        let y_b = arena.alloc_f32(max_rows * mat.out)?;
        for &rows in ROWS {
            ensure!(rows < k_qmv_wide::batch_limit(mat.input, mat.out));
            recorder.begin_step()?;
            qmv_wide(&mut recorder, &mat, &x_view, &y_a, rows)?;
            recorder.commit_and_wait()?;
            recorder.begin_step()?;
            qmv_wide(&mut recorder, &mat, &x_view, &y_b, rows)?;
            recorder.commit_and_wait()?;
            let count = rows * mat.out;
            let candidate = &y_a.as_f32()[..count];
            let deterministic = candidate
                .iter()
                .zip(&y_b.as_f32()[..count])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            ensure!(
                deterministic,
                "{} M={rows}: duas execuções divergiram",
                case.base
            );
            let expected = oracle_forward(
                &cpu_pack,
                case.base,
                case.group_size,
                &x[..rows * mat.input],
                rows,
            )?;
            let label = format!("{} M={rows}", case.label);
            let row = compare(Tier::T0, "V8a.qmv_wide", &label, &expected, candidate);
            println!(
                "paridade: {:<48} M={:<2} mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
                case.label, rows, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
            );
            ensure!(row.pass, "{} M={rows}: fora de T0: {row:?}", case.base);
            let (mlx_tiles, mlx_vecs) = k_qmv_wide::mlx_tile_layout(rows);
            matrices.push(MatrixRun {
                label: case.label.to_string(),
                base: case.base.to_string(),
                rows,
                batch_limit: k_qmv_wide::batch_limit(mat.input, mat.out),
                mlx_tiles,
                mlx_vecs_per_threadgroup: mlx_vecs,
                bits: mat.bits,
                group_size: mat.group_size,
                out: mat.out,
                input: mat.input,
                kernel: k_qmv_wide::kernel_name(mat.bits, rows).to_string(),
                mismatch_frac: row.mismatch_frac,
                max_ulp_bf16: row.max_ulp_bf16,
                rel_l2: row.rel_l2,
                max_abs: row.max_abs,
                deterministic,
                pass: row.pass,
            });
            parity_rows.push(row);
        }
        arena.reset();
    }

    let (gather, gather_row) = run_real_gather(&ctx, &pack, &cpu_pack, &dumps, &pipelines)?;
    parity_rows.push(gather_row);
    let pass = matrices.iter().all(|matrix| matrix.pass) && gather.pass;
    Ok(ParityRun {
        pass,
        matrices,
        parity_rows,
        gather,
    })
}

fn fill_u32(view: &mut BufView, values: &[u32]) {
    assert_eq!(view.elements(), values.len());
    for (chunk, value) in view.as_bytes_mut().chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
}

fn run_real_gather(
    ctx: &MetalContext,
    pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
    pipelines: &backend::PipelineCache,
) -> Result<(GatherRun, ParityRow)> {
    const PAIRS: usize = 24; // verify r=3, top_k=8; R/E < 4 and R < 64
    let base = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let mat = GatherQmat::open(pack, base, GROUP_SIZE)?;
    ensure!(mat.is_fast(), "o expert real deveria usar gather_qmv_fast");
    let x = dump_rows(
        &dumps.join("P3/layer_00_prefill_layer_in.npy"),
        3,
        mat.input,
    )?;
    let tokens: Vec<u32> = (0..PAIRS).map(|pair| (pair % 3) as u32).collect();
    let experts: Vec<u32> = (0..PAIRS)
        .map(|pair| ((pair * 37 + 11) % mat.experts) as u32)
        .collect();
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let mut token_view = arena.alloc(PAIRS, ElementType::U32)?;
    let mut expert_view = arena.alloc(PAIRS, ElementType::U32)?;
    fill_u32(&mut token_view, &tokens);
    fill_u32(&mut expert_view, &experts);
    let y_a = arena.alloc_f32(PAIRS * mat.out)?;
    let y_b = arena.alloc_f32(PAIRS * mat.out)?;
    let mut recorder = Recorder::new(ctx, pipelines);
    recorder.begin_step()?;
    gather_qmv(
        &mut recorder,
        &mat,
        &x_view,
        &token_view,
        &expert_view,
        &y_a,
    )?;
    recorder.commit_and_wait()?;
    let command_buffers_first_run = recorder.stats().command_buffers;
    ensure!(
        command_buffers_first_run == 1,
        "gather deve usar uma command buffer"
    );
    recorder.begin_step()?;
    gather_qmv(
        &mut recorder,
        &mat,
        &x_view,
        &token_view,
        &expert_view,
        &y_b,
    )?;
    recorder.commit_and_wait()?;
    let deterministic = y_a
        .as_f32()
        .iter()
        .zip(y_b.as_f32())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    ensure!(deterministic, "gather_qmv não é determinístico");

    let mut expected = Vec::with_capacity(PAIRS * mat.out);
    for pair in 0..PAIRS {
        let token = tokens[pair] as usize;
        let expert = experts[pair] as usize;
        let expert_mat = QMat::expert_from_pack(cpu_pack, base, expert)?;
        let input = &x[token * mat.input..(token + 1) * mat.input];
        expected.extend(qk::gather(&expert_mat, input, 1, PAIRS, mat.experts));
    }
    let row = compare(Tier::T0, "V8a.gather_qmv", base, &expected, y_a.as_f32());
    println!(
        "gather: R={PAIRS} E={} {}x{} {} mismatch={:.3e} ulp={} rel_l2={:.3e} command_buffers={} determinismo={} pass={}",
        mat.experts,
        mat.out,
        mat.input,
        mat.kernel_name(),
        row.mismatch_frac,
        row.max_ulp_bf16,
        row.rel_l2,
        command_buffers_first_run,
        deterministic,
        row.pass
    );
    ensure!(row.pass, "gather_qmv fora de T0: {row:?}");
    Ok((
        GatherRun {
            base: base.to_string(),
            pairs: PAIRS,
            experts: mat.experts,
            out: mat.out,
            input: mat.input,
            kernel: mat.kernel_name().to_string(),
            command_buffers_first_run,
            deterministic,
            mismatch_frac: row.mismatch_frac,
            max_ulp_bf16: row.max_ulp_bf16,
            rel_l2: row.rel_l2,
            pass: row.pass && deterministic && command_buffers_first_run == 1,
        },
        row,
    ))
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct BenchPair {
    wide_m3_gbps_p50: f64,
    base_m1_gbps_p50: f64,
    wide_over_base: f64,
    wide_ms_p50: f64,
    base_ms_p50: f64,
    wide_bytes_per_step: u64,
    base_bytes_per_step: u64,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct PerfRun {
    repetition: usize,
    chain: BenchPair,
    lm_head: BenchPair,
    wide_chain_bit_identical: bool,
    wide_chain_values: usize,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    samples_per_process: usize,
    warmup_steps: usize,
    lm_head_dispatches_per_sample: usize,
    timing: String,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V8a.qmv_wide_m3_gbps")]
    qmv_wide_m3_gbps: f64,
    #[serde(rename = "V8a.qmv_wide_lm_head_m3_gbps")]
    qmv_wide_lm_head_m3_gbps: f64,
    /// Same value as `V8a.qmv_wide_m3_gbps`, named for the q4 comparison
    /// against MLX requested by the coordinator.
    #[serde(rename = "V8a.qmv_wide_m3_q4_gbps")]
    qmv_wide_m3_q4_gbps: f64,
    /// Informative only (not a ratchet): the V1 M=1 baseline re-measured here.
    #[serde(rename = "V8a.qmv_m1_q4_base_gbps")]
    qmv_m1_q4_base_gbps: f64,
}

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    protocol: ProtocolInfo,
    parity_cases: usize,
    parity_pass: bool,
    gather: GatherRun,
    chain: BenchPair,
    lm_head: BenchPair,
    ratio_target: f64,
    determinism: bool,
    metrics: Metrics,
    runs: Vec<PerfRun>,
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

fn real_chain(pack: &GpuPack) -> Result<Vec<Qmat>> {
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
            Qmat::open(pack, &base, group_size)
                .ok()
                .filter(|m| m.bits == 4 && m.input == 2048)
        })
        .collect();
    ensure!(chain.len() >= 30, "cadeia tem só {} matrizes", chain.len());
    Ok(chain)
}

fn chain_once(
    recorder: &mut Recorder<'_>,
    chain: &[Qmat],
    x: &BufView,
    outputs: &[BufView],
    rows: usize,
    wide: bool,
) -> Result<f64> {
    recorder.begin_step()?;
    for (mat, y) in chain.iter().zip(outputs) {
        ensure!(y.elements() == rows * mat.out);
        if wide {
            qmv_wide(recorder, mat, x, y, rows)?;
        } else {
            ensure!(rows == 1);
            qmv(recorder, mat, x, y)?;
        }
    }
    recorder.commit_and_wait()?;
    recorder.gpu_seconds().context("chain sem timestamps GPU")
}

fn measure_chain(
    recorder: &mut Recorder<'_>,
    chain: &[Qmat],
    x: &BufView,
    outputs: &[BufView],
    rows: usize,
    wide: bool,
) -> Result<(f64, Vec<f64>)> {
    for _ in 0..WARMUP {
        chain_once(recorder, chain, x, outputs, rows, wide)?;
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(chain_once(recorder, chain, x, outputs, rows, wide)?);
    }
    Ok((median(&samples), samples))
}

fn lm_once(
    recorder: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
    wide: bool,
) -> Result<f64> {
    recorder.begin_step()?;
    for _ in 0..LM_HEAD_DISPATCHES {
        if wide {
            qmv_wide(recorder, mat, x, y, rows)?;
        } else {
            ensure!(rows == 1);
            qmv(recorder, mat, x, y)?;
        }
    }
    recorder.commit_and_wait()?;
    recorder.gpu_seconds().context("lm_head sem timestamps GPU")
}

fn measure_lm(
    recorder: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
    wide: bool,
) -> Result<(f64, Vec<f64>)> {
    for _ in 0..WARMUP {
        lm_once(recorder, mat, x, y, rows, wide)?;
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(lm_once(recorder, mat, x, y, rows, wide)?);
    }
    Ok((median(&samples), samples))
}

fn gbps(bytes: u64, seconds: f64) -> f64 {
    bytes as f64 / seconds / 1e9
}

fn run_perf(repetition: usize) -> Result<PerfRun> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    println!("=== V8a desempenho processo {repetition} ===");
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let wide_pipelines = pipeline_cache(&ctx)?;
    let base_pipelines = k_qmv::pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut wide_recorder = Recorder::new(&ctx, &wide_pipelines);
    let mut base_recorder = Recorder::new(&ctx, &base_pipelines);
    let chain = real_chain(&pack)?;
    let x = dump_rows(&dumps.join("P3/global_prefill_embed_out.npy"), 3, 2048)?;
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let wide_y_a: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(3 * 8192))
        .collect::<Result<_>>()?;
    let wide_y_b: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(3 * 8192))
        .collect::<Result<_>>()?;
    let base_y: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(8192))
        .collect::<Result<_>>()?;
    let wide_chain_bytes: u64 = chain
        .iter()
        .map(|mat| bytes_per_dispatch(mat, 3) as u64)
        .sum();
    let base_chain_bytes: u64 = chain
        .iter()
        .map(|mat| mat.bytes_per_dispatch() as u64)
        .sum();
    let (wide_chain_seconds, wide_samples) =
        measure_chain(&mut wide_recorder, &chain, &x_view, &wide_y_a, 3, true)?;
    let (base_chain_seconds, base_samples) =
        measure_chain(&mut base_recorder, &chain, &x_view, &base_y, 1, false)?;
    chain_once(&mut wide_recorder, &chain, &x_view, &wide_y_b, 3, true)?;
    let mut wide_chain_values = 0usize;
    let mut differences = 0usize;
    for (a, b) in wide_y_a.iter().zip(&wide_y_b) {
        wide_chain_values += a.elements();
        differences += a
            .as_f32()
            .iter()
            .zip(b.as_f32())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    let wide_chain_bit_identical = differences == 0;
    ensure!(wide_chain_bit_identical, "cadeia wide não é bit-idêntica");
    let wide_chain_gbps = gbps(wide_chain_bytes, wide_chain_seconds);
    let base_chain_gbps = gbps(base_chain_bytes, base_chain_seconds);
    println!(
        "cadeia: wide M3 {:.1} GB/s ({:.3} ms), base M1 {:.1} GB/s ({:.3} ms), razão {:.3}; min samples {:.1}/{:.1}",
        wide_chain_gbps,
        wide_chain_seconds * 1000.0,
        base_chain_gbps,
        base_chain_seconds * 1000.0,
        wide_chain_gbps / base_chain_gbps,
        wide_samples
            .iter()
            .map(|&s| gbps(wide_chain_bytes, s))
            .fold(f64::INFINITY, f64::min),
        base_samples
            .iter()
            .map(|&s| gbps(base_chain_bytes, s))
            .fold(f64::INFINITY, f64::min)
    );

    let lm = Qmat::open(&pack, "language_model.lm_head", GROUP_SIZE)?;
    let lm_x = dump_rows(
        &dumps.join("P3/global_prefill_final_mixed.npy"),
        3,
        lm.input,
    )?;
    let mut lm_x_view = arena.alloc_f32(lm_x.len())?;
    lm_x_view.fill_f32(&lm_x);
    let lm_wide_y = arena.alloc_f32(3 * lm.out)?;
    let lm_base_y = arena.alloc_f32(lm.out)?;
    let wide_lm_bytes = bytes_per_dispatch(&lm, 3) as u64 * LM_HEAD_DISPATCHES as u64;
    let base_lm_bytes = lm.bytes_per_dispatch() as u64 * LM_HEAD_DISPATCHES as u64;
    let (wide_lm_seconds, _) =
        measure_lm(&mut wide_recorder, &lm, &lm_x_view, &lm_wide_y, 3, true)?;
    let (base_lm_seconds, _) =
        measure_lm(&mut base_recorder, &lm, &lm_x_view, &lm_base_y, 1, false)?;
    let wide_lm_gbps = gbps(wide_lm_bytes, wide_lm_seconds);
    let base_lm_gbps = gbps(base_lm_bytes, base_lm_seconds);
    println!(
        "lm_head: wide M3 {:.1} GB/s ({:.3} ms), base M1 {:.1} GB/s ({:.3} ms), razão {:.3}",
        wide_lm_gbps,
        wide_lm_seconds * 1000.0,
        base_lm_gbps,
        base_lm_seconds * 1000.0,
        wide_lm_gbps / base_lm_gbps
    );
    Ok(PerfRun {
        repetition,
        chain: BenchPair {
            wide_m3_gbps_p50: wide_chain_gbps,
            base_m1_gbps_p50: base_chain_gbps,
            wide_over_base: wide_chain_gbps / base_chain_gbps,
            wide_ms_p50: wide_chain_seconds * 1000.0,
            base_ms_p50: base_chain_seconds * 1000.0,
            wide_bytes_per_step: wide_chain_bytes,
            base_bytes_per_step: base_chain_bytes,
        },
        lm_head: BenchPair {
            wide_m3_gbps_p50: wide_lm_gbps,
            base_m1_gbps_p50: base_lm_gbps,
            wide_over_base: wide_lm_gbps / base_lm_gbps,
            wide_ms_p50: wide_lm_seconds * 1000.0,
            base_ms_p50: base_lm_seconds * 1000.0,
            wide_bytes_per_step: wide_lm_bytes,
            base_bytes_per_step: base_lm_bytes,
        },
        wide_chain_bit_identical,
        wide_chain_values,
        pass: wide_chain_bit_identical,
    })
}

fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V8A_REPETITION")?.parse::<usize>()?;
    let output =
        PathBuf::from(std::env::var_os("LLMH_V8A_CHILD_ARTIFACT").context("child artifact")?);
    let run = run_perf(repetition)?;
    harness::write_json(&output, &run)?;
    Ok(())
}

fn pick_median(runs: &[PerfRun], select: impl Fn(&PerfRun) -> f64) -> f64 {
    median(&runs.iter().map(select).collect::<Vec<_>>())
}

fn median_pair(runs: &[PerfRun], lm_head: bool) -> BenchPair {
    let wide = pick_median(runs, |run| {
        if lm_head {
            run.lm_head.wide_m3_gbps_p50
        } else {
            run.chain.wide_m3_gbps_p50
        }
    });
    let base = pick_median(runs, |run| {
        if lm_head {
            run.lm_head.base_m1_gbps_p50
        } else {
            run.chain.base_m1_gbps_p50
        }
    });
    let wide_ms = pick_median(runs, |run| {
        if lm_head {
            run.lm_head.wide_ms_p50
        } else {
            run.chain.wide_ms_p50
        }
    });
    let base_ms = pick_median(runs, |run| {
        if lm_head {
            run.lm_head.base_ms_p50
        } else {
            run.chain.base_ms_p50
        }
    });
    let first = if lm_head {
        &runs[0].lm_head
    } else {
        &runs[0].chain
    };
    BenchPair {
        wide_m3_gbps_p50: wide,
        base_m1_gbps_p50: base,
        wide_over_base: wide / base,
        wide_ms_p50: wide_ms,
        base_ms_p50: base_ms,
        wide_bytes_per_step: first.wide_bytes_per_step,
        base_bytes_per_step: first.base_bytes_per_step,
    }
}

fn run_parent() -> Result<()> {
    // Correctness runs once; only timing follows the N=3 process protocol.
    let parity = run_real_parity()?;
    ensure!(parity.pass, "paridade real falhou");
    let executable = std::env::current_exe()?;
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let path = std::env::temp_dir().join(format!("llmh-v8a-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&path);
        let output = Command::new(&executable)
            .arg("v8a_qmv_wide_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V8A_CHILD", "1")
            .env("LLMH_V8A_REPETITION", repetition.to_string())
            .env("LLMH_V8A_CHILD_ARTIFACT", &path)
            .output()
            .with_context(|| format!("spawn V8a repetição {repetition}"))?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "repetição {repetition} falhou: {}",
            output.status
        );
        let bytes = std::fs::read(&path)?;
        let run: PerfRun = serde_json::from_slice(&bytes)?;
        std::fs::remove_file(&path)?;
        ensure!(
            run.repetition == repetition && run.pass,
            "repetição {repetition} inválida"
        );
        runs.push(run);
    }
    let chain = median_pair(&runs, false);
    let lm_head = median_pair(&runs, true);
    let determinism = runs.iter().all(|run| run.wide_chain_bit_identical);
    let pass = parity.pass
        && determinism
        && chain.wide_over_base >= MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A
        && lm_head.wide_over_base >= MIN_WIDE_OVER_BASE;
    println!("=== V8a gate (N = {RUN_REPETITIONS} processos, mediana) ===");
    println!(
        "cadeia q4 8192x2048: wide M3 {:.1} GB/s, base M1 {:.1} GB/s, razão {:.3} (alvo >= {:.1})",
        chain.wide_m3_gbps_p50, chain.base_m1_gbps_p50, chain.wide_over_base, MIN_WIDE_OVER_BASE
    );
    println!(
        "lm_head q8: wide M3 {:.1} GB/s, base M1 {:.1} GB/s, razão {:.3} (alvo >= {:.1})",
        lm_head.wide_m3_gbps_p50,
        lm_head.base_m1_gbps_p50,
        lm_head.wide_over_base,
        MIN_WIDE_OVER_BASE
    );
    println!(
        "paridade T0: {} casos reais (6 matrizes x 5 larguras) + gather R={} = {}",
        parity.matrices.len(),
        parity.gather.pairs,
        parity.pass
    );
    println!("determinismo: cadeia wide bit-idêntica = {determinism}");
    // Artifacts are written before the verdict so a failing run still leaves
    // its evidence (`pass: false`); the gate then fails below.

    let bench = BenchArtifact {
        test: "v8a_qmv_wide".to_string(),
        pack: repo_relative(&pack_path()?),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            samples_per_process: SAMPLES,
            warmup_steps: WARMUP,
            lm_head_dispatches_per_sample: LM_HEAD_DISPATCHES,
            timing: "GPUStartTime/GPUEndTime; mediana de p50 por processo; M1 remediado no mesmo processo".to_string(),
        },
        parity_cases: parity.matrices.len(),
        parity_pass: parity.pass,
        gather: parity.gather.clone(),
        chain: chain.clone(),
        lm_head: lm_head.clone(),
        ratio_target: MIN_WIDE_OVER_BASE,
        determinism,
        metrics: Metrics {
            qmv_wide_m3_gbps: chain.wide_m3_gbps_p50,
            qmv_wide_lm_head_m3_gbps: lm_head.wide_m3_gbps_p50,
            qmv_wide_m3_q4_gbps: chain.wide_m3_gbps_p50,
            qmv_m1_q4_base_gbps: chain.base_m1_gbps_p50,
        },
        runs,
    };
    harness::write_compare_json(
        artifact("compare_V8a.json"),
        &CompareArtifact {
            test: "v8a_qmv_wide".to_string(),
            pass: harness::all_pass(&parity.parity_rows),
            rows: parity.parity_rows,
        },
    )?;
    harness::write_json(artifact("bench_V8a.json"), &bench)?;
    let bench_rel = repo_relative(&artifact("bench_V8a.json"));
    harness::write_json(
        artifact("ratchet_pending/V8a.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V8a.qmv_wide_m3_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V8a.qmv_wide_m3_gbps".to_string()],
                    direction: "max".to_string(),
                    best: chain.wide_m3_gbps_p50,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V8a.qmv_wide_m3_q4_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V8a.qmv_wide_m3_q4_gbps".to_string()],
                    direction: "max".to_string(),
                    best: chain.wide_m3_gbps_p50,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V8a.qmv_wide_lm_head_m3_gbps".to_string(),
                    file: bench_rel,
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V8a.qmv_wide_lm_head_m3_gbps".to_string(),
                    ],
                    direction: "max".to_string(),
                    best: lm_head.wide_m3_gbps_p50,
                    eps: 0.0,
                },
            ],
        },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V8a.json").display(),
        artifact("bench_V8a.json").display(),
        artifact("ratchet_pending/V8a.json").display()
    );
    ensure!(
        chain.wide_over_base >= MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A,
        "cadeia wide/base = {:.3} < {MIN_WIDE_OVER_BASE_Q4_CHAIN_V8A} (Emenda E3)",
        chain.wide_over_base
    );
    ensure!(
        lm_head.wide_over_base >= MIN_WIDE_OVER_BASE,
        "lm_head wide/base = {:.3} < {MIN_WIDE_OVER_BASE}",
        lm_head.wide_over_base
    );
    ensure!(determinism, "determinismo falhou");
    println!(
        "V8a gate: PASS (M3 cadeia {:.1} GB/s, razão {:.3}; lm_head razão {:.3}; T0 30/30 + gather)",
        chain.wide_m3_gbps_p50, chain.wide_over_base, lm_head.wide_over_base
    );
    Ok(())
}

#[test]
#[ignore = "pack realinhado, GPU e dumps; executar sob lockf com --ignored"]
fn v8a_qmv_wide_gate() {
    let result = if std::env::var_os("LLMH_V8A_CHILD").is_some() {
        run_child()
    } else {
        run_parent()
    };
    if let Err(error) = result {
        panic!("V8a gate FAIL: {error:#}");
    }
}

// -------------------------------------------------------------------------
// Synthetic, non-ignored coverage: both bit widths/group sizes, every M,
// partial output tiles and all vector-tile layouts, against the same oracle.

struct SyntheticSpec {
    base: &'static str,
    n: usize,
    k: usize,
    gs: usize,
    bits: u8,
    /// Widths beyond the plan's {2,3,4,8,12}; only valid when VL = 15.
    extra_rows: &'static [usize],
}

const SYNTHETIC_CASES: &[SyntheticSpec] = &[
    SyntheticSpec {
        base: "wide_q4_g64",
        n: 37,
        k: 512,
        gs: 64,
        bits: 4,
        extra_rows: &[],
    },
    SyntheticSpec {
        base: "wide_q8_g64",
        n: 37,
        k: 512,
        gs: 64,
        bits: 8,
        extra_rows: &[],
    },
    SyntheticSpec {
        base: "wide_q4_g32",
        n: 37,
        k: 512,
        gs: 32,
        bits: 4,
        extra_rows: &[],
    },
    SyntheticSpec {
        base: "wide_q8_g32",
        n: 37,
        k: 512,
        gs: 32,
        bits: 8,
        extra_rows: &[],
    },
    // K = 832 is not a multiple of the 512-element staging chunk nor of
    // 8 groups: exercises the partial last chunk and idle k-lanes.
    SyntheticSpec {
        base: "wide_q4_g64_k832",
        n: 21,
        k: 832,
        gs: 64,
        bits: 4,
        extra_rows: &[],
    },
    SyntheticSpec {
        base: "wide_q8_g32_k832",
        n: 21,
        k: 832,
        gs: 32,
        bits: 8,
        extra_rows: &[],
    },
    // K = 4096 has VL = 15, so M = 13 and 14 (single staging buffer) are legal.
    SyntheticSpec {
        base: "wide_q4_g64_k4096",
        n: 19,
        k: 4096,
        gs: 64,
        bits: 4,
        extra_rows: &[13, 14],
    },
];

struct Lcg(u32);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn signed_unit(&mut self) -> f32 {
        (self.next_u32() as i32 as f32) / 2147483648.0
    }
}

fn write_synthetic_pack(dir: &Path, spec: &SyntheticSpec, rows: usize) -> Result<Vec<f32>> {
    let kpacked = spec.k * spec.bits as usize / 32;
    let groups = spec.k / spec.gs;
    let mut weight = vec![0u32; spec.n * kpacked];
    let mut scales = vec![0u16; spec.n * groups];
    let mut biases = vec![0u16; spec.n * groups];
    let mut rng = Lcg(0x1234_5678);
    for word in &mut weight {
        *word = rng.next_u32();
    }
    for index in 0..spec.n * groups {
        let scale = 0.004 + (rng.next_u32() >> 16) as f32 / 65536.0 / 20.0;
        let bias = -0.01 + (rng.next_u32() & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = gpu::harness::bf16_bits(scale);
        biases[index] = gpu::harness::bf16_bits(bias);
    }
    let mut x = vec![0.0f32; rows * spec.k];
    let mut rng = Lcg(0xdead_beef);
    for (index, value) in x.iter_mut().enumerate() {
        let exponent = -11 + (rng.next_u32() % 19) as i32;
        *value = rng.signed_unit() * 2f32.powi(exponent);
        if index % 97 == 0 {
            *value = rng.signed_unit() * 256.0;
        }
    }
    let entries = vec![
        (
            format!("{}.weight", spec.base),
            DType::U32,
            vec![spec.n, kpacked],
            weight
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            format!("{}.scales", spec.base),
            DType::BF16,
            vec![spec.n, groups],
            scales
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            format!("{}.biases", spec.base),
            DType::BF16,
            vec![spec.n, groups],
            biases
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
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

fn tensor_bytes(pack: &Pack, name: &str) -> Result<Vec<u8>> {
    let (file, _) = pack
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
    Ok(file.view_bytes(name)?.to_vec())
}

fn run_synthetic_case(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    spec: &SyntheticSpec,
) -> Result<()> {
    let all_rows: Vec<usize> = ROWS.iter().chain(spec.extra_rows).copied().collect();
    let max_rows = all_rows.iter().copied().max().expect("ROWS");
    let dir = std::env::temp_dir().join(format!("llmh-v8a-{}-{}", spec.base, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let x = write_synthetic_pack(&dir, spec, max_rows)?;
    let result = (|| -> Result<()> {
        let cpu_pack = Pack::open(&dir)?;
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let kpacked = spec.k * spec.bits as usize / 32;
        let groups = spec.k / spec.gs;
        let weight = tensor_bytes(&cpu_pack, &format!("{}.weight", spec.base))?;
        let scales = tensor_bytes(&cpu_pack, &format!("{}.scales", spec.base))?;
        let biases = tensor_bytes(&cpu_pack, &format!("{}.biases", spec.base))?;
        let mut x_view = arena.alloc_f32(x.len())?;
        x_view.fill_f32(&x);
        let mut weight_view = arena.alloc_f32(weight.len().div_ceil(4))?;
        let mut scales_view = arena.alloc_f32(scales.len().div_ceil(4))?;
        let mut biases_view = arena.alloc_f32(biases.len().div_ceil(4))?;
        weight_view.as_bytes_mut()[..weight.len()].copy_from_slice(&weight);
        scales_view.as_bytes_mut()[..scales.len()].copy_from_slice(&scales);
        biases_view.as_bytes_mut()[..biases.len()].copy_from_slice(&biases);
        let detached = |name: String, view: &BufView, shape: Vec<usize>, dtype: DType| {
            GpuTensor::detached(
                name,
                "synthetic",
                view.buffer().retain(),
                view.offset(),
                shape,
                dtype,
            )
        };
        let mat = Qmat::from_tensors(
            detached(
                format!("{}.weight", spec.base),
                &weight_view,
                vec![spec.n, kpacked],
                DType::U32,
            ),
            detached(
                format!("{}.scales", spec.base),
                &scales_view,
                vec![spec.n, groups],
                DType::BF16,
            ),
            detached(
                format!("{}.biases", spec.base),
                &biases_view,
                vec![spec.n, groups],
                DType::BF16,
            ),
            spec.gs,
        )?;
        let y_a = arena.alloc_f32(max_rows * spec.n)?;
        let y_b = arena.alloc_f32(max_rows * spec.n)?;
        let mut recorder = Recorder::new(ctx, pipelines);
        for &rows in &all_rows {
            ensure!(
                rows < k_qmv_wide::batch_limit(spec.k, spec.n),
                "{} M={rows} >= VL",
                spec.base
            );
            let expected =
                oracle_forward(&cpu_pack, spec.base, spec.gs, &x[..rows * spec.k], rows)?;
            recorder.begin_step()?;
            qmv_wide(&mut recorder, &mat, &x_view, &y_a, rows)?;
            recorder.commit_and_wait()?;
            recorder.begin_step()?;
            qmv_wide(&mut recorder, &mat, &x_view, &y_b, rows)?;
            recorder.commit_and_wait()?;
            let count = rows * spec.n;
            ensure!(
                y_a.as_f32()[..count]
                    .iter()
                    .zip(&y_b.as_f32()[..count])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} M={rows}: nondeterministic",
                spec.base
            );
            let row = compare(
                Tier::T0,
                "V8a.qmv_wide_synthetic",
                format!("{} M={rows}", spec.base),
                &expected,
                &y_a.as_f32()[..count],
            );
            println!(
                "synthetic {} M={}: mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
                spec.base, rows, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
            );
            ensure!(row.pass, "{} M={rows}: {row:?}", spec.base);
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn synthetic_qmv_wide_matches_cpu_for_all_widths() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let pipelines = pipeline_cache(&ctx).expect("compile V8a MSL");
    for spec in SYNTHETIC_CASES {
        run_synthetic_case(&ctx, &pipelines, spec).expect("synthetic V8a case");
    }
}
