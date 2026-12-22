//! V8b gate — qmm / qmm_splitk / gather_qmm_rhs.
//!
//! Real parity covers q4/q8 and groups 64/32 at M={13,23,64,156,512}, plus
//! sorted gather at R=1024,E=256. Non-ignored synthetic tests cover partial
//! M/N tiles, direct qmm, split-k small (including strided lanes), and the
//! 32/64-way looped reduction. Performance is 1024x2048x8192 (M,K,N), three
//! fresh processes, GPU timestamps, median of per-process p50 values.
#![cfg(target_os = "macos")]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_qmm::{
    self, GatherQmat, choose_split_k, gather_qmm_rhs, pipeline_cache, quantized_matmul,
};
use gpu::k_qmv::Qmat;
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::read_npy_f32;
use loader::{DType, Pack};
use model::mlx_emu::qk::{self, QMat};
use model::mtp::qk32;
use objc2::Message;
use serde::Serialize;

const GROUP_SIZE: usize = 64;
const MTP_GROUP_SIZE: usize = 32;
const REAL_ROWS: &[usize] = &[13, 23, 64, 156, 512];
const RUN_REPETITIONS: usize = 3;
const SAMPLES: usize = 9;
const WARMUP: usize = 2;
const BENCH_ROWS: usize = 1024;
const GATHER_PAIRS: usize = 1024;

struct MatrixCase {
    label: &'static str,
    base: &'static str,
    group_size: usize,
    npy: &'static str,
}

const MATRIX_CASES: &[MatrixCase] = &[
    MatrixCase {
        label: "in_proj_qkv q4/g64 (8192x2048)",
        base: "language_model.model.layers.0.linear_attn.in_proj_qkv",
        group_size: GROUP_SIZE,
        npy: "P3/global_prefill_embed_out.npy",
    },
    MatrixCase {
        label: "q_proj q8/g64 (8192x2048)",
        base: "language_model.model.layers.11.self_attn.q_proj",
        group_size: GROUP_SIZE,
        npy: "P3/layer_11_prefill_layer_in.npy",
    },
    MatrixCase {
        label: "q_proj q4/g32 MTP (8192x2048)",
        base: "mtp.layers.0.self_attn.q_proj",
        group_size: MTP_GROUP_SIZE,
        npy: "P3/global_prefill_final_mixed.npy",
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

// Dumps have 156 rows. Larger prefill batches repeat those real rows in a
// deterministic cycle; no synthetic values are substituted for real parity.
fn dump_rows(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[0] > 0 && shape[1] >= columns,
        "{}: shape {:?}, preciso de [>0, >= {columns}]",
        path.display(),
        shape
    );
    let width = shape[1];
    let mut output = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        let source = row % shape[0];
        output.extend_from_slice(&values[source * width..source * width + columns]);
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
    bits: u8,
    group_size: usize,
    out: usize,
    input: usize,
    split_k: usize,
    dispatches: usize,
    deterministic: bool,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    rel_l2: f64,
    max_abs: f64,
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
    dispatches_first_run: usize,
    sorted_by_expert: bool,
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
        "=== V8b paridade real ===\npack: {}\ndumps: {}",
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
    let max_rows = REAL_ROWS.iter().copied().max().expect("nonempty rows");
    let mut matrices = Vec::new();
    let mut parity_rows = Vec::new();

    for case in MATRIX_CASES {
        let mat = Qmat::open(&pack, case.base, case.group_size)?;
        let x = dump_rows(&dumps.join(case.npy), max_rows, mat.input)?;
        let mut x_view = arena.alloc_f32(x.len())?;
        x_view.fill_f32(&x);
        let y_a = arena.alloc_f32(max_rows * mat.out)?;
        let y_b = arena.alloc_f32(max_rows * mat.out)?;
        let max_split = REAL_ROWS
            .iter()
            .map(|&rows| choose_split_k(rows, mat.out, mat.input, mat.group_size))
            .max()
            .expect("rows");
        let partials = arena.alloc_f32(max_rows * mat.out * max_split)?;
        for &rows in REAL_ROWS {
            recorder.reset_stats();
            recorder.begin_step()?;
            let split_k = quantized_matmul(&mut recorder, &mat, &x_view, &partials, &y_a, rows)?;
            recorder.commit_and_wait()?;
            let dispatches = recorder.stats().dispatches;
            ensure!(dispatches == if split_k == 1 { 1 } else { 2 });
            recorder.begin_step()?;
            let split_b = quantized_matmul(&mut recorder, &mat, &x_view, &partials, &y_b, rows)?;
            recorder.commit_and_wait()?;
            ensure!(split_b == split_k);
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
            let label = format!("{} M={rows} split_k={split_k}", case.label);
            let row = compare(Tier::T0, "V8b.qmm", &label, &expected, candidate);
            println!(
                "paridade: {:<38} M={:<3} sk={:<2} mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
                case.label,
                rows,
                split_k,
                row.mismatch_frac,
                row.max_ulp_bf16,
                row.rel_l2,
                row.pass
            );
            ensure!(row.pass, "{} M={rows}: fora de T0: {row:?}", case.base);
            matrices.push(MatrixRun {
                label: case.label.to_string(),
                base: case.base.to_string(),
                rows,
                bits: mat.bits,
                group_size: mat.group_size,
                out: mat.out,
                input: mat.input,
                split_k,
                dispatches,
                deterministic,
                mismatch_frac: row.mismatch_frac,
                max_ulp_bf16: row.max_ulp_bf16,
                rel_l2: row.rel_l2,
                max_abs: row.max_abs,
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
    let base = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let mat = GatherQmat::open(pack, base, GROUP_SIZE)?;
    ensure!(mat.experts == 256 && GATHER_PAIRS / mat.experts == 4);
    let tokens_count = 128usize;
    let x = dump_rows(
        &dumps.join("P3/layer_00_prefill_layer_in.npy"),
        tokens_count,
        mat.input,
    )?;
    // Four consecutive rows per expert, already in _gather_sort order.
    let tokens: Vec<u32> = (0..GATHER_PAIRS)
        .map(|pair| (pair % tokens_count) as u32)
        .collect();
    let experts: Vec<u32> = (0..GATHER_PAIRS).map(|pair| (pair / 4) as u32).collect();
    ensure!(experts.windows(2).all(|pair| pair[0] <= pair[1]));
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let mut token_view = arena.alloc(GATHER_PAIRS, ElementType::U32)?;
    let mut expert_view = arena.alloc(GATHER_PAIRS, ElementType::U32)?;
    fill_u32(&mut token_view, &tokens);
    fill_u32(&mut expert_view, &experts);
    let y_a = arena.alloc_f32(GATHER_PAIRS * mat.out)?;
    let y_b = arena.alloc_f32(GATHER_PAIRS * mat.out)?;
    let mut recorder = Recorder::new(ctx, pipelines);
    recorder.begin_step()?;
    gather_qmm_rhs(
        &mut recorder,
        &mat,
        &x_view,
        &token_view,
        &expert_view,
        &y_a,
    )?;
    recorder.commit_and_wait()?;
    let command_buffers_first_run = recorder.stats().command_buffers;
    let dispatches_first_run = recorder.stats().dispatches;
    ensure!(command_buffers_first_run == 1 && dispatches_first_run == 1);
    recorder.begin_step()?;
    gather_qmm_rhs(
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
    ensure!(deterministic, "gather_qmm_rhs não é determinístico");

    // Batch the four rows of each expert in the oracle; this is exactly the
    // same per-row gather_qmm_rhs arithmetic and avoids repeated weight decode.
    let mut expected = vec![0.0f32; GATHER_PAIRS * mat.out];
    for expert in 0..mat.experts {
        let first = expert * 4;
        let mut expert_x = Vec::with_capacity(4 * mat.input);
        for pair in first..first + 4 {
            let token = tokens[pair] as usize;
            expert_x.extend_from_slice(&x[token * mat.input..(token + 1) * mat.input]);
        }
        let expert_mat = QMat::expert_from_pack(cpu_pack, base, expert)?;
        let values = qk::gather(&expert_mat, &expert_x, 4, GATHER_PAIRS, mat.experts);
        for local in 0..4 {
            let pair = first + local;
            expected[pair * mat.out..(pair + 1) * mat.out]
                .copy_from_slice(&values[local * mat.out..(local + 1) * mat.out]);
        }
    }
    let row = compare(
        Tier::T0,
        "V8b.gather_qmm_rhs",
        base,
        &expected,
        y_a.as_f32(),
    );
    println!(
        "gather RHS: R={GATHER_PAIRS} E={} {}x{} {} mismatch={:.3e} ulp={} rel_l2={:.3e} CB={} dispatch={} determinismo={} pass={}",
        mat.experts,
        mat.out,
        mat.input,
        k_qmm::gather_rhs_kernel_name(mat.bits),
        row.mismatch_frac,
        row.max_ulp_bf16,
        row.rel_l2,
        command_buffers_first_run,
        dispatches_first_run,
        deterministic,
        row.pass
    );
    ensure!(row.pass, "gather_qmm_rhs fora de T0: {row:?}");
    Ok((
        GatherRun {
            base: base.to_string(),
            pairs: GATHER_PAIRS,
            experts: mat.experts,
            out: mat.out,
            input: mat.input,
            kernel: k_qmm::gather_rhs_kernel_name(mat.bits).to_string(),
            command_buffers_first_run,
            dispatches_first_run,
            sorted_by_expert: true,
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
struct PerfRun {
    repetition: usize,
    rows: usize,
    input: usize,
    out: usize,
    split_k: usize,
    tflops_p50: f64,
    ms_p50: f64,
    samples_ms: Vec<f64>,
    deterministic: bool,
    compared_values: usize,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    samples_per_process: usize,
    warmup_steps: usize,
    timing: String,
    shape_m_k_n: [usize; 3],
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V8b.qmm_1024_tflops")]
    qmm_1024_tflops: f64,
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

fn qmm_once(
    recorder: &mut Recorder<'_>,
    mat: &Qmat,
    x: &BufView,
    partials: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<(f64, usize)> {
    recorder.begin_step()?;
    let split_k = quantized_matmul(recorder, mat, x, partials, y, rows)?;
    recorder.commit_and_wait()?;
    Ok((
        recorder.gpu_seconds().context("qmm sem timestamps GPU")?,
        split_k,
    ))
}

fn run_perf(repetition: usize) -> Result<PerfRun> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    println!("=== V8b desempenho processo {repetition} ===");
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mat = Qmat::open(&pack, MATRIX_CASES[0].base, GROUP_SIZE)?;
    let x = dump_rows(&dumps.join(MATRIX_CASES[0].npy), BENCH_ROWS, mat.input)?;
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let y_a = arena.alloc_f32(BENCH_ROWS * mat.out)?;
    let y_b = arena.alloc_f32(BENCH_ROWS * mat.out)?;
    let partials = arena.alloc_f32(BENCH_ROWS * mat.out)?;
    let mut recorder = Recorder::new(&ctx, &pipelines);
    for _ in 0..WARMUP {
        let (_, split_k) = qmm_once(&mut recorder, &mat, &x_view, &partials, &y_a, BENCH_ROWS)?;
        ensure!(split_k == 1, "benchmark deveria usar qmm direto");
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let (seconds, split_k) =
            qmm_once(&mut recorder, &mat, &x_view, &partials, &y_a, BENCH_ROWS)?;
        ensure!(split_k == 1);
        samples.push(seconds);
    }
    let (_, _) = qmm_once(&mut recorder, &mat, &x_view, &partials, &y_b, BENCH_ROWS)?;
    let compared_values = BENCH_ROWS * mat.out;
    let deterministic = y_a
        .as_f32()
        .iter()
        .zip(y_b.as_f32())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    ensure!(deterministic, "qmm 1024 não é bit-idêntico");
    let seconds = median(&samples);
    let flops = 2.0 * BENCH_ROWS as f64 * mat.input as f64 * mat.out as f64;
    let tflops = flops / seconds / 1e12;
    ensure!(tflops.is_finite() && tflops > 0.0);
    println!(
        "qmm M={} K={} N={}: {:.3} TFLOPS, {:.3} ms p50; amostras ms={:?}",
        BENCH_ROWS,
        mat.input,
        mat.out,
        tflops,
        seconds * 1000.0,
        samples
            .iter()
            .map(|value| value * 1000.0)
            .collect::<Vec<_>>()
    );
    Ok(PerfRun {
        repetition,
        rows: BENCH_ROWS,
        input: mat.input,
        out: mat.out,
        split_k: 1,
        tflops_p50: tflops,
        ms_p50: seconds * 1000.0,
        samples_ms: samples.iter().map(|value| value * 1000.0).collect(),
        deterministic,
        compared_values,
        pass: deterministic,
    })
}

fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V8B_REPETITION")?.parse::<usize>()?;
    let output =
        PathBuf::from(std::env::var_os("LLMH_V8B_CHILD_ARTIFACT").context("child artifact")?);
    let run = run_perf(repetition)?;
    harness::write_json(&output, &run)?;
    Ok(())
}

fn run_parent() -> Result<()> {
    let parity = run_real_parity()?;
    ensure!(parity.pass, "paridade real falhou");
    let executable = std::env::current_exe()?;
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let path = std::env::temp_dir().join(format!("llmh-v8b-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&path);
        let output = Command::new(&executable)
            .arg("v8b_qmm_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V8B_CHILD", "1")
            .env("LLMH_V8B_REPETITION", repetition.to_string())
            .env("LLMH_V8B_CHILD_ARTIFACT", &path)
            .output()
            .with_context(|| format!("spawn V8b repetição {repetition}"))?;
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
    let tflops = median(&runs.iter().map(|run| run.tflops_p50).collect::<Vec<_>>());
    let determinism = runs.iter().all(|run| run.deterministic);
    let pass = parity.pass && determinism && tflops.is_finite() && tflops > 0.0;
    println!("=== V8b gate (N = {RUN_REPETITIONS} processos, mediana) ===");
    println!("qmm 1024x2048x8192: {tflops:.3} TFLOPS (mediana de p50)");
    println!(
        "paridade T0: {} casos reais + gather R={} = {}",
        parity.matrices.len(),
        parity.gather.pairs,
        parity.pass
    );
    println!("determinismo: qmm e gather bit-idênticos = {determinism}");

    let bench = BenchArtifact {
        test: "v8b_qmm".to_string(),
        pack: repo_relative(&pack_path()?),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            samples_per_process: SAMPLES,
            warmup_steps: WARMUP,
            timing: "GPUStartTime/GPUEndTime; mediana de p50 por processo; AC".to_string(),
            shape_m_k_n: [BENCH_ROWS, 2048, 8192],
        },
        parity_cases: parity.matrices.len(),
        parity_pass: parity.pass,
        gather: parity.gather.clone(),
        determinism,
        metrics: Metrics {
            qmm_1024_tflops: tflops,
        },
        runs,
    };
    harness::write_compare_json(
        artifact("compare_V8b.json"),
        &CompareArtifact {
            test: "v8b_qmm".to_string(),
            pass: harness::all_pass(&parity.parity_rows),
            rows: parity.parity_rows,
        },
    )?;
    harness::write_json(artifact("bench_V8b.json"), &bench)?;
    let bench_rel = repo_relative(&artifact("bench_V8b.json"));
    harness::write_json(
        artifact("ratchet_pending/V8b.json"),
        &RatchetPending {
            metrics: vec![RatchetMetric {
                name: "V8b.qmm_1024_tflops".to_string(),
                file: bench_rel,
                kind: "path".to_string(),
                path: vec!["metrics".to_string(), "V8b.qmm_1024_tflops".to_string()],
                direction: "max".to_string(),
                best: tflops,
                eps: 0.0,
            }],
        },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V8b.json").display(),
        artifact("bench_V8b.json").display(),
        artifact("ratchet_pending/V8b.json").display()
    );
    ensure!(pass, "gate V8b falhou");
    println!("V8b gate: PASS (T0 15/15 + gather R=1024; {tflops:.3} TFLOPS)");
    Ok(())
}

#[test]
#[ignore = "pack realinhado, GPU e dumps; executar sob lockf com --ignored"]
fn v8b_qmm_gate() {
    let result = if std::env::var_os("LLMH_V8B_CHILD").is_some() {
        run_child()
    } else {
        run_parent()
    };
    if let Err(error) = result {
        panic!("V8b gate FAIL: {error:#}");
    }
}

// -------------------------------------------------------------------------
// Synthetic non-ignored coverage.

struct SyntheticSpec {
    base: &'static str,
    n: usize,
    k: usize,
    gs: usize,
    bits: u8,
    rows: &'static [usize],
}

const SYNTHETIC_CASES: &[SyntheticSpec] = &[
    // K/group_size=1 forces direct qmm; N and M tails are both exercised.
    SyntheticSpec {
        base: "direct_q4_g64",
        n: 37,
        k: 64,
        gs: 64,
        bits: 4,
        rows: &[13, 23, 64],
    },
    SyntheticSpec {
        base: "direct_q8_g64",
        n: 37,
        k: 64,
        gs: 64,
        bits: 8,
        rows: &[13, 23, 64],
    },
    // sk=16: col_reduce_small with two strided partitions per lane.
    SyntheticSpec {
        base: "split16_q4_g32",
        n: 37,
        k: 512,
        gs: 32,
        bits: 4,
        rows: &[13, 23, 64],
    },
    // sk=32 and sk=64: col_reduce_looped, including two partitions per lane.
    SyntheticSpec {
        base: "split32_q4_g64",
        n: 17,
        k: 2048,
        gs: 64,
        bits: 4,
        rows: &[13, 23],
    },
    SyntheticSpec {
        base: "split64_q8_g32",
        n: 17,
        k: 2048,
        gs: 32,
        bits: 8,
        rows: &[13, 23],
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

type Entry = (String, DType, Vec<usize>, Vec<u8>);

fn write_pack(dir: &Path, entries: Vec<Entry>) -> Result<()> {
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
    Ok(())
}

fn random_weights(elements: usize, groups: usize, rng: &mut Lcg) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let mut weight = vec![0u32; elements];
    let mut scales = vec![0u16; groups];
    let mut biases = vec![0u16; groups];
    for word in &mut weight {
        *word = rng.next_u32();
    }
    for index in 0..groups {
        let scale = 0.004 + (rng.next_u32() >> 16) as f32 / 65536.0 / 20.0;
        let bias = -0.01 + (rng.next_u32() & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = gpu::harness::bf16_bits(scale);
        biases[index] = gpu::harness::bf16_bits(bias);
    }
    (weight, scales, biases)
}

fn random_x(rows: usize, k: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; rows * k];
    let mut rng = Lcg(0xdead_beef);
    for (index, value) in x.iter_mut().enumerate() {
        let exponent = -11 + (rng.next_u32() % 19) as i32;
        *value = rng.signed_unit() * 2f32.powi(exponent);
        if index % 97 == 0 {
            *value = rng.signed_unit() * 256.0;
        }
    }
    x
}

fn bytes_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bytes_u16(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn write_synthetic_2d(dir: &Path, spec: &SyntheticSpec, rows: usize) -> Result<Vec<f32>> {
    let kpacked = spec.k * spec.bits as usize / 32;
    let groups = spec.k / spec.gs;
    let mut rng = Lcg(0x1234_5678);
    let (weight, scales, biases) = random_weights(spec.n * kpacked, spec.n * groups, &mut rng);
    let x = random_x(rows, spec.k);
    write_pack(
        dir,
        vec![
            (
                format!("{}.weight", spec.base),
                DType::U32,
                vec![spec.n, kpacked],
                bytes_u32(&weight),
            ),
            (
                format!("{}.scales", spec.base),
                DType::BF16,
                vec![spec.n, groups],
                bytes_u16(&scales),
            ),
            (
                format!("{}.biases", spec.base),
                DType::BF16,
                vec![spec.n, groups],
                bytes_u16(&biases),
            ),
        ],
    )?;
    Ok(x)
}

fn tensor_bytes(pack: &Pack, name: &str) -> Result<Vec<u8>> {
    let (file, _) = pack
        .tensor(name)
        .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
    Ok(file.view_bytes(name)?.to_vec())
}

fn detached_tensor(name: String, view: &BufView, shape: Vec<usize>, dtype: DType) -> GpuTensor {
    GpuTensor::detached(
        name,
        "synthetic",
        view.buffer().retain(),
        view.offset(),
        shape,
        dtype,
    )
}

fn copy_tensor_to_arena(arena: &mut Arena, bytes: &[u8]) -> Result<BufView> {
    let mut view = arena.alloc_f32(bytes.len().div_ceil(4))?;
    view.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    Ok(view)
}

fn run_synthetic_case(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    spec: &SyntheticSpec,
) -> Result<()> {
    let max_rows = spec.rows.iter().copied().max().expect("rows");
    let dir = std::env::temp_dir().join(format!("llmh-v8b-{}-{}", spec.base, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let x = write_synthetic_2d(&dir, spec, max_rows)?;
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
        let weight_view = copy_tensor_to_arena(&mut arena, &weight)?;
        let scales_view = copy_tensor_to_arena(&mut arena, &scales)?;
        let biases_view = copy_tensor_to_arena(&mut arena, &biases)?;
        let mat = Qmat::from_tensors(
            detached_tensor(
                format!("{}.weight", spec.base),
                &weight_view,
                vec![spec.n, kpacked],
                DType::U32,
            ),
            detached_tensor(
                format!("{}.scales", spec.base),
                &scales_view,
                vec![spec.n, groups],
                DType::BF16,
            ),
            detached_tensor(
                format!("{}.biases", spec.base),
                &biases_view,
                vec![spec.n, groups],
                DType::BF16,
            ),
            spec.gs,
        )?;
        let y_a = arena.alloc_f32(max_rows * spec.n)?;
        let y_b = arena.alloc_f32(max_rows * spec.n)?;
        let max_split = spec
            .rows
            .iter()
            .map(|&rows| choose_split_k(rows, spec.n, spec.k, spec.gs))
            .max()
            .expect("split");
        let partials = arena.alloc_f32(max_rows * spec.n * max_split)?;
        let cpu_mat = qk32::Mat::from_pack(&cpu_pack, spec.base, spec.gs)?;
        let mut recorder = Recorder::new(ctx, pipelines);
        for &rows in spec.rows {
            let expected = cpu_mat.forward(&x[..rows * spec.k], rows);
            recorder.begin_step()?;
            let split_k = quantized_matmul(&mut recorder, &mat, &x_view, &partials, &y_a, rows)?;
            recorder.commit_and_wait()?;
            recorder.begin_step()?;
            quantized_matmul(&mut recorder, &mat, &x_view, &partials, &y_b, rows)?;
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
                "V8b.qmm_synthetic",
                format!("{} M={rows} sk={split_k}", spec.base),
                &expected,
                &y_a.as_f32()[..count],
            );
            println!(
                "synthetic {} M={} sk={}: mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
                spec.base, rows, split_k, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
            );
            ensure!(row.pass, "{} M={rows}: {row:?}", spec.base);
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn synthetic_qmm_and_splitk_match_cpu() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let pipelines = pipeline_cache(&ctx).expect("compile V8b MSL");
    for spec in SYNTHETIC_CASES {
        run_synthetic_case(&ctx, &pipelines, spec).expect("synthetic V8b case");
    }
}

struct SyntheticGatherSpec {
    base: &'static str,
    experts: usize,
    n: usize,
    k: usize,
    gs: usize,
    bits: u8,
}

const SYNTHETIC_GATHER_CASES: &[SyntheticGatherSpec] = &[
    SyntheticGatherSpec {
        base: "gather_q4_g64",
        experts: 16,
        n: 35,
        k: 64,
        gs: 64,
        bits: 4,
    },
    SyntheticGatherSpec {
        base: "gather_q8_g32",
        experts: 16,
        n: 35,
        k: 64,
        gs: 32,
        bits: 8,
    },
];

fn write_synthetic_gather(
    dir: &Path,
    spec: &SyntheticGatherSpec,
    tokens: usize,
) -> Result<Vec<f32>> {
    let kpacked = spec.k * spec.bits as usize / 32;
    let groups = spec.k / spec.gs;
    let mut rng = Lcg(0x8765_4321);
    let (weight, scales, biases) = random_weights(
        spec.experts * spec.n * kpacked,
        spec.experts * spec.n * groups,
        &mut rng,
    );
    let x = random_x(tokens, spec.k);
    write_pack(
        dir,
        vec![
            (
                format!("{}.weight", spec.base),
                DType::U32,
                vec![spec.experts, spec.n, kpacked],
                bytes_u32(&weight),
            ),
            (
                format!("{}.scales", spec.base),
                DType::BF16,
                vec![spec.experts, spec.n, groups],
                bytes_u16(&scales),
            ),
            (
                format!("{}.biases", spec.base),
                DType::BF16,
                vec![spec.experts, spec.n, groups],
                bytes_u16(&biases),
            ),
        ],
    )?;
    Ok(x)
}

fn run_synthetic_gather(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    spec: &SyntheticGatherSpec,
) -> Result<()> {
    const PAIRS: usize = 64;
    const TOKENS: usize = 7;
    let dir = std::env::temp_dir().join(format!("llmh-v8b-{}-{}", spec.base, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let x = write_synthetic_gather(&dir, spec, TOKENS)?;
    let result = (|| -> Result<()> {
        let cpu_pack = Pack::open(&dir)?;
        let kpacked = spec.k * spec.bits as usize / 32;
        let groups = spec.k / spec.gs;
        let weight = tensor_bytes(&cpu_pack, &format!("{}.weight", spec.base))?;
        let scales = tensor_bytes(&cpu_pack, &format!("{}.scales", spec.base))?;
        let biases = tensor_bytes(&cpu_pack, &format!("{}.biases", spec.base))?;
        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut x_view = arena.alloc_f32(x.len())?;
        x_view.fill_f32(&x);
        let weight_view = copy_tensor_to_arena(&mut arena, &weight)?;
        let scales_view = copy_tensor_to_arena(&mut arena, &scales)?;
        let biases_view = copy_tensor_to_arena(&mut arena, &biases)?;
        let mat = GatherQmat::from_tensors(
            detached_tensor(
                format!("{}.weight", spec.base),
                &weight_view,
                vec![spec.experts, spec.n, kpacked],
                DType::U32,
            ),
            detached_tensor(
                format!("{}.scales", spec.base),
                &scales_view,
                vec![spec.experts, spec.n, groups],
                DType::BF16,
            ),
            detached_tensor(
                format!("{}.biases", spec.base),
                &biases_view,
                vec![spec.experts, spec.n, groups],
                DType::BF16,
            ),
            spec.gs,
        )?;
        let tokens: Vec<u32> = (0..PAIRS).map(|pair| (pair % TOKENS) as u32).collect();
        let experts: Vec<u32> = (0..PAIRS).map(|pair| (pair / 4) as u32).collect();
        let mut token_view = arena.alloc(PAIRS, ElementType::U32)?;
        let mut expert_view = arena.alloc(PAIRS, ElementType::U32)?;
        fill_u32(&mut token_view, &tokens);
        fill_u32(&mut expert_view, &experts);
        let y_a = arena.alloc_f32(PAIRS * spec.n)?;
        let y_b = arena.alloc_f32(PAIRS * spec.n)?;
        let mut recorder = Recorder::new(ctx, pipelines);
        recorder.begin_step()?;
        gather_qmm_rhs(
            &mut recorder,
            &mat,
            &x_view,
            &token_view,
            &expert_view,
            &y_a,
        )?;
        recorder.commit_and_wait()?;
        recorder.begin_step()?;
        gather_qmm_rhs(
            &mut recorder,
            &mat,
            &x_view,
            &token_view,
            &expert_view,
            &y_b,
        )?;
        recorder.commit_and_wait()?;
        ensure!(
            y_a.as_f32()
                .iter()
                .zip(y_b.as_f32())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let mut expected = vec![0.0f32; PAIRS * spec.n];
        for expert in 0..spec.experts {
            let first = expert * 4;
            let mut expert_x = Vec::with_capacity(4 * spec.k);
            for pair in first..first + 4 {
                let token = tokens[pair] as usize;
                expert_x.extend_from_slice(&x[token * spec.k..(token + 1) * spec.k]);
            }
            let cpu_mat = qk32::Mat::expert_from_pack(&cpu_pack, spec.base, expert, spec.gs)?;
            let values = cpu_mat.gather(&expert_x, 4, PAIRS, spec.experts);
            for local in 0..4 {
                let pair = first + local;
                expected[pair * spec.n..(pair + 1) * spec.n]
                    .copy_from_slice(&values[local * spec.n..(local + 1) * spec.n]);
            }
        }
        let row = compare(
            Tier::T0,
            "V8b.gather_rhs_synthetic",
            spec.base,
            &expected,
            y_a.as_f32(),
        );
        println!(
            "synthetic {} R=64 E={}: mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
            spec.base, spec.experts, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
        );
        ensure!(row.pass, "{}: {row:?}", spec.base);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn synthetic_gather_qmm_rhs_matches_cpu() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let pipelines = pipeline_cache(&ctx).expect("compile V8b MSL");
    for spec in SYNTHETIC_GATHER_CASES {
        run_synthetic_gather(&ctx, &pipelines, spec).expect("synthetic V8b gather");
    }
}
