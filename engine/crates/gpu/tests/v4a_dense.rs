//! Gate da V4a — GEMV/GEMM denso BF16 (HC, PLE, `fc` da MTP).
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v4a_dense -- --ignored --nocapture
//! ```
//!
//! O que é medido e verificado:
//! 1. **T0 contra o oráculo CPU** `mlx_emu::dense::matmul` nas matrizes reais
//!    `input_mix_weight_down` [256, 8192], `input_mix_weight_up` [8192, 256],
//!    `block_inject_weight` [4, 8192] (camadas attn e mlp) e `mtp.fc_hidden`
//!    [2048, 2048], com entradas reais dos dumps P3/MTP e M = 1 (decode),
//!    M = 2..4 (verify), M = 13/64/156/256/512 (prefill);
//! 2. **determinismo**: duas execuções bit-idênticas;
//! 3. **GB/s** do GEMV [8192, 256] com M = 1 (cadeia sobre todas as matrizes
//!    `input_mix_weight_up` do pack), protocolo N = 3 processos / mediana, com
//!    µs por dispatch registrados;
//! 4. artefatos `compare_V4a.json`, `bench_V4a.json` e
//!    `ratchet_pending/V4a.json` (`V4a.dense_gemv_8192x256_us`, min).

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_dense::{self, DenseKernel, pipeline_cache};
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::read_npy_f32;
use model::mlx_emu::dense::{self, DenseMat};
use objc2_metal::MTLDevice;
use serde::Serialize;

// ---------------------------------------------------------------- casos

/// Matriz real do pack usada na paridade (shape conferida no teste).
const HC_DOWN: &str = "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down";
const HC_UP: &str = "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up";
const HC_INJECT: &str = "language_model.model.layers.0.attn_hyper_connection.block_inject_weight";
const HC_INJECT_MLP: &str =
    "language_model.model.layers.20.mlp_hyper_connection.block_inject_weight";
const MTP_FC_HIDDEN: &str = "mtp.fc_hidden";

/// Ativação real (linhas) e recorte de coluna usado como entrada.
const X_WIDENED: &str = "P3/layer_00_prefill_layer_in.npy";
const X_EMBED: &str = "P3/global_prefill_embed_out.npy";

/// Larguras de entrada (K) dos casos.
const K_WIDE: usize = 8192;
const K_NARROW: usize = 2048;

/// M testados: 1 (decode), 2..4 (verify), 13/64/156 (prefill curto), 256/512
/// (chunk de prefill do plano).
const ROWS_ALL: [usize; 9] = [1, 2, 3, 4, 13, 64, 156, 256, 512];
/// Linhas do dispatch encadeado do microbench de GB/s.
const BENCH_REPS: usize = 7;
const BENCH_WARMUP: usize = 2;
/// Processos independentes do protocolo de tempo (plano V1 §2).
const RUN_REPETITIONS: usize = 3;
/// Gate de banda do plano para a matriz 8192 x 256 (M = 1).
const GBPS_TARGET: f64 = 200.0;
const CHILD_ENV: &str = "LLMH_V4A_CHILD";
const REPETITION_ENV: &str = "LLMH_V4A_REPETITION";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V4A_CHILD_ARTIFACT";

#[derive(Debug, Clone, Copy)]
struct DenseCase {
    base: &'static str,
    /// Dump com as linhas de ativação (largura `k`).
    source: &'static str,
    /// Recorte de coluna: `x[i] = source[row][col_offset .. col_offset + k]`.
    col_offset: usize,
    k: usize,
}

const CASES: [DenseCase; 5] = [
    DenseCase {
        base: HC_DOWN,
        source: X_WIDENED,
        col_offset: 0,
        k: K_WIDE,
    },
    DenseCase {
        base: HC_UP,
        source: X_WIDENED,
        col_offset: 0,
        k: 256,
    },
    DenseCase {
        base: HC_INJECT,
        source: X_WIDENED,
        col_offset: 0,
        k: K_WIDE,
    },
    DenseCase {
        base: HC_INJECT_MLP,
        source: X_WIDENED,
        col_offset: 0,
        k: K_WIDE,
    },
    DenseCase {
        base: MTP_FC_HIDDEN,
        source: X_EMBED,
        col_offset: 0,
        k: K_NARROW,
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

// ------------------------------------------------------------- medição

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    protocol: ProtocolInfo,
    cases: Vec<CaseMeasurement>,
    gemv: GemvBench,
    determinism: DeterminismInfo,
    metrics: Metrics,
    runs: Vec<RunMeasurement>,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    reps_per_process: usize,
    warmups_per_process: usize,
    median_of: Vec<String>,
    on_ac_power: bool,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct CaseMeasurement {
    tensor: String,
    rows: usize,
    out: usize,
    input: usize,
    kernel: String,
    row: ParityRow,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct GemvBench {
    tensor: String,
    rows_per_threadgroup: usize,
    rows_per_threadgroup_sweep: Vec<RowsPerTgSweep>,
    out: usize,
    input: usize,
    matrices_per_chain: usize,
    bytes_per_chain: u64,
    reps: usize,
    us_per_dispatch_p50: f64,
    gbps_p50: f64,
    gbps_min: f64,
    gbps_single_tensor: f64,
    us_per_dispatch_single_tensor: f64,
    gbps_target: f64,
    pass: bool,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct RowsPerTgSweep {
    rows_per_tg: usize,
    us_per_dispatch_p50: f64,
    gbps_p50: f64,
}

#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct DeterminismInfo {
    case: String,
    runs: usize,
    bit_identical: bool,
    values: usize,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V4a.dense_gemv_8192x256_us")]
    dense_gemv_8192x256_us: f64,
    #[serde(rename = "V4a.dense_gemv_8192x256_gbps")]
    dense_gemv_8192x256_gbps: f64,
    #[serde(rename = "V4a.dense_parity_worst_mismatch_frac")]
    dense_parity_worst_mismatch_frac: f64,
    #[serde(rename = "V4a.dense_parity_cases")]
    dense_parity_cases: f64,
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

/// Medição de um processo (filho).
#[derive(Debug, Serialize, serde::Deserialize)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    cases: Vec<CaseMeasurement>,
    determinism: DeterminismInfo,
    gemv: GemvBench,
}

/// Lê o dump e devolve `(linhas, largura)`.
fn load_source(dumps: &Path, relative: &str, k: usize, col_offset: usize) -> Result<Vec<f32>> {
    let path = dumps.join(relative);
    let (values, shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[1] >= col_offset + k,
        "{} tem shape {shape:?}, esperado [.., >= {}]",
        path.display(),
        col_offset + k
    );
    let rows = shape[0];
    let mut sliced = Vec::with_capacity(rows * k);
    for row in 0..rows {
        let start = row * shape[1] + col_offset;
        sliced.extend_from_slice(&values[start..start + k]);
    }
    Ok(sliced)
}

/// Repete as linhas reais (de forma determinística) até `rows` linhas.
fn repeat_rows(source: &[f32], source_rows: usize, k: usize, rows: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * k);
    for m in 0..rows {
        let row = &source[(m % source_rows) * k..(m % source_rows + 1) * k];
        out.extend_from_slice(row);
    }
    out
}

fn kernel_name(kernel: DenseKernel) -> String {
    match kernel {
        DenseKernel::Gemv { bn } => format!("gemv_bn{bn}"),
        DenseKernel::Steel => "steel".to_string(),
        DenseKernel::SplitK {
            partitions,
            partition,
        } => {
            format!("splitk(p={partitions},part={partition})")
        }
    }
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
    println!("=== V4a processo {repetition} ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());

    let ctx = MetalContext::new()?;
    println!("device: {}", ctx.device.name().to_string());
    let cpu_pack = loader::Pack::open(&pack_dir)
        .with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    println!(
        "pack mapeado: {} arquivos, {} tensores, {} B",
        pack.files().len(),
        pack.tensors().len(),
        pack.mapped_bytes()
    );
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    let mut cases: Vec<CaseMeasurement> = Vec::new();
    for case in CASES {
        let weight = pack
            .tensor(&format!("{}.weight", case.base))
            .with_context(|| format!("tensor {}.weight ausente", case.base))?;
        ensure!(
            weight.shape.len() == 2 && weight.shape[1] == case.k,
            "{} tem shape {:?}, esperado [out, {}]",
            weight.name,
            weight.shape,
            case.k
        );
        let out = weight.shape[0];
        let oracle = DenseMat::from_pack(&cpu_pack, case.base)
            .with_context(|| format!("DenseMat sobre {}", case.base))?;
        ensure!(
            oracle.out() == out && oracle.input() == case.k,
            "DenseMat {}x{} não bate com o pack {}x{}",
            oracle.out(),
            oracle.input(),
            out,
            case.k
        );
        let source = load_source(&dumps, case.source, case.k, case.col_offset)?;
        let source_rows = source.len() / case.k;
        println!(
            "caso {}: [{}] entradas de {} ({source_rows} linhas)",
            case.base, case.k, case.source
        );

        for &rows in &ROWS_ALL {
            let x_values = repeat_rows(&source, source_rows, case.k, rows);
            let mut x_view = arena.alloc_f32(rows * case.k)?;
            x_view.fill_f32(&x_values);
            let y_view = arena.alloc_f32(rows * out)?;
            recorder.begin_step()?;
            let kernel = k_dense::matmul(&mut recorder, &x_view, weight, &y_view, rows)?;
            recorder.commit_and_wait()?;
            let reference = dense::matmul(&oracle, &x_values, rows);
            let row = compare(
                Tier::T0,
                "V4a.dense",
                format!(
                    "{} [{}] M={} ({})",
                    case.base,
                    out,
                    rows,
                    kernel_name(kernel)
                ),
                &reference,
                y_view.as_f32(),
            );
            println!(
                "paridade: {} tier={} mismatch_frac={:.3e} max_ulp_bf16={} rel_l2={:.3e} pass={}",
                row.tensor, row.tier, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
            );
            arena.reset();
            cases.push(CaseMeasurement {
                tensor: case.base.to_string(),
                rows,
                out,
                input: case.k,
                kernel: kernel_name(kernel),
                row,
            });
        }
    }
    ensure!(
        harness::all_pass(&cases.iter().map(|c| c.row.clone()).collect::<Vec<_>>()),
        "paridade fora de T0: {:?}",
        cases
            .iter()
            .filter(|c| !c.row.pass)
            .map(|c| c.row.clone())
            .collect::<Vec<_>>()
    );

    // ------------------------------------------------------ determinismo
    // Mesmo caso (M = 13, HC_DOWN) em dois buffers distintos: dois passes têm
    // de ser bit-idênticos.
    let det_case = CASES[0];
    let det_rows = 13usize;
    let weight = pack
        .tensor(&format!("{}.weight", det_case.base))
        .context("tensor do caso de determinismo ausente")?;
    let out = weight.shape[0];
    let source = load_source(&dumps, det_case.source, det_case.k, 0)?;
    let source_rows = source.len() / det_case.k;
    let x_values = repeat_rows(&source, source_rows, det_case.k, det_rows);
    let mut x_view = arena.alloc_f32(det_rows * det_case.k)?;
    x_view.fill_f32(&x_values);
    let mut y_a = arena.alloc_f32(det_rows * out)?;
    let mut y_b = arena.alloc_f32(det_rows * out)?;
    for target in [&mut y_a, &mut y_b] {
        recorder.begin_step()?;
        k_dense::matmul(&mut recorder, &x_view, weight, target, det_rows)?;
        recorder.commit_and_wait()?;
    }
    let differences = y_a
        .as_f32()
        .iter()
        .zip(y_b.as_f32())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let determinism = DeterminismInfo {
        case: format!(
            "{} [{out}, {k}] M={det_rows}",
            det_case.base,
            k = det_case.k
        ),
        runs: 2,
        bit_identical: differences == 0,
        values: y_a.as_f32().len(),
    };
    println!(
        "determinismo: {} diferenças de {} valores (bit-idêntico: {})",
        differences, determinism.values, determinism.bit_identical
    );
    ensure!(
        determinism.bit_identical,
        "duas execuções não são bit-idênticas"
    );
    arena.reset();

    // ------------------------------------------------------------ GB/s
    // Cadeia sobre todas as matrizes `input_mix_weight_up` do pack ([8192, 256],
    // 4 MiB cada): bytes lidos por dispatch = out*input*2 + input*4.
    let up_bases: Vec<String> = pack
        .tensor_names()
        .into_iter()
        .filter(|name| name.ends_with(".input_mix_weight_up.weight"))
        .map(|name| name.trim_end_matches(".weight").to_string())
        .collect();
    ensure!(
        !up_bases.is_empty(),
        "nenhuma matriz input_mix_weight_up no pack"
    );
    let up_weight = pack
        .tensor(&format!("{}.weight", up_bases[0]))
        .context("matriz up ausente")?;
    let (up_out, up_input) = (up_weight.shape[0], up_weight.shape[1]);
    ensure!(
        up_out == 8192 && up_input == 256,
        "matriz {up_out}x{up_input} não é a 8192x256 do plano"
    );
    let up_chain: Vec<&GpuTensor> = up_bases
        .iter()
        .map(|base| {
            pack.tensor(&format!("{base}.weight"))
                .with_context(|| format!("missing {base}.weight"))
        })
        .collect::<Result<_>>()?;
    let bytes_per_dispatch = (up_out * up_input * 2 + up_input * 4) as u64;
    let bytes_per_chain = bytes_per_dispatch * up_chain.len() as u64;

    let source_up = load_source(&dumps, X_WIDENED, 256, 0)?;
    let mut x_up = arena.alloc_f32(up_input)?;
    x_up.fill_f32(&source_up[..up_input]);
    let y_up = arena.alloc_f32(up_out)?;
    // Uma fatia de saída para toda a cadeia: o valor não interessa (o teste
    // cronometra), e todos os dispatches leem pesos distintos.
    let mut chain_out = arena.alloc_f32(up_out)?;
    let run_chain =
        |recorder: &mut Recorder<'_>, outputs: &mut gpu::arena::BufView| -> Result<f64> {
            recorder.begin_step()?;
            for weight in up_chain.iter() {
                k_dense::gemv(recorder, &x_up, weight, outputs, up_out, up_input)?;
            }
            recorder.commit_and_wait()?;
            recorder
                .gpu_seconds()
                .context("command buffer sem timestamps de GPU")
        };
    for _ in 0..BENCH_WARMUP {
        run_chain(&mut recorder, &mut chain_out)?;
    }
    let mut samples = Vec::with_capacity(BENCH_REPS);
    for _ in 0..BENCH_REPS {
        samples.push(run_chain(&mut recorder, &mut chain_out)?);
    }
    let chain_p50 = median(&samples);
    let us_per_dispatch = chain_p50 * 1e6 / up_chain.len() as f64;
    let gbps_samples: Vec<f64> = samples
        .iter()
        .map(|seconds| bytes_per_chain as f64 / *seconds / 1e9)
        .collect();
    let gbps_p50 = median(&gbps_samples);
    let gbps_min = gbps_samples.iter().copied().fold(f64::INFINITY, f64::min);

    // Varredura de `rows_per_tg` (A/B: agrupar linhas por threadgroup aumenta
    // os warps por SM sem mudar a aritmética de nenhuma linha).
    let mut sweep: Vec<(usize, f64, f64)> = Vec::new();
    for rows_per_tg in [1usize, 2, 4, 8] {
        let run = |recorder: &mut Recorder<'_>, outputs: &mut gpu::arena::BufView| -> Result<f64> {
            recorder.begin_step()?;
            for weight in up_chain.iter() {
                k_dense::gemv_with_rows(
                    recorder,
                    &x_up,
                    weight,
                    outputs,
                    up_out,
                    up_input,
                    rows_per_tg,
                )?;
            }
            recorder.commit_and_wait()?;
            recorder
                .gpu_seconds()
                .context("command buffer sem timestamps de GPU")
        };
        for _ in 0..BENCH_WARMUP {
            run(&mut recorder, &mut chain_out)?;
        }
        let mut sweep_samples = Vec::with_capacity(BENCH_REPS);
        for _ in 0..BENCH_REPS {
            sweep_samples.push(run(&mut recorder, &mut chain_out)?);
        }
        let sweep_p50 = median(&sweep_samples);
        sweep.push((
            rows_per_tg,
            sweep_p50 * 1e6 / up_chain.len() as f64,
            median(
                &sweep_samples
                    .iter()
                    .map(|seconds| bytes_per_chain as f64 / *seconds / 1e9)
                    .collect::<Vec<f64>>(),
            ),
        ));
    }
    for (rows_per_tg, us, gbps) in &sweep {
        println!("  rows_per_tg={rows_per_tg}: {us:.2} µs/dispatch, {gbps:.1} GB/s p50");
    }

    // Um único tensor repetido (cache-friendly): limite superior informativo.
    recorder.reset_stats();
    recorder.begin_step()?;
    for _ in 0..64 {
        k_dense::gemv(&mut recorder, &x_up, up_weight, &y_up, up_out, up_input)?;
    }
    recorder.commit_and_wait()?;
    let single_seconds = recorder
        .gpu_seconds()
        .context("command buffer sem timestamps de GPU")?
        / 64.0;
    let single_us = single_seconds * 1e6;
    let single_gbps = bytes_per_dispatch as f64 / single_seconds / 1e9;
    println!(
        "GEMV 8192x256 (M=1): cadeia de {} matrizes = {:.3} ms, {:.2} µs/dispatch, {gbps_p50:.1} GB/s p50 ({gbps_min:.1} mín.); 1 tensor x 64 = {single_us:.2} µs, {single_gbps:.1} GB/s",
        up_chain.len(),
        chain_p50 * 1000.0,
        us_per_dispatch
    );

    let gemv = GemvBench {
        tensor: HC_UP.to_string(),
        out: up_out,
        input: up_input,
        rows_per_threadgroup: k_dense::gemv_rows_per_threadgroup(up_out),
        rows_per_threadgroup_sweep: sweep
            .iter()
            .map(|(rows_per_tg, us, gbps)| RowsPerTgSweep {
                rows_per_tg: *rows_per_tg,
                us_per_dispatch_p50: *us,
                gbps_p50: *gbps,
            })
            .collect(),
        matrices_per_chain: up_chain.len(),
        bytes_per_chain,
        reps: BENCH_REPS,
        us_per_dispatch_p50: us_per_dispatch,
        gbps_p50,
        gbps_min,
        gbps_single_tensor: single_gbps,
        us_per_dispatch_single_tensor: single_us,
        gbps_target: GBPS_TARGET,
        pass: gbps_p50 >= GBPS_TARGET,
    };
    ensure!(
        gemv.pass,
        "GEMV [8192, 256] em {gbps_p50:.1} GB/s abaixo do alvo {GBPS_TARGET} GB/s"
    );

    println!(
        "processo {repetition}: PASS em {:.1}s",
        started.elapsed().as_secs_f64()
    );
    Ok(RunMeasurement {
        repetition,
        pass: true,
        cases,
        determinism,
        gemv,
    })
}

/// Processo filho: mede e devolve o resultado ao pai por JSON em /tmp.
fn run_child() -> Result<()> {
    let repetition = std::env::var(REPETITION_ENV)
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("caminho do artefato do filho ausente")?,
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
        let run_path = temporary.join(format!("llmh-v4a-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v4a_dense_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(REPETITION_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &run_path)
            .output()
            .with_context(|| format!("spawn V4a repetição {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V4a repetição {repetition} falhou com {}",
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
    let us_per_dispatch = pick(&|run| run.gemv.us_per_dispatch_p50);
    let gbps_p50 = pick(&|run| run.gemv.gbps_p50);
    let gbps_min = runs
        .iter()
        .map(|run| run.gemv.gbps_min)
        .fold(f64::NAN, f64::min);
    let determinism = &runs[0].determinism;
    let parity_rows: Vec<ParityRow> = runs
        .last()
        .context("sem medições")?
        .cases
        .iter()
        .map(|case| case.row.clone())
        .collect();
    let parity_count = parity_rows.len();
    let parity_pass = harness::all_pass(&parity_rows);
    let worst_mismatch = runs
        .iter()
        .flat_map(|run| run.cases.iter().map(|case| case.row.mismatch_frac))
        .fold(0.0f64, f64::max);
    let all_deterministic = runs.iter().all(|run| run.determinism.bit_identical);
    let gemv_pass = gbps_p50 >= GBPS_TARGET;
    let pass = parity_pass && all_deterministic && gemv_pass;

    println!(
        "=== V4a gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         paridade T0 : {} casos, pior mismatch_frac = {worst_mismatch:.3e} -> {}\n\
         determinismo: bit-idêntico = {}\n\
         GEMV 8192x256: {us_per_dispatch:.2} µs/dispatch, {gbps_p50:.1} GB/s p50 (alvo {GBPS_TARGET} GB/s)",
        parity_rows.len(),
        parity_pass,
        all_deterministic
    );
    ensure!(parity_pass, "paridade fora de T0 em algum caso");
    ensure!(all_deterministic, "determinismo violado em algum processo");
    ensure!(
        gemv_pass,
        "GEMV {gbps_p50:.1} GB/s abaixo do alvo {GBPS_TARGET} GB/s"
    );

    let pack_dir = pack_path()?;
    let ac = std::process::Command::new("pmset")
        .arg("-g")
        .arg("batt")
        .output()
        .ok()
        .map(|out| String::from_utf8_lossy(&out.stdout).contains("AC Power"))
        .unwrap_or(false);
    let on_ac = ac;
    let bench = BenchArtifact {
        test: "v4a_dense".to_string(),
        pack: repo_relative(&pack_dir),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            reps_per_process: BENCH_REPS,
            warmups_per_process: BENCH_WARMUP,
            median_of: vec![
                "gemv.us_per_dispatch_p50".to_string(),
                "gemv.gbps_p50".to_string(),
            ],
            on_ac_power: on_ac,
        },
        cases: runs.last().context("sem medições")?.cases.clone(),
        gemv: GemvBench {
            tensor: HC_UP.to_string(),
            out: 8192,
            input: 256,
            rows_per_threadgroup: k_dense::gemv_rows_per_threadgroup(8192),
            rows_per_threadgroup_sweep: runs[0].gemv.rows_per_threadgroup_sweep.clone(),
            matrices_per_chain: runs[0].gemv.matrices_per_chain,
            bytes_per_chain: runs[0].gemv.bytes_per_chain,
            reps: BENCH_REPS,
            us_per_dispatch_p50: us_per_dispatch,
            gbps_p50,
            gbps_min,
            gbps_single_tensor: pick(&|run| run.gemv.gbps_single_tensor),
            us_per_dispatch_single_tensor: pick(&|run| run.gemv.us_per_dispatch_single_tensor),
            gbps_target: GBPS_TARGET,
            pass: gemv_pass,
        },
        determinism: determinism.clone(),
        metrics: Metrics {
            dense_gemv_8192x256_us: us_per_dispatch,
            dense_gemv_8192x256_gbps: gbps_p50,
            dense_parity_worst_mismatch_frac: worst_mismatch,
            dense_parity_cases: parity_count as f64,
        },
        runs,
    };
    harness::write_json(artifact("bench_V4a.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V4a.json"),
        &CompareArtifact {
            test: "v4a_dense".to_string(),
            pass: parity_pass,
            rows: parity_rows,
        },
    )?;
    let bench_rel = repo_relative(&artifact("bench_V4a.json"));
    harness::write_json(
        artifact("ratchet_pending/V4a.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V4a.dense_gemv_8192x256_us".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V4a.dense_gemv_8192x256_us".to_string(),
                    ],
                    direction: "min".to_string(),
                    best: us_per_dispatch,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V4a.dense_gemv_8192x256_gbps".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V4a.dense_gemv_8192x256_gbps".to_string(),
                    ],
                    direction: "max".to_string(),
                    best: gbps_p50,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V4a.dense_parity_worst_mismatch_frac".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V4a.dense_parity_worst_mismatch_frac".to_string(),
                    ],
                    direction: "min".to_string(),
                    best: worst_mismatch,
                    eps: 0.0,
                },
            ],
        },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V4a.json").display(),
        artifact("bench_V4a.json").display(),
        artifact("ratchet_pending/V4a.json").display()
    );
    println!(
        "V4a gate: PASS (T0 em {} casos, determinismo bit-idêntico, GEMV [8192,256] {us_per_dispatch:.2} µs / {gbps_p50:.1} GB/s p50, AC={})",
        parity_count, on_ac
    );
    Ok(())
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v4a_dense_gate() {
    if std::env::var_os(CHILD_ENV).is_some() {
        if let Err(error) = run_child() {
            panic!("V4a gate FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
        panic!("V4a gate FAIL: {error:#}");
    }
}

#[test]
fn library_and_shapes_are_sane() {
    // Sem pack/GPU: valida as restrições de forma e as constantes.
    assert!(!gpu::k_dense::KERNEL_SOURCE.is_empty());
    assert_eq!(k_dense::STEEL_THREADS, 256);
    assert_eq!(
        k_dense::STEEL_BK % 16,
        0,
        "BK múltiplo de 16 (sobra primeiro)"
    );
    assert_eq!(k_dense::gemv_bn(256, 8192), 8);
    assert_eq!(k_dense::gemv_bn(8192, 256), 1);
    let kernel = k_dense::dense_kernel(1, 8192, 256);
    assert!(matches!(kernel, DenseKernel::Gemv { bn: 1 }));
    assert!(matches!(
        k_dense::dense_kernel(3, 256, 8192),
        DenseKernel::Steel
    ));
}
