//! V11a gate — sync/encode optimization (pre-resolved DecodePlan, concurrent
//! dispatch with DAG memory barriers, double-buffered prefill) + Emenda E3
//! qmv_wide q4 chain benchmark.
//!
//! Protocol (plan V1 §2 & §V11a):
//! - Bit-exact parity against V9 (`LegacySerial`) on P1 and P3 (prefill + 16
//!   decode steps), plus 2-run bit-identical determinism.
//! - Performance measured across N = 3 fresh processes (median), on AC power,
//!   under `/tmp/llmh-pack.lock`, with `--release`:
//!   - CPU encode per token <= 2.0 ms
//!   - GPU-idle per token (wall - GPU) <= 1.5 ms
//!   - decode >= 40.0 tok/s
//! - Emenda E3: V8a q4 8192x2048 chain (31 real matrices) measured with
//!   `Recorder::new_concurrent` (overlapping independent dispatches) and with
//!   serial baseline. Target M3/M1 >= 0.9; partial value recorded if V11b
//!   (bf16 activations) is still needed to close the gap.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::harness::{CompareArtifact, ParityRow, Tier, compare, write_json};
use gpu::k_qmv::{self, Qmat, qmv};
use gpu::k_qmv_wide::{self, bytes_per_dispatch, qmv_wide};
use gpu::metal_engine::{EncodeMode, MetalEngine};
use gpu::pack::GpuPack;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::engine_api::LmEngine;
use serde::{Deserialize, Serialize};

const REPETITIONS: usize = 3;
const DECODE_STEPS: usize = 64;
const AB_DECODE_STEPS: usize = 32;
const PARITY_DECODE_STEPS: usize = 16;

const MAX_ENCODE_CPU_MS_PER_TOKEN: f64 = 2.0;
const MAX_GPU_IDLE_MS_PER_TOKEN: f64 = 1.5;
const MIN_DECODE_TOK_S: f64 = 40.0;
const E3_TARGET_RATIO: f64 = 0.9;

const GROUP_SIZE: usize = 64;
const MTP_GROUP_SIZE: usize = 32;
const E3_WARMUP: usize = 2;
const E3_SAMPLES: usize = 15;

const TEST_NAME: &str = "v11a_bench_gate";
const CHILD_ENV: &str = "LLMH_V11A_BENCH_CHILD";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V11A_BENCH_ARTIFACT";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DecodeBreakdown {
    mode: String,
    decode_steps: usize,
    prefill_s: f64,
    prefill_tok_s_p3: f64,
    decode_s_total: f64,
    decode_tok_s: f64,
    wall_ms_per_token: f64,
    gpu_s_total: f64,
    gpu_ms_per_token: f64,
    gpu_idle_ms_per_token: f64,
    encode_only_ms_per_token: f64,
    host_prep_ms_per_token: f64,
    encode_cpu_ms_per_token: f64,
    encode_us_per_dispatch: f64,
    dispatches_per_token: usize,
    barriers_per_token: usize,
    one_command_buffer_per_token: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct E3ChainPair {
    encoder_mode: String,
    matrices: usize,
    wide_m3_gbps_p50: f64,
    base_m1_gbps_p50: f64,
    wide_over_base: f64,
    wide_ms_p50: f64,
    base_ms_p50: f64,
    wide_bytes_per_step: u64,
    base_bytes_per_step: u64,
    wide_chain_bit_identical: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunMeasurement {
    repetition: usize,
    prompt_tokens: usize,
    startup_s: f64,
    plan_dispatches_1pass: usize,
    plan_waves_1pass: usize,
    plan_barriers_1pass: usize,
    plan_dispatches_2pass: usize,
    v11a_concurrent: DecodeBreakdown,
    v11a_plan_serial: DecodeBreakdown,
    v9_legacy_serial: DecodeBreakdown,
    e3_concurrent: E3ChainPair,
    e3_serial: E3ChainPair,
    on_ac_power: bool,
    #[serde(default)]
    peak_rss_bytes: u64,
    #[serde(default)]
    peak_rss_gb: f64,
}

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

fn artifact_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/tasks/TASK-003-artifacts")
}

fn compare_path() -> PathBuf {
    artifact_root().join("compare_V11a.json")
}

fn bench_path() -> PathBuf {
    artifact_root().join("bench_V11a.json")
}

fn pending_path() -> PathBuf {
    artifact_root().join("ratchet_pending/V11a.json")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must contain non-empty 1D ids",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token {id} does not fit u32")))
        .collect()
}

fn dump_rows(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[0] >= rows && shape[1] >= columns,
        "{}: shape {:?}, need at least [{rows}, {columns}]",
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

fn greedy_token(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "cannot sample empty logits");
    let mut best = 0usize;
    for index in 1..logits.len() {
        if logits[index] > logits[best] {
            best = index;
        }
    }
    u32::try_from(best).context("greedy token does not fit u32")
}

fn on_ac_power() -> Result<bool> {
    let output = Command::new("pmset")
        .arg("-g")
        .arg("batt")
        .output()
        .context("run pmset -g batt")?;
    ensure!(output.status.success(), "pmset -g batt failed");
    Ok(String::from_utf8_lossy(&output.stdout).contains("AC Power"))
}

fn median(values: impl IntoIterator<Item = f64>) -> Result<f64> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    ensure!(!values.is_empty(), "median requires at least one value");
    ensure!(values.iter().all(|value| value.is_finite()));
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        Ok((values[middle - 1] + values[middle]) / 2.0)
    } else {
        Ok(values[middle])
    }
}

fn parse_peak_rss(stderr: &str) -> Result<u64> {
    for line in stderr.lines() {
        let line = line.trim();
        if line.ends_with("maximum resident set size")
            && let Some(value) = line.split_whitespace().next()
        {
            return value
                .parse::<u64>()
                .with_context(|| format!("invalid RSS line: {line}"));
        }
    }
    bail!("/usr/bin/time -l did not report maximum resident set size")
}

fn measure_mode(
    engine: &mut MetalEngine,
    ids: &[u32],
    mode: EncodeMode,
    mode_label: &str,
    decode_steps: usize,
) -> Result<DecodeBreakdown> {
    engine.set_encode_mode(mode);
    let prefill_started = Instant::now();
    let mut logits = engine.prefill(ids)?;
    let prefill_s = prefill_started.elapsed().as_secs_f64();
    ensure!(logits.len() == engine.vocab());
    ensure!(engine.last_stats().command_buffers == 1);

    // Warmup decode outside timed region.
    let warmup_token = greedy_token(&logits)?;
    logits = engine.decode(warmup_token)?;
    ensure!(engine.last_stats().command_buffers == 1);

    let mut generated = Vec::with_capacity(decode_steps);
    let mut decode_s_total = 0.0;
    let mut gpu_s_total = 0.0;
    let mut encode_only_ns_total = 0u128;
    let mut encode_pure_ns_total = 0u128;
    let mut host_prep_ns_total = 0u128;
    let mut dispatches_total = 0usize;
    let mut barriers_last = 0usize;
    let mut dispatches_last = 0usize;
    let mut one_command_buffer_per_token = true;

    for _ in 0..decode_steps {
        let token = greedy_token(&logits)?;
        generated.push(token);
        let started = Instant::now();
        logits = engine.decode(token)?;
        decode_s_total += started.elapsed().as_secs_f64();
        ensure!(logits.len() == engine.vocab());
        let stats = engine.last_stats();
        one_command_buffer_per_token &= stats.command_buffers == 1;
        gpu_s_total += engine.last_gpu_seconds().unwrap_or(0.0);
        encode_pure_ns_total += stats.encode_ns;
        encode_only_ns_total += stats.encode_ns + stats.end_encoding_ns;
        host_prep_ns_total += engine.last_host_prep_ns();
        dispatches_total += stats.dispatches;
        dispatches_last = stats.dispatches;
        barriers_last = stats.barriers;
    }
    std::hint::black_box(&logits);
    std::hint::black_box(&generated);

    ensure!(decode_s_total.is_finite() && decode_s_total > 0.0);
    ensure!(gpu_s_total.is_finite() && gpu_s_total > 0.0);
    ensure!(
        one_command_buffer_per_token,
        "{mode_label}: a decode step used multiple command buffers"
    );

    let steps = decode_steps as f64;
    let wall_ms_per_token = decode_s_total * 1000.0 / steps;
    let gpu_ms_per_token = gpu_s_total * 1000.0 / steps;
    let gpu_idle_ms_per_token = wall_ms_per_token - gpu_ms_per_token;
    let encode_only_ms_per_token = encode_only_ns_total as f64 / 1_000_000.0 / steps;
    let host_prep_ms_per_token = host_prep_ns_total as f64 / 1_000_000.0 / steps;
    let encode_cpu_ms_per_token = encode_only_ms_per_token + host_prep_ms_per_token;
    let encode_us_per_dispatch = if dispatches_total == 0 {
        0.0
    } else {
        encode_pure_ns_total as f64 / dispatches_total as f64 / 1000.0
    };

    Ok(DecodeBreakdown {
        mode: mode_label.to_string(),
        decode_steps,
        prefill_s,
        prefill_tok_s_p3: ids.len() as f64 / prefill_s,
        decode_s_total,
        decode_tok_s: steps / decode_s_total,
        wall_ms_per_token,
        gpu_s_total,
        gpu_ms_per_token,
        gpu_idle_ms_per_token,
        encode_only_ms_per_token,
        host_prep_ms_per_token,
        encode_cpu_ms_per_token,
        encode_us_per_dispatch,
        dispatches_per_token: dispatches_last,
        barriers_per_token: barriers_last,
        one_command_buffer_per_token,
    })
}

// ------------------------------------------------ Emenda E3 (V8a q4 chain)

fn real_q4_chain(pack: &GpuPack) -> Result<Vec<Qmat>> {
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
    ensure!(
        chain.len() >= 30,
        "E3 chain has only {} matrices",
        chain.len()
    );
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
        if wide {
            qmv_wide(recorder, mat, x, y, rows)?;
        } else {
            qmv(recorder, mat, x, y)?;
        }
    }
    recorder.commit_and_wait()?;
    recorder
        .gpu_seconds()
        .context("E3 chain missing GPU timestamps")
}

fn measure_e3_chain(
    ctx: &MetalContext,
    pack: &GpuPack,
    dumps: &Path,
    concurrent: bool,
) -> Result<E3ChainPair> {
    let wide_pipelines = k_qmv_wide::pipeline_cache(ctx)?;
    let base_pipelines = k_qmv::pipeline_cache(ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut wide_recorder = if concurrent {
        Recorder::new_concurrent(ctx, &wide_pipelines)
    } else {
        Recorder::new(ctx, &wide_pipelines)
    };
    let mut base_recorder = if concurrent {
        Recorder::new_concurrent(ctx, &base_pipelines)
    } else {
        Recorder::new(ctx, &base_pipelines)
    };
    wide_recorder.set_unretained_references(true);
    base_recorder.set_unretained_references(true);

    let chain = real_q4_chain(pack)?;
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

    let wide_bytes: u64 = chain
        .iter()
        .map(|mat| bytes_per_dispatch(mat, 3) as u64)
        .sum();
    let base_bytes: u64 = chain
        .iter()
        .map(|mat| mat.bytes_per_dispatch() as u64)
        .sum();

    for _ in 0..E3_WARMUP {
        chain_once(&mut wide_recorder, &chain, &x_view, &wide_y_a, 3, true)?;
    }
    let mut wide_samples = Vec::with_capacity(E3_SAMPLES);
    for _ in 0..E3_SAMPLES {
        wide_samples.push(chain_once(
            &mut wide_recorder,
            &chain,
            &x_view,
            &wide_y_a,
            3,
            true,
        )?);
    }

    for _ in 0..E3_WARMUP {
        chain_once(&mut base_recorder, &chain, &x_view, &base_y, 1, false)?;
    }
    let mut base_samples = Vec::with_capacity(E3_SAMPLES);
    for _ in 0..E3_SAMPLES {
        base_samples.push(chain_once(
            &mut base_recorder,
            &chain,
            &x_view,
            &base_y,
            1,
            false,
        )?);
    }

    // Determinism check on the wide chain.
    chain_once(&mut wide_recorder, &chain, &x_view, &wide_y_b, 3, true)?;
    let diffs: usize = wide_y_a
        .iter()
        .zip(&wide_y_b)
        .map(|(a, b)| {
            a.as_f32()
                .iter()
                .zip(b.as_f32())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        })
        .sum();
    let wide_chain_bit_identical = diffs == 0;
    ensure!(
        wide_chain_bit_identical,
        "E3 wide chain ({}) is not bit-identical ({diffs} diffs)",
        if concurrent { "concurrent" } else { "serial" }
    );

    let wide_s = median(wide_samples)?;
    let base_s = median(base_samples)?;
    let wide_gbps = wide_bytes as f64 / wide_s / 1e9;
    let base_gbps = base_bytes as f64 / base_s / 1e9;
    Ok(E3ChainPair {
        encoder_mode: if concurrent {
            "concurrent".to_string()
        } else {
            "serial".to_string()
        },
        matrices: chain.len(),
        wide_m3_gbps_p50: wide_gbps,
        base_m1_gbps_p50: base_gbps,
        wide_over_base: wide_gbps / base_gbps,
        wide_ms_p50: wide_s * 1000.0,
        base_ms_p50: base_s * 1000.0,
        wide_bytes_per_step: wide_bytes,
        base_bytes_per_step: base_bytes,
        wide_chain_bit_identical,
    })
}

// ------------------------------------------------ Bit-exact parity vs V9

fn run_bit_exact_parity() -> Result<CompareArtifact> {
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let p1_ids = read_ids(&dumps.join("P1/ids.npy"))?;
    let p3_ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let mut engine = MetalEngine::open(&pack)?;

    let mut rows: Vec<ParityRow> = Vec::new();

    // 1. P1: LegacySerial vs PlanSerial vs PlanConcurrent (bit-identical T0).
    engine.set_encode_mode(EncodeMode::LegacySerial);
    let p1_legacy = engine.prefill(&p1_ids)?;
    engine.set_encode_mode(EncodeMode::PlanSerial);
    let p1_plan_serial = engine.prefill(&p1_ids)?;
    engine.set_encode_mode(EncodeMode::PlanConcurrent);
    let p1_plan_conc = engine.prefill(&p1_ids)?;

    let row_p1_ser = compare(
        Tier::T0,
        "V11a.parity.P1_plan_serial_vs_v9",
        "P1_logits",
        &p1_legacy,
        &p1_plan_serial,
    );
    let row_p1_conc = compare(
        Tier::T0,
        "V11a.parity.P1_plan_concurrent_vs_v9",
        "P1_logits",
        &p1_legacy,
        &p1_plan_conc,
    );
    ensure!(
        row_p1_ser.pass,
        "P1 PlanSerial diverged from V9: {row_p1_ser:?}"
    );
    ensure!(
        row_p1_conc.pass,
        "P1 PlanConcurrent diverged from V9: {row_p1_conc:?}"
    );
    rows.push(row_p1_ser);
    rows.push(row_p1_conc);

    // 2. P3 (156 tokens) + 16 greedy decodes: LegacySerial vs PlanConcurrent
    //    (exercises double-buffered prefill + concurrent decode!).
    engine.set_encode_mode(EncodeMode::LegacySerial);
    let p3_prefill_legacy = engine.prefill(&p3_ids)?;
    let mut legacy_decode_logits = Vec::with_capacity(PARITY_DECODE_STEPS * engine.vocab());
    let mut legacy_tokens = Vec::with_capacity(PARITY_DECODE_STEPS);
    let mut cur = p3_prefill_legacy.clone();
    for _ in 0..PARITY_DECODE_STEPS {
        let tok = greedy_token(&cur)?;
        legacy_tokens.push(tok);
        cur = engine.decode(tok)?;
        legacy_decode_logits.extend_from_slice(&cur);
    }

    engine.set_encode_mode(EncodeMode::PlanConcurrent);
    let p3_prefill_conc = engine.prefill(&p3_ids)?;
    let mut conc_decode_logits = Vec::with_capacity(PARITY_DECODE_STEPS * engine.vocab());
    let mut conc_tokens = Vec::with_capacity(PARITY_DECODE_STEPS);
    let mut cur = p3_prefill_conc.clone();
    for _ in 0..PARITY_DECODE_STEPS {
        let tok = greedy_token(&cur)?;
        conc_tokens.push(tok);
        cur = engine.decode(tok)?;
        conc_decode_logits.extend_from_slice(&cur);
    }

    // Second run of PlanConcurrent to confirm bit-exact determinism.
    let p3_prefill_conc_b = engine.prefill(&p3_ids)?;
    let mut cur_b = p3_prefill_conc_b.clone();
    let mut conc_decode_logits_b = Vec::with_capacity(PARITY_DECODE_STEPS * engine.vocab());
    for _ in 0..PARITY_DECODE_STEPS {
        let tok = greedy_token(&cur_b)?;
        cur_b = engine.decode(tok)?;
        conc_decode_logits_b.extend_from_slice(&cur_b);
    }

    let row_p3_prefill = compare(
        Tier::T0,
        "V11a.parity.P3_double_buffered_prefill_vs_v9",
        "P3_last_prefill_logits",
        &p3_prefill_legacy,
        &p3_prefill_conc,
    );
    let row_p3_decode = compare(
        Tier::T0,
        "V11a.parity.P3_decode16_concurrent_vs_v9",
        "P3_decode_16_logits",
        &legacy_decode_logits,
        &conc_decode_logits,
    );
    let row_p3_det = compare(
        Tier::T0,
        "V11a.determinism.P3_decode16_concurrent",
        "P3_decode_16_runA_vs_runB",
        &conc_decode_logits,
        &conc_decode_logits_b,
    );
    ensure!(
        legacy_tokens == conc_tokens,
        "greedy tokens diverged: V9={legacy_tokens:?} V11a={conc_tokens:?}"
    );
    ensure!(
        row_p3_prefill.pass,
        "P3 double-buffered prefill diverged from V9: {row_p3_prefill:?}"
    );
    ensure!(
        row_p3_decode.pass,
        "P3 decode16 concurrent diverged from V9: {row_p3_decode:?}"
    );
    ensure!(
        row_p3_det.pass,
        "P3 decode16 concurrent is non-deterministic: {row_p3_det:?}"
    );
    rows.push(row_p3_prefill);
    rows.push(row_p3_decode);
    rows.push(row_p3_det);

    for row in &rows {
        println!("{}", serde_json::to_string(row)?);
    }

    let pass = rows.iter().all(|row| row.pass);
    Ok(CompareArtifact {
        test: "V11a".to_string(),
        pass,
        rows,
    })
}

// ------------------------------------------------ Child & Parent orchestration

fn run_child() -> Result<()> {
    let repetition = std::env::var(CHILD_ENV)
        .context("child repetition is missing")?
        .parse::<usize>()
        .context("child repetition is not an integer")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("child artifact path is missing")?,
    );
    let ac = on_ac_power()?;
    ensure!(ac, "V11a performance metrics must be measured on AC power");
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;

    let startup_started = Instant::now();
    let mut engine = MetalEngine::open(&pack_dir)?;
    let startup_s = startup_started.elapsed().as_secs_f64();
    let summary = engine.plan_summary().context("DecodePlan missing")?;

    let v11a_concurrent = measure_mode(
        &mut engine,
        &ids,
        EncodeMode::PlanConcurrent,
        "plan_concurrent",
        DECODE_STEPS,
    )?;
    let v11a_plan_serial = measure_mode(
        &mut engine,
        &ids,
        EncodeMode::PlanSerial,
        "plan_serial",
        AB_DECODE_STEPS,
    )?;
    let v9_legacy_serial = measure_mode(
        &mut engine,
        &ids,
        EncodeMode::LegacySerial,
        "legacy_serial",
        AB_DECODE_STEPS,
    )?;

    // Drop the engine before running E3 so GPU memory/caches are clean.
    drop(engine);

    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let e3_concurrent = measure_e3_chain(&ctx, &gpu_pack, &dumps, true)?;
    let e3_serial = measure_e3_chain(&ctx, &gpu_pack, &dumps, false)?;

    let measurement = RunMeasurement {
        repetition,
        prompt_tokens: ids.len(),
        startup_s,
        plan_dispatches_1pass: summary.dispatches_1pass,
        plan_waves_1pass: summary.waves_1pass,
        plan_barriers_1pass: summary.barriers_1pass,
        plan_dispatches_2pass: summary.dispatches_2pass,
        v11a_concurrent,
        v11a_plan_serial,
        v9_legacy_serial,
        e3_concurrent,
        e3_serial,
        on_ac_power: ac,
        peak_rss_bytes: 0,
        peak_rss_gb: 0.0,
    };
    write_json(&output, &measurement)?;
    println!("V11A_RUN {}", serde_json::to_string(&measurement)?);
    Ok(())
}

fn pending_metric(name: &str, direction: &str, best: f64) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "file": "docs/tasks/TASK-003-artifacts/bench_V11a.json",
        "kind": "path",
        "path": ["metrics", name],
        "direction": direction,
        "best": best,
        "eps": 0.0,
    })
}

fn run_parent() -> Result<()> {
    ensure!(on_ac_power()?, "V11a benchmark requires AC power");

    println!("=== V11a bit-exact parity vs V9 ===");
    let compare_artifact = run_bit_exact_parity()?;
    write_json(compare_path(), &compare_artifact)?;
    ensure!(compare_artifact.pass, "V11a parity against V9 failed");

    let executable = std::env::current_exe().context("locate V11a bench executable")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(REPETITIONS);

    for repetition in 0..REPETITIONS {
        let run_path = temporary.join(format!("llmh-v11a-bench-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new("/usr/bin/time")
            .arg("-l")
            .arg(&executable)
            .arg(TEST_NAME)
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &run_path)
            .output()
            .with_context(|| format!("spawn V11a bench repetition {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V11a bench child {repetition} failed: {}",
            output.status
        );
        let peak_rss_bytes = parse_peak_rss(&stderr)?;
        let mut measurement: RunMeasurement = serde_json::from_slice(
            &std::fs::read(&run_path).with_context(|| format!("read {}", run_path.display()))?,
        )?;
        std::fs::remove_file(&run_path)?;
        ensure!(measurement.repetition == repetition);
        measurement.peak_rss_bytes = peak_rss_bytes;
        measurement.peak_rss_gb = peak_rss_bytes as f64 / 1e9;
        runs.push(measurement);
    }

    // Medians across N=3 processes.
    let decode_tok_s = median(runs.iter().map(|r| r.v11a_concurrent.decode_tok_s))?;
    let wall_ms = median(runs.iter().map(|r| r.v11a_concurrent.wall_ms_per_token))?;
    let gpu_ms = median(runs.iter().map(|r| r.v11a_concurrent.gpu_ms_per_token))?;
    let gpu_idle_ms = median(runs.iter().map(|r| r.v11a_concurrent.gpu_idle_ms_per_token))?;
    let encode_cpu_ms = median(
        runs.iter()
            .map(|r| r.v11a_concurrent.encode_cpu_ms_per_token),
    )?;
    let encode_only_ms = median(
        runs.iter()
            .map(|r| r.v11a_concurrent.encode_only_ms_per_token),
    )?;
    let host_prep_ms = median(
        runs.iter()
            .map(|r| r.v11a_concurrent.host_prep_ms_per_token),
    )?;
    let encode_us_per_dispatch = median(
        runs.iter()
            .map(|r| r.v11a_concurrent.encode_us_per_dispatch),
    )?;
    let prefill_tok_s = median(runs.iter().map(|r| r.v11a_concurrent.prefill_tok_s_p3))?;
    let startup_s = median(runs.iter().map(|r| r.startup_s))?;
    let peak_rss_gb = median(runs.iter().map(|r| r.peak_rss_gb))?;

    let plan_serial_tok_s = median(runs.iter().map(|r| r.v11a_plan_serial.decode_tok_s))?;
    let plan_serial_encode_ms = median(
        runs.iter()
            .map(|r| r.v11a_plan_serial.encode_cpu_ms_per_token),
    )?;
    let legacy_tok_s = median(runs.iter().map(|r| r.v9_legacy_serial.decode_tok_s))?;
    let legacy_encode_ms = median(
        runs.iter()
            .map(|r| r.v9_legacy_serial.encode_cpu_ms_per_token),
    )?;
    let legacy_gpu_idle_ms = median(
        runs.iter()
            .map(|r| r.v9_legacy_serial.gpu_idle_ms_per_token),
    )?;
    let legacy_prefill_tok_s = median(runs.iter().map(|r| r.v9_legacy_serial.prefill_tok_s_p3))?;

    let e3_conc_wide_gbps = median(runs.iter().map(|r| r.e3_concurrent.wide_m3_gbps_p50))?;
    let e3_conc_base_gbps = median(runs.iter().map(|r| r.e3_concurrent.base_m1_gbps_p50))?;
    let e3_conc_ratio = median(runs.iter().map(|r| r.e3_concurrent.wide_over_base))?;
    let e3_ser_wide_gbps = median(runs.iter().map(|r| r.e3_serial.wide_m3_gbps_p50))?;
    let e3_ser_base_gbps = median(runs.iter().map(|r| r.e3_serial.base_m1_gbps_p50))?;
    let e3_ser_ratio = median(runs.iter().map(|r| r.e3_serial.wide_over_base))?;

    let encode_pass = encode_cpu_ms <= MAX_ENCODE_CPU_MS_PER_TOKEN;
    let gpu_idle_pass = gpu_idle_ms <= MAX_GPU_IDLE_MS_PER_TOKEN;
    let decode_pass = decode_tok_s >= MIN_DECODE_TOK_S;
    let e3_target_met = e3_conc_ratio >= E3_TARGET_RATIO;
    let one_cb = runs
        .iter()
        .all(|r| r.v11a_concurrent.one_command_buffer_per_token);
    let pass = compare_artifact.pass && one_cb && encode_pass && gpu_idle_pass && decode_pass;

    let document = serde_json::json!({
        "test": "v11a_bench",
        "kind": "performance_benchmark",
        "pass": pass,
        "protocol": {
            "repetitions": REPETITIONS,
            "aggregate": "median",
            "prompt": "P3",
            "prompt_tokens": 156,
            "decode_steps": DECODE_STEPS,
            "ab_decode_steps": AB_DECODE_STEPS,
            "warmup_decode_steps": 1,
            "fresh_process_per_run": true,
            "selection_outside_timed_region": true,
            "pack_lock": "/tmp/llmh-pack.lock",
            "on_ac_power": true,
        },
        "correctness_source": "docs/tasks/TASK-003-artifacts/compare_V11a.json",
        "plan": {
            "dispatches_1pass": runs[0].plan_dispatches_1pass,
            "waves_1pass": runs[0].plan_waves_1pass,
            "barriers_1pass": runs[0].plan_barriers_1pass,
            "dispatches_2pass": runs[0].plan_dispatches_2pass,
        },
        "summary": {
            "v11a_concurrent": {
                "decode_tok_s": decode_tok_s,
                "wall_ms_per_token": wall_ms,
                "gpu_ms_per_token": gpu_ms,
                "gpu_idle_ms_per_token": gpu_idle_ms,
                "encode_cpu_ms_per_token": encode_cpu_ms,
                "encode_only_ms_per_token": encode_only_ms,
                "host_prep_ms_per_token": host_prep_ms,
                "encode_us_per_dispatch": encode_us_per_dispatch,
                "prefill_tok_s_p3": prefill_tok_s,
                "startup_s": startup_s,
                "peak_rss_gb": peak_rss_gb,
            },
            "v11a_plan_serial": {
                "decode_tok_s": plan_serial_tok_s,
                "encode_cpu_ms_per_token": plan_serial_encode_ms,
            },
            "v9_legacy_serial": {
                "decode_tok_s": legacy_tok_s,
                "encode_cpu_ms_per_token": legacy_encode_ms,
                "gpu_idle_ms_per_token": legacy_gpu_idle_ms,
                "prefill_tok_s_p3": legacy_prefill_tok_s,
            },
            "emenda_e3_q4_chain": {
                "concurrent_wide_m3_gbps": e3_conc_wide_gbps,
                "concurrent_base_m1_gbps": e3_conc_base_gbps,
                "concurrent_m3_over_m1": e3_conc_ratio,
                "serial_wide_m3_gbps": e3_ser_wide_gbps,
                "serial_base_m1_gbps": e3_ser_base_gbps,
                "serial_m3_over_m1": e3_ser_ratio,
                "target": E3_TARGET_RATIO,
                "target_met": e3_target_met,
            }
        },
        "metrics": {
            "V11a.host_overhead_ms_per_token": gpu_idle_ms,
            "V11a.encode_cpu_ms_per_token": encode_cpu_ms,
            "V11a.encode_us_per_dispatch": encode_us_per_dispatch,
            "V9.metal.decode_tok_s": decode_tok_s,
            "V11a.e3_q4_chain_m3_over_m1_concurrent": e3_conc_ratio,
            "V11a.e3_q4_chain_wide_m3_gbps_concurrent": e3_conc_wide_gbps,
        },
        "thresholds": {
            "encode_cpu_ms_per_token_max": MAX_ENCODE_CPU_MS_PER_TOKEN,
            "gpu_idle_ms_per_token_max": MAX_GPU_IDLE_MS_PER_TOKEN,
            "decode_tok_s_min": MIN_DECODE_TOK_S,
            "e3_q4_ratio_target": E3_TARGET_RATIO,
            "encode_pass": encode_pass,
            "gpu_idle_pass": gpu_idle_pass,
            "decode_pass": decode_pass,
            "e3_target_met": e3_target_met,
        },
        "runs": runs,
    });
    write_json(bench_path(), &document)?;

    let pending = serde_json::json!({
        "metrics": [
            pending_metric("V11a.host_overhead_ms_per_token", "min", gpu_idle_ms),
            pending_metric("V9.metal.decode_tok_s", "max", decode_tok_s),
        ]
    });
    write_json(pending_path(), &pending)?;

    println!("=== V11a bench (N={REPETITIONS} processes, median) ===");
    println!(
        "plan: {} dispatches -> {} waves ({} barriers), 2pass={} dispatches",
        runs[0].plan_dispatches_1pass,
        runs[0].plan_waves_1pass,
        runs[0].plan_barriers_1pass,
        runs[0].plan_dispatches_2pass
    );
    println!(
        "V11a PlanConcurrent: decode={decode_tok_s:.3} tok/s (min {MIN_DECODE_TOK_S}), wall={wall_ms:.3} ms, gpu={gpu_ms:.3} ms, gpu-idle={gpu_idle_ms:.3} ms (max {MAX_GPU_IDLE_MS_PER_TOKEN}), encode_cpu={encode_cpu_ms:.3} ms [encode={encode_only_ms:.3} + prep={host_prep_ms:.3}] ({encode_us_per_dispatch:.3} us/dispatch, max {MAX_ENCODE_CPU_MS_PER_TOKEN} ms), prefill_p3={prefill_tok_s:.2} tok/s, startup={startup_s:.3}s, RSS={peak_rss_gb:.3}GB"
    );
    println!(
        "V11a PlanSerial:     decode={plan_serial_tok_s:.3} tok/s, encode_cpu={plan_serial_encode_ms:.3} ms"
    );
    println!(
        "V9   LegacySerial:   decode={legacy_tok_s:.3} tok/s, encode_cpu={legacy_encode_ms:.3} ms, gpu-idle={legacy_gpu_idle_ms:.3} ms, prefill_p3={legacy_prefill_tok_s:.2} tok/s"
    );
    println!(
        "Emenda E3 q4 chain:  concurrent M3={e3_conc_wide_gbps:.1} / M1={e3_conc_base_gbps:.1} GB/s -> ratio={e3_conc_ratio:.3} (target {E3_TARGET_RATIO}, met={e3_target_met}); serial M3={e3_ser_wide_gbps:.1} / M1={e3_ser_base_gbps:.1} -> ratio={e3_ser_ratio:.3}"
    );
    println!(
        "artifacts: {} / {} / {}",
        compare_path().display(),
        bench_path().display(),
        pending_path().display()
    );
    ensure!(
        pass,
        "V11a gate failed: encode_pass={encode_pass} ({encode_cpu_ms:.3} ms), gpu_idle_pass={gpu_idle_pass} ({gpu_idle_ms:.3} ms), decode_pass={decode_pass} ({decode_tok_s:.3} tok/s)"
    );
    println!("V11a bench gate: PASS");
    Ok(())
}

#[test]
fn v11a_thresholds_match_plan() {
    assert_eq!(MAX_ENCODE_CPU_MS_PER_TOKEN, 2.0);
    assert_eq!(MAX_GPU_IDLE_MS_PER_TOKEN, 1.5);
    assert_eq!(MIN_DECODE_TOK_S, 40.0);
    assert_eq!(E3_TARGET_RATIO, 0.9);
    assert_eq!(REPETITIONS, 3);
    assert_eq!(DECODE_STEPS, 64);
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps, idle AC machine and pack lock"]
fn v11a_bench_gate() -> Result<()> {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_child()
    } else {
        run_parent()
    }
}
