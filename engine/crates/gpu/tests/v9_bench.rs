#![cfg(target_os = "macos")]
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use gpu::harness::{BenchGuard, bench_guard, write_json};
use gpu::metal_engine::MetalEngine;
use harness_io::npy::read_npy_i64;
use model::engine_api::LmEngine;
use serde::{Deserialize, Serialize};

const REPETITIONS: usize = 3;
/// IDXv (owner decision 2026-12-17, item 3): `V9.metal.startup_s` is judged on
/// a median of N >= 7 fresh processes. `LLMH_V9_REPETITIONS` raises N (never
/// below the protocol's 3); the other metrics keep the same median rule.
const REPETITIONS_ENV: &str = "LLMH_V9_REPETITIONS";

fn repetitions() -> usize {
    std::env::var(REPETITIONS_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(REPETITIONS, |n| n.max(REPETITIONS))
}
const DECODE_STEPS: usize = 64;
const MIN_DECODE_TOK_S: f64 = 20.0;
const TEST_NAME: &str = "v9_bench_gate";
const CHILD_ENV: &str = "LLMH_V9_BENCH_CHILD";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V9_BENCH_ARTIFACT";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunMeasurement {
    repetition: usize,
    prompt_tokens: usize,
    startup_s: f64,
    /// IDXv2: `MetalContext::new` alone (driver-bound, informative).
    #[serde(default)]
    ctx_new_s: f64,
    /// IDXv2 (owner decision 2026-12-17, item 2): `MetalEngine::open` without
    /// `MetalContext::new` (`open_with_context`). Blocking metric.
    #[serde(default)]
    open_excl_ctx_s: f64,
    prefill_s: f64,
    prefill_tok_s_p3: f64,
    warmup_decode_s: f64,
    decode_steps: usize,
    decode_s_total: f64,
    decode_tok_s: f64,
    gpu_s_total: f64,
    dispatches_last_token: usize,
    one_command_buffer_per_token: bool,
    on_ac_power: bool,
    bench_guard: BenchGuard,
    #[serde(default)]
    peak_rss_bytes: u64,
    #[serde(default)]
    peak_rss_gb: f64,
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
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
    artifact_root().join("compare_V9.json")
}

fn bench_path() -> PathBuf {
    artifact_root().join("bench_V9.json")
}

fn pending_path() -> PathBuf {
    artifact_root().join("ratchet_pending/V9.json")
}

fn read_p3_ids() -> Result<Vec<u32>> {
    let path = dumps_path()?.join("P3/ids.npy");
    let (ids, shape) = read_npy_i64(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && ids.len() == 156,
        "{} must contain P3 [156]",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token {id} does not fit u32")))
        .collect()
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

fn run_child() -> Result<()> {
    let repetition = std::env::var(CHILD_ENV)
        .context("child repetition is missing")?
        .parse::<usize>()
        .context("child repetition is not an integer")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("child artifact path is missing")?,
    );
    let guard = bench_guard()?;
    let ac = guard.is_ac();
    let ids = read_p3_ids()?;

    // `MetalEngine::open` == `MetalContext::new` + `open_with_context`; the
    // two stages are timed separately and `startup_s` is their sum (same
    // region as before IDXv2).
    let pack = pack_path()?;
    let ctx_started = Instant::now();
    let ctx = gpu::MetalContext::new()?;
    let ctx_new_s = ctx_started.elapsed().as_secs_f64();
    let open_started = Instant::now();
    let mut engine = MetalEngine::open_with_context(ctx, &pack)?;
    let open_excl_ctx_s = open_started.elapsed().as_secs_f64();
    let startup_s = ctx_new_s + open_excl_ctx_s;
    let prefill_started = Instant::now();
    let mut logits = engine.prefill(&ids)?;
    let prefill_s = prefill_started.elapsed().as_secs_f64();
    ensure!(logits.len() == engine.vocab());
    ensure!(engine.last_stats().command_buffers == 1);

    // Token selection stays outside every timed decode region, exactly as S8.
    let warmup_token = greedy_token(&logits)?;
    let warmup_started = Instant::now();
    logits = engine.decode(warmup_token)?;
    let warmup_decode_s = warmup_started.elapsed().as_secs_f64();
    ensure!(engine.last_stats().command_buffers == 1);

    let mut generated = Vec::with_capacity(DECODE_STEPS);
    let mut decode_s_total = 0.0;
    let mut gpu_s_total = 0.0;
    let mut one_command_buffer_per_token = true;
    for _ in 0..DECODE_STEPS {
        let token = greedy_token(&logits)?;
        generated.push(token);
        let decode_started = Instant::now();
        logits = engine.decode(token)?;
        decode_s_total += decode_started.elapsed().as_secs_f64();
        ensure!(logits.len() == engine.vocab());
        one_command_buffer_per_token &= engine.last_stats().command_buffers == 1;
        gpu_s_total += engine.last_gpu_seconds().unwrap_or(0.0);
    }
    std::hint::black_box(&logits);
    std::hint::black_box(&generated);
    ensure!(decode_s_total.is_finite() && decode_s_total > 0.0);
    ensure!(prefill_s.is_finite() && prefill_s > 0.0);
    ensure!(
        one_command_buffer_per_token,
        "a decode used multiple command buffers"
    );

    let measurement = RunMeasurement {
        repetition,
        prompt_tokens: ids.len(),
        startup_s,
        ctx_new_s,
        open_excl_ctx_s,
        prefill_s,
        prefill_tok_s_p3: ids.len() as f64 / prefill_s,
        warmup_decode_s,
        decode_steps: DECODE_STEPS,
        decode_s_total,
        decode_tok_s: DECODE_STEPS as f64 / decode_s_total,
        gpu_s_total,
        dispatches_last_token: engine.last_stats().dispatches,
        one_command_buffer_per_token,
        on_ac_power: ac,
        bench_guard: guard,
        peak_rss_bytes: 0,
        peak_rss_gb: 0.0,
    };
    write_json(&output, &measurement)?;
    println!("V9_RUN {}", serde_json::to_string(&measurement)?);
    Ok(())
}

fn parse_peak_rss(stderr: &str) -> Result<u64> {
    for line in stderr.lines() {
        let line = line.trim();
        if line.ends_with("maximum resident set size") {
            if let Some(value) = line.split_whitespace().next() {
                return value
                    .parse::<u64>()
                    .with_context(|| format!("invalid RSS line: {line}"));
            }
        }
    }
    bail!("/usr/bin/time -l did not report maximum resident set size")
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

fn number(metrics: &serde_json::Map<String, serde_json::Value>, name: &str) -> Result<f64> {
    metrics
        .get(name)
        .and_then(serde_json::Value::as_f64)
        .with_context(|| format!("compare_V9 metrics is missing numeric {name}"))
}

fn pending_metric(name: &str, direction: &str, best: f64) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "file": "docs/tasks/TASK-003-artifacts/bench_V9.json",
        "kind": "path",
        "path": ["metrics", name],
        "direction": direction,
        "best": best,
        "eps": 0.0,
    })
}

fn run_parent() -> Result<()> {
    let guard = bench_guard()?;
    let compare: serde_json::Value = serde_json::from_slice(
        &std::fs::read(compare_path()).context("run v9_e2e before v9_bench")?,
    )?;
    ensure!(
        compare["pass"].as_bool() == Some(true),
        "compare_V9.json is not PASS"
    );
    let correctness = compare["metrics"]
        .as_object()
        .context("compare_V9 metrics must be an object")?;
    let executable = std::env::current_exe().context("locate V9 bench executable")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::new();

    let repetitions = repetitions();
    for repetition in 0..repetitions {
        let run_path = temporary.join(format!("llmh-v9-bench-{process_id}-{repetition}.json"));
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
            .with_context(|| format!("spawn V9 bench repetition {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V9 bench child {repetition} failed: {}",
            output.status
        );
        let peak_rss_bytes = parse_peak_rss(&stderr)?;
        let mut measurement: RunMeasurement = serde_json::from_slice(
            &std::fs::read(&run_path).with_context(|| format!("read {}", run_path.display()))?,
        )?;
        std::fs::remove_file(&run_path)?;
        ensure!(measurement.repetition == repetition && measurement.decode_steps == DECODE_STEPS);
        measurement.peak_rss_bytes = peak_rss_bytes;
        measurement.peak_rss_gb = peak_rss_bytes as f64 / 1e9;
        runs.push(measurement);
    }

    let decode_tok_s = median(runs.iter().map(|run| run.decode_tok_s))?;
    let startup_s = median(runs.iter().map(|run| run.startup_s))?;
    let ctx_new_s = median(runs.iter().map(|run| run.ctx_new_s))?;
    let open_excl_ctx_s = median(runs.iter().map(|run| run.open_excl_ctx_s))?;
    let peak_rss_gb = median(runs.iter().map(|run| run.peak_rss_gb))?;
    let prefill_tok_s = median(runs.iter().map(|run| run.prefill_tok_s_p3))?;
    let p3_kl = number(correctness, "V9.metal.P3.mean_kl_eligible_vs_mlx")?;
    let p3_top1 = number(correctness, "V9.metal.P3.top1_vs_mlx")?;
    let p2_worst = number(correctness, "V9.metal.P2.worst_layer_rel_l2")?;
    let greedy_prefix = number(correctness, "V9.metal.greedy_matched_prefix")?;

    let mut metrics = correctness.clone();
    metrics.insert(
        "V9.metal.decode_tok_s".to_string(),
        serde_json::json!(decode_tok_s),
    );
    metrics.insert(
        "V9.metal.peak_rss_gb".to_string(),
        serde_json::json!(peak_rss_gb),
    );
    metrics.insert(
        "V9.metal.startup_s".to_string(),
        serde_json::json!(startup_s),
    );
    metrics.insert(
        "V9.metal.ctx_new_s".to_string(),
        serde_json::json!(ctx_new_s),
    );
    metrics.insert(
        "V9.metal.open_excl_ctx_s".to_string(),
        serde_json::json!(open_excl_ctx_s),
    );
    metrics.insert(
        "V9.metal.prefill_p3_tok_s".to_string(),
        serde_json::json!(prefill_tok_s),
    );
    let pass = runs.len() == repetitions
        && runs.iter().all(|run| {
            run.decode_tok_s.is_finite()
                && run.peak_rss_bytes > 0
                && run.one_command_buffer_per_token
                && run.on_ac_power
        })
        && decode_tok_s >= MIN_DECODE_TOK_S;
    let document = serde_json::json!({
        "test": "v9_bench",
        "kind": "performance_benchmark",
        "pass": pass,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
        "protocol": {
            "repetitions": repetitions,
            "aggregate": "median",
            "prompt": "P3",
            "prompt_tokens": 156,
            "prefill_dispatch": "M=1 loop",
            "decode_steps": DECODE_STEPS,
            "warmup_decode_steps": 1,
            "fresh_process_per_run": true,
            "selection_outside_timed_region": true,
            "rss_unit": "decimal_GB_bytes_divided_by_1e9",
            "pack_lock": "/tmp/llmh-pack.lock",
            "on_ac_power": guard.is_ac(),
        },
        "correctness_source": "docs/tasks/TASK-003-artifacts/compare_V9.json",
        "runs": runs,
        "metrics": metrics,
        "thresholds": {
            "decode_tok_s_min": MIN_DECODE_TOK_S,
        },
    });
    let output = bench_path();
    write_json(&output, &document)?;

    let pending = serde_json::json!({
        "metrics": [
            pending_metric("V9.metal.decode_tok_s", "max", decode_tok_s),
            pending_metric("V9.metal.P3.mean_kl_eligible_vs_mlx", "min", p3_kl),
            pending_metric("V9.metal.P3.top1_vs_mlx", "max", p3_top1),
            pending_metric("V9.metal.P2.worst_layer_rel_l2", "min", p2_worst),
            pending_metric("V9.metal.greedy_matched_prefix", "max", greedy_prefix),
            pending_metric("V9.metal.peak_rss_gb", "min", peak_rss_gb),
            pending_metric("V9.metal.startup_s", "min", startup_s),
        ]
    });
    write_json(pending_path(), &pending)?;

    println!("=== V9 bench (N={repetitions} processes, median) ===");
    for run in &runs {
        println!(
            "run {}: decode={:.3} tok/s, prefill={:.3} tok/s, startup={:.3}s (ctx={:.4}s open_excl_ctx={:.4}s), RSS={:.3}GB, dispatches={}",
            run.repetition,
            run.decode_tok_s,
            run.prefill_tok_s_p3,
            run.startup_s,
            run.ctx_new_s,
            run.open_excl_ctx_s,
            run.peak_rss_gb,
            run.dispatches_last_token
        );
    }
    println!(
        "median: decode={decode_tok_s:.3} tok/s (min {MIN_DECODE_TOK_S}), startup={startup_s:.3}s, ctx_new={ctx_new_s:.4}s, open_excl_ctx={open_excl_ctx_s:.4}s, peak RSS={peak_rss_gb:.3}GB"
    );
    println!(
        "artifacts: {} / {}",
        output.display(),
        pending_path().display()
    );
    ensure!(
        pass,
        "V9 benchmark gate failed: median {decode_tok_s:.3} tok/s < {MIN_DECODE_TOK_S}"
    );
    println!("V9 bench gate: PASS");
    Ok(())
}

#[test]
fn protocol_matches_s8_and_v_m1() {
    assert_eq!(REPETITIONS, 3);
    assert_eq!(DECODE_STEPS, 64);
    assert_eq!(MIN_DECODE_TOK_S, 20.0);
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, P3 dump, idle AC machine and pack lock"]
fn v9_bench_gate() -> Result<()> {
    if std::env::var_os(CHILD_ENV).is_some() {
        run_child()
    } else {
        run_parent()
    }
}
