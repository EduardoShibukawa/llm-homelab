use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use harness_io::npy::read_npy_i64;
use model::engine_api::LmEngine;
use model::model40::Qwen4Model;
use model::precision::Precision;
use serde::{Deserialize, Serialize};

const REPETITIONS: usize = 3;
const DECODE_STEPS: usize = 64;
const CHILD_MODE_ENV: &str = "LLMH_S8_CHILD_MODE";
const CHILD_REPETITION_ENV: &str = "LLMH_S8_CHILD_REPETITION";
const CHILD_ARTIFACT_ENV: &str = "LLMH_S8_CHILD_ARTIFACT";
const TEST_NAME: &str = "s8_cpu_baseline";
const MODES: [(&str, Precision); 2] = [("Bf16Emu", Precision::Bf16Emu), ("F32", Precision::F32)];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunMeasurement {
    mode: String,
    repetition: usize,
    prompt_tokens: usize,
    startup_s: f64,
    prefill_s: f64,
    prefill_tok_s_p3: f64,
    warmup_decode_s: f64,
    time_to_first_token_s: f64,
    decode_steps: usize,
    decode_s_total: f64,
    decode_tok_s: f64,
    #[serde(default)]
    peak_rss_bytes: u64,
    #[serde(default)]
    peak_rss_gb: f64,
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn artifact_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S8.json")
}

fn read_p3_ids() -> Result<Vec<u32>> {
    let path = dumps_path()?.join("P3/ids.npy");
    let (ids, shape) = read_npy_i64(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must be non-empty [S]",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token id {id} does not fit u32")))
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

fn run_child(mode_name: &str, precision: Precision) -> Result<()> {
    let repetition = std::env::var(CHILD_REPETITION_ENV)
        .context("child repetition is missing")?
        .parse::<usize>()
        .context("child repetition is not an integer")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("child artifact path is missing")?,
    );
    let ids = read_p3_ids()?;
    let pack = pack_path()?;

    let startup_started = Instant::now();
    let mut model = Qwen4Model::open_with_precision(&pack, precision)?;
    let startup_s = startup_started.elapsed().as_secs_f64();

    let prefill_started = Instant::now();
    let mut logits = LmEngine::prefill(&mut model, &ids)?;
    let prefill_s = prefill_started.elapsed().as_secs_f64();
    ensure!(
        logits.len() == model.vocab(),
        "invalid prefill logits length"
    );

    // Warm the incremental path and exclude this first decode from the official
    // 64-token average. Token selection itself is outside every timed region.
    let warmup_token = greedy_token(&logits)?;
    let warmup_started = Instant::now();
    logits = LmEngine::decode(&mut model, warmup_token)?;
    let warmup_decode_s = warmup_started.elapsed().as_secs_f64();

    let mut generated = Vec::with_capacity(DECODE_STEPS);
    let mut decode_s_total = 0.0f64;
    for _ in 0..DECODE_STEPS {
        let token = greedy_token(&logits)?;
        generated.push(token);
        let decode_started = Instant::now();
        logits = LmEngine::decode(&mut model, token)?;
        decode_s_total += decode_started.elapsed().as_secs_f64();
        ensure!(
            logits.len() == model.vocab(),
            "invalid decode logits length"
        );
    }
    std::hint::black_box(&logits);
    std::hint::black_box(&generated);
    ensure!(decode_s_total.is_finite() && decode_s_total > 0.0);
    ensure!(prefill_s.is_finite() && prefill_s > 0.0);

    let measurement = RunMeasurement {
        mode: mode_name.to_string(),
        repetition,
        prompt_tokens: ids.len(),
        startup_s,
        prefill_s,
        prefill_tok_s_p3: ids.len() as f64 / prefill_s,
        warmup_decode_s,
        time_to_first_token_s: startup_s + prefill_s + warmup_decode_s,
        decode_steps: DECODE_STEPS,
        decode_s_total,
        decode_tok_s: DECODE_STEPS as f64 / decode_s_total,
        peak_rss_bytes: 0,
        peak_rss_gb: 0.0,
    };
    std::fs::write(&output, serde_json::to_vec_pretty(&measurement)?)
        .with_context(|| format!("write run measurement {}", output.display()))?;
    println!("S8_RUN {}", serde_json::to_string(&measurement)?);
    Ok(())
}

fn parse_peak_rss(stderr: &str) -> Result<u64> {
    for line in stderr.lines() {
        let line = line.trim();
        if line.ends_with("maximum resident set size") {
            if let Some(value) = line.split_whitespace().next() {
                return value
                    .parse::<u64>()
                    .with_context(|| format!("invalid maximum RSS line: {line}"));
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

fn run_parent() -> Result<()> {
    let executable = std::env::current_exe().context("locate the S8 test executable")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut all_runs = Vec::new();

    // Alternate modes by repetition to reduce systematic page-cache/order bias.
    // Every run is a fresh process, so peak RSS belongs to exactly one mode and
    // no two model instances coexist.
    for repetition in 0..REPETITIONS {
        for (mode_name, _) in MODES {
            let run_path = temporary.join(format!(
                "llmh-s8-{process_id}-{mode_name}-{repetition}.json"
            ));
            let _ = std::fs::remove_file(&run_path);
            let output = Command::new("/usr/bin/time")
                .arg("-l")
                .arg(&executable)
                .arg(TEST_NAME)
                .arg("--exact")
                .arg("--ignored")
                .arg("--nocapture")
                .env(CHILD_MODE_ENV, mode_name)
                .env(CHILD_REPETITION_ENV, repetition.to_string())
                .env(CHILD_ARTIFACT_ENV, &run_path)
                .output()
                .with_context(|| format!("spawn S8 {mode_name} repetition {repetition}"))?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            print!("{stdout}");
            eprint!("{stderr}");
            ensure!(
                output.status.success(),
                "S8 {mode_name} repetition {repetition} failed with {}",
                output.status
            );
            let peak_rss_bytes = parse_peak_rss(&stderr)?;
            let bytes = std::fs::read(&run_path)
                .with_context(|| format!("read run measurement {}", run_path.display()))?;
            let mut measurement: RunMeasurement = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse run measurement {}", run_path.display()))?;
            std::fs::remove_file(&run_path)
                .with_context(|| format!("remove temporary run {}", run_path.display()))?;
            ensure!(measurement.mode == mode_name && measurement.repetition == repetition);
            ensure!(measurement.decode_steps == DECODE_STEPS);
            measurement.peak_rss_bytes = peak_rss_bytes;
            measurement.peak_rss_gb = peak_rss_bytes as f64 / 1e9;
            all_runs.push(measurement);
        }
    }

    let mut modes = serde_json::Map::new();
    for (mode_name, _) in MODES {
        let runs = all_runs
            .iter()
            .filter(|run| run.mode == mode_name)
            .cloned()
            .collect::<Vec<_>>();
        ensure!(runs.len() == REPETITIONS);
        let decode_tok_s = median(runs.iter().map(|run| run.decode_tok_s))?;
        let prefill_tok_s_p3 = median(runs.iter().map(|run| run.prefill_tok_s_p3))?;
        let startup_s = median(runs.iter().map(|run| run.startup_s))?;
        let peak_rss_gb = median(runs.iter().map(|run| run.peak_rss_gb))?;
        let time_to_first_token_s = median(runs.iter().map(|run| run.time_to_first_token_s))?;
        modes.insert(
            mode_name.to_string(),
            serde_json::json!({
                "runs": runs,
                "median": {
                    "decode_tok_s": decode_tok_s,
                    "prefill_tok_s_P3": prefill_tok_s_p3,
                    "startup_s": startup_s,
                    "peak_rss_gb": peak_rss_gb,
                    "time_to_first_token_s": time_to_first_token_s,
                }
            }),
        );
    }
    let pass = all_runs.len() == REPETITIONS * MODES.len()
        && all_runs.iter().all(|run| {
            run.decode_steps == DECODE_STEPS
                && run.peak_rss_bytes > 0
                && run.decode_tok_s.is_finite()
                && run.prefill_tok_s_p3.is_finite()
        });
    let document = serde_json::json!({
        "test": "S8",
        "kind": "performance_benchmark",
        "pass": pass,
        "protocol": {
            "repetitions": REPETITIONS,
            "aggregate": "median",
            "prompt": "P3",
            "prompt_tokens": all_runs.first().map(|run| run.prompt_tokens),
            "decode_steps": DECODE_STEPS,
            "warmup_decode_steps": 1,
            "fresh_process_per_run": true,
            "rss_unit": "decimal_GB_bytes_divided_by_1e9",
            "pack_lock": "/tmp/llmh-pack.lock",
        },
        "modes": modes,
    });
    ensure!(
        pass,
        "S8 benchmark produced incomplete or non-finite measurements"
    );
    let output = artifact_path();
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write benchmark artifact {}", output.display()))?;
    println!("S8_SUMMARY {}", serde_json::to_string(&document)?);
    Ok(())
}

#[test]
#[ignore = "requires the real pack, P3 dump, release mode, idle machine and pack lock"]
fn s8_cpu_baseline() -> Result<()> {
    if let Ok(mode_name) = std::env::var(CHILD_MODE_ENV) {
        let (_, precision) = MODES
            .iter()
            .find(|(candidate, _)| *candidate == mode_name)
            .with_context(|| format!("unknown S8 child mode {mode_name}"))?;
        return run_child(&mode_name, *precision);
    }
    run_parent()
}
