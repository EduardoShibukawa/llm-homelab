//! V13b gate: real-pack GPU MTP draft × the V13a CPU Bf16Emu oracle.
//!
//! Every P3 position is evaluated in native draft mode (M=1), with persistent
//! MTP KV history. The gate also checks preparation, update_history (without
//! lm_head), bit determinism, and N=3 fresh-process draft timing on AC power.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::{ParityRow, Tier, compare, write_json};
use gpu::mtp::MtpHead as GpuMtpHead;
use harness_io::metrics::{max_abs, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::kvcache::KvCache;
use model::model40::embed_tokens;
use model::mtp::{MTP_WIDENED, MtpHead as CpuMtpHead, MtpPrepare};
use model::precision::Precision;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const EXPECTED_POSITIONS: usize = 156;
const LAYER_REL_L2_LIMIT: f64 = 2e-3;
const PREPARE_REL_L2_LIMIT: f64 = 2e-3;
const TOP1_LIMIT: f64 = 0.99;
const REPETITIONS: usize = 3;
const BENCH_DRAFTS: usize = 64;
const DRAFT_WEIGHT_GB: f64 = 0.62;
const TRUNK_WEIGHT_GB_PER_TOKEN: f64 = 3.07;
const FIXED_OVERHEAD_MS: f64 = 0.3;
const TEST_NAME: &str = "v13b_mtp_gate";
const CHILD_ENV: &str = "LLMH_V13B_BENCH_CHILD";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V13B_BENCH_ARTIFACT";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunMeasurement {
    repetition: usize,
    warmup_ms: f64,
    drafts: usize,
    draft_ms_median: f64,
    draft_ms_min: f64,
    draft_ms_max: f64,
    gpu_ms_median: f64,
    dispatches_last_draft: usize,
    cache_len: usize,
    one_command_buffer_per_draft: bool,
    on_ac_power: bool,
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path).join("MTP/P3"));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2/MTP/P3"))
}

fn artifact_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/tasks/TASK-003-artifacts")
}

fn compare_path() -> PathBuf {
    artifact_root().join("compare_V13b.json")
}

fn bench_path() -> PathBuf {
    artifact_root().join("bench_V13b.json")
}

fn pending_path() -> PathBuf {
    artifact_root().join("ratchet_pending/V13b.json")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must be a non-empty [S]",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token id {id} does not fit u32")))
        .collect()
}

fn read_f32(path: &Path, expected: &[usize]) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape == expected,
        "{} has shape {shape:?}, expected {expected:?}",
        path.display()
    );
    Ok(values)
}

fn teacher_data() -> Result<(Vec<f32>, Vec<u32>)> {
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("next_token_ids.npy"))?;
    ensure!(
        ids.len() == EXPECTED_POSITIONS,
        "P3 MTP capture must contain {EXPECTED_POSITIONS} positions"
    );
    let widened = read_f32(&dumps.join("widened.npy"), &[ids.len(), MTP_WIDENED])?;
    Ok((widened, ids))
}

fn greedy_token(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "cannot select from empty logits");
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
    ensure!(
        values
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    );
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        Ok((values[middle - 1] + values[middle]) / 2.0)
    } else {
        Ok(values[middle])
    }
}

fn pending_metric(name: &str, direction: &str, best: f64) -> Value {
    serde_json::json!({
        "name": name,
        "file": "docs/tasks/TASK-003-artifacts/bench_V13b.json",
        "kind": "path",
        "path": ["metrics", name],
        "direction": direction,
        "best": best,
        "eps": 0.0,
    })
}

fn run_child() -> Result<()> {
    let repetition = std::env::var(CHILD_ENV)
        .context("child repetition is missing")?
        .parse::<usize>()
        .context("child repetition is not an integer")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("child artifact path is missing")?,
    );
    let ac = on_ac_power()?;
    ensure!(ac, "V13b performance metrics must be measured on AC power");
    let (widened, ids) = teacher_data()?;
    ensure!(
        ids.len() > BENCH_DRAFTS,
        "not enough P3 rows for the draft benchmark"
    );
    let mut head = GpuMtpHead::open(pack_path()?)?;

    let warmup_started = Instant::now();
    let warmup = head.draft(&widened[..MTP_WIDENED], ids[0])?;
    let warmup_ms = warmup_started.elapsed().as_secs_f64() * 1e3;
    std::hint::black_box(&warmup);

    let mut wall_ms = Vec::with_capacity(BENCH_DRAFTS);
    let mut gpu_ms = Vec::with_capacity(BENCH_DRAFTS);
    let mut one_cb = true;
    for row in 1..=BENCH_DRAFTS {
        let input = &widened[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
        let started = Instant::now();
        let draft = head.draft(input, ids[row])?;
        wall_ms.push(started.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&draft);
        one_cb &= head.last_stats().command_buffers == 1;
        gpu_ms.push(head.last_gpu_seconds().unwrap_or(0.0) * 1e3);
    }
    ensure!(one_cb, "a draft used multiple command buffers");
    let measurement = RunMeasurement {
        repetition,
        warmup_ms,
        drafts: BENCH_DRAFTS,
        draft_ms_median: median(wall_ms.clone())?,
        draft_ms_min: wall_ms.iter().copied().fold(f64::INFINITY, f64::min),
        draft_ms_max: wall_ms.iter().copied().fold(0.0, f64::max),
        gpu_ms_median: median(gpu_ms)?,
        dispatches_last_draft: head.last_stats().dispatches,
        cache_len: head.cache_len(),
        one_command_buffer_per_draft: one_cb,
        on_ac_power: ac,
    };
    write_json(&output, &measurement)?;
    println!("V13B_RUN {}", serde_json::to_string(&measurement)?);
    Ok(())
}

fn run_bench(parity_pass: bool) -> Result<(f64, f64, f64, bool)> {
    ensure!(on_ac_power()?, "V13b benchmark requires AC power");
    let v9: Value = serde_json::from_slice(
        &std::fs::read(artifact_root().join("bench_V9.json"))
            .context("V13b depends on the V9 benchmark for B_eff")?,
    )?;
    let decode_tok_s = v9["metrics"]["V9.metal.decode_tok_s"]
        .as_f64()
        .context("bench_V9.json is missing V9.metal.decode_tok_s")?;
    let b_eff_gbps = TRUNK_WEIGHT_GB_PER_TOKEN * decode_tok_s;
    let budget_ms = DRAFT_WEIGHT_GB / b_eff_gbps * 1e3 + FIXED_OVERHEAD_MS;

    let executable = std::env::current_exe().context("locate V13b test executable")?;
    let process_id = std::process::id();
    let mut runs = Vec::new();
    for repetition in 0..REPETITIONS {
        let run_path =
            std::env::temp_dir().join(format!("llmh-v13b-bench-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg(TEST_NAME)
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &run_path)
            .output()
            .with_context(|| format!("spawn V13b bench repetition {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V13b bench child {repetition} failed: {}",
            output.status
        );
        let measurement: RunMeasurement = serde_json::from_slice(
            &std::fs::read(&run_path).with_context(|| format!("read {}", run_path.display()))?,
        )?;
        std::fs::remove_file(&run_path)?;
        ensure!(measurement.repetition == repetition && measurement.drafts == BENCH_DRAFTS);
        runs.push(measurement);
    }

    let draft_ms = median(runs.iter().map(|run| run.draft_ms_median))?;
    let gpu_ms = median(runs.iter().map(|run| run.gpu_ms_median))?;
    let pass = runs.len() == REPETITIONS
        && runs
            .iter()
            .all(|run| run.one_command_buffer_per_draft && run.on_ac_power)
        && draft_ms <= budget_ms;
    let document = serde_json::json!({
        "test": "v13b_mtp_bench",
        "kind": "performance_benchmark",
        "pass": pass,
        "parity_pass": parity_pass,
        "protocol": {
            "repetitions": REPETITIONS,
            "aggregate": "median of per-process medians",
            "fresh_process_per_run": true,
            "warmup_drafts": 1,
            "timed_drafts_per_run": BENCH_DRAFTS,
            "prompt": "MTP/P3 teacher-forced rows, native M=1",
            "pack_lock": "/tmp/llmh-pack.lock",
            "on_ac_power": true,
        },
        "runs": runs,
        "metrics": {
            "V13b.mtp_draft_ms": draft_ms,
            "V13b.mtp_draft_gpu_ms": gpu_ms,
            "V13b.b_eff_reference_gbps": b_eff_gbps,
            "V13b.mtp_draft_budget_ms": budget_ms,
        },
        "thresholds": {
            "draft_weight_gb": DRAFT_WEIGHT_GB,
            "b_eff_source": "3.07 GB/token × V9.metal.decode_tok_s",
            "v9_decode_tok_s": decode_tok_s,
            "fixed_overhead_ms": FIXED_OVERHEAD_MS,
            "draft_ms_max": budget_ms,
        },
    });
    write_json(bench_path(), &document)?;
    write_json(
        pending_path(),
        &serde_json::json!({
            "metrics": [pending_metric("V13b.mtp_draft_ms", "min", draft_ms)]
        }),
    )?;
    println!("=== V13b bench (N=3 processes, median) ===");
    for run in &runs {
        println!(
            "run {}: draft={:.3} ms (GPU {:.3} ms), warmup={:.3} ms, dispatches={}, cache={}",
            run.repetition,
            run.draft_ms_median,
            run.gpu_ms_median,
            run.warmup_ms,
            run.dispatches_last_draft,
            run.cache_len
        );
    }
    println!(
        "median: draft={draft_ms:.3} ms, GPU={gpu_ms:.3} ms, budget={budget_ms:.3} ms (B_eff={b_eff_gbps:.3} GB/s)"
    );
    Ok((draft_ms, gpu_ms, budget_ms, pass))
}

#[test]
#[ignore = "temporary V13b layer diagnostic"]
fn v13b_debug_first_layer() -> Result<()> {
    let (widened, ids) = teacher_data()?;
    let pack = loader::Pack::open(pack_path()?)?;
    let embedding = embed_tokens(&pack, &ids[..1])?;
    let prepared = MtpPrepare::load(&pack)?.prepare(&widened[..MTP_WIDENED], &embedding, 1)?;
    let attn_hc = model::hc::HcWeights::load_with_prefix(&pack, model::mtp::MTP_LAYER_PREFIX, "attn")?;
    let mlp_hc = model::hc::HcWeights::load_with_prefix(&pack, model::mtp::MTP_LAYER_PREFIX, "mlp")?;
    let qsa = model::qsa::Qsa::new_with_prefix(&pack, model::mtp::MTP_ATTN_PREFIX, model::mtp::MTP_GROUP_SIZE)?;
    let moe = model::moe_block::MoeWeights::open_with_prefix(
        &pack,
        model::mtp::MTP_MLP_PREFIX,
        model::mtp::MTP_GROUP_SIZE,
        model::mtp::MTP_DENSE_GROUP_SIZE,
        Precision::Bf16Emu,
    )?;
    let (mixed, inject) = model::hc::hc_read_with_precision(&attn_hc, &prepared, 1, Precision::Bf16Emu)?;
    let mut cache = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    let qsa_out = qsa.forward_with_precision(&mixed, 1, &mut cache, Precision::Bf16Emu)?.output;
    let hyper = model::hc::hc_write(&prepared, &qsa_out, &inject, 4, 2048)?;
    let (mixed2, inject2) = model::hc::hc_read_with_precision(&mlp_hc, &hyper, 1, Precision::Bf16Emu)?;
    let expected_moe = moe.forward(&mixed2, 1)?;
    let expected_h = model::hc::hc_write(&hyper, &expected_moe.y, &inject2, 4, 2048)?;

    let mut gpu = GpuMtpHead::open(pack_path()?)?;
    let actual_h = gpu.update_history(&widened[..MTP_WIDENED], &ids[..1])?;
    let actual_mixed = gpu.last_mlp_mixed();
    let actual_moe = gpu.last_moe_output();
    let actual_routing = gpu.last_moe_routing();
    println!("DEBUG qsa_out_to_mlp_mixed rel_l2={} max_abs={}", rel_l2(&mixed2, &actual_mixed), max_abs(&mixed2, &actual_mixed));
    println!("DEBUG moe rel_l2={} max_abs={}", rel_l2(&expected_moe.y, &actual_moe), max_abs(&expected_moe.y, &actual_moe));
    println!("DEBUG final rel_l2={} max_abs={}", rel_l2(&expected_h, &actual_h), max_abs(&expected_h, &actual_h));
    println!("DEBUG expected route {:?} / {:?}", expected_moe.routing.execution_idx, expected_moe.routing.execution_weights);
    println!("DEBUG actual route {:?} / {:?}", actual_routing.execution_idx, actual_routing.execution_weights);
    println!("DEBUG router probs rel_l2={} max_abs={}", rel_l2(&expected_moe.routing.router_probs, gpu_moe_probs(&gpu)), max_abs(&expected_moe.routing.router_probs, gpu_moe_probs(&gpu)));
    Ok(())
}

fn gpu_moe_probs(_head: &GpuMtpHead) -> Vec<f32> {
    // Placeholder replaced below by the public diagnostic getter.
    Vec::new()
}

#[test]
#[ignore = "requires the real aligned pack, MTP capture, release mode, AC power and the pack lock"]
fn v13b_mtp_gate() -> Result<()> {
    if std::env::var_os(CHILD_ENV).is_some() {
        return run_child();
    }

    let started = Instant::now();
    let (widened, ids) = teacher_data()?;
    let pack = loader::Pack::open(pack_path()?).context("open CPU oracle pack")?;
    let mut gpu = GpuMtpHead::open(pack_path()?).context("open GPU MTP head")?;
    let mut cpu = CpuMtpHead::open(&pack, Precision::Bf16Emu)?;
    let mut failures = Vec::new();

    // Preparation diagnostics on the first real position, with the same M=1
    // dispatch as a draft (fc_hidden has four rows, one per HC substream).
    let embedding = embed_tokens(&pack, &ids[..1])?;
    let expected_prepare =
        MtpPrepare::load(&pack)?.prepare_parts(&widened[..MTP_WIDENED], &embedding, 1)?;
    let actual_prepare = gpu.prepare(&widened[..MTP_WIDENED], ids[0])?;
    let prepare_pairs = [
        (
            "hidden_norm",
            &expected_prepare.hidden_norm,
            &actual_prepare.hidden_norm,
        ),
        (
            "embedding_norm",
            &expected_prepare.embedding_norm,
            &actual_prepare.embedding_norm,
        ),
        (
            "hidden_proj",
            &expected_prepare.hidden_proj,
            &actual_prepare.hidden_proj,
        ),
        (
            "embedding_proj",
            &expected_prepare.embedding_proj,
            &actual_prepare.embedding_proj,
        ),
        (
            "prepared",
            &expected_prepare.prepared,
            &actual_prepare.prepared,
        ),
    ];
    let mut prepare_results = Vec::new();
    for (name, reference, candidate) in prepare_pairs {
        let error = rel_l2(reference, candidate);
        let pass = error <= PREPARE_REL_L2_LIMIT;
        let result = serde_json::json!({
            "test": "V13b.prepare",
            "tensor": name,
            "rel_l2": error,
            "max_abs": max_abs(reference, candidate),
            "limit": PREPARE_REL_L2_LIMIT,
            "pass": pass,
        });
        println!("{}", serde_json::to_string(&result)?);
        if !pass {
            failures.push(format!("prepare/{name}: rel_l2={error:.6e}"));
        }
        prepare_results.push(result);
    }

    // Native M=1 teacher-forced draft parity on all 156 positions. Calling the
    // CPU oracle row by row is essential: a 156-row CPU call would exercise
    // qmm/unfused prefill instead of the qmv/sdpa_vector draft route.
    let vocab = gpu.vocab();
    let mut reference_logits = Vec::with_capacity(ids.len() * vocab);
    let mut candidate_logits = Vec::with_capacity(ids.len() * vocab);
    let mut reference_hidden = Vec::with_capacity(widened.len());
    let mut candidate_hidden = Vec::with_capacity(widened.len());
    let mut cache = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    let mut top1_matched = 0usize;
    let mut worst_layer_row = 0.0f64;
    for row in 0..ids.len() {
        let input = &widened[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
        let expected = cpu.forward(input, &ids[row..row + 1], &mut cache)?;
        let actual = gpu.draft(input, ids[row])?;
        ensure!(actual.logits.len() == vocab && actual.h_pre_mixer.len() == MTP_WIDENED);
        ensure!(gpu.cache_len() == row + 1 && cache.len() == row + 1);
        let layer_error = rel_l2(&expected.h_pre_mixer, &actual.h_pre_mixer);
        worst_layer_row = worst_layer_row.max(layer_error);
        if greedy_token(&expected.logits)? == greedy_token(&actual.logits)? {
            top1_matched += 1;
        }
        reference_logits.extend_from_slice(&expected.logits);
        candidate_logits.extend_from_slice(&actual.logits);
        reference_hidden.extend_from_slice(&expected.h_pre_mixer);
        candidate_hidden.extend_from_slice(&actual.h_pre_mixer);
    }
    let layer_error = rel_l2(&reference_hidden, &candidate_hidden);
    let layer_pass = layer_error <= LAYER_REL_L2_LIMIT && worst_layer_row <= LAYER_REL_L2_LIMIT;
    if !layer_pass {
        failures.push(format!(
            "MTP layer: global rel_l2={layer_error:.6e}, worst row={worst_layer_row:.6e}"
        ));
    }
    let logits_row: ParityRow = compare(
        Tier::T1,
        "V13b.draft_logits",
        "P3 teacher-forced, native M=1, 156 positions",
        &reference_logits,
        &candidate_logits,
    );
    println!("{}", serde_json::to_string(&logits_row)?);
    if !logits_row.pass {
        failures.push(format!("draft logits failed T1: {logits_row:?}"));
    }
    let top1_agreement = top1_matched as f64 / ids.len() as f64;
    let top1_pass = top1_agreement >= TOP1_LIMIT;
    if !top1_pass {
        failures.push(format!(
            "top-1 agreement {top1_agreement:.6} < {TOP1_LIMIT}"
        ));
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13b.mtp_layer",
            "positions": ids.len(),
            "rel_l2": layer_error,
            "worst_row_rel_l2": worst_layer_row,
            "max_abs": max_abs(&reference_hidden, &candidate_hidden),
            "limit": LAYER_REL_L2_LIMIT,
            "pass": layer_pass,
        }))?
    );
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13b.top1",
            "matched": top1_matched,
            "positions": ids.len(),
            "agreement": top1_agreement,
            "limit": TOP1_LIMIT,
            "pass": top1_pass,
        }))?
    );

    // Two complete GPU runs must be bit-identical, including the recurrent KV
    // path and the large lm_head reduction.
    gpu.reset();
    let mut deterministic = true;
    for row in 0..ids.len() {
        let input = &widened[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
        let repeat = gpu.draft(input, ids[row])?;
        deterministic &=
            repeat.logits.as_slice() == &candidate_logits[row * vocab..(row + 1) * vocab];
        deterministic &= repeat.h_pre_mixer.as_slice()
            == &candidate_hidden[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
    }
    if !deterministic {
        failures.push("two GPU MTP runs are not bit-identical".to_string());
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13b.determinism",
            "positions": ids.len(),
            "bit_identical": deterministic,
            "pass": deterministic,
        }))?
    );

    // update_history must advance exactly the same layer/cache without the
    // lm_head. Continue with one draft to prove that the history is usable.
    const HISTORY_ROWS: usize = 4;
    gpu.reset();
    cache.clear();
    let mut expected_history = Vec::with_capacity(HISTORY_ROWS * MTP_WIDENED);
    for row in 0..HISTORY_ROWS {
        let input = &widened[row * MTP_WIDENED..(row + 1) * MTP_WIDENED];
        let expected = cpu.forward(input, &ids[row..row + 1], &mut cache)?;
        expected_history.extend_from_slice(&expected.h_pre_mixer);
    }
    let actual_history =
        gpu.update_history(&widened[..HISTORY_ROWS * MTP_WIDENED], &ids[..HISTORY_ROWS])?;
    let history_error = rel_l2(&expected_history, &actual_history);
    let expected_next = cpu.forward(
        &widened[HISTORY_ROWS * MTP_WIDENED..(HISTORY_ROWS + 1) * MTP_WIDENED],
        &ids[HISTORY_ROWS..HISTORY_ROWS + 1],
        &mut cache,
    )?;
    let actual_next = gpu.draft(
        &widened[HISTORY_ROWS * MTP_WIDENED..(HISTORY_ROWS + 1) * MTP_WIDENED],
        ids[HISTORY_ROWS],
    )?;
    let history_next_top1 =
        greedy_token(&expected_next.logits)? == greedy_token(&actual_next.logits)?;
    let history_pass = history_error <= LAYER_REL_L2_LIMIT
        && history_next_top1
        && gpu.cache_len() == HISTORY_ROWS + 1;
    if !history_pass {
        failures.push(format!(
            "update_history: rel_l2={history_error:.6e}, next top1={history_next_top1}, cache={}",
            gpu.cache_len()
        ));
    }
    gpu.truncate_history(2)?;
    ensure!(
        gpu.cache_len() == 2,
        "truncate_history did not update the cache length"
    );
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13b.update_history",
            "rows": HISTORY_ROWS,
            "rel_l2": history_error,
            "next_top1_equal": history_next_top1,
            "truncate_to_2": true,
            "pass": history_pass,
        }))?
    );

    let parity_pass = failures.is_empty();
    let document = serde_json::json!({
        "test": "V13b",
        "pass": parity_pass,
        "failures": failures,
        "positions": ids.len(),
        "dispatch": "native M=1 for every draft",
        "prepare": prepare_results,
        "rows": [logits_row],
        "mtp_layer": {
            "rel_l2": layer_error,
            "worst_row_rel_l2": worst_layer_row,
            "limit": LAYER_REL_L2_LIMIT,
            "pass": layer_pass,
        },
        "top1": {
            "matched": top1_matched,
            "positions": ids.len(),
            "agreement": top1_agreement,
            "limit": TOP1_LIMIT,
            "pass": top1_pass,
        },
        "determinism": { "bit_identical": deterministic, "pass": deterministic },
        "update_history": {
            "rows": HISTORY_ROWS,
            "rel_l2": history_error,
            "next_top1_equal": history_next_top1,
            "truncate_to_2": true,
            "pass": history_pass,
        },
        "elapsed_parity_seconds": started.elapsed().as_secs_f64(),
    });
    write_json(compare_path(), &document)?;

    let (draft_ms, gpu_ms, budget_ms, bench_pass) = run_bench(parity_pass)?;
    if !bench_pass {
        failures.push(format!(
            "draft median {draft_ms:.3} ms exceeds {budget_ms:.3} ms"
        ));
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13b",
            "positions": ids.len(),
            "layer_rel_l2": layer_error,
            "worst_layer_row_rel_l2": worst_layer_row,
            "logits_tier": "T1",
            "logits_mismatch_frac": document["rows"][0]["mismatch_frac"],
            "logits_max_ulp_bf16": document["rows"][0]["max_ulp_bf16"],
            "logits_rel_l2": document["rows"][0]["rel_l2"],
            "top1_agreement": top1_agreement,
            "determinism": deterministic,
            "update_history_rel_l2": history_error,
            "draft_ms_median_n3": draft_ms,
            "draft_gpu_ms_median_n3": gpu_ms,
            "draft_budget_ms": budget_ms,
            "pass": failures.is_empty(),
            "compare": compare_path(),
            "bench": bench_path(),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        }))?
    );
    ensure!(parity_pass, "V13b parity failures: {failures:?}");
    ensure!(bench_pass, "V13b performance gate failed: {failures:?}");
    println!("V13b gate: PASS");
    Ok(())
}
