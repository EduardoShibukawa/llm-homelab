use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use harness_io::metrics::{ParityReport, bf16_ulp, cosine, max_abs, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::decoder::LayerState;
use model::engine_api::LmEngine;
use model::model40::{MAX_CONTEXT, Qwen4Model};
use model::precision::Precision;

const CACHE_LIMIT: f64 = 1e-5;
const GREEDY_STEPS: usize = 32;
const VOCAB: usize = 248_320;
// Measured by adapting s5a_bf16emu_probes/floor.py to free-running greedy on
// 2026-12-11 (stock sanity + compute_g CR exp, under lockf). Both variants
// produced exactly the official 32 tokens, hence the floor has no divergence.
const MLX_FLOOR_B_FIRST_DIVERGENCE: Option<usize> = None;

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
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must be non-empty [S]",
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

fn top_two(logits: &[f32]) -> Result<(u32, u32)> {
    ensure!(logits.len() >= 2, "top-2 needs at least two logits");
    let mut top1 = 0usize;
    for index in 1..logits.len() {
        if logits[index] > logits[top1] {
            top1 = index;
        }
    }
    let mut top2 = if top1 == 0 { 1 } else { 0 };
    for index in 0..logits.len() {
        if index != top1 && logits[index] > logits[top2] {
            top2 = index;
        }
    }
    Ok((top1 as u32, top2 as u32))
}

fn compare_states(
    reference: &[LayerState],
    candidate: &[LayerState],
    failures: &mut Vec<String>,
) -> Vec<serde_json::Value> {
    let mut results = Vec::new();
    for (layer, (reference, candidate)) in reference.iter().zip(candidate).enumerate() {
        let tensors: Vec<(&str, &[f32], &[f32])> = match (reference, candidate) {
            (LayerState::Gdn(reference), LayerState::Gdn(candidate)) => vec![
                ("gdn_conv", &reference.conv, &candidate.conv),
                ("gdn_rec", &reference.rec, &candidate.rec),
            ],
            (LayerState::Qsa(reference), LayerState::Qsa(candidate)) => vec![
                ("qsa_keys", reference.keys(), candidate.keys()),
                ("qsa_values", reference.values(), candidate.values()),
            ],
            _ => {
                failures.push(format!("layer {layer}: attention state variant mismatch"));
                continue;
            }
        };
        for (tensor, reference, candidate) in tensors {
            let error = rel_l2(reference, candidate);
            let pass = error <= CACHE_LIMIT;
            if !pass {
                failures.push(format!("layer {layer}/{tensor}: rel_l2={error:.6e}"));
            }
            results.push(serde_json::json!({
                "layer": layer,
                "tensor": tensor,
                "rel_l2": error,
                "max_abs": max_abs(reference, candidate),
                "cos": cosine(reference, candidate),
                "pass": pass,
            }));
        }
    }
    results
}

#[test]
#[ignore = "requires the real pack, v2 dumps, release mode and the pack lock"]
fn parity_s5b_cache_and_greedy() -> Result<()> {
    let started = Instant::now();
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(
        ids.len() >= 2 && ids.len() + GREEDY_STEPS <= MAX_CONTEXT,
        "P3 length is incompatible with S5b"
    );
    ensure!(VOCAB > 0, "vocabulary must be non-empty");
    let mut failures = Vec::new();

    // E1: cache equivalence is checked in F32, including each recurrent state.
    let mut f32_model = Qwen4Model::open_with_precision(&pack, Precision::F32)?;
    let full = f32_model.prefill(&ids)?;
    let full_last = full[full.len() - VOCAB..].to_vec();
    let reference_states = f32_model.layer_states().to_vec();
    let reference_ple = f32_model
        .ple_state(1)
        .cloned()
        .context("layer 1 must have PLE state")?;
    let prefix = f32_model.prefill(&ids[..ids.len() - 1])?;
    ensure!(
        prefix.len() == (ids.len() - 1) * VOCAB,
        "invalid prefix prefill shape"
    );
    let incremental = f32_model.decode(ids[ids.len() - 1])?;
    let cache_report = ParityReport::new(
        "S5b.cache.F32.logits",
        "prefill(n)_vs_prefill(n-1)+decode",
        &full_last,
        &incremental,
        rel_l2(&full_last, &incremental) <= CACHE_LIMIT,
    );
    println!("{}", serde_json::to_string(&cache_report)?);
    let full_top = top_two(&full_last)?.0;
    let incremental_top = top_two(&incremental)?.0;
    if !cache_report.pass {
        failures.push(format!("cache logits: rel_l2={:.6e}", cache_report.rel_l2));
    }
    if full_top != incremental_top {
        failures.push(format!(
            "cache top-1 differs: {full_top} vs {incremental_top}"
        ));
    }
    let state_results = compare_states(&reference_states, f32_model.layer_states(), &mut failures);
    let incremental_ple_history = f32_model
        .ple_state(1)
        .context("layer 1 must retain PLE state")?
        .history;
    let incremental_ple_conv = f32_model
        .ple_state(1)
        .context("layer 1 must retain PLE state")?
        .conv
        .clone();
    let ple_conv_error = rel_l2(&reference_ple.conv, &incremental_ple_conv);
    let ple_pass =
        ple_conv_error <= CACHE_LIMIT && reference_ple.history == incremental_ple_history;
    if !ple_pass {
        failures.push(format!(
            "PLE state mismatch: rel_l2={ple_conv_error:.6e}, history={:?}/{:?}",
            reference_ple.history, incremental_ple_history
        ));
    }
    let cache_pass = failures.is_empty();
    drop(full);
    drop(prefix);
    drop(f32_model);

    let reference_tokens = read_ids(&dumps.join("P3/greedy_tokens.npy"))?;
    let reference_top2 = read_ids(&dumps.join("P3/greedy_top2.npy"))?;
    let reference_top1_logits =
        read_f32(&dumps.join("P3/greedy_top1_logits.npy"), &[GREEDY_STEPS])?;
    let reference_top2_logits =
        read_f32(&dumps.join("P3/greedy_top2_logits.npy"), &[GREEDY_STEPS])?;
    let reference_margins = read_f32(&dumps.join("P3/greedy_margins.npy"), &[GREEDY_STEPS])?;
    ensure!(
        reference_tokens.len() == GREEDY_STEPS && reference_top2.len() == GREEDY_STEPS,
        "P3 greedy must contain 32 steps"
    );

    let mut model = Qwen4Model::open(&pack)?;
    ensure!(model.vocab() == VOCAB, "unexpected model vocabulary");
    let prefill_started = Instant::now();
    let mut logits = LmEngine::prefill(&mut model, &ids)?;
    let prefill_seconds = prefill_started.elapsed().as_secs_f64();
    let mut generated = Vec::with_capacity(GREEDY_STEPS);
    let mut candidate_top2 = Vec::with_capacity(GREEDY_STEPS);
    let mut candidate_top1_logits = Vec::with_capacity(GREEDY_STEPS);
    let mut candidate_top2_logits = Vec::with_capacity(GREEDY_STEPS);
    let mut decode_seconds = Vec::with_capacity(GREEDY_STEPS);
    for _step in 0..GREEDY_STEPS {
        let (top1, top2) = top_two(&logits)?;
        generated.push(top1);
        candidate_top2.push(top2);
        candidate_top1_logits.push(logits[top1 as usize]);
        candidate_top2_logits.push(logits[top2 as usize]);
        let decode_started = Instant::now();
        logits = LmEngine::decode(&mut model, top1)?;
        decode_seconds.push(decode_started.elapsed().as_secs_f64());
    }
    let first_divergence = generated
        .iter()
        .zip(&reference_tokens)
        .position(|(candidate, reference)| candidate != reference);
    let matched_prefix = first_divergence.unwrap_or(GREEDY_STEPS);
    let near_ties = reference_margins
        .iter()
        .zip(&reference_top1_logits)
        .enumerate()
        .filter_map(|(step, (&margin, &top1))| (margin < 2.0 * bf16_ulp(top1)).then_some(step))
        .collect::<Vec<_>>();
    let greedy_pass = match first_divergence {
        None => true,
        Some(step) if near_ties.contains(&step) => true,
        Some(step) => MLX_FLOOR_B_FIRST_DIVERGENCE.is_some_and(|floor| step >= floor),
    };
    if !greedy_pass {
        failures.push(format!(
            "greedy first divergence at {:?}, before the MLX floor {:?} and outside a reference near-tie",
            first_divergence, MLX_FLOOR_B_FIRST_DIVERGENCE
        ));
    }
    let decode_total = decode_seconds.iter().sum::<f64>();
    let decode_mean = decode_total / GREEDY_STEPS as f64;
    let steps = (0..GREEDY_STEPS)
        .map(|step| {
            serde_json::json!({
                "step": step,
                "reference_token": reference_tokens[step],
                "candidate_token": generated[step],
                "reference_top2": reference_top2[step],
                "candidate_top2": candidate_top2[step],
                "reference_top1_logit": reference_top1_logits[step],
                "candidate_top1_logit": candidate_top1_logits[step],
                "reference_top2_logit": reference_top2_logits[step],
                "candidate_top2_logit": candidate_top2_logits[step],
                "reference_margin": reference_margins[step],
                "reference_near_tie": near_ties.contains(&step),
                "matches": generated[step] == reference_tokens[step],
            })
        })
        .collect::<Vec<_>>();
    let pass = failures.is_empty();
    let document = serde_json::json!({
        "test": "S5b",
        "pass": pass,
        "failures": failures,
        "cache": {
            "precision": "F32",
            "rel_l2_limit": CACHE_LIMIT,
            "prompt_tokens": ids.len(),
            "logits": cache_report,
            "top1_reference": full_top,
            "top1_candidate": incremental_top,
            "top1_pass": full_top == incremental_top,
            "states": state_results,
            "ple": {
                "layer": 1,
                "conv_rel_l2": ple_conv_error,
                "history_reference": reference_ple.history,
                "history_candidate": incremental_ple_history,
                "pass": ple_pass,
            },
            "pass": cache_pass,
        },
        "greedy": {
            "precision": "Bf16Emu",
            "steps": GREEDY_STEPS,
            "reference_tokens": reference_tokens,
            "candidate_tokens": generated,
            "first_divergence": first_divergence,
            "matched_prefix": matched_prefix,
            "mlx_floor_variant": "B_compute_g_CR_exp",
            "mlx_floor_first_divergence": MLX_FLOOR_B_FIRST_DIVERGENCE,
            "mlx_floor_tokens_match_stock": true,
            "reference_near_tie_steps": near_ties,
            "steps_detail": steps,
            "pass": greedy_pass,
        },
        "timing": {
            "prefill_seconds": prefill_seconds,
            "decode_steps": decode_seconds.len(),
            "decode_seconds_per_step": decode_seconds,
            "decode_seconds_total": decode_total,
            "decode_seconds_per_token": decode_mean,
            "decode_tokens_per_second": 1.0 / decode_mean,
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    let output = artifact_path();
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write comparison {}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "test": "S5b",
            "cache_pass": cache_pass,
            "cache_logits_rel_l2": cache_report.rel_l2,
            "greedy_first_divergence": first_divergence,
            "greedy_matched_prefix": matched_prefix,
            "mlx_floor_first_divergence": MLX_FLOOR_B_FIRST_DIVERGENCE,
            "reference_near_tie_steps": near_ties,
            "greedy_pass": greedy_pass,
            "decode_seconds_per_token": decode_mean,
            "decode_tokens_per_second": 1.0 / decode_mean,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "pass": pass,
            "output": output,
        })
    );
    ensure!(failures.is_empty(), "S5b parity failures: {failures:?}");
    Ok(())
}
