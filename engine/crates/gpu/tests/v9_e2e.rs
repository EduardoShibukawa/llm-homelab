#![cfg(target_os = "macos")]
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::{ParityRow, metrics, write_json};
use gpu::metal_engine::MetalEngine;
use harness_io::metrics::{bf16_ulp, kl_from_logits};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::{DECODER_FLAT_HIDDEN, DecoderLayer};
use model::engine_api::LmEngine;
use model::model40::{MAX_CONTEXT, NUM_LAYERS};
use model::precision::Precision;

const VOCAB: usize = 248_320;
const P1_KL_LIMIT: f64 = 1e-3;
const P2_CPU_REL_L2_LIMIT: f64 = 2e-3;
const P2_MLX_REL_L2_LIMIT: f64 = 1e-2;
const P3_FLOOR_KL: f64 = 0.212894;
const P3_FLOOR_TOP1: f64 = 0.8926;
const GREEDY_STEPS: usize = 32;
// Measured under lockf with MLX 0.32.2 in V9's native M=1 prefill regime:
// stock and variant B both diverge from the batched-prefill capture at step
// 25 and produce the same sequence as this engine. This is the E1(b) floor,
// not a relaxed top-1/margin criterion.
const MLX_FLOOR_B_FIRST_DIVERGENCE: Option<usize> = Some(25);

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

fn artifact_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts/compare_V9.json")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must be non-empty [S]",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token {id} does not fit u32")))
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

fn top_two(logits: &[f32]) -> Result<(u32, u32, f32, f32)> {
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
    Ok((top1 as u32, top2 as u32, logits[top1], logits[top2]))
}

fn record(
    rows: &mut Vec<ParityRow>,
    failures: &mut Vec<String>,
    test: impl Into<String>,
    tensor: impl Into<String>,
    tier: &str,
    reference: &[f32],
    candidate: &[f32],
    pass: bool,
) -> Result<ParityRow> {
    let test = test.into();
    let tensor = tensor.into();
    let measured = metrics(reference, candidate);
    let row = ParityRow {
        test: test.clone(),
        tensor: tensor.clone(),
        tier: tier.to_string(),
        mismatch_frac: measured.mismatch_frac,
        max_ulp_bf16: measured.max_ulp_bf16,
        rel_l2: measured.rel_l2,
        max_abs: measured.max_abs,
        pass,
    };
    println!("{}", serde_json::to_string(&row)?);
    if !pass {
        failures.push(format!("{test}/{tensor}: rel_l2={:.9e}", row.rel_l2));
    }
    rows.push(row.clone());
    Ok(row)
}

fn record_informational(
    rows: &mut Vec<ParityRow>,
    test: impl Into<String>,
    tensor: impl Into<String>,
    tier: &str,
    reference: &[f32],
    candidate: &[f32],
    pass: bool,
) -> Result<ParityRow> {
    // Preserve the measured pass flag in the row, but do not turn a
    // cross-regime diagnostic into a gate failure.
    let mut not_a_gate = Vec::new();
    record(
        rows,
        &mut not_a_gate,
        test,
        tensor,
        tier,
        reference,
        candidate,
        pass,
    )
}

#[derive(Debug)]
struct SequenceEvaluation {
    mean_kl: f64,
    mean_kl_all: f64,
    max_kl: f64,
    max_kl_position: usize,
    eligible: usize,
    top1_matches: usize,
    top1_accuracy: f64,
    near_ties: Vec<usize>,
    mismatches: Vec<serde_json::Value>,
}

fn evaluate_sequence(
    reference: &[f32],
    candidate: &[f32],
    rows: usize,
) -> Result<SequenceEvaluation> {
    ensure!(reference.len() == rows * VOCAB && candidate.len() == rows * VOCAB);
    let mut total_kl = 0.0;
    let mut eligible_kl = 0.0;
    let mut max_kl = f64::NEG_INFINITY;
    let mut max_kl_position = 0;
    let mut eligible = 0;
    let mut top1_matches = 0;
    let mut near_ties = Vec::new();
    let mut mismatches = Vec::new();
    for position in 0..rows {
        let start = position * VOCAB;
        let reference_row = &reference[start..start + VOCAB];
        let candidate_row = &candidate[start..start + VOCAB];
        let kl = kl_from_logits(reference_row, candidate_row);
        ensure!(kl.is_finite(), "non-finite KL at P3 position {position}");
        total_kl += kl;
        if kl > max_kl {
            max_kl = kl;
            max_kl_position = position;
        }
        let (reference_top1, _, best, second) = top_two(reference_row)?;
        let (candidate_top1, _, candidate_best, _) = top_two(candidate_row)?;
        let margin = best - second;
        let ulp = bf16_ulp(best);
        if margin < 2.0 * ulp {
            near_ties.push(position);
        } else {
            eligible += 1;
            eligible_kl += kl;
            if reference_top1 == candidate_top1 {
                top1_matches += 1;
            } else {
                mismatches.push(serde_json::json!({
                    "position": position,
                    "reference_top1": reference_top1,
                    "candidate_top1": candidate_top1,
                    "reference_margin": margin,
                    "bf16_ulp": ulp,
                    "candidate_top1_logit": candidate_best,
                    "kl": kl,
                }));
            }
        }
    }
    ensure!(eligible > 0, "P3 has no eligible positions");
    Ok(SequenceEvaluation {
        mean_kl: eligible_kl / eligible as f64,
        mean_kl_all: total_kl / rows as f64,
        max_kl,
        max_kl_position,
        eligible,
        top1_matches,
        top1_accuracy: top1_matches as f64 / eligible as f64,
        near_ties,
        mismatches,
    })
}

fn cpu_teacher_forced_layer(
    pack: &Pack,
    layer_index: usize,
    input: &[f32],
    ids: &[u32],
    decode_input: &[f32],
    decode_id: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut layer = DecoderLayer::load(pack, layer_index, Precision::Bf16Emu)?;
    let mut state = layer.initial_state()?;
    let mut output = Vec::with_capacity(input.len());
    for (row, &id) in ids.iter().enumerate() {
        let input_row = &input[row * DECODER_FLAT_HIDDEN..(row + 1) * DECODER_FLAT_HIDDEN];
        output.extend(layer.forward(input_row, &[id], &mut state)?);
    }
    let decode_output = layer.forward(decode_input, &[decode_id], &mut state)?;
    Ok((output, decode_output))
}

#[test]
fn thresholds_match_the_authoritative_plan() {
    assert_eq!(P2_CPU_REL_L2_LIMIT, 2e-3);
    assert_eq!(P2_MLX_REL_L2_LIMIT, 1e-2);
    assert_eq!(P3_FLOOR_KL, 0.212894);
    assert_eq!(P3_FLOOR_TOP1, 0.8926);
    assert_eq!(GREEDY_STEPS, 32);
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v9_e2e_gate() -> Result<()> {
    let started = Instant::now();
    let pack_path = pack_path()?;
    let dumps = dumps_path()?;
    let pack = Pack::open(&pack_path)?;
    let mut engine = MetalEngine::open(&pack_path)?;
    ensure!(engine.vocab() == VOCAB && engine.max_context() == MAX_CONTEXT);
    ensure!(
        engine.decode(0).is_err(),
        "decode without prefill must fail"
    );
    ensure!(engine.prefill(&[]).is_err(), "empty prefill must fail");
    ensure!(engine.history().is_empty(), "failed calls mutated history");

    let mut rows = Vec::new();
    let mut diagnostics = Vec::new();
    let mut failures = Vec::new();

    // P1: one-token reference, rigid KL and top-1.
    let p1_ids = read_ids(&dumps.join("P1/ids.npy"))?;
    ensure!(p1_ids == [9419]);
    let p1_reference = read_f32(&dumps.join("P1/global_prefill_logits.npy"), &[VOCAB])?;
    let p1_actual = engine.prefill(&p1_ids)?;
    ensure!(engine.last_stats().command_buffers == 1);
    let p1_kl = kl_from_logits(&p1_reference, &p1_actual);
    let p1_reference_top = top_two(&p1_reference)?.0;
    let p1_actual_top = top_two(&p1_actual)?.0;
    let p1_pass = p1_kl <= P1_KL_LIMIT && p1_reference_top == p1_actual_top;
    let p1_row = record(
        &mut rows,
        &mut failures,
        "V9.P1.logits",
        "global_prefill_logits",
        "E1_P1",
        &p1_reference,
        &p1_actual,
        p1_pass,
    )?;

    // P2: every layer is teacher-forced independently in prefill and decode.
    // The gate compares like-for-like CPU/GPU M=1 state and dispatch. Both MLX
    // captures use a batched prefill to establish their state, so their values
    // are retained as cross-regime diagnostics rather than substituted for the
    // approved M=1 oracle.
    let p2_ids = read_ids(&dumps.join("P2/ids.npy"))?;
    let p2_decode_ids = read_ids(&dumps.join("P2/decode_ids.npy"))?;
    ensure!(p2_decode_ids.len() == 1, "P2 must contain one decode id");
    let mut p2_worst_decode_mlx = 0.0f64;
    let mut p2_worst_decode_cpu = 0.0f64;
    let mut p2_worst_batch_mlx = 0.0f64;
    let mut p2_worst_cpu = 0.0f64;
    let mut p2_worst_cpu_layer = 0;
    let mut p2_layers = Vec::new();
    for layer in 0..NUM_LAYERS {
        let input = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_in.npy")),
            &[p2_ids.len(), DECODER_FLAT_HIDDEN],
        )?;
        let expected_batch_mlx = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_out.npy")),
            &[p2_ids.len(), DECODER_FLAT_HIDDEN],
        )?;
        let decode_input = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_decode_layer_in.npy")),
            &[1, DECODER_FLAT_HIDDEN],
        )?;
        let (expected_cpu, expected_cpu_decode) = cpu_teacher_forced_layer(
            &pack,
            layer,
            &input,
            &p2_ids,
            &decode_input,
            p2_decode_ids[0],
        )?;
        let actual = engine.teacher_forced_layer(layer, &input, &p2_ids)?;
        ensure!(engine.last_stats().command_buffers == 1);
        let cpu_row = record(
            &mut rows,
            &mut failures,
            format!("V9.P2.layer_{layer:02}.prefill_vs_cpu_m1"),
            format!("layer_{layer:02}_prefill_layer_out"),
            "block_rel_l2",
            &expected_cpu,
            &actual,
            metrics(&expected_cpu, &actual).rel_l2 <= P2_CPU_REL_L2_LIMIT,
        )?;
        let batch_row = record_informational(
            &mut diagnostics,
            format!("V9.P2.layer_{layer:02}.prefill_vs_mlx_batch_INFORMATIONAL"),
            format!("layer_{layer:02}_prefill_layer_out"),
            "cross_dispatch_diagnostic",
            &expected_batch_mlx,
            &actual,
            metrics(&expected_batch_mlx, &actual).rel_l2 <= P2_MLX_REL_L2_LIMIT,
        )?;

        let expected_decode_mlx = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_decode_layer_out.npy")),
            &[1, DECODER_FLAT_HIDDEN],
        )?;
        let actual_decode =
            engine.teacher_forced_layer_continue(layer, &decode_input, p2_decode_ids[0])?;
        ensure!(engine.last_stats().command_buffers == 1);
        let cpu_decode_row = record_informational(
            &mut diagnostics,
            format!("V9.P2.layer_{layer:02}.decode_vs_cpu_m1_INFORMATIONAL"),
            format!("layer_{layer:02}_decode_layer_out"),
            "E1_P2_diagnostic",
            &expected_cpu_decode,
            &actual_decode,
            metrics(&expected_cpu_decode, &actual_decode).rel_l2 <= P2_MLX_REL_L2_LIMIT,
        )?;
        let decode_row = record_informational(
            &mut diagnostics,
            format!("V9.P2.layer_{layer:02}.decode_vs_mlx_batch_state_INFORMATIONAL"),
            format!("layer_{layer:02}_decode_layer_out"),
            "cross_state_diagnostic",
            &expected_decode_mlx,
            &actual_decode,
            metrics(&expected_decode_mlx, &actual_decode).rel_l2 <= P2_MLX_REL_L2_LIMIT,
        )?;
        if cpu_row.rel_l2 > p2_worst_cpu {
            p2_worst_cpu = cpu_row.rel_l2;
            p2_worst_cpu_layer = layer;
        }
        p2_worst_decode_cpu = p2_worst_decode_cpu.max(cpu_decode_row.rel_l2);
        p2_worst_decode_mlx = p2_worst_decode_mlx.max(decode_row.rel_l2);
        p2_worst_batch_mlx = p2_worst_batch_mlx.max(batch_row.rel_l2);
        p2_layers.push(serde_json::json!({
            "layer": layer,
            "rel_l2_prefill_vs_cpu_m1": cpu_row.rel_l2,
            "rel_l2_decode_vs_cpu_m1": cpu_decode_row.rel_l2,
            "rel_l2_decode_vs_mlx_batch_state_informational": decode_row.rel_l2,
            "rel_l2_prefill_vs_mlx_batch_informational": batch_row.rel_l2,
            "pass": cpu_row.pass,
            "decode_diagnostic_pass_at_1e_2": cpu_decode_row.pass,
        }));
        println!(
            "P2 layer {layer:02}: CPU prefill/decode={:.6e}/{:.6e}; MLX infos={:.6e}/{:.6e}",
            cpu_row.rel_l2, cpu_decode_row.rel_l2, batch_row.rel_l2, decode_row.rel_l2
        );
    }

    // P3: free-running hidden state/routing with teacher-forced token ids.
    let p3_ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(p3_ids.len() == 156 && p3_ids.len() + GREEDY_STEPS <= MAX_CONTEXT);
    let p3_reference = read_f32(
        &dumps.join("P3/global_prefill_logits.npy"),
        &[p3_ids.len(), VOCAB],
    )?;
    let p3_first = engine.prefill_all(&p3_ids)?;
    ensure!(engine.last_stats().command_buffers == 1);
    let p3_evaluation = evaluate_sequence(&p3_reference, &p3_first, p3_ids.len())?;
    let p3_pass =
        p3_evaluation.mean_kl <= P3_FLOOR_KL && p3_evaluation.top1_accuracy >= P3_FLOOR_TOP1;
    record(
        &mut rows,
        &mut failures,
        "V9.P3.logits",
        "global_prefill_logits",
        "E1_P3",
        &p3_reference,
        &p3_first,
        p3_pass,
    )?;

    // A second prefill on the same engine must reset every state and reproduce
    // every f32 logit bit, not merely match after BF16 rounding.
    let p3_second = engine.prefill_all(&p3_ids)?;
    let bit_identical = p3_first.len() == p3_second.len()
        && p3_first
            .iter()
            .zip(&p3_second)
            .all(|(left, right)| left.to_bits() == right.to_bits());
    record(
        &mut rows,
        &mut failures,
        "V9.determinism.P3.second_prefill",
        "all_logits",
        "bit_exact",
        &p3_first,
        &p3_second,
        bit_identical,
    )?;
    drop(p3_first);
    drop(p3_reference);

    // E1(b) greedy: accept no divergence before the measured M=1 MLX floor;
    // a first mismatch at a reference near-tie is independently acceptable.
    let reference_tokens = read_ids(&dumps.join("P3/greedy_tokens.npy"))?;
    let reference_top2 = read_ids(&dumps.join("P3/greedy_top2.npy"))?;
    let reference_top1_logits =
        read_f32(&dumps.join("P3/greedy_top1_logits.npy"), &[GREEDY_STEPS])?;
    let reference_top2_logits =
        read_f32(&dumps.join("P3/greedy_top2_logits.npy"), &[GREEDY_STEPS])?;
    let reference_margins = read_f32(&dumps.join("P3/greedy_margins.npy"), &[GREEDY_STEPS])?;
    ensure!(reference_tokens.len() == GREEDY_STEPS && reference_top2.len() == GREEDY_STEPS);
    let mut logits = p3_second[p3_second.len() - VOCAB..].to_vec();
    drop(p3_second);
    let mut generated = Vec::with_capacity(GREEDY_STEPS);
    let mut steps = Vec::with_capacity(GREEDY_STEPS);
    for step in 0..GREEDY_STEPS {
        let (top1, top2, top1_logit, top2_logit) = top_two(&logits)?;
        generated.push(top1);
        steps.push(serde_json::json!({
            "step": step,
            "reference_token": reference_tokens[step],
            "candidate_token": top1,
            "reference_top2": reference_top2[step],
            "candidate_top2": top2,
            "reference_top1_logit": reference_top1_logits[step],
            "candidate_top1_logit": top1_logit,
            "reference_top2_logit": reference_top2_logits[step],
            "candidate_top2_logit": top2_logit,
            "reference_margin": reference_margins[step],
            "matches": top1 == reference_tokens[step],
        }));
        logits = engine.decode(top1)?;
        ensure!(engine.last_stats().command_buffers == 1);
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
        .filter_map(|(step, (&margin, &best))| (margin < 2.0 * bf16_ulp(best)).then_some(step))
        .collect::<Vec<_>>();
    let greedy_pass = match first_divergence {
        None => true,
        Some(step) if near_ties.contains(&step) => true,
        Some(step) => MLX_FLOOR_B_FIRST_DIVERGENCE.is_some_and(|floor| step >= floor),
    };
    if !greedy_pass {
        failures.push(format!(
            "greedy diverged at {first_divergence:?}, outside E1(b)"
        ));
    }

    let metrics_json = serde_json::json!({
        "V9.metal.P3.mean_kl_eligible_vs_mlx": p3_evaluation.mean_kl,
        "V9.metal.P3.top1_vs_mlx": p3_evaluation.top1_accuracy,
        "V9.metal.P2.worst_layer_rel_l2": p2_worst_cpu,
        "V9.metal.P2.worst_layer_rel_l2_vs_cpu": p2_worst_cpu,
        "V9.metal.P2.worst_batch_prefill_rel_l2_vs_mlx_informational": p2_worst_batch_mlx,
        "V9.metal.P2.worst_decode_rel_l2_vs_cpu_informational": p2_worst_decode_cpu,
        "V9.metal.P2.worst_decode_rel_l2_vs_mlx_batch_state_informational": p2_worst_decode_mlx,
        "V9.metal.greedy_matched_prefix": matched_prefix,
        "V9.metal.determinism_bit_identical": bit_identical,
    });
    let document = serde_json::json!({
        "test": "v9_e2e",
        "pass": failures.is_empty(),
        "failures": failures,
        "rows": rows,
        "diagnostics": diagnostics,
        "metrics": metrics_json,
        "p1": {
            "kl_ref_to_candidate": p1_kl,
            "kl_limit": P1_KL_LIMIT,
            "reference_top1": p1_reference_top,
            "candidate_top1": p1_actual_top,
            "pass": p1_row.pass,
        },
        "p2": {
            "layers": p2_layers,
            "production_dispatch": "M=1 for both prefill and decode",
            "gate_reference": "CPU Bf16Emu in the same M=1 state/dispatch regime; teacher-forced prefill, 40 layers",
            "decode_cpu_diagnostic_worst_rel_l2": p2_worst_decode_cpu,
            "worst_layer_vs_cpu_m1": p2_worst_cpu_layer,
            "worst_rel_l2_vs_cpu_m1": p2_worst_cpu,
            "cpu_limit": P2_CPU_REL_L2_LIMIT,
            "mlx_comparisons": {
                "gate": false,
                "reason": "both captures establish state with batched MLX prefill; V9 intentionally uses M=1",
                "worst_prefill_rel_l2": p2_worst_batch_mlx,
                "worst_decode_rel_l2": p2_worst_decode_mlx,
            },
        },
        "p3": {
            "tokens": p3_ids.len(),
            "mean_kl_eligible": p3_evaluation.mean_kl,
            "mean_kl_all_positions": p3_evaluation.mean_kl_all,
            "max_kl": p3_evaluation.max_kl,
            "max_kl_position": p3_evaluation.max_kl_position,
            "eligible_positions": p3_evaluation.eligible,
            "top1_matches": p3_evaluation.top1_matches,
            "top1_accuracy": p3_evaluation.top1_accuracy,
            "near_tie_positions": p3_evaluation.near_ties,
            "eligible_top1_mismatches": p3_evaluation.mismatches,
            "floor_kl": P3_FLOOR_KL,
            "floor_top1": P3_FLOOR_TOP1,
            "pass": p3_pass,
        },
        "determinism": {
            "scope": "two complete P3 prefills on one engine; reset between runs",
            "logits": p3_ids.len() * VOCAB,
            "bit_identical": bit_identical,
        },
        "greedy": {
            "steps": GREEDY_STEPS,
            "reference_tokens": reference_tokens,
            "candidate_tokens": generated,
            "first_divergence": first_divergence,
            "matched_prefix": matched_prefix,
            "mlx_floor_first_divergence": MLX_FLOOR_B_FIRST_DIVERGENCE,
            "mlx_floor_regime": "M=1 prefill; MLX 0.32.2 stock and variant B measured under lockf",
            "reference_near_tie_steps": near_ties,
            "steps_detail": steps,
            "pass": greedy_pass,
        },
        "one_command_buffer_per_token": true,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    let output = artifact_path();
    write_json(&output, &document)?;
    println!("=== V9 E2E summary ===");
    println!("P1: KL={p1_kl:.6e} top1={p1_actual_top} pass={p1_pass}");
    println!(
        "P2: worst CPU-M1 prefill={p2_worst_cpu:.6e} (layer {p2_worst_cpu_layer}); decode CPU info={p2_worst_decode_cpu:.6e}; MLX batch/decode info={p2_worst_batch_mlx:.6e}/{p2_worst_decode_mlx:.6e}"
    );
    println!(
        "P3: KL eligible={:.6e}, top1={:.6}, eligible={}",
        p3_evaluation.mean_kl, p3_evaluation.top1_accuracy, p3_evaluation.eligible
    );
    println!(
        "greedy: matched prefix={matched_prefix}/{GREEDY_STEPS}, first divergence={first_divergence:?}"
    );
    println!(
        "determinism: bit-identical={bit_identical}; artifact={}",
        output.display()
    );
    ensure!(failures.is_empty(), "V9 E2E failures: {failures:?}");
    println!(
        "V9 E2E gate: PASS in {:.1}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
