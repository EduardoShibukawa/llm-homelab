use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use harness_io::metrics::{bf16_ulp, kl_from_logits, max_abs, rel_l2, topk, ParityReport};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::DECODER_FLAT_HIDDEN;
use model::gdn::GDN_HIDDEN;
use model::model40::{
    embed_tokens, forward_layers, forward_layers_with_trace_and_routing, Qwen4Model, MAX_CONTEXT,
    NUM_LAYERS,
};
use model::moe_block::{NUM_EXPERTS, TOP_K};
use model::precision::Precision;

const REL_L2_LIMIT: f64 = 1e-2;
const KL_LIMIT: f64 = 1e-3;
const TOP1_LIMIT: f64 = 0.995;
// Emenda E1 ao gate P3 (docs/reviews/2026-12-11-emenda-e1-gate-p3-s5a.md, decisão do owner 12-11):
// P3 free-running com roteamento próprio é caótico (MoE top-8 em BF16 + transcendentais do Metal
// não corretamente arredondadas). Piso medido no PRÓPRIO MLX trocando só o `exp` de compute_g por
// um exp corretamente arredondado (floor.py, variante B): KL 0.212894 / top-1 0.8926.
// P3 passa se o engine não for pior que esse piso. P1 (KL<=1e-3, top-1) e P2 (40/40 <=1e-2) seguem rígidos.
const P3_FLOOR_KL: f64 = 0.212894;
const P3_FLOOR_TOP1: f64 = 0.8926;
/// Emenda E1.2: floor of the all-positions KL mean (informational only).
const P3_FLOOR_KL_ALL_POSITIONS: f64 = 0.205212;
const VOCAB: usize = 248_320;
const P2_ROUTING_LAYERS: [usize; 7] = [0, 1, 2, 3, 4, 7, 39];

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

fn artifact_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/tasks/TASK-002-artifacts/dumps")
}

fn read_f32(path: &Path, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let (values, shape) =
        read_npy_f32(path).with_context(|| format!("read parity dump {}", path.display()))?;
    ensure!(
        shape == expected_shape,
        "{} has shape {:?}, expected {:?}",
        path.display(),
        shape,
        expected_shape
    );
    Ok(values)
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) =
        read_npy_i64(path).with_context(|| format!("read token ids {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must contain a non-empty one-dimensional id tensor, got {:?}",
        path.display(),
        shape
    );
    ensure!(
        ids.len() <= MAX_CONTEXT,
        "{} contains {} tokens, above the {MAX_CONTEXT}-token cap",
        path.display(),
        ids.len()
    );
    ids.into_iter()
        .map(|id| {
            u32::try_from(id)
                .with_context(|| format!("token id {id} in {} is not u32", path.display()))
        })
        .collect()
}

fn read_moe_indices(dumps: &Path, layer: usize, rows: usize) -> Result<Vec<usize>> {
    let path = dumps.join(format!("P2/layer_{layer:02}_prefill_moe_topk_idx.npy"));
    let (indices, shape) =
        read_npy_i64(&path).with_context(|| format!("read MoE indices {}", path.display()))?;
    ensure!(shape == [rows, 8], "{} has shape {shape:?}", path.display());
    indices
        .into_iter()
        .map(|index| usize::try_from(index).context("expert index does not fit usize"))
        .collect()
}

/// R9 / Rota B routing fidelity on the seven captured P2 layers: the Rust
/// router must reproduce the MLX probabilities bit-for-bit and select the same
/// top-8 expert set on every row (empate na fronteira -> maior indice, a ordem
/// do `mx.argpartition(kth=-8)[..., -8:]`).  Returns the JSON block for
/// `compare_S5a.json` and asserts the property.
fn routing_fidelity_block(pack: &Pack, dumps: &Path, ids: &[u32]) -> Result<serde_json::Value> {
    let rows = ids.len();
    ensure!(rows >= 16, "P2 must exercise multi-token prefill");
    // Tolerance per cell: one BF16 ULP of the reference probability
    // (`bf16_ulp`, binade-aware). A handful of such cells is the accepted
    // `fast::exp` noise of the softmax kernel; a flipped top-8 row is not.
    let mut failures = Vec::new();
    let mut layers = Vec::new();
    for layer in P2_ROUTING_LAYERS {
        let moe_in = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_moe_in.npy")),
            &[rows, 2048],
        )?;
        let reference_probs = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_moe_router_probs.npy")),
            &[rows, NUM_EXPERTS],
        )?;
        let (reference_idx, idx_shape) =
            read_npy_i64(&dumps.join(format!("P2/layer_{layer:02}_prefill_moe_topk_idx.npy")))?;
        ensure!(
            idx_shape == [rows, TOP_K],
            "unexpected index shape {idx_shape:?}"
        );

        let weights = model::moe_block::MoeWeights::open(pack, layer)?;
        let probabilities = weights.router_probs(&moe_in, rows)?;
        let routing = weights.route(&moe_in, rows)?;
        let bit_exact = probabilities
            .iter()
            .zip(&reference_probs)
            .filter(|(ours, reference)| ours == reference)
            .count();
        let worst_gap = max_abs(&probabilities, &reference_probs);
        let cells_within_one_ulp = probabilities
            .iter()
            .zip(&reference_probs)
            .all(|(&ours, &reference)| (ours - reference).abs() <= bf16_ulp(reference));
        let mut set_matches = 0usize;
        for row in 0..rows {
            let mut ours: Vec<usize> = routing.topk_idx[row * TOP_K..row * TOP_K + TOP_K].to_vec();
            ours.sort_unstable();
            let mut theirs: Vec<usize> = reference_idx[row * TOP_K..row * TOP_K + TOP_K]
                .iter()
                .map(|&value| value as usize)
                .collect();
            theirs.sort_unstable();
            if ours == theirs {
                set_matches += 1;
            }
        }
        let pass = set_matches == rows
            && bit_exact + 8 >= probabilities.len()
            && cells_within_one_ulp;
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "test": format!("S5a.routing.layer_{layer:02}.Bf16Emu"),
                "tensor": format!("layer_{layer:02}_prefill_moe_router_probs"),
                "rows": rows,
                "router_bit_exact": bit_exact,
                "router_values": probabilities.len(),
                "router_max_abs": worst_gap,
                "topk_set_matches": set_matches,
                "pass": pass,
            }))?
        );
        if !pass {
            failures.push(format!(
                "layer {layer:02}: topk {set_matches}/{rows}, bit-exact {bit_exact}/{}",
                probabilities.len()
            ));
        }
        layers.push(serde_json::json!({
            "layer": layer,
            "rows": rows,
            "router_bit_exact": bit_exact,
            "router_values": probabilities.len(),
            "router_max_abs": worst_gap,
            "topk_set_matches": set_matches,
            "pass": pass,
        }));
    }
    Ok(serde_json::json!({
        "gate": false,
        "informational": true,
        "description": "MoE router bit-exactness and top-8 set equality on the captured P2 layers (R9/Rota B)",
        "tolerance": "|ours - reference| <= bf16_ulp(reference) per cell, at most 8 non-bit-exact cells, identical top-8 sets",
        "layers": layers,
        "failures": failures,
        "pass": failures.is_empty(),
    }))
}

fn run_p2_layer(
    pack: &Pack,
    dumps: &Path,
    ids: &[u32],
    layer: usize,
    precision: Precision,
    force_available_routing: bool,
) -> Result<(Vec<f32>, Vec<f32>, bool)> {
    let rows = ids.len();
    let input = read_f32(
        &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_in.npy")),
        &[rows, DECODER_FLAT_HIDDEN],
    )?;
    let expected = read_f32(
        &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_out.npy")),
        &[rows, DECODER_FLAT_HIDDEN],
    )?;
    let force = force_available_routing && P2_ROUTING_LAYERS.contains(&layer);
    let actual = if force {
        let routing = read_moe_indices(dumps, layer, rows)?;
        let mut trace = forward_layers_with_trace_and_routing(
            pack,
            layer..layer + 1,
            &input,
            ids,
            precision,
            &[&routing],
        )?;
        trace
            .pop()
            .context("single-layer teacher-forced trace is empty")?
    } else {
        forward_layers(pack, layer..layer + 1, &input, ids, precision)?
    };
    Ok((expected, actual, force))
}

fn record(
    reports: &mut Vec<ParityReport>,
    test: String,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
    pass: bool,
) -> Result<ParityReport> {
    let report = ParityReport::new(test, tensor, reference, candidate, pass);
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report.clone());
    Ok(report)
}

#[derive(Debug)]
struct SequenceEvaluation {
    /// Mean KL over eligible positions (near-ties excluded, as for top-1).
    mean_kl: f64,
    /// Mean KL over all positions (informational).
    mean_kl_all: f64,
    max_kl: f64,
    max_kl_position: usize,
    eligible: usize,
    top1_matches: usize,
    top1_accuracy: f64,
    near_ties: Vec<serde_json::Value>,
    mismatches: Vec<serde_json::Value>,
}

fn top_two(values: &[f32]) -> Result<(usize, f32, f32)> {
    ensure!(!values.is_empty(), "top-two requires non-empty logits");
    let mut best_index = 0;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value.total_cmp(&best).is_gt() {
            second = best;
            best = value;
            best_index = index;
        } else if value.total_cmp(&second).is_gt() {
            second = value;
        }
    }
    Ok((best_index, best, second))
}

fn evaluate_sequence(
    reference: &[f32],
    candidate: &[f32],
    rows: usize,
) -> Result<SequenceEvaluation> {
    ensure!(
        reference.len() == rows * VOCAB && candidate.len() == rows * VOCAB,
        "sequence logits must both have shape [{rows}, {VOCAB}]"
    );
    let mut total_kl = 0.0f64;
    let mut eligible_kl = 0.0f64;
    let mut max_kl = f64::NEG_INFINITY;
    let mut max_kl_position = 0;
    let mut eligible = 0usize;
    let mut top1_matches = 0usize;
    let mut near_ties = Vec::new();
    let mut mismatches = Vec::new();

    for position in 0..rows {
        let start = position * VOCAB;
        let reference_row = &reference[start..start + VOCAB];
        let candidate_row = &candidate[start..start + VOCAB];
        let kl = kl_from_logits(reference_row, candidate_row);
        ensure!(
            kl.is_finite(),
            "non-finite KL at P3 position {position}: {kl}"
        );
        total_kl += kl;
        if kl > max_kl {
            max_kl = kl;
            max_kl_position = position;
        }

        let (reference_top1, reference_best, reference_second) = top_two(reference_row)?;
        let (candidate_top1, candidate_best, _) = top_two(candidate_row)?;
        let margin = reference_best - reference_second;
        let ulp = bf16_ulp(reference_best);
        let tied = margin < 2.0 * ulp;
        let matches = reference_top1 == candidate_top1;
        if tied {
            near_ties.push(serde_json::json!({
                "position": position,
                "reference_top1": reference_top1,
                "candidate_top1": candidate_top1,
                "reference_margin": margin,
                "bf16_ulp": ulp,
                "top1_matches": matches,
            }));
        } else {
            eligible += 1;
            eligible_kl += kl;
            if matches {
                top1_matches += 1;
            } else {
                mismatches.push(serde_json::json!({
                    "position": position,
                    "reference_top1": reference_top1,
                    "candidate_top1": candidate_top1,
                    "reference_margin": margin,
                    "bf16_ulp": ulp,
                    "reference_top1_logit": reference_best,
                    "candidate_top1_logit": candidate_best,
                    "kl": kl,
                }));
            }
        }
    }
    ensure!(eligible > 0, "P3 has no positions outside near-ties");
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

fn sequence_summary(evaluation: &SequenceEvaluation) -> serde_json::Value {
    serde_json::json!({
        "kl_basis": "eligible",
        "mean_kl_ref_to_candidate": evaluation.mean_kl,
        "mean_kl_eligible": evaluation.mean_kl,
        "mean_kl_all_positions": evaluation.mean_kl_all,
        "mean_kl_limit_original_informational": KL_LIMIT,
        "max_kl": evaluation.max_kl,
        "max_kl_position": evaluation.max_kl_position,
        "eligible_positions": evaluation.eligible,
        "top1_matches": evaluation.top1_matches,
        "top1_accuracy": evaluation.top1_accuracy,
        "top1_accuracy_limit_original_informational": TOP1_LIMIT,
        "near_tie_positions_excluded": evaluation.near_ties,
        "eligible_top1_mismatches": evaluation.mismatches,
    })
}

fn evaluate_p1(reference: &[f32], candidate: &[f32]) -> Result<(bool, serde_json::Value)> {
    ensure!(reference.len() == VOCAB && candidate.len() == VOCAB);
    let reference_top1 = topk(reference, 1)[0].0;
    let candidate_top1 = topk(candidate, 1)[0].0;
    let kl = kl_from_logits(reference, candidate);
    let pass = candidate_top1 == 11 && kl <= KL_LIMIT;
    Ok((
        pass,
        serde_json::json!({
            "reference_top1": reference_top1,
            "candidate_top1": candidate_top1,
            "required_top1": 11,
            "kl_ref_to_candidate": kl,
            "kl_limit": KL_LIMIT,
            "pass": pass,
        }),
    ))
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_s5a_full_prefill_logits() -> Result<()> {
    let started = Instant::now();
    let pack_path = pack_path()?;
    let pack = Pack::open(&pack_path)
        .with_context(|| format!("open real pack {}", pack_path.display()))?;
    let dumps = dumps_path()?;
    let artifacts = artifact_root();
    let p2_ids = read_ids(&dumps.join("P2/ids.npy"))?;
    ensure!(p2_ids.len() >= 16, "P2 must exercise multi-token prefill");

    // The production input path gathers directly from the pack. Check it
    // independently before using the same path in full-model prefill.
    let mut embedding_reports = Vec::new();
    for prompt in ["P2", "P3"] {
        let ids = read_ids(&dumps.join(format!("{prompt}/ids.npy")))?;
        let expected = read_f32(
            &dumps.join(format!("{prompt}/global_prefill_embed_out.npy")),
            &[ids.len(), GDN_HIDDEN],
        )?;
        let actual = embed_tokens(&pack, &ids)?;
        let report = ParityReport::new(
            format!("S5a.{prompt}.embedding.Bf16Emu"),
            format!("{prompt}/global_prefill_embed_out"),
            &expected,
            &actual,
            false,
        );
        let pass = report.max_abs == 0.0;
        let mut report = report;
        report.pass = pass;
        println!("{}", serde_json::to_string(&report)?);
        embedding_reports.push(report);
    }

    // Teacher-forced layer inputs isolate all 40 blocks. R9 routing indices
    // are available only for the seven fully captured P2 layers; those runs
    // force indices but recompute probabilities, weights and activations.
    // Every other layer uses its own router. Own-routing runs on the seven
    // captured layers are retained as informational comparisons.
    let mut teacher_reports = Vec::new();
    let mut f32_teacher_reports = Vec::new();
    let mut own_routing_reports = Vec::new();
    for layer in 0..NUM_LAYERS {
        let (expected, actual, forced) =
            run_p2_layer(&pack, &dumps, &p2_ids, layer, Precision::Bf16Emu, true)?;
        record(
            &mut teacher_reports,
            format!(
                "S5a.P2.teacher_forced.layer_{layer:02}.Bf16Emu.{}",
                if forced {
                    "moe_ref_indices"
                } else {
                    "own_routing"
                }
            ),
            format!("layer_{layer:02}_prefill_layer_out"),
            &expected,
            &actual,
            rel_l2(&expected, &actual) <= REL_L2_LIMIT,
        )?;

        let (f32_expected, f32_actual, f32_forced) =
            run_p2_layer(&pack, &dumps, &p2_ids, layer, Precision::F32, true)?;
        ensure!(f32_forced == forced);
        let mut f32_report = ParityReport::new(
            format!(
                "S5a.P2.teacher_forced.layer_{layer:02}.F32.{}",
                if forced {
                    "moe_ref_indices"
                } else {
                    "own_routing"
                }
            ),
            format!("layer_{layer:02}_prefill_layer_out"),
            &f32_expected,
            &f32_actual,
            false,
        );
        f32_report.pass = f32_report.rel_l2 <= REL_L2_LIMIT;
        let mut line = serde_json::to_value(&f32_report)?;
        line["gate"] = serde_json::Value::Bool(false);
        line["informational"] = serde_json::Value::Bool(true);
        println!("{}", serde_json::to_string(&line)?);
        f32_teacher_reports.push(f32_report);

        if forced {
            let (_, own, _) =
                run_p2_layer(&pack, &dumps, &p2_ids, layer, Precision::Bf16Emu, false)?;
            let mut own_report = ParityReport::new(
                format!("S5a.P2.teacher_forced.layer_{layer:02}.Bf16Emu.own_routing"),
                format!("layer_{layer:02}_prefill_layer_out"),
                &expected,
                &own,
                false,
            );
            own_report.pass = own_report.rel_l2 <= REL_L2_LIMIT;
            let mut line = serde_json::to_value(&own_report)?;
            line["gate"] = serde_json::Value::Bool(false);
            line["informational"] = serde_json::Value::Bool(true);
            println!("{}", serde_json::to_string(&line)?);
            own_routing_reports.push(own_report);
        }
    }
    // R9 / Rota B: the router itself must be bit-exact on the captured layers.
    let routing_block = routing_fidelity_block(&pack, &dumps, &p2_ids)?;
    ensure!(
        routing_block["pass"]
            .as_bool()
            .context("routing pass flag")?,
        "S5a routing fidelity failed: {}",
        routing_block["failures"]
    );

    ensure!(teacher_reports.len() == NUM_LAYERS);
    let worst_teacher = teacher_reports
        .iter()
        .max_by(|left, right| left.rel_l2.total_cmp(&right.rel_l2))
        .context("missing teacher-forced reports")?
        .clone();

    // P1 is the original one-token reference and must retain next token 11.
    let p1_ids = read_ids(&dumps.join("P1/ids.npy"))?;
    ensure!(p1_ids == [9419]);
    let p1_reference = read_f32(&artifacts.join("logits_last.npy"), &[VOCAB])?;
    let p1_v2_reference = read_f32(&dumps.join("P1/global_prefill_logits.npy"), &[VOCAB])?;
    ensure!(p1_reference == p1_v2_reference, "P1 v1/v2 logits differ");

    let mut bf16_model = Qwen4Model::open(&pack_path)?;
    ensure!(bf16_model.vocab() == VOCAB && bf16_model.max_context() == MAX_CONTEXT);
    let p1_actual = bf16_model.prefill(&p1_ids)?;
    let (p1_pass, p1_summary) = evaluate_p1(&p1_reference, &p1_actual)?;
    let p1_report = record(
        &mut Vec::new(),
        "S5a.P1.logits.Bf16Emu".to_string(),
        "logits_last".to_string(),
        &p1_reference,
        &p1_actual,
        p1_pass,
    )?;

    // P3 uses teacher-forced input tokens only: all hidden states, routing,
    // recurrent state and logits are produced by the 40-layer Rust model.
    let p3_ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(p3_ids.len() == 156, "P3 fixture must contain 156 tokens");
    let p3_reference = read_f32(
        &dumps.join("P3/global_prefill_logits.npy"),
        &[p3_ids.len(), VOCAB],
    )?;
    let p3_started = Instant::now();
    let p3_actual = bf16_model.prefill(&p3_ids)?;
    let p3_prefill_seconds = p3_started.elapsed().as_secs_f64();
    let p3_evaluation = evaluate_sequence(&p3_reference, &p3_actual, p3_ids.len())?;
    // Emenda E1: gate P3 = piso medido; limites originais (KL_LIMIT/TOP1_LIMIT/rel_l2) ficam informativos.
    let p3_original_pass = p3_evaluation.mean_kl <= KL_LIMIT
        && p3_evaluation.top1_accuracy >= TOP1_LIMIT
        && rel_l2(&p3_reference, &p3_actual) <= REL_L2_LIMIT;
    println!(
        "{{\"test\":\"S5a.P3.original_criterion_informational\",\"pass\":{p3_original_pass}}}"
    );
    let p3_pass = p3_evaluation.mean_kl <= P3_FLOOR_KL
        && p3_evaluation.top1_accuracy >= P3_FLOOR_TOP1;
    let p3_report = record(
        &mut Vec::new(),
        "S5a.P3.logits.Bf16Emu".to_string(),
        "global_prefill_logits".to_string(),
        &p3_reference,
        &p3_actual,
        p3_pass,
    )?;
    let p3_summary = sequence_summary(&p3_evaluation);

    // F32 end-to-end outcomes are informative. BF16Emu is the asserted mode
    // when it passes, as permitted explicitly by the S5a acceptance contract.
    let mut f32_model = Qwen4Model::open_with_precision(&pack_path, Precision::F32)?;
    let f32_p1_actual = f32_model.prefill(&p1_ids)?;
    let (f32_p1_pass, mut f32_p1_summary) = evaluate_p1(&p1_reference, &f32_p1_actual)?;
    let f32_p1_report = ParityReport::new(
        "S5a.P1.logits.F32",
        "logits_last",
        &p1_reference,
        &f32_p1_actual,
        f32_p1_pass,
    );
    let mut line = serde_json::to_value(&f32_p1_report)?;
    line["gate"] = serde_json::Value::Bool(false);
    line["informational"] = serde_json::Value::Bool(true);
    println!("{}", serde_json::to_string(&line)?);
    f32_p1_summary["gate"] = serde_json::Value::Bool(false);

    let f32_p3_started = Instant::now();
    let f32_p3_actual = f32_model.prefill(&p3_ids)?;
    let f32_p3_prefill_seconds = f32_p3_started.elapsed().as_secs_f64();
    let f32_p3_evaluation = evaluate_sequence(&p3_reference, &f32_p3_actual, p3_ids.len())?;
    let f32_p3_pass = f32_p3_evaluation.mean_kl <= KL_LIMIT
        && f32_p3_evaluation.top1_accuracy >= TOP1_LIMIT
        && rel_l2(&p3_reference, &f32_p3_actual) <= REL_L2_LIMIT;
    let f32_p3_report = ParityReport::new(
        "S5a.P3.logits.F32",
        "global_prefill_logits",
        &p3_reference,
        &f32_p3_actual,
        f32_p3_pass,
    );
    let mut line = serde_json::to_value(&f32_p3_report)?;
    line["gate"] = serde_json::Value::Bool(false);
    line["informational"] = serde_json::Value::Bool(true);
    println!("{}", serde_json::to_string(&line)?);
    let mut f32_p3_summary = sequence_summary(&f32_p3_evaluation);
    f32_p3_summary["gate"] = serde_json::Value::Bool(false);
    f32_p3_summary["prefill_seconds"] = serde_json::json!(f32_p3_prefill_seconds);

    let mut failures = Vec::new();
    failures.extend(
        embedding_reports
            .iter()
            .chain(&teacher_reports)
            .chain(std::iter::once(&p1_report))
            .chain(std::iter::once(&p3_report))
            .filter(|report| !report.pass)
            .map(|report| {
                format!(
                    "{}/{} rel_l2={:.9e}",
                    report.test, report.tensor, report.rel_l2
                )
            }),
    );
    let teacher_failures = teacher_reports.iter().filter(|report| !report.pass).count();
    let own_routing_failures = own_routing_reports
        .iter()
        .filter(|report| !report.pass)
        .count();
    let f32_teacher_failures = f32_teacher_reports
        .iter()
        .filter(|report| !report.pass)
        .count();
    let document = serde_json::json!({
        "slice": "S5a",
        "precision": "Bf16Emu",
        "num_layers": NUM_LAYERS,
        "max_context": MAX_CONTEXT,
        "rel_l2_limit": REL_L2_LIMIT,
        "kl_limit_original_informational": KL_LIMIT,
        "top1_accuracy_limit_original_informational": TOP1_LIMIT,
        "p1_kl_limit": KL_LIMIT,
        "p3_floor_kl_limit": P3_FLOOR_KL,
        "p3_floor_top1_limit": P3_FLOOR_TOP1,
        "kl_basis": "eligible",
        "p2_routing": "teacher-forced indices only for captured layers [0,1,2,3,4,7,39] (R9); own router elsewhere; probabilities/weights/activations always recomputed",
        "p3_routing": "fully own routing; only input token ids are teacher-forced",
        "pass": failures.is_empty(),
        "failures": failures,
        "embedding_results": embedding_reports,
        "p2_teacher_forced": {
            "comparisons": teacher_reports.len(),
            "failures": teacher_failures,
            "worst": worst_teacher,
            "results": teacher_reports,
        },
        "p1": {
            "report": p1_report,
            "metrics": p1_summary,
        },
        "p3": {
            "tokens": p3_ids.len(),
            "prefill_seconds": p3_prefill_seconds,
            "report": p3_report,
            "metrics": p3_summary,
            "criterion": {
                "amendment": "E1/E1.2",
                "kl_basis": "eligible",
                "p3_floor_kl_limit": P3_FLOOR_KL,
                "p3_floor_top1_limit": P3_FLOOR_TOP1,
                "mean_kl_eligible": p3_evaluation.mean_kl,
                "top1_accuracy_eligible": p3_evaluation.top1_accuracy,
                "mean_kl_all_positions_informational": p3_evaluation.mean_kl_all,
                "p3_floor_kl_all_positions_informational": P3_FLOOR_KL_ALL_POSITIONS,
                "original_limits_informational": {
                    "kl_limit": KL_LIMIT,
                    "top1_accuracy_limit": TOP1_LIMIT,
                    "rel_l2_limit": REL_L2_LIMIT,
                    "pass": p3_original_pass,
                },
                "pass": p3_pass,
            },
        },
        "f32_informational": {
            "gate": false,
            "p2_teacher_forced_failures": f32_teacher_failures,
            "p2_results": f32_teacher_reports,
            "p1_report": f32_p1_report,
            "p1_metrics": f32_p1_summary,
            "p3_report": f32_p3_report,
            "p3_metrics": f32_p3_summary,
        },
        "routing_fidelity": routing_block,
        "own_routing_informational": {
            "gate": false,
            "failures": own_routing_failures,
            "results": own_routing_reports,
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    let output = artifacts.join("v2/compare_S5a.json");
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write comparison {}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "test": "S5a",
            "p2_comparisons": NUM_LAYERS,
            "p2_failures": teacher_failures,
            "p2_worst": worst_teacher,
            "p1_pass": p1_report.pass,
            "p3_mean_kl": p3_evaluation.mean_kl,
            "p3_mean_kl_all_positions": p3_evaluation.mean_kl_all,
            "p3_top1_accuracy": p3_evaluation.top1_accuracy,
            "p3_eligible_positions": p3_evaluation.eligible,
            "p3_near_ties_excluded": p3_evaluation.near_ties.len(),
            "p3_prefill_seconds": p3_prefill_seconds,
            "own_routing_informational_failures": own_routing_failures,
            "f32_informational_p2_failures": f32_teacher_failures,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "pass": failures.is_empty(),
            "output": output,
        })
    );
    ensure!(failures.is_empty(), "S5a parity failures: {failures:?}");
    Ok(())
}
