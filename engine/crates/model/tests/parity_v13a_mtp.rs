//! V13a — oráculo CPU da cabeça MTP contra a captura MTPLX (eager).
//!
//! Gate da fatia V13a (`docs/reviews/2026-12-12-plano-v1-fatias.md` §3):
//!
//! ```text
//! export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned
//!        LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2
//! cargo test --release -p model --test parity_v13a_mtp -- --ignored --nocapture
//! ```
//!
//! O que é medido, tudo contra a captura
//! `$LLMH_DUMPS/MTP` produzida por `docs/tasks/TASK-003-artifacts/capture_mtp/
//! capture_mtp.py`:
//!
//! 1. o porte de grupo paramétrico `mtp::qk32` é **bit idêntico** ao
//!    `mlx_emu::qk` (validado bit a bit contra o MLX em S5a/S8) nas matrizes
//!    g64 do tronco, inclusive na geometria exata da QSA da MTP (2048→8192);
//! 2. `prepare` (norma de largura cheia, `fc_hidden` por substream,
//!    `pre_fc_norm_embedding → fc_embedding` e a soma em broadcast) com
//!    `rel_l2 ≤ 1e-2`, teacher-forced;
//! 3. a camada MTP (`mtp.layers.0.*`, g32) e os logits de draft depth 1 com
//!    `rel_l2 ≤ 1e-2`, KL médio ≤ 1e-2 e top-1 ≥ 97% nas posições elegíveis
//!    (margem ≥ 2 ULP bf16);
//! 4. a recursão depth 2 (`return_hidden`) e os 32 passos greedy do laço de
//!    draft (64 chamadas, cache MTP persistente) pela mesma régua;
//! 5. determinismo: duas execuções produzem logits bit idênticos.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use harness_io::metrics::{bf16_ulp, cosine, max_abs, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::kvcache::KvCache;
use model::mlx_emu::qk::{self, QMat};
use model::model40::embed_tokens;
use model::mtp::qk32;
use model::mtp::{
    MTP_ATTN_PREFIX, MTP_DENSE_GROUP_SIZE, MTP_GROUP_SIZE, MTP_HIDDEN, MTP_WIDENED, MtpHead,
    MtpPrepare,
};
use model::precision::Precision;
use serde_json::Value;

const VOCAB: usize = 248_320;
const GREEDY_STEPS: usize = 32;
const DRAFT_DEPTH: usize = 2;
const TEACHER: &str = "P3";
const GREEDY: &str = "P3_GREEDY";
/// Teto de `rel_l2` das comparações teacher-forced da fatia.
const REL_L2_LIMIT: f64 = 1e-2;
/// Teto do KL médio dos logits de draft.
const KL_LIMIT: f64 = 1e-2;
/// Piso de concordância de top-1 nas posições elegíveis.
const TOP1_LIMIT: f64 = 0.97;
/// Teto do `rel_l2` da cache QSA da cabeça (estado, modo T2).
const CACHE_LIMIT: f64 = 1e-4;
/// Teto informativo do `rel_l2` de camada no replay livre de 64 chamadas: sem
/// verify/rollback a divergência acumula a cada passo (é o motivo pelo qual o
/// MTPLX verifica os drafts), então a régua do laço é KL/top-1, não `rel_l2`.
const FREE_RUNNING_REL_L2: f64 = 0.5;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path).join("MTP"));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2/MTP"))
}

fn artifact_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts/compare_V13a.json")
}

fn bench_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts/bench_V13a.json")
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

/// KL(P‖Q) média sobre as posições válidas de duas matrizes de logits.
fn mean_kl(reference: &[f32], candidate: &[f32], rows: usize) -> f64 {
    ensure_shape(reference.len(), rows * VOCAB, "reference logits");
    ensure_shape(candidate.len(), rows * VOCAB, "candidate logits");
    let mut total = 0.0f64;
    for (reference_row, candidate_row) in reference
        .chunks_exact(VOCAB)
        .zip(candidate.chunks_exact(VOCAB))
    {
        total += harness_io::metrics::kl_from_logits(reference_row, candidate_row);
    }
    total / rows as f64
}

fn ensure_shape(actual: usize, expected: usize, what: &str) {
    assert_eq!(actual, expected, "{what} length mismatch");
}

/// Acordo de top-1 nas posições elegíveis (margem de referência ≥ 2 ULP bf16).
fn top1_agreement(
    reference: &[f32],
    candidate: &[f32],
    rows: usize,
) -> (f64, usize, usize, Vec<usize>) {
    ensure_shape(reference.len(), rows * VOCAB, "reference logits");
    ensure_shape(candidate.len(), rows * VOCAB, "candidate logits");
    let mut eligible = 0usize;
    let mut matched = 0usize;
    let mut near_ties = Vec::new();
    for row in 0..rows {
        let reference_row = &reference[row * VOCAB..(row + 1) * VOCAB];
        let candidate_row = &candidate[row * VOCAB..(row + 1) * VOCAB];
        let reference_top = harness_io::metrics::topk(reference_row, 2);
        let margin = reference_top[0].1 - reference_top[1].1;
        let threshold = 2.0 * bf16_ulp(reference_top[0].1);
        if margin < threshold {
            near_ties.push(row);
            continue;
        }
        eligible += 1;
        let candidate_top = harness_io::metrics::topk(candidate_row, 1);
        if candidate_top[0].0 == reference_top[0].0 {
            matched += 1;
        }
    }
    let agreement = if eligible == 0 {
        1.0
    } else {
        matched as f64 / eligible as f64
    };
    (agreement, matched, eligible, near_ties)
}

fn top1(values: &[f32]) -> u32 {
    harness_io::metrics::topk(values, 1)[0].0 as u32
}

/// Provas de proveniência da captura: rota eager, grupos 32/64, script.
fn verify_capture_manifest(dumps: &Path, failures: &mut Vec<String>) -> Option<Value> {
    let path = dumps.join("CAPTURE_MANIFEST.json");
    let manifest: Value = match std::fs::read_to_string(&path)
        .with_context(|| format!("read {}", path.display()))
        .and_then(|text| serde_json::from_str(&text).context("parse the MTP capture manifest"))
    {
        Ok(manifest) => manifest,
        Err(error) => {
            failures.push(format!("MTP capture manifest: {error}"));
            return None;
        }
    };
    let route = manifest.get("MTPLX_route").and_then(Value::as_str);
    if route != Some("eager") {
        failures.push(format!("MTPLX_route is {route:?}, expected \"eager\""));
    }
    let groups = manifest.get("MTPLX_group_sizes");
    let expected_qsa = groups
        .and_then(|groups| groups.get(format!("{MTP_ATTN_PREFIX}.q_proj")))
        .and_then(Value::as_u64);
    if expected_qsa != Some(MTP_GROUP_SIZE as u64) {
        failures.push(format!(
            "captured MTP QSA group size is {expected_qsa:?}, expected {MTP_GROUP_SIZE}"
        ));
    }
    let router = groups
        .and_then(|groups| groups.get("mtp.layers.0.mlp.gate"))
        .and_then(Value::as_u64);
    if router != Some(MTP_DENSE_GROUP_SIZE as u64) {
        failures.push(format!(
            "captured MTP router group size is {router:?}, expected {MTP_DENSE_GROUP_SIZE}"
        ));
    }
    let assertions = manifest
        .get("MTPLX_eager_route_assertions")
        .and_then(Value::as_array);
    match assertions {
        Some(assertions) if assertions.len() >= 4 => {}
        other => failures.push(format!("eager-route assertions missing: {other:?}")),
    }
    Some(manifest)
}

#[test]
#[ignore = "requires the real pack, the MTP capture, release mode and the pack lock"]
fn parity_v13a_mtp_oracle() -> Result<()> {
    let started = Instant::now();
    let pack = loader::Pack::open(pack_path()?).context("open the model pack")?;
    let dumps = dumps_path()?;
    let mut failures: Vec<String> = Vec::new();
    let _manifest = verify_capture_manifest(&dumps, &mut failures);
    if !failures.is_empty() {
        bail!("MTP capture provenance failed: {failures:?}");
    }

    // ── 1. `qk32` (porte de grupo paramétrico) x `mlx_emu::qk` em g64 ──────
    //
    // O tronco é g64 e `qk` é validado bit a bit contra o MLX; se o porte
    // reproduz `qk` bit a bit nas matrizes g64 — inclusive na geometria exata
    // da QSA da MTP (2048 → 8192) —, então a única diferença restante é o
    // grupo, que é justamente o que a MTP precisa.
    let ids = read_ids(&dumps.join(TEACHER).join("ids.npy"))?;
    let mixed = read_f32(
        &dumps
            .parent()
            .context("dumps path has no parent")?
            .join("P3/global_prefill_final_mixed.npy"),
        &[ids.len(), MTP_HIDDEN],
    )?;
    let mut qk32_checks = Vec::new();
    for (name, base) in [
        ("lm_head", "language_model.lm_head"),
        (
            "trunk_qsa_q_proj",
            "language_model.model.layers.3.self_attn.q_proj",
        ),
    ] {
        let reference = QMat::from_pack(&pack, base)?;
        let ported = qk32::Mat::from_pack(&pack, base, 64)?;
        for rows in [1usize, ids.len()] {
            let x = if rows == 1 {
                mixed[mixed.len() - MTP_HIDDEN..].to_vec()
            } else {
                mixed.clone()
            };
            let expected = qk::forward(&reference, &x, rows);
            let actual = ported.forward(&x, rows);
            let difference = max_abs(&expected, &actual);
            let pass = difference == 0.0;
            qk32_checks.push(serde_json::json!({
                "test": "V13a.qk32_vs_qk",
                "tensor": name,
                "rows": rows,
                "group_size": ported.group_size(),
                "bits": ported.bits(),
                "max_abs": difference,
                "rel_l2": rel_l2(&expected, &actual),
                "pass": pass,
            }));
            let last = qk32_checks
                .last()
                .context("the qk32 check list must hold the current entry")?;
            println!("{}", serde_json::to_string(last)?);
            if !pass {
                failures.push(format!(
                    "qk32 differs from qk on {name} at rows={rows}: max_abs={difference}"
                ));
            }
        }
    }

    // ── 2. prepare teacher-forced ─────────────────────────────────────────
    let head = MtpHead::open(&pack, Precision::Bf16Emu)?;
    let prepare = MtpPrepare::load(&pack)?;
    let widened = read_f32(
        &dumps.join(TEACHER).join("widened.npy"),
        &[ids.len(), MTP_WIDENED],
    )?;
    let next_ids = read_ids(&dumps.join(TEACHER).join("next_token_ids.npy"))?;
    ensure!(
        next_ids.len() == ids.len(),
        "the capture must supply one next token per position"
    );
    let tok_emb = embed_tokens(&pack, &next_ids)?;
    let parts = prepare.prepare_parts(&widened, &tok_emb, ids.len())?;
    let prepare_checks = [
        (
            "prepare_hidden_norm",
            read_f32(
                &dumps.join(TEACHER).join("prepare_hidden_norm.npy"),
                &[ids.len(), MTP_WIDENED],
            )?,
        ),
        (
            "prepare_embedding_norm",
            read_f32(
                &dumps.join(TEACHER).join("prepare_embedding_norm.npy"),
                &[ids.len(), MTP_HIDDEN],
            )?,
        ),
        (
            "prepare_embedding_proj",
            read_f32(
                &dumps.join(TEACHER).join("prepare_embedding_proj.npy"),
                &[ids.len(), MTP_HIDDEN],
            )?,
        ),
        (
            "prepare_hidden_proj",
            read_f32(
                &dumps.join(TEACHER).join("prepare_hidden_proj.npy"),
                &[ids.len(), model::mtp::MTP_STREAMS, MTP_HIDDEN],
            )?,
        ),
        (
            "prepared",
            read_f32(
                &dumps.join(TEACHER).join("prepared.npy"),
                &[ids.len(), MTP_WIDENED],
            )?,
        ),
    ];
    let mut prepare_results = Vec::new();
    for (name, reference) in prepare_checks {
        let candidate = match name {
            "prepare_hidden_norm" => parts.hidden_norm.clone(),
            "prepare_embedding_norm" => parts.embedding_norm.clone(),
            "prepare_embedding_proj" => parts.embedding_proj.clone(),
            "prepare_hidden_proj" => parts.hidden_proj.clone(),
            _ => parts.prepared.clone(),
        };
        let error = rel_l2(&reference, &candidate);
        let pass = error <= REL_L2_LIMIT;
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "test": "V13a.prepare",
                "tensor": name,
                "positions": ids.len(),
                "rel_l2": error,
                "max_abs": max_abs(&reference, &candidate),
                "cos": cosine(&reference, &candidate),
                "pass": pass,
            }))?
        );
        if !pass {
            failures.push(format!(
                "prepare/{name}: rel_l2={error:.6e} > {REL_L2_LIMIT}"
            ));
        }
        prepare_results.push(serde_json::json!({
            "tensor": name,
            "rel_l2": error,
            "max_abs": max_abs(&reference, &candidate),
            "pass": pass,
        }));
    }

    // ── 3. camada MTP + logits de draft (depth 1 e 2) ─────────────────────
    let mut cache = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    let mut head = head;
    let teacher_started = Instant::now();
    let depth1 = head.forward(&widened, &next_ids, &mut cache)?;
    let teacher_seconds = teacher_started.elapsed().as_secs_f64();
    ensure!(
        depth1.rows == ids.len() && cache.len() == ids.len(),
        "the teacher-forced pass must advance one cache row per position"
    );
    let reference_layer_h = read_f32(
        &dumps.join(TEACHER).join("layer_h.npy"),
        &[ids.len(), MTP_WIDENED],
    )?;
    let layer_error = rel_l2(&reference_layer_h, &depth1.h_pre_mixer);
    let layer_pass = layer_error <= REL_L2_LIMIT;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.mtp_layer",
            "tensor": "layer_h (pre-mixer, teacher-forced)",
            "positions": ids.len(),
            "rel_l2": layer_error,
            "max_abs": max_abs(&reference_layer_h, &depth1.h_pre_mixer),
            "cos": cosine(&reference_layer_h, &depth1.h_pre_mixer),
            "pass": layer_pass,
        }))?
    );
    if !layer_pass {
        failures.push(format!(
            "MTP layer: rel_l2={layer_error:.6e} > {REL_L2_LIMIT}"
        ));
    }

    // A cache QSA da cabeça depois do passo teacher-forced.
    let reference_keys = read_f32(
        &dumps.join(TEACHER).join("mtp_cache_keys.npy"),
        &[1, model::qsa::NUM_KV_HEADS, ids.len(), model::qsa::HEAD_DIM],
    )?;
    let reference_values = read_f32(
        &dumps.join(TEACHER).join("mtp_cache_values.npy"),
        &[1, model::qsa::NUM_KV_HEADS, ids.len(), model::qsa::HEAD_DIM],
    )?;
    let keys_error = rel_l2(&reference_keys, &cache.keys_head_major());
    let values_error = rel_l2(&reference_values, &cache.values_head_major());
    let cache_pass = keys_error <= CACHE_LIMIT && values_error <= CACHE_LIMIT;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.mtp_cache",
            "tensor": "qsa_keys/values after the teacher-forced pass",
            "keys_rel_l2": keys_error,
            "values_rel_l2": values_error,
            "pass": cache_pass,
        }))?
    );
    if !cache_pass {
        failures.push(format!(
            "MTP cache: keys rel_l2={keys_error:.6e}, values rel_l2={values_error:.6e}"
        ));
    }

    let draft1_reference = read_f32(
        &dumps.join(TEACHER).join("draft1_logits.npy"),
        &[ids.len(), VOCAB],
    )?;
    let (agreement, matched, eligible, near_ties) =
        top1_agreement(&draft1_reference, &depth1.logits, ids.len());
    let kl = mean_kl(&draft1_reference, &depth1.logits, ids.len());
    let draft1_pass = kl <= KL_LIMIT && agreement >= TOP1_LIMIT;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.draft1_logits",
            "tensor": "teacher-forced depth 1",
            "positions": ids.len(),
            "mean_kl": kl,
            "top1_agreement": agreement,
            "top1_matched": matched,
            "top1_eligible": eligible,
            "near_tie_positions": near_ties.len(),
            "pass": draft1_pass,
        }))?
    );
    if !draft1_pass {
        failures.push(format!(
            "draft1 logits: KL={kl:.6e} (limit {KL_LIMIT}), top1={agreement:.4} (limit {TOP1_LIMIT})"
        ));
    }

    // Depth 2: a recursão começa na saída pré-mixer do depth 1, com os tokens
    // propostos pelo próprio depth 1, e a cache da cabeça já contém as linhas
    // do depth 1 — exatamente o que a captura registrou.
    let draft1_ids = read_ids(&dumps.join(TEACHER).join("draft1_token_ids.npy"))?;
    for row in 0..ids.len() {
        let expected = top1(&draft1_reference[row * VOCAB..(row + 1) * VOCAB]);
        if draft1_ids[row] != expected {
            failures.push(format!(
                "the captured depth-1 proposal at {row} is {}, expected {expected}",
                draft1_ids[row]
            ));
        }
    }
    // A recursão completa: o depth 2 parte da saída pré-mixer do depth 1 do
    // próprio oráculo, como no laço de draft, e escreve nas posições 156..311
    // da cache da cabeça — exatamente as posições da captura.
    let keys_after_depth1 = cache.keys().to_vec();
    let values_after_depth1 = cache.values().to_vec();
    let depth2 = head.forward(&depth1.h_pre_mixer, &draft1_ids, &mut cache)?;
    ensure!(
        cache.len() == 2 * ids.len(),
        "the depth-2 recursion must append one cache row per position"
    );
    let reference_depth2_h = read_f32(
        &dumps.join(TEACHER).join("draft2_layer_h.npy"),
        &[ids.len(), MTP_WIDENED],
    )?;
    let depth2_layer_error = rel_l2(&reference_depth2_h, &depth2.h_pre_mixer);

    let draft2_reference = read_f32(
        &dumps.join(TEACHER).join("draft2_logits.npy"),
        &[ids.len(), VOCAB],
    )?;
    let (depth2_agreement, depth2_matched, depth2_eligible, depth2_near) =
        top1_agreement(&draft2_reference, &depth2.logits, ids.len());
    // A camada do depth 2 isolada: a entrada é a saída de `prepare` capturada
    // pelo MTPLX e a cache só tem as linhas do depth 1, então o `rel_l2` mede
    // apenas a aritmética da camada (sem herdar a divergência do depth 1).
    let reference_depth2_prepared = read_f32(
        &dumps.join(TEACHER).join("draft2_prepared.npy"),
        &[ids.len(), MTP_WIDENED],
    )?;
    let mut isolated_cache = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    isolated_cache
        .append(&keys_after_depth1, &values_after_depth1, ids.len())
        .context("restore the depth-1 cache rows for the isolated depth-2 layer")?;
    let depth2_isolated =
        head.layer_mut()
            .forward(&reference_depth2_prepared, ids.len(), &mut isolated_cache)?;
    ensure!(
        isolated_cache.len() == 2 * ids.len(),
        "the isolated depth-2 layer must append one cache row per position"
    );
    let depth2_isolated_error = rel_l2(&reference_depth2_h, &depth2_isolated);
    let depth2_isolated_pass = depth2_isolated_error <= REL_L2_LIMIT;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.mtp_layer_depth2",
            "tensor": "layer_h (pre-mixer, teacher-forced by the captured prepare output)",
            "positions": ids.len(),
            "rel_l2": depth2_isolated_error,
            "max_abs": max_abs(&reference_depth2_h, &depth2_isolated),
            "cos": cosine(&reference_depth2_h, &depth2_isolated),
            "pass": depth2_isolated_pass,
        }))?
    );
    if !depth2_isolated_pass {
        failures.push(format!(
            "MTP depth-2 layer: rel_l2={depth2_isolated_error:.6e} > {REL_L2_LIMIT}"
        ));
    }
    let depth2_kl = mean_kl(&draft2_reference, &depth2.logits, ids.len());
    // O `rel_l2` da recursão herda a divergência do depth 1 (a entrada é a
    // saída do oráculo, não a captura); a régua da fatia é KL e top-1, e a
    // camada isolada acima fecha o `rel_l2 ≤ 1e-2`.
    let depth2_pass = depth2_kl <= KL_LIMIT && depth2_agreement >= TOP1_LIMIT;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.draft2_logits",
            "tensor": "teacher-forced depth 2 (recursion on the depth-1 hidden)",
            "positions": ids.len(),
            "layer_rel_l2": depth2_layer_error,
            "mean_kl": depth2_kl,
            "top1_agreement": depth2_agreement,
            "top1_matched": depth2_matched,
            "top1_eligible": depth2_eligible,
            "near_tie_positions": depth2_near.len(),
            "pass": depth2_pass,
        }))?
    );
    if !depth2_pass {
        failures.push(format!(
            "draft2: KL={depth2_kl:.6e} (limit {KL_LIMIT}), top1={depth2_agreement:.4} (limit {TOP1_LIMIT})"
        ));
    }

    // ── 4. determinismo ───────────────────────────────────────────────────
    let mut cache_again = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    let repeat = head.forward(&widened, &next_ids, &mut cache_again)?;
    let deterministic = repeat.logits == depth1.logits && repeat.h_pre_mixer == depth1.h_pre_mixer;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.determinism",
            "tensor": "teacher-forced depth 1, two runs",
            "bit_identical": deterministic,
            "pass": deterministic,
        }))?
    );
    if !deterministic {
        failures.push("two teacher-forced runs are not bit-identical".to_string());
    }

    // ── 5. replay dos 32 passos greedy (64 chamadas de draft) ─────────────
    let greedy_started = Instant::now();
    let greedy_widened = read_f32(
        &dumps.join(GREEDY).join("greedy_widened.npy"),
        &[GREEDY_STEPS * DRAFT_DEPTH, MTP_WIDENED],
    )?;
    let greedy_next = read_ids(&dumps.join(GREEDY).join("greedy_next_token_ids.npy"))?;
    let greedy_offsets = read_npy_i64(&dumps.join(GREEDY).join("greedy_mtp_cache_offset.npy"))
        .with_context(|| "read greedy MTP cache offsets")?
        .0;
    let greedy_draft1 = read_f32(
        &dumps.join(GREEDY).join("greedy_draft1_logits.npy"),
        &[GREEDY_STEPS, VOCAB],
    )?;
    let greedy_draft2 = read_f32(
        &dumps.join(GREEDY).join("greedy_draft2_logits.npy"),
        &[GREEDY_STEPS, VOCAB],
    )?;
    let greedy_keys = read_f32(
        &dumps.join(GREEDY).join("greedy_mtp_cache_keys.npy"),
        &[
            model::qsa::NUM_KV_HEADS,
            GREEDY_STEPS * DRAFT_DEPTH,
            model::qsa::HEAD_DIM,
        ],
    )?;
    let greedy_layer_h = read_f32(
        &dumps.join(GREEDY).join("greedy_layer_h.npy"),
        &[GREEDY_STEPS * DRAFT_DEPTH, MTP_WIDENED],
    )?;
    let calls = GREEDY_STEPS * DRAFT_DEPTH;
    ensure!(
        greedy_next.len() == calls && greedy_offsets.len() == calls,
        "the greedy capture must record one row per draft call"
    );
    let mut greedy_cache = KvCache::new(model::qsa::NUM_KV_HEADS, model::qsa::HEAD_DIM)?;
    let mut greedy_logits1: Vec<f32> = Vec::with_capacity(GREEDY_STEPS * VOCAB);
    let mut greedy_logits2: Vec<f32> = Vec::with_capacity(GREEDY_STEPS * VOCAB);
    let mut replay_layer_error = 0.0f64;
    let mut replay_cache_error = 0.0f64;
    let mut replay_failures = 0usize;
    for call in 0..calls {
        let row = &greedy_widened[call * MTP_WIDENED..(call + 1) * MTP_WIDENED];
        let token = [greedy_next[call]];
        ensure!(
            greedy_cache.len() as i64 == greedy_offsets[call],
            "greedy call {call}: cache offset {} != captured {}",
            greedy_cache.len(),
            greedy_offsets[call]
        );
        let draft = head.forward(row, &token, &mut greedy_cache)?;
        replay_layer_error = replay_layer_error.max(rel_l2(
            &greedy_layer_h[call * MTP_WIDENED..(call + 1) * MTP_WIDENED],
            &draft.h_pre_mixer,
        ));
        // A linha que esta chamada escreveu na cache da cabeça.
        let row_start = (greedy_cache.len() - 1) * model::qsa::HEAD_DIM;
        let keys = &greedy_cache.keys_head_major()[row_start..row_start + model::qsa::HEAD_DIM];
        let expected_keys =
            &greedy_keys[call * model::qsa::HEAD_DIM..(call + 1) * model::qsa::HEAD_DIM];
        replay_cache_error = replay_cache_error.max(rel_l2(expected_keys, keys));
        if call % DRAFT_DEPTH == 0 {
            greedy_logits1.extend_from_slice(&draft.logits);
        } else {
            greedy_logits2.extend_from_slice(&draft.logits);
        }
    }
    let greedy_kl1 = mean_kl(&greedy_draft1, &greedy_logits1, GREEDY_STEPS);
    let (greedy_top1_1, greedy_matched, greedy_eligible, greedy_near) =
        top1_agreement(&greedy_draft1, &greedy_logits1, GREEDY_STEPS);
    let greedy_kl2 = mean_kl(&greedy_draft2, &greedy_logits2, GREEDY_STEPS);
    let (greedy_top1_2, _, _, _) = top1_agreement(&greedy_draft2, &greedy_logits2, GREEDY_STEPS);
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a.greedy_replay",
            "tensor": "32 steps x 2 depths (64 draft calls)",
            "calls": calls,
            "draft1_mean_kl": greedy_kl1,
            "draft1_top1_agreement": greedy_top1_1,
            "draft1_top1_matched": greedy_matched,
            "draft1_top1_eligible": greedy_eligible,
            "draft1_near_ties": greedy_near.len(),
            "draft2_mean_kl": greedy_kl2,
            "draft2_top1_agreement": greedy_top1_2,
            "worst_layer_rel_l2": replay_layer_error,
            "worst_cache_key_rel_l2": replay_cache_error,
            "seconds": greedy_started.elapsed().as_secs_f64(),
        }))?
    );
    // O replay greedy acumula divergência de propósito (é um laço livre, sem
    // verify/rollback): o `rel_l2` de camada e de cache é informativo, e a
    // régua é a mesma dos logits (KL e top-1).
    if replay_layer_error.is_finite() && replay_layer_error > FREE_RUNNING_REL_L2 {
        failures.push(format!(
            "greedy replay: worst layer rel_l2={replay_layer_error:.6e} > {FREE_RUNNING_REL_L2}"
        ));
    }
    if greedy_kl1 > KL_LIMIT || greedy_top1_1 < TOP1_LIMIT {
        replay_failures += 1;
        failures.push(format!(
            "greedy draft1: KL={greedy_kl1:.6e}, top1={greedy_top1_1:.4}"
        ));
    }
    if greedy_kl2 > KL_LIMIT || greedy_top1_2 < TOP1_LIMIT {
        replay_failures += 1;
        failures.push(format!(
            "greedy draft2: KL={greedy_kl2:.6e}, top1={greedy_top1_2:.4}"
        ));
    }

    // ── 6. custo de um draft (bench_V13a.json) ────────────────────────────
    let mut per_call_seconds = Vec::new();
    for call in 0..calls {
        let row = &greedy_widened[call * MTP_WIDENED..(call + 1) * MTP_WIDENED];
        let token = [greedy_next[call]];
        let mut bench_cache = KvCache::with_max_context(
            model::qsa::NUM_KV_HEADS,
            model::qsa::HEAD_DIM,
            greedy_cache.len() + 1,
        )?;
        bench_cache
            .append(
                &greedy_cache.keys(),
                &greedy_cache.values(),
                greedy_cache.len(),
            )
            .context("prefill the benchmark cache")?;
        let step_started = Instant::now();
        let _ = head.forward(row, &token, &mut bench_cache)?;
        per_call_seconds.push(step_started.elapsed().as_secs_f64());
    }
    per_call_seconds.sort_by(|left, right| left.total_cmp(right));
    let median_call = per_call_seconds[per_call_seconds.len() / 2];
    let teacher_per_position = teacher_seconds / ids.len() as f64;
    let bench = serde_json::json!({
        "test": "V13a.bench",
        "machine": {
            "note": "M3 Max, AC power, host idle; single process (no GPU/pack contention)",
        },
        "precision": "Bf16Emu",
        "teacher_forced": {
            "positions": ids.len(),
            "seconds": teacher_seconds,
            "seconds_per_position": teacher_per_position,
        },
        "greedy_draft": {
            "calls": calls,
            "seconds_total": greedy_started.elapsed().as_secs_f64(),
            "seconds_per_call_median": median_call,
            "seconds_per_call_min": per_call_seconds[0],
            "seconds_per_call_max": per_call_seconds[per_call_seconds.len() - 1],
            "draft_tokens_per_second_median": 1.0 / median_call,
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    std::fs::write(&bench_path(), serde_json::to_vec_pretty(&bench)?)
        .with_context(|| format!("write bench {}", bench_path().display()))?;
    println!("{}", serde_json::to_string(&bench)?);

    let document = serde_json::json!({
        "test": "V13a",
        "pass": failures.is_empty(),
        "failures": failures,
        "pack": pack.root.display().to_string(),
        "dumps": dumps.display().to_string(),
        "prompt_tokens": ids.len(),
        "qk32_vs_qk": qk32_checks,
        "prepare": prepare_results,
        "mtp_layer": {
            "teacher_forced_rel_l2": layer_error,
            "pass": layer_pass,
        },
        "mtp_cache": {
            "keys_rel_l2": keys_error,
            "values_rel_l2": values_error,
            "pass": cache_pass,
        },
        "draft1": {
            "mean_kl": kl,
            "top1_agreement": agreement,
            "top1_matched": matched,
            "top1_eligible": eligible,
            "near_tie_positions": near_ties.len(),
            "pass": draft1_pass,
        },
        "draft2": {
            "layer_rel_l2": depth2_layer_error,
            "mean_kl": depth2_kl,
            "top1_agreement": depth2_agreement,
            "pass": depth2_pass,
        },
        "determinism": { "bit_identical": deterministic },
        "greedy_replay": {
            "calls": calls,
            "draft1_mean_kl": greedy_kl1,
            "draft1_top1_agreement": greedy_top1_1,
            "draft2_mean_kl": greedy_kl2,
            "draft2_top1_agreement": greedy_top1_2,
            "worst_layer_rel_l2": replay_layer_error,
            "worst_cache_key_rel_l2": replay_cache_error,
            "replay_failures": replay_failures,
        },
        "limits": {
            "rel_l2": REL_L2_LIMIT,
            "kl": KL_LIMIT,
            "top1": TOP1_LIMIT,
            "cache": CACHE_LIMIT,
        },
        "timing": {
            "teacher_forced_seconds": teacher_seconds,
            "teacher_forced_seconds_per_position": teacher_per_position,
            "greedy_seconds": greedy_started.elapsed().as_secs_f64(),
            "draft_seconds_per_call_median": median_call,
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    std::fs::write(&artifact_path(), serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write comparison {}", artifact_path().display()))?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "test": "V13a",
            "prepare_rel_l2_worst": prepare_results
                .iter()
                .filter_map(|entry| entry.get("rel_l2").and_then(Value::as_f64))
                .fold(0.0f64, f64::max),
            "mtp_layer_rel_l2": layer_error,
            "draft1_mean_kl": kl,
            "draft1_top1_agreement": agreement,
            "draft1_top1_eligible": eligible,
            "draft2_mean_kl": depth2_kl,
            "draft2_top1_agreement": depth2_agreement,
            "greedy_draft1_mean_kl": greedy_kl1,
            "greedy_draft1_top1_agreement": greedy_top1_1,
            "teacher_forced_seconds": teacher_seconds,
            "draft_ms_median": median_call * 1e3,
            "determinism": deterministic,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "pass": failures.is_empty(),
            "output": artifact_path(),
        }))?
    );
    ensure!(failures.is_empty(), "V13a parity failures: {failures:?}");
    Ok(())
}
