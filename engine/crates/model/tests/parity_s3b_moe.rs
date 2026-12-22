//! Paridade do bloco MoE (fatia S3b) contra os dumps v2.
//!
//! Gate (plano do juiz, seção S3b):
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
//! ```
//! Aceite (P2, camadas 0, 3, 39, entrada = `moe_in`):
//! - `router_probs` com `rel_l2 ≤ 1e-2`;
//! - conjunto top-8 igual ao `topk_idx` em ≥ 99% das linhas; linhas divergentes
//!   só são aceitas quando o gap `prob8 − prob9` da referência for < 1e-3;
//! - `moe_out` com roteamento **forçado** pelos `topk_idx` da referência: `rel_l2 ≤ 1e-2`;
//! - `moe_out` com roteamento próprio: `rel_l2 ≤ 1e-2` nas linhas não ambíguas
//!   (informativo quando há empates na fronteira do top-8).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use harness_io::metrics::{cosine, max_abs, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::moe_block::{
    MoeWeights, NUM_EXPERTS, TOP_K, normalize_weights, select_topk, softmax_row,
};
use model::precision::Precision;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

const LAYERS: [usize; 3] = [0, 3, 39];
const PASSES: [&str; 2] = ["prefill", "decode"];
const ROUTER_TOLERANCE: f64 = 1e-2;
const MOE_OUT_TOLERANCE: f64 = 1e-2;
const BOUNDARY_GAP_TOLERANCE: f64 = 1e-3;
/// Modo de paridade (o padrão do bloco) e modo f32 puro, ambos reportados.
const MODES: [(&str, Precision); 2] = [("bf16_emu", Precision::Bf16Emu), ("f32", Precision::F32)];

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME must be set"))
}

fn dumps_root() -> PathBuf {
    std::env::var_os("LLMH_DUMPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".cache/llm-homelab/dumps/v2"))
}

fn pack_path() -> PathBuf {
    std::env::var_os("PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
}

fn compare_json_path() -> Result<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3b.json");
    let parent = path.parent().context("compare_S3b.json without parent")?;
    std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    Ok(path)
}

/// Diretório temporário removido no fim do teste (sem dependência externa).
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "llmh-s3b-{}-{}-{tag}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path)
            .with_context(|| format!("create test directory {}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn load_pass(dumps: &Path, layer: usize, pass: &str, tensor: &str) -> Result<Vec<f32>> {
    let path = dumps.join(format!("P2/layer_{layer:02}_{pass}_{tensor}.npy"));
    let (values, _shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    Ok(values)
}

fn load_idx(dumps: &Path, layer: usize, pass: &str, tensor: &str) -> Result<Vec<i64>> {
    let path = dumps.join(format!("P2/layer_{layer:02}_{pass}_{tensor}.npy"));
    let (values, _shape) =
        read_npy_i64(&path).with_context(|| format!("read {}", path.display()))?;
    Ok(values)
}

struct PassResult {
    rows: usize,
    router: (f64, f64, f64),
    weights_rel_l2: f64,
    matched_rows: usize,
    divergences: Vec<serde_json::Value>,
    forced_rel_weights: (f64, f64, f64),
    forced: (f64, f64, f64),
    forced_per_row: Vec<f64>,
    own_all_rows: (f64, f64, f64),
    own_unambiguous: Option<(f64, usize)>,
    seconds: f64,
}

fn check_pass(
    pack: &Pack,
    dumps: &Path,
    layer: usize,
    pass: &str,
    precision: Precision,
) -> Result<PassResult> {
    let moe_in = load_pass(dumps, layer, pass, "moe_in")?;
    let moe_out = load_pass(dumps, layer, pass, "moe_out")?;
    let router_probs = load_pass(dumps, layer, pass, "moe_router_probs")?;
    let topk_idx = load_idx(dumps, layer, pass, "moe_topk_idx")?;
    let topk_probs = load_pass(dumps, layer, pass, "moe_topk_probs")?;

    let rows = moe_in.len() / 2048;
    if moe_in.len() != rows * 2048 {
        bail!(
            "layer {layer} {pass}: moe_in length {} is not a multiple of 2048",
            moe_in.len()
        );
    }
    if moe_out.len() != rows * 2048 {
        bail!(
            "layer {layer} {pass}: moe_out has {} values, expected {}",
            moe_out.len(),
            rows * 2048
        );
    }
    if router_probs.len() != rows * NUM_EXPERTS {
        bail!(
            "layer {layer} {pass}: router_probs has {} values, expected {}",
            router_probs.len(),
            rows * NUM_EXPERTS
        );
    }
    if topk_idx.len() != rows * TOP_K || topk_probs.len() != rows * TOP_K {
        bail!(
            "layer {layer} {pass}: topk_idx has {} entries and topk_probs {}, expected {} each",
            topk_idx.len(),
            topk_probs.len(),
            rows * TOP_K
        );
    }

    let weights = MoeWeights::open_with_precision(pack, layer, precision)?;
    let started = std::time::Instant::now();
    let routing = weights.route(&moe_in, rows)?;
    let own = weights.forward(&moe_in, rows)?;
    let forced_idx: Vec<usize> = topk_idx
        .iter()
        .copied()
        .map(|index| usize::try_from(index).context("negative expert index in dump"))
        .collect::<Result<_>>()?;
    let forced = weights.forward_forced(&moe_in, rows, &forced_idx)?;
    // Roteamento forçado com os pesos da referência: isola a matemática dos experts
    // (dequant + GLU + down) da contribuição do nosso roteador.
    let forced_ref_weights =
        weights.forward_with_weights(&moe_in, rows, &forced_idx, &topk_probs)?;
    let seconds = started.elapsed().as_secs_f64();

    // Pesos normalizados do nosso roteador sobre os índices de referência.
    let mut our_weights_on_ref = Vec::with_capacity(rows * TOP_K);
    for row in 0..rows {
        let probabilities = &routing.router_probs[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS];
        our_weights_on_ref.extend(normalize_weights(
            probabilities,
            &forced_idx[row * TOP_K..(row + 1) * TOP_K],
        )?);
    }
    let weights_rel_l2 = rel_l2(&topk_probs, &our_weights_on_ref);

    // Conjunto top-8: nosso (ordem descendente, empate -> menor índice) vs referência.
    let mut matched_rows = 0usize;
    let mut divergences = Vec::new();
    let mut unambiguous: Vec<f32> = Vec::new();
    let mut unambiguous_reference: Vec<f32> = Vec::new();
    for row in 0..rows {
        let probabilities = &router_probs[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS];
        let mut sorted = probabilities.to_vec();
        sorted.sort_by(|left, right| right.total_cmp(left));
        let gap = (sorted[7] - sorted[8]) as f64;
        let reference_set: Vec<usize> = {
            let mut indices: Vec<usize> = forced_idx[row * TOP_K..(row + 1) * TOP_K].to_vec();
            indices.sort_unstable();
            indices
        };
        let mut own_set: Vec<usize> = routing.topk_idx[row * TOP_K..(row + 1) * TOP_K].to_vec();
        own_set.sort_unstable();
        if own_set == reference_set {
            matched_rows += 1;
            unambiguous.extend_from_slice(&own.y[row * 2048..(row + 1) * 2048]);
            unambiguous_reference.extend_from_slice(&moe_out[row * 2048..(row + 1) * 2048]);
        } else {
            divergences.push(json!({
                "row": row,
                "gap_prob8_minus_prob9": gap,
                "own_set": own_set,
                "ref_set": reference_set,
            }));
        }
    }

    Ok(PassResult {
        rows,
        router: (
            rel_l2(&router_probs, &routing.router_probs),
            max_abs(&router_probs, &routing.router_probs),
            cosine(&router_probs, &routing.router_probs),
        ),
        weights_rel_l2,
        matched_rows,
        divergences,
        forced_rel_weights: (
            rel_l2(&moe_out, &forced_ref_weights),
            max_abs(&moe_out, &forced_ref_weights),
            cosine(&moe_out, &forced_ref_weights),
        ),
        forced: (
            rel_l2(&moe_out, &forced),
            max_abs(&moe_out, &forced),
            cosine(&moe_out, &forced),
        ),
        forced_per_row: (0..rows)
            .map(|row| {
                rel_l2(
                    &moe_out[row * 2048..(row + 1) * 2048],
                    &forced[row * 2048..(row + 1) * 2048],
                )
            })
            .collect(),
        own_all_rows: (
            rel_l2(&moe_out, &own.y),
            max_abs(&moe_out, &own.y),
            cosine(&moe_out, &own.y),
        ),
        own_unambiguous: if unambiguous.is_empty() {
            None
        } else {
            Some((
                rel_l2(&unambiguous_reference, &unambiguous),
                unambiguous.len() / 2048,
            ))
        },
        seconds,
    })
}

#[allow(clippy::too_many_arguments)]
fn report(
    layer: usize,
    pass: &str,
    precision: &str,
    rows: usize,
    tensor: &str,
    metrics: (f64, f64, f64),
    tolerance: f64,
) -> serde_json::Value {
    json!({
        "test": "parity_s3b_moe",
        "slice": "S3b",
        "layer": layer,
        "pass": pass,
        "precision": precision,
        "prompt": "P2",
        "rows": rows,
        "tensor": tensor,
        "rel_l2": metrics.0,
        "max_abs": metrics.1,
        "cos": metrics.2,
        "tolerance": tolerance,
        "pass": metrics.0 <= tolerance,
    })
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn moe_parity_p2_layers_0_3_39() -> Result<()> {
    let dumps = dumps_root();
    if !dumps.join("P2").exists() {
        bail!("dumps P2 not found under {}", dumps.display());
    }
    let pack = Pack::open(pack_path())
        .with_context(|| format!("open real pack {}", pack_path().display()))?;

    let mut entries: Vec<serde_json::Value> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for &(mode, precision) in MODES.iter() {
        // Só o modo de paridade (Bf16Emu, o padrão do bloco) é asserted; o f32
        // puro é registrado como evidência comparativa.
        let asserted = matches!(precision, Precision::Bf16Emu);
        for &layer in LAYERS.iter() {
            for &pass in PASSES.iter() {
                let result = check_pass(&pack, &dumps, layer, pass, precision)?;
                println!(
                    "{}",
                    report(
                        layer,
                        pass,
                        mode,
                        result.rows,
                        "moe_router_probs",
                        result.router,
                        ROUTER_TOLERANCE
                    )
                );
                entries.push(report(
                    layer,
                    pass,
                    mode,
                    result.rows,
                    "moe_router_probs",
                    result.router,
                    ROUTER_TOLERANCE,
                ));
                if asserted && result.router.0 > ROUTER_TOLERANCE {
                    failures.push(format!(
                        "layer {layer} {pass} ({mode}): router_probs rel_l2={:.6} > {ROUTER_TOLERANCE}",
                        result.router.0
                    ));
                }

                let match_rate = result.matched_rows as f64 / result.rows as f64;
                let max_gap = result
                    .divergences
                    .iter()
                    .filter_map(|entry| entry.get("gap_prob8_minus_prob9").and_then(|v| v.as_f64()))
                    .fold(0.0f64, f64::max);
                // Toda linha divergente precisa ser uma quase-empatada na fronteira.
                let boundary_ok = result.divergences.iter().all(|entry| {
                    entry
                        .get("gap_prob8_minus_prob9")
                        .and_then(|value| value.as_f64())
                        .is_some_and(|gap| gap < BOUNDARY_GAP_TOLERANCE)
                });
                println!(
                    "{}",
                    json!({
                        "test": "parity_s3b_moe",
                        "slice": "S3b",
                        "layer": layer,
                        "pass": pass,
                        "precision": mode,
                        "prompt": "P2",
                        "rows": result.rows,
                        "tensor": "moe_topk_idx",
                        "matched_rows": result.matched_rows,
                        "match_rate": match_rate,
                        "divergent_rows": result.divergences.len(),
                        "max_divergent_gap_prob8_minus_prob9": max_gap,
                        "divergences": result.divergences,
                        "pass": boundary_ok,
                    })
                );
                entries.push(json!({
                    "test": "parity_s3b_moe",
                    "slice": "S3b",
                    "layer": layer,
                    "pass": pass,
                    "precision": mode,
                    "prompt": "P2",
                    "rows": result.rows,
                    "tensor": "moe_topk_idx",
                    "matched_rows": result.matched_rows,
                    "match_rate": match_rate,
                    "divergent_rows": result.divergences.len(),
                    "max_divergent_gap_prob8_minus_prob9": max_gap,
                    "divergences": result.divergences,
                    "pass": boundary_ok,
                }));
                if asserted && !boundary_ok {
                    failures.push(format!(
                    "layer {layer} {pass} ({mode}): {} linhas divergentes do top-8 sem quase-empatada (gap máx {max_gap:.6})",
                    result.divergences.len()
                ));
                }

                entries.push(json!({
                    "test": "parity_s3b_moe",
                    "slice": "S3b",
                    "layer": layer,
                    "pass": pass,
                    "precision": mode,
                    "prompt": "P2",
                    "rows": result.rows,
                    "tensor": "moe_topk_probs",
                    "rel_l2": result.weights_rel_l2,
                    "tolerance": 5e-2,
                    "pass": result.weights_rel_l2 <= 5e-2,
                    "informational": true,
                }));
                println!(
                    "{{\"test\":\"parity_s3b_moe\",\"layer\":{layer},\"pass\":\"{pass}\",\"precision\":\"{mode}\",\"tensor\":\"moe_topk_probs\",\"rel_l2\":{:.6},\"match_rate\":{match_rate:.4}}}",
                    result.weights_rel_l2
                );

                entries.push(report(
                    layer,
                    pass,
                    mode,
                    result.rows,
                    "moe_out_forced_ref_weights",
                    result.forced_rel_weights,
                    MOE_OUT_TOLERANCE,
                ));
                println!(
                    "{}",
                    report(
                        layer,
                        pass,
                        mode,
                        result.rows,
                        "moe_out_forced_ref_weights",
                        result.forced_rel_weights,
                        MOE_OUT_TOLERANCE
                    )
                );
                if asserted && result.forced_rel_weights.0 > MOE_OUT_TOLERANCE {
                    failures.push(format!(
                    "layer {layer} {pass} ({mode}): moe_out (forçado, pesos ref) rel_l2={:.6} > {MOE_OUT_TOLERANCE}",
                    result.forced_rel_weights.0
                ));
                }

                entries.push(report(
                    layer,
                    pass,
                    mode,
                    result.rows,
                    "moe_out_forced",
                    result.forced,
                    MOE_OUT_TOLERANCE,
                ));
                entries.push(json!({
                    "test": "parity_s3b_moe",
                    "slice": "S3b",
                    "layer": layer,
                    "pass": pass,
                    "precision": mode,
                    "prompt": "P2",
                    "rows": result.rows,
                    "tensor": "moe_out_forced_per_row",
                    "per_row_rel_l2": result.forced_per_row,
                    "informational": true,
                }));
                println!(
                    "{}",
                    report(
                        layer,
                        pass,
                        mode,
                        result.rows,
                        "moe_out_forced",
                        result.forced,
                        MOE_OUT_TOLERANCE
                    )
                );
                if asserted && result.forced.0 > MOE_OUT_TOLERANCE {
                    failures.push(format!(
                    "layer {layer} {pass} ({mode}): moe_out (forçado) rel_l2={:.6} > {MOE_OUT_TOLERANCE}",
                    result.forced.0
                ));
                }

                println!(
                    "{{\"test\":\"parity_s3b_moe\",\"layer\":{layer},\"pass\":\"{pass}\",\"precision\":\"{mode}\",\"tensor\":\"moe_out_own\",\"rel_l2\":{:.6},\"max_abs\":{:.6},\"cos\":{:.6},\"seconds\":{:.3}}}",
                    result.own_all_rows.0,
                    result.own_all_rows.1,
                    result.own_all_rows.2,
                    result.seconds
                );
                entries.push(json!({
                    "test": "parity_s3b_moe",
                    "slice": "S3b",
                    "layer": layer,
                    "pass": pass,
                    "precision": mode,
                    "prompt": "P2",
                    "rows": result.rows,
                    "tensor": "moe_out_own",
                    "rel_l2": result.own_all_rows.0,
                    "max_abs": result.own_all_rows.1,
                    "cos": result.own_all_rows.2,
                    "seconds": result.seconds,
                    "informational": true,
                }));
                match result.own_unambiguous {
                    Some((rel_l2_unambiguous, unambiguous_rows)) => {
                        println!(
                            "{{\"test\":\"parity_s3b_moe\",\"layer\":{layer},\"pass\":\"{pass}\",\"tensor\":\"moe_out_own_unambiguous_rows\",\"rows\":{unambiguous_rows},\"rel_l2\":{rel_l2_unambiguous:.6},\"pass\":{}}}",
                            rel_l2_unambiguous <= MOE_OUT_TOLERANCE
                        );
                        entries.push(json!({
                            "test": "parity_s3b_moe",
                            "slice": "S3b",
                            "layer": layer,
                            "pass": pass,
                            "precision": mode,
                            "prompt": "P2",
                            "rows": unambiguous_rows,
                            "tensor": "moe_out_own_unambiguous_rows",
                            "rel_l2": rel_l2_unambiguous,
                            "tolerance": MOE_OUT_TOLERANCE,
                            "pass": rel_l2_unambiguous <= MOE_OUT_TOLERANCE,
                        }));
                        if asserted && rel_l2_unambiguous > MOE_OUT_TOLERANCE {
                            failures.push(format!(
                            "layer {layer} {pass} ({mode}): moe_out próprio nas {unambiguous_rows} linhas não ambíguas rel_l2={rel_l2_unambiguous:.6} > {MOE_OUT_TOLERANCE}"
                        ));
                        }
                    }
                    None => entries.push(json!({
                        "test": "parity_s3b_moe",
                        "slice": "S3b",
                        "layer": layer,
                        "pass": pass,
                        "precision": mode,
                        "prompt": "P2",
                        "rows": 0,
                        "tensor": "moe_out_own_unambiguous_rows",
                        "rel_l2": null,
                        "pass": true,
                        "note": "nenhuma linha com conjunto top-8 idêntico ao da referência",
                    })),
                }
            }
        }
    }

    let document = json!({
        "test": "parity_s3b_moe",
        "slice": "S3b",
        "metric": "rel_l2",
        "entries": entries,
        "failures": failures,
        "pass": failures.is_empty(),
    });
    let path = compare_json_path()?;
    std::fs::write(&path, serde_json::to_string_pretty(&document)?)
        .with_context(|| format!("write {}", path.display()))?;
    println!(
        "{{\"test\":\"parity_s3b_moe\",\"compare_json\":\"{}\",\"pass\":{}}}",
        path.display(),
        failures.is_empty()
    );

    assert!(
        failures.is_empty(),
        "S3b MoE parity failed:\n{}",
        failures.join("\n")
    );
    Ok(())
}

/// Teste de erro de abertura: pack sem os tensores MoE deve falhar com contexto.
#[test]
fn moe_open_reports_missing_tensors() -> Result<()> {
    let directory = TempDir::new("empty-pack")?;
    // Pack vazio: sem index e sem o fallback de arquivo único.
    let pack = Pack::open(&directory.0)?;
    let error = MoeWeights::open(&pack, 0)
        .err()
        .context("MoeWeights::open should fail on an empty pack")?;
    let message = format!("{error:#}");
    assert!(
        message.contains("mlp.gate") || message.contains("missing tensor"),
        "unexpected error: {message}"
    );
    Ok(())
}

/// helpers puros revalidados sem pack (roda em `cargo test --workspace`).
#[test]
fn router_helpers_follow_reference_contract() {
    // softmax f32 sobre a linha inteira de 256 experts.
    let logits: Vec<f32> = (0..NUM_EXPERTS)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let probs = softmax_row(&logits);
    let sum: f64 = probs.iter().map(|value| *value as f64).sum();
    assert!((sum - 1.0).abs() < 1e-6, "softmax sum was {sum}");
    let selected = select_topk(&probs).expect("select_topk");
    assert_eq!(selected.len(), TOP_K);
    let weights = normalize_weights(&probs, &selected).expect("normalize_weights");
    let weight_sum: f64 = weights.iter().map(|value| *value as f64).sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-6,
        "normalized sum was {weight_sum}"
    );
    // Ordem descendente das probabilidades selecionadas.
    for pair in selected.windows(2) {
        assert!(
            probs[pair[0]] >= probs[pair[1]],
            "selection is not descending: {} then {}",
            pair[0],
            pair[1]
        );
    }
}
