use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use harness_io::metrics::{ParityReport, kl_from_logits, topk};
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::top_head::{lm_head, top_mixer};
use serde_json::json;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn pack_path() -> PathBuf {
    std::env::var_os("PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME must be set when PACK is absent");
            PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        })
}

fn top5_indices(values: &[f32]) -> Vec<usize> {
    topk(values, 5)
        .into_iter()
        .map(|(index, _)| index)
        .collect()
}

#[test]
#[ignore = "requires the real model pack and reference dumps; run with --release --ignored --test-threads=1"]
fn real_pack_plumbing_top_mixer() -> Result<()> {
    let started = Instant::now();
    let pack_path = pack_path();
    let pack = Pack::open(&pack_path)
        .with_context(|| format!("open real pack {}", pack_path.display()))?;
    let dumps = repo_root().join("docs/tasks/TASK-002-artifacts/dumps");
    let (layer_39_out, hyper_shape) = read_npy_f32(dumps.join("layer_39_out.npy"))?;
    let (final_mixed, mixed_shape) = read_npy_f32(dumps.join("final_mixed.npy"))?;
    let (logits_last, logits_shape) = read_npy_f32(dumps.join("logits_last.npy"))?;
    assert_eq!(layer_39_out.len(), 8192, "hyper shape: {hyper_shape:?}");
    assert_eq!(final_mixed.len(), 2048, "mixed shape: {mixed_shape:?}");
    assert_eq!(logits_last.len(), 248_320, "logits shape: {logits_shape:?}");

    let mixed = top_mixer(&pack, &layer_39_out, 1)?;
    let mixer_rel_limit = 5e-3;
    let mixer_max_limit = 0.25;
    let mut mixer_report = ParityReport::new(
        "real_pack_plumbing_top_mixer",
        "top_mixer(layer_39_out) vs final_mixed",
        &final_mixed,
        &mixed,
        false,
    );
    mixer_report.pass =
        mixer_report.rel_l2 <= mixer_rel_limit && mixer_report.max_abs <= mixer_max_limit;
    println!("{}", serde_json::to_string(&mixer_report)?);

    let direct_logits = lm_head(&pack, &final_mixed, 1)?;
    let reference_top5 = top5_indices(&logits_last);
    let direct_top5 = top5_indices(&direct_logits);
    let mut head_report = ParityReport::new(
        "real_pack_plumbing_top_mixer",
        "lm_head(final_mixed) vs logits_last",
        &logits_last,
        &direct_logits,
        false,
    );
    head_report.pass = head_report.rel_l2 <= 5e-3 && direct_top5 == reference_top5;
    println!("{}", serde_json::to_string(&head_report)?);

    let chain_logits = lm_head(&pack, &mixed, 1)?;
    let chain_top5 = top5_indices(&chain_logits);
    let kl = kl_from_logits(&logits_last, &chain_logits);
    let mut chain_report = ParityReport::new(
        "real_pack_plumbing_top_mixer",
        "lm_head(top_mixer(layer_39_out)) vs logits_last",
        &logits_last,
        &chain_logits,
        false,
    );
    chain_report.pass = kl <= 1e-3 && chain_top5.first() == Some(&11);
    println!("{}", serde_json::to_string(&chain_report)?);

    let elapsed_seconds = started.elapsed().as_secs_f64();
    let time_pass = elapsed_seconds < 10.0;
    let overall_pass = mixer_report.pass && head_report.pass && chain_report.pass && time_pass;
    let artifact = json!({
        "test": "real_pack_plumbing_top_mixer",
        "slice": "S1",
        "precision": "f32",
        "source": "docs/tasks/TASK-002-artifacts/dumps (v1)",
        "hyper_shape": hyper_shape,
        "mixed_shape": mixed_shape,
        "logits_shape": logits_shape,
        "reports": [&mixer_report, &head_report, &chain_report],
        "mixer_thresholds": {"rel_l2": mixer_rel_limit, "max_abs": mixer_max_limit},
        "head_thresholds": {"rel_l2": 5e-3, "top5_equal": true},
        "reference_top5": reference_top5,
        "direct_top5": direct_top5,
        "chain_top5": chain_top5,
        "chain_kl_ref_to_candidate": kl,
        "chain_kl_limit": 1e-3,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_seconds_limit": 10.0,
        "pass": overall_pass,
    });
    println!(
        "{{\"test\":\"real_pack_plumbing_top_mixer\",\"chain_kl\":{kl:.9},\"elapsed_seconds\":{elapsed_seconds:.6},\"pass\":{overall_pass}}}"
    );
    let artifact_path = dumps.join("v2/compare_S1.json");
    if let Some(parent) = artifact_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create artifact directory {}", parent.display()))?;
    }
    std::fs::write(&artifact_path, serde_json::to_vec_pretty(&artifact)?)
        .with_context(|| format!("write parity artifact {}", artifact_path.display()))?;

    assert_eq!(reference_top5, vec![11, 4858, 0, 321, 660]);
    assert!(
        mixer_report.rel_l2 <= mixer_rel_limit,
        "top mixer rel_l2 {} exceeds {mixer_rel_limit}",
        mixer_report.rel_l2
    );
    assert!(
        mixer_report.max_abs <= mixer_max_limit,
        "top mixer max_abs {} exceeds {mixer_max_limit}",
        mixer_report.max_abs
    );
    assert!(
        head_report.rel_l2 <= 5e-3,
        "lm_head rel_l2 {} exceeds 5e-3",
        head_report.rel_l2
    );
    assert_eq!(direct_top5, reference_top5, "lm_head top-5 mismatch");
    assert!(kl <= 1e-3, "chain KL {kl} exceeds 1e-3");
    assert_eq!(chain_top5.first(), Some(&11), "chain top-1 must be 11");
    assert!(
        time_pass,
        "real pack test took {elapsed_seconds:.3}s, expected <10s"
    );
    Ok(())
}
