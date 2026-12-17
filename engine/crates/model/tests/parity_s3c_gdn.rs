use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use harness_io::metrics::{ParityReport, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::gdn::{
    GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_HIDDEN, GDN_KEY_DIM, GDN_KEY_HEADS, GDN_REC_STATE_LEN,
    GDN_VALUE_DIM, GDN_VALUE_HEADS, GdnState, GdnWeights,
};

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

fn artifact_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2")
        .join(name)
}

fn load_dump(
    dumps: &Path,
    layer: usize,
    phase: &str,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let path = dumps
        .join("P2")
        .join(format!("layer_{layer:02}_{phase}_{name}.npy"));
    let (values, shape) = read_npy_f32(&path)?;
    ensure!(
        shape == expected_shape,
        "{} has shape {:?}, expected {:?}",
        path.display(),
        shape,
        expected_shape
    );
    Ok(values)
}

fn record(
    reports: &mut Vec<ParityReport>,
    test: &str,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
    rel_limit: f64,
) -> Result<()> {
    let rel = rel_l2(reference, candidate);
    let report = ParityReport::new(test, tensor, reference, candidate, rel <= rel_limit);
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report);
    Ok(())
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn real_pack_gdn_parity_prefill_decode_and_chunking() -> Result<()> {
    let started = Instant::now();
    let pack = Pack::open(pack_path()?)?;
    let dumps = dumps_path()?;
    let (_, ids_shape) = read_npy_i64(dumps.join("P2/ids.npy"))?;
    ensure!(ids_shape.len() == 1, "P2 ids must be one-dimensional");
    let rows = ids_shape[0];
    ensure!(rows >= 16, "P2 needs at least 16 rows, got {rows}");
    let mut reports = Vec::new();

    for layer in [0usize, 2usize] {
        let weights = GdnWeights::load(&pack, layer)?;
        let input = load_dump(&dumps, layer, "prefill", "gdn_in", &[rows, GDN_HIDDEN])?;
        let q = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_q",
            &[rows, GDN_KEY_HEADS, GDN_HEAD_DIM],
        )?;
        let k = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_k",
            &[rows, GDN_KEY_HEADS, GDN_HEAD_DIM],
        )?;
        let v = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_v",
            &[rows, GDN_VALUE_HEADS, GDN_HEAD_DIM],
        )?;
        let a = load_dump(&dumps, layer, "prefill", "gdn_a", &[rows, GDN_VALUE_HEADS])?;
        let b = load_dump(&dumps, layer, "prefill", "gdn_b", &[rows, GDN_VALUE_HEADS])?;
        let expected_y = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_y",
            &[rows, GDN_VALUE_HEADS, GDN_HEAD_DIM],
        )?;
        let expected_rec = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_rec_state",
            &[GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
        )?;
        ensure!(expected_rec.len() == GDN_REC_STATE_LEN, "invalid rec dump");

        let mut isolated_rec = vec![0.0f32; GDN_REC_STATE_LEN];
        let isolated_y = weights.recurrence(&q, &k, &v, &a, &b, &mut isolated_rec)?;
        record(
            &mut reports,
            "S3c_P2_prefill_isolated_recurrence",
            format!("layer_{layer:02}_gdn_rec_state"),
            &expected_rec,
            &isolated_rec,
            1e-4,
        )?;
        record(
            &mut reports,
            "S3c_P2_prefill_isolated_recurrence",
            format!("layer_{layer:02}_gdn_y"),
            &expected_y,
            &isolated_y,
            1e-2,
        )?;

        let expected_out = load_dump(&dumps, layer, "prefill", "gdn_out", &[rows, GDN_HIDDEN])?;
        let expected_conv = load_dump(
            &dumps,
            layer,
            "prefill",
            "gdn_conv_state",
            &[3, 2 * GDN_KEY_DIM + GDN_VALUE_DIM],
        )?;
        ensure!(
            expected_conv.len() == GDN_CONV_STATE_LEN,
            "invalid conv dump"
        );

        let mut state = GdnState::new();
        let actual_out = weights.forward(&input, &mut state)?;
        record(
            &mut reports,
            "S3c_P2_prefill_full_block",
            format!("layer_{layer:02}_gdn_out"),
            &expected_out,
            &actual_out,
            1e-2,
        )?;
        record(
            &mut reports,
            "S3c_P2_prefill_full_block",
            format!("layer_{layer:02}_gdn_conv_state"),
            &expected_conv,
            &state.conv,
            1e-2,
        )?;

        let decode_input = load_dump(&dumps, layer, "decode", "gdn_in", &[1, GDN_HIDDEN])?;
        let expected_decode = load_dump(&dumps, layer, "decode", "gdn_out", &[1, GDN_HIDDEN])?;
        let actual_decode = weights.forward(&decode_input, &mut state)?;
        record(
            &mut reports,
            "S3c_P2_decode_from_prefill_state",
            format!("layer_{layer:02}_gdn_out"),
            &expected_decode,
            &actual_decode,
            1e-2,
        )?;

        let first_sixteen = &input[..16 * GDN_HIDDEN];
        let mut whole_state = GdnState::new();
        let whole = weights.forward(first_sixteen, &mut whole_state)?;
        let mut split_state = GdnState::new();
        let mut split = weights.forward(&first_sixteen[..15 * GDN_HIDDEN], &mut split_state)?;
        split.extend(weights.forward(&first_sixteen[15 * GDN_HIDDEN..], &mut split_state)?);
        record(
            &mut reports,
            "S3c_P2_self_consistency_15_plus_1",
            format!("layer_{layer:02}_gdn_out_first_16"),
            &whole,
            &split,
            1e-5,
        )?;
        record(
            &mut reports,
            "S3c_P2_self_consistency_15_plus_1",
            format!("layer_{layer:02}_gdn_conv_state_first_16"),
            &whole_state.conv,
            &split_state.conv,
            1e-5,
        )?;
        record(
            &mut reports,
            "S3c_P2_self_consistency_15_plus_1",
            format!("layer_{layer:02}_gdn_rec_state_first_16"),
            &whole_state.rec,
            &split_state.rec,
            1e-5,
        )?;
    }

    let failures = reports
        .iter()
        .filter(|report| !report.pass)
        .map(|report| {
            format!(
                "{}/{} rel_l2={:.6e}",
                report.test, report.tensor, report.rel_l2
            )
        })
        .collect::<Vec<_>>();
    let document = serde_json::json!({
        "slice": "S3c",
        "pass": failures.is_empty(),
        "results": reports,
    });
    let output = artifact_path("compare_S3c.json");
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write parity report {}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "test": "S3c",
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "report": output,
            "pass": failures.is_empty(),
        })
    );
    ensure!(failures.is_empty(), "S3c parity failures: {failures:?}");
    Ok(())
}
