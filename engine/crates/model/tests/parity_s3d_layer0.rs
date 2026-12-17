use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use harness_io::metrics::{rel_l2, ParityReport};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::{tile_embed, DecoderLayer, LayerState, DECODER_FLAT_HIDDEN};
use model::gdn::GDN_HIDDEN;
use model::precision::Precision;

const REL_L2_LIMIT: f64 = 1e-2;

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
    ids.into_iter()
        .map(|id| {
            u32::try_from(id)
                .with_context(|| format!("token id {id} in {} is not u32", path.display()))
        })
        .collect()
}

fn record(
    reports: &mut Vec<ParityReport>,
    prompt: &str,
    mode: &str,
    tensor: &str,
    reference: &[f32],
    candidate: &[f32],
) -> Result<()> {
    let error = rel_l2(reference, candidate);
    let report = ParityReport::new(
        format!("S3d_{prompt}_{mode}"),
        tensor,
        reference,
        candidate,
        error <= REL_L2_LIMIT,
    );
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report);
    Ok(())
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_s3d_layer0_p2_teacher_forced_and_p1_from_embed() -> Result<()> {
    let started = Instant::now();
    let pack = Pack::open(pack_path()?)?;
    let dumps = dumps_path()?;
    let artifacts = artifact_root();

    // Retired premises (Emenda E1.1): S3d originally required `DecoderLayer`
    // to reject layer 1 (PLE) and layer 3 (QSA). S4c (approved) extended
    // `DecoderLayer` to all three layer types, so both loads now succeed;
    // assert that instead of the obsolete rejection.
    ensure!(
        DecoderLayer::load(&pack, 1, Precision::Bf16Emu)?.has_ple(),
        "layer 1 must load with its PLE block (S4c)"
    );
    DecoderLayer::load(&pack, 3, Precision::Bf16Emu)?;

    let p2_ids = read_ids(&dumps.join("P2/ids.npy"))?;
    let p2_input = read_f32(
        &dumps.join("P2/layer_00_prefill_layer_in.npy"),
        &[p2_ids.len(), DECODER_FLAT_HIDDEN],
    )?;
    let p2_expected = read_f32(
        &dumps.join("P2/layer_00_prefill_layer_out.npy"),
        &[p2_ids.len(), DECODER_FLAT_HIDDEN],
    )?;

    let p1_ids = read_ids(&dumps.join("P1/ids.npy"))?;
    ensure!(p1_ids == [9419], "P1 must contain token id [9419]");
    let p1_embed = read_f32(&artifacts.join("embed_out.npy"), &[GDN_HIDDEN])?;
    let p1_input = tile_embed(&p1_embed)?;
    let p1_expected = read_f32(&artifacts.join("layer_00_out.npy"), &[DECODER_FLAT_HIDDEN])?;

    let mut reports = Vec::new();
    for (mode, precision) in [("bf16_emu", Precision::Bf16Emu), ("f32", Precision::F32)] {
        let mut layer = DecoderLayer::load(&pack, 0, precision)?;
        let mut p2_state = LayerState::gdn();
        let p2_actual = layer.forward(&p2_input, &p2_ids, &mut p2_state)?;
        record(
            &mut reports,
            "P2",
            mode,
            "layer_00_prefill_layer_out",
            &p2_expected,
            &p2_actual,
        )?;

        let mut p1_state = LayerState::gdn();
        let p1_actual = layer.forward(&p1_input, &p1_ids, &mut p1_state)?;
        record(
            &mut reports,
            "P1",
            mode,
            "layer_00_out_v1",
            &p1_expected,
            &p1_actual,
        )?;
    }

    ensure!(
        reports.len() == 4,
        "S3d must report P2/P1 in both precision modes, got {} comparisons",
        reports.len()
    );
    let failures = reports
        .iter()
        .filter(|report| !report.pass)
        .map(|report| {
            format!(
                "{}/{} rel_l2={:.9e}",
                report.test, report.tensor, report.rel_l2
            )
        })
        .collect::<Vec<_>>();
    let document = serde_json::json!({
        "slice": "S3d",
        "layer": 0,
        "rel_l2_limit": REL_L2_LIMIT,
        "modes": ["bf16_emu", "f32"],
        "prompts": {
            "P1": "tile(v1 embed_out) -> v1 layer_00_out",
            "P2": "teacher-forced layer_00_prefill_layer_in -> layer_00_prefill_layer_out"
        },
        "pass": failures.is_empty(),
        "failures": failures,
        "results": reports,
    });
    let output = artifacts.join("v2/compare_S3d.json");
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write comparison {}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "test": "S3d",
            "comparisons": document["results"].as_array().map_or(0, Vec::len),
            "failures": document["failures"].as_array().map_or(0, Vec::len),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "pass": failures.is_empty(),
            "output": output,
        })
    );
    ensure!(failures.is_empty(), "S3d parity failures: {failures:?}");
    Ok(())
}
