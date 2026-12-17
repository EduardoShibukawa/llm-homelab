use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use harness_io::metrics::{ParityReport, rel_l2};
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::hc::{HcWeights, hc_read, hc_write};

const REL_L2_LIMIT: f64 = 1e-2;

fn pack_path() -> PathBuf {
    std::env::var_os("PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME must be set when PACK is absent");
            PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        })
}

fn dumps_path() -> PathBuf {
    std::env::var_os("LLMH_DUMPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home =
                std::env::var_os("HOME").expect("HOME must be set when LLMH_DUMPS is absent");
            PathBuf::from(home).join(".cache/llm-homelab/dumps/v2")
        })
}

fn read_dump(
    dumps: &Path,
    layer: usize,
    phase: &str,
    tensor: &str,
    width: usize,
) -> Result<(Vec<f32>, usize)> {
    let path = dumps
        .join("P2")
        .join(format!("layer_{layer:02}_{phase}_{tensor}.npy"));
    let (values, shape) =
        read_npy_f32(&path).with_context(|| format!("read parity dump {}", path.display()))?;
    if shape.len() != 2 || shape[1] != width || shape[0] == 0 {
        bail!(
            "{}: expected shape [rows, {width}] with rows > 0, got {:?}",
            path.display(),
            shape
        );
    }
    let expected = shape[0]
        .checked_mul(width)
        .context("dump element count overflow")?;
    if values.len() != expected {
        bail!(
            "{}: got {} values, expected {expected}",
            path.display(),
            values.len()
        );
    }
    Ok((values, shape[0]))
}

fn record(
    reports: &mut Vec<ParityReport>,
    test: String,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
) -> Result<()> {
    let error = rel_l2(reference, candidate);
    let report = ParityReport::new(test, tensor, reference, candidate, error <= REL_L2_LIMIT);
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report);
    Ok(())
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_s3a_hc_p2_prefill_and_decode() -> Result<()> {
    let pack_path = pack_path();
    let pack = Pack::open(&pack_path)
        .with_context(|| format!("open real pack {}", pack_path.display()))?;
    let dumps = dumps_path();
    let mut reports = Vec::new();

    for layer in [0usize, 3] {
        for which in ["attn", "mlp"] {
            let weights = HcWeights::load(&pack, layer, which)?;
            let cfg = weights.config();
            let flat = cfg.flat();
            for phase in ["prefill", "decode"] {
                let test = format!("P2_{phase}_layer_{layer:02}_{which}");
                let (hyper, rows) =
                    read_dump(&dumps, layer, phase, &format!("hc_{which}_in"), flat)?;
                let (mixed, inject) = hc_read(&weights, &hyper, rows)?;
                let (expected_mixed, expected_rows) = read_dump(
                    &dumps,
                    layer,
                    phase,
                    &format!("hc_{which}_mixed"),
                    cfg.hidden,
                )?;
                let (expected_inject, inject_rows) = read_dump(
                    &dumps,
                    layer,
                    phase,
                    &format!("hc_{which}_inject"),
                    cfg.n_streams,
                )?;
                if expected_rows != rows || inject_rows != rows {
                    bail!("{test}: inconsistent dump row counts");
                }
                record(
                    &mut reports,
                    test.clone(),
                    "mixed".to_string(),
                    &expected_mixed,
                    &mixed,
                )?;
                record(
                    &mut reports,
                    test.clone(),
                    "inject".to_string(),
                    &expected_inject,
                    &inject,
                )?;

                if which == "attn" {
                    let block = if layer == 0 { "gdn_out" } else { "qsa_out" };
                    let (block_out, block_rows) =
                        read_dump(&dumps, layer, phase, block, cfg.hidden)?;
                    let (expected_write, write_rows) =
                        read_dump(&dumps, layer, phase, "hc_mlp_in", flat)?;
                    if block_rows != rows || write_rows != rows {
                        bail!("{test}: inconsistent write dump row counts");
                    }
                    let written = hc_write(&hyper, &block_out, &inject, cfg.n_streams, cfg.hidden)?;
                    record(
                        &mut reports,
                        test,
                        "write".to_string(),
                        &expected_write,
                        &written,
                    )?;
                }
            }
        }
    }

    let failures = reports.iter().filter(|report| !report.pass).count();
    let comparison = serde_json::json!({
        "slice": "S3a",
        "prompt": "P2",
        "phases": ["prefill", "decode"],
        "layers": [0, 3],
        "rel_l2_limit": REL_L2_LIMIT,
        "pass": failures == 0,
        "failures": failures,
        "results": reports,
    });
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S3a.json");
    std::fs::write(&output, serde_json::to_vec_pretty(&comparison)?)
        .with_context(|| format!("write comparison {}", output.display()))?;
    if failures != 0 {
        bail!(
            "S3a parity failed for {failures} tensors; see {}",
            output.display()
        );
    }
    println!(
        "{{\"test\":\"S3a\",\"comparisons\":{},\"failures\":0,\"pass\":true,\"output\":\"{}\"}}",
        comparison["results"].as_array().map_or(0, Vec::len),
        output.display()
    );
    Ok(())
}
