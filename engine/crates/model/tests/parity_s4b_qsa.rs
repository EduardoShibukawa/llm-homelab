use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use harness_io::metrics::ParityReport;
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::kvcache::KvCache;
use model::precision::Precision;
use model::qsa::{HEAD_DIM, HIDDEN_SIZE, NUM_HEADS, NUM_KV_HEADS, Qsa, QsaOutput};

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

fn tensor(dumps: &Path, layer: usize, phase: &str, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let path = dumps.join(format!("P2/layer_{layer:02}_{phase}_{name}.npy"));
    read_npy_f32(&path).with_context(|| format!("read reference {}", path.display()))
}

fn check_shape(shape: &[usize], expected: &[usize], label: &str) -> Result<()> {
    ensure!(
        shape == expected,
        "{label} shape mismatch: got {shape:?}, expected {expected:?}"
    );
    Ok(())
}

fn record(
    reports: &mut Vec<ParityReport>,
    test: &str,
    tensor: &str,
    reference: &[f32],
    candidate: &[f32],
) -> Result<()> {
    let report = ParityReport::new(
        test,
        tensor,
        reference,
        candidate,
        harness_io::metrics::rel_l2(reference, candidate) <= REL_L2_LIMIT,
    );
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report);
    Ok(())
}

fn check_phase(
    reports: &mut Vec<ParityReport>,
    dumps: &Path,
    layer: usize,
    phase: &str,
    precision: Precision,
    rows: usize,
    total_tokens: usize,
    actual: &QsaOutput,
) -> Result<()> {
    let test = format!("S4b.P2.layer_{layer:02}.{phase}.{precision:?}");
    let (reference_q, q_shape) = tensor(dumps, layer, phase, "qsa_q_post_rope")?;
    let (reference_k, k_shape) = tensor(dumps, layer, phase, "qsa_k_post_rope")?;
    let (reference_out, out_shape) = tensor(dumps, layer, phase, "qsa_out")?;
    check_shape(&q_shape, &[1, NUM_HEADS, rows, HEAD_DIM], "q post-RoPE")?;
    check_shape(
        &k_shape,
        &[1, NUM_KV_HEADS, total_tokens, HEAD_DIM],
        "cached k post-RoPE",
    )?;
    check_shape(&out_shape, &[rows, HIDDEN_SIZE], "QSA output")?;
    ensure!(actual.rows == rows && actual.total_tokens == total_tokens);

    if std::env::var_os("LLMH_QSA_DEBUG").is_some() && phase == "prefill" {
        for row in 0..rows {
            let mut q_ref = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
            let mut q_candidate = Vec::with_capacity(NUM_HEADS * HEAD_DIM);
            for head in 0..NUM_HEADS {
                let offset = (head * rows + row) * HEAD_DIM;
                q_ref.extend_from_slice(&reference_q[offset..offset + HEAD_DIM]);
                q_candidate.extend_from_slice(&actual.q_post_rope[offset..offset + HEAD_DIM]);
            }
            let output_offset = row * HIDDEN_SIZE;
            println!(
                "DEBUG layer={layer} row={row} q_rel={} out_rel={}",
                harness_io::metrics::rel_l2(&q_ref, &q_candidate),
                harness_io::metrics::rel_l2(
                    &reference_out[output_offset..output_offset + HIDDEN_SIZE],
                    &actual.output[output_offset..output_offset + HIDDEN_SIZE],
                )
            );
        }
    }

    record(
        reports,
        &test,
        "q_post_rope",
        &reference_q,
        &actual.q_post_rope,
    )?;
    record(
        reports,
        &test,
        "k_post_rope",
        &reference_k,
        &actual.k_post_rope,
    )?;
    record(reports, &test, "qsa_out", &reference_out, &actual.output)?;
    Ok(())
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_s4b_qsa_p2_prefill_and_decode_layers_3_and_7() -> Result<()> {
    let pack_path = pack_path();
    let dumps = dumps_path();
    let pack = Pack::open(&pack_path)
        .with_context(|| format!("open real pack {}", pack_path.display()))?;
    let mut reports = Vec::new();

    for layer in [3usize, 7usize] {
        let qsa = Qsa::new(&pack, layer)?;
        let (prefill_input, prefill_shape) = tensor(&dumps, layer, "prefill", "qsa_in")?;
        let (decode_input, decode_shape) = tensor(&dumps, layer, "decode", "qsa_in")?;
        let prefill_rows = prefill_shape[0];
        check_shape(
            &prefill_shape,
            &[prefill_rows, HIDDEN_SIZE],
            "prefill input",
        )?;
        check_shape(&decode_shape, &[1, HIDDEN_SIZE], "decode input")?;

        for precision in [Precision::F32, Precision::Bf16Emu] {
            let mut cache = KvCache::new(NUM_KV_HEADS, HEAD_DIM)?;
            let prefill =
                qsa.forward_with_precision(&prefill_input, prefill_rows, &mut cache, precision)?;
            check_phase(
                &mut reports,
                &dumps,
                layer,
                "prefill",
                precision,
                prefill_rows,
                prefill_rows,
                &prefill,
            )?;

            let decode = qsa.forward_with_precision(&decode_input, 1, &mut cache, precision)?;
            check_phase(
                &mut reports,
                &dumps,
                layer,
                "decode",
                precision,
                1,
                prefill_rows + 1,
                &decode,
            )?;
        }
    }

    let output_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4b.json");
    let json = serde_json::to_string_pretty(&reports)?;
    fs::write(&output_path, json)
        .with_context(|| format!("write parity report {}", output_path.display()))?;

    let failures = reports
        .iter()
        .filter(|report| !report.pass)
        .collect::<Vec<_>>();
    ensure!(
        failures.is_empty(),
        "S4b parity failed for {} tensor(s): {:?}",
        failures.len(),
        failures
    );
    Ok(())
}
