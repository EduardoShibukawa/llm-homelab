use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use harness_io::metrics::{ParityReport, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::ple::{NGramConstants, PLE_EOS_ID, PleLayer};

#[test]
fn ngram_rows_eos_in_the_middle_matches_numpy_reference() -> Result<()> {
    // Expected values produced by the reference `_ngram_rows_np` formula copied
    // from qwen4_exp.py, with ids=[11, EOS, 22, 33] and prev=[EOS, 10].
    let constants = NGramConstants {
        layer_multipliers: vec![3, 5, 7],
        ngram_heads_vocab_sizes: vec![
            17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
        ],
        ngram_heads_offsets: (0..16).map(|head| head * 100).collect(),
    };
    let eos = PLE_EOS_ID;
    let expected = vec![
        2, 100, 219, 319, 419, 519, 619, 719, 821, 915, 1043, 1152, 1257, 1361, 1463, 1533, 4, 106,
        214, 310, 424, 535, 629, 721, 813, 950, 1009, 1139, 1215, 1337, 1428, 1516, 0, 104, 211,
        314, 407, 509, 636, 737, 843, 934, 1036, 1124, 1239, 1311, 1426, 1565, 13, 113, 213, 313,
        413, 513, 613, 713, 839, 933, 1002, 1109, 1208, 1308, 1408, 1551,
    ];
    let ids = vec![11, eos as u32, 22, 33];
    let actual = constants.rows(&ids, [eos, 10])?;
    assert_eq!(actual.rows, expected);
    assert_eq!(actual.next_history, [22, 33]);
    Ok(())
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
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

fn ids(path: impl AsRef<Path>) -> Result<Vec<u32>> {
    let (ids, _) = read_npy_i64(path)?;
    ids.into_iter()
        .map(|id| u32::try_from(id).context("token id does not fit u32"))
        .collect()
}

fn tensor_f32(path: impl AsRef<Path>, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let (values, shape) = read_npy_f32(path)?;
    if shape != expected_shape {
        anyhow::bail!(
            "{} has shape {:?}, expected {:?}",
            path.display(),
            shape,
            expected_shape
        );
    }
    Ok(values)
}

fn tensor_i64(path: impl AsRef<Path>, expected_shape: &[usize]) -> Result<Vec<i64>> {
    let path = path.as_ref();
    let (values, shape) = read_npy_i64(path)?;
    if shape != expected_shape {
        anyhow::bail!(
            "{} has shape {:?}, expected {:?}",
            path.display(),
            shape,
            expected_shape
        );
    }
    Ok(values)
}

fn float_report(
    test: &str,
    tensor: &str,
    reference: &[f32],
    candidate: &[f32],
    limit: f64,
) -> ParityReport {
    let error = rel_l2(reference, candidate);
    ParityReport::new(test, tensor, reference, candidate, error <= limit)
}

fn rows_report(test: &str, tensor: &str, reference: &[i64], candidate: &[i64]) -> ParityReport {
    assert_eq!(reference.len(), candidate.len());
    let mut difference_squared = 0.0f64;
    let mut reference_squared = 0.0f64;
    let mut candidate_squared = 0.0f64;
    let mut dot = 0.0f64;
    let mut maximum = 0.0f64;
    for (&reference, &candidate) in reference.iter().zip(candidate) {
        let reference = reference as f64;
        let candidate = candidate as f64;
        let difference = reference - candidate;
        difference_squared += difference * difference;
        reference_squared += reference * reference;
        candidate_squared += candidate * candidate;
        dot += reference * candidate;
        maximum = maximum.max(difference.abs());
    }
    let relative = if reference_squared == 0.0 {
        if difference_squared == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (difference_squared / reference_squared).sqrt()
    };
    let denominator = reference_squared.sqrt() * candidate_squared.sqrt();
    ParityReport {
        test: test.to_string(),
        tensor: tensor.to_string(),
        rel_l2: relative,
        max_abs: maximum,
        cos: if denominator == 0.0 {
            0.0
        } else {
            dot / denominator
        },
        pass: difference_squared == 0.0,
    }
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_p1_p2_and_decode_against_v2() -> Result<()> {
    let pack = Pack::open(pack_path()?)?;
    let dumps = dumps_path()?;
    let mut layer = PleLayer::load(&pack, 1)?;
    let mut reports = Vec::new();

    // S2 captures P1 layer outputs but not P1 PLE internals. These rows are the
    // fixed expected vector from the reference NumPy formula and pack constants.
    let p1_ids = ids(dumps.join("P1/ids.npy"))?;
    let p1 = layer.weights.embedding(&p1_ids, [PLE_EOS_ID; 2])?;
    let p1_expected = vec![
        6859134, 19245882, 28076495, 30402469, 45473891, 50280956, 60026288, 76926879, 88534154,
        97479650, 103450693, 111819513, 127198202, 136060796, 147061722, 152032497,
    ];
    reports.push(rows_report("S4a", "P1/ple_rows", &p1_expected, &p1.rows));

    layer.reset();
    let p2_ids = ids(dumps.join("P2/ids.npy"))?;
    let sequence = p2_ids.len();
    let p2_hidden = tensor_f32(
        dumps.join("P2/layer_01_prefill_ple_in.npy"),
        &[sequence, 8192],
    )?;
    let p2 = layer.forward_with_intermediates(&p2_hidden, &p2_ids)?;
    let p2_rows = tensor_i64(
        dumps.join("P2/layer_01_prefill_ple_rows.npy"),
        &[sequence, 16],
    )?;
    reports.push(rows_report(
        "S4a",
        "P2/prefill/ple_rows",
        &p2_rows,
        &p2.rows,
    ));
    let p2_embedding = tensor_f32(
        dumps.join("P2/layer_01_prefill_ple_emb.npy"),
        &[sequence, 2048],
    )?;
    reports.push(float_report(
        "S4a",
        "P2/prefill/ple_emb",
        &p2_embedding,
        &p2.embedding,
        1e-3,
    ));
    let p2_output = tensor_f32(
        dumps.join("P2/layer_01_prefill_ple_out.npy"),
        &[sequence, 8192],
    )?;
    reports.push(float_report(
        "S4a",
        "P2/prefill/ple_out",
        &p2_output,
        &p2.output,
        1e-2,
    ));

    // Reuse the prefill layer: decode must consume both the final n-gram history
    // and the final nine-position dilated-convolution state.
    let decode_ids = ids(dumps.join("P2/decode_ids.npy"))?;
    assert_eq!(decode_ids.len(), 1);
    let decode_hidden = tensor_f32(dumps.join("P2/layer_01_decode_ple_in.npy"), &[1, 8192])?;
    let decode = layer.forward_with_intermediates(&decode_hidden, &decode_ids)?;
    let decode_rows = tensor_i64(dumps.join("P2/layer_01_decode_ple_rows.npy"), &[1, 16])?;
    reports.push(rows_report(
        "S4a",
        "P2/decode/ple_rows",
        &decode_rows,
        &decode.rows,
    ));
    let decode_embedding = tensor_f32(dumps.join("P2/layer_01_decode_ple_emb.npy"), &[1, 2048])?;
    reports.push(float_report(
        "S4a",
        "P2/decode/ple_emb",
        &decode_embedding,
        &decode.embedding,
        1e-3,
    ));
    let decode_output = tensor_f32(dumps.join("P2/layer_01_decode_ple_out.npy"), &[1, 8192])?;
    reports.push(float_report(
        "S4a",
        "P2/decode/ple_out",
        &decode_output,
        &decode.output,
        1e-2,
    ));

    for report in &reports {
        println!("{}", serde_json::to_string(report)?);
    }
    let report_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-002-artifacts/dumps/v2/compare_S4a.json");
    std::fs::write(&report_path, serde_json::to_vec_pretty(&reports)?)
        .with_context(|| format!("write parity report {}", report_path.display()))?;

    let failures = reports
        .iter()
        .filter(|report| !report.pass)
        .map(|report| {
            format!(
                "{} (rel_l2={:.6e}, max_abs={:.6e})",
                report.tensor, report.rel_l2, report.max_abs
            )
        })
        .collect::<Vec<_>>();
    assert!(
        failures.is_empty(),
        "S4a parity failures: {}",
        failures.join("; ")
    );
    println!(
        "S4a: {} parity checks passed; report={}",
        reports.len(),
        report_path.display()
    );
    Ok(())
}
