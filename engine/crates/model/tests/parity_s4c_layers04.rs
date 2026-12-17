use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use harness_io::metrics::{rel_l2, ParityReport};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::{tile_embed, DECODER_FLAT_HIDDEN};
use model::gdn::GDN_HIDDEN;
use model::model40::{
    forward_layers, forward_layers_with_trace, forward_layers_with_trace_and_routing,
};
use model::precision::Precision;

const TEACHER_FORCED_LIMIT: f64 = 1e-2;
const FREE_RUNNING_LIMIT: f64 = 2e-2;
const LAYERS: std::ops::Range<usize> = 0..5;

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

fn make_report(
    test: String,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
    limit: f64,
) -> ParityReport {
    let error = rel_l2(reference, candidate);
    ParityReport::new(test, tensor, reference, candidate, error <= limit)
}

fn record(
    reports: &mut Vec<ParityReport>,
    test: String,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
    limit: f64,
) -> Result<()> {
    let report = make_report(test, tensor, reference, candidate, limit);
    println!("{}", serde_json::to_string(&report)?);
    reports.push(report);
    Ok(())
}

fn record_informational(
    reports: &mut Vec<ParityReport>,
    test: String,
    tensor: String,
    reference: &[f32],
    candidate: &[f32],
    limit: f64,
) -> Result<()> {
    let report = make_report(test, tensor, reference, candidate, limit);
    let mut line = serde_json::to_value(&report)?;
    line["gate"] = serde_json::Value::Bool(false);
    line["informational"] = serde_json::Value::Bool(true);
    println!("{}", serde_json::to_string(&line)?);
    reports.push(report);
    Ok(())
}

#[test]
#[ignore = "requires the real model pack and v2 reference dumps; run with --release --ignored --test-threads=1"]
fn parity_s4c_layers_0_through_4() -> Result<()> {
    let started = Instant::now();
    let pack = Pack::open(pack_path()?)?;
    let dumps = dumps_path()?;
    let artifacts = artifact_root();
    let precision = Precision::Bf16Emu;
    let mut reports = Vec::new();
    let mut own_routing = Vec::new();

    let p2_ids = read_ids(&dumps.join("P2/ids.npy"))?;
    ensure!(p2_ids.len() >= 16, "P2 must exercise a multi-token prefill");
    let p2_rows = p2_ids.len();

    // Teacher forcing isolates every layer. R9 also separates expert selection
    // from numerical composition: the reference supplies only top-8 indices;
    // probabilities, normalized weights, experts and all activations are ours.
    for layer in LAYERS {
        let input = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_in.npy")),
            &[p2_rows, DECODER_FLAT_HIDDEN],
        )?;
        let expected = read_f32(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_out.npy")),
            &[p2_rows, DECODER_FLAT_HIDDEN],
        )?;
        let routing = read_moe_indices(&dumps, layer, p2_rows)?;
        let mut trace = forward_layers_with_trace_and_routing(
            &pack,
            layer..layer + 1,
            &input,
            &p2_ids,
            precision,
            &[&routing],
        )?;
        let actual = trace
            .pop()
            .context("single-layer teacher-forced trace is empty")?;
        record(
            &mut reports,
            format!("S4c.P2.teacher_forced.layer_{layer:02}.Bf16Emu.moe_ref_indices"),
            format!("layer_{layer:02}_prefill_layer_out"),
            &expected,
            &actual,
            TEACHER_FORCED_LIMIT,
        )?;

        let own = forward_layers(&pack, layer..layer + 1, &input, &p2_ids, precision)?;
        record_informational(
            &mut own_routing,
            format!("S4c.P2.teacher_forced.layer_{layer:02}.Bf16Emu.own_routing"),
            format!("layer_{layer:02}_prefill_layer_out"),
            &expected,
            &own,
            TEACHER_FORCED_LIMIT,
        )?;
    }

    // Free-running activations start at tile(embed), never at a captured
    // intermediate activation. R9 routing teacher-forcing prevents exact
    // top-8 ties from masking the numerical error of the five-layer chain.
    let p2_embed = read_f32(
        &dumps.join("P2/global_prefill_embed_out.npy"),
        &[p2_rows, GDN_HIDDEN],
    )?;
    let p2_input = tile_embed(&p2_embed)?;
    let p2_layer0_input = read_f32(
        &dumps.join("P2/layer_00_prefill_layer_in.npy"),
        &[p2_rows, DECODER_FLAT_HIDDEN],
    )?;
    ensure!(
        p2_input == p2_layer0_input,
        "tile(P2 embed) must equal the captured layer-0 input"
    );
    let p2_routing = LAYERS
        .map(|layer| read_moe_indices(&dumps, layer, p2_rows))
        .collect::<Result<Vec<_>>>()?;
    let p2_routing_refs = p2_routing.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let p2_trace = forward_layers_with_trace_and_routing(
        &pack,
        LAYERS,
        &p2_input,
        &p2_ids,
        precision,
        &p2_routing_refs,
    )?;
    ensure!(p2_trace.len() == LAYERS.end);
    let p2_expected = read_f32(
        &dumps.join("P2/layer_04_prefill_layer_out.npy"),
        &[p2_rows, DECODER_FLAT_HIDDEN],
    )?;
    record(
        &mut reports,
        "S4c.P2.free_running_activations.Bf16Emu.moe_ref_indices".to_string(),
        "layer_04_prefill_layer_out".to_string(),
        &p2_expected,
        &p2_trace[4],
        FREE_RUNNING_LIMIT,
    )?;

    let p2_own = forward_layers(&pack, LAYERS, &p2_input, &p2_ids, precision)?;
    record_informational(
        &mut own_routing,
        "S4c.P2.free_running.Bf16Emu.own_routing".to_string(),
        "layer_04_prefill_layer_out".to_string(),
        &p2_expected,
        &p2_own,
        FREE_RUNNING_LIMIT,
    )?;

    // P1 has one row (qmv routing, without the prefill's tied qmm boundary), so
    // every layer is fully free-running with its own router and fresh state.
    let p1_ids = read_ids(&dumps.join("P1/ids.npy"))?;
    ensure!(p1_ids == [9419], "P1 must contain token id [9419]");
    let p1_embed = read_f32(&artifacts.join("embed_out.npy"), &[GDN_HIDDEN])?;
    let p1_input = tile_embed(&p1_embed)?;
    let p1_trace = forward_layers_with_trace(&pack, LAYERS, &p1_input, &p1_ids, precision)?;
    ensure!(p1_trace.len() == LAYERS.end);
    for layer in LAYERS {
        let expected = read_f32(
            &artifacts.join(format!("layer_{layer:02}_out.npy")),
            &[DECODER_FLAT_HIDDEN],
        )?;
        record(
            &mut reports,
            format!("S4c.P1.free_running.layer_{layer:02}.Bf16Emu.own_routing"),
            format!("layer_{layer:02}_out_v1"),
            &expected,
            &p1_trace[layer],
            FREE_RUNNING_LIMIT,
        )?;
    }

    ensure!(
        reports.len() == 11 && own_routing.len() == 6,
        "S4c must produce 11 gate and 6 own-routing comparisons, got {} and {}",
        reports.len(),
        own_routing.len()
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
    let own_routing_failures = own_routing.iter().filter(|report| !report.pass).count();
    let document = serde_json::json!({
        "slice": "S4c",
        "layers": [0, 1, 2, 3, 4],
        "layer_types": ["GDN", "PLE+GDN", "GDN", "QSA", "GDN"],
        "precision": "Bf16Emu",
        "p2_routing": "teacher-forced reference top-8 indices (R9); probabilities, weights and activations recomputed",
        "teacher_forced_rel_l2_limit": TEACHER_FORCED_LIMIT,
        "free_running_rel_l2_limit": FREE_RUNNING_LIMIT,
        "prompts": {
            "P1": "fully free-running tile(v1 embed_out) through layers 0..4 vs v1 outputs",
            "P2": "five teacher-forced layers plus free-running activations from tile(embed) through layer 4"
        },
        "pass": failures.is_empty(),
        "failures": failures,
        "results": reports,
        "own_routing_informational": {
            "gate": false,
            "reason": "R9: exact/near top-8 ties can discontinuously change experts despite small activation error",
            "failures": own_routing_failures,
            "results": own_routing,
        },
    });
    let output = artifacts.join("v2/compare_S4c.json");
    std::fs::write(&output, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("write comparison {}", output.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "test": "S4c",
            "comparisons": document["results"].as_array().map_or(0, Vec::len),
            "failures": document["failures"].as_array().map_or(0, Vec::len),
            "own_routing_informational_failures": own_routing_failures,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "pass": failures.is_empty(),
            "output": output,
        })
    );
    ensure!(failures.is_empty(), "S4c parity failures: {failures:?}");
    Ok(())
}
