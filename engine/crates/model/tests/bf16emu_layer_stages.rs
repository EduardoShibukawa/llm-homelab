//! Diagnóstico S5a (Bf16Emu): estágios de uma camada (HC, GDN/QSA, MoE)
//! contra uma captura completa de referência. Requer `S5A_REF=<dir>` e
//! `S5A_PROMPT=P2|P3` (sem `S5A_REF` usa `/tmp/s5a-ref-all`).

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use harness_io::metrics::{max_abs, rel_l2};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::gdn::{GDN_HIDDEN, GdnState, GdnWeights};
use model::hc::{HcWeights, hc_read, hc_write};
use model::moe_block::{MoeWeights, TOP_K};
use model::precision::Precision;

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("S5A_REF") {
        return Ok(PathBuf::from(path));
    }
    Ok(PathBuf::from("/tmp/s5a-ref-all"))
}

fn read(path: &Path) -> Result<Vec<f32>> {
    let (values, _) = read_npy_f32(path)?;
    Ok(values)
}

fn count(test: &str, reference: &[f32], candidate: &[f32]) {
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "  {test}: exact={exact}/{} rel_l2={:.3e} max_abs={:.3e}",
        reference.len(),
        rel_l2(reference, candidate),
        max_abs(reference, candidate)
    );
}

#[test]
#[ignore = "requires S5A_REF captures and the real model pack"]
fn stages_diagnostic() -> Result<()> {
    let home = std::env::var("HOME").unwrap();
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    let dumps = dumps_path()?;
    let layers: Vec<usize> = std::env::var("S5A_LAYERS")
        .unwrap_or_else(|_| "0,3,12,23,26".to_string())
        .split(',')
        .filter_map(|value| value.trim().parse().ok())
        .collect();
    let prompt = std::env::var("S5A_PROMPT").unwrap_or_else(|_| "P2".to_string());
    let (ids, _) = read_npy_i64(
        Path::new(&std::env::var("HOME").unwrap())
            .join(format!(".cache/llm-homelab/dumps/v2/{prompt}/ids.npy")),
    )?;
    let rows = ids.len();
    println!("prompt {prompt} rows {rows}");

    for layer in layers {
        println!("STAGES layer={layer}");
        let layer_in = read(&dumps.join(format!("layer_{layer:02}_prefill_layer_in.npy")))?;
        let layer_out = read(&dumps.join(format!("layer_{layer:02}_prefill_layer_out.npy")))?;
        count("layer_in==dump", &layer_in, &layer_in);

        // HC attn read against the captured mixed/inject.
        let attn_hc = HcWeights::load(&pack, layer, "attn")?;
        let ref_mixed = read(&dumps.join(format!("layer_{layer:02}_prefill_hc_attn_mixed.npy")))?;
        let ref_inject = read(&dumps.join(format!("layer_{layer:02}_prefill_hc_attn_inject.npy")))?;
        let (mixed, inject) = hc_read(&attn_hc, &layer_in, rows)?;
        count("hc_attn_mixed", &ref_mixed, &mixed);
        count("hc_attn_inject", &ref_inject, &inject);

        // GDN (only for GDN layers).
        let gdn_out_path = dumps.join(format!("layer_{layer:02}_prefill_gdn_out.npy"));
        if gdn_out_path.exists() {
            let ref_gdn = read(&gdn_out_path)?;
            let gdn = GdnWeights::load_with_precision(&pack, layer, Precision::Bf16Emu)?;
            let mut state = GdnState::new();
            let gdn_out = gdn.forward(&mixed, &mut state)?;
            count("gdn_out(entrada=mixed nossa)", &ref_gdn, &gdn_out);
            let ref_gdn_in = read(&dumps.join(format!("layer_{layer:02}_prefill_gdn_in.npy")))?;
            let mut state2 = GdnState::new();
            let gdn_out2 = gdn.forward(&ref_gdn_in, &mut state2)?;
            count("gdn_out(entrada=mixed ref)", &ref_gdn, &gdn_out2);
        }
        let qsa_out_path = dumps.join(format!("layer_{layer:02}_prefill_qsa_out.npy"));
        if qsa_out_path.exists() {
            let ref_qsa = read(&qsa_out_path)?;
            let ref_qsa_in = read(&dumps.join(format!("layer_{layer:02}_prefill_qsa_in.npy")))?;
            let qsa = model::qsa::Qsa::new(&pack, layer)?;
            let mut cache = model::kvcache::KvCache::new(2, 256)?;
            let out = qsa
                .forward_with_precision(&ref_qsa_in, rows, &mut cache, Precision::Bf16Emu)?
                .output;
            count("qsa_out(entrada ref)", &ref_qsa, &out);
        }

        // HC write against the captured mlp input.
        let block = if gdn_out_path.exists() {
            read(&gdn_out_path)?
        } else {
            read(&dumps.join(format!("layer_{layer:02}_prefill_qsa_out.npy")))?
        };
        let ref_mlp_in = read(&dumps.join(format!("layer_{layer:02}_prefill_hc_mlp_in.npy")))?;
        let written = hc_write(&layer_in, &block, &inject, 4, GDN_HIDDEN)?;
        count("hc_write(attn)", &ref_mlp_in, &written);

        // HC mlp read + MoE with reference indices.
        let mlp_hc = HcWeights::load(&pack, layer, "mlp")?;
        let ref_mixed2 = read(&dumps.join(format!("layer_{layer:02}_prefill_hc_mlp_mixed.npy")))?;
        let (mixed2, _inject2) = hc_read(&mlp_hc, &written, rows)?;
        count("hc_mlp_mixed", &ref_mixed2, &mixed2);
        let ref_moe_in = read(&dumps.join(format!("layer_{layer:02}_prefill_moe_in.npy")))?;
        let (mixed2_ref, _) = hc_read(&mlp_hc, &ref_mlp_in, rows)?;
        count("hc_mlp_mixed(entrada ref)", &ref_mixed2, &mixed2_ref);

        let moe = MoeWeights::open(&pack, layer)?;
        let (idx, shape) =
            read_npy_i64(dumps.join(format!("layer_{layer:02}_prefill_moe_topk_idx.npy")))?;
        ensure!(shape == [rows, TOP_K]);
        let forced: Vec<usize> = idx.into_iter().map(|v| v as usize).collect();
        let ref_moe_out = read(&dumps.join(format!("layer_{layer:02}_prefill_moe_out.npy")))?;
        let forced_out = moe.forward_forced(&ref_moe_in, rows, &forced)?;
        count("moe_out(forced, entrada ref)", &ref_moe_out, &forced_out);
        let own = moe.forward(&ref_moe_in, rows)?;
        count("moe_out(own, entrada ref)", &ref_moe_out, &own.y);
        let through = moe.forward(&mixed2_ref, rows)?;
        count("moe_out(own, cadeia nossa)", &ref_moe_out, &through.y);

        // Full layer through the public API for reference.
        let mut trace = model::model40::forward_layers_with_trace_and_routing(
            &pack,
            layer..layer + 1,
            &layer_in,
            &ids.iter().map(|&v| v as u32).collect::<Vec<_>>(),
            Precision::Bf16Emu,
            &[&forced],
        )?;
        count("layer_out(forced)", &layer_out, &trace.pop().unwrap());
    }
    println!("STAGES_DIAGN_OK");
    Ok(())
}
