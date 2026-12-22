//! Diagnóstico S5a (Bf16Emu): cadeia livre (só ids teacher-forced) camada a
//! camada contra uma captura completa de referência (40 camadas). Requer
//! `S5A_REF=<dir>` e `S5A_PROMPT=P2|P3`. Também roda cada camada
//! teacher-forced (entrada = `layer_in` da referência).

use std::path::{Path, PathBuf};

use anyhow::Result;
use harness_io::metrics::rel_l2;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::model40::{embed_tokens, forward_layers, forward_layers_with_trace};
use model::precision::Precision;

fn exact(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count() as f64
        / a.len() as f64
}

#[test]
#[ignore = "requires S5A_REF captures and the real model pack"]
fn chain_against_full_capture() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_REF").map(PathBuf::from) else {
        eprintln!("skip: S5A_REF not set");
        return Ok(());
    };
    let prompt = std::env::var("S5A_PROMPT").unwrap_or_else(|_| "P3".into());
    let home = std::env::var("HOME")?;
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    let (ids, _) = read_npy_i64(
        Path::new(&home).join(format!(".cache/llm-homelab/dumps/v2/{prompt}/ids.npy")),
    )?;
    let ids: Vec<u32> = ids.into_iter().map(|v| v as u32).collect();
    let embed = embed_tokens(&pack, &ids)?;
    let mut h = Vec::with_capacity(embed.len() * 4);
    for row in embed.chunks_exact(2048) {
        for _ in 0..4 {
            h.extend_from_slice(row);
        }
    }
    let first_in = read_npy_f32(dir.join("layer_00_prefill_layer_in.npy"))?.0;
    println!("embed tile exact {:.6}", exact(&first_in, &h));
    let trace = forward_layers_with_trace(&pack, 0..40, &h, &ids, Precision::Bf16Emu)?;
    let teacher = std::env::var("S5A_TEACHER").is_ok();
    for (layer, out) in trace.iter().enumerate() {
        let reference =
            read_npy_f32(dir.join(format!("layer_{layer:02}_prefill_layer_out.npy")))?.0;
        let mut line = format!(
            "L{layer:02} free: rel_l2 {:.3e} exact {:.5}",
            rel_l2(&reference, out),
            exact(&reference, out)
        );
        if teacher {
            let input = read_npy_f32(dir.join(format!("layer_{layer:02}_prefill_layer_in.npy")))?.0;
            let tf = forward_layers(&pack, layer..layer + 1, &input, &ids, Precision::Bf16Emu)?;
            line += &format!(
                " | teacher: rel_l2 {:.3e} exact {:.5}",
                rel_l2(&reference, &tf),
                exact(&reference, &tf)
            );
        }
        println!("{line}");
    }
    Ok(())
}
