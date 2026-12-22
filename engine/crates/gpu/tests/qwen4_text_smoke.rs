#![cfg(target_os = "macos")]
use anyhow::{Context, Result};
use gpu::metal_engine::MetalEngine;
use model::engine_api::LmEngine;

#[test]
#[ignore]
fn qwen4_hf_text_smoke() -> Result<()> {
    let pack = std::path::PathBuf::from(
        std::env::var("SMOKE_PACK").unwrap_or_else(|_| "/tmp/qwen4-q4pack".into()),
    );
    if !pack.exists() {
        eprintln!("skip: missing pack");
        return Ok(());
    }
    let mut engine = MetalEngine::open(&pack).context("open qwen4 pack")?;
    eprintln!(
        "opened vocab={} max_context={}",
        engine.vocab(),
        engine.max_context()
    );
    let prompt = vec![1u32, 2, 3, 4];
    let logits = engine.prefill(&prompt).context("prefill")?;
    eprintln!("prefill logits={}", logits.len());
    let mut v: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top5 logits={:?}", &v[..5]);
    let mut next = v[0].0 as u32;
    let mut out = vec![next];
    for _ in 0..8 {
        let logits = engine.decode(next).context("decode")?;
        next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        out.push(next);
    }
    eprintln!("generated ids={:?}", out);
    Ok(())
}
