#![cfg(target_os = "macos")]
use anyhow::{Context, Result};
use gpu::metal_engine::MetalEngine;
use model::engine_api::LmEngine;

#[test]
#[ignore]
fn hf_qwen35_text_smoke() -> Result<()> {
    let pack = std::path::PathBuf::from("/tmp/qwen35a3b-q4pack");
    if !pack.exists() {
        eprintln!("skip: missing pack");
        return Ok(());
    }
    let mut engine = MetalEngine::open(&pack).context("open hf pack")?;
    eprintln!(
        "opened vocab={} max_context={}",
        engine.vocab(),
        engine.max_context()
    );
    let prompt = vec![1u32, 2, 3, 4];
    let logits = engine.prefill(&prompt).context("prefill")?;
    eprintln!("prefill logits={}", logits.len());
    let mut next = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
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
