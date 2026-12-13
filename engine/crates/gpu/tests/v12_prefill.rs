use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::metrics;
use gpu::metal_engine::MetalEngine;
use harness_io::metrics::kl_from_logits;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::engine_api::LmEngine;

const VOCAB: usize = 248_320;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(shape.len() == 1 && !ids.is_empty(), "ids inválidos: {shape:?}");
    ids.into_iter()
        .map(|id| u32::try_from(id).context("token id fora de u32"))
        .collect()
}

fn top1(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_batched_smoke() -> Result<()> {
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(ids.len() == 156, "P3 deve ter 156 tokens");
    let (reference, shape) = read_npy_f32(&dumps.join("P3/global_prefill_logits.npy"))?;
    ensure!(shape == [ids.len(), VOCAB], "shape P3: {shape:?}");
    let reference_last = &reference[(ids.len() - 1) * VOCAB..];

    let mut engine = MetalEngine::open(pack_path()?)?;
    let started = Instant::now();
    let batched = engine.prefill_batched(&ids)?;
    let batched_s = started.elapsed().as_secs_f64();
    let batched_metrics = metrics(reference_last, &batched);
    let batched_state = engine.v12_state_snapshot();

    let started = Instant::now();
    let decode = engine.prefill(&ids)?;
    let decode_s = started.elapsed().as_secs_f64();
    let decode_metrics = metrics(reference_last, &decode);
    let cross_metrics = metrics(&decode, &batched);
    let decode_state = engine.v12_state_snapshot();
    let mut worst_state = 0.0f64;
    let mut worst_state_label = String::new();
    for (batch, decode) in batched_state.iter().zip(&decode_state) {
        for (index, (left, right)) in batch.tensors.iter().zip(&decode.tensors).enumerate() {
            if left.len() != right.len() {
                println!("state shape mismatch: layer {} {} tensor {index}: {} vs {}", batch.layer, batch.kind, left.len(), right.len());
                continue;
            }
            let value = metrics(left, right).rel_l2;
            if value > worst_state {
                worst_state = value;
                worst_state_label = format!("layer {} {} tensor {index}", batch.layer, batch.kind);
            }
        }
    }

    println!(
        "batched: rel_l2(MLX)={:.6e} KL={:.6e} top1={} (ref {}) em {:.3}s ({:.1} tok/s)",
        batched_metrics.rel_l2,
        kl_from_logits(reference_last, &batched),
        top1(&batched),
        top1(reference_last),
        batched_s,
        ids.len() as f64 / batched_s,
    );
    println!(
        "state batch×M1: worst rel_l2={:.6e} ({worst_state_label})",
        worst_state,
    );
    if let (Some(batch), Some(decode)) = (batched_state.first(), decode_state.first()) {
        let m = metrics(&batch.tensors[0], &decode.tensors[0]);
        println!("layer0 conv: rel_l2={:.6e} max_abs={:.6e}", m.rel_l2, m.max_abs);
    }
    println!(
        "M=1: rel_l2(MLX)={:.6e} max_abs={:.6e} em {:.3}s; batch×M1 rel_l2={:.6e} max_abs={:.6e}",
        decode_metrics.rel_l2,
        decode_metrics.max_abs,
        decode_s,
        cross_metrics.rel_l2,
        cross_metrics.max_abs,
    );

    let ids_1k: Vec<u32> = (0..1024).map(|index| ids[index % ids.len()]).collect();
    let started = Instant::now();
    let logits_1k = engine.prefill_batched(&ids_1k)?;
    let elapsed_1k = started.elapsed().as_secs_f64();
    println!(
        "prefill 1K: {:.3}s ({:.1} tok/s), logits={}",
        elapsed_1k,
        1024.0 / elapsed_1k,
        logits_1k.len(),
    );
    Ok(())
}
