use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;
use gpu::blk_moe::MoeBlock;
use gpu::harness::metrics;
use gpu::k_fused::FusionConfig;
use gpu::metal_engine::{EncodeMode, MetalEngine, pipeline_cache};
use gpu::k_qmv::Qmat;
use gpu::pack::GpuPack;
use gpu::prefill::{MoeWeights, PrefillWorkspace, moe_layer, qmm_project, slice_f32};
use harness_io::metrics::kl_from_logits;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::decoder::DECODER_FLAT_HIDDEN;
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

fn diagnose_qmv_batch() -> Result<()> {
    const ROWS: usize = 128;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, pack_path()?)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let workspace = PrefillWorkspace::new(&mut arena, ROWS)?;
    for label in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        let mat = Qmat::open(
            &pack,
            &format!("language_model.model.layers.3.self_attn.{label}"),
            64,
        )?;
        let x_data: Vec<f32> = (0..ROWS * mat.input)
            .map(|index| ((index * 17 + index / mat.input * 13) % 251) as f32 / 251.0 - 0.5)
            .collect();
        let mut x = arena.alloc_f32(x_data.len())?;
        x.fill_f32(&x_data);
        let mut batched = arena.alloc_f32(ROWS * mat.out)?;
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        qmm_project(
            &mut rec,
            &mat,
            &x,
            &workspace.qmm_partials,
            &batched,
            ROWS,
        )?;
        rec.commit_and_wait()?;
        let batched = batched.as_f32().to_vec();

        let mut single = arena.alloc_f32(mat.out)?;
        let mut worst = 0.0f64;
        let mut worst_max_abs = 0.0f64;
        for row in 0..ROWS {
            let x_row = slice_f32(&x, row * mat.input, mat.input)?;
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            gpu::k_qmv::qmv(&mut rec, &mat, &x_row, &single)?;
            rec.commit_and_wait()?;
            let comparison = metrics(
                single.as_f32(),
                &batched[row * mat.out..(row + 1) * mat.out],
            );
            let value = comparison.rel_l2;
            worst = worst.max(value);
            worst_max_abs = worst_max_abs.max(comparison.max_abs);
        }
        println!(
            "QMV batch layer 3 {label}: bits={} out={} worst rel_l2={worst:.6e} max_abs={worst_max_abs:.6e}",
            mat.bits, mat.out
        );
    }
    Ok(())
}

fn diagnose_moe_layer_zero() -> Result<()> {
    const ROWS: usize = 128;
    const HIDDEN: usize = 2048;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, pack_path()?)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let workspace = PrefillWorkspace::new(&mut arena, ROWS)?;
    let weights = MoeWeights::open(&pack, 0)?;
    let x_data: Vec<f32> = (0..ROWS * HIDDEN)
        .map(|index| ((index * 17 + index / HIDDEN * 13) % 251) as f32 / 251.0 - 0.5)
        .collect();
    let mut x = arena.alloc_f32(x_data.len())?;
    x.fill_f32(&x_data);
    let mut output = arena.alloc_f32(ROWS * HIDDEN)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    moe_layer(
        &mut rec,
        &weights,
        &x,
        &output,
        &workspace.moe_workspace,
        &workspace.qmm_partials,
        ROWS,
    )?;
    rec.commit_and_wait()?;
    let batched = output.as_f32().to_vec();

    let block = MoeBlock::open(&pack, 0, 64)?;
    let mut decode_workspace = block.workspace(&mut arena, 8)?;
    let mut decode_output = arena.alloc_f32(HIDDEN)?;
    let mut decoded = vec![0.0f32; ROWS * HIDDEN];
    for row in 0..ROWS {
        let x_row = slice_f32(&x, row * HIDDEN, HIDDEN)?;
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        block.decode(
            &mut rec,
            &mut decode_workspace,
            &x_row,
            &decode_output,
        )?;
        rec.commit_and_wait()?;
        decoded[row * HIDDEN..(row + 1) * HIDDEN]
            .copy_from_slice(decode_output.as_f32());
    }
    let mut worst = 0.0f64;
    let mut worst_row = 0;
    for row in 0..ROWS {
        let value = metrics(
            &decoded[row * HIDDEN..(row + 1) * HIDDEN],
            &batched[row * HIDDEN..(row + 1) * HIDDEN],
        )
        .rel_l2;
        if value > worst {
            worst = value;
            worst_row = row;
        }
    }
    println!("MoE layer 0 batch×decode: worst rel_l2={worst:.6e} row={worst_row}");
    Ok(())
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

    if std::env::var_os("LLMH_V12_DIAG_MOE").is_some() {
        diagnose_qmv_batch()?;
        diagnose_moe_layer_zero()?;
    }
    let mut engine = MetalEngine::open(pack_path()?)?;
    // A V12 é uma fatia independente: o prefill em lote usa as APIs
    // não fundidas e o mesmo deve valer para a referência por decode.  As
    // fusões da V11b são um A/B independente e não devem enterse neste gate.
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.set_encode_mode(EncodeMode::LegacySerial);
    let started = Instant::now();
    let batched = engine.prefill_batched(&ids)?;
    let batched_s = started.elapsed().as_secs_f64();
    let batched_metrics = metrics(reference_last, &batched);
    let batched_hidden = engine.v12_last_hidden();
    let batched_state = engine.v12_state_snapshot();

    let started = Instant::now();
    let decode = engine.prefill(&ids)?;
    let decode_s = started.elapsed().as_secs_f64();
    let decode_metrics = metrics(reference_last, &decode);
    let cross_metrics = metrics(&decode, &batched);
    let decode_hidden = engine.v12_last_hidden();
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
    for (batch, decode) in batched_state.iter().zip(&decode_state) {
        for (index, (left, right)) in batch.tensors.iter().zip(&decode.tensors).enumerate() {
            if left.len() == right.len() {
                println!(
                    "state layer {:02} {} tensor {index}: rel_l2={:.6e}",
                    batch.layer,
                    batch.kind,
                    metrics(left, right).rel_l2,
                );
            }
        }
    }
    if let (Some(batch), Some(decode)) = (batched_state.first(), decode_state.first()) {
        let m = metrics(&batch.tensors[0], &decode.tensors[0]);
        println!("layer0 conv: rel_l2={:.6e} max_abs={:.6e}", m.rel_l2, m.max_abs);
    }
    println!(
        "hidden batch×M1: rel_l2={:.6e} max_abs={:.6e}",
        metrics(&decode_hidden, &batched_hidden).rel_l2,
        metrics(&decode_hidden, &batched_hidden).max_abs,
    );
    println!(
        "M=1: rel_l2(MLX)={:.6e} max_abs={:.6e} em {:.3}s; batch×M1 rel_l2={:.6e} max_abs={:.6e}",
        decode_metrics.rel_l2,
        decode_metrics.max_abs,
        decode_s,
        cross_metrics.rel_l2,
        cross_metrics.max_abs,
    );

    if std::env::var_os("LLMH_V12_DIAG_LAYERS").is_some() {
        let p2_ids = read_ids(&dumps.join("P2/ids.npy"))?;
        for layer in [0usize, 1, 2, 3, 10, 20, 30, 39] {
            let (input, input_shape) = read_npy_f32(
                &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_in.npy")),
            )?;
            let (expected, expected_shape) = read_npy_f32(
                &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_out.npy")),
            )?;
            let width = DECODER_FLAT_HIDDEN;
            ensure!(input_shape == [p2_ids.len(), width], "P2 input {layer}");
            ensure!(expected_shape == [p2_ids.len(), width], "P2 output {layer}");
            let mut repeated_input = Vec::new();
            let mut repeated_ids = Vec::new();
            while repeated_ids.len() < 128 {
                repeated_input.extend_from_slice(&input);
                repeated_ids.extend_from_slice(&p2_ids);
            }
            repeated_input.truncate(128 * width);
            repeated_ids.truncate(128);
            let batch_layer = engine.teacher_forced_layer_batched(
                layer,
                &repeated_input,
                &repeated_ids,
            )?;
            let decode_layer = engine.teacher_forced_layer(layer, &repeated_input, &repeated_ids)?;
            let mut repeated_expected = Vec::new();
            while repeated_expected.len() < batch_layer.len() {
                repeated_expected.extend_from_slice(&expected);
            }
            repeated_expected.truncate(batch_layer.len());
            println!(
                "layer {layer}: batch×M1 rel_l2={:.6e}; batch×MLX rel_l2={:.6e}",
                metrics(&decode_layer, &batch_layer).rel_l2,
                metrics(&repeated_expected, &batch_layer).rel_l2,
            );
        }
    }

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
