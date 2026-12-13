use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::blk_moe::MoeBlock;
use gpu::harness::{self, Tier, compare, metrics};
use gpu::k_attn::{KvCacheGpu, TwoPassScratch};
use gpu::k_fused::FusionConfig;
use gpu::k_gather::GatherMat;
use gpu::metal_engine::{EncodeMode, MetalEngine, pipeline_cache};
use gpu::k_qmv::Qmat;
use gpu::pack::GpuPack;
use gpu::prefill::{
    MoeWeights, PrefillWorkspace, fill_u32, gather_qmm_rhs_tiled, moe_layer,
    prefill_attention, qmm_project, slice_f32,
};
use harness_io::metrics::kl_from_logits;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::decoder::DECODER_FLAT_HIDDEN;
use loader::Pack;
use model::decoder::DecoderLayer;
use model::engine_api::LmEngine;
use model::mlx_emu::{attn, qk::{self, QMat}};
use model::precision::Precision;
use model::qsa::{ATTENTION_SCALE, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS};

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
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let workspace = PrefillWorkspace::new(&mut arena, ROWS)?;
    for base in [
        "language_model.model.layers.3.self_attn.q_proj",
        "language_model.model.layers.3.self_attn.k_proj",
        "language_model.model.layers.3.self_attn.v_proj",
        "language_model.model.layers.3.self_attn.o_proj",
        "language_model.model.layers.0.linear_attn.in_proj_qkv",
        "language_model.model.layers.0.linear_attn.out_proj",
    ] {
        let mat = Qmat::open(&pack, base, 64)?;
        let x_data: Vec<f32> = (0..ROWS * mat.input)
            .map(|index| ((index * 17 + index / mat.input * 13) % 251) as f32 / 251.0 - 0.5)
            .collect();
        let mut x = arena.alloc_f32(x_data.len())?;
        x.fill_f32(&x_data);
        let batched = arena.alloc_f32(ROWS * mat.out)?;
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        qmm_project(&mut rec, &mat, &x, &workspace.qmm_partials, &batched, ROWS)?;
        rec.commit_and_wait()?;
        let expected = qk::forward(&QMat::from_pack(&cpu_pack, base)?, &x_data, ROWS);
        let row = compare(Tier::T0, "V12.qmm_batch", base, &expected, batched.as_f32());
        println!("{}", serde_json::to_string(&row)?);
        ensure!(row.pass, "qmm_batch fora de T0 em {base}: {row:?}");
        if std::env::var_os("LLMH_V12_MICROBENCH").is_some() {
            for sample in 0..3 {
                let started = Instant::now();
                let mut rec = Recorder::new(&ctx, &pipelines);
                rec.begin_step()?;
                qmm_project(&mut rec, &mat, &x, &workspace.qmm_partials, &batched, ROWS)?;
                rec.commit_and_wait()?;
                let elapsed = started.elapsed().as_secs_f64();
                println!(
                    "BENCH qmm rows={ROWS} K={} N={} sample={sample}: {:.3} ms {:.3} TFLOP/s (gpu {:?})",
                    mat.input,
                    mat.out,
                    elapsed * 1e3,
                    2.0 * ROWS as f64 * mat.input as f64 * mat.out as f64 / elapsed / 1e12,
                    rec.gpu_seconds(),
                );
            }
        }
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

fn diagnose_gather_qmm_rhs() -> Result<()> {
    const TOKENS: usize = 128;
    const PER_EXPERT: usize = 20;
    const PAIRS: usize = 256 * PER_EXPERT;
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let base = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let mat = GatherMat::open(&pack, base, 64)?;
    let (source, shape) = read_npy_f32(
        &dumps_path()?.join("P3/global_prefill_embed_out.npy"),
    )?;
    ensure!(shape[1] == mat.input, "gather input shape: {shape:?}");
    let mut x_data = Vec::with_capacity(TOKENS * mat.input);
    for row in 0..TOKENS {
        let source_row = row % shape[0];
        x_data.extend_from_slice(&source[source_row * mat.input..(source_row + 1) * mat.input]);
    }
    let tokens: Vec<u32> = (0..PAIRS).map(|pair| (pair % TOKENS) as u32).collect();
    let offsets: Vec<u32> = (0..mat.experts)
        .map(|expert| (expert * PER_EXPERT) as u32)
        .collect();
    let counts = vec![PER_EXPERT as u32; mat.experts];
    let mut arena = Arena::new(&ctx.device);
    let mut x = arena.alloc_f32(x_data.len())?;
    x.fill_f32(&x_data);
    let mut token_view = arena.alloc(PAIRS, ElementType::U32)?;
    let mut offset_view = arena.alloc(mat.experts, ElementType::U32)?;
    let mut count_view = arena.alloc(mat.experts, ElementType::U32)?;
    fill_u32(&mut token_view, &tokens)?;
    fill_u32(&mut offset_view, &offsets)?;
    fill_u32(&mut count_view, &counts)?;
    let output = arena.alloc_f32(PAIRS * mat.out)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    gather_qmm_rhs_tiled(
        &mut rec,
        &mat,
        &x,
        &token_view,
        &offset_view,
        &count_view,
        &output,
    )?;
    rec.commit_and_wait()?;
    let mut expected = vec![0.0f32; PAIRS * mat.out];
    for expert in 0..mat.experts {
        let mut expert_x = Vec::with_capacity(PER_EXPERT * mat.input);
        for pair in expert * PER_EXPERT..(expert + 1) * PER_EXPERT {
            let token = tokens[pair] as usize;
            expert_x.extend_from_slice(&x_data[token * mat.input..(token + 1) * mat.input]);
        }
        let expert_mat = QMat::expert_from_pack(&cpu_pack, base, expert)?;
        let values = qk::gather(&expert_mat, &expert_x, PER_EXPERT, PAIRS, mat.experts);
        for local in 0..PER_EXPERT {
            let pair = expert * PER_EXPERT + local;
            expected[pair * mat.out..(pair + 1) * mat.out]
                .copy_from_slice(&values[local * mat.out..(local + 1) * mat.out]);
        }
    }
    let row = compare(Tier::T0, "V12.gather_qmm_rhs_tiled", base, &expected, output.as_f32());
    println!("{}", serde_json::to_string(&row)?);
    ensure!(row.pass, "gather_qmm_rhs_tiled fora de T0: {row:?}");
    if std::env::var_os("LLMH_V12_MICROBENCH").is_some() {
        for sample in 0..3 {
            let started = Instant::now();
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            gather_qmm_rhs_tiled(
                &mut rec, &mat, &x, &token_view, &offset_view, &count_view, &output,
            )?;
            rec.commit_and_wait()?;
            let elapsed = started.elapsed().as_secs_f64();
            println!(
                "BENCH gather pairs={PAIRS} K={} N={} sample={sample}: {:.3} ms {:.3} TFLOP/s (gpu {:?})",
                mat.input,
                mat.out,
                elapsed * 1e3,
                2.0 * PAIRS as f64 * mat.input as f64 * mat.out as f64 / elapsed / 1e12,
                rec.gpu_seconds(),
            );
        }
    }
    Ok(())
}

fn diagnose_prefill_attention() -> Result<()> {
    const ROWS: usize = 23;
    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let mut cache = KvCacheGpu::new(&ctx, NUM_KV_HEADS, HEAD_DIM, ROWS)?;
    let mut state = 0x1234_5678u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25;
        harness::bf16_to_f32(harness::bf16_bits(value))
    };
    let keys: Vec<f32> = (0..ROWS * NUM_KV_HEADS * HEAD_DIM).map(|_| next()).collect();
    let values: Vec<f32> = (0..ROWS * NUM_KV_HEADS * HEAD_DIM).map(|_| next()).collect();
    let query: Vec<f32> = (0..ROWS * NUM_HEADS * HEAD_DIM).map(|_| next()).collect();
    let mut k_view = arena.alloc_f32(keys.len())?;
    let mut v_view = arena.alloc_f32(values.len())?;
    let mut q_view = arena.alloc_f32(query.len())?;
    k_view.fill_f32(&keys);
    v_view.fill_f32(&values);
    q_view.fill_f32(&query);
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    cache.append(&mut rec, &k_view, &v_view, ROWS)?;
    rec.commit_and_wait()?;
    let output = arena.alloc_f32(query.len())?;
    let scratch = TwoPassScratch::new(&mut arena, ROWS, NUM_HEADS)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    prefill_attention(
        &mut rec,
        &q_view,
        cache.keys(),
        cache.values(),
        &output,
        0,
        ROWS,
        ROWS,
        &scratch,
    )?;
    rec.commit_and_wait()?;
    let mut expected = Vec::with_capacity(query.len());
    for row in 0..ROWS {
        for head in 0..NUM_HEADS {
            let q = &query[(row * NUM_HEADS + head) * HEAD_DIM..][..HEAD_DIM];
            let kv_head = head / (NUM_HEADS / NUM_KV_HEADS);
            let mut out = vec![0.0f32; HEAD_DIM];
            attn::unfused_row(
                q,
                ATTENTION_SCALE,
                row,
                ROWS,
                ROWS,
                |token, dim| keys[token * NUM_KV_HEADS * HEAD_DIM + kv_head * HEAD_DIM + dim],
                |token, dim| values[token * NUM_KV_HEADS * HEAD_DIM + kv_head * HEAD_DIM + dim],
                &mut out,
            );
            expected.extend_from_slice(&out);
        }
    }
    let row = compare(
        Tier::T1_TRANSCENDENTAL,
        "V12.k_prefill_attention",
        "synthetic rows=23",
        &expected,
        output.as_f32(),
    );
    println!("{}", serde_json::to_string(&row)?);
    ensure!(row.pass, "k_prefill_attention fora de T1: {row:?}");
    if std::env::var_os("LLMH_V12_MICROBENCH").is_some() {
        const BENCH_ROWS: usize = 512;
        let mut bench_cache = KvCacheGpu::new(&ctx, NUM_KV_HEADS, HEAD_DIM, BENCH_ROWS)?;
        let keys: Vec<f32> = (0..BENCH_ROWS * NUM_KV_HEADS * HEAD_DIM).map(|_| next()).collect();
        let values: Vec<f32> = (0..BENCH_ROWS * NUM_KV_HEADS * HEAD_DIM).map(|_| next()).collect();
        let query: Vec<f32> = (0..BENCH_ROWS * NUM_HEADS * HEAD_DIM).map(|_| next()).collect();
        let mut k_view = arena.alloc_f32(keys.len())?;
        let mut v_view = arena.alloc_f32(values.len())?;
        let mut q_view = arena.alloc_f32(query.len())?;
        k_view.fill_f32(&keys);
        v_view.fill_f32(&values);
        q_view.fill_f32(&query);
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        bench_cache.append(&mut rec, &k_view, &v_view, BENCH_ROWS)?;
        rec.commit_and_wait()?;
        let output = arena.alloc_f32(query.len())?;
        let scratch = TwoPassScratch::new(&mut arena, BENCH_ROWS, NUM_HEADS)?;
        for sample in 0..3 {
            let started = Instant::now();
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            prefill_attention(
                &mut rec, &q_view, bench_cache.keys(), bench_cache.values(), &output,
                0, BENCH_ROWS, BENCH_ROWS, &scratch,
            )?;
            rec.commit_and_wait()?;
            println!(
                "BENCH attention rows={BENCH_ROWS} sample={sample}: {:.3} ms (gpu {:?})",
                started.elapsed().as_secs_f64() * 1e3,
                rec.gpu_seconds(),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_kernel_parity() -> Result<()> {
    diagnose_qmv_batch()?;
    diagnose_gather_qmm_rhs()?;
    diagnose_prefill_attention()?;
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_layer_parity() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let mut engine = MetalEngine::open(&pack_dir)?;
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.set_encode_mode(EncodeMode::LegacySerial);
    let selected = std::env::var("LLMH_V12_LAYERS").ok().map(|value| {
        value
            .split(',')
            .map(|item| item.parse::<usize>().context("LLMH_V12_LAYERS inválido"))
            .collect::<Result<Vec<_>>>()
    }).transpose()?;
    let layers: Vec<usize> = selected.unwrap_or_else(|| (0..40).collect());
    let mut rows = Vec::new();
    for layer in layers {
        let (input, input_shape) = read_npy_f32(
            &dumps.join(format!("P3/layer_{layer:02}_prefill_layer_in.npy")),
        )?;
        let (expected_mlx, output_shape) = read_npy_f32(
            &dumps.join(format!("P3/layer_{layer:02}_prefill_layer_out.npy")),
        )?;
        ensure!(input_shape == [ids.len(), DECODER_FLAT_HIDDEN], "P3 input {layer}");
        ensure!(output_shape == input_shape, "P3 output {layer}");
        let candidate = engine.teacher_forced_layer_batched(layer, &input, &ids)?;
        let mut oracle = DecoderLayer::load(&cpu_pack, layer, Precision::Bf16Emu)?;
        let mut state = oracle.initial_state()?;
        let expected = oracle.forward(&input, &ids, &mut state)?;
        let cpu_metrics = metrics(&expected, &candidate);
        let mlx_metrics = metrics(&expected_mlx, &candidate);
        let pass = cpu_metrics.rel_l2 <= 2e-3 && mlx_metrics.rel_l2 <= 1e-2;
        let row = serde_json::json!({
            "test": "V12.teacher_forced_layer",
            "layer": layer,
            "cpu_rel_l2": cpu_metrics.rel_l2,
            "cpu_max_abs": cpu_metrics.max_abs,
            "mlx_rel_l2": mlx_metrics.rel_l2,
            "pass": pass,
        });
        println!("{row}");
        rows.push(row);
    }
    let pass = rows.iter().all(|row| row["pass"].as_bool() == Some(true));
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/tasks/TASK-003-artifacts/compare_V12_layers.json");
    harness::write_json(path, &serde_json::json!({
        "test": "V12.teacher_forced_layers",
        "pass": pass,
        "layers": rows,
    }))?;
    ensure!(pass, "uma ou mais camadas fora da paridade");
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
