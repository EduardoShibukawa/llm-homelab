//! IDXb — atenção esparsa contra a atenção densa, com os pesos da camada 11.
//!
//! Duas instâncias da mesma camada recebem a mesma entrada em cada passo: uma
//! segue o caminho denso (o do MLX) e a outra seleciona blocos pelo indexer e
//! lê só eles. Enquanto o contexto for menor que o orçamento, o indexer escolhe
//! todos os blocos, então as duas saídas devem bater.
//!
//! Rode com:
//! `cargo test --release -p gpu --test idxb_sparse -- --nocapture`
#![cfg(target_os = "macos")]

use std::path::PathBuf;

use anyhow::{Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;
use gpu::blk_qsa::{AttnMode, BlkQsa, QsaWorkspace};
use gpu::metal_engine::pipeline_cache;
use gpu::pack::GpuPack;

/// Camada QSA do pack.
const LAYER: usize = 11;
/// Tokens do teste: 24 blocos de 4.
const TOKENS: usize = 96;
/// Cap do cache das duas instâncias.
const CAP: usize = 256;

fn pack_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return PathBuf::from(path);
    }
    PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".cache/llm-homelab/pack-aligned")
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in got.iter().zip(want) {
        let d = (*a - *b) as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn sparse_attention_matches_dense_on_a_short_context() -> Result<()> {
    let dir = pack_dir();
    if !dir.join("model.safetensors.index.json").exists() {
        eprintln!("pack ausente em {}: teste pulado", dir.display());
        return Ok(());
    }
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    // Sentinela no offset 0 da arena: garante que nenhum `rebind` do indexer pisa no prefixo do pool.
    let mut sentinel = arena.alloc_f32(256)?;
    let sentinel_pattern: Vec<f32> = (0..256).map(|i| 13.5 + i as f32 * 0.25).collect();
    sentinel.fill_f32(&sentinel_pattern);

    let mut dense = BlkQsa::open(&ctx, &pack, LAYER, CAP)?;
    let mut sparse = BlkQsa::open(&ctx, &pack, LAYER, CAP)?;
    let top_k = model::qsa_indexer::IndexerConfig::default().block_topk();
    sparse.attach_indexer(&pack, &mut arena, CAP, top_k, gpu::prefill::prefill_chunk())?;
    ensure!(sparse.indexer_enabled(), "indexer não anexado");

    let hidden = model::qsa::HIDDEN_SIZE;
    let ws = QsaWorkspace::new(&mut arena, 1)?;
    let x_buf = arena.alloc_f32(hidden)?;
    let dense_out = arena.alloc_f32(hidden)?;
    let sparse_out = arena.alloc_f32(hidden)?;

    let mut dense_all = Vec::new();
    let mut sparse_all = Vec::new();
    for step in 0..TOKENS {
        let values: Vec<f32> = (0..hidden)
            .map(|i| (((i + step * 17) * 41 % 211) as f32 - 105.0) / 400.0)
            .collect();
        {
            let mut view = x_buf.clone();
            view.fill_f32(&values);
        }

        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        dense.forward_rows(&mut rec, &x_buf, &dense_out, &ws, 1, AttnMode::Fused)?;
        rec.commit_and_wait()?;
        dense_all.extend_from_slice(dense_out.as_f32());

        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        sparse.forward_rows(&mut rec, &x_buf, &sparse_out, &ws, 1, AttnMode::Fused)?;
        rec.commit_and_wait()?;
        sparse_all.extend_from_slice(sparse_out.as_f32());
    }

    let l2 = rel_l2(&sparse_all, &dense_all);
    let indexer_tokens = sparse.indexer_tokens().unwrap_or(0);
    println!(
        "{TOKENS} passos, cap {CAP}: esparsa×densa rel_l2={l2:.3e}; cursor do indexer {indexer_tokens}"
    );

    assert_eq!(dense.cache().len(), TOKENS);
    assert_eq!(sparse.cache().len(), TOKENS);
    assert_eq!(indexer_tokens, TOKENS, "cursor do indexer fora de passo");
    assert_eq!(
        sentinel.as_f32(),
        sentinel_pattern.as_slice(),
        "indexer sobrescreveu o início da arena"
    );

    // Conferir o pooling incremental (RoPE absoluto por bloco) contra o oráculo CPU.
    let idx_cache = sparse.indexer_cache().expect("cache do indexer");
    let cfg = model::qsa_indexer::IndexerConfig::default();
    let raw_keys = &idx_cache.raw().as_f32()[..TOKENS * cfg.head_dim];
    let pooled_gpu = &idx_cache.pooled().as_f32()[..(TOKENS / cfg.compress_ratio) * cfg.head_dim];
    let k_norm_name =
        format!("language_model.model.layers.{LAYER}.self_attn.indexer.k_layernorm.weight");
    let k_norm_tensor = pack.tensor(&k_norm_name).expect("k_layernorm.weight");
    let k_norm_cpu: Vec<f32> = k_norm_tensor
        .as_bf16_u16()
        .iter()
        .map(|&bits| gpu::harness::bf16_to_f32(bits))
        .collect();
    let mut pooled_cpu = Vec::new();
    let n_blocks =
        model::qsa_indexer::prepare_blocks(&cfg, raw_keys, &k_norm_cpu, &mut pooled_cpu)?;
    assert_eq!(n_blocks, TOKENS / cfg.compress_ratio);
    let pool_l2 = rel_l2(pooled_gpu, &pooled_cpu);
    println!("pooling incremental ({n_blocks} blocos) GPU×CPU rel_l2={pool_l2:.3e}");
    assert!(
        pool_l2 < 1e-3,
        "pooling incremental divergiu do oráculo CPU (rel_l2={pool_l2:.3e})"
    );

    // A esparsa soma o escore em ordem diferente (simd_sum contra soma
    // sequencial), então a igualdade é até arredondamento, não bit a bit.
    // Limiar apertado de < 1e-2 para <= 4e-3 (decisão do owner 2026-12-17,
    // item 5); medido 3,633e-3 na IDXv.
    assert!(l2 <= 4e-3, "atenção esparsa divergiu da densa ({l2:.3e})");
    Ok(())
}

#[test]
#[ignore = "avaliação de qualidade por top_k em 2048 tokens; rode com --release --ignored --nocapture"]
fn evaluate_topk_quality_vs_dense_2k() -> Result<()> {
    let dir = pack_dir();
    ensure!(
        dir.join("model.safetensors.index.json").exists(),
        "pack ausente em {}",
        dir.display()
    );
    const EVAL_TOKENS: usize = 2048;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let hidden = model::qsa::HIDDEN_SIZE;

    // Gera 2048 passos na versão densa (referência exata).
    let mut arena = Arena::new(&ctx.device);
    let mut dense = BlkQsa::open(&ctx, &pack, LAYER, EVAL_TOKENS)?;
    let ws = QsaWorkspace::new(&mut arena, 1)?;
    let x_buf = arena.alloc_f32(hidden)?;
    let out_buf = arena.alloc_f32(hidden)?;
    let mut dense_last256 = Vec::new();
    for step in 0..EVAL_TOKENS {
        let values: Vec<f32> = (0..hidden)
            .map(|i| (((i + step * 17) * 41 % 211) as f32 - 105.0) / 400.0)
            .collect();
        x_buf.clone().fill_f32(&values);
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        dense.forward_rows(&mut rec, &x_buf, &out_buf, &ws, 1, AttnMode::Fused)?;
        rec.commit_and_wait()?;
        if step >= EVAL_TOKENS - 256 {
            dense_last256.extend_from_slice(out_buf.as_f32());
        }
    }

    for top_k in [512usize, 384, 256, 128, 64] {
        let mut s_arena = Arena::new(&ctx.device);
        let mut sparse = BlkQsa::open(&ctx, &pack, LAYER, EVAL_TOKENS)?;
        sparse.attach_indexer(
            &pack,
            &mut s_arena,
            EVAL_TOKENS,
            top_k,
            gpu::prefill::prefill_chunk(),
        )?;
        let s_ws = QsaWorkspace::new(&mut s_arena, 1)?;
        let sx = s_arena.alloc_f32(hidden)?;
        let sout = s_arena.alloc_f32(hidden)?;
        let mut sparse_last256 = Vec::new();
        let mut gpu_us_last256 = 0.0f64;
        for step in 0..EVAL_TOKENS {
            let values: Vec<f32> = (0..hidden)
                .map(|i| (((i + step * 17) * 41 % 211) as f32 - 105.0) / 400.0)
                .collect();
            sx.clone().fill_f32(&values);
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            sparse.forward_rows(&mut rec, &sx, &sout, &s_ws, 1, AttnMode::Fused)?;
            rec.commit_and_wait()?;
            if step >= EVAL_TOKENS - 256 {
                sparse_last256.extend_from_slice(sout.as_f32());
                gpu_us_last256 += rec.gpu_seconds().unwrap_or(0.0) * 1e6;
            }
        }
        let l2 = rel_l2(&sparse_last256, &dense_last256);
        println!(
            "2048 tokens (últimos 256 passos) top_k={top_k:3}: rel_l2 vs densa = {l2:.3e}, camada QSA = {:.1} us/tok",
            gpu_us_last256 / 256.0
        );
    }
    Ok(())
}
