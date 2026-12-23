//! IDXb — o indexer QSA ligado nos pesos reais do pack.
//!
//! Os testes irmãos (`idxb_indexer.rs`, `model/tests/idxa_indexer_parity.rs`)
//! provam cada kernel contra a captura do `qwen4_exp.py`. Aqui a cadeia inteira
//! roda com os pesos da camada 11 do pack: projeção quantizada, separação q/k,
//! preparação das consultas, pooling dos blocos, pontuação e top-k. A régua é o
//! oráculo CPU alimentado com a mesma projeção desquantizada na CPU.
//!
//! Rode com:
//! `cargo test --release -p gpu --test idxb_pack -- --nocapture`
#![cfg(target_os = "macos")]

use std::path::PathBuf;

use anyhow::Result;
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::k_index::{
    IndexDims, IndexerWeights, pool_blocks, prepare_queries, project_qk, score_blocks,
    topk_blocks_parallel,
};
use gpu::metal_engine::pipeline_cache;
use gpu::pack::GpuPack;
use model::dequant::dequant_affine_u32;
use model::qsa_indexer::{
    IndexerConfig, prepare_blocks, prepare_queries as prepare_queries_cpu, select_blocks,
};

/// Primeira camada QSA do pack.
const LAYER: usize = 11;
/// Tamanho do grupo da quantização do tronco.
const GROUP_SIZE: usize = 64;
/// Linhas do teste: um chunk de prefill (o `qmm` em lote exige o mínimo dele).
const ROWS: usize = 64;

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
fn indexer_runs_on_the_real_pack() -> Result<()> {
    let dir = pack_dir();
    if !dir.join("model.safetensors.index.json").exists() {
        eprintln!("pack ausente em {}: teste pulado", dir.display());
        return Ok(());
    }
    let cfg = IndexerConfig::default();
    let dims = IndexDims::default();
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &dir)?;
    let weights = IndexerWeights::open(&pack, LAYER, GROUP_SIZE)?;
    let hidden = weights.proj.input;
    let width = (dims.n_heads + 1) * dims.head_dim;
    let n_blocks = ROWS / dims.ratio;
    let top_k = cfg.block_topk().min(n_blocks);
    let pos_start = ROWS - 1;

    // Ativação determinística: o que a camada entregaria ao indexer.
    let x: Vec<f32> = (0..ROWS * hidden)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0)
        .collect();

    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let x_buf = arena.alloc_f32(x.len())?;
    let partials_buf = arena.alloc_f32(ROWS * width * 8)?;
    let qk_buf = arena.alloc_f32(ROWS * width)?;
    let q_buf = arena.alloc_f32(ROWS * dims.n_heads * dims.head_dim)?;
    let k_buf = arena.alloc_f32(ROWS * dims.head_dim)?;
    let prepared_buf = arena.alloc_f32(ROWS * dims.n_heads * dims.head_dim)?;
    let pooled_buf = arena.alloc_f32(n_blocks * dims.head_dim)?;
    let scores_buf = arena.alloc_f32(ROWS * n_blocks)?;
    let ids_buf = arena.alloc(ROWS * top_k, gpu::arena::ElementType::U32)?;
    let valid_buf = arena.alloc(ROWS * top_k, gpu::arena::ElementType::U32)?;
    {
        let mut view = x_buf.clone();
        view.fill_f32(&x);
    }

    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    project_qk(
        &mut rec,
        &weights,
        &dims,
        &x_buf,
        &partials_buf,
        &qk_buf,
        &q_buf,
        &k_buf,
        ROWS,
    )?;
    prepare_queries(
        &mut rec,
        &dims,
        &q_buf,
        &BufView::from_tensor(&weights.q_norm),
        &prepared_buf,
        ROWS,
        pos_start,
    )?;
    pool_blocks(
        &mut rec,
        &dims,
        &k_buf,
        &BufView::from_tensor(&weights.k_norm),
        &pooled_buf,
        n_blocks,
    )?;
    score_blocks(
        &mut rec,
        &dims,
        &prepared_buf,
        &pooled_buf,
        &scores_buf,
        ROWS,
        n_blocks,
        pos_start,
    )?;
    topk_blocks_parallel(
        &mut rec,
        &scores_buf,
        &ids_buf,
        &valid_buf,
        ROWS,
        n_blocks,
        top_k,
    )?;
    rec.commit_and_wait()?;

    // Régua: a mesma projeção, desquantizada e multiplicada na CPU.
    let cpu_weight = dequant_affine_u32(
        weights.proj.weight.bytes(),
        weights.proj.scales.bytes(),
        Some(weights.proj.biases.bytes()),
        weights.proj.out,
        weights.proj.input,
        weights.proj.bits,
        weights.proj.group_size,
        "BF16",
    )?;
    let mut qk_cpu = vec![0.0f32; ROWS * width];
    for row in 0..ROWS {
        for out in 0..width {
            let w = &cpu_weight[out * hidden..(out + 1) * hidden];
            let xr = &x[row * hidden..(row + 1) * hidden];
            qk_cpu[row * width + out] = w.iter().zip(xr).map(|(a, b)| a * b).sum();
        }
    }
    let qk_gpu = qk_buf.as_f32();
    let proj_l2 = rel_l2(qk_gpu, &qk_cpu);

    // A partir daqui, o oráculo CPU consome a projeção da GPU: o que se compara
    // é norma, RoPE, pooling, pontuação e seleção, não a quantização.
    let q_raw: Vec<f32> = q_buf.as_f32().to_vec();
    let k_raw: Vec<f32> = k_buf.as_f32().to_vec();
    let norm_f32 = |tensor: &gpu::pack::GpuTensor| -> Vec<f32> {
        tensor
            .bytes()
            .chunks_exact(2)
            .map(|pair| half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
            .collect()
    };
    let q_norm = norm_f32(&weights.q_norm);
    let k_norm = norm_f32(&weights.k_norm);

    let mut q_cpu = Vec::new();
    prepare_queries_cpu(&cfg, &q_raw, &q_norm, pos_start, ROWS, &mut q_cpu)?;
    let mut pooled_cpu = Vec::new();
    prepare_blocks(&cfg, &k_raw, &k_norm, &mut pooled_cpu)?;

    let prepared_gpu = prepared_buf.as_f32();
    let pooled_gpu = pooled_buf.as_f32();
    let q_l2 = rel_l2(prepared_gpu, &q_cpu);
    let pool_l2 = rel_l2(pooled_gpu, &pooled_cpu);

    let selection = select_blocks(&cfg, &q_cpu, &pooled_cpu, n_blocks, pos_start, ROWS)?;
    let ids = ids_buf.as_u32();
    let valid = valid_buf.as_u32();
    let mut mismatched = 0usize;
    for row in 0..ROWS {
        let got: Vec<u32> = ids[row * top_k..(row + 1) * top_k]
            .iter()
            .zip(&valid[row * top_k..(row + 1) * top_k])
            .filter(|(_, flag)| **flag != 0)
            .map(|(id, _)| *id)
            .collect();
        if got != selection.row_selected(row) {
            mismatched += 1;
        }
    }

    println!(
        "camada {LAYER}: projeção GPU×CPU {proj_l2:.3e}; q preparada {q_l2:.3e}; pooled {pool_l2:.3e}; linhas com seleção diferente: {mismatched}/{ROWS}"
    );

    assert!(proj_l2 < 1e-2, "projeção divergiu ({proj_l2:.3e})");
    assert!(q_l2 < 1e-5, "preparação da consulta divergiu ({q_l2:.3e})");
    assert!(pool_l2 < 1e-5, "pooling divergiu ({pool_l2:.3e})");
    assert_eq!(
        mismatched, 0,
        "seleção diferente do oráculo em {mismatched} linhas"
    );
    Ok(())
}
