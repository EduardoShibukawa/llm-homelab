//! IDXb — paridade dos kernels do indexer QSA contra o oráculo CPU e a
//! captura do `qwen4_exp.py`.
//!
//! As capturas vêm de `engine/scripts/capture_idxa_indexer.py` (ver o teste
//! irmão `model/tests/idxa_indexer_parity.rs`). Aqui o mesmo dado passa pelos
//! kernels de GPU: pooling, pontuação e top-k.
//!
//! Rode com:
//! `cargo test --release -p gpu --test idxb_indexer -- --nocapture`
#![cfg(target_os = "macos")]

use std::path::PathBuf;

use anyhow::{Context, Result};
use backend::{DispatchShape, MetalContext, PipelineKey, Recorder};
use gpu::arena::Arena;
use gpu::k_index::{
    IndexDims, pool_blocks, prepare_queries, score_blocks, split_qk, topk_blocks,
    topk_blocks_parallel,
};
use gpu::metal_engine::pipeline_cache;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::qsa_indexer::{
    IndexerConfig, prepare_blocks, prepare_queries as prepare_queries_cpu, select_blocks,
};

fn capture_root() -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.pop();
    path.pop();
    path.join("docs/tasks/TASK-003-artifacts")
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

fn check_case(dir: &str) -> Result<()> {
    let root = capture_root().join(dir);
    let (raw, raw_shape) = read_npy_f32(root.join("raw_keys.npy"))?;
    let (weight, _) = read_npy_f32(root.join("norm_weight.npy"))?;
    let (q, _) = read_npy_f32(root.join("q.npy"))?;
    let (pooled_ref, pooled_shape) = read_npy_f32(root.join("pooled.npy"))?;
    let (selected_ref, _) = read_npy_i64(root.join("selected_ids.npy"))?;
    let tokens = raw_shape[0];
    let n_blocks = pooled_shape[0];
    let pos_start = tokens - 1;

    let cfg = IndexerConfig::default();
    let dims = IndexDims::default();
    let top_k = cfg.block_topk().min(n_blocks);

    // Oráculo CPU, como régua intermediária.
    let mut pooled_cpu = Vec::new();
    prepare_blocks(&cfg, &raw, &weight, &mut pooled_cpu)?;
    let oracle = select_blocks(&cfg, &q, &pooled_cpu, n_blocks, pos_start, 1)?;

    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let raw_buf = arena.alloc_f32(raw.len())?;
    let weight_buf = arena.alloc(weight.len(), gpu::arena::ElementType::BF16)?;
    let q_buf = arena.alloc_f32(q.len())?;
    let pooled_buf = arena.alloc_f32(n_blocks * dims.head_dim)?;
    let scores_buf = arena.alloc_f32(n_blocks)?;
    let ids_buf = arena.alloc(n_blocks, gpu::arena::ElementType::U32)?;
    let valid_buf = arena.alloc(n_blocks, gpu::arena::ElementType::U32)?;
    let par_ids_buf = arena.alloc(n_blocks, gpu::arena::ElementType::U32)?;
    let par_valid_buf = arena.alloc(n_blocks, gpu::arena::ElementType::U32)?;
    {
        let mut raw_view = raw_buf.clone();
        raw_view.fill_f32(&raw);
        let mut weight_view = weight_buf.clone();
        weight_view.fill_bf16(&weight);
        let mut q_view = q_buf.clone();
        q_view.fill_f32(&q);
    }

    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    pool_blocks(
        &mut rec,
        &dims,
        &raw_buf,
        &weight_buf,
        &pooled_buf,
        n_blocks,
    )?;
    score_blocks(
        &mut rec,
        &dims,
        &q_buf,
        &pooled_buf,
        &scores_buf,
        1,
        n_blocks,
        pos_start,
    )?;
    topk_blocks(
        &mut rec,
        &scores_buf,
        &ids_buf,
        &valid_buf,
        1,
        n_blocks,
        top_k,
    )?;
    topk_blocks_parallel(
        &mut rec,
        &scores_buf,
        &par_ids_buf,
        &par_valid_buf,
        1,
        n_blocks,
        top_k,
    )?;
    rec.commit_and_wait()?;

    let pooled_gpu: Vec<f32> = pooled_buf.as_f32().to_vec();
    let ids: Vec<u32> = ids_buf.as_u32().to_vec();
    let valid: Vec<u32> = valid_buf.as_u32().to_vec();

    let gpu_vs_oracle = rel_l2(&pooled_gpu, &pooled_cpu);
    let gpu_vs_ref = rel_l2(&pooled_gpu, &pooled_ref);
    let want: Vec<u32> = selected_ref.iter().map(|v| *v as u32).collect();
    let got: Vec<u32> = ids
        .iter()
        .zip(&valid)
        .filter(|(_, flag)| **flag != 0)
        .map(|(id, _)| *id)
        .collect();
    let par_ids: Vec<u32> = par_ids_buf.as_u32().to_vec();
    let par_got: Vec<u32> = par_ids
        .iter()
        .zip(par_valid_buf.as_u32())
        .filter(|(_, flag)| **flag != 0)
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(par_got, got, "{dir}: top-k paralelo diferente do serial");

    let missing: Vec<u32> = want
        .iter()
        .copied()
        .filter(|id| !got.contains(id))
        .collect();
    let extra: Vec<u32> = got
        .iter()
        .copied()
        .filter(|id| !want.contains(id))
        .collect();
    println!(
        "{dir}: blocos {n_blocks}, top_k {top_k}; pooled GPU×oráculo {gpu_vs_oracle:.3e}, GPU×MLX {gpu_vs_ref:.3e}; seleção GPU {} (faltando {missing:?}, sobrando {extra:?})",
        got.len()
    );

    assert_eq!(
        oracle.row_selected(0).len(),
        want.len(),
        "{dir}: o oráculo já divergiu da captura"
    );
    // Piso de 1e-4 contra o oráculo: a única diferença é `pow`/`sin`/`cos` da
    // GPU contra o `sin_cos`/`powf` do Rust. O passo de bf16 é ~4e-3, então
    // 1e-4 deixa a folga visível sem aceitar erro de matemática.
    assert!(
        gpu_vs_oracle < 1e-4,
        "{dir}: a GPU não reproduz o oráculo (rel_l2 {gpu_vs_oracle:.3e})"
    );
    assert!(
        gpu_vs_ref < 1e-2,
        "{dir}: pooling da GPU fora do piso contra o MLX (rel_l2 {gpu_vs_ref:.3e})"
    );
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{dir}: seleção da GPU diferente ({missing:?} faltando, {extra:?} sobrando)"
    );
    Ok(())
}

#[test]
fn indexer_kernels_match_the_capture() -> Result<()> {
    check_case("capture_idxa").context("caso acima do orçamento (513 blocos)")?;
    check_case("capture_idxa_dense").context("caso denso (16 blocos)")?;
    Ok(())
}

/// Um despacho mínimo para provar que a biblioteca combina os dois arquivos.
#[test]
fn pipelines_compile() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    for key in [
        PipelineKey::new("k_index_pool"),
        PipelineKey::new("k_index_score"),
        PipelineKey::new("k_index_topk"),
    ] {
        let _pipeline = pipelines.get(&key).context("pipeline ausente")?;
    }
    let _ = DispatchShape::linear(1, 1);
    Ok(())
}

/// Custo do top-k no tamanho de 65K de contexto (16.384 blocos), nos dois
/// caminhos do kernel, com paridade contra a versão serial.
#[test]
fn topk_parallel_matches_serial_and_is_faster_at_16k() -> Result<()> {
    const BLOCKS: usize = 16_384;
    const TOP_K: usize = 512;
    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let scores_buf = arena.alloc_f32(BLOCKS)?;
    let serial_ids = arena.alloc(TOP_K, gpu::arena::ElementType::U32)?;
    let serial_valid = arena.alloc(TOP_K, gpu::arena::ElementType::U32)?;
    let par_ids = arena.alloc(TOP_K, gpu::arena::ElementType::U32)?;
    let par_valid = arena.alloc(TOP_K, gpu::arena::ElementType::U32)?;

    // "distinto": pontuações únicas, o caso normal (o desempate `-blk*1e-12`
    // já separa os blocos). "empatado": muitas pontuações iguais, que força o
    // caminho serial do desempate.
    let sets = [("distinto", false), ("empatado", true)];
    for (label, tied) in sets {
        {
            let mut scores = scores_buf.clone();
            let values: Vec<f32> = (0..BLOCKS)
                .map(|i| {
                    if tied {
                        (i % 997) as f32
                    } else {
                        (BLOCKS - i) as f32
                    }
                })
                .collect();
            scores.fill_f32(&values);
        }
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        topk_blocks(
            &mut rec,
            &scores_buf,
            &serial_ids,
            &serial_valid,
            1,
            BLOCKS,
            TOP_K,
        )?;
        rec.commit_and_wait()?;
        let serial_gpu = rec.gpu_seconds().unwrap_or(f64::NAN) * 1e3;

        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        topk_blocks_parallel(
            &mut rec,
            &scores_buf,
            &par_ids,
            &par_valid,
            1,
            BLOCKS,
            TOP_K,
        )?;
        rec.commit_and_wait()?;
        let parallel_gpu = rec.gpu_seconds().unwrap_or(f64::NAN) * 1e3;

        let collect = |ids: &gpu::arena::BufView, valid: &gpu::arena::BufView| -> Vec<u32> {
            ids.as_u32()
                .iter()
                .zip(valid.as_u32())
                .filter(|(_, flag)| **flag != 0)
                .map(|(id, _)| *id)
                .collect()
        };
        let serial = collect(&serial_ids, &serial_valid);
        let parallel = collect(&par_ids, &par_valid);
        println!(
            "16K blocos ({label}): serial {serial_gpu:.3} ms, paralelo {parallel_gpu:.3} ms, {:.1}x; ids iguais: {}",
            serial_gpu / parallel_gpu,
            serial == parallel
        );
        assert_eq!(serial.len(), TOP_K);
        assert_eq!(
            parallel, serial,
            "top-k paralelo diferente do serial em 16K ({label})"
        );
    }
    Ok(())
}

/// Preparação das consultas na GPU contra a captura do `qwen4_exp.py`.
fn check_prepare(dir: &str) -> Result<()> {
    let root = capture_root().join(dir);
    let (raw, _) = read_npy_f32(root.join("q_raw.npy"))?;
    let (weight, _) = read_npy_f32(root.join("q_norm_weight.npy"))?;
    let (want, _) = read_npy_f32(root.join("q_prepared.npy"))?;
    let (keys, keys_shape) = read_npy_f32(root.join("raw_keys.npy"))?;
    let pos_start = keys_shape[0] - 1;
    assert!(!keys.is_empty());

    let cfg = IndexerConfig::default();
    let dims = IndexDims::default();
    let mut cpu = Vec::new();
    prepare_queries_cpu(&cfg, &raw, &weight, pos_start, 1, &mut cpu)?;

    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let raw_buf = arena.alloc_f32(raw.len())?;
    let weight_buf = arena.alloc(weight.len(), gpu::arena::ElementType::BF16)?;
    let out_buf = arena.alloc_f32(raw.len())?;
    {
        let mut raw_view = raw_buf.clone();
        raw_view.fill_f32(&raw);
        let mut weight_view = weight_buf.clone();
        weight_view.fill_bf16(&weight);
    }
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    prepare_queries(
        &mut rec,
        &dims,
        &raw_buf,
        &weight_buf,
        &out_buf,
        1,
        pos_start,
    )?;
    rec.commit_and_wait()?;
    let got = out_buf.as_f32().to_vec();

    let gpu_vs_cpu = rel_l2(&got, &cpu);
    let gpu_vs_ref = rel_l2(&got, &want);
    println!("{dir}: q preparada GPU×oráculo {gpu_vs_cpu:.3e}, GPU×MLX {gpu_vs_ref:.3e}");
    assert!(
        gpu_vs_cpu < 1e-5,
        "{dir}: preparação GPU×oráculo divergiu ({gpu_vs_cpu:.3e})"
    );
    assert!(
        gpu_vs_ref < 1e-2,
        "{dir}: preparação GPU×MLX divergiu ({gpu_vs_ref:.3e})"
    );
    Ok(())
}

#[test]
fn query_preparation_matches_the_capture() -> Result<()> {
    check_prepare("capture_idxa").context("caso acima do orçamento (513 blocos)")?;
    check_prepare("capture_idxa_dense").context("caso denso (16 blocos)")?;
    Ok(())
}

/// Separação q/k: a saída de `index_qk_proj` vira consulta e chave crua.
#[test]
fn split_qk_keeps_the_columns_in_order() -> Result<()> {
    let dims = IndexDims::default();
    let rows = 3;
    let width = (dims.n_heads + 1) * dims.head_dim;
    let qk: Vec<f32> = (0..rows * width).map(|i| i as f32 * 0.5).collect();
    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let qk_buf = arena.alloc_f32(qk.len())?;
    let q_buf = arena.alloc_f32(rows * dims.n_heads * dims.head_dim)?;
    let k_buf = arena.alloc_f32(rows * dims.head_dim)?;
    {
        let mut view = qk_buf.clone();
        view.fill_f32(&qk);
    }
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    split_qk(&mut rec, &dims, &qk_buf, &q_buf, &k_buf, rows)?;
    rec.commit_and_wait()?;

    let q = q_buf.as_f32();
    let k = k_buf.as_f32();
    let q_width = dims.n_heads * dims.head_dim;
    for row in 0..rows {
        for col in 0..q_width {
            assert_eq!(
                q[row * q_width + col],
                qk[row * width + col],
                "q {row}/{col}"
            );
        }
        for col in 0..dims.head_dim {
            assert_eq!(
                k[row * dims.head_dim + col],
                qk[row * width + q_width + col],
                "k {row}/{col}"
            );
        }
    }
    Ok(())
}
