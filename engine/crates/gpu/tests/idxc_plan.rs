//! IDXc — validação do `DecodePlan` fundido/concorrente com o indexer QSA ligado.
//!
//! Teste unitário (roda no `cargo test --workspace`): valida o agendamento DAG,
//! `unknown_kernels == 0` e o patching de posição/grade para os 7 kernels
//! dependentes de posição por camada QSA.
//!
//! Gate completo (roda sob `lockf` com `--release --ignored`): abre `MetalEngine`
//! com `LLMH_QSA_INDEXER=1`, confirma que `DecodePlan` + fusões V11b estão ativos,
//! verifica paridade `PlanConcurrent` vs `LegacySerial` (unfused e fused) sem NaN,
//! e perfila os kernels em `pos0 = 8191`.

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineKey, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::k_attn;
use gpu::k_fused::FusionConfig;
use gpu::k_index::{self, INDEX_THREADS, IndexDims, TOPK_THREADS};
use gpu::metal_engine::plan::{PosPatchKind, schedule_concurrent};
use gpu::metal_engine::{EncodeMode, LONG_CONTEXT, MetalEngine, pipeline_cache};
use model::engine_api::LmEngine;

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
fn sparse_indexer_plan_patches_positions_and_grid_shapes() -> Result<()> {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: sem Metal ({error})");
            return Ok(());
        }
    };
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let dims = IndexDims::default();
    let top_k = 512usize;

    let qk = arena.alloc_f32((dims.n_heads + 1) * dims.head_dim)?;
    let q_raw = arena.alloc_f32(dims.n_heads * dims.head_dim)?;
    let q_prep = arena.alloc_f32(dims.n_heads * dims.head_dim)?;
    let raw_cache = arena.alloc_f32(LONG_CONTEXT * dims.head_dim)?;
    let pooled_cache = arena.alloc_f32((LONG_CONTEXT / dims.ratio) * dims.head_dim)?;
    let norm_w = arena.alloc_bf16(dims.head_dim)?;
    let scores = arena.alloc_f32(LONG_CONTEXT / dims.ratio)?;
    let ids = arena.alloc(top_k, ElementType::U32)?;
    let valid = arena.alloc(top_k, ElementType::U32)?;
    let q_post = arena.alloc_f32(k_attn::QSA_HEADS * k_attn::QSA_HEAD_DIM)?;
    let k_post = arena.alloc_f32(k_attn::QSA_KV_HEADS * k_attn::QSA_HEAD_DIM)?;
    let v_post = arena.alloc_f32(k_attn::QSA_KV_HEADS * k_attn::QSA_HEAD_DIM)?;
    let attended = arena.alloc_f32(k_attn::QSA_HEADS * k_attn::QSA_HEAD_DIM)?;
    let mut kv_cache = k_attn::KvCacheGpu::new(&ctx, k_attn::QSA_KV_HEADS, k_attn::QSA_HEAD_DIM, 64)?;

    let mut cap = Recorder::new_capture(&ctx, &pipelines);
    cap.begin_step()?;
    kv_cache.append(&mut cap, &k_post, &v_post, 1)?;
    k_index::split_qk_at(&mut cap, &dims, &qk, &q_raw, &raw_cache, 1, 0)?;
    k_index::prepare_queries(&mut cap, &dims, &q_raw, &norm_w, &q_prep, 1, 0)?;
    k_index::pool_blocks_at(&mut cap, &dims, &raw_cache, &norm_w, &pooled_cache, 0, 0)?;
    // `score` e `topk_parallel` capturados no estado inicial (n_blocks = 0).
    cap.dispatch(
        &k_index::score_key(),
        &[
            (q_prep.buffer(), q_prep.offset()),
            (pooled_cache.buffer(), pooled_cache.offset()),
            (scores.buffer(), scores.offset()),
        ],
        &[
            1u32,
            dims.n_heads as u32,
            dims.head_dim as u32,
            0u32,
            dims.ratio as u32,
            0u32,
        ],
        3,
        DispatchShape::linear(1, INDEX_THREADS),
    )?;
    cap.dispatch(
        &k_index::topk_parallel_key(),
        &[
            (scores.buffer(), scores.offset()),
            (ids.buffer(), ids.offset()),
            (valid.buffer(), valid.offset()),
        ],
        &[1u32, 0u32, top_k as u32],
        3,
        DispatchShape::linear(1, TOPK_THREADS),
    )?;
    let keys = kv_cache.keys().clone();
    let values = kv_cache.values().clone();
    k_attn::sdpa_sparse(
        &mut cap,
        &k_attn::SparseArgs {
            q: &q_post,
            keys: &keys,
            values: &values,
            out: &attended,
            block_ids: &ids,
            block_valid: &valid,
            heads: k_attn::QSA_HEADS,
            kv_heads: k_attn::QSA_KV_HEADS,
            kv_len: 1,
            rows: 1,
            top_k,
            ratio: dims.ratio,
        },
    )?;

    let mut plan = schedule_concurrent(cap.take_captured());
    assert_eq!(plan.unknown_kernels, 0, "todos os kernels do indexer devem ter máscara RW");
    assert_eq!(plan.pos_patches.len(), 7, "esperados 7 patches por camada QSA com indexer");

    // Verificar patching em pos0 = 0 (sem bloco completo), pos0 = 3 (fecha bloco 0),
    // pos0 = 7 (fecha bloco 1) e pos0 = 8191 (fecha bloco 2047, 64 grupos de score de 32 blocos).
    for (pos0, exp_pool_n, exp_pool_off, exp_blocks, exp_score_groups) in [
        (0usize, 0u32, 0u32, 0u32, 1usize),
        (2, 0, 0, 0, 1),
        (3, 1, 0, 1, 1),
        (6, 0, 0, 1, 1),
        (7, 1, 1, 2, 1),
        (515, 1, 128, 129, 5),
        (8191, 1, 2047, 2048, 64),
        (32767, 1, 8191, 8192, 256),
    ] {
        plan.patch_position(pos0);
        for patch in &plan.pos_patches {
            let d = &plan.dispatches[patch.dispatch_idx];
            match patch.kind {
                PosPatchKind::Pos0 => assert_eq!(d.params[patch.param_idx], pos0 as u32),
                PosPatchKind::Pos0Plus1 => assert_eq!(d.params[patch.param_idx], (pos0 + 1) as u32),
                PosPatchKind::IndexPool => {
                    assert_eq!(d.params[0], exp_pool_n, "pool n_blocks em pos0={pos0}");
                    assert_eq!(d.params[6], exp_pool_off, "pool block_offset em pos0={pos0}");
                }
                PosPatchKind::IndexScore => {
                    assert_eq!(d.params[3], exp_blocks, "score n_blocks em pos0={pos0}");
                    assert_eq!(d.params[5], pos0 as u32, "score pos_start em pos0={pos0}");
                    assert_eq!(
                        d.shape.threadgroups.width, exp_score_groups,
                        "score grid groups em pos0={pos0}"
                    );
                }
                PosPatchKind::IndexTopk { .. } => {
                    assert_eq!(d.params[1], exp_blocks, "topk n_blocks em pos0={pos0}");
                    assert_eq!(d.params[2], top_k as u32, "topk stride fixo");
                }
            }
        }
    }
    let _ = PipelineKey::new(k_attn::KERNEL_ATTN_SPARSE);
    Ok(())
}

#[test]
#[ignore = "requires aligned pack and Metal GPU; run under lockf --release --ignored"]
fn decode_plan_with_indexer_matches_legacy_serial() -> Result<()> {
    let dir = pack_dir();
    ensure!(
        dir.join("model.safetensors.index.json").exists(),
        "pack ausente em {}",
        dir.display()
    );
    // SAFETY: binário de teste isolado, roda com --test-threads=1.
    unsafe {
        std::env::set_var("LLMH_QSA_INDEXER", "1");
    }
    let mut engine = MetalEngine::open(&dir).context("open MetalEngine with indexer")?;
    assert_eq!(engine.max_context(), LONG_CONTEXT);
    assert_eq!(engine.encode_mode(), EncodeMode::PlanConcurrent);
    let summary = engine
        .plan_summary()
        .context("DecodePlan deve estar ativo com indexer ligado")?;
    let fstats = engine
        .fusion_stats()
        .cloned()
        .context("FusionStats ausente")?;
    println!(
        "IDXc DecodePlan summary: dispatches_1pass={} waves={} barriers={} qsa_layers={} fusions={:?}",
        summary.dispatches_1pass,
        summary.waves_1pass,
        summary.barriers_1pass,
        summary.qsa_layers,
        fstats
    );
    assert_eq!(summary.qsa_layers, 10);
    assert!(fstats.hc_read > 0 && fstats.gdn_pre > 0 && fstats.moe_router > 0);

    // 32 tokens de prefill (8 blocos completos) + 8 passos de decode (total 40 tokens, 10 blocos).
    let prompt: Vec<u32> = (0..32).map(|i| 100 + (i * 37) % 1000).collect();
    let decode_ids: Vec<u32> = (0..8).map(|i| 500 + i * 19).collect();

    // 1. Referência: LegacySerial
    engine.set_encode_mode(EncodeMode::LegacySerial);
    let mut serial_logits = engine.prefill(&prompt)?;
    for &id in &decode_ids {
        serial_logits = engine.decode(id)?;
    }
    assert!(
        serial_logits.iter().all(|v| v.is_finite()),
        "LegacySerial produziu NaN/Inf"
    );

    // 2. PlanConcurrent sem fusões (deve ser bit-idêntico ao LegacySerial!)
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.set_encode_mode(EncodeMode::PlanConcurrent);
    let mut unfused_logits = engine.prefill(&prompt)?;
    for &id in &decode_ids {
        unfused_logits = engine.decode(id)?;
    }
    assert!(
        unfused_logits.iter().all(|v| v.is_finite()),
        "PlanConcurrent (unfused) produziu NaN/Inf"
    );
    let unfused_l2 = rel_l2(&unfused_logits, &serial_logits);
    let unfused_exact = unfused_logits
        .iter()
        .zip(&serial_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "PlanConcurrent(unfused) vs LegacySerial (40 tokens): rel_l2={unfused_l2:.3e} bit_diffs={unfused_exact}"
    );
    assert_eq!(
        unfused_exact, 0,
        "PlanConcurrent sem fusões deve ser bit-idêntico ao LegacySerial (rel_l2={unfused_l2:.3e})"
    );

    // 3. PlanConcurrent com todas as fusões V11b ligadas
    engine.set_fusion_config(FusionConfig::all_enabled())?;
    engine.set_encode_mode(EncodeMode::PlanConcurrent);
    let mut fused_logits = engine.prefill(&prompt)?;
    for &id in &decode_ids {
        fused_logits = engine.decode(id)?;
    }
    assert!(
        fused_logits.iter().all(|v| v.is_finite()),
        "PlanConcurrent (fused) produziu NaN/Inf"
    );
    let fused_l2 = rel_l2(&fused_logits, &serial_logits);
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };
    println!(
        "PlanConcurrent(fused) vs LegacySerial (40 tokens): rel_l2={fused_l2:.3e} top1_fused={} top1_serial={}",
        argmax(&fused_logits),
        argmax(&serial_logits)
    );
    assert!(
        fused_l2 < 2e-2,
        "PlanConcurrent fundido divergiu do LegacySerial (rel_l2={fused_l2:.3e})"
    );
    assert_eq!(argmax(&fused_logits), argmax(&serial_logits));

    Ok(())
}

#[test]
#[ignore = "requires aligned pack and Metal GPU; run under lockf --release --ignored"]
fn profile_sparse_kernels_at_8k() -> Result<()> {
    let dir = pack_dir();
    ensure!(
        dir.join("model.safetensors.index.json").exists(),
        "pack ausente em {}",
        dir.display()
    );
    unsafe {
        std::env::set_var("LLMH_QSA_INDEXER", "1");
    }
    let mut engine = MetalEngine::open(&dir).context("open MetalEngine with indexer")?;

    // Seed valid KV/indexer buffers with 16 tokens so all values are finite before profiling.
    let seed: Vec<u32> = (0..16).map(|i| 100 + (i * 37) % 1000).collect();
    let _ = engine.prefill(&seed)?;

    for pos0 in [1023usize, 4095, 8191] {
        let prof = engine.profile_decode_kernels(pos0)?;
        let total_us: f64 = prof.iter().map(|(_, _, us)| *us).sum();
        println!("\n=== Profile DecodePlan (LLMH_QSA_INDEXER=1) at pos0={pos0} (total={:.2} ms) ===", total_us / 1e3);
        for (name, count, us) in prof.iter().take(20) {
            println!("  {name:32} count={count:3}  total={us:9.1} us ({:5.1}%)  per_call={:7.1} us", 100.0 * us / total_us, us / (*count as f64));
        }
        // Print any indexer/sparse kernel not in top 20
        for (name, count, us) in prof.iter().skip(20) {
            if name.contains("index") || name.contains("sparse") {
                println!("  {name:32} count={count:3}  total={us:9.1} us ({:5.1}%)  per_call={:7.1} us", 100.0 * us / total_us, us / (*count as f64));
            }
        }
    }
    Ok(())
}
