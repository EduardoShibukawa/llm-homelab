//! V17 — perfil fino do prefill em lote (TTFT 1K).
//!
//! Mede o tempo de GPU de cada sub-etapa de uma camada (HC, GDN, QSA, MoE)
//! em largura `LLMH_V17_ROWS` (padrão = `PREFILL_CHUNK`). Cada operação roda
//! em um command buffer isolado, 3 vezes, e reporta o melhor tempo de GPU.
//! Só diagnóstico: as asserções de corretude continuam em `v12_prefill`.
#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;
use gpu::blk_gdn::GdnStateGpu;
use gpu::blk_hc::{HcOutputs, hc_write as gpu_hc_write};
use gpu::k_attn::KvCacheGpu;
use gpu::k_elem;
use gpu::k_gather::{GatherMat, router_normalize, router_softmax, router_topk};
use gpu::k_qmv::Qmat;
use gpu::metal_engine::pipeline_cache;
use gpu::pack::GpuPack;
use gpu::prefill::{
    GdnWeights, HcWeights, MoeWeights, PREFILL_CHUNK, PrefillWorkspace, QsaWeights,
    gather_qmm_rhs_dual_silu_mul, gather_qmm_rhs_tiled, gdn_layer, hc_read as gpu_hc_read,
    moe_layer, qmm_project, qsa_layer, slice_f32,
};
use harness_io::npy::read_npy_i64;
use loader::Pack;
use model::decoder::DECODER_FLAT_HIDDEN;
use model::qsa::{HEAD_DIM, NUM_KV_HEADS};

const HIDDEN: usize = 2048;
const EXPERTS: usize = 256;
const TOP_K: usize = 8;
const INTER: usize = 512;

fn env_path(var: &str, default: &str) -> Result<PathBuf> {
    if let Some(path) = std::env::var_os(var) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(default))
}

fn time_op(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    label: &str,
    mut f: impl FnMut(&mut Recorder<'_>) -> Result<()>,
) -> Result<f64> {
    let mut best_gpu = f64::INFINITY;
    let mut best_wall = f64::INFINITY;
    for _ in 0..4 {
        let t0 = Instant::now();
        let mut rec = Recorder::new(ctx, pipelines);
        rec.begin_step()?;
        f(&mut rec)?;
        rec.commit_and_wait()?;
        best_wall = best_wall.min(t0.elapsed().as_secs_f64() * 1e3);
        if let Some(g) = rec.gpu_seconds() {
            best_gpu = best_gpu.min(g * 1e3);
        }
    }
    println!("STAGE {label:34}: gpu={best_gpu:7.3} ms  wall={best_wall:7.3} ms");
    Ok(best_gpu)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v17_profile_stages() -> Result<()> {
    let rows: usize = std::env::var("LLMH_V17_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(PREFILL_CHUNK);
    ensure!(
        rows >= 128 && rows <= PREFILL_CHUNK,
        "rows fora de [128, chunk]"
    );
    let pack_dir = env_path("LLMH_PACK", ".cache/llm-homelab/pack-aligned")?;
    let dumps = env_path("LLMH_DUMPS", ".cache/llm-homelab/dumps/v2")?;
    let (p3, _) = read_npy_i64(&dumps.join("P3/ids.npy"))?;
    let ids: Vec<u32> = (0..rows).map(|i| p3[i % p3.len()] as u32).collect();

    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let mut scratch = Arena::new(&ctx.device);
    let mut ws = PrefillWorkspace::new(&mut arena, rows)?;
    let hyper = slice_f32(&ws.hyper, 0, rows * DECODER_FLAT_HIDDEN)?;
    // Entrada determinística pequena (evita NaN/Inf nos kernels).
    {
        let mut h = hyper.clone();
        let vals: Vec<f32> = (0..rows * DECODER_FLAT_HIDDEN)
            .map(|i| (((i * 2654435761) % 1000) as f32 / 1000.0 - 0.5) * 0.2)
            .collect();
        h.fill_f32(&vals);
    }
    let block_out = slice_f32(&ws.block_out, 0, rows * HIDDEN)?;
    let hc_out = HcOutputs {
        mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * HIDDEN)?,
        inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
    };
    println!("V17 profile rows={rows}");

    // ---------------- HC
    let hc_w = HcWeights::open(&gpu_pack, 0, true)?;
    let t_hc_read = time_op(&ctx, &pipelines, "hc_read", |rec| {
        gpu_hc_read(rec, &hc_w, &hyper, &ws.hc_workspace, &hc_out, rows)
    })?;
    let t_hc_write = time_op(&ctx, &pipelines, "hc_write", |rec| {
        gpu_hc_write(
            rec,
            &hyper,
            &block_out,
            &hc_out.inject,
            &hyper,
            DECODER_FLAT_HIDDEN,
            HIDDEN,
            4,
        )
    })?;

    // ---------------- PLE
    let t0 = Instant::now();
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    let _ = gpu::prefill::ple_layer(
        &mut rec,
        &mut scratch,
        &cpu_pack,
        &gpu_pack,
        1,
        &hyper,
        &ids,
        &mut ws.ple_workspace,
    )?;
    rec.commit_and_wait()?;
    let ple_gpu = rec.gpu_seconds().unwrap_or(0.0) * 1e3;
    println!(
        "STAGE {:34}: gpu={ple_gpu:7.3} ms  wall={:7.3} ms",
        "ple_layer",
        t0.elapsed().as_secs_f64() * 1e3
    );
    scratch.reset();

    // ---------------- GDN
    let gdn_w = GdnWeights::open(&gpu_pack, 0)?;
    let gdn_st = GdnStateGpu::new(&mut arena)?;
    let t_gdn = time_op(&ctx, &pipelines, "gdn_layer", |rec| {
        gdn_layer(
            rec,
            &gdn_w,
            &hc_out.mixed,
            &block_out,
            &gdn_st,
            &ws.gdn_workspace,
            &ws.qmm_partials,
            rows,
        )
    })?;
    let gprefix = "language_model.model.layers.0.linear_attn";
    for (name, out_view) in [
        ("in_proj_qkv", &ws.gdn_workspace.qkv),
        ("in_proj_z", &ws.gdn_workspace.z),
        ("in_proj_b", &ws.gdn_workspace.b),
        ("in_proj_a", &ws.gdn_workspace.a),
    ] {
        let m = Qmat::open(&gpu_pack, &format!("{gprefix}.{name}"), 64)?;
        let y = slice_f32(out_view, 0, rows * m.out)?;
        time_op(
            &ctx,
            &pipelines,
            &format!("  gdn.{name} [{}x{}] q{}", m.out, m.input, m.bits),
            |rec| qmm_project(rec, &m, &hc_out.mixed, &ws.qmm_partials, &y, rows),
        )?;
    }
    {
        let m = Qmat::open(&gpu_pack, &format!("{gprefix}.out_proj"), 64)?;
        let x = slice_f32(&ws.gdn_workspace.gated, 0, rows * m.input)?;
        time_op(
            &ctx,
            &pipelines,
            &format!("  gdn.out_proj [{}x{}] q{}", m.out, m.input, m.bits),
            |rec| qmm_project(rec, &m, &x, &ws.qmm_partials, &block_out, rows),
        )?;
    }

    // ---------------- QSA
    let qsa_w = QsaWeights::open(&gpu_pack, 3)?;
    let mut kv = KvCacheGpu::new(&ctx, NUM_KV_HEADS, HEAD_DIM, rows)?;
    let t_qsa = time_op(&ctx, &pipelines, "qsa_layer", |rec| {
        kv.clear();
        qsa_layer(
            rec,
            &qsa_w,
            &mut kv,
            &hc_out.mixed,
            &block_out,
            &ws.qsa_workspace,
            &ws.qmm_partials,
            rows,
        )
    })?;

    // ---------------- MoE
    let moe_w = MoeWeights::open(&gpu_pack, 0)?;
    let t_moe = time_op(&ctx, &pipelines, "moe_layer", |rec| {
        moe_layer(
            rec,
            &moe_w,
            &hc_out.mixed,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            rows,
        )
    })?;
    let mp = "language_model.model.layers.0.mlp";
    let mw = &ws.moe_workspace;
    let pairs = rows * TOP_K;
    let router = Qmat::open(&gpu_pack, &format!("{mp}.gate"), 64)?;
    let logits = slice_f32(&mw.router_logits, 0, rows * EXPERTS)?;
    let probs = slice_f32(&mw.router_probs, 0, rows * EXPERTS)?;
    time_op(&ctx, &pipelines, "  moe.router qmm", |rec| {
        qmm_project(rec, &router, &hc_out.mixed, &ws.qmm_partials, &logits, rows)
    })?;
    let idx_desc = slice_f32(&mw.idx_desc, 0, pairs)?;
    let idx_asc = slice_f32(&mw.idx_asc, 0, pairs)?;
    let w_desc = slice_f32(&mw.w_desc, 0, pairs)?;
    let w_asc = slice_f32(&mw.w_asc, 0, pairs)?;
    time_op(&ctx, &pipelines, "  moe.softmax+topk+normalize", |rec| {
        router_softmax(rec, &logits, &probs, EXPERTS)?;
        router_topk(rec, &probs, &idx_desc, &idx_asc, EXPERTS, TOP_K)?;
        router_normalize(
            rec, &probs, &idx_asc, &idx_desc, &w_asc, &w_desc, EXPERTS, TOP_K,
        )
    })?;
    let gate = GatherMat::open(&gpu_pack, &format!("{mp}.switch_mlp.gate_proj"), 64)?;
    let up = GatherMat::open(&gpu_pack, &format!("{mp}.switch_mlp.up_proj"), 64)?;
    let down = GatherMat::open(&gpu_pack, &format!("{mp}.switch_mlp.down_proj"), 64)?;
    let token_indices = slice_f32(&mw.token_indices, 0, pairs)?;
    let pair_indices = slice_f32(&mw.pair_indices, 0, pairs)?;
    let offsets = slice_f32(&mw.offsets, 0, EXPERTS)?;
    let counts = slice_f32(&mw.counts, 0, EXPERTS)?;
    let hidden = slice_f32(&mw.hidden, 0, pairs * INTER)?;
    let expert_out = slice_f32(&mw.expert_out, 0, pairs * HIDDEN)?;
    time_op(
        &ctx,
        &pipelines,
        &format!("  moe.experts gate+up dual q{}", gate.bits),
        |rec| {
            gather_qmm_rhs_dual_silu_mul(
                rec,
                &gate,
                &up,
                &hc_out.mixed,
                &token_indices,
                &offsets,
                &counts,
                &hidden,
            )
        },
    )?;
    time_op(
        &ctx,
        &pipelines,
        &format!("  moe.experts down q{}", down.bits),
        |rec| {
            gather_qmm_rhs_tiled(
                rec,
                &down,
                &hidden,
                &pair_indices,
                &offsets,
                &counts,
                &expert_out,
            )
        },
    )?;
    let sg = Qmat::open(&gpu_pack, &format!("{mp}.shared_expert.gate_proj"), 64)?;
    let su = Qmat::open(&gpu_pack, &format!("{mp}.shared_expert.up_proj"), 64)?;
    let sd = Qmat::open(&gpu_pack, &format!("{mp}.shared_expert.down_proj"), 64)?;
    let sw = Qmat::open(&gpu_pack, &format!("{mp}.shared_expert_gate"), 64)?;
    let s_gate = slice_f32(&mw.shared_gate, 0, rows * sg.out)?;
    let s_up = slice_f32(&mw.shared_up, 0, rows * su.out)?;
    let s_hidden = slice_f32(&mw.shared_hidden, 0, rows * sg.out)?;
    let s_out = slice_f32(&mw.shared_out, 0, rows * HIDDEN)?;
    let s_switch = slice_f32(&mw.switch, 0, rows)?;
    let s_gain = slice_f32(&mw.gain, 0, rows)?;
    time_op(
        &ctx,
        &pipelines,
        &format!("  moe.shared [{}x{}] q{} total", sg.out, sg.input, sg.bits),
        |rec| {
            qmm_project(rec, &sg, &hc_out.mixed, &ws.qmm_partials, &s_gate, rows)?;
            qmm_project(rec, &su, &hc_out.mixed, &ws.qmm_partials, &s_up, rows)?;
            k_elem::silu(rec, &s_gate, &s_gate)?;
            k_elem::mul_rp(rec, &s_gate, &s_up, &s_hidden)?;
            qmm_project(rec, &sd, &s_hidden, &ws.qmm_partials, &s_out, rows)?;
            qmm_project(rec, &sw, &hc_out.mixed, &ws.qmm_partials, &s_switch, rows)?;
            k_elem::sigmoid(rec, &s_switch, &s_gain)
        },
    )?;

    let n_chunks = 1024.0 / rows as f64;
    let total = n_chunks
        * (80.0 * (t_hc_read + t_hc_write) + ple_gpu + 30.0 * t_gdn + 10.0 * t_qsa + 40.0 * t_moe);
    println!(
        "SUMMARY V17 1K estimate (rows={rows}, chunks={n_chunks}): HC={:.1}ms PLE={:.1}ms GDN={:.1}ms QSA={:.1}ms MoE={:.1}ms TOTAL_GPU={:.1}ms",
        n_chunks * 80.0 * (t_hc_read + t_hc_write),
        n_chunks * ple_gpu,
        n_chunks * 30.0 * t_gdn,
        n_chunks * 10.0 * t_qsa,
        n_chunks * 40.0 * t_moe,
        total
    );
    Ok(())
}

/// V18 — contabilidade de arena do workspace de prefill.
///
/// Não toca no pack: só aloca.  Serve para ver quanto o `PrefillWorkspace`
/// pede em cada capacidade e quanto o scratch de 2-pass do QSA custava antes
/// da variante `new_prefill`.
#[test]
#[ignore = "requires Metal GPU (does not need the pack)"]
fn v18_workspace_bytes() -> Result<()> {
    const MIB: f64 = 1048576.0;
    let ctx = MetalContext::new()?;
    for cap in [128usize, 256, 512, 1024] {
        let mut arena = Arena::new(&ctx.device);
        let ws = PrefillWorkspace::new(&mut arena, cap)?;
        println!(
            "WS   cap={cap:<5} usado={:8.2} MiB reservado={:8.2} MiB pools={} qsa_capacity={}",
            arena.bytes_used() as f64 / MIB,
            arena.bytes_reserved() as f64 / MIB,
            arena.pool_count(),
            ws.qsa_workspace.capacity(),
        );
    }
    // Detalhe por subsistema em cap = 1024.
    const CAP: usize = PREFILL_CHUNK;
    let mut a = Arena::new(&ctx.device);
    let _ = PrefillWorkspace::new(&mut a, CAP)?;
    println!(
        "TOTAL cap={CAP}: usado={:.2} MiB",
        a.bytes_used() as f64 / MIB
    );
    for label in ["hc", "hc_out", "qsa"] {
        let mut ar = Arena::new(&ctx.device);
        match label {
            "hc" => drop(gpu::blk_hc::HcWorkspace::new(&mut ar, CAP, HIDDEN, 4, 256)?),
            "hc_out" => drop(HcOutputs::new(&mut ar, CAP, HIDDEN, 4)?),
            _ => drop(gpu::blk_qsa::QsaWorkspace::new_prefill(&mut ar, CAP)?),
        }
        println!(
            "  {label:<7} usado={:8.2} MiB",
            ar.bytes_used() as f64 / MIB
        );
    }
    let mut arena = Arena::new(&ctx.device);
    let qsa_antigo = gpu::blk_qsa::QsaWorkspace::new(&mut arena, PREFILL_CHUNK)?;
    println!(
        "QSA full (2-pass cheio) cap={PREFILL_CHUNK}: high_water={:8.2} MiB",
        arena.high_water_bytes() as f64 / MIB
    );
    drop(qsa_antigo);
    let mut arena = Arena::new(&ctx.device);
    let qsa_prefill = gpu::blk_qsa::QsaWorkspace::new_prefill(&mut arena, PREFILL_CHUNK)?;
    println!(
        "QSA new_prefill       cap={PREFILL_CHUNK}: high_water={:8.2} MiB",
        arena.high_water_bytes() as f64 / MIB
    );
    drop(qsa_prefill);
    Ok(())
}
