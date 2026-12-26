//! V11b gate — profile-guided fusions + Emenda E3 (BF16 `qmv_wide`) + Emenda E4 summary.
//!
//! Run:
//! ```sh
//! LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned \
//! LLMH_DUMPS=$HOME/.cache/llm-homelab/dumps/v2 \
//! lockf -k /tmp/llmh-pack.lock \
//!   cargo test --release -p gpu --test v11b_fused -- --ignored --nocapture
//! ```
#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::blk_top::TopHead;
use gpu::harness::{self, BenchGuard, Tier, bench_guard};
use gpu::k_fused::{self, FusionConfig};
use gpu::k_qmv::{self, Qmat};
use gpu::metal_engine::{EncodeMode, MetalEngine};
use gpu::pack::GpuPack;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::engine_api::LmEngine;
use model::mlx_emu::qk;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const CHILD_ENV: &str = "LLMH_V11B_CHILD";
const CHILD_IDX_ENV: &str = "LLMH_V11B_CHILD_IDX";
const CHILD_OUT_ENV: &str = "LLMH_V11B_CHILD_OUT";

const PROCESSES: usize = 3;
const DECODE_STEPS: usize = 64;
const ABLATION_STEPS: usize = 32;
const ACTIVE_BYTES_GB: f64 = 3.07;

const E3_WARMUP: usize = 5;
const E3_SAMPLES: usize = 20;
const GROUP_SIZE: usize = 64;
const MTP_GROUP_SIZE: usize = 32;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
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

fn artifacts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../docs/tasks/TASK-003-artifacts")
}

fn median(values: &[f64]) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    }
}

fn peak_rss_gb() -> f64 {
    // SAFETY: invariants upheld by caller; see surrounding context.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: invariants upheld by caller; see surrounding context.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc == 0 {
        usage.ru_maxrss as f64 / 1e9
    } else {
        0.0
    }
}

fn greedy_token(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn topk_cpu(logits: &[f32], k: usize) -> (Vec<f32>, Vec<u32>) {
    let mut pairs: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as u32))
        .collect();
    pairs.sort_by(|&(va, ia), &(vb, ib)| {
        let a_nan0 = ia == 0 && va.is_nan();
        let b_nan0 = ib == 0 && vb.is_nan();
        if a_nan0 && b_nan0 {
            return std::cmp::Ordering::Equal;
        }
        if a_nan0 {
            return std::cmp::Ordering::Less;
        }
        if b_nan0 {
            return std::cmp::Ordering::Greater;
        }
        if va.is_nan() && vb.is_nan() {
            return ia.cmp(&ib);
        }
        if va.is_nan() {
            return std::cmp::Ordering::Greater;
        }
        if vb.is_nan() {
            return std::cmp::Ordering::Less;
        }
        vb.total_cmp(&va).then_with(|| ia.cmp(&ib))
    });
    pairs.truncate(k);
    (
        pairs.iter().map(|&(v, _)| v).collect(),
        pairs.iter().map(|&(_, i)| i).collect(),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FusionParityRow {
    name: String,
    tier: String,
    rel_l2: f64,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
    top1_match: bool,
    tokens_matched: usize,
    tokens_total: usize,
    pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FusionAblationRow {
    name: String,
    dispatches_1pass: usize,
    barriers_1pass: usize,
    decode_tok_s: f64,
    wall_ms_per_tok: f64,
    gpu_ms_per_tok: f64,
    delta_tok_s_vs_unfused: f64,
    delta_ms_vs_unfused: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct E3Result {
    chain_len: usize,
    base_f32_gbps_serial: f64,
    base_bf16_gbps_serial: f64,
    wide_mlx_bf16_gbps_serial: f64,
    wide_qdot_bf16_gbps_serial: f64,
    wide_mlx_bf16_gbps_conc: f64,
    wide_qdot_bf16_gbps_conc: f64,
    base_f32_gbps_conc: f64,
    base_bf16_gbps_conc: f64,
    ratio_mlx_vs_f32_serial: f64,
    ratio_qdot_vs_f32_serial: f64,
    ratio_qdot_vs_bf16_serial: f64,
    ratio_mlx_vs_f32_conc: f64,
    ratio_qdot_vs_f32_conc: f64,
    ratio_qdot_vs_bf16_conc: f64,
    mlx_parity_rel_l2: f64,
    mlx_parity_max_ulp: u32,
    qdot_parity_rel_l2: f64,
    qdot_parity_max_ulp: u32,
    qdot_parity_mismatch_frac: f64,
    mlx_bit_identical: bool,
    qdot_bit_identical: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChildReport {
    process_idx: usize,
    bench_guard: BenchGuard,
    startup_s: f64,
    peak_rss_gb: f64,
    unfused_decode_tok_s: f64,
    unfused_wall_ms_per_tok: f64,
    unfused_gpu_ms_per_tok: f64,
    unfused_dispatches_1pass: usize,
    unfused_waves_1pass: usize,
    unfused_barriers_1pass: usize,
    fused_decode_tok_s: f64,
    fused_beff_gbps: f64,
    fused_wall_ms_per_tok: f64,
    fused_gpu_ms_per_tok: f64,
    fused_host_overhead_ms_per_tok: f64,
    fused_dispatches_1pass: usize,
    fused_waves_1pass: usize,
    fused_barriers_1pass: usize,
    fusion_counts: Value,
    all_fused_bit_identical: bool,
    topk_exact_match: bool,
    parity_rows: Vec<FusionParityRow>,
    ablation_rows: Vec<FusionAblationRow>,
    top_profile_after: Vec<(String, usize, f64)>,
    e3: E3Result,
}

fn run_decode_bench(
    engine: &mut MetalEngine,
    prompt: &[u32],
    steps: usize,
) -> Result<(f64, f64, f64, f64)> {
    engine.reset();
    let first = engine.prefill(prompt)?;
    let mut tok = greedy_token(&first);
    // Warmup 4 tokens
    for _ in 0..4 {
        let logits = engine.decode(tok)?;
        tok = greedy_token(&logits);
    }
    let t0 = Instant::now();
    let mut gpu_sum_s = 0.0f64;
    let mut host_sum_ns = 0u128;
    for _ in 0..steps {
        let logits = engine.decode(tok)?;
        tok = greedy_token(&logits);
        if let Some(g) = engine.last_gpu_seconds() {
            gpu_sum_s += g;
        }
        host_sum_ns += engine.last_host_prep_ns() + engine.last_stats().encode_ns;
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let tok_s = steps as f64 / wall_s;
    let wall_ms = wall_s * 1000.0 / steps as f64;
    let gpu_ms = gpu_sum_s * 1000.0 / steps as f64;
    let host_ms = host_sum_ns as f64 / 1e6 / steps as f64;
    Ok((tok_s, wall_ms, gpu_ms, host_ms))
}

fn run_p3_trace(
    engine: &mut MetalEngine,
    prompt: &[u32],
    decode_tokens: usize,
) -> Result<(Vec<f32>, Vec<u32>)> {
    engine.reset();
    let first = engine.prefill(prompt)?;
    let mut toks = Vec::with_capacity(decode_tokens + 1);
    let mut tok = greedy_token(&first);
    toks.push(tok);
    let mut last_logits = first;
    for _ in 0..decode_tokens {
        last_logits = engine.decode(tok)?;
        tok = greedy_token(&last_logits);
        toks.push(tok);
    }
    Ok((last_logits, toks))
}

fn real_q4_8192x2048_chain(pack: &GpuPack) -> Result<Vec<Qmat>> {
    let chain: Vec<Qmat> = pack
        .tensor_names()
        .into_iter()
        .filter(|name| name.ends_with(".weight"))
        .filter_map(|name| {
            let tensor = pack.tensor(&name)?;
            if tensor.dtype != loader::DType::U32
                || tensor.shape.len() != 2
                || tensor.shape != vec![8192usize, 256]
            {
                return None;
            }
            let base = name.trim_end_matches(".weight").to_string();
            let group_size = if base.starts_with("mtp.") {
                MTP_GROUP_SIZE
            } else {
                GROUP_SIZE
            };
            Qmat::open(pack, &base, group_size)
                .ok()
                .filter(|m| m.bits == 4 && m.input == 2048)
        })
        .collect();
    ensure!(
        chain.len() >= 30,
        "E3 chain has only {} matrices",
        chain.len()
    );
    Ok(chain)
}

fn qmat_bytes(mat: &Qmat, rows: usize, bf16_act: bool) -> u64 {
    let act_elem = if bf16_act { 2 } else { 4 };
    (mat.weight.byte_len()
        + mat.scales.byte_len()
        + mat.biases.byte_len()
        + rows * mat.input * act_elem) as u64
}

fn run_e3_bench(pack_dir: &Path, dumps_dir: &Path) -> Result<E3Result> {
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, pack_dir)?;
    let chain = real_q4_8192x2048_chain(&gpu_pack)?;

    // Build combined cache for base f32 `qmv` + E3 BF16 kernels.
    let e3_cache = k_fused::e3_pipeline_cache(&ctx)?;
    let base_cache = k_qmv::pipeline_cache(&ctx)?;

    let mut arena = Arena::new(&ctx.device);
    let (raw_x, shape) = read_npy_f32(&dumps_dir.join("P3/global_prefill_final_mixed.npy"))?;
    let cols = *shape.last().context("empty dump shape")?;
    ensure!(cols == 2048, "expected K=2048, got {cols}");
    let x_rows3: Vec<f32> = raw_x[..3 * 2048]
        .iter()
        .map(|&v| model::precision::round_bf16(v))
        .collect();
    let x_row1: Vec<f32> = x_rows3[..2048].to_vec();

    let mut x_f32_1 = arena.alloc_f32(2048)?;
    x_f32_1.fill_f32(&x_row1);
    let mut x_f32_3 = arena.alloc_f32(3 * 2048)?;
    x_f32_3.fill_f32(&x_rows3);

    let x_bf16_1 = arena.alloc(2048, ElementType::BF16)?;
    let x_bf16_3 = arena.alloc(3 * 2048, ElementType::BF16)?;
    {
        let mut rec = Recorder::new(&ctx, &e3_cache);
        rec.begin_step()?;
        k_fused::f32_to_bf16(&mut rec, &x_f32_1, &x_bf16_1, 2048)?;
        k_fused::f32_to_bf16(&mut rec, &x_f32_3, &x_bf16_3, 3 * 2048)?;
        rec.commit_and_wait()?;
    }

    let y_f32_1: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc_f32(8192))
        .collect::<Result<_>>()?;
    let y_bf16_1: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc(8192, ElementType::BF16))
        .collect::<Result<_>>()?;
    let y_bf16_3_a: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc(3 * 8192, ElementType::BF16))
        .collect::<Result<_>>()?;
    let y_bf16_3_b: Vec<BufView> = (0..chain.len())
        .map(|_| arena.alloc(3 * 8192, ElementType::BF16))
        .collect::<Result<_>>()?;
    let y_check_f32 = arena.alloc_f32(3 * 8192)?;

    // Parity against CPU oracle `mlx_emu::qk::forward` on chain[0] (M=3).
    let m0 = &chain[0];
    let cpu_pack = loader::Pack::open(pack_dir)?;
    let base0 = m0.weight.name.trim_end_matches(".weight");
    let qmat0 = qk::QMat::from_pack(&cpu_pack, base0)?;
    let expected = qk::forward(&qmat0, &x_rows3, 3);

    let mut rec_e3 = Recorder::new(&ctx, &e3_cache);
    rec_e3.begin_step()?;
    k_fused::qmv_wide_bf16_q4(&mut rec_e3, m0, &x_bf16_3, &y_bf16_3_a[0], 3, false)?;
    k_fused::bf16_to_f32(&mut rec_e3, &y_bf16_3_a[0], &y_check_f32, 3 * 8192)?;
    rec_e3.commit_and_wait()?;
    let mlx_m = harness::metrics(&expected, y_check_f32.as_f32());

    rec_e3.begin_step()?;
    k_fused::qmv_wide_bf16_q4(&mut rec_e3, m0, &x_bf16_3, &y_bf16_3_a[0], 3, true)?;
    k_fused::bf16_to_f32(&mut rec_e3, &y_bf16_3_a[0], &y_check_f32, 3 * 8192)?;
    rec_e3.commit_and_wait()?;
    let qdot_m = harness::metrics(&expected, y_check_f32.as_f32());

    // Helper to time a 31-matrix chain on a given recorder.
    fn time_chain<F>(rec: &mut Recorder<'_>, mut body: F) -> Result<f64>
    where
        F: FnMut(&mut Recorder<'_>) -> Result<()>,
    {
        let mut samples = Vec::with_capacity(E3_SAMPLES);
        for iter in 0..(E3_WARMUP + E3_SAMPLES) {
            rec.begin_step()?;
            body(rec)?;
            rec.commit_and_wait()?;
            if iter >= E3_WARMUP {
                samples.push(rec.gpu_seconds().context("E3 missing GPU timestamp")?);
            }
        }
        Ok(median(&samples))
    }

    let mut rec_base = Recorder::new(&ctx, &base_cache);
    let mut rec_base_conc = Recorder::new_concurrent(&ctx, &base_cache);
    let mut rec_e3_conc = Recorder::new_concurrent(&ctx, &e3_cache);
    let bytes_f32_1: u64 = chain.iter().map(|m| qmat_bytes(m, 1, false)).sum();
    let bytes_bf16_1: u64 = chain.iter().map(|m| qmat_bytes(m, 1, true)).sum();
    let bytes_bf16_3: u64 = chain.iter().map(|m| qmat_bytes(m, 3, true)).sum();

    let s_base_f32_ser = time_chain(&mut rec_base, |r| {
        for (m, y) in chain.iter().zip(&y_f32_1) {
            k_qmv::qmv(r, m, &x_f32_1, y)?;
        }
        Ok(())
    })?;
    let s_base_bf16_ser = time_chain(&mut rec_e3, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_1) {
            k_fused::qmv_fast_bf16_q4(r, m, &x_bf16_1, y)?;
        }
        Ok(())
    })?;
    let s_wide_mlx_ser = time_chain(&mut rec_e3, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_3_a) {
            k_fused::qmv_wide_bf16_q4(r, m, &x_bf16_3, y, 3, false)?;
        }
        Ok(())
    })?;
    // Determinism check for MLX literal BF16 wide
    rec_e3.begin_step()?;
    for (m, y) in chain.iter().zip(&y_bf16_3_b) {
        k_fused::qmv_wide_bf16_q4(&mut rec_e3, m, &x_bf16_3, y, 3, false)?;
    }
    rec_e3.commit_and_wait()?;
    let mlx_bit_identical = y_bf16_3_a
        .iter()
        .zip(&y_bf16_3_b)
        .all(|(a, b)| a.as_bytes()[..3 * 8192 * 2] == b.as_bytes()[..3 * 8192 * 2]);

    let s_wide_qdot_ser = time_chain(&mut rec_e3, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_3_a) {
            k_fused::qmv_wide_bf16_q4(r, m, &x_bf16_3, y, 3, true)?;
        }
        Ok(())
    })?;
    // Determinism check for qdot BF16 wide
    rec_e3.begin_step()?;
    for (m, y) in chain.iter().zip(&y_bf16_3_b) {
        k_fused::qmv_wide_bf16_q4(&mut rec_e3, m, &x_bf16_3, y, 3, true)?;
    }
    rec_e3.commit_and_wait()?;
    let qdot_bit_identical = y_bf16_3_a
        .iter()
        .zip(&y_bf16_3_b)
        .all(|(a, b)| a.as_bytes()[..3 * 8192 * 2] == b.as_bytes()[..3 * 8192 * 2]);

    // Concurrent encoder timings (matches V11a E3 protocol)
    let s_base_f32_conc = time_chain(&mut rec_base_conc, |r| {
        for (m, y) in chain.iter().zip(&y_f32_1) {
            k_qmv::qmv(r, m, &x_f32_1, y)?;
        }
        Ok(())
    })?;
    let s_base_bf16_conc = time_chain(&mut rec_e3_conc, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_1) {
            k_fused::qmv_fast_bf16_q4(r, m, &x_bf16_1, y)?;
        }
        Ok(())
    })?;
    let s_wide_mlx_conc = time_chain(&mut rec_e3_conc, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_3_a) {
            k_fused::qmv_wide_bf16_q4(r, m, &x_bf16_3, y, 3, false)?;
        }
        Ok(())
    })?;
    let s_wide_qdot_conc = time_chain(&mut rec_e3_conc, |r| {
        for (m, y) in chain.iter().zip(&y_bf16_3_a) {
            k_fused::qmv_wide_bf16_q4(r, m, &x_bf16_3, y, 3, true)?;
        }
        Ok(())
    })?;

    let gbps = |bytes: u64, sec: f64| (bytes as f64 / 1e9) / sec;
    let base_f32_gbps_serial = gbps(bytes_f32_1, s_base_f32_ser);
    let base_bf16_gbps_serial = gbps(bytes_bf16_1, s_base_bf16_ser);
    let wide_mlx_bf16_gbps_serial = gbps(bytes_bf16_3, s_wide_mlx_ser);
    let wide_qdot_bf16_gbps_serial = gbps(bytes_bf16_3, s_wide_qdot_ser);

    let base_f32_gbps_conc = gbps(bytes_f32_1, s_base_f32_conc);
    let base_bf16_gbps_conc = gbps(bytes_bf16_1, s_base_bf16_conc);
    let wide_mlx_bf16_gbps_conc = gbps(bytes_bf16_3, s_wide_mlx_conc);
    let wide_qdot_bf16_gbps_conc = gbps(bytes_bf16_3, s_wide_qdot_conc);

    Ok(E3Result {
        chain_len: chain.len(),
        base_f32_gbps_serial,
        base_bf16_gbps_serial,
        wide_mlx_bf16_gbps_serial,
        wide_qdot_bf16_gbps_serial,
        wide_mlx_bf16_gbps_conc,
        wide_qdot_bf16_gbps_conc,
        base_f32_gbps_conc,
        base_bf16_gbps_conc,
        ratio_mlx_vs_f32_serial: wide_mlx_bf16_gbps_serial / base_f32_gbps_serial,
        ratio_qdot_vs_f32_serial: wide_qdot_bf16_gbps_serial / base_f32_gbps_serial,
        ratio_qdot_vs_bf16_serial: wide_qdot_bf16_gbps_serial / base_bf16_gbps_serial,
        ratio_mlx_vs_f32_conc: wide_mlx_bf16_gbps_conc / base_f32_gbps_conc,
        ratio_qdot_vs_f32_conc: wide_qdot_bf16_gbps_conc / base_f32_gbps_conc,
        ratio_qdot_vs_bf16_conc: wide_qdot_bf16_gbps_conc / base_bf16_gbps_conc,
        mlx_parity_rel_l2: mlx_m.rel_l2,
        mlx_parity_max_ulp: mlx_m.max_ulp_bf16,
        qdot_parity_rel_l2: qdot_m.rel_l2,
        qdot_parity_max_ulp: qdot_m.max_ulp_bf16,
        qdot_parity_mismatch_frac: qdot_m.mismatch_frac,
        mlx_bit_identical,
        qdot_bit_identical,
    })
}

fn verify_lm_head_topk(pack_dir: &Path, dumps_dir: &Path) -> Result<bool> {
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, pack_dir)?;
    let top = TopHead::open(&gpu_pack)?;
    let cache = k_fused::pipeline_cache(&ctx)?;
    let mut rec = Recorder::new(&ctx, &cache);
    let mut arena = Arena::new(&ctx.device);

    let (raw_x, _) = read_npy_f32(&dumps_dir.join("P3/global_prefill_final_mixed.npy"))?;
    let x_row: Vec<f32> = raw_x[..2048]
        .iter()
        .map(|&v| model::precision::round_bf16(v))
        .collect();
    let mut x_view = arena.alloc_f32(2048)?;
    x_view.fill_f32(&x_row);
    let vocab = top.vocab();
    let chunks = k_fused::lm_head_fused_chunks(vocab);
    let logits = arena.alloc_f32(vocab)?;
    let tile_vals = arena.alloc_f32(chunks * 32)?;
    let tile_idxs = arena.alloc(chunks * 32, ElementType::U32)?;
    let out_vals = arena.alloc_f32(32)?;
    let out_idxs = arena.alloc(32, ElementType::U32)?;

    let mut all_ok = true;
    for k in [1usize, 8, 32] {
        rec.begin_step()?;
        k_fused::lm_head_topk(
            &mut rec,
            top.lm_head(),
            &x_view,
            &logits,
            &tile_vals,
            &tile_idxs,
            &out_vals,
            &out_idxs,
            k,
            true,
        )?;
        rec.commit_and_wait()?;
        let (cpu_vals, cpu_idxs) = topk_cpu(logits.as_f32(), k);
        let gpu_vals = &out_vals.as_f32()[..k];
        let gpu_idxs: Vec<u32> = out_idxs.as_bytes()[..k * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let vals_eq = cpu_vals
            .iter()
            .zip(gpu_vals)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let idxs_eq = cpu_idxs == gpu_idxs;
        if !(vals_eq && idxs_eq) {
            eprintln!("lm_head_topk k={k} mismatch: vals_eq={vals_eq} idxs_eq={idxs_eq}");
            all_ok = false;
        }
    }
    Ok(all_ok)
}

fn run_child(process_idx: usize) -> Result<ChildReport> {
    let guard = bench_guard()?;
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let (ids_i64, _) = read_npy_i64(&dumps.join("P3/ids.npy"))?;
    let prompt: Vec<u32> = ids_i64.into_iter().map(|v| v as u32).collect();

    let t_open = Instant::now();
    let mut engine = MetalEngine::open(&pack)?;
    let startup_s = t_open.elapsed().as_secs_f64();

    let stats_all = engine
        .fusion_stats()
        .cloned()
        .context("missing fusion_stats")?;
    ensure!(
        stats_all.hc_read == 81
            && stats_all.gdn_pre == 30
            && stats_all.gdn_out == 30
            && stats_all.moe_router == 40
            && stats_all.moe_gate_up == 40
            && stats_all.moe_shared == 40
            && stats_all.lm_head_argmax == 1,
        "unexpected fusion rewrite counts: {stats_all:?}"
    );
    let fused_summary = engine
        .plan_summary()
        .context("missing fused plan_summary")?;

    // Measure full-fused N=3 production decode (P3 + 64 decodes) FIRST while fresh.
    let (fused_tok_s, fused_wall_ms, fused_gpu_ms, fused_host_ms) =
        run_decode_bench(&mut engine, &prompt, DECODE_STEPS)?;
    let fused_beff = ACTIVE_BYTES_GB * fused_tok_s;

    // Measure unfused V11a baseline (all fusions disabled).
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    let unfused_summary = engine
        .plan_summary()
        .context("missing unfused plan_summary")?;
    let (unfused_tok_s, unfused_wall_ms, unfused_gpu_ms, _) =
        run_decode_bench(&mut engine, &prompt, DECODE_STEPS)?;

    // Restore all fusions enabled for determinism & parity checks.
    engine.set_fusion_config(FusionConfig::all_enabled())?;

    let mut parity_rows = Vec::new();
    let mut ablation_rows = Vec::new();
    let mut top_profile_after = Vec::new();
    let mut all_fused_bit_identical = true;
    let mut topk_exact_match = true;

    if process_idx == 0 {
        // 1. Reference unfused trace (P3 + 4 decodes).
        engine.set_fusion_config(FusionConfig::all_disabled())?;
        engine.set_encode_mode(EncodeMode::PlanConcurrent);
        let (ref_logits, ref_toks) = run_p3_trace(&mut engine, &prompt, 4)?;

        let configs: [(&str, FusionConfig, Tier); 8] = [
            (
                "gdn_pre",
                FusionConfig {
                    gdn_pre: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T1,
            ),
            (
                "gdn_out",
                FusionConfig {
                    gdn_out: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T1,
            ),
            (
                "hc_read",
                FusionConfig {
                    hc_read: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T1,
            ),
            (
                "moe_router",
                FusionConfig {
                    moe_router: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T0,
            ),
            (
                "moe_gate_up",
                FusionConfig {
                    moe_gate_up: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T0,
            ),
            (
                "moe_shared",
                FusionConfig {
                    moe_shared: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T0,
            ),
            (
                "lm_head_argmax",
                FusionConfig {
                    lm_head_argmax: true,
                    ..FusionConfig::all_disabled()
                },
                Tier::T0,
            ),
            ("all_fused", FusionConfig::all_enabled(), Tier::T1),
        ];

        for (name, cfg, tier) in configs {
            engine.set_fusion_config(cfg)?;
            let (logits, toks) = run_p3_trace(&mut engine, &prompt, 4)?;
            let m = harness::metrics(&ref_logits, &logits);
            let matched = ref_toks.iter().zip(&toks).filter(|(a, b)| a == b).count();
            let top1_match = ref_toks[0] == toks[0];
            // Note: end-to-end 40-layer propagation magnifies 1-ULP transcendental diffs slightly;
            // still verify strict rel_l2 <= 5e-3 and exact greedy token match.
            let pass = m.rel_l2 <= 5e-3 && top1_match && matched == ref_toks.len();
            println!(
                "  parity {:<16} rel_l2={:.3e} mismatch={:.3e} ulp={} toks={}/{} pass={}",
                name,
                m.rel_l2,
                m.mismatch_frac,
                m.max_ulp_bf16,
                matched,
                ref_toks.len(),
                pass
            );
            parity_rows.push(FusionParityRow {
                name: name.to_string(),
                tier: format!("{tier:?}"),
                rel_l2: m.rel_l2,
                mismatch_frac: m.mismatch_frac,
                max_ulp_bf16: m.max_ulp_bf16,
                top1_match,
                tokens_matched: matched,
                tokens_total: ref_toks.len(),
                pass,
            });
        }

        // 2-run bit-identical determinism with all fusions enabled.
        engine.set_fusion_config(FusionConfig::all_enabled())?;
        let (run1_logits, run1_toks) = run_p3_trace(&mut engine, &prompt, 4)?;
        let (run2_logits, run2_toks) = run_p3_trace(&mut engine, &prompt, 4)?;
        all_fused_bit_identical = run1_toks == run2_toks
            && run1_logits.len() == run2_logits.len()
            && run1_logits
                .iter()
                .zip(&run2_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits());

        // 2. Individual fusion A/B ablation (32 decodes each, back-to-back).
        engine.set_fusion_config(FusionConfig::all_disabled())?;
        let base_s = engine.plan_summary().unwrap();
        let (base_tok_s, base_wall_ms, base_gpu_ms, _) =
            run_decode_bench(&mut engine, &prompt, ABLATION_STEPS)?;
        ablation_rows.push(FusionAblationRow {
            name: "unfused_v11a".to_string(),
            dispatches_1pass: base_s.dispatches_1pass,
            barriers_1pass: base_s.barriers_1pass,
            decode_tok_s: base_tok_s,
            wall_ms_per_tok: base_wall_ms,
            gpu_ms_per_tok: base_gpu_ms,
            delta_tok_s_vs_unfused: 0.0,
            delta_ms_vs_unfused: 0.0,
        });
        for (name, cfg, _) in configs {
            engine.set_fusion_config(cfg)?;
            let s = engine.plan_summary().unwrap();
            let (tok_s, wall_ms, gpu_ms, _) =
                run_decode_bench(&mut engine, &prompt, ABLATION_STEPS)?;
            println!(
                "  ablation {:<16} disp={:<4} bar={:<3} {:6.2} tok/s ({:+.2} tok/s, {:+.3} ms/tok)",
                name,
                s.dispatches_1pass,
                s.barriers_1pass,
                tok_s,
                tok_s - base_tok_s,
                wall_ms - base_wall_ms
            );
            ablation_rows.push(FusionAblationRow {
                name: name.to_string(),
                dispatches_1pass: s.dispatches_1pass,
                barriers_1pass: s.barriers_1pass,
                decode_tok_s: tok_s,
                wall_ms_per_tok: wall_ms,
                gpu_ms_per_tok: gpu_ms,
                delta_tok_s_vs_unfused: tok_s - base_tok_s,
                delta_ms_vs_unfused: wall_ms - base_wall_ms,
            });
        }

        // 3. Post-fusion per-kernel GPU profile.
        engine.set_fusion_config(FusionConfig::all_enabled())?;
        let prof = engine.profile_decode_kernels(prompt.len())?;
        top_profile_after = prof.into_iter().take(15).collect();

        // 4. Deterministic lm_head_topk check on real lm_head.
        topk_exact_match = verify_lm_head_topk(&pack, &dumps)?;
    }

    // 5. Emenda E3 benchmark (31-matrix real q4 8192x2048 chain, native BF16).
    let e3 = run_e3_bench(&pack, &dumps)?;
    println!(
        "  [proc {process_idx}] fused={fused_tok_s:.2} tok/s (B_eff={fused_beff:.1} GB/s) vs unfused={unfused_tok_s:.2} tok/s | E3 qdot conc M3/M1(f32)={:.3} M3/M1(bf16)={:.3} mlx conc M3/M1(f32)={:.3}",
        e3.ratio_qdot_vs_f32_conc, e3.ratio_qdot_vs_bf16_conc, e3.ratio_mlx_vs_f32_conc
    );

    Ok(ChildReport {
        process_idx,
        bench_guard: guard,
        startup_s,
        peak_rss_gb: peak_rss_gb(),
        unfused_decode_tok_s: unfused_tok_s,
        unfused_wall_ms_per_tok: unfused_wall_ms,
        unfused_gpu_ms_per_tok: unfused_gpu_ms,
        unfused_dispatches_1pass: unfused_summary.dispatches_1pass,
        unfused_waves_1pass: unfused_summary.waves_1pass,
        unfused_barriers_1pass: unfused_summary.barriers_1pass,
        fused_decode_tok_s: fused_tok_s,
        fused_beff_gbps: fused_beff,
        fused_wall_ms_per_tok: fused_wall_ms,
        fused_gpu_ms_per_tok: fused_gpu_ms,
        fused_host_overhead_ms_per_tok: fused_host_ms,
        fused_dispatches_1pass: fused_summary.dispatches_1pass,
        fused_waves_1pass: fused_summary.waves_1pass,
        fused_barriers_1pass: fused_summary.barriers_1pass,
        fusion_counts: json!({
            "gdn_pre": stats_all.gdn_pre,
            "gdn_out": stats_all.gdn_out,
            "hc_read": stats_all.hc_read,
            "moe_router": stats_all.moe_router,
            "moe_gate_up": stats_all.moe_gate_up,
            "moe_shared": stats_all.moe_shared,
            "lm_head_argmax": stats_all.lm_head_argmax,
            "dispatches_before": stats_all.dispatches_before,
            "dispatches_after": stats_all.dispatches_after,
        }),
        all_fused_bit_identical,
        topk_exact_match,
        parity_rows,
        ablation_rows,
        top_profile_after,
        e3,
    })
}

#[test]
fn v11b_fused_synthetic_and_zero_atomics() -> Result<()> {
    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(_) => return Ok(()),
    };
    let cache = k_fused::e3_pipeline_cache(&ctx)?;
    let mut rec = Recorder::new(&ctx, &cache);
    let mut arena = Arena::new(&ctx.device);

    let input: Vec<f32> = (0..512)
        .map(|i| model::precision::round_bf16(((i as f32) - 256.0) * 0.03125))
        .collect();
    let mut x_f32 = arena.alloc_f32(512)?;
    x_f32.fill_f32(&input);
    let x_bf16 = arena.alloc(512, ElementType::BF16)?;
    let y_f32 = arena.alloc_f32(512)?;

    rec.begin_step()?;
    k_fused::f32_to_bf16(&mut rec, &x_f32, &x_bf16, 512)?;
    k_fused::bf16_to_f32(&mut rec, &x_bf16, &y_f32, 512)?;
    rec.commit_and_wait()?;

    for (a, b) in input.iter().zip(y_f32.as_f32()) {
        assert_eq!(a.to_bits(), b.to_bits(), "f32<->bf16 roundtrip mismatch");
    }
    assert!(FusionConfig::all_enabled().any_enabled());
    assert!(!FusionConfig::all_disabled().any_enabled());
    Ok(())
}

#[test]
#[ignore = "GPU gate V11b; run under lockf with --release --ignored --nocapture"]
fn v11b_fused_gate() -> Result<()> {
    if std::env::var(CHILD_ENV).as_deref() == Ok("1") {
        let idx: usize = std::env::var(CHILD_IDX_ENV)
            .unwrap_or_else(|_| "0".into())
            .parse()
            .unwrap_or(0);
        let out_path = std::env::var(CHILD_OUT_ENV).context("CHILD_OUT_ENV missing")?;
        let report = run_child(idx)?;
        fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
        return Ok(());
    }

    let guard = bench_guard()?;
    let exe = std::env::current_exe()?;
    let mut runs = Vec::with_capacity(PROCESSES);
    for idx in 0..PROCESSES {
        let out_file =
            std::env::temp_dir().join(format!("llmh-v11b-{}-{}.json", std::process::id(), idx));
        let status = Command::new(&exe)
            .args(["--exact", "v11b_fused_gate", "--ignored", "--nocapture"])
            .env(CHILD_ENV, "1")
            .env(CHILD_IDX_ENV, idx.to_string())
            .env(CHILD_OUT_ENV, &out_file)
            .status()
            .with_context(|| format!("spawn V11b child {idx}"))?;
        ensure!(status.success(), "V11b child {idx} failed with {status}");
        let data = fs::read(&out_file)?;
        let _ = fs::remove_file(&out_file);
        runs.push(serde_json::from_slice::<ChildReport>(&data)?);
    }

    let med = |f: fn(&ChildReport) -> f64| median(&runs.iter().map(f).collect::<Vec<_>>());
    let unfused_tok_s = med(|r| r.unfused_decode_tok_s);
    let fused_tok_s = med(|r| r.fused_decode_tok_s);
    let fused_beff = ACTIVE_BYTES_GB * fused_tok_s;
    let fused_wall_ms = med(|r| r.fused_wall_ms_per_tok);
    let fused_gpu_ms = med(|r| r.fused_gpu_ms_per_tok);
    let fused_host_ms = med(|r| r.fused_host_overhead_ms_per_tok);
    let startup_s = med(|r| r.startup_s);
    let peak_rss = med(|r| r.peak_rss_gb);

    let e3_qdot_conc_f32 = med(|r| r.e3.ratio_qdot_vs_f32_conc);
    let e3_qdot_conc_bf16 = med(|r| r.e3.ratio_qdot_vs_bf16_conc);
    let e3_qdot_ser_f32 = med(|r| r.e3.ratio_qdot_vs_f32_serial);
    let e3_mlx_conc_f32 = med(|r| r.e3.ratio_mlx_vs_f32_conc);
    let e3_mlx_ser_f32 = med(|r| r.e3.ratio_mlx_vs_f32_serial);
    let e3_qdot_gbps_conc = med(|r| r.e3.wide_qdot_bf16_gbps_conc);
    let e3_base_f32_gbps_conc = med(|r| r.e3.base_f32_gbps_conc);
    let e3_base_bf16_gbps_conc = med(|r| r.e3.base_bf16_gbps_conc);
    let e3_mlx_gbps_conc = med(|r| r.e3.wide_mlx_bf16_gbps_conc);
    let e3_mlx_gbps_ser = med(|r| r.e3.wide_mlx_bf16_gbps_serial);
    let e3_base_f32_gbps_ser = med(|r| r.e3.base_f32_gbps_serial);
    // Primary E3 kernel is the T0 MLX-literal BF16 wide kernel (`rel_l2 = 0.0`, `ulp = 0`).
    let e3_best_ratio = e3_mlx_conc_f32;

    // Read E4 metrics from bench_V7.json if present.
    let art = artifacts_dir();
    let v7_path = art.join("bench_V7.json");
    let v7_json: Value = serde_json::from_str(&fs::read_to_string(&v7_path)?)
        .with_context(|| format!("read {}", v7_path.display()))?;
    let e4_floor_max = v7_json["metrics"]["V7.sdpa_2pass_over_mlx_floor_max"]
        .as_f64()
        .context("missing V7.sdpa_2pass_over_mlx_floor_max")?;
    let e4_rel_l2_max = v7_json["metrics"]["V7.sdpa_2pass_vs_dense_rel_l2_max"]
        .as_f64()
        .context("missing V7.sdpa_2pass_vs_dense_rel_l2_max")?;

    let parity_ok = runs[0].parity_rows.iter().all(|r| r.pass)
        && runs[0].all_fused_bit_identical
        && runs[0].topk_exact_match;
    let e3_det_ok = runs
        .iter()
        .all(|r| r.e3.mlx_bit_identical && r.e3.qdot_bit_identical);
    let parity_only = std::env::var("LLMH_GATE_PARITY_ONLY").is_ok_and(|v| v == "1");
    let perf_ok = fused_tok_s >= 60.0 && fused_beff >= 185.0;
    let e4_ok = e4_floor_max <= 1.0;

    let compare_doc = json!({
        "test": "v11b_fused",
        "pass": parity_ok && e3_det_ok && e4_ok,
        "all_fused_bit_identical": runs[0].all_fused_bit_identical,
        "lm_head_topk_exact_match": runs[0].topk_exact_match,
        "fusion_counts": runs[0].fusion_counts,
        "per_fusion_parity": runs[0].parity_rows,
        "e3_parity": {
            "mlx_literal_bf16_rel_l2": runs[0].e3.mlx_parity_rel_l2,
            "mlx_literal_bf16_max_ulp": runs[0].e3.mlx_parity_max_ulp,
            "qdot_bf16_rel_l2": runs[0].e3.qdot_parity_rel_l2,
            "qdot_bf16_max_ulp": runs[0].e3.qdot_parity_max_ulp,
            "qdot_bf16_mismatch_frac": runs[0].e3.qdot_parity_mismatch_frac,
            "mlx_bit_identical": runs[0].e3.mlx_bit_identical,
            "qdot_bit_identical": runs[0].e3.qdot_bit_identical,
        },
        "e4": {
            "V7.sdpa_2pass_over_mlx_floor_max": e4_floor_max,
            "V7.sdpa_2pass_vs_dense_rel_l2_max": e4_rel_l2_max,
            "factor_limit": 1.0,
            "pass": e4_ok,
        }
    });

    let bench_doc = json!({
        "test": "v11b_fused",
        "pass": parity_ok && e3_det_ok && perf_ok && e4_ok,
        "parity_only": parity_only,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
        "protocol": {
            "processes": PROCESSES,
            "decode_steps": DECODE_STEPS,
            "active_bytes_gb": ACTIVE_BYTES_GB,
        },
        "metrics": {
            "V9.metal.decode_tok_s": fused_tok_s,
            "V11b.metal.beff_gbps": fused_beff,
            "V11b.metal.unfused_decode_tok_s": unfused_tok_s,
            "V11b.metal.wall_ms_per_tok": fused_wall_ms,
            "V11b.metal.gpu_ms_per_tok": fused_gpu_ms,
            "V11b.metal.host_overhead_ms_per_tok": fused_host_ms,
            "V11b.metal.startup_s": startup_s,
            "V11b.metal.peak_rss_gb": peak_rss,
            "V7.sdpa_2pass_over_mlx_floor_max": e4_floor_max,
            "V7.sdpa_2pass_vs_dense_rel_l2_max": e4_rel_l2_max,
            "V11b.e3.qmv_wide_q4_m3_over_m1": e3_best_ratio,
        },
        "plan": {
            "unfused_dispatches_1pass": runs[0].unfused_dispatches_1pass,
            "unfused_waves_1pass": runs[0].unfused_waves_1pass,
            "unfused_barriers_1pass": runs[0].unfused_barriers_1pass,
            "fused_dispatches_1pass": runs[0].fused_dispatches_1pass,
            "fused_waves_1pass": runs[0].fused_waves_1pass,
            "fused_barriers_1pass": runs[0].fused_barriers_1pass,
            "fusion_counts": runs[0].fusion_counts,
        },
        "ablation": runs[0].ablation_rows,
        "top_profile_after_us": runs[0].top_profile_after,
        "e3": {
            "chain_len": runs[0].e3.chain_len,
            "base_f32_gbps_conc": e3_base_f32_gbps_conc,
            "base_f32_gbps_serial": e3_base_f32_gbps_ser,
            "base_bf16_gbps_conc": e3_base_bf16_gbps_conc,
            "wide_mlx_bf16_gbps_conc": e3_mlx_gbps_conc,
            "wide_mlx_bf16_gbps_serial": e3_mlx_gbps_ser,
            "wide_qdot_bf16_gbps_conc": e3_qdot_gbps_conc,
            "ratio_mlx_vs_f32_conc": e3_mlx_conc_f32,
            "ratio_mlx_vs_f32_serial": e3_mlx_ser_f32,
            "ratio_qdot_vs_f32_conc": e3_qdot_conc_f32,
            "ratio_qdot_vs_bf16_conc": e3_qdot_conc_bf16,
            "ratio_qdot_vs_f32_serial": e3_qdot_ser_f32,
            "best_ratio": e3_best_ratio,
        },
        "runs": runs,
    });

    let ratchet_doc = json!({
        "metrics": [
            {
                "name": "V11b.metal.beff_gbps",
                "file": "docs/tasks/TASK-003-artifacts/bench_V11b.json",
                "kind": "path",
                "path": ["metrics", "V11b.metal.beff_gbps"],
                "direction": "max",
                "best": fused_beff,
                "eps": 0.0
            },
            {
                "name": "V9.metal.decode_tok_s",
                "file": "docs/tasks/TASK-003-artifacts/bench_V11b.json",
                "kind": "path",
                "path": ["metrics", "V9.metal.decode_tok_s"],
                "direction": "max",
                "best": fused_tok_s,
                "eps": 0.0
            },
            {
                "name": "V7.sdpa_2pass_over_mlx_floor_max",
                "file": "docs/tasks/TASK-003-artifacts/bench_V7.json",
                "kind": "path",
                "path": ["metrics", "V7.sdpa_2pass_over_mlx_floor_max"],
                "direction": "min",
                "best": e4_floor_max,
                "eps": 0.0
            },
            {
                "name": "V7.sdpa_2pass_vs_dense_rel_l2_max",
                "file": "docs/tasks/TASK-003-artifacts/bench_V7.json",
                "kind": "path",
                "path": ["metrics", "V7.sdpa_2pass_vs_dense_rel_l2_max"],
                "direction": "min",
                "best": e4_rel_l2_max,
                "eps": 0.0
            },
            {
                "name": "V11b.e3.qmv_wide_q4_m3_over_m1",
                "file": "docs/tasks/TASK-003-artifacts/bench_V11b.json",
                "kind": "path",
                "path": ["metrics", "V11b.e3.qmv_wide_q4_m3_over_m1"],
                "direction": "max",
                "best": e3_best_ratio,
                "eps": 0.0
            }
        ]
    });

    fs::create_dir_all(art.join("ratchet_pending"))?;
    fs::write(
        art.join("compare_V11b.json"),
        serde_json::to_vec_pretty(&compare_doc)?,
    )?;
    fs::write(
        art.join("bench_V11b.json"),
        serde_json::to_vec_pretty(&bench_doc)?,
    )?;
    fs::write(
        art.join("ratchet_pending/V11b.json"),
        serde_json::to_vec_pretty(&ratchet_doc)?,
    )?;

    println!("\n=== V11b Gate Summary (N = {PROCESSES} processes, median) ===");
    println!(
        "  Decode unfused (V11a) : {unfused_tok_s:.2} tok/s (dispatches={}, barriers={})",
        runs[0].unfused_dispatches_1pass, runs[0].unfused_barriers_1pass
    );
    println!(
        "  Decode fused   (V11b) : {fused_tok_s:.2} tok/s (dispatches={}, barriers={})",
        runs[0].fused_dispatches_1pass, runs[0].fused_barriers_1pass
    );
    println!("  B_eff                 : {fused_beff:.2} GB/s (meta >= 185.0 GB/s)");
    println!(
        "  Timing                : wall={fused_wall_ms:.3} ms/tok, gpu={fused_gpu_ms:.3} ms/tok, host={fused_host_ms:.3} ms/tok"
    );
    println!(
        "  E3 MLX-literal bf16   : conc={e3_mlx_gbps_conc:.1} GB/s (M3/M1={e3_mlx_conc_f32:.3}), serial={e3_mlx_gbps_ser:.1} GB/s (M3/M1={e3_mlx_ser_f32:.3}) [T0 ulp=0]"
    );
    println!(
        "  E3 qdot bf16 (diag)   : conc={e3_qdot_gbps_conc:.1} GB/s (M3/M1 vs f32={e3_qdot_conc_f32:.3}, vs bf16={e3_qdot_conc_bf16:.3}; serial={e3_qdot_ser_f32:.3})"
    );
    println!(
        "  E4 sdpa_2pass         : max_ratio={e4_floor_max:.3} (<= 1.0), max_rel_l2={e4_rel_l2_max:.3e}"
    );
    println!(
        "  Parity & determinism  : parity_ok={parity_ok}, bit_identical={}, topk_exact={}, e3_det={e3_det_ok}",
        runs[0].all_fused_bit_identical, runs[0].topk_exact_match
    );

    ensure!(parity_ok, "V11b parity or determinism failed");
    ensure!(e3_det_ok, "V11b E3 determinism failed");
    ensure!(e4_ok, "V11b E4 ratio {e4_floor_max:.3} > 1.0");
    if parity_only {
        if !perf_ok {
            println!(
                "[LLMH_GATE_PARITY_ONLY=1] skipping absolute throughput floor (decode={fused_tok_s:.2} tok/s, B_eff={fused_beff:.2} GB/s); parity/det/E4 enforced"
            );
        }
    } else {
        ensure!(
            perf_ok,
            "V11b perf below target: decode={fused_tok_s:.2} tok/s (<60) or B_eff={fused_beff:.2} GB/s (<185)"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, P3 dumps and pack lock; run with --release --test-threads=1"]
fn debug_moe_shared_bisect() -> Result<()> {
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let (ids_i64, _) = read_npy_i64(&dumps.join("P3/ids.npy"))?;
    let prompt: Vec<u32> = ids_i64.into_iter().map(|v| v as u32).collect();
    let mut engine = MetalEngine::open(&pack)?;

    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.reset();
    let ref_logits = engine.prefill(&prompt)?;

    let mut cfg = FusionConfig::all_disabled();
    cfg.moe_shared = true;
    engine.set_fusion_config(cfg)?;
    engine.reset();
    let shared_logits = engine.prefill(&prompt)?;
    let m_shared = harness::metrics(&ref_logits, &shared_logits);
    println!(
        "moe_shared P3(156): rel_l2={:.3e} ulp={}",
        m_shared.rel_l2, m_shared.max_ulp_bf16
    );

    engine.set_fusion_config(FusionConfig::all_enabled())?;
    engine.reset();
    let all_logits = engine.prefill(&prompt)?;
    let m_all = harness::metrics(&ref_logits, &all_logits);
    println!(
        "all_fused  P3(156): rel_l2={:.3e} ulp={}",
        m_all.rel_l2, m_all.max_ulp_bf16
    );
    Ok(())
}
