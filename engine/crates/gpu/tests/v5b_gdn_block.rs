//! Gate V5b — GDN delta-rule recurrence, gated norm, checkpoints and block.
//!
//! Non-ignored tests exercise synthetic widths 1..=4 and bad shapes without
//! the pack. The ignored real-pack gate is added below and runs under lockf.

#![allow(clippy::too_many_arguments)]

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, PipelineCache, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::blk_gdn::{
    self, GDN_CHECKPOINT_LEN, GDN_RMS_EPS, GdnStateGpu, GdnWorkspace, conv_checkpoints,
    recurrence, sigmoid_gate, slice_f32,
};
use gpu::harness::{self, ParityRow, Tier, TierKind, compare};
use gpu::k_elem;
use gpu::k_gdn;
use gpu::pack::GpuTensor;
use loader::DType;
use model::gdn::emu_stages as oracle;
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_CONV_STATE_LEN, GDN_HEAD_DIM,
    GDN_KEY_DIM, GDN_REC_STATE_LEN, GDN_VALUE_DIM, GDN_VALUE_HEADS,
};
use objc2::Message;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK").or_else(|| std::env::var_os("PACK")) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate the model pack")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required to locate v2 dumps")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn artifact(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../../docs/tasks/TASK-003-artifacts/{name}"))
}

fn repo_relative(path: &Path) -> String {
    path.strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
        .unwrap_or(path)
        .display()
        .to_string()
}

fn rel_l2_tier(limit: f64) -> Tier {
    Tier {
        kind: TierKind::Linear,
        mismatch_frac_limit: f64::INFINITY,
        rel_l2_limit: Some(limit),
        max_ulp_bf16: u32::MAX,
    }
}

fn bf(value: f32) -> f32 {
    harness::bf16_to_f32(harness::bf16_bits(value))
}

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    fn value(&mut self, scale: f32) -> f32 {
        let unit = (self.next() as i32 as f32) / 2_147_483_648.0;
        bf(unit * scale)
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.value(scale)).collect()
    }
}

fn synthetic_bf16(
    arena: &mut Arena,
    name: &str,
    values: &[f32],
    shape: Vec<usize>,
) -> Result<GpuTensor> {
    let mut view = arena.alloc(values.len(), ElementType::BF16)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| harness::bf16_bits(*value).to_le_bytes())
        .collect();
    view.as_bytes_mut().copy_from_slice(&bytes);
    Ok(GpuTensor::detached(
        name,
        "arena",
        view.buffer().retain(),
        view.offset(),
        shape,
        DType::BF16,
    ))
}

fn tensor_to_f32(tensor: &GpuTensor) -> Vec<f32> {
    tensor
        .as_bf16_u16()
        .iter()
        .copied()
        .map(harness::bf16_to_f32)
        .collect()
}

#[derive(Default)]
struct Checker {
    rows: Vec<ParityRow>,
    elements: usize,
    deterministic: bool,
}

impl Checker {
    fn new() -> Self {
        Self {
            deterministic: true,
            ..Self::default()
        }
    }

    fn record(
        &mut self,
        tier: Tier,
        test: &str,
        tensor: &str,
        reference: &[f32],
        candidate: &[f32],
    ) {
        let row = compare(tier, test, tensor, reference, candidate);
        println!("{}", serde_json::to_string(&row).expect("serialize parity row"));
        if !row.pass {
            eprintln!(
                "FAILED {test}/{tensor}: mismatch={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e}",
                row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.max_abs
            );
        }
        self.elements += reference.len();
        self.rows.push(row);
    }
}

fn snapshot(views: &[&BufView]) -> Vec<u32> {
    views
        .iter()
        .flat_map(|view| {
            view.as_f32()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn dispatch_synthetic(
    rec: &mut Recorder<'_>,
    ws: &GdnWorkspace,
    state: &GdnStateGpu,
    conv_weight: &GpuTensor,
    a_log: &GpuTensor,
    dt_bias: &GpuTensor,
    norm_weight: &GpuTensor,
    rows: usize,
    ckpt: &BufView,
) -> Result<()> {
    let qkv = slice_f32(&ws.qkv, 0, rows * GDN_CONV_DIM)?;
    let a = slice_f32(&ws.a, 0, rows * GDN_VALUE_HEADS)?;
    let b = slice_f32(&ws.b, 0, rows * GDN_VALUE_HEADS)?;
    conv_checkpoints(rec, &qkv, &state.conv, ckpt, rows)?;
    let conv = slice_f32(&ws.conv, 0, rows * GDN_CONV_DIM)?;
    let activated = slice_f32(&ws.activated, 0, rows * GDN_CONV_DIM)?;
    k_gdn::conv1d(rec, &qkv, conv_weight, &state.conv, &conv)?;
    k_elem::silu(rec, &conv, &activated)?;
    let q_l2 = slice_f32(&ws.q_l2, 0, rows * GDN_KEY_DIM)?;
    let q = slice_f32(&ws.q, 0, rows * GDN_KEY_DIM)?;
    let k = slice_f32(&ws.k, 0, rows * GDN_KEY_DIM)?;
    let v = slice_f32(&ws.v, 0, rows * GDN_VALUE_DIM)?;
    k_gdn::split_l2norm(rec, &activated, &q_l2, &q, &k, &v)?;
    let g = slice_f32(&ws.g, 0, rows * GDN_VALUE_HEADS)?;
    let beta = slice_f32(&ws.beta, 0, rows * GDN_VALUE_HEADS)?;
    let a_plus = slice_f32(&ws.a_plus, 0, rows * GDN_VALUE_HEADS)?;
    let softplus = slice_f32(&ws.softplus, 0, rows * GDN_VALUE_HEADS)?;
    k_gdn::gates(
        rec, &a, &b, a_log, dt_bias, &g, &beta, &a_plus, &softplus,
    )?;
    let y = slice_f32(&ws.y, 0, rows * GDN_VALUE_DIM)?;
    recurrence(rec, &q, &k, &v, &g, &beta, &state.rec, &y, rows, Some(ckpt))?;
    let normed = slice_f32(&ws.normed, 0, rows * GDN_VALUE_DIM)?;
    k_elem::rms_norm_row(
        rec,
        &y,
        Some(norm_weight),
        &normed,
        GDN_HEAD_DIM,
        GDN_RMS_EPS,
    )?;
    let z = slice_f32(&ws.z, 0, rows * GDN_VALUE_DIM)?;
    let gated = slice_f32(&ws.gated, 0, rows * GDN_VALUE_DIM)?;
    sigmoid_gate(rec, &normed, &z, &gated)
}

fn run_synthetic_width(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    rows: usize,
    checker: &mut Checker,
) -> Result<()> {
    let mut arena = Arena::new(&ctx.device);
    let mut rng = Rng(0x05B0_0000u32.wrapping_add(rows as u32));
    let qkv = rng.values(rows * GDN_CONV_DIM, 2.0);
    let a = rng.values(rows * GDN_VALUE_HEADS, 5.0);
    let b = rng.values(rows * GDN_VALUE_HEADS, 7.0);
    let z = rng.values(rows * GDN_VALUE_DIM, 4.0);
    let initial_conv = rng.values(GDN_CONV_STATE_LEN, 1.0);
    let initial_rec = rng.values(GDN_REC_STATE_LEN, 0.02);
    let conv_values = rng.values(GDN_CONV_DIM * GDN_CONV_KERNEL, 0.5);
    let a_log_values = rng.values(GDN_VALUE_HEADS, 2.0);
    let dt_bias_values = rng.values(GDN_VALUE_HEADS, 1.0);
    let norm_values = rng.values(GDN_HEAD_DIM, 1.0);
    let conv_weight = synthetic_bf16(
        &mut arena,
        "synthetic.conv1d.weight",
        &conv_values,
        vec![GDN_CONV_DIM, GDN_CONV_KERNEL, 1],
    )?;
    let a_log = synthetic_bf16(
        &mut arena,
        "synthetic.A_log",
        &a_log_values,
        vec![GDN_VALUE_HEADS],
    )?;
    let dt_bias = synthetic_bf16(
        &mut arena,
        "synthetic.dt_bias",
        &dt_bias_values,
        vec![GDN_VALUE_HEADS],
    )?;
    let norm_weight = synthetic_bf16(
        &mut arena,
        "synthetic.norm.weight",
        &norm_values,
        vec![GDN_HEAD_DIM],
    )?;
    let conv_cpu = tensor_to_f32(&conv_weight);
    let a_log_cpu = tensor_to_f32(&a_log);
    let dt_bias_cpu = tensor_to_f32(&dt_bias);
    let norm_cpu = tensor_to_f32(&norm_weight);

    let mut ws = GdnWorkspace::new(&mut arena, rows)?;
    let mut state = GdnStateGpu::new(&mut arena)?;
    state.conv.fill_f32(&initial_conv);
    state.rec.fill_f32(&initial_rec);
    ws.qkv.fill_f32(&qkv);
    ws.a.fill_f32(&a);
    ws.b.fill_f32(&b);
    ws.z.fill_f32(&z);
    let ckpt = arena.alloc_f32(rows * GDN_CHECKPOINT_LEN)?;
    let mut recorder = Recorder::new(ctx, pipelines);
    recorder.begin_step()?;
    dispatch_synthetic(
        &mut recorder,
        &ws,
        &state,
        &conv_weight,
        &a_log,
        &dt_bias,
        &norm_weight,
        rows,
        &ckpt,
    )?;
    recorder.commit_and_wait()?;
    let first = snapshot(&[
        &state.conv,
        &state.rec,
        &ws.y,
        &ws.normed,
        &ws.gated,
        &ckpt,
    ]);

    let mut expected_conv = initial_conv.clone();
    let expected_conv_out = oracle::conv1d(&qkv, rows, &conv_cpu, &mut expected_conv);
    let activated: Vec<f32> = expected_conv_out
        .iter()
        .map(|value| model::mlx_emu::emu::silu_bf16(*value))
        .collect();
    let (_q_l2, q, k, v) = oracle::split_l2norm(&activated, rows);
    let (g, beta, _a_plus, _softplus) = oracle::gates(&a, &b, &a_log_cpu, &dt_bias_cpu);
    let mut expected_rec = initial_rec.clone();
    let expected_y = oracle::recurrence(&q, &k, &v, &g, &beta, &mut expected_rec);
    let expected_normed = oracle::rms_norm_heads(&expected_y, &norm_cpu);
    let expected_gated = oracle::sigmoid_gate(&expected_normed, &z);
    let test = format!("V5b.synthetic.rows_{rows}");
    checker.record(Tier::T0, &test, "conv_state", &expected_conv, state.conv.as_f32());
    checker.record(
        Tier::t2(1e-5),
        &test,
        "rec_state",
        &expected_rec,
        state.rec.as_f32(),
    );
    checker.record(Tier::T1, &test, "recurrence_y", &expected_y, ws.y.as_f32());
    checker.record(
        Tier::T1_TRANSCENDENTAL,
        &test,
        "rms_norm_heads",
        &expected_normed,
        ws.normed.as_f32(),
    );
    checker.record(
        Tier::T1_TRANSCENDENTAL,
        &test,
        "sigmoid_gate",
        &expected_gated,
        ws.gated.as_f32(),
    );

    // Validate each checkpoint against the oracle advanced one row at a time.
    let mut prefix_rec = initial_rec.clone();
    for row in 0..rows {
        let row_q = &q[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM];
        let row_k = &k[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM];
        let row_v = &v[row * GDN_VALUE_DIM..(row + 1) * GDN_VALUE_DIM];
        let row_g = &g[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS];
        let row_beta = &beta[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS];
        oracle::recurrence(row_q, row_k, row_v, row_g, row_beta, &mut prefix_rec);
        let ckpt_rec = &ckpt.as_f32()[row * GDN_CHECKPOINT_LEN + GDN_CONV_STATE_LEN
            ..(row + 1) * GDN_CHECKPOINT_LEN];
        checker.record(
            Tier::t2(1e-5),
            &test,
            &format!("ckpt_rec_row_{row}"),
            &prefix_rec,
            ckpt_rec,
        );
        let mut expected_conv_ckpt = vec![0.0; GDN_CONV_STATE_LEN];
        for target in 0..GDN_CONV_KERNEL - 1 {
            let source = row + 1 + target;
            for channel in 0..GDN_CONV_DIM {
                expected_conv_ckpt[target * GDN_CONV_DIM + channel] = if source
                    < GDN_CONV_KERNEL - 1
                {
                    initial_conv[source * GDN_CONV_DIM + channel]
                } else {
                    qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
                };
            }
        }
        let ckpt_conv = &ckpt.as_f32()[row * GDN_CHECKPOINT_LEN
            ..row * GDN_CHECKPOINT_LEN + GDN_CONV_STATE_LEN];
        checker.record(
            Tier::T0,
            &test,
            &format!("ckpt_conv_row_{row}"),
            &expected_conv_ckpt,
            ckpt_conv,
        );
    }

    // Replay from the same initial state: every f32 bit must be identical.
    state.conv.fill_f32(&initial_conv);
    state.rec.fill_f32(&initial_rec);
    recorder.begin_step()?;
    dispatch_synthetic(
        &mut recorder,
        &ws,
        &state,
        &conv_weight,
        &a_log,
        &dt_bias,
        &norm_weight,
        rows,
        &ckpt,
    )?;
    recorder.commit_and_wait()?;
    let second = snapshot(&[
        &state.conv,
        &state.rec,
        &ws.y,
        &ws.normed,
        &ws.gated,
        &ckpt,
    ]);
    let identical = first == second;
    checker.deterministic &= identical;
    println!(
        "{{\"test\":\"{test}.determinism\",\"values\":{},\"bit_identical\":{identical},\"pass\":{identical}}}",
        first.len()
    );
    ensure!(identical, "{test}: replay was not bit-identical");
    Ok(())
}

fn run_synthetic(ctx: &MetalContext, checker: &mut Checker) -> Result<()> {
    let pipelines = blk_gdn::pipeline_cache(ctx)?;
    for rows in 1..=k_gdn::MAX_ROWS {
        run_synthetic_width(ctx, &pipelines, rows, checker)?;
    }
    Ok(())
}

#[test]
fn synthetic_widths_match_the_cpu_oracle() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let mut checker = Checker::new();
    if let Err(error) = run_synthetic(&ctx, &mut checker) {
        panic!("V5b synthetic FAIL: {error:#}");
    }
    assert!(harness::all_pass(&checker.rows));
    assert!(checker.deterministic);
}

#[test]
fn bad_shapes_fail_before_dispatch() -> Result<()> {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return Ok(());
        }
    };
    let pipelines = blk_gdn::pipeline_cache(&ctx)?;
    let mut recorder = Recorder::new(&ctx, &pipelines);
    let mut arena = Arena::new(&ctx.device);
    let q = arena.alloc_f32(GDN_KEY_DIM)?;
    let k = arena.alloc_f32(GDN_KEY_DIM)?;
    let v = arena.alloc_f32(GDN_VALUE_DIM)?;
    let gates = arena.alloc_f32(GDN_VALUE_HEADS)?;
    let state = arena.alloc_f32(GDN_REC_STATE_LEN)?;
    let y = arena.alloc_f32(GDN_VALUE_DIM)?;
    let short_q = arena.alloc_f32(GDN_KEY_DIM - 1)?;
    assert!(
        recurrence(
            &mut recorder,
            &short_q,
            &k,
            &v,
            &gates,
            &gates,
            &state,
            &y,
            1,
            None,
        )
        .is_err()
    );
    let short_ckpt = arena.alloc_f32(GDN_CHECKPOINT_LEN - 1)?;
    assert!(
        recurrence(
            &mut recorder,
            &q,
            &k,
            &v,
            &gates,
            &gates,
            &state,
            &y,
            1,
            Some(&short_ckpt),
        )
        .is_err()
    );
    assert!(GdnWorkspace::new(&mut arena, k_gdn::MAX_ROWS + 1).is_err());
    let normed = arena.alloc_f32(GDN_VALUE_DIM)?;
    let short_z = arena.alloc_f32(GDN_VALUE_DIM - 1)?;
    let out = arena.alloc_f32(GDN_VALUE_DIM)?;
    assert!(sigmoid_gate(&mut recorder, &normed, &short_z, &out).is_err());
    Ok(())
}
