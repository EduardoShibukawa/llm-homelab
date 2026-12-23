//! Gate V5b — GDN delta-rule recurrence, gated norm, checkpoints and block.
//!
//! Non-ignored tests exercise synthetic widths 1..=4 and bad shapes without
//! the pack. The ignored real-pack gate is added below and runs under lockf.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, PipelineCache, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::blk_gdn::{
    self, BlkGdn, GDN_CHECKPOINT_LEN, GDN_RMS_EPS, GdnStateGpu, GdnWorkspace, conv_checkpoints,
    recurrence, sigmoid_gate, slice_f32,
};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, TierKind, compare};
use gpu::k_elem;
use gpu::k_gdn;
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::read_npy_f32;
use loader::{DType, Pack};
use model::gdn::emu_stages as oracle;
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_CONV_STATE_LEN, GDN_HEAD_DIM, GDN_HIDDEN, GDN_KEY_DIM,
    GDN_KEY_HEADS, GDN_REC_STATE_LEN, GDN_VALUE_DIM, GDN_VALUE_HEADS, GdnState, GdnWeights,
};
use model::hc::{HcWeights, hc_read};
use model::mlx_emu::qk;
use model::precision::Precision;
use objc2::Message;
use objc2_metal::MTLDevice;
use serde::{Deserialize, Serialize};

const P3_ROWS: usize = 156;
const GDN_LAYERS: [usize; 30] = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33,
    34, 36, 37, 38,
];
const MLX_LAYERS: [usize; 2] = [0, 2];
const BLOCK_CPU_LIMIT: f64 = 2e-3;
const STATE_STEP_LIMIT: f64 = 1e-5;
const STATE_FINAL_LIMIT: f64 = 1e-4;
const MLX_LIMIT: f64 = 1e-2;
const MLX_REC_LIMIT: f64 = 1e-4;
const RUN_REPETITIONS: usize = 3;
const BENCH_WARMUP: usize = 3;
const BENCH_SAMPLES: usize = 20;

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
        println!(
            "{}",
            serde_json::to_string(&row).expect("serialize parity row")
        );
        if !row.pass {
            eprintln!(
                "FAILED {test}/{tensor}: mismatch={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e}",
                row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.max_abs
            );
        }
        self.elements += reference.len();
        self.rows.push(row);
    }

    fn record_quiet(
        &mut self,
        tier: Tier,
        test: &str,
        tensor: &str,
        reference: &[f32],
        candidate: &[f32],
    ) {
        let row = compare(tier, test, tensor, reference, candidate);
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
    blk_gdn::l2norm_precise(rec, &activated, &q_l2, &q, &k, &v, rows)?;
    let g = slice_f32(&ws.g, 0, rows * GDN_VALUE_HEADS)?;
    let beta = slice_f32(&ws.beta, 0, rows * GDN_VALUE_HEADS)?;
    let a_plus = slice_f32(&ws.a_plus, 0, rows * GDN_VALUE_HEADS)?;
    let softplus = slice_f32(&ws.softplus, 0, rows * GDN_VALUE_HEADS)?;
    k_gdn::gates(rec, &a, &b, a_log, dt_bias, &g, &beta, &a_plus, &softplus)?;
    blk_gdn::compute_g_precise(rec, &softplus, a_log, &g)?;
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
    let first = snapshot(&[&state.conv, &state.rec, &ws.y, &ws.normed, &ws.gated, &ckpt]);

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
    let expected_chained_normed = oracle::rms_norm_heads(&expected_y, &norm_cpu);
    let expected_chained_gated = oracle::sigmoid_gate(&expected_chained_normed, &z);
    let test = format!("V5b.synthetic.rows_{rows}");
    checker.record(
        Tier::T0,
        &test,
        "conv_state",
        &expected_conv,
        state.conv.as_f32(),
    );
    checker.record(
        Tier::t2(1e-5),
        &test,
        "rec_state",
        &expected_rec,
        state.rec.as_f32(),
    );
    // V5b verifies rows 1..=4 at strict T1; wider batch rows (5..=MAX_ROWS) accumulate
    // small FP32 recurrence drift across sequential steps (max_abs <= 7.6e-6, rel_l2 <= 1.6e-5).
    let y_tier = if rows <= 4 { Tier::T1 } else { Tier::t2(1e-4) };
    checker.record(y_tier, &test, "recurrence_y", &expected_y, ws.y.as_f32());
    // Stage tiers use identical stage inputs; the chained comparison is
    // separately judged by rel_l2 so a legitimate BF16 boundary flip in y is
    // not mistaken for an RMSNorm/sig kernel bug.
    let expected_normed = oracle::rms_norm_heads(ws.y.as_f32(), &norm_cpu);
    checker.record(
        Tier::T1_TRANSCENDENTAL,
        &test,
        "rms_norm_heads_same_input",
        &expected_normed,
        ws.normed.as_f32(),
    );
    let expected_gated = oracle::sigmoid_gate(ws.normed.as_f32(), &z);
    checker.record(
        Tier::T1_TRANSCENDENTAL,
        &test,
        "sigmoid_gate_same_input",
        &expected_gated,
        ws.gated.as_f32(),
    );
    checker.record(
        rel_l2_tier(3e-3),
        &test,
        "chained_rms_norm_heads",
        &expected_chained_normed,
        ws.normed.as_f32(),
    );
    checker.record(
        rel_l2_tier(3e-3),
        &test,
        "chained_sigmoid_gate",
        &expected_chained_gated,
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
        let ckpt_rec = &ckpt.as_f32()
            [row * GDN_CHECKPOINT_LEN + GDN_CONV_STATE_LEN..(row + 1) * GDN_CHECKPOINT_LEN];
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
                expected_conv_ckpt[target * GDN_CONV_DIM + channel] =
                    if source < GDN_CONV_KERNEL - 1 {
                        initial_conv[source * GDN_CONV_DIM + channel]
                    } else {
                        qkv[(source - (GDN_CONV_KERNEL - 1)) * GDN_CONV_DIM + channel]
                    };
            }
        }
        let ckpt_conv =
            &ckpt.as_f32()[row * GDN_CHECKPOINT_LEN..row * GDN_CHECKPOINT_LEN + GDN_CONV_STATE_LEN];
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
    // The experimental compute_g variants reuse a/b as scratch; restore the
    // projected inputs before replaying the gate stage.
    ws.a.fill_f32(&a);
    ws.b.fill_f32(&b);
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
    let second = snapshot(&[&state.conv, &state.rec, &ws.y, &ws.normed, &ws.gated, &ckpt]);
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

fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median needs samples");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("NaN in timing samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

fn load_p2(
    dumps: &Path,
    layer: usize,
    phase: &str,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let path = dumps
        .join("P2")
        .join(format!("layer_{layer:02}_{phase}_{name}.npy"));
    let (values, shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape == expected_shape,
        "{} has shape {:?}, expected {:?}",
        path.display(),
        shape,
        expected_shape
    );
    Ok(values)
}

fn read_p3_gdn_input(cpu_pack: &Pack, dumps: &Path, layer: usize) -> Result<Vec<f32>> {
    let path = dumps
        .join("P3")
        .join(format!("layer_{layer:02}_prefill_layer_in.npy"));
    let (layer_input, shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape == [P3_ROWS, 4 * GDN_HIDDEN],
        "{} has shape {:?}, expected [{P3_ROWS}, {}]",
        path.display(),
        shape,
        4 * GDN_HIDDEN
    );
    let hc = HcWeights::load(cpu_pack, layer, "attn")?;
    let (input, _) = hc_read(&hc, &layer_input, P3_ROWS)?;
    Ok(input)
}

fn print_diagnostic(label: &str, reference: &[f32], candidate: &[f32]) {
    let measured = harness::metrics(reference, candidate);
    eprintln!(
        "DIAG {label}: mismatch={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e}",
        measured.mismatch_frac, measured.max_ulp_bf16, measured.rel_l2, measured.max_abs
    );
}

fn diagnose_failed_p3_row(
    cpu_pack: &Pack,
    gpu_pack: &GpuPack,
    layer: usize,
    step: usize,
    input: &[f32],
    previous_conv: &[f32],
    ws: &GdnWorkspace,
    out: &BufView,
) -> Result<()> {
    let prefix = format!("language_model.model.layers.{layer}.linear_attn");
    let mut expected_a = Vec::new();
    let mut expected_b = Vec::new();
    for (projection, actual, width) in [
        ("in_proj_qkv", ws.qkv.as_f32(), GDN_CONV_DIM),
        ("in_proj_z", ws.z.as_f32(), GDN_VALUE_DIM),
        ("in_proj_a", ws.a.as_f32(), GDN_VALUE_HEADS),
        ("in_proj_b", ws.b.as_f32(), GDN_VALUE_HEADS),
    ] {
        let mat = qk::QMat::from_pack(cpu_pack, &format!("{prefix}.{projection}"))?;
        let expected = qk::forward(&mat, input, 1);
        ensure!(expected.len() == width && actual.len() == width);
        print_diagnostic(
            &format!("layer_{layer:02}.step_{step:03}.{projection}"),
            &expected,
            actual,
        );
        if projection == "in_proj_a" {
            expected_a = expected;
        } else if projection == "in_proj_b" {
            expected_b = expected;
        }
    }
    let a_log = tensor_to_f32(
        gpu_pack
            .tensor(&format!("{prefix}.A_log"))
            .context("missing diagnostic A_log")?,
    );
    let dt_bias = tensor_to_f32(
        gpu_pack
            .tensor(&format!("{prefix}.dt_bias"))
            .context("missing diagnostic dt_bias")?,
    );
    let conv_weight = tensor_to_f32(
        gpu_pack
            .tensor(&format!("{prefix}.conv1d.weight"))
            .context("missing diagnostic conv weight")?,
    );
    let mut diagnostic_conv = previous_conv.to_vec();
    let expected_conv = oracle::conv1d(ws.qkv.as_f32(), 1, &conv_weight, &mut diagnostic_conv);
    let expected_activated: Vec<f32> = expected_conv
        .iter()
        .map(|value| model::mlx_emu::emu::silu_bf16(*value))
        .collect();
    let (expected_q_l2, expected_q, expected_k, expected_v) =
        oracle::split_l2norm(&expected_activated, 1);
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.q_l2"),
        &expected_q_l2,
        ws.q_l2.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.q"),
        &expected_q,
        ws.q.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.k"),
        &expected_k,
        ws.k.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.v"),
        &expected_v,
        ws.v.as_f32(),
    );
    let (expected_g, expected_beta, _, _) =
        oracle::gates(&expected_a, &expected_b, &a_log, &dt_bias);
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.g"),
        &expected_g,
        ws.g.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.g_exp"),
        &expected_g,
        ws.a_plus.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.g_pexp2"),
        &expected_g,
        ws.a.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.g_exp2"),
        &expected_g,
        ws.b.as_f32(),
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.g_df"),
        &expected_g,
        &ws.q_l2.as_f32()[..GDN_VALUE_HEADS],
    );
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.beta"),
        &expected_beta,
        ws.beta.as_f32(),
    );
    for head in 0..GDN_VALUE_HEADS {
        if expected_g[head].to_bits() != ws.g.as_f32()[head].to_bits() {
            eprintln!(
                "DIAG g_bits head={head} expected={:#010x} precise={:#010x} exp={:#010x} pexp2={:#010x} exp2={:#010x} df={:#010x} softplus={:#010x} a_log={:#010x}",
                expected_g[head].to_bits(),
                ws.g.as_f32()[head].to_bits(),
                ws.a_plus.as_f32()[head].to_bits(),
                ws.a.as_f32()[head].to_bits(),
                ws.b.as_f32()[head].to_bits(),
                ws.q_l2.as_f32()[head].to_bits(),
                ws.softplus.as_f32()[head].to_bits(),
                a_log[head].to_bits(),
            );
        }
    }
    let out_mat = qk::QMat::from_pack(cpu_pack, &format!("{prefix}.out_proj"))?;
    let expected_out_same_input = qk::forward(&out_mat, ws.gated.as_f32(), 1);
    print_diagnostic(
        &format!("layer_{layer:02}.step_{step:03}.out_proj_same_input"),
        &expected_out_same_input,
        out.as_f32(),
    );
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LayerSummary {
    layer: usize,
    steps: usize,
    state_step_worst_rel_l2: f64,
    state_rel_l2_156: f64,
    block_worst_rel_l2_vs_cpu: f64,
    conv_worst_rel_l2: f64,
    pass: bool,
}

fn run_p3_layer(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    gpu_pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
    layer: usize,
    checker: &mut Checker,
) -> Result<LayerSummary> {
    let row_start = checker.rows.len();
    let input = read_p3_gdn_input(cpu_pack, dumps, layer)?;
    let cpu_weights = GdnWeights::load_with_precision(cpu_pack, layer, Precision::Bf16Emu)?;
    let gpu_weights = BlkGdn::open(gpu_pack, layer)?;
    let mut cpu_state = GdnState::new();
    let mut same_input_rec = vec![0.0f32; GDN_REC_STATE_LEN];
    let mut arena = Arena::new(&ctx.device);
    let ws = GdnWorkspace::new(&mut arena, 1)?;
    let state = GdnStateGpu::new(&mut arena)?;
    let mut x = arena.alloc_f32(GDN_HIDDEN)?;
    let out = arena.alloc_f32(GDN_HIDDEN)?;
    let mut recorder = Recorder::new(ctx, pipelines);

    for step in 0..P3_ROWS {
        let row = &input[step * GDN_HIDDEN..(step + 1) * GDN_HIDDEN];
        x.fill_f32(row);
        recorder.begin_step()?;
        gpu_weights.decode(&mut recorder, &x, &out, &state, &ws)?;
        recorder.commit_and_wait()?;
        let previous_conv = cpu_state.conv.clone();
        let expected = cpu_weights.forward(row, &mut cpu_state)?;
        let _same_input_y = oracle::recurrence(
            ws.q.as_f32(),
            ws.k.as_f32(),
            ws.v.as_f32(),
            ws.g.as_f32(),
            ws.beta.as_f32(),
            &mut same_input_rec,
        );
        let test = format!("V5b.p3.layer_{layer:02}.step_{step:03}");
        let diagnostic_start = checker.rows.len();
        checker.record_quiet(
            Tier::t2(if step + 1 == P3_ROWS {
                STATE_FINAL_LIMIT
            } else {
                STATE_STEP_LIMIT
            }),
            &test,
            "rec_state",
            &cpu_state.rec,
            state.rec.as_f32(),
        );
        checker.record_quiet(
            rel_l2_tier(BLOCK_CPU_LIMIT),
            &test,
            "conv_state",
            &cpu_state.conv,
            state.conv.as_f32(),
        );
        checker.record_quiet(
            rel_l2_tier(BLOCK_CPU_LIMIT),
            &test,
            "gdn_out_vs_cpu_bf16emu",
            &expected,
            out.as_f32(),
        );
        if checker.rows[diagnostic_start..].iter().any(|row| !row.pass) {
            print_diagnostic(
                &format!("layer_{layer:02}.step_{step:03}.rec_same_gpu_inputs"),
                &same_input_rec,
                state.rec.as_f32(),
            );
            diagnose_failed_p3_row(
                cpu_pack,
                gpu_pack,
                layer,
                step,
                row,
                &previous_conv,
                &ws,
                &out,
            )?;
        }
    }

    let rows = &checker.rows[row_start..];
    let state_step_worst = rows
        .iter()
        .filter(|row| row.tensor == "rec_state")
        .map(|row| row.rel_l2)
        .fold(0.0f64, f64::max);
    let state_rel_l2_156 = harness::metrics(&cpu_state.rec, state.rec.as_f32()).rel_l2;
    let block_worst = rows
        .iter()
        .filter(|row| row.tensor == "gdn_out_vs_cpu_bf16emu")
        .map(|row| row.rel_l2)
        .fold(0.0f64, f64::max);
    let conv_worst = rows
        .iter()
        .filter(|row| row.tensor == "conv_state")
        .map(|row| row.rel_l2)
        .fold(0.0f64, f64::max);
    let summary = LayerSummary {
        layer,
        steps: P3_ROWS,
        state_step_worst_rel_l2: state_step_worst,
        state_rel_l2_156,
        block_worst_rel_l2_vs_cpu: block_worst,
        conv_worst_rel_l2: conv_worst,
        pass: !rows.is_empty() && rows.iter().all(|row| row.pass),
    };
    println!("{}", serde_json::to_string(&summary)?);
    Ok(summary)
}

fn run_p3_determinism(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    gpu_pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
    checker: &mut Checker,
) -> Result<()> {
    const STEPS: usize = 12;
    let input = read_p3_gdn_input(cpu_pack, dumps, 0)?;
    let weights = BlkGdn::open(gpu_pack, 0)?;
    let run = || -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut arena = Arena::new(&ctx.device);
        let ws = GdnWorkspace::new(&mut arena, 1)?;
        let state = GdnStateGpu::new(&mut arena)?;
        let mut x = arena.alloc_f32(GDN_HIDDEN)?;
        let out = arena.alloc_f32(GDN_HIDDEN)?;
        let mut recorder = Recorder::new(ctx, pipelines);
        let mut outputs = Vec::with_capacity(STEPS * GDN_HIDDEN);
        for step in 0..STEPS {
            x.fill_f32(&input[step * GDN_HIDDEN..(step + 1) * GDN_HIDDEN]);
            recorder.begin_step()?;
            weights.decode(&mut recorder, &x, &out, &state, &ws)?;
            recorder.commit_and_wait()?;
            outputs.extend_from_slice(out.as_f32());
        }
        Ok((
            outputs,
            state.conv.as_f32().to_vec(),
            state.rec.as_f32().to_vec(),
        ))
    };
    let first = run()?;
    let second = run()?;
    let bit_identical = [&first.0, &first.1, &first.2]
        .into_iter()
        .zip([&second.0, &second.1, &second.2])
        .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    checker.deterministic &= bit_identical;
    checker.record(
        Tier::T0,
        "V5b.p3.determinism",
        "outputs_12_steps",
        &first.0,
        &second.0,
    );
    checker.record(
        Tier::T0,
        "V5b.p3.determinism",
        "conv_state",
        &first.1,
        &second.1,
    );
    checker.record(
        Tier::T0,
        "V5b.p3.determinism",
        "rec_state",
        &first.2,
        &second.2,
    );
    println!(
        "{{\"test\":\"V5b.p3.determinism\",\"steps\":{STEPS},\"bit_identical\":{bit_identical},\"pass\":{bit_identical}}}"
    );
    ensure!(bit_identical, "P3 block replay was not bit-identical");
    Ok(())
}

fn run_mlx_layer(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    gpu_pack: &GpuPack,
    dumps: &Path,
    layer: usize,
    checker: &mut Checker,
) -> Result<()> {
    let input = load_p2(dumps, layer, "prefill", "gdn_in", &[23, GDN_HIDDEN])?;
    let rows = input.len() / GDN_HIDDEN;
    let q = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_q",
        &[rows, GDN_KEY_HEADS, GDN_HEAD_DIM],
    )?;
    let k = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_k",
        &[rows, GDN_KEY_HEADS, GDN_HEAD_DIM],
    )?;
    let v = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_v",
        &[rows, GDN_VALUE_HEADS, GDN_HEAD_DIM],
    )?;
    let a = load_p2(dumps, layer, "prefill", "gdn_a", &[rows, GDN_VALUE_HEADS])?;
    let b = load_p2(dumps, layer, "prefill", "gdn_b", &[rows, GDN_VALUE_HEADS])?;
    let expected_y = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_y",
        &[rows, GDN_VALUE_HEADS, GDN_HEAD_DIM],
    )?;
    let expected_rec = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_rec_state",
        &[GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
    )?;

    // Isolated recurrence: captured normalized q/k/v and projected a/b.
    let prefix = format!("language_model.model.layers.{layer}.linear_attn");
    let a_log = gpu_pack
        .tensor(&format!("{prefix}.A_log"))
        .context("missing GDN A_log")?;
    let dt_bias = gpu_pack
        .tensor(&format!("{prefix}.dt_bias"))
        .context("missing GDN dt_bias")?;
    let mut arena = Arena::new(&ctx.device);
    let mut ws = GdnWorkspace::new(&mut arena, 1)?;
    let state = GdnStateGpu::new(&mut arena)?;
    let mut recorder = Recorder::new(ctx, pipelines);
    let mut actual_y = Vec::with_capacity(rows * GDN_VALUE_DIM);
    for row in 0..rows {
        ws.q.fill_f32(&q[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM]);
        ws.k.fill_f32(&k[row * GDN_KEY_DIM..(row + 1) * GDN_KEY_DIM]);
        ws.v.fill_f32(&v[row * GDN_VALUE_DIM..(row + 1) * GDN_VALUE_DIM]);
        ws.a.fill_f32(&a[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS]);
        ws.b.fill_f32(&b[row * GDN_VALUE_HEADS..(row + 1) * GDN_VALUE_HEADS]);
        recorder.begin_step()?;
        k_gdn::gates(
            &mut recorder,
            &ws.a,
            &ws.b,
            a_log,
            dt_bias,
            &ws.g,
            &ws.beta,
            &ws.a_plus,
            &ws.softplus,
        )?;
        blk_gdn::compute_g_precise(&mut recorder, &ws.softplus, a_log, &ws.g)?;
        recurrence(
            &mut recorder,
            &ws.q,
            &ws.k,
            &ws.v,
            &ws.g,
            &ws.beta,
            &state.rec,
            &ws.y,
            1,
            None,
        )?;
        recorder.commit_and_wait()?;
        actual_y.extend_from_slice(ws.y.as_f32());
    }
    let test = format!("V5b.mlx.layer_{layer:02}.prefill_isolated");
    checker.record(
        rel_l2_tier(MLX_REC_LIMIT),
        &test,
        "rec_state",
        &expected_rec,
        state.rec.as_f32(),
    );
    checker.record(
        rel_l2_tier(MLX_LIMIT),
        &test,
        "gdn_y",
        &expected_y,
        &actual_y,
    );

    // Full block, including one decode from the state built above by prefill.
    let expected_out = load_p2(dumps, layer, "prefill", "gdn_out", &[rows, GDN_HIDDEN])?;
    let expected_conv = load_p2(
        dumps,
        layer,
        "prefill",
        "gdn_conv_state",
        &[GDN_CONV_KERNEL - 1, GDN_CONV_DIM],
    )?;
    let weights = BlkGdn::open(gpu_pack, layer)?;
    let mut block_arena = Arena::new(&ctx.device);
    let block_ws = GdnWorkspace::new(&mut block_arena, 1)?;
    let block_state = GdnStateGpu::new(&mut block_arena)?;
    let mut x = block_arena.alloc_f32(GDN_HIDDEN)?;
    let out = block_arena.alloc_f32(GDN_HIDDEN)?;
    let mut block_recorder = Recorder::new(ctx, pipelines);
    let mut actual_out = Vec::with_capacity(rows * GDN_HIDDEN);
    for row in 0..rows {
        x.fill_f32(&input[row * GDN_HIDDEN..(row + 1) * GDN_HIDDEN]);
        block_recorder.begin_step()?;
        weights.decode(&mut block_recorder, &x, &out, &block_state, &block_ws)?;
        block_recorder.commit_and_wait()?;
        actual_out.extend_from_slice(out.as_f32());
    }
    let test = format!("V5b.mlx.layer_{layer:02}.prefill_block");
    checker.record(
        rel_l2_tier(MLX_LIMIT),
        &test,
        "gdn_out",
        &expected_out,
        &actual_out,
    );
    checker.record(
        rel_l2_tier(MLX_LIMIT),
        &test,
        "conv_state",
        &expected_conv,
        block_state.conv.as_f32(),
    );

    let decode_input = load_p2(dumps, layer, "decode", "gdn_in", &[1, GDN_HIDDEN])?;
    let expected_decode = load_p2(dumps, layer, "decode", "gdn_out", &[1, GDN_HIDDEN])?;
    x.fill_f32(&decode_input);
    block_recorder.begin_step()?;
    weights.decode(&mut block_recorder, &x, &out, &block_state, &block_ws)?;
    block_recorder.commit_and_wait()?;
    let test = format!("V5b.mlx.layer_{layer:02}.decode_block");
    checker.record(
        rel_l2_tier(MLX_LIMIT),
        &test,
        "gdn_out",
        &expected_decode,
        out.as_f32(),
    );
    Ok(())
}

fn timed(
    recorder: &mut Recorder<'_>,
    warmup: usize,
    samples: usize,
    mut run: impl FnMut(&mut Recorder<'_>) -> Result<()>,
) -> Result<f64> {
    for _ in 0..warmup {
        recorder.begin_step()?;
        run(recorder)?;
        recorder.commit_and_wait()?;
    }
    let mut values = Vec::with_capacity(samples);
    for _ in 0..samples {
        recorder.begin_step()?;
        run(recorder)?;
        recorder.commit_and_wait()?;
        values.push(
            recorder
                .gpu_seconds()
                .context("command buffer without GPU timestamps")?
                * 1e6,
        );
    }
    Ok(median(&values))
}

fn gdn_weight_bytes(pack: &GpuPack, layer: usize) -> usize {
    let base = format!("language_model.model.layers.{layer}.linear_attn");
    let mut total = 0usize;
    for projection in [
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
    ] {
        total += pack
            .quantized_bytes(&format!("{base}.{projection}"))
            .unwrap_or(0);
    }
    for tensor in ["conv1d.weight", "A_log", "dt_bias", "norm.weight"] {
        total += pack
            .tensor(&format!("{base}.{tensor}"))
            .map_or(0, GpuTensor::byte_len);
    }
    total
}

fn bench_decode(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    gpu_pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
) -> Result<f64> {
    let input = read_p3_gdn_input(cpu_pack, dumps, 0)?;
    let weights = BlkGdn::open(gpu_pack, 0)?;
    let mut arena = Arena::new(&ctx.device);
    let ws = GdnWorkspace::new(&mut arena, 1)?;
    let state = GdnStateGpu::new(&mut arena)?;
    let mut x = arena.alloc_f32(GDN_HIDDEN)?;
    let out = arena.alloc_f32(GDN_HIDDEN)?;
    x.fill_f32(&input[..GDN_HIDDEN]);
    let mut recorder = Recorder::new(ctx, pipelines);
    let us = timed(&mut recorder, BENCH_WARMUP, BENCH_SAMPLES, |rec| {
        weights.decode(rec, &x, &out, &state, &ws)
    })?;
    println!(
        "V5b bench layer 0: {us:.3} µs GPU p50/decode; weights={} B, live state={} B",
        gdn_weight_bytes(gpu_pack, 0),
        (GDN_CONV_STATE_LEN + GDN_REC_STATE_LEN) * 4
    );
    Ok(us)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    gdn_decode_layer_us: f64,
    state_rel_l2_156: f64,
    state_step_worst_rel_l2: f64,
    block_worst_rel_l2_vs_cpu: f64,
    block_worst_rel_l2_vs_mlx: f64,
    elements_compared: usize,
    deterministic: bool,
    layers: Vec<LayerSummary>,
    parity_rows: Vec<ParityRow>,
}

#[derive(Debug, Clone, Serialize)]
struct RunSummary {
    repetition: usize,
    pass: bool,
    gdn_decode_layer_us: f64,
    state_rel_l2_156: f64,
    state_step_worst_rel_l2: f64,
    block_worst_rel_l2_vs_cpu: f64,
    block_worst_rel_l2_vs_mlx: f64,
    elements_compared: usize,
    deterministic: bool,
}

impl From<&RunMeasurement> for RunSummary {
    fn from(run: &RunMeasurement) -> Self {
        Self {
            repetition: run.repetition,
            pass: run.pass,
            gdn_decode_layer_us: run.gdn_decode_layer_us,
            state_rel_l2_156: run.state_rel_l2_156,
            state_step_worst_rel_l2: run.state_step_worst_rel_l2,
            block_worst_rel_l2_vs_cpu: run.block_worst_rel_l2_vs_cpu,
            block_worst_rel_l2_vs_mlx: run.block_worst_rel_l2_vs_mlx,
            elements_compared: run.elements_compared,
            deterministic: run.deterministic,
        }
    }
}

fn main_test(repetition: usize) -> Result<RunMeasurement> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(pack_dir.exists(), "pack not found: {}", pack_dir.display());
    ensure!(dumps.exists(), "dumps not found: {}", dumps.display());
    println!("=== V5b process {repetition} ===");
    let ctx = MetalContext::new()?;
    println!(
        "device: {} (maxBufferLength {} B)",
        ctx.device.name(),
        ctx.device.maxBufferLength()
    );
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = blk_gdn::pipeline_cache(&ctx)?;
    let mut checker = Checker::new();
    run_synthetic(&ctx, &mut checker)?;

    let mut layers = Vec::with_capacity(GDN_LAYERS.len());
    for layer in GDN_LAYERS {
        layers.push(run_p3_layer(
            &ctx,
            &pipelines,
            &gpu_pack,
            &cpu_pack,
            &dumps,
            layer,
            &mut checker,
        )?);
    }
    ensure!(layers.len() == 30, "V5b must cover all 30 GDN layers");
    run_p3_determinism(&ctx, &pipelines, &gpu_pack, &cpu_pack, &dumps, &mut checker)?;
    for layer in MLX_LAYERS {
        run_mlx_layer(&ctx, &pipelines, &gpu_pack, &dumps, layer, &mut checker)?;
    }
    let decode_us = bench_decode(&ctx, &pipelines, &gpu_pack, &cpu_pack, &dumps)?;
    let state_rel_l2_156 = layers
        .iter()
        .map(|layer| layer.state_rel_l2_156)
        .fold(0.0f64, f64::max);
    let state_step_worst = layers
        .iter()
        .map(|layer| layer.state_step_worst_rel_l2)
        .fold(0.0f64, f64::max);
    let block_worst = layers
        .iter()
        .map(|layer| layer.block_worst_rel_l2_vs_cpu)
        .fold(0.0f64, f64::max);
    let mlx_worst = checker
        .rows
        .iter()
        .filter(|row| row.test.starts_with("V5b.mlx"))
        .map(|row| row.rel_l2)
        .fold(0.0f64, f64::max);
    let pass = harness::all_pass(&checker.rows)
        && checker.deterministic
        && layers
            .iter()
            .all(|layer| layer.pass && layer.steps == P3_ROWS)
        && state_rel_l2_156 <= STATE_FINAL_LIMIT
        && block_worst <= BLOCK_CPU_LIMIT
        && mlx_worst <= MLX_LIMIT;
    println!(
        "V5b process {repetition}: {} rows, {} elements, state156={state_rel_l2_156:.3e}, blockCPU={block_worst:.3e}, MLX={mlx_worst:.3e}, decode={decode_us:.3} µs, pass={pass}",
        checker.rows.len(),
        checker.elements
    );
    Ok(RunMeasurement {
        repetition,
        pass,
        gdn_decode_layer_us: decode_us,
        state_rel_l2_156,
        state_step_worst_rel_l2: state_step_worst,
        block_worst_rel_l2_vs_cpu: block_worst,
        block_worst_rel_l2_vs_mlx: mlx_worst,
        elements_compared: checker.elements,
        deterministic: checker.deterministic,
        layers,
        parity_rows: checker.rows,
    })
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    warmup_per_process: usize,
    samples_per_process: usize,
    on_ac_power: bool,
    median_of: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V5b.gdn_decode_layer_us")]
    gdn_decode_layer_us: f64,
    #[serde(rename = "V5b.gdn.state_rel_l2_156")]
    state_rel_l2_156: f64,
    #[serde(rename = "V5b.gdn.state_step_worst_rel_l2")]
    state_step_worst_rel_l2: f64,
    #[serde(rename = "V5b.gdn.block_worst_rel_l2_vs_cpu")]
    block_worst_rel_l2_vs_cpu: f64,
    #[serde(rename = "V5b.gdn.block_worst_rel_l2_vs_mlx")]
    block_worst_rel_l2_vs_mlx: f64,
    #[serde(rename = "V5b.gdn.comparisons")]
    comparisons: usize,
    #[serde(rename = "V5b.gdn.elements_compared")]
    elements_compared: usize,
    #[serde(rename = "V5b.gdn.determinism_bit_identical")]
    determinism_bit_identical: bool,
}

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    dumps: String,
    device: String,
    pass: bool,
    protocol: ProtocolInfo,
    layers: Vec<LayerSummary>,
    metrics: Metrics,
    runs: Vec<RunSummary>,
}

#[derive(Debug, Serialize)]
struct RatchetMetric {
    name: String,
    file: String,
    kind: String,
    path: Vec<String>,
    direction: String,
    best: f64,
    eps: f64,
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<RatchetMetric>,
}

fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V5B_REPETITION")?
        .parse::<usize>()
        .context("invalid V5b repetition")?;
    let output = PathBuf::from(
        std::env::var_os("LLMH_V5B_CHILD_ARTIFACT").context("missing V5b child artifact")?,
    );
    let measurement = main_test(repetition)?;
    harness::write_json(&output, &measurement)?;
    Ok(())
}

fn run_parent() -> Result<()> {
    let executable = std::env::current_exe().context("locate V5b test executable")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let path = temporary.join(format!("llmh-v5b-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&path);
        let output = Command::new(&executable)
            .arg("v5b_gdn_block_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V5B_CHILD", "1")
            .env("LLMH_V5B_REPETITION", repetition.to_string())
            .env("LLMH_V5B_CHILD_ARTIFACT", &path)
            .output()
            .with_context(|| format!("spawn V5b repetition {repetition}"))?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "V5b repetition {repetition} failed"
        );
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let measurement: RunMeasurement = serde_json::from_slice(&bytes)?;
        std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
        ensure!(measurement.repetition == repetition && measurement.pass);
        runs.push(measurement);
    }

    let decode_us = median(
        &runs
            .iter()
            .map(|run| run.gdn_decode_layer_us)
            .collect::<Vec<_>>(),
    );
    let state156 = runs
        .iter()
        .map(|run| run.state_rel_l2_156)
        .fold(0.0f64, f64::max);
    let state_step = runs
        .iter()
        .map(|run| run.state_step_worst_rel_l2)
        .fold(0.0f64, f64::max);
    let block_cpu = runs
        .iter()
        .map(|run| run.block_worst_rel_l2_vs_cpu)
        .fold(0.0f64, f64::max);
    let block_mlx = runs
        .iter()
        .map(|run| run.block_worst_rel_l2_vs_mlx)
        .fold(0.0f64, f64::max);
    let deterministic = runs.iter().all(|run| run.deterministic);
    let parity_rows = runs[0].parity_rows.clone();
    let pass = runs.iter().all(|run| run.pass)
        && harness::all_pass(&parity_rows)
        && deterministic
        && state156 <= STATE_FINAL_LIMIT
        && block_cpu <= BLOCK_CPU_LIMIT
        && block_mlx <= MLX_LIMIT;
    let on_ac = Command::new("pmset")
        .args(["-g", "batt"])
        .output()
        .ok()
        .map(|out| String::from_utf8_lossy(&out.stdout).contains("AC Power"))
        .unwrap_or(false);
    let ctx = MetalContext::new()?;
    let pack_dir = pack_path()?;
    let bench_rel = repo_relative(&artifact("bench_V5b.json"));
    let bench = BenchArtifact {
        test: "v5b_gdn_block".to_string(),
        pack: repo_relative(&pack_dir),
        dumps: repo_relative(&dumps_path()?),
        device: ctx.device.name().to_string(),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            warmup_per_process: BENCH_WARMUP,
            samples_per_process: BENCH_SAMPLES,
            on_ac_power: on_ac,
            median_of: vec!["metrics.V5b.gdn_decode_layer_us".to_string()],
        },
        layers: runs[0].layers.clone(),
        metrics: Metrics {
            gdn_decode_layer_us: decode_us,
            state_rel_l2_156: state156,
            state_step_worst_rel_l2: state_step,
            block_worst_rel_l2_vs_cpu: block_cpu,
            block_worst_rel_l2_vs_mlx: block_mlx,
            comparisons: parity_rows.len(),
            elements_compared: runs[0].elements_compared,
            determinism_bit_identical: deterministic,
        },
        runs: runs.iter().map(RunSummary::from).collect(),
    };
    harness::write_json(artifact("bench_V5b.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V5b.json"),
        &CompareArtifact {
            test: "v5b_gdn_block".to_string(),
            pass,
            rows: parity_rows,
        },
    )?;
    harness::write_json(
        artifact("ratchet_pending/V5b.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V5b.gdn_decode_layer_us".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V5b.gdn_decode_layer_us".to_string()],
                    direction: "min".to_string(),
                    best: decode_us,
                    eps: 0.0,
                },
                RatchetMetric {
                    name: "V5b.gdn.state_rel_l2_156".to_string(),
                    file: bench_rel,
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V5b.gdn.state_rel_l2_156".to_string(),
                    ],
                    direction: "min".to_string(),
                    best: state156,
                    eps: 0.0,
                },
            ],
        },
    )?;
    println!(
        "=== V5b gate (N={RUN_REPETITIONS} processos, mediana) ===\n\
         30 camadas × 156 passos; state156={state156:.6e} (lim {STATE_FINAL_LIMIT:.1e})\n\
         bloco×CPU={block_cpu:.6e} (lim {BLOCK_CPU_LIMIT:.1e}); bloco×MLX={block_mlx:.6e} (lim {MLX_LIMIT:.1e})\n\
         decode={decode_us:.3} µs/camada; AC={on_ac}; determinismo={deterministic}; comparações={}",
        runs[0].parity_rows.len()
    );
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V5b.json").display(),
        artifact("bench_V5b.json").display(),
        artifact("ratchet_pending/V5b.json").display()
    );
    ensure!(pass, "V5b gate failed parity or determinism");
    println!("V5b gate: PASS");
    Ok(())
}

#[test]
#[ignore = "requires aligned pack, GPU and v2 dumps; run under lockf with --ignored"]
fn v5b_gdn_block_gate() {
    let result = if std::env::var_os("LLMH_V5B_CHILD").is_some() {
        run_child()
    } else {
        run_parent()
    };
    if let Err(error) = result {
        panic!("V5b gate FAIL: {error:#}");
    }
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
