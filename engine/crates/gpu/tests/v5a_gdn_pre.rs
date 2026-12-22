//! Gate V5a — GDN causal conv1d, split + L2 norm and scalar gates.
//!
//! The ignored gate uses only LLMH_PACK and LLMH_DUMPS. P3 GDN inputs are
//! reconstructed from the public layer-in dumps with the approved CPU hc_read
//! oracle; no temporary MLX capture is required. Projections are evaluated once
//! by qk::forward at width 156, then the V5a GPU chain advances the convolution
//! state one row at a time for 156 steps on layers 0 and 12.
//!
//! Non-ignored tests cover synthetic widths 1..=4, determinism and bad shapes.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, PipelineCache, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_elem;
use gpu::k_gdn::{self, MAX_ROWS, conv1d, gates, split_l2norm};
use gpu::pack::{GpuPack, GpuTensor};
use harness_io::npy::read_npy_f32;
use loader::{DType, Pack};
use model::gdn::emu_stages as oracle;
use model::gdn::{
    GDN_CONV_DIM, GDN_CONV_KERNEL, GDN_CONV_STATE_LEN, GDN_HIDDEN, GDN_KEY_DIM, GDN_VALUE_DIM,
    GDN_VALUE_HEADS,
};
use model::hc::{HcWeights, hc_read};
use model::mlx_emu::{emu, qk};
use objc2::Message;
use objc2_metal::MTLDevice;
use serde::Serialize;

const P3_ROWS: usize = 156;
const REAL_LAYERS: [usize; 2] = [0, 12];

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

#[derive(Clone, Copy)]
struct Weights<'a> {
    conv: &'a GpuTensor,
    a_log: &'a GpuTensor,
    dt_bias: &'a GpuTensor,
}

struct PreBuffers {
    qkv: BufView,
    state: BufView,
    conv: BufView,
    activated: BufView,
    q_l2: BufView,
    q: BufView,
    k: BufView,
    v: BufView,
    a: BufView,
    b: BufView,
    g: BufView,
    beta: BufView,
    a_plus: BufView,
    softplus: BufView,
}

impl PreBuffers {
    fn new(arena: &mut Arena, rows: usize) -> Result<Self> {
        Ok(Self {
            qkv: arena.alloc_f32(rows * GDN_CONV_DIM)?,
            state: arena.alloc_f32(GDN_CONV_STATE_LEN)?,
            conv: arena.alloc_f32(rows * GDN_CONV_DIM)?,
            activated: arena.alloc_f32(rows * GDN_CONV_DIM)?,
            q_l2: arena.alloc_f32(rows * GDN_KEY_DIM)?,
            q: arena.alloc_f32(rows * GDN_KEY_DIM)?,
            k: arena.alloc_f32(rows * GDN_KEY_DIM)?,
            v: arena.alloc_f32(rows * GDN_VALUE_DIM)?,
            a: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
            b: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
            g: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
            beta: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
            a_plus: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
            softplus: arena.alloc_f32(rows * GDN_VALUE_HEADS)?,
        })
    }
}

fn dispatch_pre(rec: &mut Recorder<'_>, buffers: &PreBuffers, weights: Weights<'_>) -> Result<()> {
    conv1d(
        rec,
        &buffers.qkv,
        weights.conv,
        &buffers.state,
        &buffers.conv,
    )?;
    k_elem::silu(rec, &buffers.conv, &buffers.activated)?;
    split_l2norm(
        rec,
        &buffers.activated,
        &buffers.q_l2,
        &buffers.q,
        &buffers.k,
        &buffers.v,
    )?;
    gates(
        rec,
        &buffers.a,
        &buffers.b,
        weights.a_log,
        weights.dt_bias,
        &buffers.g,
        &buffers.beta,
        &buffers.a_plus,
        &buffers.softplus,
    )
}

struct OraclePre {
    conv: Vec<f32>,
    activated: Vec<f32>,
    q_l2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    a_plus: Vec<f32>,
    softplus: Vec<f32>,
}

fn oracle_pre(
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    rows: usize,
    conv_weight: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
) -> OraclePre {
    let conv = oracle::conv1d(qkv, rows, conv_weight, state);
    let activated: Vec<f32> = conv.iter().map(|value| emu::silu_bf16(*value)).collect();
    let (q_l2, q, k, v) = oracle::split_l2norm(&activated, rows);
    let (g, beta, a_plus, softplus) = oracle::gates(a, b, a_log, dt_bias);
    OraclePre {
        conv,
        activated,
        q_l2,
        q,
        k,
        v,
        g,
        beta,
        a_plus,
        softplus,
    }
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
            for (index, (expected, actual)) in reference
                .iter()
                .zip(candidate)
                .enumerate()
                .filter(|(_, (expected, actual))| {
                    harness::bf16_bits(**expected) != harness::bf16_bits(**actual)
                })
                .take(4)
            {
                eprintln!(
                    "MISMATCH {test}/{tensor}[{index}]: expected={expected:.9e} ({:#010x}) actual={actual:.9e} ({:#010x})",
                    expected.to_bits(),
                    actual.to_bits()
                );
            }
        }
        self.elements += reference.len();
        self.rows.push(row);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_pre(
        &mut self,
        test: &str,
        expected: &OraclePre,
        expected_state: &[f32],
        actual: &PreBuffers,
    ) {
        self.record(
            Tier::T0,
            test,
            "conv1d",
            &expected.conv,
            actual.conv.as_f32(),
        );
        self.record(
            Tier::T0,
            test,
            "conv_state",
            expected_state,
            actual.state.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "conv_silu",
            &expected.activated,
            actual.activated.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "q_l2",
            &expected.q_l2,
            actual.q_l2.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "q",
            &expected.q,
            actual.q.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "k",
            &expected.k,
            actual.k.as_f32(),
        );
        self.record(Tier::T0, test, "v", &expected.v, actual.v.as_f32());
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "g",
            &expected.g,
            actual.g.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "beta",
            &expected.beta,
            actual.beta.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "a_plus_dt",
            &expected.a_plus,
            actual.a_plus.as_f32(),
        );
        self.record(
            Tier::T1_TRANSCENDENTAL,
            test,
            "softplus",
            &expected.softplus,
            actual.softplus.as_f32(),
        );
    }
}

fn snapshot(buffers: &PreBuffers) -> Vec<u32> {
    [
        &buffers.state,
        &buffers.conv,
        &buffers.activated,
        &buffers.q_l2,
        &buffers.q,
        &buffers.k,
        &buffers.v,
        &buffers.g,
        &buffers.beta,
        &buffers.a_plus,
        &buffers.softplus,
    ]
    .into_iter()
    .flat_map(|view| {
        view.as_f32()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    })
    .collect()
}

fn combined_pipelines(ctx: &MetalContext) -> Result<PipelineCache> {
    let source = format!("{}\n{}", k_elem::KERNEL_SOURCE, k_gdn::KERNEL_SOURCE);
    PipelineCache::new(ctx, &source)
}

fn run_synthetic_width(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    rows: usize,
    checker: &mut Checker,
) -> Result<()> {
    let mut arena = Arena::new(&ctx.device);
    let mut rng = Rng(0x05A0_0000u32.wrapping_add(rows as u32));
    let qkv = rng.values(rows * GDN_CONV_DIM, 2.0);
    let initial_state = rng.values(GDN_CONV_STATE_LEN, 1.0);
    let a = rng.values(rows * GDN_VALUE_HEADS, 5.0);
    let b = rng.values(rows * GDN_VALUE_HEADS, 7.0);
    let conv_values = rng.values(GDN_CONV_DIM * GDN_CONV_KERNEL, 0.5);
    let a_log_values = rng.values(GDN_VALUE_HEADS, 2.0);
    let dt_bias_values = rng.values(GDN_VALUE_HEADS, 1.0);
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
    let weights = Weights {
        conv: &conv_weight,
        a_log: &a_log,
        dt_bias: &dt_bias,
    };
    let conv_cpu = tensor_to_f32(&conv_weight);
    let a_log_cpu = tensor_to_f32(&a_log);
    let dt_bias_cpu = tensor_to_f32(&dt_bias);

    let mut buffers = PreBuffers::new(&mut arena, rows)?;
    buffers.qkv.fill_f32(&qkv);
    buffers.state.fill_f32(&initial_state);
    buffers.a.fill_f32(&a);
    buffers.b.fill_f32(&b);
    let mut recorder = Recorder::new(ctx, pipelines);
    recorder.begin_step()?;
    dispatch_pre(&mut recorder, &buffers, weights)?;
    recorder.commit_and_wait()?;
    let first = snapshot(&buffers);

    let mut expected_state = initial_state.clone();
    let expected = oracle_pre(
        &qkv,
        &a,
        &b,
        rows,
        &conv_cpu,
        &a_log_cpu,
        &dt_bias_cpu,
        &mut expected_state,
    );
    let test = format!("V5a.synthetic.rows_{rows}");
    checker.record_pre(&test, &expected, &expected_state, &buffers);

    // Replaying from the same initial state must reproduce every f32 bit.
    buffers.state.fill_f32(&initial_state);
    recorder.begin_step()?;
    dispatch_pre(&mut recorder, &buffers, weights)?;
    recorder.commit_and_wait()?;
    let second = snapshot(&buffers);
    let identical = first == second;
    checker.deterministic &= identical;
    println!(
        "{{\"test\":\"{test}.determinism\",\"values\":{},\"bit_identical\":{identical},\"pass\":{identical}}}",
        first.len()
    );
    ensure!(identical, "{test}: two executions were not bit-identical");
    Ok(())
}

fn run_synthetic(ctx: &MetalContext, checker: &mut Checker) -> Result<CaseSummary> {
    let start = checker.rows.len();
    let start_elements = checker.elements;
    let pipelines = combined_pipelines(ctx)?;
    for rows in 1..=MAX_ROWS {
        run_synthetic_width(ctx, &pipelines, rows, checker)?;
    }
    Ok(summarize(
        "synthetic_widths_1_to_4",
        &checker.rows[start..],
        checker.elements - start_elements,
    ))
}

fn read_p3_layer_input(dumps: &Path, layer: usize) -> Result<Vec<f32>> {
    let path = dumps
        .join("P3")
        .join(format!("layer_{layer:02}_prefill_layer_in.npy"));
    let (values, shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape == [P3_ROWS, 4 * GDN_HIDDEN],
        "{} has shape {:?}, expected [{P3_ROWS}, {}]",
        path.display(),
        shape,
        4 * GDN_HIDDEN
    );
    Ok(values)
}

fn run_real_layer(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    pack: &GpuPack,
    cpu_pack: &Pack,
    dumps: &Path,
    layer: usize,
    checker: &mut Checker,
) -> Result<CaseSummary> {
    let start = checker.rows.len();
    let start_elements = checker.elements;
    let layer_input = read_p3_layer_input(dumps, layer)?;
    let hc = HcWeights::load(cpu_pack, layer, "attn")?;
    let (gdn_input, _) = hc_read(&hc, &layer_input, P3_ROWS)?;
    let prefix = format!("language_model.model.layers.{layer}.linear_attn");
    let qkv_mat = qk::QMat::from_pack(cpu_pack, &format!("{prefix}.in_proj_qkv"))?;
    let a_mat = qk::QMat::from_pack(cpu_pack, &format!("{prefix}.in_proj_a"))?;
    let b_mat = qk::QMat::from_pack(cpu_pack, &format!("{prefix}.in_proj_b"))?;
    println!("V5a P3 layer {layer}: CPU projections for {P3_ROWS} rows");
    let qkv = qk::forward(&qkv_mat, &gdn_input, P3_ROWS);
    let a = qk::forward(&a_mat, &gdn_input, P3_ROWS);
    let b = qk::forward(&b_mat, &gdn_input, P3_ROWS);

    let conv_weight = pack
        .tensor(&format!("{prefix}.conv1d.weight"))
        .with_context(|| format!("missing {prefix}.conv1d.weight"))?;
    let a_log = pack
        .tensor(&format!("{prefix}.A_log"))
        .with_context(|| format!("missing {prefix}.A_log"))?;
    let dt_bias = pack
        .tensor(&format!("{prefix}.dt_bias"))
        .with_context(|| format!("missing {prefix}.dt_bias"))?;
    let conv_cpu = tensor_to_f32(conv_weight);
    let a_log_cpu = tensor_to_f32(a_log);
    let dt_bias_cpu = tensor_to_f32(dt_bias);
    let weights = Weights {
        conv: conv_weight,
        a_log,
        dt_bias,
    };

    let mut arena = Arena::new(&ctx.device);
    let mut buffers = PreBuffers::new(&mut arena, 1)?;
    buffers.state.fill_f32(&vec![0.0; GDN_CONV_STATE_LEN]);
    let mut expected_state = vec![0.0; GDN_CONV_STATE_LEN];
    let mut recorder = Recorder::new(ctx, pipelines);

    for step in 0..P3_ROWS {
        let qkv_row = &qkv[step * GDN_CONV_DIM..(step + 1) * GDN_CONV_DIM];
        let a_row = &a[step * GDN_VALUE_HEADS..(step + 1) * GDN_VALUE_HEADS];
        let b_row = &b[step * GDN_VALUE_HEADS..(step + 1) * GDN_VALUE_HEADS];
        buffers.qkv.fill_f32(qkv_row);
        buffers.a.fill_f32(a_row);
        buffers.b.fill_f32(b_row);

        recorder.begin_step()?;
        dispatch_pre(&mut recorder, &buffers, weights)?;
        recorder.commit_and_wait()?;
        let expected = oracle_pre(
            qkv_row,
            a_row,
            b_row,
            1,
            &conv_cpu,
            &a_log_cpu,
            &dt_bias_cpu,
            &mut expected_state,
        );
        checker.record_pre(
            &format!("V5a.p3.layer_{layer:02}.step_{step:03}"),
            &expected,
            &expected_state,
            &buffers,
        );
    }
    println!("V5a P3 layer {layer}: {P3_ROWS} chained steps complete");
    Ok(summarize(
        &format!("p3_layer_{layer:02}_156_steps"),
        &checker.rows[start..],
        checker.elements - start_elements,
    ))
}

#[derive(Debug, Serialize)]
struct CaseSummary {
    case: String,
    comparisons: usize,
    elements: usize,
    worst_mismatch_frac: f64,
    max_ulp_bf16: u32,
    worst_rel_l2: f64,
    worst_max_abs: f64,
    pass: bool,
}

fn summarize(case: &str, rows: &[ParityRow], elements: usize) -> CaseSummary {
    CaseSummary {
        case: case.to_string(),
        comparisons: rows.len(),
        elements,
        worst_mismatch_frac: rows.iter().map(|row| row.mismatch_frac).fold(0.0, f64::max),
        max_ulp_bf16: rows.iter().map(|row| row.max_ulp_bf16).max().unwrap_or(0),
        worst_rel_l2: rows.iter().map(|row| row.rel_l2).fold(0.0, f64::max),
        worst_max_abs: rows.iter().map(|row| row.max_abs).fold(0.0, f64::max),
        pass: !rows.is_empty() && rows.iter().all(|row| row.pass),
    }
}

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    dumps: String,
    device: String,
    pass: bool,
    protocol: String,
    cases: Vec<CaseSummary>,
    metrics: Metrics,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V5a.comparisons")]
    comparisons: usize,
    #[serde(rename = "V5a.elements_compared")]
    elements_compared: usize,
    #[serde(rename = "V5a.real_chained_steps")]
    real_chained_steps: usize,
    #[serde(rename = "V5a.worst_mismatch_frac")]
    worst_mismatch_frac: f64,
    #[serde(rename = "V5a.max_ulp_bf16")]
    max_ulp_bf16: u32,
    #[serde(rename = "V5a.determinism_bit_identical")]
    determinism_bit_identical: bool,
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<serde_json::Value>,
}

fn run_gate() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(pack_dir.exists(), "pack not found: {}", pack_dir.display());
    ensure!(dumps.exists(), "dumps not found: {}", dumps.display());
    println!("=== V5a gate ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());

    let ctx = MetalContext::new()?;
    println!(
        "device: {} (maxBufferLength {} B)",
        ctx.device.name(),
        ctx.device.maxBufferLength()
    );
    let pipelines = combined_pipelines(&ctx)?;
    let mut checker = Checker::new();
    let mut cases = vec![run_synthetic(&ctx, &mut checker)?];
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    for layer in REAL_LAYERS {
        cases.push(run_real_layer(
            &ctx,
            &pipelines,
            &pack,
            &cpu_pack,
            &dumps,
            layer,
            &mut checker,
        )?);
    }

    let parity_ok = harness::all_pass(&checker.rows);
    let pass = parity_ok && checker.deterministic && cases.iter().all(|case| case.pass);
    let worst_mismatch = checker
        .rows
        .iter()
        .map(|row| row.mismatch_frac)
        .fold(0.0, f64::max);
    let max_ulp = checker
        .rows
        .iter()
        .map(|row| row.max_ulp_bf16)
        .max()
        .unwrap_or(0);
    let bench = BenchArtifact {
        test: "v5a_gdn_pre".to_string(),
        pack: repo_relative(&pack_dir),
        dumps: repo_relative(&dumps),
        device: ctx.device.name().to_string(),
        pass,
        protocol: "correctness only; no performance metric; widths 1..=4 plus P3 156-step chains on layers 0 and 12".to_string(),
        cases,
        metrics: Metrics {
            comparisons: checker.rows.len(),
            elements_compared: checker.elements,
            real_chained_steps: P3_ROWS * REAL_LAYERS.len(),
            worst_mismatch_frac: worst_mismatch,
            max_ulp_bf16: max_ulp,
            determinism_bit_identical: checker.deterministic,
        },
    };
    harness::write_json(artifact("bench_V5a.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V5a.json"),
        &CompareArtifact {
            test: "v5a_gdn_pre".to_string(),
            pass,
            rows: checker.rows.clone(),
        },
    )?;
    harness::write_json(
        artifact("ratchet_pending/V5a.json"),
        &RatchetPending { metrics: vec![] },
    )?;

    for row in checker.rows.iter().filter(|row| !row.pass).take(20) {
        eprintln!(
            "FAILED {}/{}: mismatch={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e}",
            row.test, row.tensor, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.max_abs
        );
    }
    println!(
        "vereditos: {} comparações, {} elementos, worst mismatch_frac={worst_mismatch:.3e}, max_ulp_bf16={max_ulp}, determinismo={}",
        checker.rows.len(),
        checker.elements,
        checker.deterministic
    );
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V5a.json").display(),
        artifact("bench_V5a.json").display(),
        artifact("ratchet_pending/V5a.json").display()
    );
    ensure!(pass, "V5a gate failed parity or determinism");
    println!(
        "V5a gate: PASS ({} comparações, {} passos P3 encadeados, determinismo=true)",
        checker.rows.len(),
        P3_ROWS * REAL_LAYERS.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires aligned pack, GPU and v2 dumps; run under lockf with --ignored"]
fn v5a_gdn_pre_gate() {
    if let Err(error) = run_gate() {
        panic!("V5a gate FAIL: {error:#}");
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
        panic!("V5a synthetic FAIL: {error:#}");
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
    let pipelines = k_gdn::pipeline_cache(&ctx)?;
    let mut recorder = Recorder::new(&ctx, &pipelines);
    let mut arena = Arena::new(&ctx.device);
    let qkv = arena.alloc_f32(GDN_CONV_DIM)?;
    let state = arena.alloc_f32(GDN_CONV_STATE_LEN)?;
    let out = arena.alloc_f32(GDN_CONV_DIM)?;
    let short = arena.alloc_f32(GDN_CONV_DIM - 1)?;
    let weight = synthetic_bf16(
        &mut arena,
        "valid.conv.weight",
        &vec![0.0; GDN_CONV_DIM * GDN_CONV_KERNEL],
        vec![GDN_CONV_DIM, GDN_CONV_KERNEL, 1],
    )?;
    assert!(conv1d(&mut recorder, &short, &weight, &state, &out).is_err());
    assert!(conv1d(&mut recorder, &qkv, &weight, &state, &short).is_err());

    let q_l2 = arena.alloc_f32(GDN_KEY_DIM)?;
    let q = arena.alloc_f32(GDN_KEY_DIM)?;
    let k = arena.alloc_f32(GDN_KEY_DIM)?;
    let _v = arena.alloc_f32(GDN_VALUE_DIM)?;
    let bad_v = arena.alloc_f32(GDN_VALUE_DIM - 1)?;
    assert!(split_l2norm(&mut recorder, &qkv, &q_l2, &q, &k, &bad_v).is_err());

    let a = arena.alloc_f32(GDN_VALUE_HEADS)?;
    let b = arena.alloc_f32(GDN_VALUE_HEADS)?;
    let gate_out = arena.alloc_f32(GDN_VALUE_HEADS)?;
    let gate_short = arena.alloc_f32(GDN_VALUE_HEADS - 1)?;
    let a_log = synthetic_bf16(
        &mut arena,
        "valid.A_log",
        &vec![0.0; GDN_VALUE_HEADS],
        vec![GDN_VALUE_HEADS],
    )?;
    let dt_bias = synthetic_bf16(
        &mut arena,
        "valid.dt_bias",
        &vec![0.0; GDN_VALUE_HEADS],
        vec![GDN_VALUE_HEADS],
    )?;
    assert!(
        gates(
            &mut recorder,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &gate_short,
            &gate_out,
            &gate_out,
            &gate_out,
        )
        .is_err()
    );

    let too_many = arena.alloc_f32((MAX_ROWS + 1) * GDN_VALUE_HEADS)?;
    let wide_b = arena.alloc_f32((MAX_ROWS + 1) * GDN_VALUE_HEADS)?;
    assert!(
        gates(
            &mut recorder,
            &too_many,
            &wide_b,
            &a_log,
            &dt_bias,
            &too_many,
            &too_many,
            &too_many,
            &too_many,
        )
        .is_err()
    );
    Ok(())
}
