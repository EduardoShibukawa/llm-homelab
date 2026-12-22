//! V6 gate: PLE GPU block with exact CPU n-gram/sidecar gather.
//!
//! Non-ignored tests exercise the new gate/convolution kernels on synthetic
//! rows 1/2/4, determinism and shape errors. The ignored gate uses the aligned
//! pack and v2 dumps for P1/P2/P3, checks block and MLX parity, chains all 156
//! P3 rows, verifies snapshot/restore, and measures decode in three processes.

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, PipelineCache, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::blk_ple::{self, PleBlock, PleForward, PleSnapshot};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::pack::GpuTensor;
use gpu::{GpuPack, k_elem};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::{DType, Pack};
use model::mlx_emu::emu;
use model::ple::{
    PLE_CONV_KERNEL, PLE_CONV_STATE_LEN, PLE_FLAT, PLE_HIDDEN, PLE_STREAMS, PleLayer,
};
use model::precision::{Precision, round_bf16};
use objc2::Message;
use objc2_metal::MTLDevice;
use serde::{Deserialize, Serialize};

const P3_ROWS: usize = 156;
const BLOCK_REL_L2_LIMIT: f64 = 2e-3;
const MLX_REL_L2_LIMIT: f64 = 1e-2;
const STATE_STEP_LIMIT: f64 = 1e-5;
const STATE_FINAL_LIMIT: f64 = 1e-4;
const RUN_REPETITIONS: usize = 3;
const BENCH_WARMUP: usize = 2;
const BENCH_REPS: usize = 7;
const CHILD_ENV: &str = "LLMH_V6_CHILD";
const REPETITION_ENV: &str = "LLMH_V6_REPETITION";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V6_CHILD_ARTIFACT";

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

fn read_ids(path: impl AsRef<Path>) -> Result<Vec<u32>> {
    let (ids, _) = read_npy_i64(path)?;
    ids.into_iter()
        .map(|id| u32::try_from(id).context("token id does not fit u32"))
        .collect()
}

fn read_tensor(path: impl AsRef<Path>, shape: &[usize]) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let (values, actual) = read_npy_f32(path)?;
    ensure!(
        actual == shape,
        "{} has shape {:?}, expected {shape:?}",
        path.display(),
        actual
    );
    Ok(values)
}

fn read_rows(path: impl AsRef<Path>, shape: &[usize]) -> Result<Vec<i64>> {
    let path = path.as_ref();
    let (values, actual) = read_npy_i64(path)?;
    ensure!(
        actual == shape,
        "{} has shape {:?}, expected {shape:?}",
        path.display(),
        actual
    );
    Ok(values)
}

fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median needs samples");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite samples"));
    sorted[sorted.len() / 2]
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
        bf(((self.next() as i32 as f32) / 2_147_483_648.0) * scale)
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

#[derive(Default)]
struct Checker {
    rows: Vec<ParityRow>,
    deterministic: bool,
    worst_block_rel_l2: f64,
    worst_mlx_rel_l2: f64,
    worst_state_rel_l2: f64,
}

impl Checker {
    fn new() -> Self {
        Self {
            deterministic: true,
            ..Self::default()
        }
    }

    fn push(&mut self, row: ParityRow) -> ParityRow {
        println!(
            "{}",
            serde_json::to_string(&row).expect("serialize parity row")
        );
        if !row.pass {
            eprintln!(
                "FAILED {}/{}: mismatch={:.3e} ulp={} rel_l2={:.3e} max_abs={:.3e}",
                row.test, row.tensor, row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.max_abs
            );
        }
        self.rows.push(row.clone());
        row
    }

    fn record(
        &mut self,
        tier: Tier,
        test: &str,
        tensor: &str,
        reference: &[f32],
        candidate: &[f32],
    ) -> ParityRow {
        let row = compare(tier, test, tensor, reference, candidate);
        if tier.kind == gpu::harness::TierKind::State {
            self.worst_state_rel_l2 = self.worst_state_rel_l2.max(row.rel_l2);
        }
        self.push(row)
    }

    fn record_limit(
        &mut self,
        tier: &str,
        test: &str,
        tensor: &str,
        reference: &[f32],
        candidate: &[f32],
        limit: f64,
    ) -> ParityRow {
        let measured = harness::metrics(reference, candidate);
        let row = ParityRow {
            test: test.to_string(),
            tensor: tensor.to_string(),
            tier: tier.to_string(),
            mismatch_frac: measured.mismatch_frac,
            max_ulp_bf16: measured.max_ulp_bf16,
            rel_l2: measured.rel_l2,
            max_abs: measured.max_abs,
            pass: measured.rel_l2 <= limit,
        };
        match tier {
            "block" => self.worst_block_rel_l2 = self.worst_block_rel_l2.max(row.rel_l2),
            "MLX" => self.worst_mlx_rel_l2 = self.worst_mlx_rel_l2.max(row.rel_l2),
            _ => {}
        }
        self.push(row)
    }

    fn record_rows(&mut self, test: &str, tensor: &str, reference: &[i64], candidate: &[i64]) {
        assert_eq!(reference.len(), candidate.len());
        let differences = reference
            .iter()
            .zip(candidate)
            .filter(|(a, b)| a != b)
            .count();
        let max_abs = reference
            .iter()
            .zip(candidate)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .fold(0.0f64, f64::max);
        self.push(ParityRow {
            test: test.to_string(),
            tensor: tensor.to_string(),
            tier: "T0".to_string(),
            mismatch_frac: differences as f64 / reference.len() as f64,
            max_ulp_bf16: if differences == 0 { 0 } else { u32::MAX },
            rel_l2: if differences == 0 { 0.0 } else { f64::INFINITY },
            max_abs,
            pass: differences == 0,
        });
    }

    fn determinism(&mut self, test: &str, first: &[u32], second: &[u32]) -> Result<()> {
        let identical = first == second;
        self.deterministic &= identical;
        println!(
            "{{\"test\":\"{test}\",\"values\":{},\"bit_identical\":{identical},\"pass\":{identical}}}",
            first.len()
        );
        ensure!(identical, "{test}: executions differ bitwise");
        Ok(())
    }
}

fn synthetic_gate_reference(
    key: &[f32],
    query: &[f32],
    value: &[f32],
    rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let divisor = blk_ple::gate_divisor();
    let floor = blk_ple::gate_floor();
    let mut gates = vec![0.0; rows * PLE_STREAMS];
    let mut gated = vec![0.0; rows * PLE_FLAT];
    for row in 0..rows {
        for stream in 0..PLE_STREAMS {
            let start = row * PLE_FLAT + stream * PLE_HIDDEN;
            let products: Vec<f32> = key[start..start + PLE_HIDDEN]
                .iter()
                .zip(&query[start..start + PLE_HIDDEN])
                .map(|(&k, &q)| round_bf16(k * q))
                .collect();
            let raw = round_bf16(emu::sum_bf16_row_reduce(&products) / divisor);
            let magnitude = round_bf16(raw.abs().max(floor).sqrt());
            let sign = if raw > 0.0 {
                1.0
            } else if raw < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = round_bf16(magnitude * sign);
            gates[row * PLE_STREAMS + stream] = gate;
            let sigmoid = emu::sigmoid_bf16(gate);
            for column in 0..PLE_HIDDEN {
                gated[start + column] = round_bf16(value[row * PLE_HIDDEN + column] * sigmoid);
            }
        }
    }
    (gates, gated)
}

fn synthetic_conv_reference(
    normed: &[f32],
    weight: &[f32],
    rows: usize,
    state: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut window = state.to_vec();
    window.extend_from_slice(normed);
    let next = window[(window.len() / PLE_FLAT - PLE_CONV_STATE_LEN) * PLE_FLAT..].to_vec();
    let mut convolution = vec![0.0; rows * PLE_FLAT];
    let mut activated = vec![0.0; rows * PLE_FLAT];
    for row in 0..rows {
        for channel in 0..PLE_FLAT {
            let mut acc = 0.0f32;
            for tap in 0..PLE_CONV_KERNEL {
                acc += window[(row + tap * 3) * PLE_FLAT + channel]
                    * weight[channel * PLE_CONV_KERNEL + tap];
            }
            let index = row * PLE_FLAT + channel;
            convolution[index] = round_bf16(acc);
            activated[index] = emu::silu_bf16(convolution[index]);
        }
    }
    state.copy_from_slice(&next);
    (convolution, activated)
}

fn view_bits(views: &[&gpu::arena::BufView]) -> Vec<u32> {
    views
        .iter()
        .flat_map(|view| view.as_f32().iter().map(|value| value.to_bits()))
        .collect()
}

fn run_synthetic(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    checker: &mut Checker,
) -> Result<()> {
    for rows in [1usize, 2, 4] {
        let mut arena = Arena::new(&ctx.device);
        let mut rng = Rng(0x0600_0000 + rows as u32);
        let key = rng.values(rows * PLE_FLAT, 0.35);
        let query = rng.values(rows * PLE_FLAT, 0.35);
        let value = rng.values(rows * PLE_HIDDEN, 1.5);
        let normed = rng.values(rows * PLE_FLAT, 0.8);
        let initial_state = rng.values(PLE_CONV_STATE_LEN * PLE_FLAT, 0.4);
        let weight_values = rng.values(PLE_FLAT * PLE_CONV_KERNEL, 0.25);
        let weight = synthetic_bf16(
            &mut arena,
            "synthetic.ple.conv_weight",
            &weight_values,
            vec![PLE_FLAT, PLE_CONV_KERNEL, 1],
        )?;

        let mut key_gpu = arena.alloc_f32(key.len())?;
        key_gpu.fill_f32(&key);
        let mut query_gpu = arena.alloc_f32(query.len())?;
        query_gpu.fill_f32(&query);
        let mut value_gpu = arena.alloc_f32(value.len())?;
        value_gpu.fill_f32(&value);
        let mut normed_gpu = arena.alloc_f32(normed.len())?;
        normed_gpu.fill_f32(&normed);
        let mut state = arena.alloc_f32(initial_state.len())?;
        state.fill_f32(&initial_state);
        let gates = arena.alloc_f32(rows * PLE_STREAMS)?;
        let gated = arena.alloc_f32(rows * PLE_FLAT)?;
        let convolution = arena.alloc_f32(rows * PLE_FLAT)?;
        let activated = arena.alloc_f32(rows * PLE_FLAT)?;
        let output = arena.alloc_f32(rows * PLE_FLAT)?;
        let mut recorder = Recorder::new(ctx, pipelines);

        macro_rules! dispatch {
            () => {{
                recorder.begin_step()?;
                blk_ple::gate(
                    &mut recorder,
                    &key_gpu,
                    &query_gpu,
                    &value_gpu,
                    &gated,
                    &gates,
                )?;
                blk_ple::conv1d(&mut recorder, &normed_gpu, &weight, &state, &convolution)?;
                k_elem::silu(&mut recorder, &convolution, &activated)?;
                k_elem::add_rp(&mut recorder, &gated, &activated, &output)?;
                recorder.commit_and_wait()?;
            }};
        }
        dispatch!();
        let first = view_bits(&[&gates, &gated, &convolution, &activated, &output, &state]);

        let (expected_gates, expected_gated) = synthetic_gate_reference(&key, &query, &value, rows);
        let mut expected_state = initial_state.clone();
        let (expected_conv, expected_activated) =
            synthetic_conv_reference(&normed, &weight_values, rows, &mut expected_state);
        let expected_output: Vec<f32> = expected_gated
            .iter()
            .zip(&expected_activated)
            .map(|(&a, &b)| round_bf16(a + b))
            .collect();
        let test = format!("V6.synthetic.rows_{rows}");
        checker.record(
            Tier::T1_TRANSCENDENTAL,
            &test,
            "gates",
            &expected_gates,
            gates.as_f32(),
        );
        checker.record(
            Tier::T1_TRANSCENDENTAL,
            &test,
            "gated",
            &expected_gated,
            gated.as_f32(),
        );
        checker.record(
            Tier::T0,
            &test,
            "convolution",
            &expected_conv,
            convolution.as_f32(),
        );
        checker.record(
            Tier::T1_TRANSCENDENTAL,
            &test,
            "activated",
            &expected_activated,
            activated.as_f32(),
        );
        checker.record(
            Tier::T1_TRANSCENDENTAL,
            &test,
            "output",
            &expected_output,
            output.as_f32(),
        );
        checker.record(
            Tier::T0,
            &test,
            "conv_state",
            &expected_state,
            state.as_f32(),
        );

        state.fill_f32(&initial_state);
        dispatch!();
        let second = view_bits(&[&gates, &gated, &convolution, &activated, &output, &state]);
        checker.determinism(&format!("{test}.determinism"), &first, &second)?;
    }
    Ok(())
}

fn run_gpu(
    block: &mut PleBlock<'_>,
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    hidden_values: &[f32],
    ids: &[u32],
) -> Result<PleForward> {
    let mut hidden = arena.alloc_f32(hidden_values.len())?;
    hidden.fill_f32(hidden_values);
    recorder.begin_step()?;
    let forward = block.forward(recorder, arena, &hidden, ids)?;
    recorder.commit_and_wait()?;
    Ok(forward)
}

fn record_state(
    checker: &mut Checker,
    test: &str,
    cpu: &PleLayer<'_>,
    gpu: &PleBlock<'_>,
    limit: f64,
) {
    let snapshot = gpu.snapshot();
    checker.record(
        Tier::t2(limit),
        test,
        "conv_state",
        &cpu.state.conv,
        &snapshot.conv,
    );
}

fn run_correctness(
    ctx: &MetalContext,
    pipelines: &PipelineCache,
    checker: &mut Checker,
) -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let gpu_pack = GpuPack::open(ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;

    // P1 has ids but no PLE internals in the v2 capture. This expected vector
    // is the independently reviewed NumPy-reference result from S4a.
    let p1_ids = read_ids(dumps.join("P1/ids.npy"))?;
    let p1_expected = vec![
        6859134, 19245882, 28076495, 30402469, 45473891, 50280956, 60026288, 76926879, 88534154,
        97479650, 103450693, 111819513, 127198202, 136060796, 147061722, 152032497,
    ];
    let mut gpu = PleBlock::load(ctx, &gpu_pack, &cpu_pack, 1)?;
    let p1 = gpu.embedding(&p1_ids)?;
    checker.record_rows("V6.P1", "ple_rows", &p1_expected, &p1.rows);

    let p2_ids = read_ids(dumps.join("P2/ids.npy"))?;
    let p2_rows = p2_ids.len();
    let p2_hidden = read_tensor(
        dumps.join("P2/layer_01_prefill_ple_in.npy"),
        &[p2_rows, PLE_FLAT],
    )?;
    let p2_mlx_rows = read_rows(
        dumps.join("P2/layer_01_prefill_ple_rows.npy"),
        &[p2_rows, 16],
    )?;
    let p2_mlx_embedding = read_tensor(
        dumps.join("P2/layer_01_prefill_ple_emb.npy"),
        &[p2_rows, PLE_HIDDEN],
    )?;
    let p2_mlx_output = read_tensor(
        dumps.join("P2/layer_01_prefill_ple_out.npy"),
        &[p2_rows, PLE_FLAT],
    )?;
    let mut cpu = PleLayer::load_with_precision(&cpu_pack, 1, Precision::Bf16Emu)?;
    let p2_cpu = cpu.forward_with_intermediates(&p2_hidden, &p2_ids)?;
    let mut arena = Arena::new(&ctx.device);
    let mut recorder = Recorder::new(ctx, pipelines);
    let initial = gpu.snapshot();
    let p2_gpu = run_gpu(&mut gpu, &mut recorder, &mut arena, &p2_hidden, &p2_ids)?;
    checker.record_rows(
        "V6.P2.prefill",
        "ple_rows_vs_mlx",
        &p2_mlx_rows,
        &p2_gpu.rows,
    );
    checker.record(
        Tier::T0,
        "V6.P2.prefill",
        "ple_embedding_vs_cpu",
        &p2_cpu.embedding,
        p2_gpu.embedding.as_f32(),
    );
    checker.record(
        Tier::T0,
        "V6.P2.prefill",
        "ple_embedding_vs_mlx",
        &p2_mlx_embedding,
        p2_gpu.embedding.as_f32(),
    );
    checker.record_limit(
        "block",
        "V6.P2.prefill",
        "ple_out_vs_cpu_bf16emu",
        &p2_cpu.output,
        p2_gpu.output.as_f32(),
        BLOCK_REL_L2_LIMIT,
    );
    checker.record_limit(
        "MLX",
        "V6.P2.prefill",
        "ple_out_vs_mlx",
        &p2_mlx_output,
        p2_gpu.output.as_f32(),
        MLX_REL_L2_LIMIT,
    );
    record_state(checker, "V6.P2.prefill", &cpu, &gpu, STATE_STEP_LIMIT);
    let first_output = p2_gpu.output.as_f32().to_vec();
    let first_state = gpu.snapshot().conv;
    drop(p2_gpu);

    // A second run from the same checkpoint must be bit-identical.
    gpu.restore(&initial)?;
    arena.reset();
    let p2_second = run_gpu(&mut gpu, &mut recorder, &mut arena, &p2_hidden, &p2_ids)?;
    let second_output = p2_second.output.as_f32();
    let output_identical = first_output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        == second_output
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
    let state_identical = first_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        == gpu
            .snapshot()
            .conv
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
    checker.deterministic &= output_identical && state_identical;
    println!(
        "{{\"test\":\"V6.P2.prefill.determinism\",\"output_bit_identical\":{output_identical},\"state_bit_identical\":{state_identical},\"pass\":{}}}",
        output_identical && state_identical
    );
    ensure!(
        output_identical && state_identical,
        "P2 prefill is not deterministic"
    );
    drop(p2_second);
    let prefill_snapshot = gpu.snapshot();

    // Decode consumes the prefill history and all nine convolution state rows.
    let decode_ids = read_ids(dumps.join("P2/decode_ids.npy"))?;
    ensure!(decode_ids.len() == 1, "P2 decode must contain one id");
    let decode_hidden = read_tensor(dumps.join("P2/layer_01_decode_ple_in.npy"), &[1, PLE_FLAT])?;
    let decode_mlx_rows = read_rows(dumps.join("P2/layer_01_decode_ple_rows.npy"), &[1, 16])?;
    let decode_mlx_embedding = read_tensor(
        dumps.join("P2/layer_01_decode_ple_emb.npy"),
        &[1, PLE_HIDDEN],
    )?;
    let decode_mlx_output =
        read_tensor(dumps.join("P2/layer_01_decode_ple_out.npy"), &[1, PLE_FLAT])?;
    let decode_cpu = cpu.forward_with_intermediates(&decode_hidden, &decode_ids)?;
    arena.reset();
    let decode_gpu = run_gpu(
        &mut gpu,
        &mut recorder,
        &mut arena,
        &decode_hidden,
        &decode_ids,
    )?;
    checker.record_rows(
        "V6.P2.decode",
        "ple_rows_vs_mlx",
        &decode_mlx_rows,
        &decode_gpu.rows,
    );
    checker.record(
        Tier::T0,
        "V6.P2.decode",
        "ple_embedding_vs_cpu",
        &decode_cpu.embedding,
        decode_gpu.embedding.as_f32(),
    );
    checker.record(
        Tier::T0,
        "V6.P2.decode",
        "ple_embedding_vs_mlx",
        &decode_mlx_embedding,
        decode_gpu.embedding.as_f32(),
    );
    checker.record_limit(
        "block",
        "V6.P2.decode",
        "ple_out_vs_cpu_bf16emu",
        &decode_cpu.output,
        decode_gpu.output.as_f32(),
        BLOCK_REL_L2_LIMIT,
    );
    checker.record_limit(
        "MLX",
        "V6.P2.decode",
        "ple_out_vs_mlx",
        &decode_mlx_output,
        decode_gpu.output.as_f32(),
        MLX_REL_L2_LIMIT,
    );
    record_state(checker, "V6.P2.decode", &cpu, &gpu, STATE_STEP_LIMIT);
    ensure!(
        gpu.history() == cpu.state.history,
        "P2 decode history diverged"
    );
    let decode_first = view_bits(&[&decode_gpu.output]);
    let decode_first_state: Vec<u32> = gpu
        .snapshot()
        .conv
        .iter()
        .map(|value| value.to_bits())
        .collect();
    drop(decode_gpu);

    // Snapshot/restore must replay decode exactly, including Rust history.
    gpu.restore(&prefill_snapshot)?;
    arena.reset();
    let decode_second = run_gpu(
        &mut gpu,
        &mut recorder,
        &mut arena,
        &decode_hidden,
        &decode_ids,
    )?;
    let decode_second_bits = view_bits(&[&decode_second.output]);
    checker.determinism(
        "V6.P2.decode.snapshot_restore",
        &decode_first,
        &decode_second_bits,
    )?;
    let decode_second_state: Vec<u32> = gpu
        .snapshot()
        .conv
        .iter()
        .map(|value| value.to_bits())
        .collect();
    checker.determinism(
        "V6.P2.decode.state_snapshot_restore",
        &decode_first_state,
        &decode_second_state,
    )?;
    drop(decode_second);

    // P3: teacher-force the same public layer input through both implementations
    // one row at a time. This exercises decode dispatch, n-gram history and the
    // recurrent convolution state for all 156 steps, not a fresh-state shortcut.
    let p3_ids = read_ids(dumps.join("P3/ids.npy"))?;
    ensure!(p3_ids.len() == P3_ROWS, "P3 must have {P3_ROWS} ids");
    let p3_hidden = read_tensor(
        dumps.join("P3/layer_01_prefill_layer_in.npy"),
        &[P3_ROWS, PLE_FLAT],
    )?;
    let mut p3_cpu = PleLayer::load_with_precision(&cpu_pack, 1, Precision::Bf16Emu)?;
    let mut p3_gpu = PleBlock::load(ctx, &gpu_pack, &cpu_pack, 1)?;
    let mut p3_arena = Arena::new(&ctx.device);
    let mut p3_recorder = Recorder::new(ctx, pipelines);
    println!("V6 P3: starting {P3_ROWS} chained CPU/GPU steps");
    for step in 0..P3_ROWS {
        let hidden = &p3_hidden[step * PLE_FLAT..(step + 1) * PLE_FLAT];
        let ids = &p3_ids[step..step + 1];
        let expected = p3_cpu.forward_with_intermediates(hidden, ids)?;
        let actual = run_gpu(&mut p3_gpu, &mut p3_recorder, &mut p3_arena, hidden, ids)?;
        let test = format!("V6.P3.step_{step:03}");
        checker.record_rows(&test, "ple_rows_vs_cpu", &expected.rows, &actual.rows);
        checker.record_limit(
            "block",
            &test,
            "ple_out_vs_cpu_bf16emu",
            &expected.output,
            actual.output.as_f32(),
            BLOCK_REL_L2_LIMIT,
        );
        record_state(&mut *checker, &test, &p3_cpu, &p3_gpu, STATE_STEP_LIMIT);
        if step + 1 == P3_ROWS {
            record_state(
                checker,
                "V6.P3.after_156",
                &p3_cpu,
                &p3_gpu,
                STATE_FINAL_LIMIT,
            );
        }
        drop(actual);
        p3_arena.reset();
    }
    ensure!(
        p3_gpu.history() == p3_cpu.state.history,
        "P3 final n-gram history diverged"
    );
    println!("V6 P3: {P3_ROWS} chained steps complete");
    Ok(())
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct ChildMeasurement {
    repetition: usize,
    wall_samples_us: Vec<f64>,
    gpu_samples_us: Vec<f64>,
    wall_p50_us: f64,
    gpu_p50_us: f64,
    pass: bool,
}

fn decode_measurement(
    block: &mut PleBlock<'_>,
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    initial: &PleSnapshot,
    hidden: &[f32],
    ids: &[u32],
) -> Result<(f64, f64)> {
    block.restore(initial)?;
    arena.reset();
    let started = Instant::now();
    let forward = run_gpu(block, recorder, arena, hidden, ids)?;
    let wall_us = started.elapsed().as_secs_f64() * 1e6;
    let gpu_us = recorder
        .gpu_seconds()
        .context("decode command buffer has no GPU timestamps")?
        * 1e6;
    drop(forward);
    Ok((wall_us, gpu_us))
}

fn run_child() -> Result<()> {
    let repetition = std::env::var(REPETITION_ENV)
        .context("missing child repetition")?
        .parse::<usize>()
        .context("child repetition is not an integer")?;
    let output =
        PathBuf::from(std::env::var_os(CHILD_ARTIFACT_ENV).context("missing child artifact path")?);
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ctx = MetalContext::new()?;
    let pipelines = blk_ple::pipeline_cache(&ctx)?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let mut block = PleBlock::load(&ctx, &gpu_pack, &cpu_pack, 1)?;
    let ids = read_ids(dumps.join("P3/ids.npy"))?;
    let hidden = read_tensor(
        dumps.join("P3/layer_01_prefill_layer_in.npy"),
        &[P3_ROWS, PLE_FLAT],
    )?;
    let initial = block.snapshot();
    let mut arena = Arena::new(&ctx.device);
    let mut recorder = Recorder::new(&ctx, &pipelines);
    for _ in 0..BENCH_WARMUP {
        decode_measurement(
            &mut block,
            &mut recorder,
            &mut arena,
            &initial,
            &hidden[..PLE_FLAT],
            &ids[..1],
        )?;
    }
    let mut wall_samples_us = Vec::with_capacity(BENCH_REPS);
    let mut gpu_samples_us = Vec::with_capacity(BENCH_REPS);
    for _ in 0..BENCH_REPS {
        let (wall, gpu) = decode_measurement(
            &mut block,
            &mut recorder,
            &mut arena,
            &initial,
            &hidden[..PLE_FLAT],
            &ids[..1],
        )?;
        wall_samples_us.push(wall);
        gpu_samples_us.push(gpu);
    }
    let wall_p50_us = median(&wall_samples_us);
    let gpu_p50_us = median(&gpu_samples_us);
    let pass =
        wall_p50_us.is_finite() && gpu_p50_us.is_finite() && wall_p50_us > 0.0 && gpu_p50_us > 0.0;
    let measurement = ChildMeasurement {
        repetition,
        wall_samples_us,
        gpu_samples_us,
        wall_p50_us,
        gpu_p50_us,
        pass,
    };
    harness::write_json(&output, &measurement)?;
    println!(
        "V6 child {repetition}: wall={wall_p50_us:.2} us, GPU={gpu_p50_us:.2} us, pass={pass}"
    );
    Ok(())
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    warmups_per_process: usize,
    reps_per_process: usize,
    median_of: String,
    on_ac_power: bool,
    scope: String,
}

#[derive(Debug, Serialize)]
struct CorrectnessSummary {
    comparisons: usize,
    worst_block_rel_l2: f64,
    worst_mlx_rel_l2: f64,
    worst_state_rel_l2: f64,
    determinism_bit_identical: bool,
    p3_chained_steps: usize,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V6.ple_decode_us")]
    ple_decode_us: f64,
    #[serde(rename = "V6.ple_decode_gpu_us")]
    ple_decode_gpu_us: f64,
    #[serde(rename = "V6.ple_cpu_worst_rel_l2")]
    ple_cpu_worst_rel_l2: f64,
    #[serde(rename = "V6.ple_mlx_worst_rel_l2")]
    ple_mlx_worst_rel_l2: f64,
    #[serde(rename = "V6.ple_state_worst_rel_l2_156")]
    ple_state_worst_rel_l2_156: f64,
    #[serde(rename = "V6.determinism_bit_identical")]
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
    correctness: CorrectnessSummary,
    runs: Vec<ChildMeasurement>,
    metrics: Metrics,
}

#[derive(Debug, Serialize)]
struct RatchetPending {
    metrics: Vec<RatchetMetric>,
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

fn run_parent(ctx: &MetalContext, checker: Checker) -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let executable = std::env::current_exe().context("locate test executable")?;
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let path = std::env::temp_dir().join(format!("llmh-v6-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&path);
        let output = Command::new(&executable)
            .arg("v6_ple_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(REPETITION_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &path)
            .output()
            .with_context(|| format!("spawn V6 repetition {repetition}"))?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "V6 repetition {repetition} failed with {}",
            output.status
        );
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let measurement: ChildMeasurement =
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
        ensure!(measurement.repetition == repetition && measurement.pass);
        runs.push(measurement);
    }
    let ple_decode_us = median(&runs.iter().map(|run| run.wall_p50_us).collect::<Vec<_>>());
    let ple_decode_gpu_us = median(&runs.iter().map(|run| run.gpu_p50_us).collect::<Vec<_>>());
    let on_ac_power = Command::new("pmset")
        .args(["-g", "batt"])
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).contains("AC Power"))
        .unwrap_or(false);
    let parity_ok = harness::all_pass(&checker.rows);
    let pass = parity_ok
        && checker.deterministic
        && on_ac_power
        && ple_decode_us.is_finite()
        && ple_decode_gpu_us.is_finite();
    let correctness = CorrectnessSummary {
        comparisons: checker.rows.len(),
        worst_block_rel_l2: checker.worst_block_rel_l2,
        worst_mlx_rel_l2: checker.worst_mlx_rel_l2,
        worst_state_rel_l2: checker.worst_state_rel_l2,
        determinism_bit_identical: checker.deterministic,
        p3_chained_steps: P3_ROWS,
    };
    let bench = BenchArtifact {
        test: "v6_ple".to_string(),
        pack: repo_relative(&pack_dir),
        dumps: repo_relative(&dumps),
        device: ctx.device.name().to_string(),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            warmups_per_process: BENCH_WARMUP,
            reps_per_process: BENCH_REPS,
            median_of: "median of each process p50; sequential child processes".to_string(),
            on_ac_power,
            scope: "one real decode row; wall includes CPU rows/gather, shared-buffer upload, encode, commit/wait; GPU timestamps reported separately".to_string(),
        },
        correctness: CorrectnessSummary {
            comparisons: correctness.comparisons,
            worst_block_rel_l2: correctness.worst_block_rel_l2,
            worst_mlx_rel_l2: correctness.worst_mlx_rel_l2,
            worst_state_rel_l2: correctness.worst_state_rel_l2,
            determinism_bit_identical: correctness.determinism_bit_identical,
            p3_chained_steps: correctness.p3_chained_steps,
        },
        runs,
        metrics: Metrics {
            ple_decode_us,
            ple_decode_gpu_us,
            ple_cpu_worst_rel_l2: checker.worst_block_rel_l2,
            ple_mlx_worst_rel_l2: checker.worst_mlx_rel_l2,
            ple_state_worst_rel_l2_156: checker.worst_state_rel_l2,
            determinism_bit_identical: checker.deterministic,
        },
    };
    harness::write_json(artifact("bench_V6.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V6.json"),
        &CompareArtifact {
            test: "v6_ple".to_string(),
            pass: parity_ok && checker.deterministic,
            rows: checker.rows.clone(),
        },
    )?;
    harness::write_json(
        artifact("ratchet_pending/V6.json"),
        &RatchetPending {
            metrics: vec![RatchetMetric {
                name: "V6.ple_decode_us".to_string(),
                file: "docs/tasks/TASK-003-artifacts/bench_V6.json".to_string(),
                kind: "path".to_string(),
                path: vec!["metrics".to_string(), "V6.ple_decode_us".to_string()],
                direction: "min".to_string(),
                best: ple_decode_us,
                eps: 0.0,
            }],
        },
    )?;
    println!(
        "=== V6 summary ===\ncomparisons={} worst_block_rel_l2={:.6e} worst_mlx_rel_l2={:.6e} worst_state_rel_l2={:.6e}\ndeterminism={} P3_steps={} AC={}\nV6.ple_decode_us={ple_decode_us:.3} (GPU {ple_decode_gpu_us:.3} us), N={RUN_REPETITIONS} processes",
        checker.rows.len(),
        checker.worst_block_rel_l2,
        checker.worst_mlx_rel_l2,
        checker.worst_state_rel_l2,
        checker.deterministic,
        P3_ROWS,
        on_ac_power
    );
    println!(
        "artifacts: {} {} {}",
        artifact("compare_V6.json").display(),
        artifact("bench_V6.json").display(),
        artifact("ratchet_pending/V6.json").display()
    );
    ensure!(parity_ok, "V6 parity failed");
    ensure!(checker.deterministic, "V6 determinism failed");
    ensure!(on_ac_power, "V6 performance measurement requires AC power");
    ensure!(pass, "V6 gate failed");
    println!(
        "V6 gate: PASS ({} comparisons, P3 156 steps, decode {ple_decode_us:.2} us wall / {ple_decode_gpu_us:.2} us GPU)",
        checker.rows.len()
    );
    Ok(())
}

fn run_gate() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(pack_dir.exists(), "pack not found: {}", pack_dir.display());
    ensure!(dumps.exists(), "dumps not found: {}", dumps.display());
    if std::env::var_os(CHILD_ENV).is_some() {
        return run_child();
    }
    println!("=== V6 gate ===");
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());
    let ctx = MetalContext::new()?;
    println!("device: {}", ctx.device.name());
    let pipelines = blk_ple::pipeline_cache(&ctx)?;
    let mut checker = Checker::new();
    run_correctness(&ctx, &pipelines, &mut checker)?;
    run_parent(&ctx, checker)
}

#[test]
#[ignore = "requires aligned pack, GPU and v2 dumps; run under lockf with --ignored"]
fn v6_ple_gate() {
    if let Err(error) = run_gate() {
        panic!("V6 gate FAIL: {error:#}");
    }
}

#[test]
fn synthetic_gate_and_convolution_match_the_cpu_oracle() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let pipelines = blk_ple::pipeline_cache(&ctx).expect("compile V6 pipelines");
    let mut checker = Checker::new();
    if let Err(error) = run_synthetic(&ctx, &pipelines, &mut checker) {
        panic!("V6 synthetic FAIL: {error:#}");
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
    let pipelines = blk_ple::pipeline_cache(&ctx)?;
    let mut recorder = Recorder::new(&ctx, &pipelines);
    let mut arena = Arena::new(&ctx.device);
    let key = arena.alloc_f32(PLE_FLAT)?;
    let query = arena.alloc_f32(PLE_FLAT)?;
    let value = arena.alloc_f32(PLE_HIDDEN)?;
    let bad_value = arena.alloc_f32(PLE_HIDDEN - 1)?;
    let gated = arena.alloc_f32(PLE_FLAT)?;
    let gates = arena.alloc_f32(PLE_STREAMS)?;
    assert!(blk_ple::gate(&mut recorder, &key, &query, &bad_value, &gated, &gates,).is_err());
    let weight = synthetic_bf16(
        &mut arena,
        "synthetic.valid.conv_weight",
        &vec![0.0; PLE_FLAT * PLE_CONV_KERNEL],
        vec![PLE_FLAT, PLE_CONV_KERNEL, 1],
    )?;
    let state = arena.alloc_f32(PLE_CONV_STATE_LEN * PLE_FLAT)?;
    let short_state = arena.alloc_f32(PLE_CONV_STATE_LEN * PLE_FLAT - 1)?;
    let convolution = arena.alloc_f32(PLE_FLAT)?;
    assert!(blk_ple::conv1d(&mut recorder, &key, &weight, &short_state, &convolution).is_err());
    assert!(blk_ple::conv1d(&mut recorder, &key, &weight, &state, &bad_value).is_err());
    assert!(blk_ple::gate(&mut recorder, &key, &query, &value, &gated, &gates).is_ok());
    // The valid call above creates an encoder; close it before dropping the
    // recorder (Metal traps on an encoder released without endEncoding).
    recorder.finish_encoding()?;
    Ok(())
}
