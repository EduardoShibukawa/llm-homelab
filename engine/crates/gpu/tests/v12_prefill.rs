#![cfg(target_os = "macos")]
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::blk_gdn::GdnStateGpu;
use gpu::blk_hc::{HcOutputs, hc_write as gpu_hc_write};
use gpu::harness::{self, Tier, compare, metrics};
use gpu::k_attn::{KvCacheGpu, TwoPassScratch};
use gpu::k_fused::FusionConfig;
use gpu::k_gather::GatherMat;
use gpu::k_qmv::Qmat;
use gpu::metal_engine::{EncodeMode, MetalEngine, pipeline_cache};
use gpu::pack::GpuPack;
use gpu::prefill::{
    GdnWeights, HcWeights, MoeWeights, PrefillWorkspace, fill_u32, gather_qmm_rhs_dual_silu_mul,
    gather_qmm_rhs_tiled, gdn_layer, hc_read as gpu_hc_read, moe_layer, prefill_attention,
    prefill_batched_all_logits, qmm_project, slice_f32, teacher_forced_layer_e7,
};
use harness_io::metrics::{bf16_ulp, kl_from_logits};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::{DECODER_FLAT_HIDDEN, DecoderLayer};
use model::engine_api::LmEngine;
use model::hc::{HcWeights as CpuHcWeights, hc_read_with_precision};
use model::mlx_emu::{
    attn, emu,
    qk::{self, QMat},
};
use model::precision::{Precision, round_bf16, rp};
use model::qsa::{ATTENTION_SCALE, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS};

const VOCAB: usize = 248_320;
const P3_FLOOR_KL: f64 = 0.212894;
const P3_FLOOR_TOP1: f64 = 0.8926;
const LAYER_CPU_LIMIT: f64 = 2e-3;
const LAYER_MLX_LIMIT: f64 = 1e-2;
const PREFILL_1K_TARGET_TOK_S: f64 = 600.0;

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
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
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/tasks/TASK-003-artifacts")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "ids inválidos: {shape:?}"
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).context("token id fora de u32"))
        .collect()
}

fn top1(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn diagnose_qmm_batch() -> Result<()> {
    const ROWS: usize = 128;
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let workspace = PrefillWorkspace::new(&mut arena, ROWS)?;
    for base in [
        "language_model.model.layers.3.self_attn.q_proj",
        "language_model.model.layers.3.self_attn.k_proj",
        "language_model.model.layers.3.self_attn.v_proj",
        "language_model.model.layers.3.self_attn.o_proj",
        "language_model.model.layers.0.linear_attn.in_proj_qkv",
        "language_model.model.layers.0.linear_attn.out_proj",
    ] {
        let mat = Qmat::open(&pack, base, 64)?;
        let x_data: Vec<f32> = (0..ROWS * mat.input)
            .map(|index| ((index * 17 + index / mat.input * 13) % 251) as f32 / 251.0 - 0.5)
            .collect();
        let mut x = arena.alloc_f32(x_data.len())?;
        x.fill_f32(&x_data);
        let batched = arena.alloc_f32(ROWS * mat.out)?;
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        qmm_project(&mut rec, &mat, &x, &workspace.qmm_partials, &batched, ROWS)?;
        rec.commit_and_wait()?;
        let expected = qk::forward(&QMat::from_pack(&cpu_pack, base)?, &x_data, ROWS);
        let row = compare(Tier::T0, "V12.qmm_batch", base, &expected, batched.as_f32());
        println!("{}", serde_json::to_string(&row)?);
        ensure!(row.pass, "qmm_batch fora de T0 em {base}: {row:?}");
    }
    Ok(())
}

fn diagnose_hc_dense() -> Result<()> {
    const ROWS: usize = 128;
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let workspace = PrefillWorkspace::new(&mut arena, ROWS)?;

    let (input_full, shape) = read_npy_f32(&dumps.join("P3/layer_00_prefill_layer_in.npy"))?;
    ensure!(shape[0] >= ROWS && shape[1] == DECODER_FLAT_HIDDEN);
    let mut input = input_full[..ROWS * DECODER_FLAT_HIDDEN].to_vec();
    rp(&mut input, Precision::Bf16Emu);

    let mut hyper = slice_f32(&workspace.hyper, 0, ROWS * DECODER_FLAT_HIDDEN)?;
    hyper.fill_f32(&input);
    let hc_out = HcOutputs {
        mixed: slice_f32(&workspace.hc_outputs.mixed, 0, ROWS * 2048)?,
        inject: slice_f32(&workspace.hc_outputs.inject, 0, ROWS * 4)?,
    };
    let hc_w = HcWeights::open(&pack, 0, true)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    gpu_hc_read(
        &mut rec,
        &hc_w,
        &hyper,
        &workspace.hc_workspace,
        &hc_out,
        ROWS,
    )?;
    rec.commit_and_wait()?;

    let cpu_hc = CpuHcWeights::load(&cpu_pack, 0, "attn")?;
    let (mut exp_mixed, mut exp_inject) =
        hc_read_with_precision(&cpu_hc, &input, ROWS, Precision::Bf16Emu)?;
    rp(&mut exp_mixed, Precision::Bf16Emu);
    rp(&mut exp_inject, Precision::Bf16Emu);

    let row_mixed = compare(
        Tier::T1_TRANSCENDENTAL,
        "V12.hc_read_batched",
        "layer_00.attn_hc.mixed",
        &exp_mixed,
        hc_out.mixed.as_f32(),
    );
    let row_inject = compare(
        Tier::T0,
        "V12.hc_read_batched",
        "layer_00.attn_hc.inject",
        &exp_inject,
        hc_out.inject.as_f32(),
    );
    println!("{}", serde_json::to_string(&row_mixed)?);
    println!("{}", serde_json::to_string(&row_inject)?);
    ensure!(row_mixed.pass, "hc_read mixed fora do tier: {row_mixed:?}");
    ensure!(row_inject.pass, "hc_read inject fora de T0: {row_inject:?}");
    Ok(())
}

fn diagnose_gather_qmm_rhs() -> Result<()> {
    const TOKENS: usize = 128;
    const PER_EXPERT: usize = 20;
    const PAIRS: usize = 256 * PER_EXPERT;
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let base_gate = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let base_up = "language_model.model.layers.0.mlp.switch_mlp.up_proj";
    let mat_gate = GatherMat::open(&pack, base_gate, 64)?;
    let mat_up = GatherMat::open(&pack, base_up, 64)?;
    let (source, shape) = read_npy_f32(&dumps_path()?.join("P3/global_prefill_embed_out.npy"))?;
    ensure!(shape[1] == mat_gate.input, "gather input shape: {shape:?}");
    let mut x_data = Vec::with_capacity(TOKENS * mat_gate.input);
    for row in 0..TOKENS {
        let source_row = row % shape[0];
        x_data.extend_from_slice(
            &source[source_row * mat_gate.input..(source_row + 1) * mat_gate.input],
        );
    }
    let tokens: Vec<u32> = (0..PAIRS).map(|pair| (pair % TOKENS) as u32).collect();
    let offsets: Vec<u32> = (0..mat_gate.experts)
        .map(|expert| (expert * PER_EXPERT) as u32)
        .collect();
    let counts = vec![PER_EXPERT as u32; mat_gate.experts];
    let mut arena = Arena::new(&ctx.device);
    let mut x = arena.alloc_f32(x_data.len())?;
    x.fill_f32(&x_data);
    let mut token_view = arena.alloc(PAIRS, ElementType::U32)?;
    let mut offset_view = arena.alloc(mat_gate.experts, ElementType::U32)?;
    let mut count_view = arena.alloc(mat_gate.experts, ElementType::U32)?;
    fill_u32(&mut token_view, &tokens)?;
    fill_u32(&mut offset_view, &offsets)?;
    fill_u32(&mut count_view, &counts)?;
    let output_gate = arena.alloc_f32(PAIRS * mat_gate.out)?;
    let output_dual = arena.alloc_f32(PAIRS * mat_gate.out)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    gather_qmm_rhs_tiled(
        &mut rec,
        &mat_gate,
        &x,
        &token_view,
        &offset_view,
        &count_view,
        &output_gate,
    )?;
    gather_qmm_rhs_dual_silu_mul(
        &mut rec,
        &mat_gate,
        &mat_up,
        &x,
        &token_view,
        &offset_view,
        &count_view,
        &output_dual,
    )?;
    rec.commit_and_wait()?;
    let mut expected_gate = vec![0.0f32; PAIRS * mat_gate.out];
    let mut expected_dual = vec![0.0f32; PAIRS * mat_gate.out];
    for expert in 0..mat_gate.experts {
        let mut expert_x = Vec::with_capacity(PER_EXPERT * mat_gate.input);
        for pair in expert * PER_EXPERT..(expert + 1) * PER_EXPERT {
            let token = tokens[pair] as usize;
            expert_x
                .extend_from_slice(&x_data[token * mat_gate.input..(token + 1) * mat_gate.input]);
        }
        let g_mat = QMat::expert_from_pack(&cpu_pack, base_gate, expert)?;
        let u_mat = QMat::expert_from_pack(&cpu_pack, base_up, expert)?;
        let g_vals = qk::gather(&g_mat, &expert_x, PER_EXPERT, PAIRS, mat_gate.experts);
        let u_vals = qk::gather(&u_mat, &expert_x, PER_EXPERT, PAIRS, mat_up.experts);
        for local in 0..PER_EXPERT {
            let pair = expert * PER_EXPERT + local;
            let dst = &mut expected_gate[pair * mat_gate.out..(pair + 1) * mat_gate.out];
            let g_slice = &g_vals[local * mat_gate.out..(local + 1) * mat_gate.out];
            let u_slice = &u_vals[local * mat_up.out..(local + 1) * mat_up.out];
            dst.copy_from_slice(g_slice);
            let dual_dst = &mut expected_dual[pair * mat_gate.out..(pair + 1) * mat_gate.out];
            for c in 0..mat_gate.out {
                dual_dst[c] = round_bf16(emu::silu_bf16(g_slice[c]) * u_slice[c]);
            }
        }
    }
    let row = compare(
        Tier::T0,
        "V12.gather_qmm_rhs_tiled",
        base_gate,
        &expected_gate,
        output_gate.as_f32(),
    );
    println!("{}", serde_json::to_string(&row)?);
    ensure!(row.pass, "gather_qmm_rhs_tiled fora de T0: {row:?}");

    let row_dual = compare(
        Tier::T0,
        "V12.gather_qmm_rhs_dual_silu_mul",
        "layers.0.mlp.switch_mlp.gate_up_silu_mul",
        &expected_dual,
        output_dual.as_f32(),
    );
    println!("{}", serde_json::to_string(&row_dual)?);
    ensure!(
        row_dual.pass,
        "gather_qmm_rhs_dual_silu_mul fora de T0: {row_dual:?}"
    );
    Ok(())
}

fn diagnose_prefill_attention() -> Result<()> {
    const ROWS: usize = 23;
    let ctx = MetalContext::new()?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let mut cache = KvCacheGpu::new(&ctx, NUM_KV_HEADS, HEAD_DIM, ROWS)?;
    let mut state = 0x1234_5678u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25;
        harness::bf16_to_f32(harness::bf16_bits(value))
    };
    let keys: Vec<f32> = (0..ROWS * NUM_KV_HEADS * HEAD_DIM)
        .map(|_| next())
        .collect();
    let values: Vec<f32> = (0..ROWS * NUM_KV_HEADS * HEAD_DIM)
        .map(|_| next())
        .collect();
    let query: Vec<f32> = (0..ROWS * NUM_HEADS * HEAD_DIM).map(|_| next()).collect();
    let mut k_view = arena.alloc_f32(keys.len())?;
    let mut v_view = arena.alloc_f32(values.len())?;
    let mut q_view = arena.alloc_f32(query.len())?;
    k_view.fill_f32(&keys);
    v_view.fill_f32(&values);
    q_view.fill_f32(&query);
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    cache.append(&mut rec, &k_view, &v_view, ROWS)?;
    rec.commit_and_wait()?;
    let output = arena.alloc_f32(query.len())?;
    let scratch = TwoPassScratch::new(&mut arena, ROWS, NUM_HEADS)?;
    let mut rec = Recorder::new(&ctx, &pipelines);
    rec.begin_step()?;
    prefill_attention(
        &mut rec,
        &q_view,
        cache.keys(),
        cache.values(),
        &output,
        0,
        ROWS,
        ROWS,
        &scratch,
    )?;
    rec.commit_and_wait()?;
    let mut expected = Vec::with_capacity(query.len());
    for row in 0..ROWS {
        for head in 0..NUM_HEADS {
            let q = &query[(row * NUM_HEADS + head) * HEAD_DIM..][..HEAD_DIM];
            let kv_head = head / (NUM_HEADS / NUM_KV_HEADS);
            let mut out = vec![0.0f32; HEAD_DIM];
            attn::unfused_row(
                q,
                ATTENTION_SCALE,
                row,
                ROWS,
                ROWS,
                |token, dim| keys[token * NUM_KV_HEADS * HEAD_DIM + kv_head * HEAD_DIM + dim],
                |token, dim| values[token * NUM_KV_HEADS * HEAD_DIM + kv_head * HEAD_DIM + dim],
                &mut out,
            );
            expected.extend_from_slice(&out);
        }
    }
    let row = compare(
        Tier::T1_TRANSCENDENTAL,
        "V12.k_prefill_attention",
        "synthetic rows=23",
        &expected,
        output.as_f32(),
    );
    println!("{}", serde_json::to_string(&row)?);
    ensure!(row.pass, "k_prefill_attention fora de T1: {row:?}");
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_kernel_parity() -> Result<()> {
    diagnose_qmm_batch()?;
    diagnose_hc_dense()?;
    diagnose_gather_qmm_rhs()?;
    diagnose_prefill_attention()?;
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_layer_parity() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let rows_count = ids.len();
    let cpu_pack = Pack::open(&pack_dir)?;
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;

    let selected = std::env::var("LLMH_V12_LAYERS")
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(|item| item.parse::<usize>().context("LLMH_V12_LAYERS inválido"))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let layers: Vec<usize> = selected.unwrap_or_else(|| (0..40).collect());
    let mut rows = Vec::new();
    let mut worst_tf_cpu = 0.0f64;
    let mut worst_mlx = 0.0f64;
    let mut worst_own_cpu = 0.0f64;
    for layer in layers {
        let (input, input_shape) =
            read_npy_f32(&dumps.join(format!("P3/layer_{layer:02}_prefill_layer_in.npy")))?;
        let (expected_mlx, output_shape) =
            read_npy_f32(&dumps.join(format!("P3/layer_{layer:02}_prefill_layer_out.npy")))?;
        ensure!(
            input_shape == [rows_count, DECODER_FLAT_HIDDEN],
            "P3 input {layer}"
        );
        ensure!(output_shape == input_shape, "P3 output {layer}");

        let has_mlx_topk_idx = dumps
            .join(format!("P3/layer_{layer:02}_prefill_moe_topk_idx.npy"))
            .exists();

        let gpu_res = teacher_forced_layer_e7(
            &ctx, &pipelines, &cpu_pack, &gpu_pack, layer, &input, &ids, None,
        )?;
        let gpu_idx_usize: Vec<usize> = gpu_res.gpu_idx_asc.iter().map(|&i| i as usize).collect();

        // Emenda E7.1: oráculo CPU com roteamento MoE teacher-forced (mesmos índices da GPU)
        // e versão com roteamento próprio (diagnóstico informativo).
        let mut oracle_tf = DecoderLayer::load(&cpu_pack, layer, Precision::Bf16Emu)?;
        let mut state_tf = oracle_tf.initial_state()?;
        let expected_cpu_tf =
            oracle_tf.forward_with_moe_indices(&input, &ids, &mut state_tf, &gpu_idx_usize)?;

        let mut oracle_own = DecoderLayer::load(&cpu_pack, layer, Precision::Bf16Emu)?;
        let mut state_own = oracle_own.initial_state()?;
        let expected_cpu_own = oracle_own.forward(&input, &ids, &mut state_own)?;

        // Número exato de tokens com troca de roteamento entre roteamento próprio CPU vs GPU.
        let mut own_routing_diff_rows = 0usize;
        for r in 0..rows_count {
            let lo = r * DECODER_FLAT_HIDDEN;
            let hi = lo + DECODER_FLAT_HIDDEN;
            if expected_cpu_own[lo..hi] != expected_cpu_tf[lo..hi] {
                own_routing_diff_rows += 1;
            }
        }

        let tf_cpu_metrics = metrics(&expected_cpu_tf, &gpu_res.output_own);
        let own_cpu_metrics = metrics(&expected_cpu_own, &gpu_res.output_own);
        let mlx_metrics = metrics(&expected_mlx, &gpu_res.output_own);
        let cpu_vs_mlx = metrics(&expected_mlx, &expected_cpu_own);

        worst_tf_cpu = worst_tf_cpu.max(tf_cpu_metrics.rel_l2);
        worst_mlx = worst_mlx.max(mlx_metrics.rel_l2);
        worst_own_cpu = worst_own_cpu.max(own_cpu_metrics.rel_l2);

        // Emenda E7.1 + E7.2:
        // - x CPU <= 2e-3 (roteamento MoE teacher-forced) em todas as 40 camadas;
        // - x MLX <= 1e-2 literal nas camadas com topk_idx salvo;
        // - nas camadas sem topk_idx no dump P3, x MLX <= max(1e-2, 1.01 * cpu_vs_mlx).
        let mlx_limit = if has_mlx_topk_idx {
            LAYER_MLX_LIMIT
        } else {
            LAYER_MLX_LIMIT.max(1.01 * cpu_vs_mlx.rel_l2)
        };
        let pass_cpu = tf_cpu_metrics.rel_l2 <= LAYER_CPU_LIMIT;
        let pass_mlx = mlx_metrics.rel_l2 <= mlx_limit;
        let pass = pass_cpu && pass_mlx;

        let row = serde_json::json!({
            "test": "V12.teacher_forced_layer",
            "layer": layer,
            "has_mlx_topk_idx": has_mlx_topk_idx,
            "cpu_rel_l2": tf_cpu_metrics.rel_l2,
            "cpu_max_abs": tf_cpu_metrics.max_abs,
            "mlx_rel_l2": mlx_metrics.rel_l2,
            "cpu_vs_mlx_rel_l2": cpu_vs_mlx.rel_l2,
            "mlx_limit": mlx_limit,
            "own_routing_cpu_rel_l2": own_cpu_metrics.rel_l2,
            "own_routing_diff_rows": own_routing_diff_rows,
            "pass_cpu": pass_cpu,
            "pass_mlx": pass_mlx,
            "pass": pass,
        });
        println!("{row}");
        rows.push(row);
    }
    let pass = rows.iter().all(|row| row["pass"].as_bool() == Some(true));
    println!(
        "v12_layer_parity ({}/{}): worst_tf_cpu={worst_tf_cpu:.6e} (<=2e-3) worst_mlx={worst_mlx:.6e} worst_own_cpu={worst_own_cpu:.6e} pass={pass}",
        rows.iter()
            .filter(|r| r["pass"].as_bool() == Some(true))
            .count(),
        rows.len(),
    );
    harness::write_json(
        artifacts_dir().join("compare_V12_layers.json"),
        &serde_json::json!({
            "test": "V12.teacher_forced_layers",
            "amendment": "E7.1+E7.2",
            "pass": pass,
            "layers_passed": rows.iter().filter(|r| r["pass"].as_bool() == Some(true)).count(),
            "layers_total": rows.len(),
            "worst_tf_cpu_rel_l2": worst_tf_cpu,
            "worst_mlx_rel_l2": worst_mlx,
            "worst_own_routing_cpu_rel_l2": worst_own_cpu,
            "layers": rows,
        }),
    )?;
    ensure!(pass, "uma ou mais camadas fora da paridade E7.1/E7.2");
    Ok(())
}

struct P3Eval {
    eligible: usize,
    total: usize,
    mean_kl_eligible: f64,
    mean_kl_all: f64,
    max_kl: f64,
    top1_matches: usize,
    top1_accuracy: f64,
    pass: bool,
}

fn eval_p3_batched(
    pack_dir: &Path,
    dumps: &Path,
    ids: &[u32],
    reference: &[f32],
) -> Result<P3Eval> {
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, pack_dir)?;
    let cpu_pack = Pack::open(pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let _ = dumps;

    let candidate = prefill_batched_all_logits(&ctx, &pipelines, &cpu_pack, &gpu_pack, ids)?;
    ensure!(candidate.len() == reference.len());

    let mut total_kl = 0.0f64;
    let mut eligible_kl = 0.0f64;
    let mut eligible = 0usize;
    let mut top1_matches = 0usize;
    let mut max_kl = 0.0f64;
    for pos in 0..ids.len() {
        let r = &reference[pos * VOCAB..(pos + 1) * VOCAB];
        let c = &candidate[pos * VOCAB..(pos + 1) * VOCAB];
        let kl = kl_from_logits(r, c);
        ensure!(kl.is_finite(), "non-finite KL at pos {pos}");
        total_kl += kl;
        max_kl = max_kl.max(kl);
        let r_top1 = top1(r);
        let c_top1 = top1(c);
        let best = r[r_top1];
        let second = r
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != r_top1)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        if best - second >= 2.0 * bf16_ulp(best) {
            eligible += 1;
            eligible_kl += kl;
            if r_top1 == c_top1 {
                top1_matches += 1;
            }
        }
    }
    let mean_kl_eligible = eligible_kl / eligible as f64;
    let mean_kl_all = total_kl / ids.len() as f64;
    let top1_accuracy = top1_matches as f64 / eligible as f64;
    let pass = mean_kl_eligible <= P3_FLOOR_KL && top1_accuracy >= P3_FLOOR_TOP1;
    Ok(P3Eval {
        eligible,
        total: ids.len(),
        mean_kl_eligible,
        mean_kl_all,
        max_kl,
        top1_matches,
        top1_accuracy,
        pass,
    })
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_batched_gate() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(ids.len() == 156, "P3 deve ter 156 tokens");
    let (reference, shape) = read_npy_f32(&dumps.join("P3/global_prefill_logits.npy"))?;
    ensure!(shape == [ids.len(), VOCAB], "shape P3: {shape:?}");
    let reference_last = &reference[(ids.len() - 1) * VOCAB..];

    // 1. P3 em lote sobre todas as 156 posições no piso E1 (Emenda E7 §2c).
    let p3 = eval_p3_batched(&pack_dir, &dumps, &ids, &reference)?;
    println!(
        "V12 P3 batched E1: eligible={}/{} mean_kl_eligible={:.6} (<= {:.6}) mean_kl_all={:.6} max_kl={:.6} top1={:.6} ({}/{}, >= {:.4}) pass={}",
        p3.eligible,
        p3.total,
        p3.mean_kl_eligible,
        P3_FLOOR_KL,
        p3.mean_kl_all,
        p3.max_kl,
        p3.top1_accuracy,
        p3.top1_matches,
        p3.eligible,
        P3_FLOOR_TOP1,
        p3.pass,
    );
    ensure!(
        p3.pass,
        "P3 batched fora do piso E1: kl={:.6}, top1={:.6}",
        p3.mean_kl_eligible,
        p3.top1_accuracy
    );

    // 2. Batched x M=1 decode (métricas informativas calibradas pelo piso MLX, Emenda E7) + determinismo.
    let mut engine = MetalEngine::open(&pack_dir)?;
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.set_encode_mode(EncodeMode::LegacySerial);

    let started = Instant::now();
    let batched = engine.prefill_batched(&ids)?;
    let batched_s = started.elapsed().as_secs_f64();
    let batched_hidden = engine.v12_last_hidden();
    let batched_state = engine.v12_state_snapshot();

    // Determinismo: segunda execução deve ser bit-idêntica.
    let batched_second = engine.prefill_batched(&ids)?;
    let deterministic = batched.len() == batched_second.len()
        && batched
            .iter()
            .zip(&batched_second)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    ensure!(
        deterministic,
        "prefill_batched não é determinístico (bit-idêntico)"
    );

    let started = Instant::now();
    let decode = engine.prefill(&ids)?;
    let decode_s = started.elapsed().as_secs_f64();
    let decode_hidden = engine.v12_last_hidden();
    let decode_state = engine.v12_state_snapshot();

    let batched_last_top1 = top1(&batched);
    let decode_last_top1 = top1(&decode);
    let ref_last_top1 = top1(reference_last);
    let top1_equal_decode = batched_last_top1 == decode_last_top1;
    let top1_equal_ref = batched_last_top1 == ref_last_top1;
    ensure!(
        top1_equal_decode && top1_equal_ref,
        "top-1 do último token divergiu: batched={batched_last_top1}, decode={decode_last_top1}, ref={ref_last_top1}"
    );

    let cross_logits = metrics(&decode, &batched);
    let cross_hidden = metrics(&decode_hidden, &batched_hidden);
    let mut worst_state = 0.0f64;
    let mut worst_state_label = String::new();
    for (batch, dec) in batched_state.iter().zip(&decode_state) {
        for (index, (left, right)) in batch.tensors.iter().zip(&dec.tensors).enumerate() {
            ensure!(
                left.len() == right.len(),
                "state shape mismatch: layer {} {} tensor {index}",
                batch.layer,
                batch.kind
            );
            let value = metrics(left, right).rel_l2;
            if value > worst_state {
                worst_state = value;
                worst_state_label = format!("layer {} {} tensor {index}", batch.layer, batch.kind);
            }
        }
    }

    // Piso MLX (compare_V12_mlx_floor.json) -> razões E7.
    let floor_path = artifacts_dir().join("compare_V12_mlx_floor.json");
    let floor_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&floor_path)?)?;
    let mlx_floor_logits = floor_json["logits_rel_l2"]
        .as_f64()
        .context("compare_V12_mlx_floor.json sem logits_rel_l2")?;
    let mlx_floor_state = floor_json["worst_state_rel_l2"]
        .as_f64()
        .context("compare_V12_mlx_floor.json sem worst_state_rel_l2")?;
    let logits_over_mlx_floor = cross_logits.rel_l2 / mlx_floor_logits;
    let state_over_mlx_floor = worst_state / mlx_floor_state;

    println!(
        "V12 batched×decode (E7): logits_rel_l2={:.6} (floor={:.6}, ratio={:.6}) state_rel_l2={:.6} ({worst_state_label}, floor={:.6}, ratio={:.6}) hidden_rel_l2={:.6} top1={batched_last_top1}/{decode_last_top1}/{ref_last_top1} det={deterministic} p3_s={batched_s:.3}s decode_s={decode_s:.3}s",
        cross_logits.rel_l2,
        mlx_floor_logits,
        logits_over_mlx_floor,
        worst_state,
        mlx_floor_state,
        state_over_mlx_floor,
        cross_hidden.rel_l2,
    );

    // 3. Desempenho 1K (mediana de 3 amostras no gate; bench_V12.json usa N=3 processos isolados).
    let ids_1k: Vec<u32> = (0..1024).map(|index| ids[index % ids.len()]).collect();
    let mut times_1k = Vec::with_capacity(3);
    for sample in 0..3 {
        let started = Instant::now();
        let logits_1k = engine.prefill_batched(&ids_1k)?;
        let elapsed = started.elapsed().as_secs_f64();
        ensure!(logits_1k.len() == VOCAB);
        println!(
            "prefill 1K sample {sample}: {:.3}s ({:.1} tok/s)",
            elapsed,
            1024.0 / elapsed
        );
        times_1k.push(elapsed);
    }
    let median_s = median(times_1k.clone());
    let median_tok_s = 1024.0 / median_s;
    println!(
        "prefill 1K median: {:.3}s ({:.1} tok/s, target >= {:.1})",
        median_s, median_tok_s, PREFILL_1K_TARGET_TOK_S
    );
    ensure!(
        median_tok_s >= PREFILL_1K_TARGET_TOK_S,
        "prefill 1K {median_tok_s:.1} tok/s abaixo da meta {PREFILL_1K_TARGET_TOK_S}"
    );

    harness::write_json(
        artifacts_dir().join("compare_V12.json"),
        &serde_json::json!({
            "test": "V12.batched_gate",
            "amendments": ["E1", "E7", "E7.1", "E7.2"],
            "pass": true,
            "deterministic": deterministic,
            "p3_batched_e1": {
                "eligible": p3.eligible,
                "total": p3.total,
                "mean_kl_eligible": p3.mean_kl_eligible,
                "mean_kl_all": p3.mean_kl_all,
                "max_kl": p3.max_kl,
                "top1_matches": p3.top1_matches,
                "top1_accuracy": p3.top1_accuracy,
                "floor_kl_limit": P3_FLOOR_KL,
                "floor_top1_limit": P3_FLOOR_TOP1,
                "pass": p3.pass,
            },
            "e7": {
                "batch_vs_decode_logits_rel_l2": cross_logits.rel_l2,
                "batch_vs_decode_hidden_rel_l2": cross_hidden.rel_l2,
                "batch_vs_decode_worst_state_rel_l2": worst_state,
                "batch_vs_decode_worst_state_label": worst_state_label,
                "mlx_floor_logits_rel_l2": mlx_floor_logits,
                "mlx_floor_worst_state_rel_l2": mlx_floor_state,
                "batch_vs_decode_logits_over_mlx_floor": logits_over_mlx_floor,
                "batch_vs_decode_state_over_mlx_floor": state_over_mlx_floor,
                "last_token_top1_batched": batched_last_top1,
                "last_token_top1_decode": decode_last_top1,
                "last_token_top1_mlx": ref_last_top1,
                "top1_equal_decode": top1_equal_decode,
                "top1_equal_mlx": top1_equal_ref,
            },
            "prefill_1k_gate": {
                "samples_s": times_1k,
                "median_s": median_s,
                "median_tok_s": median_tok_s,
                "target_tok_s": PREFILL_1K_TARGET_TOK_S,
                "pass": median_tok_s >= PREFILL_1K_TARGET_TOK_S,
            },
        }),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_bench_1k_single() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let ids_1k: Vec<u32> = (0..1024).map(|index| ids[index % ids.len()]).collect();
    let mut engine = MetalEngine::open(&pack_dir)?;
    engine.set_fusion_config(FusionConfig::all_disabled())?;
    engine.set_encode_mode(EncodeMode::LegacySerial);
    // Warmup com P3 (mesmo protocolo do juiz#2 §2.3) + medição 1K isolada.
    let _ = engine.prefill_batched(&ids)?;
    let started = Instant::now();
    let logits = engine.prefill_batched(&ids_1k)?;
    let elapsed_s = started.elapsed().as_secs_f64();
    ensure!(logits.len() == VOCAB);
    let tok_s = 1024.0 / elapsed_s;
    println!(
        "{}",
        serde_json::json!({
            "test": "V12.bench_1k_single",
            "tokens": 1024,
            "ttft_1k_s": elapsed_s,
            "prefill_tok_s_1k": tok_s,
        })
    );
    ensure!(
        tok_s >= PREFILL_1K_TARGET_TOK_S,
        "prefill 1K {tok_s:.1} tok/s < {PREFILL_1K_TARGET_TOK_S}"
    );
    Ok(())
}

fn time_op(
    ctx: &MetalContext,
    pipelines: &backend::PipelineCache,
    label: &str,
    mut f: impl FnMut(&mut Recorder<'_>) -> Result<()>,
) -> Result<f64> {
    let mut best_gpu = f64::INFINITY;
    let mut best_wall = f64::INFINITY;
    for _ in 0..3 {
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
    println!("STAGE {label:32}: gpu={best_gpu:6.3} ms  wall={best_wall:6.3} ms");
    Ok(best_gpu)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn v12_profile_512() -> Result<()> {
    const ROWS: usize = 512;
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids_p3 = read_ids(&dumps.join("P3/ids.npy"))?;
    let ids: Vec<u32> = (0..ROWS).map(|i| ids_p3[i % ids_p3.len()]).collect();
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let mut scratch = Arena::new(&ctx.device);
    let mut ws = PrefillWorkspace::new(&mut arena, ROWS)?;

    let hyper = slice_f32(&ws.hyper, 0, ROWS * DECODER_FLAT_HIDDEN)?;
    let block_out = slice_f32(&ws.block_out, 0, ROWS * 2048)?;
    let hc_out = HcOutputs {
        mixed: slice_f32(&ws.hc_outputs.mixed, 0, ROWS * 2048)?,
        inject: slice_f32(&ws.hc_outputs.inject, 0, ROWS * 4)?,
    };

    let hc_w = HcWeights::open(&gpu_pack, 0, true)?;
    let t_hc_read = time_op(&ctx, &pipelines, "hc_read (x80)", |rec| {
        gpu_hc_read(rec, &hc_w, &hyper, &ws.hc_workspace, &hc_out, ROWS)
    })?;
    let t_hc_write = time_op(&ctx, &pipelines, "hc_write (x80)", |rec| {
        gpu_hc_write(
            rec,
            &hyper,
            &block_out,
            &hc_out.inject,
            &hyper,
            DECODER_FLAT_HIDDEN,
            2048,
            4,
        )
    })?;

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
    let ple_wall = t0.elapsed().as_secs_f64() * 1e3;
    let ple_gpu = rec.gpu_seconds().unwrap_or(0.0) * 1e3;
    scratch.reset();
    println!(
        "STAGE {:32}: gpu={ple_gpu:6.3} ms  wall={ple_wall:6.3} ms",
        "ple_layer (x1)"
    );

    let gdn_w = GdnWeights::open(&gpu_pack, 0)?;
    let gdn_st = GdnStateGpu::new(&mut arena)?;
    let t_gdn = time_op(&ctx, &pipelines, "gdn_layer total (x30)", |rec| {
        gdn_layer(
            rec,
            &gdn_w,
            &hc_out.mixed,
            &block_out,
            &gdn_st,
            &ws.gdn_workspace,
            &ws.qmm_partials,
            ROWS,
        )
    })?;

    let qsa_w = gpu::prefill::QsaWeights::open(&gpu_pack, 3)?;
    let mut kv_cache = KvCacheGpu::new(&ctx, NUM_KV_HEADS, HEAD_DIM, 1024)?;
    let t_qsa_512 = time_op(&ctx, &pipelines, "qsa_layer kv=512 (x10)", |rec| {
        kv_cache.clear();
        gpu::prefill::qsa_layer(
            rec,
            &qsa_w,
            &mut kv_cache,
            &hc_out.mixed,
            &block_out,
            &ws.qsa_workspace,
            &ws.qmm_partials,
            ROWS,
        )
    })?;
    let q_buf = slice_f32(&ws.qsa_workspace.q_post, 0, ROWS * NUM_HEADS * HEAD_DIM)?;
    let a_buf = slice_f32(&ws.qsa_workspace.attended, 0, ROWS * NUM_HEADS * HEAD_DIM)?;
    let keys = kv_cache.keys().clone();
    let values = kv_cache.values().clone();
    let t_attn_512 = time_op(&ctx, &pipelines, "  qsa.attn kv=512", |rec| {
        prefill_attention(
            rec,
            &q_buf,
            &keys,
            &values,
            &a_buf,
            0,
            512,
            ROWS,
            &ws.qsa_workspace.two_pass,
        )
    })?;
    let t_attn_1024 = time_op(&ctx, &pipelines, "  qsa.attn kv=1024", |rec| {
        prefill_attention(
            rec,
            &q_buf,
            &keys,
            &values,
            &a_buf,
            512,
            1024,
            ROWS,
            &ws.qsa_workspace.two_pass,
        )
    })?;

    let moe_w = MoeWeights::open(&gpu_pack, 0)?;
    let t_moe = time_op(&ctx, &pipelines, "moe_layer total (x40)", |rec| {
        moe_layer(
            rec,
            &moe_w,
            &hc_out.mixed,
            &block_out,
            &ws.moe_workspace,
            &ws.qmm_partials,
            ROWS,
        )
    })?;
    println!(
        "SUMMARY 512-chunk estimate: HC={:.1}ms PLE={:.1}ms(gpu={:.1}ms) GDN={:.1}ms QSA={:.1}ms(attn512={:.2}ms,attn1024={:.2}ms) MoE={:.1}ms TOTAL_GPU={:.1}ms",
        80.0 * (t_hc_read + t_hc_write),
        ple_wall,
        ple_gpu,
        30.0 * t_gdn,
        10.0 * t_qsa_512,
        t_attn_512,
        t_attn_1024,
        40.0 * t_moe,
        80.0 * (t_hc_read + t_hc_write) + ple_gpu + 30.0 * t_gdn + 10.0 * t_qsa_512 + 40.0 * t_moe,
    );
    Ok(())
}
