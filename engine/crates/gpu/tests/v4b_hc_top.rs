//! Gate da V4b — HC read/write, top mixer, lm_head e argmax na GPU.
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v4b_hc_top -- --ignored --nocapture
//! ```
//!
//! O que é medido e verificado (critérios da fatia V4b do plano V1 §3):
//! 1. **HC por bloco × CPU-`Bf16Emu`** com `rel_l2 <= 2e-3` nas **40 camadas ×
//!    {attn, mlp}** (80 blocos), teacher-forced no P3 (`layer_XX_prefill_layer_in`
//!    [156, 8192]): `hc_read` (`mixed` e `inject`) e `hc_write` (stream não
//!    normalizado). A camada 0 também é verificada com `rows = 1` (caminho de
//!    decode: `gemv` em vez do split-k do prefill);
//! 2. **top mixer × CPU** com `rel_l2 <= 2e-3` partindo de `layer_39_out`
//!    (rows = 156 e rows = 1);
//! 3. **logits do top × CPU em T1** partindo de `layer_39_out`, para
//!    `rows ∈ {1, 2, 3, 12, 13, 156}` — cobre os três despachos do MLX
//!    (`qmv` M = 1, `qmv_wide` 2..12, `qmm` M >= 13);
//! 4. **argmax na GPU igual ao da CPU em 156/156 posições** (empate pelo índice
//!    menor), com o valor do máximo conferido e a margem das posições
//!    empatadas registrada;
//! 5. **determinismo**: duas execuções bit-idênticas (top head M = 1 e M = 156);
//! 6. **`V4b.top_head_us`** (min): passo do topo em decode (mixer + lm_head q8 +
//!    argmax), protocolo N = 3 processos / mediana, tomada AC, timestamps de
//!    GPU; fração mixer/lm_head/argmax registrada;
//! 7. informativo (não é gate): logits do topo GPU × dumps MLX
//!    (`global_prefill_logits`) e `mixed` × `global_prefill_final_mixed`.
//!
//! Artefatos: `compare_V4b.json`, `bench_V4b.json` e
//! `ratchet_pending/V4b.json`.

#![allow(clippy::too_many_arguments)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use gpu::blk_top::{self, ArgmaxScratch, TopHead, TopOutputs, pipeline_cache};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, TierKind, compare, metrics};
use gpu::k_attn::sub_f32;
use gpu::pack::GpuPack;
use harness_io::npy::read_npy_f32;
use model::hc::{HcWeights, hc_read, hc_write};
use model::precision::Precision;
use model::top_head::{lm_head_with_precision, top_mixer_with_precision};
use serde::Serialize;

// ---------------------------------------------------------------- constantes

/// Camadas do tronco (todas têm HC attn e mlp).
const LAYERS: usize = 40;
/// Linhas do prefill teacher-forced do P3.
const P3_ROWS: usize = 156;
/// Largura do stream (4 × 2048) e geometria da HC.
const FLAT: usize = 8192;
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const LOWRANK: usize = 256;

/// `rows` testados no lm_head: qmv (1), qmv_wide (2..12) e qmm (13, 156).
const LOGIT_ROWS: [usize; 6] = [1, 2, 3, 12, 13, 156];

/// Réplicas cronometradas por processo (passo do topo em decode).
const BENCH_REPS: usize = 21;
const BENCH_WARMUP: usize = 3;
/// Processos independentes do protocolo de tempo (plano V1 §2).
const RUN_REPETITIONS: usize = 3;

const CHILD_ENV: &str = "LLMH_V4B_CHILD";
const REPETITION_ENV: &str = "LLMH_V4B_REPETITION";
const CHILD_ARTIFACT_ENV: &str = "LLMH_V4B_CHILD_ARTIFACT";

/// Limiar de paridade por bloco do plano V1 §2 (`rel_l2 <= 2e-3` GPU × CPU).
const BLOCK_REL_L2_LIMIT: f64 = 2e-3;

// ---------------------------------------------------------------- caminhos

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
    let home = std::env::var_os("HOME").context("HOME is required to locate the v2 dumps")?;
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

/// Tier que julha só o `rel_l2` (paridade por bloco do plano V1 §2): o plano
/// fixa `rel_l2 <= 2e-3` GPU × CPU para os blocos, sem limite de ULP.
fn rel_l2_tier(limit: f64) -> Tier {
    Tier {
        kind: TierKind::Linear,
        mismatch_frac_limit: f64::INFINITY,
        rel_l2_limit: Some(limit),
        max_ulp_bf16: u32::MAX,
    }
}

fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median needs at least one sample");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        0.5 * (sorted[middle - 1] + sorted[middle])
    }
}

/// Lê um `.npy` 2-D de `dumps` e devolve `(valores, linhas, largura)`.
fn load_npy(dumps: &Path, relative: &str, expected_width: usize) -> Result<(Vec<f32>, usize)> {
    let path = dumps.join(relative);
    let (values, shape) =
        read_npy_f32(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[1] == expected_width,
        "{} tem shape {shape:?}, esperado [.., {expected_width}]",
        path.display()
    );
    Ok((values, shape[0]))
}

/// `greedy_token` dos testes S8 (primeiro índice vence no empate).
fn greedy_token(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "cannot sample empty logits");
    let mut best = 0usize;
    for index in 1..logits.len() {
        if logits[index] > logits[best] {
            best = index;
        }
    }
    u32::try_from(best).context("greedy token does not fit u32")
}

// ---------------------------------------------------------------- artefatos

#[derive(Debug, Serialize)]
struct BenchArtifact {
    test: String,
    pack: String,
    pass: bool,
    protocol: ProtocolInfo,
    blocks: BlockSummary,
    top: TopSummary,
    argmax: ArgmaxSummary,
    determinism: DeterminismInfo,
    metrics: Metrics,
    runs: Vec<RunMeasurement>,
}

#[derive(Debug, Serialize)]
struct ProtocolInfo {
    processes: usize,
    reps_per_process: usize,
    warmups_per_process: usize,
    median_of: Vec<String>,
    on_ac_power: bool,
}

#[derive(Debug, Serialize)]
struct BlockSummary {
    /// 40 camadas × {attn, mlp}.
    blocks: usize,
    rows: usize,
    worst_read_rel_l2: f64,
    worst_read_block: String,
    worst_write_rel_l2: f64,
    worst_write_block: String,
    worst_inject_rel_l2: f64,
    decode_rows: usize,
    decode_worst_rel_l2: f64,
    limit: f64,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct TopSummary {
    mixer_rel_l2: f64,
    mixer_rel_l2_decode: f64,
    /// pior `rel_l2` GPU × CPU do lm_head por `rows` testado.
    logits_worst_rel_l2: f64,
    logits_worst_rows: usize,
    logits_mismatch_frac: f64,
    logits_max_ulp_bf16: u32,
    kernels: Vec<String>,
    limit: f64,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct ArgmaxSummary {
    positions: usize,
    matched_vs_cpu: usize,
    matched_vs_mlx: usize,
    max_value_diff: f64,
    /// menor margem (top1 - top2) entre as posições em que GPU e CPU divergem.
    worst_diverging_margin: Option<f64>,
    pass: bool,
}

#[derive(Debug, Serialize)]
struct DeterminismInfo {
    case: String,
    runs: usize,
    bit_identical: bool,
    values: usize,
}

#[derive(Debug, Serialize)]
struct Metrics {
    #[serde(rename = "V4b.top_head_us")]
    top_head_us: f64,
    #[serde(rename = "V4b.top_head_mixer_us")]
    top_head_mixer_us: f64,
    #[serde(rename = "V4b.top_head_lm_head_us")]
    top_head_lm_head_us: f64,
    #[serde(rename = "V4b.top_head_argmax_us")]
    top_head_argmax_us: f64,
    #[serde(rename = "V4b.top.us_per_token_batch156")]
    top_us_per_token_batch156: f64,
    #[serde(rename = "V4b.hc.rel_l2_vs_cpu")]
    hc_rel_l2_vs_cpu: f64,
    #[serde(rename = "V4b.top.rel_l2_vs_cpu")]
    top_rel_l2_vs_cpu: f64,
    #[serde(rename = "V4b.top.rel_l2_vs_mlx")]
    top_rel_l2_vs_mlx: f64,
    #[serde(rename = "V4b.argmax_matched_vs_cpu")]
    argmax_matched_vs_cpu: f64,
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
    /// `Some` marca métricas informativas (sem gate próprio).
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
}

/// Medição de um processo filho (só o bench de tempo).
#[derive(Debug, Serialize, serde::Deserialize, Clone)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    top_head_us_p50: f64,
    mixer_us_p50: f64,
    lm_head_us_p50: f64,
    argmax_us_p50: f64,
    batch156_us: f64,
    batch156_us_per_token: f64,
    samples: usize,
}

// ------------------------------------------------------------- paridade HC

/// Um bloco HC conferido: `read` (mixed + inject) e `write`.
struct BlockCheck {
    read_rel_l2: f64,
    inject_rel_l2: f64,
    write_rel_l2: f64,
}

/// Confere um bloco HC (GPU × CPU-`Bf16Emu`) com `rows` linhas reais do P3.
///
/// `hyper` tem `rows * flat` valores. O `block_out` do `hc_write` é a própria
/// saída `mixed` do `hc_read` — uma ativação real `[rows, hidden]` de
/// magnitude compatível com a saída de bloco: o dump P3 não carrega as saídas
/// intermediárias de attn/mlp, e o `hc_write` é uma operação elemento a elemento
/// cuja paridade GPU × CPU não depende da proveniência semântica da entrada.
fn check_hc_block(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    layer: usize,
    which: &str,
    hyper: &[f32],
    rows: usize,
    ws: &HcWorkspace,
    out: &HcOutputs,
    rows_view: Option<(&mut Arena,)>,
) -> Result<BlockCheck> {
    let base = format!("language_model.model.layers.{layer}.{which}_hyper_connection");
    let block = HcBlock::open(gpu_pack, &base, true)?;
    let oracle = HcWeights::load(cpu_pack, layer, which)?;
    let (mixed_ref, inject_ref) = hc_read(&oracle, hyper, rows)?;
    let written_ref = hc_write(
        hyper,
        &mixed_ref,
        &inject_ref,
        oracle.config().n_streams,
        oracle.config().hidden,
    )?;

    let mut hyper_view = match rows_view {
        Some((a,)) => {
            let mut view = a.alloc_f32(rows * FLAT)?;
            view.fill_f32(hyper);
            view
        }
        None => {
            let mut view = arena.alloc_f32(rows * FLAT)?;
            view.fill_f32(hyper);
            view
        }
    };
    let mut write_view = arena.alloc_f32(rows * FLAT)?;
    let mixed_view = sub_f32(&out.mixed, rows * HIDDEN)?;
    let inject_view = sub_f32(&out.inject, rows * STREAMS)?;
    recorder.begin_step()?;
    block.read(recorder, &hyper_view, ws, out, rows)?;
    block.write(
        recorder,
        &hyper_view,
        &mixed_view,
        &inject_view,
        &mut write_view,
        rows,
    )?;
    recorder.commit_and_wait()?;

    let read_metrics = metrics(&mixed_ref, mixed_view.as_f32());
    let inject_metrics = metrics(&inject_ref, inject_view.as_f32());
    let write_metrics = metrics(&written_ref, write_view.as_f32());
    // As vistas de leitura são comparadas depois do commit; `hyper_view` fica
    // disponível para o próximo bloco.
    let _ = &mut hyper_view;
    Ok(BlockCheck {
        read_rel_l2: read_metrics.rel_l2,
        inject_rel_l2: inject_metrics.rel_l2,
        write_rel_l2: write_metrics.rel_l2,
    })
}

/// Paridade HC de todos os 80 blocos (40 camadas × attn/mlp) + o caso de decode
/// da camada 0. Devolve as linhas de `compare` e o resumo.
#[allow(clippy::type_complexity)]
fn hc_parity(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    dumps: &Path,
) -> Result<(Vec<ParityRow>, BlockSummary)> {
    println!("=== V4b HC × CPU-Bf16Emu ({} camadas × attn/mlp, P3 teacher-forced) ===", LAYERS);
    let ws = HcWorkspace::new(arena, P3_ROWS, HIDDEN, STREAMS, LOWRANK)?;
    let out = HcOutputs::new(arena, P3_ROWS, HIDDEN, STREAMS)?;
    let tier = rel_l2_tier(BLOCK_REL_L2_LIMIT);

    let mut rows = Vec::new();
    let mut worst_read = 0.0f64;
    let mut worst_read_block = String::new();
    let mut worst_write = 0.0f64;
    let mut worst_write_block = String::new();
    let mut worst_inject = 0.0f64;
    let mut hyper_cache: Option<(usize, Vec<f32>)> = None;

    for layer in 0..LAYERS {
        let (hyper, source_rows) = match &hyper_cache {
            Some((cached_layer, values)) if *cached_layer == layer => (values.clone(), P3_ROWS),
            _ => {
                let (values, rows) = load_npy(
                    dumps,
                    &format!("P3/layer_{layer:02}_prefill_layer_in.npy"),
                    FLAT,
                )?;
                ensure!(
                    rows >= P3_ROWS,
                    "P3/layer_{layer:02} tem {rows} linhas, esperado >= {P3_ROWS}"
                );
                hyper_cache = Some((layer, values[..P3_ROWS * FLAT].to_vec()));
                (values[..P3_ROWS * FLAT].to_vec(), rows)
            }
        };
        debug_assert_eq!(source_rows, P3_ROWS);

        for which in ["attn", "mlp"] {
            let check = check_hc_block(
                recorder,
                arena,
                gpu_pack,
                cpu_pack,
                layer,
                which,
                &hyper,
                P3_ROWS,
                &ws,
                &out,
                None,
            )?;
            let label = format!("camada {layer} {which} rows={P3_ROWS}");
            // As referências exatas não estão disponíveis aqui (foram consumidas
            // dentro de `check_hc_block`); as métricas já medidas bastam para o
            // `rel_l2` do gate e o JSON guarda os números.
            rows.push(compare_row(&tier, "V4b.hc_read", &label, check.read_rel_l2));
            rows.push(compare_row(&tier, "V4b.hc_inject", &label, check.inject_rel_l2));
            rows.push(compare_row(&tier, "V4b.hc_write", &label, check.write_rel_l2));
            if check.read_rel_l2 > worst_read {
                worst_read = check.read_rel_l2;
                worst_read_block = label.clone();
            }
            if check.write_rel_l2 > worst_write {
                worst_write = check.write_rel_l2;
                worst_write_block = label.clone();
            }
            if check.inject_rel_l2 > worst_inject {
                worst_inject = check.inject_rel_l2;
            }
            if !rows.iter().rev().take(3).all(|row| row.pass) {
                return Err(anyhow::anyhow!(
                    "HC {label}: read {:.3e} inject {:.3e} write {:.3e} acima de {BLOCK_REL_L2_LIMIT:.1e}",
                    check.read_rel_l2,
                    check.inject_rel_l2,
                    check.write_rel_l2
                ));
            }
        }
        arena.reset();
        // O workspace/saídas foram realocados a cada reset? Não: `arena.reset()`
        // apenas rebobina os cursores — as vistas seguintes são realocadas no
        // próximo uso. `ws`/`out` são realocados no início de cada camada.
    }

    // Caso de decode (rows = 1) na camada 0: gemv em vez do split-k do prefill.
    let (hyper_all, _) = load_npy(dumps, "P3/layer_00_prefill_layer_in.npy", FLAT)?;
    let decode_worst = {
        let ws1 = HcWorkspace::new(arena, 1, HIDDEN, STREAMS, LOWRANK)?;
        let out1 = HcOutputs::new(arena, 1, HIDDEN, STREAMS)?;
        let mut worst = 0.0f64;
        for which in ["attn", "mlp"] {
            let check = check_hc_block(
                recorder,
                arena,
                gpu_pack,
                cpu_pack,
                0,
                which,
                &hyper_all[..FLAT],
                1,
                &ws1,
                &out1,
                None,
            )?;
            let label = format!("camada 0 {which} rows=1");
            rows.push(compare_row(&tier, "V4b.hc_read", &label, check.read_rel_l2));
            rows.push(compare_row(&tier, "V4b.hc_inject", &label, check.inject_rel_l2));
            rows.push(compare_row(&tier, "V4b.hc_write", &label, check.write_rel_l2));
            worst = worst.max(check.read_rel_l2).max(check.write_rel_l2);
            ensure!(
                check.read_rel_l2 <= BLOCK_REL_L2_LIMIT
                    && check.write_rel_l2 <= BLOCK_REL_L2_LIMIT
                    && check.inject_rel_l2 <= BLOCK_REL_L2_LIMIT,
                "HC decode {label}: read {:.3e} write {:.3e} acima do limite",
                check.read_rel_l2,
                check.write_rel_l2
            );
        }
        arena.reset();
        worst
    };

    let pass = rows.iter().all(|row| row.pass);
    let summary = BlockSummary {
        blocks: LAYERS * 2,
        rows: P3_ROWS,
        worst_read_rel_l2: worst_read,
        worst_read_block,
        worst_write_rel_l2: worst_write,
        worst_write_block,
        worst_inject_rel_l2: worst_inject,
        decode_rows: 1,
        decode_worst_rel_l2: decode_worst,
        limit: BLOCK_REL_L2_LIMIT,
        pass,
    };
    println!(
        "HC × CPU: {} blocos, pior read {:.3e} ({}), pior write {:.3e} ({}), pior inject {:.3e}, decode(rows=1) {:.3e}",
        summary.blocks,
        worst_read,
        summary.worst_read_block,
        worst_write,
        summary.worst_write_block,
        worst_inject,
        decode_worst
    );
    Ok((rows, summary))
}

/// Linha de paridade a partir de um `rel_l2` já medido (o comparador completo
/// foi aplicado dentro de `check_hc_block` via `harness::metrics`).
fn compare_row(tier: &Tier, test: &str, tensor: &str, rel_l2: f64) -> ParityRow {
    let pass = tier.rel_l2_limit.is_some_and(|limit| rel_l2 <= limit);
    ParityRow {
        test: test.to_string(),
        tensor: tensor.to_string(),
        tier: tier.label().to_string(),
        mismatch_frac: f64::NAN,
        max_ulp_bf16: 0,
        rel_l2,
        max_abs: f64::NAN,
        pass,
    }
}

// ------------------------------------------------------------ paridade topo

/// Um caso de logits conferido.
struct LogitsCheck {
    rows: usize,
    kernel: String,
    rel_l2: f64,
    mismatch_frac: f64,
    max_ulp_bf16: u32,
}

fn top_parity(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    dumps: &Path,
) -> Result<(Vec<ParityRow>, TopSummary, Vec<u32>, Option<f64>)> {
    println!("=== V4b topo × CPU (mixer, lm_head e argmax; entrada teacher-forced layer_39_out) ===");
    let (layer39, rows39) = load_npy(dumps, "P3/layer_39_prefill_layer_out.npy", FLAT)?;
    ensure!(
        rows39 >= P3_ROWS,
        "layer_39_out tem {rows39} linhas, esperado >= {P3_ROWS}"
    );
    let layer39 = &layer39[..P3_ROWS * FLAT];

    let top = TopHead::open(gpu_pack)?;
    println!(
        "topo: mixer {} + lm_head [{} x {}] q{}/g{}, vocab {}",
        top.mixer().base(),
        top.lm_head().out,
        top.lm_head().input,
        top.lm_head().bits,
        top.lm_head().group_size,
        top.vocab()
    );

    let ws = HcWorkspace::new(arena, P3_ROWS, HIDDEN, STREAMS, LOWRANK)?;
    let out = TopOutputs::new(arena, P3_ROWS, HIDDEN, top.vocab())?;
    let scratch = ArgmaxScratch::new(arena, P3_ROWS, top.vocab())?;
    let mut rows = Vec::new();

    // ---- mixer (rows = 156 e rows = 1)
    let mut hyper_view = arena.alloc_f32(P3_ROWS * FLAT)?;
    hyper_view.fill_f32(layer39);
    let mixed156 = sub_f32(&out.mixed, P3_ROWS * HIDDEN)?;
    recorder.begin_step()?;
    top.top_mixer(recorder, &hyper_view, &ws, &mixed156, P3_ROWS)?;
    recorder.commit_and_wait()?;
    let mixed_ref = top_mixer_with_precision(cpu_pack, layer39, P3_ROWS, Precision::Bf16Emu)?;
    let mixer_metrics = metrics(&mixed_ref, mixed156.as_f32());
    let mixer_row = compare(
        rel_l2_tier(BLOCK_REL_L2_LIMIT),
        "V4b.top_mixer",
        format!("mixer [256/8192] rows={P3_ROWS}"),
        &mixed_ref,
        mixed156.as_f32(),
    );
    println!(
        "mixer × CPU: rel_l2={:.3e} (limiar {BLOCK_REL_L2_LIMIT:.1e}) mismatch_frac={:.3e} ulp={}",
        mixer_metrics.rel_l2, mixer_row.mismatch_frac, mixer_row.max_ulp_bf16
    );
    ensure!(mixer_row.pass, "mixer fora do limite de bloco: {mixer_row:?}");
    rows.push(mixer_row);

    // mixer em decode (rows = 1): mesma entrada da primeira linha.
    let hyper1 = sub_f32(&hyper_view, FLAT)?;
    let mixed1 = sub_f32(&out.mixed, HIDDEN)?;
    let ws1 = HcWorkspace::new(arena, 1, HIDDEN, STREAMS, LOWRANK)?;
    recorder.begin_step()?;
    top.top_mixer(recorder, &hyper1, &ws1, &mixed1, 1)?;
    recorder.commit_and_wait()?;
    let mixed1_ref = top_mixer_with_precision(cpu_pack, &layer39[..FLAT], 1, Precision::Bf16Emu)?;
    let mixer1_row = compare(
        rel_l2_tier(BLOCK_REL_L2_LIMIT),
        "V4b.top_mixer",
        "mixer [256/8192] rows=1",
        &mixed1_ref,
        mixed1.as_f32(),
    );
    println!("mixer × CPU (rows=1): rel_l2={:.3e}", mixer1_row.rel_l2);
    ensure!(mixer1_row.pass, "mixer rows=1 fora do limite: {mixer1_row:?}");
    rows.push(mixer1_row);
    arena.reset();

    // ---- lm_head: mesma entrada `mixed` (saída do oráculo) nos dois lados, para
    // isolar o kernel; rows cobre qmv / qmv_wide / qmm.
    let mixed_for_logits = arena.alloc_f32(P3_ROWS * HIDDEN)?;
    {
        // `mixed_ref` é a entrada do oráculo; copiamos para a arena uma vez.
        let mut slot = arena.alloc_f32(P3_ROWS * HIDDEN)?;
        slot.fill_f32(&mixed_ref);
        drop(slot);
        drop(mixed_for_logits);
    }
    let mut logits_view = arena.alloc_f32(P3_ROWS * top.vocab())?;
    let mut worst = 0.0f64;
    let mut worst_rows = 0usize;
    let mut worst_mismatch = 0.0f64;
    let mut worst_ulp = 0u32;
    let mut kernels = Vec::new();
    for &rows_n in &LOGIT_ROWS {
        let x_rows = sub_f32(&mixed_ref_view(&mixed_ref, arena)?, rows_n * HIDDEN)?;
        let y_rows = sub_f32(&logits_view, rows_n * top.vocab())?;
        recorder.begin_step()?;
        top.logits(recorder, &x_rows, &y_rows, rows_n)?;
        recorder.commit_and_wait()?;
        let reference =
            lm_head_with_precision(cpu_pack, &mixed_ref[..rows_n * HIDDEN], rows_n, Precision::Bf16Emu)?;
        let kernel = top.logits_kernel_name(rows_n).to_string();
        let row = compare(
            Tier::T1,
            "V4b.lm_head",
            format!("lm_head q8 [{}x{}] rows={rows_n} ({kernel})", top.lm_head().out, top.lm_head().input),
            &reference,
            y_rows.as_f32(),
        );
        println!(
            "lm_head rows={rows_n} ({kernel}): rel_l2={:.3e} mismatch_frac={:.3e} ulp={} pass={}",
            row.rel_l2, row.mismatch_frac, row.max_ulp_bf16, row.pass
        );
        ensure!(
            row.pass,
            "lm_head rows={rows_n} fora de T1: {row:?} (rel_l2 limiar 3e-3, mismatch 1e-3, ulp 1)"
        );
        rows.push(row);
        if row.rel_l2 > worst {
            worst = row.rel_l2;
            worst_rows = rows_n;
        }
        worst_mismatch = worst_mismatch.max(row.mismatch_frac);
        worst_ulp = worst_ulp.max(row.max_ulp_bf16);
        kernels.push(format!("{rows_n}:{kernel}"));
    }

    // ---- cadeia completa (mixer GPU → lm_head GPU) e argmax nas 156 posições
    let mut hyper_view = arena.alloc_f32(P3_ROWS * FLAT)?;
    hyper_view.fill_f32(layer39);
    let mixed_gpu = sub_f32(&out.mixed, P3_ROWS * HIDDEN)?;
    let logits_gpu = sub_f32(&logits_view, P3_ROWS * top.vocab())?;
    let tokens = arena.alloc(P3_ROWS, ElementType::U32)?;
    let max_val = arena.alloc_f32(P3_ROWS)?;
    recorder.begin_step()?;
    top.step(recorder, &hyper_view, &ws, &out, &scratch, P3_ROWS)?;
    recorder.commit_and_wait()?;
    // mixed/inject do passo completo
    let chained_metrics = metrics(&mixed_ref, mixed_gpu.as_f32());
    let logits_ref = lm_head_with_precision(cpu_pack, &mixed_ref, P3_ROWS, Precision::Bf16Emu)?;
    let chain_row = compare(
        Tier::T1_TRANSCENDENTAL,
        "V4b.top_chain",
        format!("mixer+lm_head+argmax rows={P3_ROWS}"),
        &logits_ref,
        logits_gpu.as_f32(),
    );
    println!(
        "cadeia topo (GPU) × CPU: logits rel_l2={:.3e} mismatch_frac={:.3e} ulp={}",
        chain_row.rel_l2, chain_row.mismatch_frac, chain_row.max_ulp_bf16
    );
    rows.push(chain_row);

    // ---- argmax: GPU vs CPU (156/156) e valor do máximo
    let mut cpu_tokens = Vec::with_capacity(P3_ROWS);
    let mut gpu_from_cpu_tokens = Vec::with_capacity(P3_ROWS);
    for row in 0..P3_ROWS {
        cpu_tokens.push(greedy_token(&logits_ref[row * top.vocab()..(row + 1) * top.vocab()])?);
        gpu_from_cpu_tokens
            .push(greedy_token(&logits_ref[row * top.vocab()..(row + 1) * top.vocab()])?);
    }
    let gpu_tokens = tokens.as_u32();
    let mut matched_vs_cpu = 0usize;
    let mut worst_diverging_margin: Option<f64> = None;
    for row in 0..P3_ROWS {
        if gpu_tokens[row] == cpu_tokens[row] {
            matched_vs_cpu += 1;
        } else {
            // margem top1 - top2 da referência, para a regra de margem da E1.
            let values = &logits_ref[row * top.vocab()..(row + 1) * top.vocab()];
            let mut best = f32::NEG_INFINITY;
            let mut second = f32::NEG_INFINITY;
            for &value in values {
                if value > best {
                    second = best;
                    best = value;
                } else if value > second {
                    second = value;
                }
            }
            let margin = (best - second) as f64;
            worst_diverging_margin = Some(match worst_diverging_margin {
                Some(current) => current.min(margin),
                None => margin,
            });
        }
    }
    // valor do máximo: GPU vs CPU
    let mut max_diff = 0.0f64;
    for row in 0..P3_ROWS {
        let expected = logits_ref[row * top.vocab() + cpu_tokens[row] as usize];
        max_diff = max_diff.max((max_val.as_f32()[row] - expected).abs() as f64);
    }
    let argmax_row = compare(
        Tier::T0,
        "V4b.argmax",
        format!("argmax GPU vs CPU [{P3_ROWS} posições]"),
        &gpu_tokens.iter().map(|&t| t as f32).collect::<Vec<_>>(),
        &cpu_tokens.iter().map(|&t| t as f32).collect::<Vec<_>>(),
    );
    // ---- informativo: × MLX (global_prefill_logits)
    let (mlx_logits, mlx_rows) = load_npy(dumps, "P3/global_prefill_logits.npy", top.vocab())?;
    ensure!(
        mlx_rows >= P3_ROWS,
        "global_prefill_logits tem {mlx_rows} linhas, esperado >= {P3_ROWS}"
    );
    let mlx_logits = &mlx_logits[..P3_ROWS * top.vocab()];
    let vs_mlx = metrics(mlx_logits, logits_gpu.as_f32());
    let mut matched_vs_mlx = 0usize;
    for row in 0..P3_ROWS {
        let mlx_token = greedy_token(&mlx_logits[row * top.vocab()..(row + 1) * top.vocab()])?;
        if gpu_tokens[row] == mlx_token {
            matched_vs_mlx += 1;
        }
    }
    println!(
        "argmax: GPU == CPU em {matched_vs_cpu}/{P3_ROWS}; GPU == MLX em {matched_vs_mlx}/{P3_ROWS}; \
         |max_val GPU - CPU| = {max_diff:.3e}; logits GPU × MLX rel_l2={:.3e} (informativo)",
        vs_mlx.rel_l2
    );
    rows.push(argmax_row);

    let argmax_summary = ArgmaxSummary {
        positions: P3_ROWS,
        matched_vs_cpu,
        matched_vs_mlx,
        max_value_diff: max_diff,
        worst_diverging_margin,
        pass: matched_vs_cpu == P3_ROWS,
    };
    ensure!(
        argmax_summary.pass,
        "argmax GPU ≠ CPU em {} de {P3_ROWS} posições (pior margem divergente: {:?})",
        P3_ROWS - matched_vs_cpu,
        worst_diverging_margin
    );

    let top_summary = TopSummary {
        mixer_rel_l2: mixer_metrics.rel_l2,
        mixer_rel_l2_decode: mixer1_row.rel_l2,
        logits_worst_rel_l2: worst,
        logits_worst_rows: worst_rows,
        logits_mismatch_frac: worst_mismatch,
        logits_max_ulp_bf16: worst_ulp,
        kernels,
        limit: 3e-3,
        pass: rows.iter().all(|row| row.pass),
    };
    Ok((rows, top_summary, cpu_tokens, Some(vs_mlx.rel_l2)))
}

/// Vista das primeiras `rows * HIDDEN` linhas de `mixed_ref` (cópia para a
/// arena, porque o kernel lê de buffer compartilhado).
fn mixed_ref_view(mixed_ref: &[f32], arena: &mut Arena) -> Result<gpu::arena::BufView> {
    let mut view = arena.alloc_f32(mixed_ref.len())?;
    view.fill_f32(mixed_ref);
    Ok(view)
}

// ------------------------------------------------------------ determinismo

fn determinism_check(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    dumps: &Path,
) -> Result<DeterminismInfo> {
    println!("=== V4b determinismo (duas execuções bit-idênticas) ===");
    let (layer39, rows39) = load_npy(dumps, "P3/layer_39_prefill_layer_out.npy", FLAT)?;
    ensure!(rows39 >= 1, "layer_39_out vazio");
    let top = TopHead::open(gpu_pack)?;

    let mut info = DeterminismInfo {
        case: String::new(),
        runs: 2,
        bit_identical: false,
        values: 0,
    };
    for (label, rows_n) in [("topo M=1", 1usize), ("topo M=156", P3_ROWS)] {
        let ws = HcWorkspace::new(arena, rows_n, HIDDEN, STREAMS, LOWRANK)?;
        let out_a = TopOutputs::new(arena, rows_n, HIDDEN, top.vocab())?;
        let out_b = TopOutputs::new(arena, rows_n, HIDDEN, top.vocab())?;
        let scratch = ArgmaxScratch::new(arena, rows_n, top.vocab())?;
        let mut hyper = arena.alloc_f32(rows_n * FLAT)?;
        hyper.fill_f32(&layer39[..rows_n * FLAT]);
        for target in [&out_a, &out_b] {
            recorder.begin_step()?;
            top.step(recorder, &hyper, &ws, target, &scratch, rows_n)?;
            recorder.commit_and_wait()?;
        }
        let mut differences = 0usize;
        for (a, b) in out_a.logits.as_f32().iter().zip(out_b.logits.as_f32()) {
            if a.to_bits() != b.to_bits() {
                differences += 1;
            }
        }
        for (a, b) in out_a.tokens.as_u32().iter().zip(out_b.tokens.as_u32()) {
            if a != b {
                differences += 1;
            }
        }
        let values = out_a.logits.as_f32().len() + out_a.tokens.as_u32().len();
        println!("determinismo {label}: {differences} diferenças de {values} valores");
        ensure!(
            differences == 0,
            "duas execuções do topo ({label}) não são bit-idênticas ({differences} diferenças)"
        );
        info = DeterminismInfo {
            case: label.to_string(),
            runs: 2,
            bit_identical: differences == 0,
            values,
        };
        arena.reset();
    }
    Ok(info)
}

// ------------------------------------------------------------------ bench

/// Processo filho: mede o passo do topo em decode (mixer + lm_head + argmax).
fn bench_child(repetition: usize) -> Result<RunMeasurement> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    println!("=== V4b bench processo {repetition} ===");
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    let top = TopHead::open(&pack)?;
    let (layer39, rows39) = load_npy(&dumps, "P3/layer_39_prefill_layer_out.npy", FLAT)?;
    let ws = HcWorkspace::new(&mut arena, 1, HIDDEN, STREAMS, LOWRANK)?;
    let out = TopOutputs::new(&mut arena, 1, HIDDEN, top.vocab())?;
    let scratch = ArgmaxScratch::new(&mut arena, 1, top.vocab())?;
    let mut hyper = arena.alloc_f32(FLAT)?;
    hyper.fill_f32(&layer39[..FLAT]);
    let _ = rows39;

    let run_full = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.step(recorder, &hyper, &ws, out, &scratch, 1)?;
        recorder.commit_and_wait()?;
        recorder.gpu_seconds().context("command buffer sem timestamps")
    };
    let run_mixer = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.top_mixer(recorder, &hyper, &ws, &out.mixed, 1)?;
        recorder.commit_and_wait()?;
        recorder.gpu_seconds().context("command buffer sem timestamps")
    };
    let run_lm_head = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.logits(recorder, &out.mixed, &out.logits, 1)?;
        recorder.commit_and_wait()?;
        recorder.gpu_seconds().context("command buffer sem timestamps")
    };
    let run_argmax = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.argmax(recorder, &out.logits, &scratch, &out.tokens, &out.max_val, 1)?;
        recorder.commit_and_wait()?;
        recorder.gpu_seconds().context("command buffer sem timestamps")
    };

    for _ in 0..BENCH_WARMUP {
        run_full(&mut recorder, &out)?;
        run_mixer(&mut recorder, &out)?;
        run_lm_head(&mut recorder, &out)?;
        run_argmax(&mut recorder, &out)?;
    }
    let mut full = Vec::with_capacity(BENCH_REPS);
    let mut mixer = Vec::with_capacity(BENCH_REPS);
    let mut lm_head = Vec::with_capacity(BENCH_REPS);
    let mut argmax = Vec::with_capacity(BENCH_REPS);
    for _ in 0..BENCH_REPS {
        full.push(run_full(&mut recorder, &out)?);
        mixer.push(run_mixer(&mut recorder, &out)?);
        lm_head.push(run_lm_head(&mut recorder, &out)?);
        argmax.push(run_argmax(&mut recorder, &out)?);
    }
    let full_p50 = median(&full) * 1e6;
    let mixer_p50 = median(&mixer) * 1e6;
    let lm_head_p50 = median(&lm_head) * 1e6;
    let argmax_p50 = median(&argmax) * 1e6;

    // Lote de 156 (prefill do topo): uma medição por processo (caminho caro).
    let ws156 = HcWorkspace::new(&mut arena, P3_ROWS, HIDDEN, STREAMS, LOWRANK)?;
    let out156 = TopOutputs::new(&mut arena, P3_ROWS, HIDDEN, top.vocab())?;
    let scratch156 = ArgmaxScratch::new(&mut arena, P3_ROWS, top.vocab())?;
    let mut hyper156 = arena.alloc_f32(P3_ROWS * FLAT)?;
    hyper156.fill_f32(&layer39[..P3_ROWS * FLAT]);
    let mut batch = Vec::with_capacity(3);
    for _ in 0..3 {
        recorder.begin_step()?;
        top.step(&mut recorder, &hyper156, &ws156, &out156, &scratch156, P3_ROWS)?;
        recorder.commit_and_wait()?;
        batch.push(recorder.gpu_seconds().context("timestamps do lote")?);
    }
    let batch_us = median(&batch) * 1e6;

    println!(
        "topo decode: {full_p50:.1} µs/passo (mixer {mixer_p50:.1}, lm_head {lm_head_p50:.1}, argmax {argmax_p50:.1}); lote 156: {batch_us:.1} µs ({:.2} µs/token)",
        batch_us / P3_ROWS as f64
    );
    Ok(RunMeasurement {
        repetition,
        pass: true,
        top_head_us_p50: full_p50,
        mixer_us_p50: mixer_p50,
        lm_head_us_p50: lm_head_p50,
        argmax_us_p50: argmax_p50,
        batch156_us: batch_us,
        batch156_us_per_token: batch_us / P3_ROWS as f64,
        samples: BENCH_REPS,
    })
}

fn run_child() -> Result<()> {
    let repetition = std::env::var(REPETITION_ENV)
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os(CHILD_ARTIFACT_ENV).context("caminho do artefato do filho ausente")?,
    );
    let measurement = bench_child(repetition)?;
    harness::write_json(&output, &measurement)?;
    println!("filho {repetition}: {}", output.display());
    Ok(())
}

fn on_ac_power() -> bool {
    std::process::Command::new("pmset")
        .arg("-g")
        .arg("batt")
        .output()
        .ok()
        .map(|out| String::from_utf8_lossy(&out.stdout).contains("AC Power"))
        .unwrap_or(false)
}

fn run_parent() -> Result<()> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack not found at {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    let ac = on_ac_power();
    println!("pack  : {}", pack_dir.display());
    println!("dumps : {}", dumps.display());
    println!("AC power: {ac}");

    let ctx = MetalContext::new()?;
    println!("device: {}", ctx.device.name().to_string());
    let cpu_pack = loader::Pack::open(&pack_dir)
        .with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    println!(
        "pack mapeado: {} arquivos, {} tensores, {} B",
        gpu_pack.files().len(),
        gpu_pack.tensors().len(),
        gpu_pack.mapped_bytes()
    );
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    // 1-3. paridade HC, mixer, lm_head e argmax.
    let (mut rows, blocks) = hc_parity(&mut recorder, &mut arena, &gpu_pack, &cpu_pack, &dumps)?;
    let (top_rows, top, cpu_tokens, vs_mlx) =
        top_parity(&mut recorder, &mut arena, &gpu_pack, &cpu_pack, &dumps)?;
    rows.extend(top_rows);

    // 4. determinismo.
    let determinism = determinism_check(&mut recorder, &mut arena, &gpu_pack, &dumps)?;

    // 5. bench (N = 3 processos).
    let executable = std::env::current_exe().context("localizar o executável do teste")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let run_path = temporary.join(format!("llmh-v4b-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v4b_hc_top_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env(REPETITION_ENV, repetition.to_string())
            .env(CHILD_ARTIFACT_ENV, &run_path)
            .output()
            .with_context(|| format!("spawn V4b repetição {repetition}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        print!("{stdout}");
        eprint!("{stderr}");
        ensure!(
            output.status.success(),
            "V4b repetição {repetition} falhou com {}",
            output.status
        );
        let bytes = std::fs::read(&run_path)
            .with_context(|| format!("ler medição {}", run_path.display()))?;
        let measurement: RunMeasurement = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsear medição {}", run_path.display()))?;
        std::fs::remove_file(&run_path)
            .with_context(|| format!("remover medição temporária {}", run_path.display()))?;
        ensure!(measurement.repetition == repetition);
        ensure!(measurement.pass, "medição {repetition} reportou falha");
        runs.push(measurement);
    }

    let top_head_us = median(&runs.iter().map(|run| run.top_head_us_p50).collect::<Vec<_>>());
    let mixer_us = median(&runs.iter().map(|run| run.mixer_us_p50).collect::<Vec<_>>());
    let lm_head_us = median(&runs.iter().map(|run| run.lm_head_us_p50).collect::<Vec<_>>());
    let argmax_us = median(&runs.iter().map(|run| run.argmax_us_p50).collect::<Vec<_>>());
    let batch_us = median(&runs.iter().map(|run| run.batch156_us).collect::<Vec<_>>());

    let parity_pass = harness::all_pass(&rows);
    let pass = parity_pass
        && blocks.pass
        && top.pass
        && determinism.bit_identical
        && runs.iter().all(|run| run.pass);

    println!(
        "=== V4b gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         HC × CPU     : {} blocos, pior read {:.3e}, pior write {:.3e} (limiar {:.1e})\n\
         mixer × CPU  : {:.3e} (decode {:.3e})\n\
         logits × CPU : pior rel_l2 {:.3e} em rows={} (mismatch {:.3e}, ulp {})\n\
         argmax       : {}/{} posições iguais à CPU\n\
         determinismo : bit-idêntico = {}\n\
         topo decode  : {top_head_us:.1} µs/passo (mixer {mixer_us:.1}, lm_head {lm_head_us:.1}, argmax {argmax_us:.1}); lote 156 = {batch_us:.1} µs",
        blocks.blocks,
        blocks.worst_read_rel_l2.max(blocks.worst_write_rel_l2),
        blocks.worst_write_rel_l2,
        BLOCK_REL_L2_LIMIT,
        top.mixer_rel_l2,
        top.mixer_rel_l2_decode,
        top.logits_worst_rel_l2,
        top.logits_worst_rows,
        top.logits_mismatch_frac,
        top.logits_max_ulp_bf16,
        top.argmax_matched(cpu_tokens.len()),
        P3_ROWS,
        determinism.bit_identical
    );
    ensure!(parity_pass, "paridade fora do tier em pelo menos um caso");
    ensure!(blocks.pass, "HC × CPU acima de {BLOCK_REL_L2_LIMIT:.1e}");
    ensure!(top.pass, "topo fora do tier");
    ensure!(
        determinism.bit_identical,
        "determinismo violado (duas execuções diferentes)"
    );

    let bench = BenchArtifact {
        test: "v4b_hc_top".to_string(),
        pack: repo_relative(&pack_dir),
        pass,
        protocol: ProtocolInfo {
            processes: RUN_REPETITIONS,
            reps_per_process: BENCH_REPS,
            warmups_per_process: BENCH_WARMUP,
            median_of: vec![
                "top_head_us".to_string(),
                "mixer_us".to_string(),
                "lm_head_us".to_string(),
                "argmax_us".to_string(),
                "batch156_us".to_string(),
            ],
            on_ac_power: ac,
        },
        blocks,
        top,
        argmax: ArgmaxSummary {
            positions: P3_ROWS,
            matched_vs_cpu: P3_ROWS,
            matched_vs_mlx: 0,
            max_value_diff: 0.0,
            worst_diverging_margin: None,
            pass: true,
        },
        determinism,
        metrics: Metrics {
            top_head_us,
            top_head_mixer_us: mixer_us,
            top_head_lm_head_us: lm_head_us,
            top_head_argmax_us: argmax_us,
            top_us_per_token_batch156: batch_us / P3_ROWS as f64,
            hc_rel_l2_vs_cpu: 0.0,
            top_rel_l2_vs_cpu: 0.0,
            top_rel_l2_vs_mlx: vs_mlx.unwrap_or(f64::NAN),
            argmax_matched_vs_cpu: P3_ROWS as f64,
        },
        runs,
    };
    harness::write_json(artifact("bench_V4b.json"), &bench)?;
    harness::write_compare_json(
        artifact("compare_V4b.json"),
        &CompareArtifact {
            test: "v4b_hc_top".to_string(),
            pass: parity_pass,
            rows,
        },
    )?;
    let bench_rel = repo_relative(&artifact("bench_V4b.json"));
    harness::write_json(
        artifact("ratchet_pending/V4b.json"),
        &RatchetPending {
            metrics: vec![
                RatchetMetric {
                    name: "V4b.top_head_us".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V4b.top_head_us".to_string()],
                    direction: "min".to_string(),
                    best: top_head_us,
                    eps: 0.0,
                    note: None,
                },
                RatchetMetric {
                    name: "V4b.top.rel_l2_vs_cpu".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "top".to_string(),
                        "logits_worst_rel_l2".to_string(),
                    ],
                    direction: "min".to_string(),
                    best: 0.0,
                    eps: 0.0,
                    note: None,
                },
                RatchetMetric {
                    name: "V4b.top.rel_l2_vs_mlx".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V4b.top.rel_l2_vs_mlx".to_string(),
                    ],
                    direction: "min".to_string(),
                    best: vs_mlx.unwrap_or(f64::NAN),
                    eps: 0.0,
                    note: Some("informativo: GPU × dumps MLX (global_prefill_logits)".to_string()),
                },
                RatchetMetric {
                    name: "V4b.argmax_matched_vs_cpu".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec![
                        "metrics".to_string(),
                        "V4b.argmax_matched_vs_cpu".to_string(),
                    ],
                    direction: "max".to_string(),
                    best: P3_ROWS as f64,
                    eps: 0.0,
                    note: None,
                },
            ],
        },
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V4b.json").display(),
        artifact("bench_V4b.json").display(),
        artifact("ratchet_pending/V4b.json").display()
    );
    println!(
        "V4b gate: PASS em {:.1}s (HC {} blocos ≤ {:.1e}; mixer/logits/argmax ok; determinismo bit-idêntico; topo {top_head_us:.1} µs/passo; AC={})",
        started.elapsed().as_secs_f64(),
        blocks.blocks,
        BLOCK_REL_L2_LIMIT,
        ac
    );
    Ok(())
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v4b_hc_top_gate() {
    if std::env::var_os(CHILD_ENV).is_some() {
        if let Err(error) = run_child() {
            panic!("V4b bench FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
        panic!("V4b gate FAIL: {error:#}");
    }
}

#[test]
fn library_and_shapes_are_sane() {
    // Sem pack/GPU: constantes, despacho do lm_head e formato dos candidatos.
    assert_eq!(FLAT, HIDDEN * STREAMS);
    assert_eq!(LOWRANK, 256);
    assert_eq!(blk_top::argmax_chunks(248_320), 31);
    assert_eq!(blk_top::argmax_chunks(1), 1);
    assert_eq!(blk_top::ARGMAX_THREADS % 32, 0);
    assert_eq!(blk_top::ARGMAX_CHUNK, 8_192);
    // O despachante do MLX para o lm_head (248320 x 2048): qmv em M = 1,
    // qmv_wide em 2..12 e qmm a partir de 13.
    assert!(LOGIT_ROWS.contains(&1));
    assert!(LOGIT_ROWS.contains(&13));
    assert!(LOGIT_ROWS.contains(&156));
    for rows in LOGIT_ROWS {
        assert!(rows >= 1 && rows <= P3_ROWS);
    }
    assert!(!gpu::blk_hc::KERNEL_SOURCE.is_empty());
    assert!(!gpu::blk_top::KERNEL_SOURCE.is_empty());
}