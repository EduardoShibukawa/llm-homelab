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
//!    divergentes registrada;
//! 5. **determinismo**: duas execuções bit-idênticas (top head M = 1 e M = 156);
//! 6. **`V4b.top_head_us`** (min): passo do topo em decode (mixer + lm_head q8 +
//!    argmax), protocolo N = 3 processos / mediana, tomada AC, timestamps de
//!    GPU; fração mixer/lm_head/argmax registrada;
//! 7. informativo (não é gate): logits do topo GPU × dumps MLX
//!    (`global_prefill_logits`) e argmax GPU × argmax do MLX.
//!
//! Nenhum `arena.reset()` no meio das medições: as vistas sobrevivem a ele, mas
//! realocações posteriores reutilizariam os mesmos bytes (aliasing) — todas as
//! vistas são alocadas uma vez e reutilizadas por preenchimento.
//!
//! Artefatos: `compare_V4b.json`, `bench_V4b.json` e
//! `ratchet_pending/V4b.json`.

#![allow(clippy::too_many_arguments)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::blk_hc::{HcBlock, HcOutputs, HcWorkspace};
use gpu::blk_top::{self, ArgmaxScratch, TopHead, TopOutputs, pipeline_cache};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, TierKind, compare, metrics, ulp_distance};
use gpu::k_attn::sub_f32;
use gpu::pack::GpuPack;
use harness_io::npy::read_npy_f32;
use objc2_metal::MTLDevice;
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

/// Lê um `.npy` 2-D de `dumps` e devolve `(valores, linhas)`.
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
    worst_inject_rel_l2: f64,
    worst_write_rel_l2: f64,
    worst_write_block: String,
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
    /// cadeia mixer+lm_head (GPU) × CPU.
    chain_rel_l2: f64,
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

/// Buffers reutilizados por todos os blocos HC (uma linha de 156 posições).
struct HcBuffers {
    ws: HcWorkspace,
    out: HcOutputs,
    hyper: BufView,
    write: BufView,
}

impl HcBuffers {
    fn new(arena: &mut Arena, capacity: usize) -> Result<Self> {
        Ok(Self {
            ws: HcWorkspace::new(arena, capacity, HIDDEN, STREAMS, LOWRANK)?,
            out: HcOutputs::new(arena, capacity, HIDDEN, STREAMS)?,
            hyper: arena.alloc_f32(capacity * FLAT)?,
            write: arena.alloc_f32(capacity * FLAT)?,
        })
    }
}

/// Confere um bloco HC (GPU × CPU-`Bf16Emu`) com `rows` linhas reais do P3.
///
/// O `block_out` do `hc_write` é a própria saída `mixed` do `hc_read` — uma
/// ativação real `[rows, hidden]` de magnitude compatível com a saída de bloco:
/// o dump P3 não carrega as saídas intermediárias de attn/mlp, e o `hc_write` é
/// uma operação elemento a elemento cuja paridade GPU × CPU não depende da
/// proveniência semântica da entrada.
#[allow(clippy::too_many_arguments)]
fn check_hc_block(
    recorder: &mut Recorder<'_>,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    layer: usize,
    which: &str,
    hyper: &[f32],
    rows: usize,
    buffers: &mut HcBuffers,
) -> Result<[ParityRow; 3]> {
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

    // Preenche a entrada (vista mutável dono do buffer).
    {
        let mut hyper_view = buffers.hyper.clone();
        hyper_view.rebind(buffers.hyper.offset(), rows * FLAT, 4);
        hyper_view.fill_f32(hyper);
    }
    let hyper_view = sub_f32(&buffers.hyper, rows * FLAT)?;
    let mixed_view = sub_f32(&buffers.out.mixed, rows * HIDDEN)?;
    let inject_view = sub_f32(&buffers.out.inject, rows * STREAMS)?;
    let write_view = sub_f32(&buffers.write, rows * FLAT)?;
    recorder.begin_step()?;
    block.read(recorder, &hyper_view, &buffers.ws, &buffers.out, rows)?;
    block.write(
        recorder,
        &hyper_view,
        &mixed_view,
        &inject_view,
        &write_view,
        rows,
    )?;
    recorder.commit_and_wait()?;

    let label = format!("camada {layer} {which} rows={rows}");
    let tier = rel_l2_tier(BLOCK_REL_L2_LIMIT);
    Ok([
        compare(tier, "V4b.hc_read", &label, &mixed_ref, mixed_view.as_f32()),
        compare(tier, "V4b.hc_inject", &label, &inject_ref, inject_view.as_f32()),
        compare(tier, "V4b.hc_write", &label, &written_ref, write_view.as_f32()),
    ])
}

/// Paridade HC de todos os 80 blocos (40 camadas × attn/mlp) + o caso de decode
/// da camada 0.
fn hc_parity(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    dumps: &Path,
) -> Result<(Vec<ParityRow>, BlockSummary)> {
    println!(
        "=== V4b HC × CPU-Bf16Emu ({LAYERS} camadas × attn/mlp, P3 teacher-forced, {} linhas) ===",
        P3_ROWS
    );
    let mut buffers = HcBuffers::new(arena, P3_ROWS)?;
    let mut rows = Vec::new();
    let mut worst_read = 0.0f64;
    let mut worst_read_block = String::new();
    let mut worst_inject = 0.0f64;
    let mut worst_write = 0.0f64;
    let mut worst_write_block = String::new();

    for layer in 0..LAYERS {
        let (hyper, source_rows) = load_npy(
            dumps,
            &format!("P3/layer_{layer:02}_prefill_layer_in.npy"),
            FLAT,
        )?;
        ensure!(
            source_rows >= P3_ROWS,
            "P3/layer_{layer:02} tem {source_rows} linhas, esperado >= {P3_ROWS}"
        );
        let hyper = &hyper[..P3_ROWS * FLAT];
        for which in ["attn", "mlp"] {
            let block_rows = check_hc_block(
                recorder,
                gpu_pack,
                cpu_pack,
                layer,
                which,
                hyper,
                P3_ROWS,
                &mut buffers,
            )?;
            for row in &block_rows {
                ensure!(
                    row.pass,
                    "HC camada {layer} {which}: {} com rel_l2={:.3e} acima de {BLOCK_REL_L2_LIMIT:.1e}",
                    row.tensor,
                    row.rel_l2
                );
            }
            worst_read = worst_read.max(block_rows[0].rel_l2);
            if block_rows[0].rel_l2 >= worst_read {
                worst_read = block_rows[0].rel_l2;
                worst_read_block = format!("camada {layer} {which}");
            }
            worst_inject = worst_inject.max(block_rows[1].rel_l2);
            if block_rows[2].rel_l2 >= worst_write {
                worst_write = block_rows[2].rel_l2;
                worst_write_block = format!("camada {layer} {which}");
            }
            rows.extend(block_rows);
        }
    }

    // Caso de decode (rows = 1) na camada 0: gemv em vez do split-k do prefill.
    let (hyper_all, _) = load_npy(dumps, "P3/layer_00_prefill_layer_in.npy", FLAT)?;
    let mut buffers1 = HcBuffers::new(arena, 1)?;
    let mut decode_worst = 0.0f64;
    for which in ["attn", "mlp"] {
        let block_rows = check_hc_block(
            recorder,
            gpu_pack,
            cpu_pack,
            0,
            which,
            &hyper_all[..FLAT],
            1,
            &mut buffers1,
        )?;
        for row in &block_rows {
            ensure!(
                row.pass,
                "HC decode camada 0 {which}: {} com rel_l2={:.3e} acima de {BLOCK_REL_L2_LIMIT:.1e}",
                row.tensor,
                row.rel_l2
            );
            decode_worst = decode_worst.max(row.rel_l2);
        }
        rows.extend(block_rows);
    }

    let pass = rows.iter().all(|row| row.pass);
    let summary = BlockSummary {
        blocks: LAYERS * 2,
        rows: P3_ROWS,
        worst_read_rel_l2: worst_read,
        worst_read_block,
        worst_inject_rel_l2: worst_inject,
        worst_write_rel_l2: worst_write,
        worst_write_block,
        decode_rows: 1,
        decode_worst_rel_l2: decode_worst,
        limit: BLOCK_REL_L2_LIMIT,
        pass,
    };
    println!(
        "HC × CPU: {} blocos, pior read {:.3e} ({}), pior inject {:.3e}, pior write {:.3e} ({}), decode(rows=1) {:.3e}",
        summary.blocks,
        worst_read,
        summary.worst_read_block,
        worst_inject,
        worst_write,
        summary.worst_write_block,
        decode_worst
    );
    Ok((rows, summary))
}

// ------------------------------------------------------------ paridade topo

fn top_parity(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    gpu_pack: &GpuPack,
    cpu_pack: &loader::Pack,
    dumps: &Path,
) -> Result<(Vec<ParityRow>, TopSummary, ArgmaxSummary, f64)> {
    println!("=== V4b topo × CPU (mixer, lm_head e argmax; entrada teacher-forced layer_39_out) ===");
    let (layer39, rows39) = load_npy(dumps, "P3/layer_39_prefill_layer_out.npy", FLAT)?;
    ensure!(
        rows39 >= P3_ROWS,
        "layer_39_out tem {rows39} linhas, esperado >= {P3_ROWS}"
    );
    let layer39 = &layer39[..P3_ROWS * FLAT];

    let top = TopHead::open(gpu_pack)?;
    println!(
        "topo: mixer {} + lm_head [{} x {}] q{}/g{} (vocab {})",
        top.mixer().base(),
        top.lm_head().out,
        top.lm_head().input,
        top.lm_head().bits,
        top.lm_head().group_size,
        top.vocab()
    );

    // Todas as vistas alocadas uma vez (sem reset no meio: aliasing de arena).
    let ws = HcWorkspace::new(arena, P3_ROWS, HIDDEN, STREAMS, LOWRANK)?;
    let out = TopOutputs::new(arena, P3_ROWS, HIDDEN, top.vocab())?;
    let scratch = ArgmaxScratch::new(arena, P3_ROWS, top.vocab())?;
    let mut hyper_view = arena.alloc_f32(P3_ROWS * FLAT)?;
    hyper_view.fill_f32(layer39);
    let mut mixed_x = arena.alloc_f32(P3_ROWS * HIDDEN)?;

    let mut rows = Vec::new();
    let tier = rel_l2_tier(BLOCK_REL_L2_LIMIT);

    // ---- 1. mixer em lote (rows = 156)
    let mixed156 = sub_f32(&out.mixed, P3_ROWS * HIDDEN)?;
    recorder.begin_step()?;
    top.top_mixer(recorder, &hyper_view, &ws, &mixed156, P3_ROWS)?;
    recorder.commit_and_wait()?;
    let mixed_ref = top_mixer_with_precision(cpu_pack, layer39, P3_ROWS, Precision::Bf16Emu)?;
    let mixer_row = compare(
        tier,
        "V4b.top_mixer",
        format!("mixer [256/8192] rows={P3_ROWS}"),
        &mixed_ref,
        mixed156.as_f32(),
    );
    println!(
        "mixer × CPU: rel_l2={:.3e} (limiar {BLOCK_REL_L2_LIMIT:.1e}) mismatch_frac={:.3e} ulp={}",
        mixer_row.rel_l2, mixer_row.mismatch_frac, mixer_row.max_ulp_bf16
    );
    ensure!(mixer_row.pass, "mixer fora do limite de bloco: {mixer_row:?}");
    rows.push(mixer_row);

    // ---- 2. mixer em decode (rows = 1)
    let ws1 = HcWorkspace::new(arena, 1, HIDDEN, STREAMS, LOWRANK)?;
    let hyper1 = sub_f32(&hyper_view, FLAT)?;
    let mixed1 = sub_f32(&out.mixed, HIDDEN)?;
    recorder.begin_step()?;
    top.top_mixer(recorder, &hyper1, &ws1, &mixed1, 1)?;
    recorder.commit_and_wait()?;
    let mixed1_ref = top_mixer_with_precision(cpu_pack, &layer39[..FLAT], 1, Precision::Bf16Emu)?;
    let mixer1_row = compare(
        tier,
        "V4b.top_mixer",
        "mixer [256/8192] rows=1",
        &mixed1_ref,
        mixed1.as_f32(),
    );
    println!("mixer × CPU (rows=1): rel_l2={:.3e}", mixer1_row.rel_l2);
    ensure!(mixer1_row.pass, "mixer rows=1 fora do limite: {mixer1_row:?}");
    let mixer1_rel = mixer1_row.rel_l2;
    rows.push(mixer1_row);

    // ---- 3. lm_head: mesma entrada (`mixed` do oráculo) nos dois lados, para
    // isolar o kernel; rows cobre qmv / qmv_wide / qmm.
    mixed_x.fill_f32(&mixed_ref);
    let mut worst = 0.0f64;
    let mut worst_rows = LOGIT_ROWS[0];
    let mut worst_mismatch = 0.0f64;
    let mut worst_ulp = 0u32;
    let mut kernels = Vec::new();
    for &rows_n in &LOGIT_ROWS {
        let x_rows = sub_f32(&mixed_x, rows_n * HIDDEN)?;
        let y_rows = sub_f32(&out.logits, rows_n * top.vocab())?;
        recorder.begin_step()?;
        top.logits(recorder, &x_rows, &y_rows, rows_n)?;
        recorder.commit_and_wait()?;
        let reference = lm_head_with_precision(
            cpu_pack,
            &mixed_ref[..rows_n * HIDDEN],
            rows_n,
            Precision::Bf16Emu,
        )?;
        let kernel = top.logits_kernel_name(rows_n).to_string();
        let row = compare(
            Tier::T1,
            "V4b.lm_head",
            format!(
                "lm_head q8 [{}x{}] rows={rows_n} ({kernel})",
                top.lm_head().out,
                top.lm_head().input
            ),
            &reference,
            y_rows.as_f32(),
        );
        println!(
            "lm_head rows={rows_n} ({kernel}): rel_l2={:.3e} mismatch_frac={:.3e} ulp={} pass={}",
            row.rel_l2, row.mismatch_frac, row.max_ulp_bf16, row.pass
        );
        ensure!(
            row.pass,
            "lm_head rows={rows_n} fora de T1: {row:?} (rel_l2<=3e-3, mismatch_frac<=1e-3, ulp<=1)"
        );
        rows.push(row.clone());
        if row.rel_l2 > worst {
            worst = row.rel_l2;
            worst_rows = rows_n;
        }
        worst_mismatch = worst_mismatch.max(row.mismatch_frac);
        worst_ulp = worst_ulp.max(row.max_ulp_bf16);
        kernels.push(format!("{rows_n}:{kernel}"));
    }

    // ---- 4. cadeia completa (mixer GPU → lm_head GPU → argmax) em 156 posições
    //
    // A cadeia é julgada pelo `rel_l2` da paridade por bloco (plano V1 §2), não
    // pelo T1 de ULP: o mixer tem ≤ 4 ULP BF16 de diferença (ver linha do
    // mixer acima) e o dot de 2048 termos do lm_head **amplifica ULP só onde
    // há cancelamento** — um logit com |referência| ≈ 0 e sinal trocado conta
    // centenas de "ULP" na métrica de distância de bits, sem mover a linha
    // (`rel_l2` da cadeia ficou 3 ordens abaixo do limite). O fenômeno é o
    // mesmo que a Emenda E1 trata com pisos medidos e que o juiz da V7
    // documentou na atenção. A exigência continua rígida: `rel_l2 <= 3e-3`,
    // `mismatch_frac <= 1e-3` e ULP fora da zona de cancelamento <= 4.
    recorder.begin_step()?;
    top.step(recorder, &hyper_view, &ws, &out, &scratch, P3_ROWS)?;
    recorder.commit_and_wait()?;
    let logits_ref = lm_head_with_precision(cpu_pack, &mixed_ref, P3_ROWS, Precision::Bf16Emu)?;
    let logits_gpu = sub_f32(&out.logits, P3_ROWS * top.vocab())?;
    let chain_row = compare(
        rel_l2_tier(3e-3),
        "V4b.top_chain",
        format!("mixer+lm_head rows={P3_ROWS}"),
        &logits_ref,
        logits_gpu.as_f32(),
    );
    // Diagnóstico de cancelamento: maior ULP entre elementos FORA da zona de
    // cancelamento (|referência| > 1e-3 do maior |logit| da linha).
    let logit_scale = logits_ref
        .iter()
        .fold(0.0f32, |accumulator, &value| accumulator.max(value.abs()));
    let mut ulp_outside_cancellation = 0u32;
    for (&reference, &candidate) in logits_ref.iter().zip(logits_gpu.as_f32()) {
        if reference.abs() > 1e-3 * logit_scale {
            ulp_outside_cancellation =
                ulp_outside_cancellation.max(ulp_distance(reference, candidate));
        }
    }
    println!(
        "cadeia topo (GPU) × CPU: rel_l2={:.3e} mismatch_frac={:.3e} ulp={} (máx ulp fora de cancelamento: {ulp_outside_cancellation})",
        chain_row.rel_l2, chain_row.mismatch_frac, chain_row.max_ulp_bf16
    );
    ensure!(
        chain_row.mismatch_frac <= 1e-3,
        "cadeia do topo com mismatch_frac={:.3e} acima de 1e-3",
        chain_row.mismatch_frac
    );
    ensure!(
        ulp_outside_cancellation <= 4,
        "cadeia do topo com ULP {ulp_outside_cancellation} fora da zona de cancelamento"
    );
    rows.push(chain_row.clone());

    // ---- 5. argmax: GPU vs CPU (156/156) e valor do máximo
    let mut cpu_tokens = Vec::with_capacity(P3_ROWS);
    for row in 0..P3_ROWS {
        cpu_tokens.push(greedy_token(
            &logits_ref[row * top.vocab()..(row + 1) * top.vocab()],
        )?);
    }
    let gpu_tokens = out.tokens.as_u32();
    ensure!(
        gpu_tokens.len() == P3_ROWS,
        "argmax devolveu {} tokens, esperado {P3_ROWS}",
        gpu_tokens.len()
    );
    let mut matched_vs_cpu = 0usize;
    let mut worst_diverging_margin: Option<f64> = None;
    for row in 0..P3_ROWS {
        if gpu_tokens[row] == cpu_tokens[row] {
            matched_vs_cpu += 1;
            continue;
        }
        // Margem top1 - top2 da referência (regra de margem da E1): uma
        // divergência só é aceitável se a margem for menor que o ruído de 1 ULP.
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
    let mut max_diff = 0.0f64;
    for row in 0..P3_ROWS {
        let expected = logits_ref[row * top.vocab() + cpu_tokens[row] as usize];
        max_diff = max_diff.max((out.max_val.as_f32()[row] - expected).abs() as f64);
    }
    let argmax_row = compare(
        Tier::T0,
        "V4b.argmax",
        format!("argmax GPU vs CPU [{P3_ROWS} posições]"),
        &cpu_tokens.iter().map(|&t| t as f32).collect::<Vec<_>>(),
        &gpu_tokens.iter().map(|&t| t as f32).collect::<Vec<_>>(),
    );
    println!(
        "argmax: GPU == CPU em {matched_vs_cpu}/{P3_ROWS} posições; |max_val GPU - CPU| = {max_diff:.3e}"
    );
    ensure!(
        matched_vs_cpu == P3_ROWS,
        "argmax GPU ≠ CPU em {} de {P3_ROWS} posições (pior margem divergente: {:?})",
        P3_ROWS - matched_vs_cpu,
        worst_diverging_margin
    );
    rows.push(argmax_row);

    // ---- 6. informativo: × MLX (global_prefill_logits)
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
        "informativo × MLX: logits rel_l2={:.3e}, argmax GPU == MLX em {matched_vs_mlx}/{P3_ROWS}",
        vs_mlx.rel_l2
    );

    let top_summary = TopSummary {
        mixer_rel_l2: rows[0].rel_l2,
        mixer_rel_l2_decode: mixer1_rel,
        logits_worst_rel_l2: worst,
        logits_worst_rows: worst_rows,
        logits_mismatch_frac: worst_mismatch,
        logits_max_ulp_bf16: worst_ulp,
        chain_rel_l2: chain_row.rel_l2,
        kernels,
        limit: 3e-3,
        // `rows` já contém mixer (2), lm_head (6), cadeia e argmax.
        pass: rows.iter().all(|row| row.pass),
    };
    let argmax_summary = ArgmaxSummary {
        positions: P3_ROWS,
        matched_vs_cpu,
        matched_vs_mlx,
        max_value_diff: max_diff,
        worst_diverging_margin,
        pass: matched_vs_cpu == P3_ROWS,
    };
    Ok((rows, top_summary, argmax_summary, vs_mlx.rel_l2))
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
        for (a, b) in out_a.max_val.as_f32().iter().zip(out_b.max_val.as_f32()) {
            if a.to_bits() != b.to_bits() {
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
    ensure!(rows39 >= P3_ROWS, "layer_39_out tem {rows39} linhas");
    let ws = HcWorkspace::new(&mut arena, 1, HIDDEN, STREAMS, LOWRANK)?;
    let out = TopOutputs::new(&mut arena, 1, HIDDEN, top.vocab())?;
    let scratch = ArgmaxScratch::new(&mut arena, 1, top.vocab())?;
    let mut hyper = arena.alloc_f32(FLAT)?;
    hyper.fill_f32(&layer39[..FLAT]);

    let gpu_seconds = |recorder: &Recorder<'_>| -> Result<f64> {
        recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")
    };
    let run_full = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.step(recorder, &hyper, &ws, out, &scratch, 1)?;
        recorder.commit_and_wait()?;
        gpu_seconds(recorder)
    };
    let run_mixer = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.top_mixer(recorder, &hyper, &ws, &out.mixed, 1)?;
        recorder.commit_and_wait()?;
        gpu_seconds(recorder)
    };
    let run_lm_head = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.logits(recorder, &out.mixed, &out.logits, 1)?;
        recorder.commit_and_wait()?;
        gpu_seconds(recorder)
    };
    let run_argmax = |recorder: &mut Recorder<'_>, out: &TopOutputs| -> Result<f64> {
        recorder.begin_step()?;
        top.argmax(recorder, &out.logits, &scratch, &out.tokens, &out.max_val, 1)?;
        recorder.commit_and_wait()?;
        gpu_seconds(recorder)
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

    // Lote de 156 (prefill do topo): 3 medições por processo.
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
        "topo decode: {full_p50:.1} µs/passo (mixer {mixer_p50:.1}, lm_head {lm_head_p50:.1}, argmax {argmax_p50:.1}); \
         lote 156: {batch_us:.1} µs ({:.2} µs/token)",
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

    let (mut rows, blocks) = hc_parity(&mut recorder, &mut arena, &gpu_pack, &cpu_pack, &dumps)?;
    let (top_rows, top, argmax, vs_mlx) =
        top_parity(&mut recorder, &mut arena, &gpu_pack, &cpu_pack, &dumps)?;
    rows.extend(top_rows);
    let determinism = determinism_check(&mut recorder, &mut arena, &gpu_pack, &dumps)?;

    // ---- bench: N = 3 processos (o protocolo de tempo do plano V1 §2 aplica-se
    // às medições; a paridade é comparação exata e roda uma vez no pai).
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
        && argmax.pass
        && determinism.bit_identical;

    println!(
        "=== V4b gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         HC × CPU     : {} blocos ({} linhas), pior read {:.3e}, pior write {:.3e} (limiar {:.1e}); decode(rows=1) {:.3e}\n\
         mixer × CPU  : {:.3e} (decode {:.3e})\n\
         logits × CPU : pior rel_l2 {:.3e} em rows={} (mismatch {:.3e}, ulp {}); cadeia {:.3e}\n\
         argmax       : {}/{} posições iguais à CPU (× MLX {}/{})\n\
         determinismo : bit-idêntico = {}\n\
         topo decode  : {top_head_us:.1} µs/passo (mixer {mixer_us:.1}, lm_head {lm_head_us:.1}, argmax {argmax_us:.1}); lote 156 = {batch_us:.1} µs",
        blocks.blocks,
        blocks.rows,
        blocks.worst_read_rel_l2,
        blocks.worst_write_rel_l2,
        BLOCK_REL_L2_LIMIT,
        blocks.decode_worst_rel_l2,
        top.mixer_rel_l2,
        top.mixer_rel_l2_decode,
        top.logits_worst_rel_l2,
        top.logits_worst_rows,
        top.logits_mismatch_frac,
        top.logits_max_ulp_bf16,
        top.chain_rel_l2,
        argmax.matched_vs_cpu,
        argmax.positions,
        argmax.matched_vs_mlx,
        argmax.positions,
        determinism.bit_identical
    );
    ensure!(parity_pass, "paridade fora do tier em pelo menos um caso");
    ensure!(blocks.pass, "HC × CPU acima de {BLOCK_REL_L2_LIMIT:.1e}");
    ensure!(top.pass, "topo fora do tier");
    ensure!(argmax.pass, "argmax GPU ≠ CPU");
    ensure!(
        determinism.bit_identical,
        "determinismo violado (duas execuções diferentes)"
    );

    let blocks_total = blocks.blocks;
    let hc_worst = blocks
        .worst_read_rel_l2
        .max(blocks.worst_write_rel_l2)
        .max(blocks.worst_inject_rel_l2)
        .max(blocks.decode_worst_rel_l2);
    let top_worst = top
        .mixer_rel_l2
        .max(top.mixer_rel_l2_decode)
        .max(top.logits_worst_rel_l2);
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
        argmax,
        determinism,
        metrics: Metrics {
            top_head_us,
            top_head_mixer_us: mixer_us,
            top_head_lm_head_us: lm_head_us,
            top_head_argmax_us: argmax_us,
            top_us_per_token_batch156: batch_us / P3_ROWS as f64,
            hc_rel_l2_vs_cpu: hc_worst,
            top_rel_l2_vs_cpu: top_worst,
            top_rel_l2_vs_mlx: vs_mlx,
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
                    path: vec!["metrics".to_string(), "V4b.top.rel_l2_vs_cpu".to_string()],
                    direction: "min".to_string(),
                    best: top_worst,
                    eps: 0.0,
                    note: None,
                },
                RatchetMetric {
                    name: "V4b.hc.rel_l2_vs_cpu".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V4b.hc.rel_l2_vs_cpu".to_string()],
                    direction: "min".to_string(),
                    best: hc_worst,
                    eps: 0.0,
                    note: None,
                },
                RatchetMetric {
                    name: "V4b.top.rel_l2_vs_mlx".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V4b.top.rel_l2_vs_mlx".to_string()],
                    direction: "min".to_string(),
                    best: vs_mlx,
                    eps: 0.0,
                    note: Some("informativo: GPU × dumps MLX (global_prefill_logits)".to_string()),
                },
                RatchetMetric {
                    name: "V4b.argmax_matched_vs_cpu".to_string(),
                    file: bench_rel.clone(),
                    kind: "path".to_string(),
                    path: vec!["metrics".to_string(), "V4b.argmax_matched_vs_cpu".to_string()],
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
        "V4b gate: PASS em {:.1}s (HC {blocks_total} blocos ≤ {BLOCK_REL_L2_LIMIT:.1e}; mixer/logits/argmax ok; determinismo bit-idêntico; topo {top_head_us:.1} µs/passo; AC={ac})",
        started.elapsed().as_secs_f64()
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

#[test]
#[ignore]
fn diag_top_mixer_stages() {
    use model::mlx_emu::{dense, emu};
    use model::precision::round_bf16;

    let pack_dir = pack_path().unwrap();
    let dumps = dumps_path().unwrap();
    let ctx = MetalContext::new().unwrap();
    let cpu_pack = loader::Pack::open(&pack_dir).unwrap();
    let gpu_pack = GpuPack::open(&ctx, &pack_dir).unwrap();
    let pipelines = pipeline_cache(&ctx).unwrap();
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    let (layer39, _) = load_npy(&dumps, "P3/layer_39_prefill_layer_out.npy", FLAT).unwrap();
    let layer39 = &layer39[..P3_ROWS * FLAT];

    let top = TopHead::open(&gpu_pack).unwrap();
    let ws = HcWorkspace::new(&mut arena, P3_ROWS, HIDDEN, STREAMS, LOWRANK).unwrap();
    let out = TopOutputs::new(&mut arena, P3_ROWS, HIDDEN, top.vocab()).unwrap();
    let mut hyper_view = arena.alloc_f32(P3_ROWS * FLAT).unwrap();
    hyper_view.fill_f32(layer39);
    let mixed156 = sub_f32(&out.mixed, P3_ROWS * HIDDEN).unwrap();
    recorder.begin_step().unwrap();
    top.top_mixer(&mut recorder, &hyper_view, &ws, &mixed156, P3_ROWS).unwrap();
    recorder.commit_and_wait().unwrap();

    // CPU stage by stage
    let base = "language_model.model.hyper_connection_mixer";
    let (nf, _) = cpu_pack.tensor(&format!("{base}.hc_norm.weight")).unwrap();
    let nb = nf.view_bytes(&format!("{base}.hc_norm.weight")).unwrap();
    let norm_w: Vec<f32> = nb
        .chunks_exact(2)
        .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect();
    let mut normed_ref = vec![0.0f32; layer39.len()];
    for (inp, outp) in layer39.chunks_exact(FLAT).zip(normed_ref.chunks_exact_mut(FLAT)) {
        outp.copy_from_slice(&emu::grouped_rms_norm(inp, &norm_w, HIDDEN, 1e-6));
    }
    let m_normed = metrics(&normed_ref, ws.normed.as_f32());
    println!("stage 1 normed: mm={:.3e} ulp={} rel={:.3e}", m_normed.mismatch_frac, m_normed.max_ulp_bf16, m_normed.rel_l2);
    for (i, (&a, &b)) in normed_ref.iter().zip(ws.normed.as_f32()).enumerate() {
        if a.to_bits() != b.to_bits() {
            println!("  normed diff at idx={i} (row={} stream={} col={}): ref={a} ({:#x}) gpu={b} ({:#x})",
                i / FLAT, (i % FLAT) / HIDDEN, i % HIDDEN, a.to_bits(), b.to_bits());
        }
    }

    let down_mat = dense::DenseMat::from_pack(&cpu_pack, &format!("{base}.input_mix_weight_down")).unwrap();
    let mut mix_ref = dense::matmul(&down_mat, &normed_ref, P3_ROWS);
    for v in &mut mix_ref { *v = emu::silu_bf16(round_bf16(*v / 4.0)); }
    let m_mix = metrics(&mix_ref, ws.mix.as_f32());
    println!("stage 2-3 mix: mm={:.3e} ulp={} rel={:.3e}", m_mix.mismatch_frac, m_mix.max_ulp_bf16, m_mix.rel_l2);
    for (i, (&a, &b)) in mix_ref.iter().zip(ws.mix.as_f32()).enumerate() {
        if a.to_bits() != b.to_bits() {
            println!("  mix diff at idx={i} (row={} col={}): ref={a} ({:#x}) gpu={b} ({:#x})",
                i / LOWRANK, i % LOWRANK, a.to_bits(), b.to_bits());
        }
    }

    let up_mat = dense::DenseMat::from_pack(&cpu_pack, &format!("{base}.input_mix_weight_up")).unwrap();
    let mut up_ref = dense::matmul(&up_mat, &mix_ref, P3_ROWS);
    let mut gates_ref = up_ref.clone();
    for v in &mut gates_ref { *v = emu::sigmoid_bf16(*v); }
    let m_gates = metrics(&gates_ref, ws.gates.as_f32());
    println!("stage 4-5 gates: mm={:.3e} ulp={} rel={:.3e}", m_gates.mismatch_frac, m_gates.max_ulp_bf16, m_gates.rel_l2);
    for (i, (&a, &b)) in gates_ref.iter().zip(ws.gates.as_f32()).enumerate() {
        if a.to_bits() != b.to_bits() {
            println!("  gates diff at idx={i} (row={} col={}): up_ref={} ({:#x}) ref={a} ({:#x}) gpu={b} ({:#x})",
                i / FLAT, i % FLAT, up_ref[i], up_ref[i].to_bits(), a.to_bits(), b.to_bits());
        }
    }

    let prod_ref: Vec<f32> = gates_ref.iter().zip(&normed_ref).map(|(&g, &n)| round_bf16(g * n)).collect();
    let m_prod = metrics(&prod_ref, ws.product.as_f32());
    println!("stage 6 product: mm={:.3e} ulp={} rel={:.3e}", m_prod.mismatch_frac, m_prod.max_ulp_bf16, m_prod.rel_l2);

    let mixed_ref = top_mixer_with_precision(&cpu_pack, layer39, P3_ROWS, Precision::Bf16Emu).unwrap();
    let m_mixed = metrics(&mixed_ref, mixed156.as_f32());
    println!("stage 7 mixed: mm={:.3e} ulp={} rel={:.3e}", m_mixed.mismatch_frac, m_mixed.max_ulp_bf16, m_mixed.rel_l2);
}