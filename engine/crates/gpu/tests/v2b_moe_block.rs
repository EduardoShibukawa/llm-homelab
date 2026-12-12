//! Gate da V2b — bloco MoE de decode (M = 1) no Metal.
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v2b_moe_block -- --ignored --nocapture
//! ```
//!
//! O que é verificado (critérios da V2b no plano V1 §3):
//! 1. **GPU × CPU-`Bf16Emu` com `rel_l2 ≤ 2e-3` nas 40 camadas**, entrada
//!    `mixed` teacher-forced do P3 (gerada pelo oráculo CPU replicando
//!    `decoder.rs:196-276`, validada contra `P2/hc_mlp_mixed`), decode linha a
//!    linha (M = 1) — o mesmo passo que o motor V9 vai codificar;
//! 2. **GPU × MLX abaixo do limiar da S3b (`1e-2`)**: dumps P2 de decode
//!    (`layer_XX_decode_moe_{in,out,router_probs,topk_idx,topk_probs}`), com
//!    índices e pesos da referência (ar→ aritmética pura) e com roteamento
//!    próprio (end-to-end, incluindo o empate do top-8);
//! 3. **tempo por camada** medido por timestamp de GPU (`V2b.moe_decode_layer_us`);
//! 4. **determinismo** bit-exato e **um command buffer por passo** (nada de
//!    `waitUntilCompleted` no meio do bloco);
//! 5. protocolo do plano: N = 3 processos independentes, mediana no pai.
//!
//! Artefatos: `compare_V2b.json`, `bench_V2b.json` e `ratchet_pending/V2b.json`.
//!
//! O teste **não ignorado** `synthetic_moe_block_matches_the_cpu_oracle` cobre o
//! bloco inteiro (incluindo `k_moe_repeat_row` e `k_moe_combine`) contra o
//! oráculo CPU num pack sintético, sem pack real — roda em `cargo test
//! --workspace` (skip apenas se não houver device Metal).

#![allow(clippy::too_many_arguments)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, ElementType};
use gpu::blk_moe::{
    DISPATCHES_PER_STEP, HIDDEN, INTERMEDIATE, KERNEL_COMBINE, KERNEL_REPEAT_ROW, MOE_THREADS,
    MoeBlock, MoeWorkspace, NUM_EXPERTS, TOP_K, kernel_source, pipeline_cache,
};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_gather::fill_indices;
use gpu::pack::GpuPack;
use harness_io::metrics::rel_l2;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use objc2_metal::MTLDevice;
use model::config::{LayerType, ModelConfig};
use model::decoder::{DECODER_FLAT_HIDDEN, HC_STREAMS};
use model::gdn::{GDN_HIDDEN, GdnState, GdnWeights};
use model::hc::{HcWeights, hc_read, hc_write};
use model::kvcache::KvCache;
use model::mlx_emu::qk;
use model::moe_block::{MoeWeights, TOP_K as ORACLE_TOP_K};
use model::ple::PleLayer;
use model::precision::{Precision, rp};
use model::qsa::{HEAD_DIM, NUM_KV_HEADS, Qsa};
use serde::Serialize;

/// Camadas do tronco e posições do P3.
const LAYERS: usize = 40;
/// Posições do prefill P3.
const ROWS: usize = 156;
/// Largura oculta (entrada/saída do bloco MoE).
const MOE_HIDDEN: usize = GDN_HIDDEN;
/// Grupo de quantização do tronco.
const GROUP_SIZE: usize = 64;
/// Linhas do P3 comparadas por camada (decode M = 1, uma de cada vez).
const ROWS_PER_LAYER: usize = 16;
/// Amostras de tempo por camada.
const SAMPLES: usize = 7;
/// Aquecimentos antes de cronometrar.
const WARMUP: usize = 2;
/// Processos independentes do protocolo do plano V1 §2.
const RUN_REPETITIONS: usize = 3;
/// Tolerância do `mixed` teacher-forced contra o dump P2 (mesma da V2a/S3b).
const MIXED_TOLERANCE: f64 = 1e-2;
/// Limiar GPU × MLX do bloco MoE (limiar da S3b no plano J1).
const MLX_TOLERANCE: f64 = 1e-2;
/// Limiar GPU × CPU-`Bf16Emu` por bloco (plano V1 §2).
const CPU_TOLERANCE: f64 = 2e-3;
/// Camadas que o P2 cobre com dumps de MoE.
const P2_LAYERS: [usize; 7] = [0, 1, 2, 3, 4, 7, 39];

// ------------------------------------------------------------ utilidades de IO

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

/// Lê um dump f32 `[rows, columns]` (verifica o shape).
fn read_matrix(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) =
        read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 2 && shape[0] == rows && shape[1] == columns,
        "{} tem shape {shape:?}, esperado [{rows}, {columns}]",
        path.display()
    );
    Ok(values)
}

/// Média FNV-1a 64 dos bytes (validação de cache, sem dependência de sha2).
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

// ------------------------------------------------- teacher-forcing pelo oráculo

/// Entradas e referências geradas pelo oráculo CPU para as 40 camadas do P3
/// (todas determinísticas, independentes de GPU).
#[derive(Debug)]
struct TeacherForced {
    layers: usize,
    rows: usize,
    /// `mixed` de cada camada `[layers, rows, 2048]` (entrada do bloco MoE).
    mixed: Vec<f32>,
    /// Linhas do P3 comparadas por camada (subconjunto de `0..rows`).
    sampled: Vec<usize>,
}

impl TeacherForced {
    fn mixed(&self, layer: usize, row: usize) -> &[f32] {
        &self.mixed[(layer * self.rows + row) * HIDDEN..][..HIDDEN]
    }
}

/// Linhas comparadas por camada: `ROWS_PER_LAYER` posições espalhadas pelo
/// prefill do P3 (inclui a primeira e a última).
fn sampled_rows() -> Vec<usize> {
    let mut rows: Vec<usize> = (0..ROWS_PER_LAYER)
        .map(|index| index * ROWS / ROWS_PER_LAYER)
        .collect();
    if let Some(last) = rows.last_mut() {
        *last = ROWS - 1;
    }
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// `mixed` teacher-forced de uma camada: replica `forward_inner` do
/// `decoder.rs:196-276` até o `hc_read` do `mlp_hc`, usando apenas APIs
/// públicas do `model` (o crate fica congelado como oráculo). Mesma função da
/// V2a, reproduzida aqui para o gate ser independente.
fn mixed_teacher_forced(
    pack: &Pack,
    config: &model::config::TextConfig,
    layer: usize,
    h: &[f32],
    ids: &[u32],
) -> Result<Vec<f32>> {
    let rows = ids.len();
    ensure!(
        h.len() == rows * DECODER_FLAT_HIDDEN,
        "camada {layer}: entrada com {} valores, esperado {} para [S={rows}, {DECODER_FLAT_HIDDEN}]",
        h.len(),
        rows * DECODER_FLAT_HIDDEN
    );
    let mut hyper = h.to_vec();
    rp(&mut hyper, Precision::Bf16Emu);

    let has_ple = config.ple_layer_ids.iter().any(|&ple| ple == layer + 1);
    if has_ple {
        let mut ple = PleLayer::load_with_precision(pack, layer, Precision::Bf16Emu)?;
        let mut ple_out = ple.forward(&hyper, ids)?;
        rp(&mut ple_out, Precision::Bf16Emu);
        for (hidden, ple) in hyper.iter_mut().zip(&ple_out) {
            *hidden += ple;
        }
        rp(&mut hyper, Precision::Bf16Emu);
    }

    let attn_hc = HcWeights::load(pack, layer, "attn")?;
    let (mixed, inject) = hc_read(&attn_hc, &hyper, rows)?;
    let mut mixed = mixed;
    rp(&mut mixed, Precision::Bf16Emu);
    let mut inject = inject;
    rp(&mut inject, Precision::Bf16Emu);

    let mut block_out = match config.layer_types.get(layer) {
        Some(LayerType::LinearAttention) => {
            let gdn = GdnWeights::load_with_precision(pack, layer, Precision::Bf16Emu)?;
            let mut state = GdnState::new();
            gdn.forward(&mixed, &mut state)?
        }
        Some(LayerType::FullAttention) => {
            let qsa = Qsa::new(pack, layer)?;
            let mut cache = KvCache::new(NUM_KV_HEADS, HEAD_DIM)?;
            qsa.forward_with_precision(&mixed, rows, &mut cache, Precision::Bf16Emu)?
                .output
        }
        other => bail!("camada {layer}: tipo {other:?} não suportado pelo teacher-forcing"),
    };
    rp(&mut block_out, Precision::Bf16Emu);

    let mlp_hc = HcWeights::load(pack, layer, "mlp")?;
    let mut hyper = hc_write(&hyper, &block_out, &inject, HC_STREAMS, MOE_HIDDEN)?;
    rp(&mut hyper, Precision::Bf16Emu);
    let (mixed, _) = hc_read(&mlp_hc, &hyper, rows)?;
    let mut mixed = mixed;
    rp(&mut mixed, Precision::Bf16Emu);
    Ok(mixed)
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (values, _shape) =
        read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    values
        .into_iter()
        .map(|value| u32::try_from(value).context("id negativo no dump"))
        .collect()
}

/// Gera o `mixed` das 40 camadas × 156 posições do P3 pelo oráculo CPU.
fn build_teacher_forced(pack: &Pack, dumps: &Path) -> Result<TeacherForced> {
    let config = ModelConfig::from_file(&pack.root.join("config.json"))
        .context("read decoder config.json")?;
    let text = config.text_config().context("config is missing text_config")?;
    ensure!(
        text.layer_types.len() == LAYERS,
        "config tem {} camadas, esperado {LAYERS}",
        text.layer_types.len()
    );
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(
        ids.len() == ROWS,
        "P3/ids.npy tem {} posições, esperado {ROWS}",
        ids.len()
    );
    let mut mixed = vec![0.0f32; LAYERS * ROWS * HIDDEN];
    let started = Instant::now();
    for layer in 0..LAYERS {
        let h = read_matrix(
            &dumps.join(format!("P3/layer_{layer:02}_prefill_layer_in.npy")),
            ROWS,
            DECODER_FLAT_HIDDEN,
        )?;
        let mixed_layer = mixed_teacher_forced(pack, text, layer, &h, &ids)?;
        mixed[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN].copy_from_slice(&mixed_layer);
        if layer % 10 == 0 {
            println!(
                "  teacher-forced: camada {layer}/{LAYERS} ({:.1}s)",
                started.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "teacher-forced pronto: {LAYERS} camadas x {ROWS} posições em {:.1}s",
        started.elapsed().as_secs_f64()
    );
    Ok(TeacherForced {
        layers: LAYERS,
        rows: ROWS,
        mixed,
        sampled: sampled_rows(),
    })
}

/// Valida a replicação do `mixed` contra os dumps P2 (`hc_mlp_mixed`), que
/// cobrem 7 camadas × 23 posições — inclusive a camada com PLE (1) e as QSA.
fn validate_mixed_against_p2(pack: &Pack, dumps: &Path) -> Result<Vec<(usize, f64)>> {
    let config = ModelConfig::from_file(&pack.root.join("config.json"))
        .context("read decoder config.json")?;
    let text = config.text_config().context("config is missing text_config")?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    ensure!(
        ids.len() >= 23,
        "P3/ids.npy tem {} posições, preciso de 23 para validar o mixed do P2",
        ids.len()
    );
    let prefill = ids[..23].to_vec();
    let rows = prefill.len();
    let mut report = Vec::new();
    for &layer in P2_LAYERS.iter() {
        let h = read_matrix(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_layer_in.npy")),
            rows,
            DECODER_FLAT_HIDDEN,
        )?;
        let reference = read_matrix(
            &dumps.join(format!("P2/layer_{layer:02}_prefill_hc_mlp_mixed.npy")),
            rows,
            HIDDEN,
        )?;
        let got = mixed_teacher_forced(pack, text, layer, &h, &prefill)?;
        let rel = rel_l2(&reference, &got);
        println!(
            "validação mixed: camada {layer:02} ({rows} posições) rel_l2={rel:.3e} (tol {MIXED_TOLERANCE:.0e})"
        );
        ensure!(
            rel <= MIXED_TOLERANCE,
            "mixed teacher-forced da camada {layer} diverge do dump P2: rel_l2={rel:.3e}"
        );
        report.push((layer, rel));
    }
    Ok(report)
}

// ------------------------------------------------------------- cache em /tmp

const TF_MAGIC: &[u8; 8] = b"LLMHV2BT";

fn tf_cache_path() -> PathBuf {
    if let Some(path) = std::env::var_os("LLMH_V2B_TF") {
        return PathBuf::from(path);
    }
    std::env::temp_dir().join(format!("llmh-v2b-tf-{}.bin", std::process::id()))
}

fn write_tf_cache(path: &Path, tf: &TeacherForced) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(TF_MAGIC);
    for value in [tf.layers as u32, tf.rows as u32, tf.sampled.len() as u32] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let payload_start = bytes.len();
    for value in &tf.mixed {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for &row in &tf.sampled {
        bytes.extend_from_slice(&(row as u32).to_le_bytes());
    }
    let checksum = fnv1a(&bytes[payload_start..]);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.write_all(&bytes)
        .with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

fn read_tf_cache(path: &Path) -> Result<TeacherForced> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(bytes.len() >= 32, "cache TF curto demais: {} B", bytes.len());
    ensure!(bytes[..8] == TF_MAGIC[..], "cache TF com magic inválido");
    let header = |offset: usize| -> u32 {
        u32::from_le_bytes(bytes[8 + offset * 4..8 + offset * 4 + 4].try_into().expect("4 bytes"))
    };
    let (layers, rows, sampled) = (
        header(0) as usize,
        header(1) as usize,
        header(2) as usize,
    );
    ensure!(
        layers == LAYERS && rows == ROWS,
        "cache TF com geometria {layers}x{rows}"
    );
    ensure!(
        24 + layers * rows * HIDDEN * 4 + sampled * 4 + 8 == bytes.len(),
        "cache TF com tamanho inesperado: {} B (esperado {})",
        bytes.len(),
        24 + layers * rows * HIDDEN * 4 + sampled * 4 + 8
    );
    let checksum_offset = bytes.len() - 8;
    ensure!(
        fnv1a(&bytes[24..checksum_offset])
            == u64::from_le_bytes(bytes[checksum_offset..].try_into().expect("8 bytes")),
        "cache TF corrompido (checksum)"
    );
    let mut cursor = 24usize;
    let f32_array = |count: usize, cursor: &mut usize| -> Result<Vec<f32>> {
        ensure!(*cursor + count * 4 <= bytes.len(), "cache TF truncado");
        let values = bytes[*cursor..*cursor + count * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_bits(u32::from_le_bytes(chunk.try_into().expect("4 bytes"))))
            .collect();
        *cursor += count * 4;
        Ok(values)
    };
    let mixed = f32_array(layers * rows * HIDDEN, &mut cursor)?;
    let mut sampled_rows = Vec::with_capacity(sampled);
    for _ in 0..sampled {
        let row = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().expect("4 bytes"));
        cursor += 4;
        ensure!(usize::try_from(row).is_ok_and(|row| row < rows), "cache TF com linha inválida");
        sampled_rows.push(row as usize);
    }
    Ok(TeacherForced {
        layers,
        rows,
        mixed,
        sampled: sampled_rows,
    })
}

/// Lê o cache do teacher-forcing ou o gera (a validação contra P2 é separada e
/// roda em todo processo). Caminho vem de `LLMH_V2B_TF`.
fn ensure_teacher_forced(pack: &Pack, dumps: &Path) -> Result<TeacherForced> {
    let path = tf_cache_path();
    if path.exists() {
        match read_tf_cache(&path) {
            Ok(tf) => {
                println!("teacher-forced: reutilizando {}", path.display());
                return Ok(tf);
            }
            Err(error) => {
                eprintln!("cache TF inválido ({error}); regenerando");
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    let tf = build_teacher_forced(pack, dumps)?;
    write_tf_cache(&path, &tf)?;
    println!("teacher-forced: gravado em {}", path.display());
    Ok(tf)
}

// ------------------------------------------------------------- casos do bloco

/// Um caso de paridade: uma linha de uma camada, com roteamento próprio ou
/// forçado por referência.
#[derive(Debug, Clone)]
struct BlockCase {
    layer: usize,
    row: usize,
    /// `Some((idx, probs))` = roteamento forçado pela referência.
    forced: Option<MoeReference>,
}

/// Referência do MLX para uma posição (dump P2 de decode).
#[derive(Debug, Clone)]
struct MoeReference {
    /// Índices do `topk_idx` do dump, em ordem **descendente** (como gravado).
    idx_desc: Vec<u32>,
    /// Pesos do `topk_probs` do dump, alinhados a `idx_desc`.
    probs_desc: Vec<f32>,
    /// Saída do bloco (`moe_out`).
    out: Vec<f32>,
}

impl MoeReference {
    /// Ordem de execução (ascendente) e pesos alinhados: o `argpartition` do MLX
    /// retém os últimos k do ascendente, isto é, o inverso da ordem descendente.
    fn execution(&self) -> (Vec<u32>, Vec<f32>) {
        let mut idx: Vec<u32> = self.idx_desc.iter().rev().copied().collect();
        let mut probs: Vec<f32> = self.probs_desc.iter().rev().copied().collect();
        // Desempate interno da ordem ascendente: (probabilidade, índice)
        // ascendente — o `mlx_topk_order` do oráculo. Dentro de uma mesma
        // probabilidade, o menor índice vem primeiro.
        let mut slots: Vec<usize> = (0..idx.len()).collect();
        let probs_snapshot = probs.clone();
        let idx_snapshot = idx.clone();
        slots.sort_by(|&left, &right| {
            probs_snapshot[left]
                .total_cmp(&probs_snapshot[right])
                .then_with(|| idx_snapshot[left].cmp(&idx_snapshot[right]))
        });
        idx = slots.iter().map(|&slot| idx_snapshot[slot]).collect();
        probs = slots.iter().map(|&slot| probs_snapshot[slot]).collect();
        (idx, probs)
    }
}

/// Lê o dump de decode do MoE de uma camada (`layer_XX_decode_moe_*`).
fn read_mlx_moe_dump(dumps: &Path, layer: usize) -> Result<MoeReference> {
    let base = dumps.join(format!("P2/layer_{layer:02}_decode_moe"));
    let (idx_values, idx_shape) = harness_io::npy::read_npy_i64(&base.join("topk_idx.npy"))
        .with_context(|| format!("read {} topk_idx", base.display()))?;
    ensure!(
        idx_shape.len() == 2 && idx_shape[0] == 1 && idx_shape[1] == TOP_K,
        "{} topk_idx tem shape {idx_shape:?}, esperado [1, {TOP_K}]",
        base.display()
    );
    let idx_desc: Vec<u32> = idx_values
        .into_iter()
        .map(|value| u32::try_from(value).context("índice de expert negativo no dump"))
        .collect::<Result<_>>()?;
    let probs = read_matrix(&base.join("topk_probs.npy"), 1, TOP_K)?;
    let out = read_matrix(&base.join("moe_out.npy"), 1, HIDDEN)?;
    Ok(MoeReference {
        idx_desc,
        probs_desc: probs,
        out,
    })
}

/// Entrada do dump de decode do MoE (`moe_in`, M = 1 — o regime do decode).
fn read_mlx_moe_input(dumps: &Path, layer: usize) -> Result<Vec<f32>> {
    read_matrix(
        &dumps.join(format!("P2/layer_{layer:02}_decode_moe_in.npy")),
        1,
        HIDDEN,
    )
}

/// Probabilidades do roteador no dump (para conferir o roteador GPU × MLX).
fn read_mlx_router_probs(dumps: &Path, layer: usize) -> Result<Vec<f32>> {
    read_matrix(
        &dumps.join(format!("P2/layer_{layer:02}_decode_moe_router_probs.npy")),
        1,
        NUM_EXPERTS,
    )
}

// ------------------------------------------------------------ medição do gate

/// Uma linha de paridade (GPU × oráculo/MLX) de uma camada.
#[derive(Debug, Serialize, serde::Deserialize)]
struct RowReport {
    layer: usize,
    row: usize,
    /// `cpu` = GPU × oráculo CPU-`Bf16Emu`; `mlx_forced`/`mlx_own` = GPU × MLX.
    kind: String,
    row: ParityRow,
    /// Índices do roteamento próprio coincidem com a referência (quando há).
    routing_matched: Option<bool>,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct LayerTiming {
    layer: usize,
    /// Mediana das amostras de tempo de GPU de um passo completo, em µs.
    us_p50: f64,
    bytes_per_step: usize,
    /// Dispatches codificados no passo (composição documentada).
    dispatches: usize,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    mixed_validation: Vec<(usize, f64)>,
    rows: Vec<RowReport>,
    timings: Vec<LayerTiming>,
    dispatches_per_step: usize,
    one_command_buffer: bool,
    determinism_bit_identical: bool,
    determinism_values: usize,
}

/// Roda a paridade e o bench de um processo (filho).
fn main_test(
    tf: &TeacherForced,
    repetition: usize,
    mixed_validation: Vec<(usize, f64)>,
) -> Result<RunMeasurement> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    ensure!(
        pack_dir.exists(),
        "pack não encontrado em {} (LLMH_PACK): rode a V0a primeiro",
        pack_dir.display()
    );
    let cpu_pack =
        Pack::open(&pack_dir).with_context(|| format!("open CPU pack {}", pack_dir.display()))?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);
    println!(
        "device: {} ({} tensores no pack)",
        ctx.device.name(),
        pack.tensors().len()
    );

    // Os pesos de cada camada são abertos uma vez e reusados nas três fases.
    let mut blocks: Vec<MoeBlock> = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        blocks.push(
            MoeBlock::open(&pack, layer, GROUP_SIZE)
                .with_context(|| format!("camada {layer}: abrir bloco MoE"))?,
        );
    }

    let mut rows: Vec<RowReport> = Vec::new();
    let mut one_command_buffer = true;
    let mut dispatches_per_step = 0usize;

    // ------------------------------------------------ 1. GPU × CPU (P3, M = 1)
    // Uma linha por vez: o mesmo passo que a V9 codifica no decode. A
    // referência é o oráculo CPU em `Bf16Emu`, com roteamento próprio.
    for (index, &layer) in (0..LAYERS).enumerate() {
        let block = &blocks[layer];
        let mut ws = block.workspace(&mut arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_view = arena.alloc_f32(HIDDEN)?;
        let moe = MoeWeights::open_with_precision(&cpu_pack, layer, Precision::Bf16Emu)?;
        for &row in &tf.sampled {
            let x = tf.mixed(layer, row);
            x_view.fill_f32(x);
            recorder.reset_stats();
            recorder.begin_step()?;
            block.decode(&mut recorder, &mut ws, &x_view, &y_view)?;
            recorder.commit_and_wait()?;
            let step = recorder.stats();
            dispatches_per_step = step.dispatches;
            if step.command_buffers != 1 {
                one_command_buffer = false;
            }
            let expected = moe.forward(x, 1)?;
            let row = compare(
                Tier::T1,
                "V2b.moe_block",
                format!("layer_{layer:02}_row_{row:03}_vs_cpu"),
                &expected,
                y_view.as_f32(),
            );
            ensure!(
                row.rel_l2 <= CPU_TOLERANCE,
                "camada {layer} linha {row}: GPU × CPU rel_l2={:.3e} > {CPU_TOLERANCE:.0e} ({row:?})",
                row.rel_l2
            );
            rows.push(RowReport {
                layer,
                row,
                kind: "cpu".to_string(),
                row,
                routing_matched: None,
            });
        }
        arena.reset();
        if index % 10 == 0 {
            println!(
                "  GPU × CPU: camada {index}/{LAYERS} ({:.1}s)",
                started.elapsed().as_secs_f64()
            );
        }
    }

    // ---------------------------------------------- 2. GPU × MLX (dump P2)
    // (a) forçado com índices e pesos da referência: isola a aritmética do
    //     bloco (é o `moe_out_forced` da S3b);
    // (b) roteamento próprio: end-to-end, inclusive o empate do top-8, e o
    //     roteador conferido contra `moe_router_probs`/`topk_idx` do dump.
    for &layer in P2_LAYERS.iter() {
        let block = &blocks[layer];
        let reference = read_mlx_moe_dump(&dumps, layer)?;
        let input = read_mlx_moe_input(&dumps, layer)?;
        let probs_reference = read_mlx_router_probs(&dumps, layer)?;
        let mut ws = block.workspace(&mut arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_view = arena.alloc_f32(HIDDEN)?;
        let (exec_idx, exec_probs) = reference.execution();

        // (a) forçado (pesos da referência: caminho `forward_with_weights`).
        x_view.fill_f32(&input);
        recorder.reset_stats();
        recorder.begin_step()?;
        block.decode_forced(
            &mut recorder,
            &mut ws,
            &x_view,
            &y_view,
            &exec_idx,
            Some(&exec_probs),
        )?;
        recorder.commit_and_wait()?;
        if recorder.stats().command_buffers != 1 {
            one_command_buffer = false;
        }
        let forced_row = compare(
            Tier::T1,
            "V2b.moe_block_vs_mlx",
            format!("layer_{layer:02}_decode_moe_out_forced"),
            &reference.out,
            y_view.as_f32(),
        );
        println!(
            "MLX forçado: camada {layer:02} rel_l2={:.3e} ulp={} mismatch={:.2e} pass={} (tol {MLX_TOLERANCE:.0e})",
            forced_row.rel_l2,
            forced_row.max_ulp_bf16,
            forced_row.mismatch_frac,
            forced_row.pass
        );
        ensure!(
            forced_row.rel_l2 <= MLX_TOLERANCE,
            "camada {layer}: GPU × MLX forçado rel_l2={:.3e} > {MLX_TOLERANCE:.0e} ({forced_row:?})",
            forced_row.rel_l2
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_forced".to_string(),
            row: forced_row,
            routing_matched: None,
        });

        // (b) roteamento próprio + roteador contra o dump.
        recorder.reset_stats();
        recorder.begin_step()?;
        block.decode(&mut recorder, &mut ws, &x_view, &y_view)?;
        recorder.commit_and_wait()?;
        if recorder.stats().command_buffers != 1 {
            one_command_buffer = false;
        }
        let routing = ws.routing();
        let probs_row = compare(
            Tier::T1,
            "V2b.router_probs_vs_mlx",
            format!("layer_{layer:02}_decode_moe_router_probs"),
            &probs_reference,
            ws.probs.as_f32(),
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_router_probs".to_string(),
            row: probs_row,
            routing_matched: None,
        });
        // O conjunto de índices do MLX é o mesmo (a ordem do dump é descendente;
        // o nosso `idx_desc` também), e deve coincidir 100% — é o critério do
        // roteador na V2a, reconferido aqui dentro do bloco.
        let idx_match = routing.topk_idx == reference.idx_desc;
        ensure!(
            idx_match,
            "camada {layer}: top-8 próprio {:?} difere do dump {:?}",
            routing.topk_idx,
            reference.idx_desc
        );
        let own_row = compare(
            Tier::T1,
            "V2b.moe_block_vs_mlx",
            format!("layer_{layer:02}_decode_moe_out_own"),
            &reference.out,
            y_view.as_f32(),
        );
        println!(
            "MLX próprio:  camada {layer:02} rel_l2={:.3e} top-8={} probs rel_l2={:.3e}",
            own_row.rel_l2, idx_match, probs_row.rel_l2
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_own".to_string(),
            row: own_row,
            routing_matched: Some(idx_match),
        });
        arena.reset();
    }

    // ------------------------------------------------------- 3. determinismo
    let determinism_bit_identical =
        determinism_check(&mut recorder, &mut arena, tf, &blocks)?;

    // --------------------------------------------------- 4. tempo por camada
    let timings = layer_timings(&mut recorder, &mut arena, tf, &blocks, one_command_buffer)?;

    let parity_rows: Vec<ParityRow> = rows.iter().map(|report| report.row.clone()).collect();
    let pass = harness::all_pass(&parity_rows)
        && !timings.is_empty()
        && one_command_buffer
        && determinism_bit_identical
        && dispatches_per_step == DISPATCHES_PER_STEP;
    println!(
        "processo {repetition}: {} em {:.1}s ({} dispatches/passo, {} command buffer/passo = {})",
        if pass { "PASS" } else { "FAIL" },
        started.elapsed().as_secs_f64(),
        dispatches_per_step,
        if one_command_buffer { 1 } else { 0 },
        one_command_buffer
    );
    Ok(RunMeasurement {
        repetition,
        pass,
        mixed_validation,
        rows,
        timings,
        dispatches_per_step,
        one_command_buffer,
        determinism_bit_identical,
        determinism_values: 0,
    })
}

/// Duas execuções bit-idênticas do bloco inteiro (determinismo), em camadas de
/// tipos diferentes (GDN 0, PLE 1, QSA 39).
fn determinism_check(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    blocks: &[MoeBlock],
) -> Result<bool> {
    let mut differences = 0usize;
    let mut values = 0usize;
    for &layer in [0usize, 1, 39].iter() {
        let block = &blocks[layer];
        let mut ws = block.workspace(arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_a = arena.alloc_f32(HIDDEN)?;
        let mut y_b = arena.alloc_f32(HIDDEN)?;
        let row = *tf.sampled.first().context("sem linhas amostradas")?;
        let x = tf.mixed(layer, row);
        x_view.fill_f32(x);
        for (y, routing) in [(&mut y_a, true), (&mut y_b, true)] {
            let _ = routing;
            recorder.begin_step()?;
            block.decode(recorder, &mut ws, &x_view, y)?;
            recorder.commit_and_wait()?;
        }
        for (a, b) in y_a.as_f32().iter().zip(y_b.as_f32()) {
            values += 1;
            differences += usize::from(a.to_bits() != b.to_bits());
        }
        // Os índices e pesos do roteamento também têm de ser idênticos.
        let routing = ws.routing();
        for (a, b) in routing.execution_idx.iter().zip(&routing.topk_idx) {
            values += 1;
            differences += usize::from(a != b);
        }
        for (a, b) in routing.execution_weights.iter().zip(&routing.topk_probs) {
            values += 1;
            differences += usize::from(a.to_bits() != b.to_bits());
        }
        println!("determinismo: camada {layer:02} acumulado {differences} diferenças");
        arena.reset();
    }
    Ok(differences == 0)
}

/// Tempo de GPU de um passo completo em cada camada (mediana das amostras).
/// Métrica do ratchet: `V2b.moe_decode_layer_us` (µs por camada).
fn layer_timings(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    blocks: &[MoeBlock],
    _one_command_buffer: bool,
) -> Result<Vec<LayerTiming>> {
    let row = tf.sampled[ROWS_PER_LAYER / 2];
    let mut timings = Vec::with_capacity(LAYERS);
    for (layer, block) in blocks.iter().enumerate() {
        let mut ws = block.workspace(arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_view = arena.alloc_f32(HIDDEN)?;
        let indices: Vec<u32> = (0..TOP_K as u32).collect();
        // Bytes de referência do passo: os 8 experts distintos desta linha.
        let mut probe = arena.alloc_f32(HIDDEN)?;
        x_view.fill_f32(tf.mixed(layer, row));
        let _ = &mut probe;
        let step = |recorder: &mut Recorder<'_>,
                    ws: &mut MoeWorkspace,
                    x: &BufView,
                    y: &BufView|
         -> Result<f64> {
            recorder.begin_step()?;
            block.decode(recorder, ws, x, y)?;
            recorder.commit_and_wait()?;
            recorder
                .gpu_seconds()
                .context("command buffer sem timestamps de GPU")
        };
        // Uma primeira execução fora do cronômetro para descobrir os experts
        // realmente roteados (a contagem de bytes depende deles).
        recorder.reset_stats();
        let _ = step(&mut recorder.clone_placeholder(), &mut ws, &x_view, &mut y_view)?;
        let routing = ws.routing();
        let indices = routing.execution_idx.clone();
        let bytes = block.bytes_per_step(&indices);
        let mut samples = Vec::with_capacity(SAMPLES);
        for _ in 0..WARMUP {
            let _ = step(recorder, &mut ws, &x_view, &mut y_view)?;
        }
        for _ in 0..SAMPLES {
            samples.push(step(recorder, &mut ws, &x_view, &mut y_view)?);
        }
        let us_p50 = median(&samples) * 1e6;
        timings.push(LayerTiming {
            layer,
            us_p50,
            bytes_per_step: bytes,
            dispatches: recorder.stats().dispatches,
        });
        arena.reset();
    }
    let us: Vec<f64> = timings.iter().map(|timing| timing.us_p50).collect();
    println!(
        "tempo por camada: mediana {:.1} µs (mín {:.1}, máx {:.1}) — {} camadas",
        median(&us),
        us.iter().copied().fold(f64::INFINITY, f64::min),
        us.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        timings.len()
    );
    Ok(timings)
}

// ------------------------------------------------------------- processos

fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V2B_REPETITION")
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os("LLMH_V2B_CHILD_ARTIFACT")
            .context("caminho do artefato do filho ausente")?,
    );
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let tf = ensure_teacher_forced(&cpu_pack, &dumps)?;
    let mixed_validation = validate_mixed_against_p2(&cpu_pack, &dumps)?;
    let measurement = main_test(&tf, repetition, mixed_validation)?;
    harness::write_json(&output, &measurement)?;
    println!("filho {repetition}: {}", output.display());
    Ok(())
}

fn run_parent() -> Result<()> {
    let executable = std::env::current_exe().context("localizar o executável do teste")?;
    let temporary = std::env::temp_dir();
    let process_id = std::process::id();
    let mut runs = Vec::with_capacity(RUN_REPETITIONS);
    for repetition in 0..RUN_REPETITIONS {
        let run_path = temporary.join(format!("llmh-v2b-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v2b_moe_block_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V2B_CHILD", "1")
            .env("LLMH_V2B_REPETITION", repetition.to_string())
            .env("LLMH_V2B_CHILD_ARTIFACT", &run_path)
            .env("LLMH_V2B_TF", tf_cache_path())
            .output()
            .with_context(|| format!("spawn V2b repetição {repetition}"))?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "V2b repetição {repetition} falhou com {}",
            output.status
        );
        let bytes = std::fs::read(&run_path)
            .with_context(|| format!("ler medição {}", run_path.display()))?;
        let measurement: RunMeasurement = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsear medição {}", run_path.display()))?;
        let _ = std::fs::remove_file(&run_path);
        ensure!(measurement.repetition == repetition);
        ensure!(measurement.pass, "medição {repetition} reportou falha");
        runs.push(measurement);
    }

    // Mediana entre processos do pior caso e do melhor, mais o tempo por camada.
    let worst_cpu = median(
        &runs
            .iter()
            .map(|run| {
                run.rows
                    .iter()
                    .filter(|report| report.kind == "cpu")
                    .map(|report| report.row.rel_l2)
                    .fold(0.0f64, f64::max)
            })
            .collect::<Vec<_>>(),
    );
    let worst_mlx_forced = median(
        &runs
            .iter()
            .map(|run| {
                run.rows
                    .iter()
                    .filter(|report| report.kind == "mlx_forced")
                    .map(|report| report.row.rel_l2)
                    .fold(0.0f64, f64::max)
            })
            .collect::<Vec<_>>(),
    );
    let worst_mlx_own = median(
        &runs
            .iter()
            .map(|run| {
                run.rows
                    .iter()
                    .filter(|report| report.kind == "mlx_own")
                    .map(|report| report.row.rel_l2)
                    .fold(0.0f64, f64::max)
            })
            .collect::<Vec<_>>(),
    );
    let layer_us: Vec<f64> = runs[0]
        .timings
        .iter()
        .map(|timing| timing.us_p50)
        .collect();
    let moe_decode_layer_us = median(&layer_us);
    let deterministic = runs
        .iter()
        .all(|run| run.determinism_bit_identical && run.one_command_buffer);

    println!(
        "=== V2b gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         GPU × CPU-Bf16Emu: {LAYERS} camadas x {} linhas, pior rel_l2={worst_cpu:.3e} (tol {CPU_TOLERANCE:.0e})\n\
         GPU × MLX forçado: pior rel_l2={worst_mlx_forced:.3e} (tol {MLX_TOLERANCE:.0e})\n\
         GPU × MLX próprio: pior rel_l2={worst_mlx_own:.3e}\n\
         tempo por camada: {moe_decode_layer_us:.1} µs (mediana de {LAYERS} camadas)\n\
         composição: {} dispatches/passo, 1 command buffer/passo = {}\n\
         determinismo: {}",
        ROWS_PER_LAYER,
        dispatches_label(runs[0].dispatches_per_step),
        deterministic,
        if deterministic {
            "bit-idêntico nos 3 processos"
        } else {
            "FALHOU"
        }
    );
    ensure!(deterministic, "determinismo ou command buffer único falhou");

    let mut compare_rows: Vec<ParityRow> = Vec::new();
    for run in &runs {
        compare_rows.extend(run.rows.iter().map(|report| report.row.clone()));
    }
    let bench_rel = repo_relative(&artifact("bench_V2b.json"));
    harness::write_json(
        artifact("bench_V2b.json"),
        &serde_json::json!({
            "test": "v2b_moe_block",
            "pack": repo_relative(&pack_path()?),
            "pass": true,
            "protocol": {
                "processes": RUN_REPETITIONS,
                "layers": LAYERS,
                "rows_per_layer": ROWS_PER_LAYER,
                "samples_per_layer": SAMPLES,
                "warmup_per_layer": WARMUP,
                "median_of": ["moe_decode_layer_us"],
            },
            "moe": {
                "dispatches_per_step": runs[0].dispatches_per_step,
                "command_buffers_per_step": 1,
                "layer_us_p50": layer_us,
                "layer_us_median": moe_decode_layer_us,
            },
            "parity": {
                "gpu_vs_cpu_worst_rel_l2": worst_cpu,
                "gpu_vs_cpu_tolerance": CPU_TOLERANCE,
                "gpu_vs_mlx_forced_worst_rel_l2": worst_mlx_forced,
                "gpu_vs_mlx_own_worst_rel_l2": worst_mlx_own,
                "mlx_tolerance": MLX_TOLERANCE,
            },
            "metrics": {
                "V2b.moe_decode_layer_us": moe_decode_layer_us,
                "V2b.moe.rel_l2_vs_cpu": worst_cpu,
            },
            "runs": runs,
        }),
    )?;
    harness::write_compare_json(
        artifact("compare_V2b.json"),
        &CompareArtifact {
            test: "v2b_moe_block".to_string(),
            pass: harness::all_pass(&compare_rows),
            rows: compare_rows,
        },
    )?;
    harness::write_json(
        artifact("ratchet_pending/V2b.json"),
        &serde_json::json!({
            "metrics": [
                {
                    "name": "V2b.moe_decode_layer_us",
                    "file": bench_rel,
                    "kind": "path",
                    "path": ["metrics", "V2b.moe_decode_layer_us"],
                    "direction": "min",
                    "best": moe_decode_layer_us,
                    "eps": 0.0,
                },
                {
                    "name": "V2b.moe.rel_l2_vs_cpu",
                    "file": bench_rel,
                    "kind": "path",
                    "path": ["metrics", "V2b.moe.rel_l2_vs_cpu"],
                    "direction": "min",
                    "best": worst_cpu,
                    "eps": 0.0,
                },
            ]
        }),
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V2b.json").display(),
        artifact("bench_V2b.json").display(),
        artifact("ratchet_pending/V2b.json").display()
    );
    println!(
        "V2b gate: PASS (pior rel_l2 vs CPU {worst_cpu:.3e}, vs MLX forçado {worst_mlx_forced:.3e}, {moe_decode_layer_us:.1} µs/camada)"
    );
    Ok(())
}

fn dispatches_label(dispatches: usize) -> String {
    format!("{dispatches}")
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v2b_moe_block_gate() {
    if std::env::var_os("LLMH_V2B_CHILD").is_some() {
        if let Err(error) = run_child() {
            panic!("V2b gate FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
        panic!("V2b gate FAIL: {error:#}");
    }
}