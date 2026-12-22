//! Gate da V2a — router MoE (softmax preciso, top-8 estável, normalização dos
//! pesos) e `gather_qmv` dos experts no Metal.
//!
//! Roda sob `lockf -k /tmp/llmh-pack.lock` com `LLMH_PACK` no pack realinhado
//! (V0a) e `LLMH_DUMPS` nos dumps v2:
//!
//! ```bash
//! cargo test --release -p gpu --test v2a_router_gather -- --ignored --nocapture
//! ```
//!
//! O que é verificado (critérios da V2a no plano V1 §3):
//! 1. **Índices top-8 iguais aos do oráculo em 100% das 156 linhas × 40 camadas
//!    do P3**, com entrada teacher-forced: o `mixed` de cada camada é gerado
//!    pelo oráculo CPU (API pública do `model`, mesma ordem de `forward_inner`
//!    do `decoder.rs:196-276`) e validado contra `P2/layer_XX_prefill_
//!    hc_mlp_mixed.npy` nas 7 camadas que o dump cobre;
//! 2. **probabilidades em T1** (softmax com `fast::exp`, saída bf16) contra
//!    `mlx_emu::emu::softmax_precise_row`; pesos normalizados em T1 contra
//!    `MoeWeights::route`;
//! 3. **casos sintéticos de empate**: 11 máximos iguais (entram os 8 MAIORES
//!    índices) e 9 empatados na fronteira;
//! 4. **`gather_qmv` em T0** contra `mlx_emu::qk::gather` / `mtp::qk32::Mat::gather`
//!    com `rows = 1`, com os índices lidos de buffer GPU;
//! 5. **nenhum `waitUntilCompleted` entre router e gather**: a cadeia
//!    softmax → top-8 → normalização → gather roda em **um** command buffer
//!    (contagem do `Recorder`);
//! 6. **determinismo** bit-exato;
//! 7. **bench** `V2a.gather_qmv_gbps` (N = 3 processos, mediana) na cadeia
//!    gate+up+down das 40 camadas com os 8 experts reais de um token.
//!
//! Artefatos: `compare_V2a.json`, `bench_V2a.json` e `ratchet_pending/V2a.json`.
//!
//! O teste **não ignorado** `synthetic_gather_qmv_matches_the_cpu_oracle`
//! cobre o `gather_qmv` (inclusive o caminho lento e 8 bits) contra o mesmo
//! oráculo CPU num pack sintético, sem pack real — roda em `cargo test
//! --workspace` (skip apenas se não houver device Metal).

#![allow(clippy::too_many_arguments)]
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView, ElementType};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, compare};
use gpu::k_gather::{
    GatherMat, fill_indices, gather_qmv, pipeline_cache, router_normalize, router_softmax,
    router_topk,
};
use gpu::pack::GpuPack;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::{DType, Pack};
use model::config::{LayerType, ModelConfig};
use model::decoder::{DECODER_FLAT_HIDDEN, HC_STREAMS};
use model::gdn::{GDN_HIDDEN, GdnState, GdnWeights};
use model::hc::{HcWeights, hc_read, hc_write};
use model::kvcache::KvCache;
use model::mlx_emu::emu;
use model::mlx_emu::qk;
use model::moe_block::{MoeWeights, NUM_EXPERTS, TOP_K};
use model::mtp::qk32;
use model::ple::PleLayer;
use model::precision::{Precision, rp};
use model::qsa::{HEAD_DIM, NUM_KV_HEADS, Qsa};
use objc2_metal::MTLDevice;
use serde::Serialize;

/// Camadas do tronco e posições do P3.
const LAYERS: usize = 40;
/// Posições do prefill P3.
const ROWS: usize = 156;
/// Largura oculta (entrada/saída do bloco MoE).
const HIDDEN: usize = GDN_HIDDEN;
/// Grupo de quantização do tronco.
const GROUP_SIZE: usize = 64;
/// Grupo da cabeça MTP.
const MTP_GROUP_SIZE: usize = 32;
/// Amostras de tempo por processo.
const SAMPLES: usize = 15;
/// Aquecimentos antes de cronometrar.
const WARMUP: usize = 2;
/// Processos independentes do protocolo do plano V1 §2.
const RUN_REPETITIONS: usize = 3;
/// Tolerância do `mixed` teacher-forced contra o dump P2 (mesma da S3b).
const MIXED_TOLERANCE: f64 = 1e-2;
/// Camadas que o P2 cobre com `hc_mlp_mixed`.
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

/// `prompts.<pass>.token_ids` do `CAPTURE_MANIFEST.json` dos dumps.
fn prefill_ids_from_manifest(dumps: &Path, pass: &str) -> Result<Option<Vec<u32>>> {
    let path = dumps.join("CAPTURE_MANIFEST.json");
    if !path.exists() {
        return Ok(None);
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let manifest: serde_json::Value = serde_json::from_str(&text).context("parse manifest")?;
    let ids = manifest
        .get("prompts")
        .and_then(|prompts| prompts.get(pass))
        .and_then(|prompt| prompt.get("token_ids"))
        .and_then(|ids| ids.as_array())
        .map(|ids| {
            ids.iter()
                .filter_map(|id| id.as_u64())
                .filter_map(|value| u32::try_from(value).ok())
                .collect::<Vec<u32>>()
        });
    Ok(ids)
}

/// Lê um dump f32 `[rows, columns]` (verifica o shape).
fn read_matrix(path: &Path, rows: usize, columns: usize) -> Result<Vec<f32>> {
    let (values, shape) = read_npy_f32(path).with_context(|| format!("read {}", path.display()))?;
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

/// Entradas e referências geradas pelo oráculo CPU para as 40 camadas × 156
/// posições do P3 (todas determinísticas, independentes de GPU).
#[derive(Debug)]
struct TeacherForced {
    layers: usize,
    rows: usize,
    /// Logits do router `[layers, rows, 256]` (`qk::forward` com `rows = 1`,
    /// isto é, o `qmv` que o decode usa — nunca o caminho `qmm` do lote).
    logits: Vec<f32>,
    /// `mixed` de cada camada `[layers, rows, 2048]` (saída do `hc_read` do
    /// `mlp_hc`, entrada do bloco MoE).
    mixed: Vec<f32>,
    /// `route().topk_idx` — ordem pública descendente, empate pelo maior índice.
    topk_idx: Vec<u32>,
    /// `route().topk_probs` — pesos normalizados na ordem descendente.
    topk_probs: Vec<f32>,
    /// `route().execution_idx` — ordem ascendente do `argpartition`.
    exec_idx: Vec<u32>,
    /// `route().execution_weights` — pesos normalizados na ordem de execução.
    exec_weights: Vec<f32>,
}

impl TeacherForced {
    fn logits(&self, layer: usize, row: usize) -> &[f32] {
        &self.logits[(layer * self.rows + row) * NUM_EXPERTS..][..NUM_EXPERTS]
    }
    fn mixed(&self, layer: usize, row: usize) -> &[f32] {
        &self.mixed[(layer * self.rows + row) * HIDDEN..][..HIDDEN]
    }
    fn topk_idx(&self, layer: usize, row: usize) -> &[u32] {
        &self.topk_idx[(layer * self.rows + row) * TOP_K..][..TOP_K]
    }
    fn topk_probs(&self, layer: usize, row: usize) -> &[f32] {
        &self.topk_probs[(layer * self.rows + row) * TOP_K..][..TOP_K]
    }
    fn exec_idx(&self, layer: usize, row: usize) -> &[u32] {
        &self.exec_idx[(layer * self.rows + row) * TOP_K..][..TOP_K]
    }
    fn exec_weights(&self, layer: usize, row: usize) -> &[f32] {
        &self.exec_weights[(layer * self.rows + row) * TOP_K..][..TOP_K]
    }
}

/// `mixed` teacher-forced de uma camada: replica `forward_inner` do
/// `decoder.rs:196-276` até o `hc_read` do `mlp_hc`, usando apenas APIs
/// públicas do `model` (o crate fica congelado como oráculo).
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

    // PLE (camada 1, `ple_layer_ids=[2]` 1-based): soma antes do HC de atenção.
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
    let mut hyper = hc_write(&hyper, &block_out, &inject, HC_STREAMS, HIDDEN)?;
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

/// Gera `mixed` + logits + roteamento de referência para as 40 camadas × 156
/// posições do P3.
fn build_teacher_forced(pack: &Pack, dumps: &Path) -> Result<TeacherForced> {
    let config = ModelConfig::from_file(&pack.root.join("config.json"))
        .context("read decoder config.json")?;
    let text = config
        .text_config()
        .context("config is missing text_config")?;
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

    let mut logits = vec![0.0f32; LAYERS * ROWS * NUM_EXPERTS];
    let mut mixed = vec![0.0f32; LAYERS * ROWS * HIDDEN];
    let mut topk_idx = vec![0u32; LAYERS * ROWS * TOP_K];
    let mut topk_probs = vec![0.0f32; LAYERS * ROWS * TOP_K];
    let mut exec_idx = vec![0u32; LAYERS * ROWS * TOP_K];
    let mut exec_weights = vec![0.0f32; LAYERS * ROWS * TOP_K];

    let started = Instant::now();
    for layer in 0..LAYERS {
        let h = read_matrix(
            &dumps.join(format!("P3/layer_{layer:02}_prefill_layer_in.npy")),
            ROWS,
            DECODER_FLAT_HIDDEN,
        )?;
        let mixed_layer = mixed_teacher_forced(pack, text, layer, &h, &ids)?;
        mixed[layer * ROWS * HIDDEN..(layer + 1) * ROWS * HIDDEN].copy_from_slice(&mixed_layer);

        let gate = qk::QMat::from_pack(
            pack,
            &format!("language_model.model.layers.{layer}.mlp.gate"),
        )?;
        let moe = MoeWeights::open_with_precision(pack, layer, Precision::Bf16Emu)?;
        for row in 0..ROWS {
            let x = &mixed_layer[row * HIDDEN..(row + 1) * HIDDEN];
            // Logits pelo caminho M = 1 (qmv), que é o do decode; o lote
            // usaria qmm_splitk e não é o que o kernel do router replica.
            let logits_row = qk::forward(&gate, x, 1);
            logits[(layer * ROWS + row) * NUM_EXPERTS..][..NUM_EXPERTS]
                .copy_from_slice(&logits_row);
            // Referência completa (probs, top-8, pesos normalizados em bf16).
            let routing = moe.route(x, 1)?;
            let base = layer * ROWS + row;
            for slot in 0..TOP_K {
                topk_idx[base * TOP_K + slot] = routing.topk_idx[slot] as u32;
                topk_probs[base * TOP_K + slot] = routing.topk_probs[slot];
            }
            // `MoeRouting.execution_idx` é privado, mas a ordem de execução é
            // **exatamente** o inverso de `topk_idx`: `select_topk` ordena por
            // (probabilidade desc, índice desc) e `argpartition` retém os
            // últimos k do ascendente, isto é, (probabilidade asc, índice asc) —
            // o reverso do array. `execution_weights` é o mesmo reverso de
            // `topk_probs` (é assim que `route` remapeia os slots).
            for slot in 0..TOP_K {
                exec_idx[base * TOP_K + slot] = topk_idx[base * TOP_K + (TOP_K - 1 - slot)];
                exec_weights[base * TOP_K + slot] = topk_probs[base * TOP_K + (TOP_K - 1 - slot)];
            }
        }
        if layer % 10 == 0 {
            println!(
                "  teacher-forced: camada {layer}/{LAYERS} ({:.1}s)",
                started.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "teacher-forced pronto: {} camadas x {:?} posições em {:.1}s",
        LAYERS,
        ROWS,
        started.elapsed().as_secs_f64()
    );
    Ok(TeacherForced {
        layers: LAYERS,
        rows: ROWS,
        logits,
        mixed,
        topk_idx,
        topk_probs,
        exec_idx,
        exec_weights,
    })
}

/// Valida a replicação do `mixed` contra os dumps P2 (`hc_mlp_mixed`), que
/// cobrem 7 camadas × 23 posições — inclusive a camada com PLE (1) e as QSA.
fn validate_mixed_against_p2(pack: &Pack, dumps: &Path) -> Result<Vec<(usize, f64)>> {
    let config = ModelConfig::from_file(&pack.root.join("config.json"))
        .context("read decoder config.json")?;
    let text = config
        .text_config()
        .context("config is missing text_config")?;
    // Os ids do prefill do P2 não foram dumpados em .npy; a fonte autoritativa
    // é o manifesto da captura (`prompts.P2.token_ids`).
    let ids = prefill_ids_from_manifest(dumps, "P2")?
        .or_else(|| {
            // Fallback conservador (só se o manifesto não trouxe os ids).
            let ids = read_ids(&dumps.join("P3/ids.npy")).ok()?;
            (ids.len() >= 23).then(|| ids[..23].to_vec())
        })
        .context("ids do prefill do P2 indisponíveis (manifesto sem prompts.P2.token_ids)")?;
    let rows = ids.len();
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
        let got = mixed_teacher_forced(pack, text, layer, &h, &ids)?;
        let rel = harness_io::metrics::rel_l2(&reference, &got);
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

const TF_MAGIC: &[u8; 8] = b"LLMHV2AT";

fn tf_cache_path() -> PathBuf {
    if let Some(path) = std::env::var_os("LLMH_V2A_TF") {
        return PathBuf::from(path);
    }
    std::env::temp_dir().join(format!("llmh-v2a-tf-{}.bin", std::process::id()))
}

fn write_tf_cache(path: &Path, tf: &TeacherForced) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(TF_MAGIC);
    for value in [
        tf.layers as u32,
        tf.rows as u32,
        NUM_EXPERTS as u32,
        TOP_K as u32,
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let payload_start = bytes.len();
    for value in &tf.logits {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for value in &tf.mixed {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for value in &tf.topk_idx {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for value in &tf.topk_probs {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for value in &tf.exec_idx {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for value in &tf.exec_weights {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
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
    ensure!(
        bytes.len() >= 32,
        "cache TF curto demais: {} B",
        bytes.len()
    );
    ensure!(bytes[..8] == TF_MAGIC[..], "cache TF com magic inválido");
    let header = |offset: usize| -> u32 {
        u32::from_le_bytes(
            bytes[8 + offset * 4..8 + offset * 4 + 4]
                .try_into()
                .unwrap(),
        )
    };
    let (layers, rows, experts, k) = (
        header(0) as usize,
        header(1) as usize,
        header(2) as usize,
        header(3) as usize,
    );
    ensure!(
        layers == LAYERS && rows == ROWS && experts == NUM_EXPERTS && k == TOP_K,
        "cache TF com geometria {layers}x{rows} experts={experts} k={k}"
    );
    let checksum_offset = bytes.len() - 8;
    ensure!(
        fnv1a(&bytes[24..checksum_offset])
            == u64::from_le_bytes(bytes[checksum_offset..].try_into().unwrap()),
        "cache TF corrompido (checksum)"
    );
    let mut cursor = 24usize;
    let f32_array = |count: usize, cursor: &mut usize| -> Result<Vec<f32>> {
        ensure!(*cursor + count * 4 <= bytes.len(), "cache TF truncado");
        let values = bytes[*cursor..*cursor + count * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_bits(u32::from_le_bytes(chunk.try_into().unwrap())))
            .collect();
        *cursor += count * 4;
        Ok(values)
    };
    let logits = f32_array(layers * rows * experts, &mut cursor)?;
    let mixed = f32_array(layers * rows * HIDDEN, &mut cursor)?;
    let u32_array = |count: usize, cursor: &mut usize| -> Result<Vec<u32>> {
        ensure!(*cursor + count * 4 <= bytes.len(), "cache TF truncado");
        let values = bytes[*cursor..*cursor + count * 4]
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        *cursor += count * 4;
        Ok(values)
    };
    let topk_idx = u32_array(layers * rows * k, &mut cursor)?;
    let topk_probs = f32_array(layers * rows * k, &mut cursor)?;
    let exec_idx = u32_array(layers * rows * k, &mut cursor)?;
    let exec_weights = f32_array(layers * rows * k, &mut cursor)?;
    Ok(TeacherForced {
        layers,
        rows,
        logits,
        mixed,
        topk_idx,
        topk_probs,
        exec_idx,
        exec_weights,
    })
}

/// Lê o cache do teacher-forcing ou o gera (a validação contra P2 é separada,
/// em `validate_mixed_against_p2`, e roda em todo processo). Caminho vem de
/// `LLMH_V2A_TF`.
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

// ------------------------------------------------------------- casos do gather

/// Um caso real de `gather_qmv` sobre uma projeção de experts do pack.
struct GatherCase {
    label: String,
    base: String,
    group_size: usize,
    layer: usize,
    /// Primeira linha (do P3) usada como token.
    row: usize,
    /// Tokos (linhas): 1 = decode, 23 = prefill curto do P2.
    tokens: usize,
    /// Experts por token (1 = um par isolado, `rows = 1` do critério; 8 = o
    /// top-8 completo de um token).
    experts_per_token: usize,
    /// `R` total (tokens × top-8) que o MLX usa no critério do
    /// `gather_qmm_rhs` (`R >= 64 && R/E >= 4`).
    total_pairs: usize,
}

impl GatherCase {
    /// Pares (token, expert): cada token contribui com os primeiros
    /// `experts_per_token` experts do roteamento de referência, na ordem de
    /// execução (ascendente, como o `argpartition`).
    fn pairs(&self, tf: &TeacherForced) -> Result<Vec<u32>> {
        ensure!(
            self.experts_per_token >= 1 && self.experts_per_token <= TOP_K,
            "case {}: experts_per_token={} fora de 1..={TOP_K}",
            self.label,
            self.experts_per_token
        );
        ensure!(
            self.row + self.tokens <= tf.rows,
            "case {}: linhas {}..{} fora do dump",
            self.label,
            self.row,
            self.row + self.tokens
        );
        let mut indices = Vec::with_capacity(self.tokens * self.experts_per_token);
        for token in 0..self.tokens {
            indices.extend_from_slice(
                &tf.exec_idx(self.layer, self.row + token)[..self.experts_per_token],
            );
        }
        Ok(indices)
    }

    /// Ativação de cada par: a linha `mixed` do token, replicada por expert
    /// (`_gather_sort` do SwitchGLU faz `x.flatten(0,-3)[order // k]`).
    /// Devolve a linha inteira (2048); `down_proj` tem K = 512 e o chamador
    /// trunca as primeiras `K` colunas — a proveniência semântica de `x` não
    /// importa para a paridade GPU × oráculo (mesma convenção da V1 no
    /// `out_proj`, cuja K = 4096 também não é dumpada).
    fn activation(&self, tf: &TeacherForced) -> Vec<f32> {
        let mut x = Vec::with_capacity(self.tokens * self.experts_per_token * HIDDEN);
        for token in 0..self.tokens {
            let row = tf.mixed(self.layer, self.row + token);
            for _ in 0..self.experts_per_token {
                x.extend_from_slice(row);
            }
        }
        x
    }

    /// As mesmas linhas truncadas nas primeiras `columns` colunas (para
    /// matrizes cujo K é menor que a largura oculta, como `down_proj`).
    fn activation_columns(&self, tf: &TeacherForced, columns: usize) -> Vec<f32> {
        let full = self.activation(tf);
        full.chunks_exact(HIDDEN)
            .flat_map(|row| row[..columns].to_vec())
            .collect()
    }
}

fn gather_cases(tf: &TeacherForced) -> Vec<GatherCase> {
    let moe_base = |layer: usize| format!("language_model.model.layers.{layer}.mlp.switch_mlp");
    let _ = &tf;
    vec![
        // decode (M = 1 por par): o regime do gate — R < 64, gather_qmv puro
        GatherCase {
            label: "gate_proj q4/g64 camada 0, decode R=1".to_string(),
            base: format!("{}.gate_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 0,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
        GatherCase {
            label: "up_proj q4/g64 camada 0, decode R=1".to_string(),
            base: format!("{}.up_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 0,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
        GatherCase {
            label: "down_proj q4/g64 camada 0, decode R=1".to_string(),
            base: format!("{}.down_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 0,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
        GatherCase {
            label: "down_proj q4/g64 camada 39 (QSA), decode R=1".to_string(),
            base: format!("{}.down_proj", moe_base(39)),
            group_size: GROUP_SIZE,
            layer: 39,
            row: 42,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
        // um token inteiro: 8 experts distintos num único dispatch, R = 8
        GatherCase {
            label: "gate_proj/up_proj/down_proj camada 0, token R=8".to_string(),
            base: format!("{}.gate_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 1,
            tokens: 1,
            experts_per_token: TOP_K,
            total_pairs: TOP_K,
        },
        GatherCase {
            label: "up_proj camada 0, token R=8".to_string(),
            base: format!("{}.up_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 1,
            tokens: 1,
            experts_per_token: TOP_K,
            total_pairs: TOP_K,
        },
        GatherCase {
            label: "down_proj camada 0, token R=8".to_string(),
            base: format!("{}.down_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 1,
            tokens: 1,
            experts_per_token: TOP_K,
            total_pairs: TOP_K,
        },
        GatherCase {
            label: "down_proj camada 20, token R=8".to_string(),
            base: format!("{}.down_proj", moe_base(20)),
            group_size: GROUP_SIZE,
            layer: 20,
            row: 0,
            tokens: 1,
            experts_per_token: TOP_K,
            total_pairs: TOP_K,
        },
        // prefill curto do P2: 23 tokens x 8 experts = 184 pares, R/E = 0
        GatherCase {
            label: "down_proj camada 0, prefill 23 tokens R=184".to_string(),
            base: format!("{}.down_proj", moe_base(0)),
            group_size: GROUP_SIZE,
            layer: 0,
            row: 0,
            tokens: 23,
            experts_per_token: TOP_K,
            total_pairs: 23 * TOP_K,
        },
        GatherCase {
            label: "gate_proj camada 39, prefill 23 tokens R=184".to_string(),
            base: format!("{}.gate_proj", moe_base(39)),
            group_size: GROUP_SIZE,
            layer: 39,
            row: 0,
            tokens: 23,
            experts_per_token: TOP_K,
            total_pairs: 23 * TOP_K,
        },
        // cabeça MTP: mesmos experts, grupo 32 (oráculo `qk32`)
        GatherCase {
            label: "gate_proj q4/g32 (MTP), decode R=1".to_string(),
            base: "mtp.layers.0.mlp.switch_mlp.gate_proj".to_string(),
            group_size: MTP_GROUP_SIZE,
            layer: 0,
            row: 3,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
        GatherCase {
            label: "down_proj q4/g32 (MTP), decode R=1".to_string(),
            base: "mtp.layers.0.mlp.switch_mlp.down_proj".to_string(),
            group_size: MTP_GROUP_SIZE,
            layer: 0,
            row: 3,
            tokens: 1,
            experts_per_token: 1,
            total_pairs: 1,
        },
    ]
}

/// Referência do `gather_qmv`: o MLX agrupa os pares por expert e chama
/// `gather` uma vez por expert (é o que `moe_block::combine` faz, e é por isso
/// que o oráculo `qk::gather` tem assinatura de um expert × N linhas).
fn gather_reference(
    cpu_pack: &Pack,
    case: &GatherCase,
    indices: &[u32],
    x: &[f32],
) -> Result<Vec<f32>> {
    // K vem do próprio expert (a base é 3-D: o `from_pack` 2-D não serve).
    let input = if case.group_size == GROUP_SIZE {
        qk::QMat::expert_from_pack(cpu_pack, &case.base, 0)?.input()
    } else {
        qk32::Mat::expert_from_pack(cpu_pack, &case.base, 0, case.group_size)?.input()
    };
    ensure!(
        indices.len() * input == x.len(),
        "case {}: x com {} valores != {} pares x K={input}",
        case.label,
        x.len(),
        indices.len()
    );
    // Agrupamento por expert (ordem estável de par).
    let mut by_expert: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (pair, &expert) in indices.iter().enumerate() {
        by_expert.entry(expert).or_default().push(pair);
    }
    let mut y: Vec<Option<Vec<f32>>> = vec![None; indices.len()];
    for (expert, pairs) in by_expert {
        let expert = expert as usize;
        let mut batch: Vec<f32> = Vec::with_capacity(pairs.len() * HIDDEN);
        if case.group_size == GROUP_SIZE {
            let mat = qk::QMat::expert_from_pack(cpu_pack, &case.base, expert)?;
            for &pair in &pairs {
                batch.extend_from_slice(&x[pair * mat.input()..(pair + 1) * mat.input()]);
            }
            let out = qk::gather(&mat, &batch, pairs.len(), case.total_pairs, NUM_EXPERTS);
            for (slot, &pair) in pairs.iter().enumerate() {
                y[pair] = Some(out[slot * mat.out()..(slot + 1) * mat.out()].to_vec());
            }
        } else {
            let mat = qk32::Mat::expert_from_pack(cpu_pack, &case.base, expert, case.group_size)?;
            for &pair in &pairs {
                batch.extend_from_slice(&x[pair * mat.input()..(pair + 1) * mat.input()]);
            }
            let out = mat.gather(&batch, pairs.len(), case.total_pairs, NUM_EXPERTS);
            for (slot, &pair) in pairs.iter().enumerate() {
                y[pair] = Some(out[slot * mat.out()..(slot + 1) * mat.out()].to_vec());
            }
        }
    }
    let flat = y
        .into_iter()
        .enumerate()
        .flat_map(|(pair, row)| row.unwrap_or_else(|| panic!("par {pair} sem referência")))
        .collect();
    Ok(flat)
}

// ------------------------------------------------------------ medição do gate

/// Um caso do router (softmax + top-8 + normalização) de uma camada.
#[derive(Debug, Serialize, serde::Deserialize)]
struct RouterReport {
    layer: usize,
    command_buffers: usize,
    probs_row: ParityRow,
    topk_desc_row: ParityRow,
    matched_rows: usize,
    divergent_rows: Vec<usize>,
}

/// Um caso do `gather_qmv`.
#[derive(Debug, Serialize, serde::Deserialize)]
struct GatherReport {
    label: String,
    row: ParityRow,
    bytes_per_dispatch: usize,
    kernel: String,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct RunMeasurement {
    repetition: usize,
    pass: bool,
    mixed_validation: Vec<(usize, f64)>,
    router: Vec<RouterReport>,
    router_cases: Vec<ParityRow>,
    gather: Vec<GatherReport>,
    synthetic_ties: Vec<ParityRow>,
    single_command_buffer: bool,
    determinism_bit_identical: bool,
    determinism_values: usize,
    bench: GatherBench,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct GatherBench {
    layers: usize,
    dispatches_per_sample: usize,
    pairs: usize,
    bytes_per_sample: u64,
    gbps_p50: f64,
    gbps_min: f64,
    us_per_sample_p50: f64,
}

/// Roda a paridade e o bench de um processo (filho).
fn main_test(
    tf: &TeacherForced,
    repetition: usize,
    mixed_validation: Vec<(usize, f64)>,
) -> Result<RunMeasurement> {
    let started = Instant::now();
    let pack_dir = pack_path()?;
    let _dumps = dumps_path()?;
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

    // ------------------------------------------------------- 1. router (P3)
    let mut router = Vec::new();
    let mut router_cases = Vec::new();
    let mut single_command_buffer = true;
    for layer in 0..LAYERS {
        let mut logits_view = arena.alloc_f32(ROWS * NUM_EXPERTS)?;
        for row in 0..ROWS {
            logits_view.as_f32_mut()[row * NUM_EXPERTS..][..NUM_EXPERTS]
                .copy_from_slice(tf.logits(layer, row));
        }
        let probs_view = arena.alloc_f32(ROWS * NUM_EXPERTS)?;
        let idx_desc = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
        let idx_asc = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
        let w_desc = arena.alloc_f32(ROWS * TOP_K)?;
        let w_asc = arena.alloc_f32(ROWS * TOP_K)?;

        recorder.reset_stats();
        recorder.begin_step()?;
        router_softmax(&mut recorder, &logits_view, &probs_view, NUM_EXPERTS)?;
        router_topk(
            &mut recorder,
            &probs_view,
            &idx_desc,
            &idx_asc,
            NUM_EXPERTS,
            TOP_K,
        )?;
        router_normalize(
            &mut recorder,
            &probs_view,
            &idx_asc,
            &idx_desc,
            &w_asc,
            &w_desc,
            NUM_EXPERTS,
            TOP_K,
        )?;
        recorder.commit_and_wait()?;
        let command_buffers = recorder.stats().command_buffers;
        if command_buffers != 1 {
            single_command_buffer = false;
        }

        // referências (oráculo) em ordem plana
        let mut expected_probs: Vec<f32> = Vec::with_capacity(ROWS * NUM_EXPERTS);
        let mut expected_topk: Vec<u32> = Vec::with_capacity(ROWS * TOP_K);
        let mut expected_topk_probs: Vec<f32> = Vec::with_capacity(ROWS * TOP_K);
        let mut expected_exec_weights: Vec<f32> = Vec::with_capacity(ROWS * TOP_K);
        for row in 0..ROWS {
            expected_probs.extend(emu::softmax_precise_row(tf.logits(layer, row)));
            expected_topk.extend_from_slice(tf.topk_idx(layer, row));
            expected_topk_probs.extend_from_slice(tf.topk_probs(layer, row));
            expected_exec_weights.extend_from_slice(tf.exec_weights(layer, row));
        }

        let probs_row = compare(
            Tier::T1_TRANSCENDENTAL,
            "V2a.router",
            format!("layer_{layer:02}_probs_vs_oracle"),
            &expected_probs,
            probs_view.as_f32(),
        );
        // Os pesos normalizados herdam o 1 ULP bf16 do `fast::exp` do softmax
        // (as probs de entrada diferem do oráculo em ~1 ULP), então o tier é T1
        // — é também o que o plano pede ("probabilidades em T1").
        let topk_desc_row = compare(
            Tier::T1,
            "V2a.router",
            format!("layer_{layer:02}_topk_probs_vs_oracle"),
            &expected_topk_probs,
            w_desc.as_f32(),
        );

        // Índices: igualdade EXATA, linha a linha, nas duas ordens.
        let mut divergent_rows = Vec::new();
        for row in 0..ROWS {
            let got_desc: Vec<u32> = idx_desc
                .as_u32()
                .iter()
                .skip(row * TOP_K)
                .take(TOP_K)
                .copied()
                .collect();
            let expected_desc: Vec<u32> = tf.topk_idx(layer, row).to_vec();
            let got_asc: Vec<u32> = idx_asc
                .as_u32()
                .iter()
                .skip(row * TOP_K)
                .take(TOP_K)
                .copied()
                .collect();
            let expected_asc: Vec<u32> = tf.exec_idx(layer, row).to_vec();
            if got_desc != expected_desc || got_asc != expected_asc {
                divergent_rows.push(row);
            }
        }
        let matched_rows = ROWS - divergent_rows.len();
        println!(
            "camada {layer:02}: probs rel_l2={:.3e} ulp={} mismatch={:.2e} pass={} | pesos rel_l2={:.3e} ulp={} mismatch={:.2e} pass={} | topk {matched_rows}/{ROWS}",
            probs_row.rel_l2,
            probs_row.max_ulp_bf16,
            probs_row.mismatch_frac,
            probs_row.pass,
            topk_desc_row.rel_l2,
            topk_desc_row.max_ulp_bf16,
            topk_desc_row.mismatch_frac,
            topk_desc_row.pass,
        );
        router_cases.push(probs_row.clone());
        router_cases.push(topk_desc_row.clone());
        router.push(RouterReport {
            layer,
            command_buffers,
            probs_row,
            topk_desc_row,
            matched_rows,
            divergent_rows,
        });
        arena.reset();
    }
    let total_matched: usize = router.iter().map(|report| report.matched_rows).sum();
    println!(
        "router: {LAYERS} camadas x {ROWS} posições, top-8 idêntico em {total_matched}/{} linhas; um command buffer por camada = {single_command_buffer}",
        LAYERS * ROWS
    );

    // -------------------------------------------------- 2. gather_qmv real
    let mut gather = Vec::new();
    for case in gather_cases(tf) {
        let mat = GatherMat::open(&pack, &case.base, case.group_size)
            .with_context(|| format!("{}: abrir projeção de experts", case.label))?;
        let indices = case.pairs(tf)?;
        let pairs = indices.len();
        // `down_proj` (K = 512) recebe as primeiras colunas da linha; gate/up
        // (K = 2048) recebem a linha inteira.
        let x = case.activation_columns(tf, mat.input);
        ensure!(
            x.len() == pairs * mat.input,
            "{}: ativação com {} valores != {pairs} x K={}",
            case.label,
            x.len(),
            mat.input
        );
        let mut x_view = arena.alloc_f32(x.len())?;
        x_view.fill_f32(&x);
        let mut idx_view = arena.alloc(pairs, ElementType::U32)?;
        fill_indices(&mut idx_view, &indices);
        let y_view = arena.alloc_f32(pairs * mat.out)?;
        recorder.begin_step()?;
        gather_qmv(&mut recorder, &mat, &x_view, &idx_view, &y_view, pairs)?;
        recorder.commit_and_wait()?;
        let expected = gather_reference(&cpu_pack, &case, &indices, &x)?;
        ensure!(
            expected.len() == y_view.elements(),
            "{}: referência com {} valores, GPU {}",
            case.label,
            expected.len(),
            y_view.elements()
        );
        let row = compare(
            Tier::T0,
            "V2a.gather_qmv",
            case.label.clone(),
            &expected,
            y_view.as_f32(),
        );
        println!(
            "gather: {:<52} [{} {}bits g{} {}x{}] {pairs} pares mismatch_frac={:.3e} ulp={} rel_l2={:.3e} pass={}",
            case.label,
            mat.kernel_name(),
            mat.bits,
            mat.group_size,
            mat.out,
            mat.input,
            row.mismatch_frac,
            row.max_ulp_bf16,
            row.rel_l2,
            row.pass
        );
        ensure!(row.pass, "{}: gather_qmv fora do T0 ({row:?})", case.label);
        gather.push(GatherReport {
            label: case.label.clone(),
            row,
            bytes_per_dispatch: mat.bytes_per_pairs(&indices),
            kernel: mat.kernel_name().to_string(),
        });
        arena.reset();
    }

    // ------------------------------------------ 3. um command buffer (P3)
    // A cadeia inteira (softmax -> top-8 -> normalização -> gather) de UMA
    // camada, sem commit no meio: é o contrato do decode da V9.
    single_command_buffer = single_command_buffer
        && single_buffer_chain(&mut recorder, &mut arena, tf, &pack, &cpu_pack)?;

    // ------------------------------------------------ 4. determinismo real
    let determinism_bit_identical = determinism_check(&mut recorder, &mut arena, tf, &pack)?;

    // --------------------------------------------------- 5. bench (GB/s)
    let bench = gather_bench(&mut recorder, &mut arena, tf, &pack)?;

    let pass = all_pass_measurement(
        &router,
        &gather,
        &router_cases,
        single_command_buffer,
        determinism_bit_identical,
    );
    println!(
        "processo {repetition}: {} em {:.1}s (gather {:.1} GB/s p50, {:.1} µs/amostra)",
        if pass { "PASS" } else { "FAIL" },
        started.elapsed().as_secs_f64(),
        bench.gbps_p50,
        bench.us_per_sample_p50
    );
    Ok(RunMeasurement {
        repetition,
        pass,
        mixed_validation,
        router,
        router_cases,
        gather,
        synthetic_ties: Vec::new(),
        single_command_buffer,
        determinism_bit_identical,
        determinism_values: 0,
        bench,
    })
}

fn all_pass_measurement(
    router: &[RouterReport],
    gather: &[GatherReport],
    router_cases: &[ParityRow],
    single_command_buffer: bool,
    determinism_bit_identical: bool,
) -> bool {
    let router_parity = !router.is_empty()
        && router.iter().all(|report| {
            report.probs_row.pass
                && report.topk_desc_row.pass
                && report.divergent_rows.is_empty()
                && report.command_buffers == 1
        });
    let gather_parity = !gather.is_empty() && gather.iter().all(|case| case.row.pass);
    router_parity
        && gather_parity
        && harness::all_pass(router_cases)
        && single_command_buffer
        && determinism_bit_identical
}

/// A cadeia completa do router + um `gather_qmv` num único command buffer.
/// Devolve `true` se foi exatamente um buffer.
fn single_buffer_chain(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    pack: &GpuPack,
    cpu_pack: &Pack,
) -> Result<bool> {
    let layer = 0usize;
    let row = 0usize;
    let mut logits_view = arena.alloc_f32(NUM_EXPERTS)?;
    logits_view.fill_f32(tf.logits(layer, row));
    let probs_view = arena.alloc_f32(NUM_EXPERTS)?;
    let idx_desc = arena.alloc(TOP_K, ElementType::U32)?;
    let idx_asc = arena.alloc(TOP_K, ElementType::U32)?;
    let w_asc = arena.alloc_f32(TOP_K)?;
    let w_desc = arena.alloc_f32(TOP_K)?;
    let case = GatherCase {
        label: "down_proj camada 0, decode R=1".to_string(),
        base: "language_model.model.layers.0.mlp.switch_mlp.down_proj".to_string(),
        group_size: GROUP_SIZE,
        layer,
        row,
        tokens: 1,
        experts_per_token: 1,
        total_pairs: 1,
    };
    let mat = GatherMat::open(pack, &case.base, case.group_size)?;
    let indices = case.pairs(tf)?;
    let x = case.activation_columns(tf, mat.input);
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let mut idx_view = arena.alloc(indices.len(), ElementType::U32)?;
    fill_indices(&mut idx_view, &indices);
    let y_view = arena.alloc_f32(mat.out)?;

    recorder.reset_stats();
    recorder.begin_step()?;
    router_softmax(recorder, &logits_view, &probs_view, NUM_EXPERTS)?;
    router_topk(
        recorder,
        &probs_view,
        &idx_desc,
        &idx_asc,
        NUM_EXPERTS,
        TOP_K,
    )?;
    router_normalize(
        recorder,
        &probs_view,
        &idx_asc,
        &idx_desc,
        &w_asc,
        &w_desc,
        NUM_EXPERTS,
        TOP_K,
    )?;
    gather_qmv(recorder, &mat, &x_view, &idx_view, &y_view, 1)?;
    recorder.commit_and_wait()?;
    let buffers = recorder.stats().command_buffers;
    println!(
        "cadeia router + gather em {buffers} command buffer(s) (alvo 1, sem waitUntilCompleted no meio)"
    );
    // o resultado do gather tem de ser o mesmo do que a execução isolada daria
    let expected = gather_reference(cpu_pack, &case, &indices, &x)?;
    let row = compare(
        Tier::T0,
        "V2a.gather_qmv",
        case.label,
        &expected,
        y_view.as_f32(),
    );
    ensure!(row.pass, "cadeia em um buffer: gather fora do T0 ({row:?})");
    Ok(buffers == 1)
}

/// Duas execuções bit-idênticas do router + gather (determinismo).
fn determinism_check(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    pack: &GpuPack,
) -> Result<bool> {
    let layer = 0usize;
    let row = 5usize;
    let mut logits_view = arena.alloc_f32(NUM_EXPERTS)?;
    logits_view.fill_f32(tf.logits(layer, row));
    let mut probs_a = arena.alloc_f32(NUM_EXPERTS)?;
    let mut probs_b = arena.alloc_f32(NUM_EXPERTS)?;
    let mut idx_a = arena.alloc(TOP_K, ElementType::U32)?;
    let mut idx_b = arena.alloc(TOP_K, ElementType::U32)?;
    let mut asc_a = arena.alloc(TOP_K, ElementType::U32)?;
    let mut asc_b = arena.alloc(TOP_K, ElementType::U32)?;
    let mut w_a = arena.alloc_f32(TOP_K)?;
    let mut w_b = arena.alloc_f32(TOP_K)?;
    let mut wa_a = arena.alloc_f32(TOP_K)?;
    let mut wa_b = arena.alloc_f32(TOP_K)?;
    let run = |recorder: &mut Recorder<'_>,
               probs: &mut BufView,
               idx_desc: &mut BufView,
               idx_asc: &mut BufView,
               w_desc: &mut BufView,
               w_asc: &mut BufView|
     -> Result<()> {
        recorder.begin_step()?;
        router_softmax(recorder, &logits_view, probs, NUM_EXPERTS)?;
        router_topk(recorder, probs, idx_desc, idx_asc, NUM_EXPERTS, TOP_K)?;
        router_normalize(
            recorder,
            probs,
            idx_asc,
            idx_desc,
            w_asc,
            w_desc,
            NUM_EXPERTS,
            TOP_K,
        )?;
        recorder.commit_and_wait()?;
        Ok(())
    };
    run(
        recorder,
        &mut probs_a,
        &mut idx_a,
        &mut asc_a,
        &mut w_a,
        &mut wa_a,
    )?;
    run(
        recorder,
        &mut probs_b,
        &mut idx_b,
        &mut asc_b,
        &mut w_b,
        &mut wa_b,
    )?;

    // e uma 3-D de experts
    let case = GatherCase {
        label: "gate_proj camada 3, token R=8".to_string(),
        base: "language_model.model.layers.3.mlp.switch_mlp.gate_proj".to_string(),
        group_size: GROUP_SIZE,
        layer: 3,
        row: 1,
        tokens: 1,
        experts_per_token: TOP_K,
        total_pairs: TOP_K,
    };
    let mat = GatherMat::open(pack, &case.base, case.group_size)?;
    let indices = case.pairs(tf)?;
    let x = case.activation_columns(tf, mat.input);
    let mut x_view = arena.alloc_f32(x.len())?;
    x_view.fill_f32(&x);
    let mut idx_view = arena.alloc(indices.len(), ElementType::U32)?;
    fill_indices(&mut idx_view, &indices);
    let mut y_a = arena.alloc_f32(TOP_K * mat.out)?;
    let mut y_b = arena.alloc_f32(TOP_K * mat.out)?;
    for y in [&mut y_a, &mut y_b] {
        recorder.begin_step()?;
        gather_qmv(recorder, &mat, &x_view, &idx_view, y, TOP_K)?;
        recorder.commit_and_wait()?;
    }

    let mut differences = 0usize;
    let mut values = 0usize;
    for (a, b) in probs_a.as_f32().iter().zip(probs_b.as_f32()) {
        values += 1;
        differences += usize::from(a.to_bits() != b.to_bits());
    }
    for (a, b) in idx_a.as_u32().iter().zip(idx_b.as_u32()) {
        values += 1;
        differences += usize::from(a != b);
    }
    for (a, b) in w_a.as_f32().iter().zip(w_b.as_f32()) {
        values += 1;
        differences += usize::from(a.to_bits() != b.to_bits());
    }
    for (a, b) in y_a.as_f32().iter().zip(y_b.as_f32()) {
        values += 1;
        differences += usize::from(a.to_bits() != b.to_bits());
    }
    println!("determinismo: {values} valores, {differences} diferenças");
    Ok(differences == 0)
}

/// Bench: um passo MoE completo (40 camadas x gate+up+down, 8 experts reais de
/// um token) medido por timestamp de GPU, N = 3 processos e mediana no pai.
/// Métrica do ratchet: `V2a.gather_qmv_gbps`.
fn gather_bench(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    pack: &GpuPack,
) -> Result<GatherBench> {
    let row = 1usize;
    // As três projeções das 40 camadas, com os 8 experts reais daquela posição.
    let mut cases = Vec::new();
    for layer in 0..LAYERS {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            cases.push(GatherCase {
                label: format!("camada {layer:02} {proj}"),
                base: format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"),
                group_size: GROUP_SIZE,
                layer,
                row,
                tokens: 1,
                experts_per_token: TOP_K,
                total_pairs: TOP_K,
            });
        }
    }
    let mut mats: Vec<GatherMat> = Vec::with_capacity(cases.len());
    let mut activations: Vec<Vec<f32>> = Vec::with_capacity(cases.len());
    let mut index_sets: Vec<Vec<u32>> = Vec::with_capacity(cases.len());
    for case in &cases {
        let mat = GatherMat::open(pack, &case.base, case.group_size)?;
        activations.push(case.activation_columns(tf, mat.input));
        index_sets.push(case.pairs(tf)?);
        mats.push(mat);
    }
    let bytes_per_sample: u64 = mats
        .iter()
        .zip(&index_sets)
        .map(|(mat, indices)| mat.bytes_per_pairs(indices) as u64)
        .sum();

    // Uma view de ativação por K distinto (gate/up têm K = 2048, down K = 512)
    // — o `gather_qmv` exige que a view tenha exatamente `pares x K` elementos.
    let mut idx_view = arena.alloc(TOP_K, ElementType::U32)?;
    let mut output_views: Vec<BufView> = Vec::with_capacity(mats.len());
    let mut x_views: Vec<(usize, BufView)> = Vec::new();
    for mat in &mats {
        output_views.push(arena.alloc_f32(TOP_K * mat.out)?);
        if !x_views.iter().any(|(k, _)| *k == mat.input) {
            x_views.push((mat.input, arena.alloc_f32(TOP_K * mat.input)?));
        }
    }

    fn run_sample(
        recorder: &mut Recorder<'_>,
        mats: &[GatherMat],
        index_sets: &[Vec<u32>],
        activations: &[Vec<f32>],
        x_views: &mut [(usize, BufView)],
        idx_view: &mut BufView,
        output_views: &[BufView],
    ) -> Result<f64> {
        recorder.begin_step()?;
        for (index, (mat, indices)) in mats.iter().zip(index_sets).enumerate() {
            let x = &activations[index];
            let (_, x_view) = x_views
                .iter_mut()
                .find(|(k, _)| *k == mat.input)
                .expect("view de ativação para este K");
            x_view.as_f32_mut()[..x.len()].copy_from_slice(x);
            fill_indices(idx_view, indices);
            gather_qmv(recorder, mat, x_view, idx_view, &output_views[index], TOP_K)?;
        }
        recorder.commit_and_wait()?;
        recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")
    }

    for _ in 0..WARMUP {
        run_sample(
            recorder,
            &mats,
            &index_sets,
            &activations,
            &mut x_views,
            &mut idx_view,
            &output_views,
        )?;
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(run_sample(
            recorder,
            &mats,
            &index_sets,
            &activations,
            &mut x_views,
            &mut idx_view,
            &output_views,
        )?);
    }
    let seconds_p50 = median(&samples);
    let gbps_samples: Vec<f64> = samples
        .iter()
        .map(|seconds| bytes_per_sample as f64 / seconds / 1e9)
        .collect();
    let gbps_p50 = median(&gbps_samples);
    let gbps_min = gbps_samples.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "bench gather: {} dispatches/amostra ({} camadas x 3), {bytes_per_sample} B/amostra -> {gbps_p50:.1} GB/s p50 ({gbps_min:.1} mín., {:.1} µs/amostra)",
        cases.len(),
        LAYERS,
        seconds_p50 * 1e6
    );
    Ok(GatherBench {
        layers: LAYERS,
        dispatches_per_sample: cases.len(),
        pairs: TOP_K,
        bytes_per_sample,
        gbps_p50,
        gbps_min,
        us_per_sample_p50: seconds_p50 * 1e6,
    })
}

// ------------------------------------------------------------- processos

fn run_child() -> Result<()> {
    let repetition = std::env::var("LLMH_V2A_REPETITION")
        .context("repetição do filho ausente")?
        .parse::<usize>()
        .context("repetição do filho não é inteira")?;
    let output = PathBuf::from(
        std::env::var_os("LLMH_V2A_CHILD_ARTIFACT")
            .context("caminho do artefato do filho ausente")?,
    );
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let cpu_pack = Pack::open(&pack_dir)?;
    let tf = ensure_teacher_forced(&cpu_pack, &dumps)?;
    // A validação do teacher-forcing contra os dumps P2 roda em TODOS os
    // processos (é barata: 7 camadas x 23 posições) e não só no primeiro.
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
        let run_path = temporary.join(format!("llmh-v2a-{process_id}-{repetition}.json"));
        let _ = std::fs::remove_file(&run_path);
        let output = Command::new(&executable)
            .arg("v2a_router_gather_gate")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .env("LLMH_V2A_CHILD", "1")
            .env("LLMH_V2A_REPETITION", repetition.to_string())
            .env("LLMH_V2A_CHILD_ARTIFACT", &run_path)
            .env("LLMH_V2A_TF", tf_cache_path())
            .output()
            .with_context(|| format!("spawn V2a repetição {repetition}"))?;
        print!("{}", String::from_utf8_lossy(&output.stdout));
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "V2a repetição {repetition} falhou com {}",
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

    let gbps = median(
        &runs
            .iter()
            .map(|run| run.bench.gbps_p50)
            .collect::<Vec<_>>(),
    );
    let us = median(
        &runs
            .iter()
            .map(|run| run.bench.us_per_sample_p50)
            .collect::<Vec<_>>(),
    );
    let bytes = runs[0].bench.bytes_per_sample;
    let deterministic = runs
        .iter()
        .all(|run| run.determinism_bit_identical && run.single_command_buffer);

    println!(
        "=== V2a gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         gather_qmv: {gbps:.1} GB/s p50 ({us:.1} µs/amostra, {bytes} B/amostra)\n\
         determinismo: {}",
        if deterministic {
            "bit-idêntico nos 3 processos"
        } else {
            "FALHOU"
        }
    );
    for run in &runs {
        for case in &run.gather {
            println!(
                "  {:<52} {:<16} mismatch_frac={:.3e} ulp={} rel_l2={:.3e} pass={}",
                case.label,
                case.kernel,
                case.row.mismatch_frac,
                case.row.max_ulp_bf16,
                case.row.rel_l2,
                case.row.pass
            );
        }
    }
    ensure!(deterministic, "determinismo ou command buffer único falhou");

    // compare_V2a.json junta as 80 linhas do router (probs + pesos por camada)
    // e as do gather (todos T0), para o juiz e o ratchet.
    let mut compare_rows: Vec<ParityRow> = runs[0].router_cases.clone();
    for case in &runs[0].gather {
        compare_rows.push(case.row.clone());
    }
    let bench_rel = repo_relative(&artifact("bench_V2a.json"));
    harness::write_json(
        artifact("bench_V2a.json"),
        &serde_json::json!({
            "test": "v2a_router_gather",
            "pack": repo_relative(&pack_path()?),
            "pass": true,
            "protocol": {
                "processes": RUN_REPETITIONS,
                "samples_per_process": SAMPLES,
                "warmup_per_process": WARMUP,
                "median_of": ["gather.gbps_p50", "gather.us_per_sample_p50"],
            },
            "gather": {
                "layers": LAYERS,
                "dispatches_per_sample": runs[0].bench.dispatches_per_sample,
                "pairs_per_dispatch": runs[0].bench.pairs,
                "bytes_per_sample": bytes,
                "gbps_p50": gbps,
                "us_per_sample_p50": us,
            },
            "metrics": {
                "V2a.gather_qmv_gbps": gbps,
            },
            "runs": runs,
        }),
    )?;
    harness::write_compare_json(
        artifact("compare_V2a.json"),
        &CompareArtifact {
            test: "v2a_router_gather".to_string(),
            pass: harness::all_pass(&compare_rows),
            rows: compare_rows,
        },
    )?;
    harness::write_json(
        artifact("ratchet_pending/V2a.json"),
        &serde_json::json!({
            "metrics": [{
                "name": "V2a.gather_qmv_gbps",
                "file": bench_rel,
                "kind": "path",
                "path": ["metrics", "V2a.gather_qmv_gbps"],
                "direction": "max",
                "best": gbps,
                "eps": 0.0,
            }]
        }),
    )?;
    println!(
        "artefatos: {} {} {}",
        artifact("compare_V2a.json").display(),
        artifact("bench_V2a.json").display(),
        artifact("ratchet_pending/V2a.json").display()
    );
    println!("V2a gate: PASS (gather_qmv {gbps:.1} GB/s p50)");
    Ok(())
}

#[test]
#[ignore = "precisa do pack realinhado (V0a), GPU e dumps; roda sob lockf com --ignored"]
fn v2a_router_gather_gate() {
    if std::env::var_os("LLMH_V2A_CHILD").is_some() {
        if let Err(error) = run_child() {
            panic!("V2a gate FAIL: {error:#}");
        }
        return;
    }
    if let Err(error) = run_parent() {
        panic!("V2a gate FAIL: {error:#}");
    }
}

// ------------------------------------------------------------ teste sintético
/// LCG determinístico (mesmo do teste sintético da V1).
struct Lcg(u32);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    fn signed_unit(&mut self) -> f32 {
        (self.next_u32() as i32 as f32) / 2147483648.0
    }
}

struct SyntheticGatherSpec {
    base: &'static str,
    experts: usize,
    out: usize,
    k: usize,
    gs: usize,
    bits: u8,
}

const SYNTHETIC_GATHER_CASES: &[SyntheticGatherSpec] = &[
    // caminho rápido: N % 8 == 0 e K % block == 0
    SyntheticGatherSpec {
        base: "synth_g4fast",
        experts: 4,
        out: 64,
        k: 512,
        gs: 64,
        bits: 4,
    },
    SyntheticGatherSpec {
        base: "synth_g8fast",
        experts: 3,
        out: 8,
        k: 256,
        gs: 32,
        bits: 8,
    },
    // caminho lento: N < 8 (linhas protegidas) e K não múltiplo do bloco
    SyntheticGatherSpec {
        base: "synth_g4slow",
        experts: 4,
        out: 5,
        k: 2112,
        gs: 64,
        bits: 4,
    },
    SyntheticGatherSpec {
        base: "synth_g8slow",
        experts: 2,
        out: 1,
        k: 96,
        gs: 32,
        bits: 8,
    },
];

/// Escreve `dir/model.safetensors` com `base.{weight,scales,biases}` 3-D e
/// devolve a ativação determinística dos pares.
fn write_synthetic_gather_pack(
    dir: &Path,
    spec: &SyntheticGatherSpec,
    pairs: usize,
) -> Result<Vec<f32>> {
    let kpacked = spec.k * spec.bits as usize / 32;
    let groups = spec.k / spec.gs;
    let mut weight = vec![0u32; spec.experts * spec.out * kpacked];
    let mut scales = vec![0u16; spec.experts * spec.out * groups];
    let mut biases = vec![0u16; spec.experts * spec.out * groups];
    let mut rng = Lcg(0x1234_5678);
    for word in weight.iter_mut() {
        *word = rng.next_u32();
    }
    for index in 0..spec.experts * spec.out * groups {
        let scale = 0.004 + (rng.next_u32() >> 16) as f32 / 65536.0 / 20.0;
        let bias = -0.01 + (rng.next_u32() & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = gpu::harness::bf16_bits(scale);
        biases[index] = gpu::harness::bf16_bits(bias);
    }
    // ativações com magnitudes espalhadas (o discriminador do T0)
    let mut x = vec![0f32; pairs * spec.k];
    let mut rng = Lcg(0xdead_beef);
    for (index, value) in x.iter_mut().enumerate() {
        let exponent = -11 + (rng.next_u32() % 19) as i32;
        *value = rng.signed_unit() * 2f32.powi(exponent);
        if index % 97 == 0 {
            *value = rng.signed_unit() * 256.0;
        }
    }
    let weight_bytes: Vec<u8> = weight.iter().flat_map(|w| w.to_le_bytes()).collect();
    let scales_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let biases_bytes: Vec<u8> = biases.iter().flat_map(|b| b.to_le_bytes()).collect();
    let entries: Vec<(String, DType, Vec<usize>, Vec<u8>)> = vec![
        (
            format!("{}.weight", spec.base),
            DType::U32,
            vec![spec.experts, spec.out, kpacked],
            weight_bytes,
        ),
        (
            format!("{}.scales", spec.base),
            DType::BF16,
            vec![spec.experts, spec.out, groups],
            scales_bytes,
        ),
        (
            format!("{}.biases", spec.base),
            DType::BF16,
            vec![spec.experts, spec.out, groups],
            biases_bytes,
        ),
    ];
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (name, dtype, shape, bytes) in &entries {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, cursor + bytes.len()],
            }),
        );
        cursor += bytes.len();
    }
    // Header preenchido com espaços até `8 + len(header)` ser múltiplo de 256
    // (o pack real da V0a faz o mesmo): todo tensor fica em offset alinhado, que
    // é o que o kernel exige. O arquivo é preenchido até um múltiplo da página
    // de 16 KiB, condição do `NoCopyRegion` da V0b.
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while (8 + header_bytes.len()) % 256 != 0 {
        header_bytes.push(b' ');
    }
    std::fs::create_dir_all(dir)?;
    let mut payload: Vec<u8> = Vec::new();
    for (_, _, _, bytes) in &entries {
        payload.extend_from_slice(bytes);
    }
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    file_bytes.resize(file_bytes.len().next_multiple_of(16384), 0);
    std::fs::write(dir.join("model.safetensors"), &file_bytes)?;
    Ok(x)
}

/// Referência de um expert: `qk::gather` (tronco, grupo 64) ou `qk32` (MTP e
/// packs sintéticos com grupo != 64 — o `qk::QMat` fixa grupo 64 e por isso não
///serva para grupo 32).
fn oracle_expert_gather(
    cpu_pack: &Pack,
    base: &str,
    group_size: usize,
    expert: usize,
    batch: &[f32],
    total_pairs: usize,
    num_experts: usize,
) -> Vec<f32> {
    if group_size == 64 {
        let mat = qk::QMat::expert_from_pack(cpu_pack, base, expert)
            .expect("abrir expert g64 do oráculo");
        assert_eq!(batch.len(), batch.len() / mat.input() * mat.input());
        qk::gather(
            &mat,
            batch,
            batch.len() / mat.input(),
            total_pairs,
            num_experts,
        )
    } else {
        let mat = qk32::Mat::expert_from_pack(cpu_pack, base, expert, group_size)
            .expect("abrir expert do oráculo agrupado");
        assert_eq!(batch.len(), batch.len() / mat.input() * mat.input());
        mat.gather(batch, batch.len() / mat.input(), total_pairs, num_experts)
    }
}

/// `gather_qmv` sintético (rápido e lento, 4 e 8 bits) contra o oráculo CPU.
#[test]
fn synthetic_gather_qmv_matches_the_cpu_oracle() {
    for spec in SYNTHETIC_GATHER_CASES {
        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };
        let dir =
            std::env::temp_dir().join(format!("llmh-v2a-{}-{}", spec.base, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // pares: índices cobrindo experts repetidos e distintos, R = 6 (< 64) e
        // sempre dentro de  (o oráculo falha com índice fora).
        let indices: Vec<u32> = (0..6u32)
            .map(|pair| (pair * 5 + 1) % spec.experts as u32)
            .collect();
        let x = write_synthetic_gather_pack(&dir, spec, indices.len()).expect("pack sintético");
        let result = (|| -> Result<()> {
            let cpu_pack = Pack::open(&dir)?;
            let gpu_pack = GpuPack::open(&ctx, &dir)?;
            let mat = GatherMat::open(&gpu_pack, spec.base, spec.gs)?;
            ensure!(
                mat.is_fast() == (spec.base.ends_with("fast")),
                "{} deveria ser {} (é {})",
                spec.base,
                if spec.base.ends_with("fast") {
                    "fast"
                } else {
                    "lento"
                },
                mat.kernel_name()
            );
            // referência: um gather por expert distinto
            let mut by_expert: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for (pair, &expert) in indices.iter().enumerate() {
                by_expert.entry(expert).or_default().push(pair);
            }
            let mut expected = vec![0f32; indices.len() * mat.out];
            for (expert, pairs) in &by_expert {
                let batch: Vec<f32> = pairs
                    .iter()
                    .flat_map(|&pair| x[pair * spec.k..(pair + 1) * spec.k].to_vec())
                    .collect();
                let out = oracle_expert_gather(
                    &cpu_pack,
                    spec.base,
                    spec.gs,
                    *expert as usize,
                    &batch,
                    indices.len(),
                    spec.experts,
                );
                for (slot, &pair) in pairs.iter().enumerate() {
                    expected[pair * mat.out..(pair + 1) * mat.out]
                        .copy_from_slice(&out[slot * mat.out..(slot + 1) * mat.out]);
                }
            }
            // GPU
            let device = ctx.device.clone();
            let mut arena = Arena::new(&device);
            let pipelines = pipeline_cache(&ctx)?;
            let mut x_view = arena.alloc_f32(x.len())?;
            x_view.fill_f32(&x);
            let mut idx_view = arena.alloc(indices.len(), ElementType::U32)?;
            fill_indices(&mut idx_view, &indices);
            let y_view = arena.alloc_f32(indices.len() * mat.out)?;
            let mut recorder = Recorder::new(&ctx, &pipelines);
            recorder.begin_step()?;
            gather_qmv(
                &mut recorder,
                &mat,
                &x_view,
                &idx_view,
                &y_view,
                indices.len(),
            )?;
            recorder.commit_and_wait()?;
            let row = compare(
                Tier::T0,
                "V2a.gather_qmv_synthetic",
                spec.base,
                &expected,
                y_view.as_f32(),
            );
            println!(
                "synthetic {}: {} experts {}x{} {}bits g{} via {}, {} pares -> mismatch_frac={:.3e} ulp={} rel_l2={:.3e} pass={}",
                spec.base,
                spec.experts,
                spec.out,
                spec.k,
                spec.bits,
                spec.gs,
                mat.kernel_name(),
                indices.len(),
                row.mismatch_frac,
                row.max_ulp_bf16,
                row.rel_l2,
                row.pass
            );
            ensure!(row.pass, "{}: GPU != oráculo no T0 ({row:?})", spec.base);
            // índice fora da faixa não pode estourar o buffer: grava zero
            let mut bad_idx = arena.alloc(1, ElementType::U32)?;
            fill_indices(&mut bad_idx, &[spec.experts as u32 + 7]);
            let mut bad_x = arena.alloc_f32(spec.k)?;
            bad_x.fill_f32(&x[..spec.k]);
            let bad_y = arena.alloc_f32(mat.out)?;
            recorder.begin_step()?;
            gather_qmv(&mut recorder, &mat, &bad_x, &bad_idx, &bad_y, 1)?;
            recorder.commit_and_wait()?;
            ensure!(
                bad_y.as_f32().iter().all(|value| *value == 0.0),
                "{}: índice fora da faixa deveria gravar zero",
                spec.base
            );
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result.expect("caso sintético da V2a");
    }
}
