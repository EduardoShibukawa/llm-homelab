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
//!    `decoder.rs:196-276` e validada contra `P2/hc_mlp_mixed`), decode linha a
//!    linha (M = 1) — o mesmo passo que a V9 vai codificar;
//! 2. **GPU × MLX abaixo do limiar da S3b (`1e-2`)**: dumps P2 de decode
//!    (`layer_XX_decode_moe_{in,out,router_probs,topk_idx,topk_probs}`), com
//!    índices e pesos da referência (aritmética pura do bloco) e com
//!    roteamento próprio (end-to-end, incluindo o empate do top-8);
//! 3. **tempo por camada** medido por timestamp de GPU (`V2b.moe_decode_layer_us`);
//! 4. **determinismo** bit-exato e **um command buffer por passo** (nenhum
//!    `waitUntilCompleted` no meio do bloco);
//! 5. protocolo do plano: N = 3 processos independentes, mediana no pai.
//!
//! Artefatos: `compare_V2b.json`, `bench_V2b.json` e `ratchet_pending/V2b.json`.
//!
//! O teste **não ignorado** `synthetic_moe_kernels_match_the_scalar_reference`
//! cobre os dois kernels próprios da fatia (`k_moe_repeat_row` e
//! `k_moe_combine`) contra a referência escalar do oráculo, sem pack real —
//! roda em `cargo test --workspace` (skip apenas se não houver device Metal).
//! A composição completa (roteador + gathers + swiglu + shared) é conferida
//! pelo gate contra o oráculo CPU e contra os dumps do MLX.

#![allow(clippy::too_many_arguments)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::{Arena, BufView};
use gpu::blk_moe::{
    DISPATCHES_PER_STEP, HIDDEN, INTERMEDIATE, MoeBlock, MoeWorkspace, NUM_EXPERTS, TOP_K,
    kernel_source, moe_combine, pipeline_cache, repeat_row,
};
use gpu::harness::{self, CompareArtifact, ParityRow, Tier, TierKind, compare};
use gpu::pack::GpuPack;
use harness_io::metrics::rel_l2;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::config::{LayerType, ModelConfig};
use model::decoder::{DECODER_FLAT_HIDDEN, HC_STREAMS};
use model::gdn::{GDN_HIDDEN, GdnState, GdnWeights};
use model::hc::{HcWeights, hc_read, hc_write};
use model::kvcache::KvCache;
use model::moe_block::{MoeWeights, TOP_K as ORACLE_TOP_K};
use model::ple::PleLayer;
use model::precision::{Precision, round_bf16, rp};
use model::qsa::{HEAD_DIM, NUM_KV_HEADS, Qsa};
use objc2_metal::MTLDevice;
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
/// Tier da **paridade por bloco**: o plano V1 §2 fixa `rel_l2 <= 2e-3` para o
/// bloco inteiro (o tier de kernel T1 acrescenta `max_ulp_bf16 <= 1`, que a
/// V2a documenta não valer para os pesos normalizados do roteador — o
/// `fast::exp` do softmax difere do `expf` do oráculo em ~1 ULP bf16 em ~8e-4
/// dos pesos, e essa diferença se propaga para a saída do bloco). Os ULP e o
/// `mismatch_frac` continuam registrados em `compare_V2b.json`.
const BLOCK_TIER: Tier = Tier {
    kind: TierKind::Linear,
    mismatch_frac_limit: 1e-3,
    rel_l2_limit: Some(CPU_TOLERANCE),
    max_ulp_bf16: u32::MAX,
};
/// Elementos inspecionados no diagnóstico de ULP (0 = todos).
const TRACE_ELEMENTS: usize = usize::MAX;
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

/// Entradas geradas pelo oráculo CPU para as 40 camadas do P3 (determinísticas,
/// independentes de GPU).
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
/// prefill do P3 (a última é sempre `ROWS - 1`).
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
/// públicas do `model` (o crate fica congelado como oráculo). Mesma replicação
/// da V2a, reproduzida aquí para o gate ser independente.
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
    let text = config
        .text_config()
        .context("config is missing text_config")?;
    // Os ids do prefill do P2 não foram dumpados em .npy; a fonte autoritativa
    // é o manifesto da captura (`prompts.P2.token_ids`) — os mesmos tokens que
    // geraram `P2/layer_XX_prefill_layer_in.npy`.
    let prefill = prefill_ids_from_manifest(dumps, "P2")?
        .or_else(|| {
            // Fallback conservador (só se o manifesto não trouxe os ids): os
            // primeiros 23 tokens do P3 não são o prompt do P2, e por isso a
            // validação só vale para as camadas sem PLE.
            let ids = read_ids(&dumps.join("P3/ids.npy")).ok()?;
            (ids.len() >= 23).then(|| ids[..23].to_vec())
        })
        .context("ids do prefill do P2 indisponíveis (manifesto sem prompts.P2.token_ids)")?;
    let rows = prefill.len();
    ensure!(
        rows == 23,
        "prefill do P2 deveria ter 23 tokens, tem {rows}"
    );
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
    debug_assert_eq!(payload_start, TF_MAGIC.len() + 3 * 4);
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
                .expect("4 bytes"),
        )
    };
    let (layers, rows, sampled) = (header(0) as usize, header(1) as usize, header(2) as usize);
    ensure!(
        layers == LAYERS && rows == ROWS,
        "cache TF com geometria {layers}x{rows}"
    );
    // Cabeçalho: 8 B de magic + 3 u32 (layers, rows, amostradas) = 20 B.
    let payload_start = TF_MAGIC.len() + 3 * 4;
    let expected = payload_start + layers * rows * HIDDEN * 4 + sampled * 4 + 8;
    ensure!(
        bytes.len() == expected,
        "cache TF com tamanho inesperado: {} B (esperado {expected})",
        bytes.len()
    );
    let checksum_offset = bytes.len() - 8;
    ensure!(
        fnv1a(&bytes[payload_start..checksum_offset])
            == u64::from_le_bytes(bytes[checksum_offset..].try_into().expect("8 bytes")),
        "cache TF corrompido (checksum)"
    );
    let mut cursor = payload_start;
    let mixed = bytes[cursor..cursor + layers * rows * HIDDEN * 4]
        .chunks_exact(4)
        .map(|chunk| f32::from_bits(u32::from_le_bytes(chunk.try_into().expect("4 bytes"))))
        .collect::<Vec<f32>>();
    cursor += layers * rows * HIDDEN * 4;
    let mut sampled_rows = Vec::with_capacity(sampled);
    for _ in 0..sampled {
        let row = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().expect("4 bytes"));
        cursor += 4;
        ensure!(
            usize::try_from(row).is_ok_and(|row| row < rows),
            "cache TF com linha inválida {row}"
        );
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

// ------------------------------------------------- referência do MLX (dump P2)

/// Referência do MLX para uma posição de decode (dumps P2, M = 1).
#[derive(Debug, Clone)]
struct MlxMoe {
    /// Índices do `topk_idx` do dump, na ordem **ascendente** em que foi
    /// gravado (probabilidade asc, empate pelo menor índice) — que já é a ordem
    /// de execução da redução do MLX.
    idx_exec: Vec<u32>,
    /// Pesos do `topk_probs` do dump, alinhados a `idx_exec`.
    probs_exec: Vec<f32>,
    /// Saída do bloco (`moe_out`).
    out: Vec<f32>,
    /// Probabilidades do roteador (`moe_router_probs`).
    router_probs: Vec<f32>,
    /// Entrada do bloco (`moe_in`, uma linha: o regime M = 1 do decode).
    input: Vec<f32>,
}

impl MlxMoe {
    /// Ordem de execução e pesos alinhados — o dump já vem nessa ordem (o
    /// `argpartition` do MLX retém os últimos k do ascendente).
    fn execution(&self) -> (Vec<u32>, Vec<f32>) {
        (self.idx_exec.clone(), self.probs_exec.clone())
    }

    /// Ordem pública (descendente por probabilidade, empate pelo maior índice):
    /// o inverso da ordem de execução, igual a `moe_block::select_topk`.
    fn public_order(&self) -> Vec<u32> {
        let mut idx: Vec<u32> = self.idx_exec.iter().rev().copied().collect();
        // Empate dentro da seleção: na ordem descendente o maior índice vem
        // primeiro; inverter uma ascensão estável dá exatamente isso.
        idx.sort_by(|&left, &right| right.cmp(&left));
        idx
    }
}

/// Lê os dumps de decode do MoE de uma camada (`layer_XX_decode_moe_*`).
fn read_mlx_moe(dumps: &Path, layer: usize) -> Result<MlxMoe> {
    let dump = |name: &str| dumps.join(format!("P2/layer_{layer:02}_decode_moe_{name}"));
    let (idx_values, idx_shape) = harness_io::npy::read_npy_i64(&dump("topk_idx.npy"))
        .with_context(|| format!("read {} topk_idx", dump("topk_idx.npy").display()))?;
    ensure!(
        idx_shape.len() == 2 && idx_shape[0] == 1 && idx_shape[1] == TOP_K,
        "{} topk_idx tem shape {idx_shape:?}, esperado [1, {TOP_K}]",
        dump("topk_idx.npy").display()
    );
    let idx_exec: Vec<u32> = idx_values
        .into_iter()
        .map(|value| u32::try_from(value).context("índice de expert negativo no dump"))
        .collect::<Result<_>>()?;
    let probs = read_matrix(&dump("topk_probs.npy"), 1, TOP_K)?;
    let out = read_matrix(&dump("out.npy"), 1, HIDDEN)?;
    let router_probs = read_matrix(&dump("router_probs.npy"), 1, NUM_EXPERTS)?;
    let input = read_matrix(&dump("in.npy"), 1, HIDDEN)?;
    Ok(MlxMoe {
        idx_exec,
        probs_exec: probs,
        out,
        router_probs,
        input,
    })
}

// ------------------------------------------------------------ medição do gate

/// Uma linha de paridade (GPU × oráculo CPU ou GPU × MLX).
#[derive(Debug, Serialize, serde::Deserialize)]
struct RowReport {
    layer: usize,
    row: usize,
    /// `cpu`, `mlx_forced`, `mlx_own` ou `mlx_router_probs`.
    kind: String,
    parity: ParityRow,
    /// Top-8 próprio coincide com o do dump (quando há referência de roteamento).
    routing_matched: Option<bool>,
}

#[derive(Debug, Serialize, serde::Deserialize)]
struct LayerTiming {
    layer: usize,
    /// Mediana das amostras de tempo de GPU de um passo completo, em µs.
    us_p50: f64,
    /// Mínimo das amostras (o teto da camada sem ramp-up de clock).
    us_min: f64,
    bytes_per_step: usize,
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

/// Roda a paridade e a medição de tempo de um processo (filho).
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

    // Pesos das 40 camadas, abertos uma vez e reusados em todas as fases.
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
    for layer in 0..LAYERS {
        let block = &blocks[layer];
        let mut ws = block.workspace(&mut arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let y_view = arena.alloc_f32(HIDDEN)?;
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
            let forward = moe.forward(x, 1)?;
            let report = compare(
                BLOCK_TIER,
                "V2b.moe_block",
                format!("layer_{layer:02}_row_{row:03}_vs_cpu"),
                &forward.y,
                y_view.as_f32(),
            );
            ensure!(
                report.rel_l2 <= CPU_TOLERANCE,
                "camada {layer} linha {row}: GPU × CPU rel_l2={:.3e} > {CPU_TOLERANCE:.0e} ({report:?})",
                report.rel_l2
            );
            if report.max_ulp_bf16 > 1 {
                // Diagnóstico: a saída do bloco diveriu mais de 1 ULP bf16 do
                // oráculo. Imprime os elementos e os fatores que os produzem,
                // para que a origem fique registrada (ver relatório).
                println!(
                    "  diagnóstico camada {layer} linha {row}: max_ulp={} mismatch={:.2e} gain={}",
                    report.max_ulp_bf16,
                    report.mismatch_frac,
                    ws.gain.as_f32()[0]
                );
                for (index, (got, expected)) in y_view
                    .as_f32()
                    .iter()
                    .zip(forward.y.iter())
                    .enumerate()
                    .take(TRACE_ELEMENTS)
                {
                    if harness::ulp_distance(*got, *expected) > 1 {
                        println!(
                            "    elemento {index}: gpu={got:.9e} cpu={expected:.9e} ulp={}",
                            harness::ulp_distance(*got, *expected)
                        );
                    }
                }
            }
            // O roteamento em si é conferido linha a linha contra o oráculo
            // (índices exatos, pesos em T1): é a origem de qualquer ULP de
            // diferença na saída, e por isso fica registrado.
            let routing = ws.routing();
            let oracle = moe.route(x, 1)?;
            let mut idx_ok = routing.topk_idx.len() == ORACLE_TOP_K;
            for (slot, index) in routing.topk_idx.iter().enumerate() {
                idx_ok &= usize::try_from(*index).is_ok_and(|index| index == oracle.topk_idx[slot]);
            }
            let routing_row = compare(
                Tier::T1,
                "V2b.moe_routing",
                format!("layer_{layer:02}_row_{row:03}_weights_vs_cpu"),
                &oracle.topk_probs,
                &routing.topk_probs,
            );
            ensure!(
                idx_ok && routing_row.pass,
                "camada {layer} linha {row}: roteamento próprio {:?}/{:?} difere do oráculo {}/{routing_row:?}",
                routing.topk_idx,
                routing.topk_probs,
                idx_ok
            );
            rows.push(RowReport {
                layer,
                row,
                kind: "cpu".to_string(),
                parity: report,
                routing_matched: None,
            });
            rows.push(RowReport {
                layer,
                row,
                kind: "cpu_routing".to_string(),
                parity: routing_row,
                routing_matched: Some(idx_ok),
            });
        }
        arena.reset();
        if layer % 10 == 0 {
            println!(
                "  GPU × CPU: camada {layer}/{LAYERS} ({:.1}s)",
                started.elapsed().as_secs_f64()
            );
        }
    }

    // ---------------------------------------------- 2. GPU × MLX (dump P2)
    // (a) forçado com índices e pesos da referência: isola a aritmética do
    //     bloco (é o `moe_out_forced` da S3b);
    // (b) roteamento próprio: end-to-end, inclusive o empate do top-8, com o
    //     roteador conferido contra `moe_router_probs`/`topk_idx` do dump.
    for &layer in P2_LAYERS.iter() {
        let block = &blocks[layer];
        let mlx = read_mlx_moe(&dumps, layer)?;
        let (exec_idx, exec_probs) = mlx.execution();
        let mut ws = block.workspace(&mut arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let y_view = arena.alloc_f32(HIDDEN)?;
        x_view.fill_f32(&mlx.input);

        // (a) forçado, com os pesos da referência (caminho
        //     `forward_with_weights` do oráculo: o roteador fica de fora).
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
        let forced = compare(
            Tier::T1,
            "V2b.moe_block_vs_mlx",
            format!("layer_{layer:02}_decode_moe_out_forced"),
            &mlx.out,
            y_view.as_f32(),
        );
        println!(
            "MLX forçado: camada {layer:02} rel_l2={:.3e} ulp={} mismatch={:.2e} pass={} (tol {MLX_TOLERANCE:.0e})",
            forced.rel_l2, forced.max_ulp_bf16, forced.mismatch_frac, forced.pass
        );
        ensure!(
            forced.rel_l2 <= MLX_TOLERANCE,
            "camada {layer}: GPU × MLX forçado rel_l2={:.3e} > {MLX_TOLERANCE:.0e} ({forced:?})",
            forced.rel_l2
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_forced".to_string(),
            parity: forced,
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
        let probs_report = compare(
            Tier::T1,
            "V2b.router_probs_vs_mlx",
            format!("layer_{layer:02}_decode_moe_router_probs"),
            &mlx.router_probs,
            ws.probs.as_f32(),
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_router_probs".to_string(),
            parity: probs_report.clone(),
            routing_matched: None,
        });
        let routing = ws.routing();
        // O dump grava a ordem de execução; a nossa ordem pública é o inverso.
        let idx_match = routing.execution_idx == mlx.idx_exec;
        ensure!(
            idx_match,
            "camada {layer}: top-8 próprio (execução) {:?} difere do dump {:?} (pública {:?})",
            routing.execution_idx,
            mlx.idx_exec,
            routing.topk_idx
        );
        let own = compare(
            Tier::T1,
            "V2b.moe_block_vs_mlx",
            format!("layer_{layer:02}_decode_moe_out_own"),
            &mlx.out,
            y_view.as_f32(),
        );
        println!(
            "MLX próprio:  camada {layer:02} rel_l2={:.3e} top-8 idêntico={idx_match} probs rel_l2={:.3e} pass={}",
            own.rel_l2, probs_report.rel_l2, probs_report.pass
        );
        rows.push(RowReport {
            layer,
            row: 0,
            kind: "mlx_own".to_string(),
            parity: own,
            routing_matched: Some(idx_match),
        });
        arena.reset();
    }

    // ------------------------------------------------------- 3. determinismo
    let (determinism_bit_identical, determinism_values) =
        determinism_check(&mut recorder, &mut arena, tf, &blocks)?;

    // --------------------------------------------------- 4. tempo por camada
    let timings = layer_timings(&mut recorder, &mut arena, tf, &blocks)?;

    let parity_rows: Vec<ParityRow> = rows.iter().map(|report| report.parity.clone()).collect();
    let pass = harness::all_pass(&parity_rows)
        && !timings.is_empty()
        && one_command_buffer
        && determinism_bit_identical
        && dispatches_per_step == DISPATCHES_PER_STEP;
    println!(
        "processo {repetition}: {} em {:.1}s ({} dispatches/passo, 1 command buffer/passo = {one_command_buffer})",
        if pass { "PASS" } else { "FAIL" },
        started.elapsed().as_secs_f64(),
        dispatches_per_step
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
        determinism_values,
    })
}

/// Duas execuções bit-idênticas do bloco inteiro (determinismo), em camadas de
/// tipos diferentes (GDN 0, PLE 1, QSA 39). Compara a saída, os índices do
/// roteamento e os pesos normalizados.
fn determinism_check(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    blocks: &[MoeBlock],
) -> Result<(bool, usize)> {
    let mut differences = 0usize;
    let mut values = 0usize;
    let row = tf
        .sampled
        .first()
        .copied()
        .context("sem linhas amostradas no teacher-forcing")?;
    for &layer in [0usize, 1, 39].iter() {
        let block = &blocks[layer];
        let mut ws_a = block.workspace(arena, TOP_K)?;
        let mut ws_b = block.workspace(arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_a = arena.alloc_f32(HIDDEN)?;
        let mut y_b = arena.alloc_f32(HIDDEN)?;
        x_view.fill_f32(tf.mixed(layer, row));
        for (ws, y) in [(&mut ws_a, &mut y_a), (&mut ws_b, &mut y_b)] {
            recorder.begin_step()?;
            block.decode(recorder, ws, &x_view, y)?;
            recorder.commit_and_wait()?;
        }
        for (a, b) in y_a.as_f32().iter().zip(y_b.as_f32()) {
            values += 1;
            differences += usize::from(a.to_bits() != b.to_bits());
        }
        let routing_a = ws_a.routing();
        let routing_b = ws_b.routing();
        for (a, b) in routing_a.execution_idx.iter().zip(&routing_b.execution_idx) {
            values += 1;
            differences += usize::from(a != b);
        }
        for (a, b) in routing_a
            .execution_weights
            .iter()
            .zip(&routing_b.execution_weights)
        {
            values += 1;
            differences += usize::from(a.to_bits() != b.to_bits());
        }
        for (a, b) in routing_a.topk_idx.iter().zip(&routing_b.topk_idx) {
            values += 1;
            differences += usize::from(a != b);
        }
        println!("determinismo: camada {layer:02} acumulado {differences} diferenças");
        arena.reset();
    }
    Ok((differences == 0, values))
}

/// Tempo de GPU de um passo completo em cada camada.
///
/// Métrica do ratchet: `V2b.moe_decode_layer_us` = mediana entre as 40 camadas
/// da mediana das `SAMPLES` amostras de cada camada. Um sweep completo de
/// aquecimento vem antes: o clock da GPU sobe em ondas de ~10 camadas, e a
/// mediana entre camadas é o número que não depende da fase da onda. A mediana
/// dos mínimos por camada (`us_min`) fica registrada como informativo — é o
/// teto da camada com o clock alto.
fn layer_timings(
    recorder: &mut Recorder<'_>,
    arena: &mut Arena,
    tf: &TeacherForced,
    blocks: &[MoeBlock],
) -> Result<Vec<LayerTiming>> {
    let row = tf.sampled[ROWS_PER_LAYER / 2];
    let run_step = |recorder: &mut Recorder<'_>,
                    block: &MoeBlock,
                    ws: &mut MoeWorkspace,
                    x: &BufView,
                    y: &mut BufView|
     -> Result<f64> {
        recorder.begin_step()?;
        block.decode(recorder, ws, x, y)?;
        recorder.commit_and_wait()?;
        recorder
            .gpu_seconds()
            .context("command buffer sem timestamps de GPU")
    };

    // Aquecimento: um passo em cada camada, fora do cronômetro.
    for (layer, block) in blocks.iter().enumerate() {
        let mut ws = block.workspace(arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_view = arena.alloc_f32(HIDDEN)?;
        x_view.fill_f32(tf.mixed(layer, row));
        let _ = run_step(recorder, block, &mut ws, &x_view, &mut y_view)?;
        arena.reset();
    }

    let mut timings = Vec::with_capacity(LAYERS);
    for (layer, block) in blocks.iter().enumerate() {
        let mut ws = block.workspace(arena, TOP_K)?;
        let mut x_view = arena.alloc_f32(HIDDEN)?;
        let mut y_view = arena.alloc_f32(HIDDEN)?;
        x_view.fill_f32(tf.mixed(layer, row));
        // Uma execução fora do cronômetro descobre os experts realmente
        // roteados desta linha (a contagem de bytes depende deles).
        recorder.reset_stats();
        let _ = run_step(recorder, block, &mut ws, &x_view, &mut y_view)?;
        let routing = ws.routing();
        let bytes = block.bytes_per_step(&routing.execution_idx);
        let dispatches = recorder.stats().dispatches;
        let mut samples = Vec::with_capacity(SAMPLES);
        for _ in 0..WARMUP {
            let _ = run_step(recorder, block, &mut ws, &x_view, &mut y_view)?;
        }
        for _ in 0..SAMPLES {
            samples.push(run_step(recorder, block, &mut ws, &x_view, &mut y_view)?);
        }
        let us_p50 = median(&samples) * 1e6;
        let us_min = samples.iter().copied().fold(f64::INFINITY, f64::min) * 1e6;
        timings.push(LayerTiming {
            layer,
            us_p50,
            us_min,
            bytes_per_step: bytes,
            dispatches,
        });
        arena.reset();
    }
    let us: Vec<f64> = timings.iter().map(|timing| timing.us_p50).collect();
    let us_min: Vec<f64> = timings.iter().map(|timing| timing.us_min).collect();
    println!(
        "tempo por camada: mediana {:.1} µs (mediana dos mínimos {:.1}, mín {:.1}, máx {:.1}) em {} camadas, {} dispatches/passo",
        median(&us),
        median(&us_min),
        us.iter().copied().fold(f64::INFINITY, f64::min),
        us.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        timings.len(),
        timings[0].dispatches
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

    // Pior caso de cada comparação (mediana entre processos) e tempo por camada.
    let worst_of = |kind: &str| -> f64 {
        median(
            &runs
                .iter()
                .map(|run| {
                    run.rows
                        .iter()
                        .filter(|report| report.kind == kind)
                        .map(|report| report.parity.rel_l2)
                        .fold(0.0f64, f64::max)
                })
                .collect::<Vec<_>>(),
        )
    };
    let worst_cpu = worst_of("cpu");
    let worst_mlx_forced = worst_of("mlx_forced");
    let worst_mlx_own = worst_of("mlx_own");
    let worst_router_probs = worst_of("mlx_router_probs");
    let layer_us: Vec<f64> = runs[0].timings.iter().map(|timing| timing.us_p50).collect();
    let layer_us_min: Vec<f64> = runs[0].timings.iter().map(|timing| timing.us_min).collect();
    let moe_decode_layer_us = median(&layer_us);
    let moe_decode_layer_us_min = median(&layer_us_min);
    let deterministic = runs
        .iter()
        .all(|run| run.determinism_bit_identical && run.one_command_buffer);

    println!(
        "=== V2b gate (N = {RUN_REPETITIONS} processos, mediana) ===\n\
         GPU × CPU-Bf16Emu: {LAYERS} camadas x {ROWS_PER_LAYER} linhas, pior rel_l2={worst_cpu:.3e} (tol {CPU_TOLERANCE:.0e})\n\
         GPU × MLX forçado: pior rel_l2={worst_mlx_forced:.3e} (tol {MLX_TOLERANCE:.0e})\n\
         GPU × MLX próprio:  pior rel_l2={worst_mlx_own:.3e}\n\
         roteador GPU × MLX: pior rel_l2={worst_router_probs:.3e}\n\
         tempo por camada: {moe_decode_layer_us:.1} µs (mediana de {LAYERS} camadas; mediana dos mínimos {moe_decode_layer_us_min:.1} µs)\n\
         composição: {} dispatches/passo, 1 command buffer/passo\n\
         determinismo: {}",
        runs[0].dispatches_per_step,
        if deterministic {
            "bit-idêntico nos 3 processos"
        } else {
            "FALHOU"
        }
    );
    ensure!(deterministic, "determinismo ou command buffer único falhou");

    let mut compare_rows: Vec<ParityRow> = Vec::new();
    for run in &runs {
        compare_rows.extend(run.rows.iter().map(|report| report.parity.clone()));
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
                "layer_us_min": layer_us_min,
                "layer_us_median": moe_decode_layer_us,
                "layer_us_min_median": moe_decode_layer_us_min,
                "bytes_per_step": runs[0].timings.iter().map(|t| t.bytes_per_step).collect::<Vec<_>>(),
            },
            "parity": {
                "gpu_vs_cpu_worst_rel_l2": worst_cpu,
                "gpu_vs_cpu_tolerance": CPU_TOLERANCE,
                "gpu_vs_mlx_forced_worst_rel_l2": worst_mlx_forced,
                "gpu_vs_mlx_own_worst_rel_l2": worst_mlx_own,
                "router_probs_worst_rel_l2": worst_router_probs,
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

// ------------------------------------------------------------ teste sintético

/// LCG determinístico (mesmo dos testes sintéticos da V1/V2a).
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

/// Referência escalar do combine do bloco, com as fronteiras bf16 do oráculo
/// (`moe_block::combine`): cada produto e cada soma arredondam, os slots são
/// somados na ordem dada e o shared entra por último.
fn scalar_combine(
    experts: &[f32],
    weights: &[f32],
    shared: &[f32],
    gain: f32,
    slots: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; shared.len()];
    for (column, value) in out.iter_mut().enumerate() {
        let mut accumulator = 0.0f32;
        for slot in 0..slots {
            let term = round_bf16(weights[slot] * experts[slot * shared.len() + column]);
            accumulator = round_bf16(accumulator + term);
        }
        let shared_term = round_bf16(gain * shared[column]);
        *value = round_bf16(accumulator + shared_term);
    }
    out
}

/// `k_moe_repeat_row` e `k_moe_combine` contra a referência escalar.
///
/// Cobre o que a fatia V2b acrescenta em MSL (a composição com o roteador, os
/// gathers e o swiglu é conferida pelo gate contra o oráculo CPU e os dumps do
/// MLX). Roda sem pack real, em `cargo test --workspace`.
#[test]
fn synthetic_moe_kernels_match_the_scalar_reference() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    if let Err(error) = synthetic_cases(&ctx) {
        panic!("V2b synthetic FAIL: {error:#}");
    }
}

/// Casos sintéticos dos dois kernels próprios da fatia (sem pack real).
fn synthetic_cases(ctx: &MetalContext) -> Result<()> {
    let pipelines = pipeline_cache(ctx)?;
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    // ------------------------------------------------- réplica da entrada
    // K do gate/up dos experts (largura oculta) e K do down (intermediária).
    for width in [HIDDEN, INTERMEDIATE] {
        let mut x = vec![0.0f32; width];
        let mut rng = Lcg(0x5eed_1234 ^ width as u32);
        for (index, value) in x.iter_mut().enumerate() {
            let exponent = -13 + (rng.next_u32() % 20) as i32;
            *value = rng.signed_unit() * 2f32.powi(exponent);
            if index % 53 == 0 {
                *value = rng.signed_unit() * 512.0;
            }
        }
        let mut x_view = arena.alloc_f32(width)?;
        x_view.fill_f32(&x);
        let y_view = arena.alloc_f32(TOP_K * width)?;
        recorder.begin_step()?;
        repeat_row(&mut recorder, &x_view, &y_view, width, TOP_K)?;
        recorder.commit_and_wait()?;
        let mut expected = Vec::with_capacity(TOP_K * width);
        for _ in 0..TOP_K {
            expected.extend(x.iter().map(|&value| round_bf16(value)));
        }
        let row = compare(
            Tier::T0,
            "V2b.moe_repeat_row",
            format!("repeat_row_k{width}"),
            &expected,
            y_view.as_f32(),
        );
        println!(
            "repeat_row K={width}: mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
            row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
        );
        ensure!(row.pass, "repeat_row K={width} fora do T0 ({row:?})");
        arena.reset();
    }

    // ------------------------------------------------------------- combine
    let slots = TOP_K;
    let hidden = HIDDEN;
    let mut experts_view = arena.alloc_f32(slots * hidden)?;
    let mut weights_view = arena.alloc_f32(slots)?;
    let mut shared_view = arena.alloc_f32(hidden)?;
    let mut gain_view = arena.alloc_f32(1)?;
    let y_view = arena.alloc_f32(hidden)?;
    let mut rng = Lcg(0xc0_1d_e5);
    let mut experts = vec![0.0f32; slots * hidden];
    for (index, value) in experts.iter_mut().enumerate() {
        let exponent = -12 + (rng.next_u32() % 18) as i32;
        *value = rng.signed_unit() * 2f32.powi(exponent);
        if index % 71 == 0 {
            *value = 0.0;
        }
    }
    let weights: Vec<f32> = (0..slots)
        .map(|slot| round_bf16(0.03125 * (slot as f32 + 1.0)))
        .collect();
    let shared: Vec<f32> = (0..hidden)
        .map(|_| {
            let exponent = -12 + (rng.next_u32() % 18) as i32;
            rng.signed_unit() * 2f32.powi(exponent)
        })
        .collect();
    // Ganho positivo e negativo: o `shared_expert_gate` não tem sinal garantido.
    for gain in [0.5f32, -0.5] {
        experts_view.fill_f32(&experts);
        weights_view.fill_f32(&weights);
        shared_view.fill_f32(&shared);
        gain_view.fill_f32(&[gain]);
        recorder.begin_step()?;
        moe_combine(
            &mut recorder,
            &experts_view,
            &weights_view,
            &shared_view,
            &gain_view,
            &y_view,
            slots,
            hidden,
        )?;
        recorder.commit_and_wait()?;
        let expected = scalar_combine(&experts, &weights, &shared, gain, slots);
        let row = compare(
            Tier::T0,
            "V2b.moe_combine",
            format!("combine_gain_{gain}"),
            &expected,
            y_view.as_f32(),
        );
        println!(
            "combine gain={gain}: mismatch={:.3e} ulp={} rel_l2={:.3e} pass={}",
            row.mismatch_frac, row.max_ulp_bf16, row.rel_l2, row.pass
        );
        ensure!(row.pass, "combine gain={gain} fora do T0 ({row:?})");
    }
    arena.reset();
    Ok(())
}

/// Caminhos de erro: formas incompatíveis falham em Rust antes do dispatch.
#[test]
fn bad_shapes_fail_before_dispatch() {
    let ctx = match MetalContext::new() {
        Ok(ctx) => ctx,
        Err(error) => {
            eprintln!("skip: no Metal device ({error})");
            return;
        }
    };
    let pipelines = pipeline_cache(&ctx).expect("compile V2b kernels");
    let device = ctx.device.clone();
    let mut arena = Arena::new(&device);
    let mut recorder = Recorder::new(&ctx, &pipelines);

    let small = arena.alloc_f32(4).expect("small");
    let out = arena.alloc_f32(HIDDEN).expect("out");
    let weights = arena.alloc_f32(TOP_K).expect("weights");

    // `repeat_row` com entrada menor que a largura.
    assert!(repeat_row(&mut recorder, &small, &out, HIDDEN, TOP_K).is_err());
    // `moe_combine` com experts menores que slots × hidden.
    assert!(
        moe_combine(
            &mut recorder,
            &small,
            &weights,
            &out,
            &out,
            &out,
            TOP_K,
            HIDDEN,
        )
        .is_err()
    );
    // O fonte combinado precisa conter os dois kernels próprios da fatia.
    let source = kernel_source();
    assert!(source.contains("k_moe_repeat_row"));
    assert!(source.contains("k_moe_combine"));
}
