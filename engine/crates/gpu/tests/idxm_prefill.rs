//! IDXm — gates do prefill em lote com o indexer QSA ligado.
//!
//! Antes da IDXm o lote com indexer desviava para `BlkQsa::forward_rows`
//! (projeções do MLX, sem gate próprio). Agora ele passa por
//! `prefill::qsa_layer_sparse` (projeções `qmm` da V12 + indexer + atenção
//! esparsa). Estes testes são o gate que faltava:
//!
//! 1. `idxm_indexer_layer_parity`: as 10 camadas QSA teacher-forced (dumps P3,
//!    156 tokens) pelo caminho esparso contra o oráculo CPU (roteamento MoE
//!    teacher-forced) e o MLX, com os limiares da V12 (E7.1/E7.2). Com 156
//!    tokens todos os blocos são escolhidos, então esparso == denso.
//! 2. `idxm_indexer_long_layer`: uma camada QSA com contexto de 4.096 tokens
//!    (seleção ativa): lote (chunks de 1.024) contra M=1 da mesma camada,
//!    seleção do último chunk contra o oráculo CPU (`select_blocks`), cursor e
//!    cache do indexer, determinismo.
//! 3. `idxm_indexer_engine_gate`: motor inteiro, P3 (156) e um prompt de 8K —
//!    determinismo bit a bit, top-1 contra o M=1 (e o MLX no P3), cursor do
//!    indexer igual ao do M=1, distâncias de estado.
//! 4. `idxm_e1b_post_prefill`: saída greedy depois do prefill em lote contra
//!    o prefill M=1 (regra E1(b) da Emenda E9), depth 0 e depth 2.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxm_prefill \
//!     -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(target_os = "macos")]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use backend::{MetalContext, Recorder};
use gpu::arena::Arena;
use gpu::blk_qsa::{BlkQsa, QsaWorkspace};
use gpu::harness::metrics;
use gpu::metal_engine::{MetalEngine, pipeline_cache};
use gpu::pack::GpuPack;
use gpu::prefill::{
    PrefillWorkspace, QsaWeights, qsa_layer_sparse, teacher_forced_layer_e7_sparse,
};
use gpu::spec::{SamplerTokenPolicy, SpecLmEngine, SpecMetalEngine};
use harness_io::metrics::bf16_ulp;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::decoder::{DECODER_FLAT_HIDDEN, DecoderLayer};
use model::engine_api::LmEngine;
use model::precision::Precision;
use model::qsa_indexer::{IndexerConfig, select_blocks};

const THINK_OPEN_ID: u32 = 248_068;
const THINK_CLOSE_ID: u32 = 248_069;
const IM_START_ID: u32 = 248_045;
const IM_END_ID: u32 = 248_046;
const VOCAB: usize = 248_320;
/// Limiares da V12 (Emendas E7.1/E7.2, `v12_prefill.rs`).
const LAYER_CPU_LIMIT: f64 = 2e-3;
const LAYER_MLX_LIMIT: f64 = 1e-2;

fn set_indexer_env() {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: testes rodam com --test-threads=1; ninguém lê o ambiente em paralelo.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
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
    let (values, _) = read_npy_i64(path)?;
    values
        .into_iter()
        .map(|value| u32::try_from(value).context("token id fora de u32"))
        .collect()
}

fn top1(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0
}

fn top2(logits: &[f32]) -> (usize, f32, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > v1 {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if v > v2 {
            v2 = v;
        }
    }
    (i1, v1, v2)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Result<u8> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => anyhow::bail!("invalid base64 byte {b}"),
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    ensure!(bytes.len() % 4 == 0, "base64 length must be multiple of 4");
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

fn load_tiktoken_ranks(path: &Path) -> Result<HashMap<Vec<u8>, u32>> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut ranks = HashMap::with_capacity(250_000);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let b64 = parts.next().context("missing token in tiktoken.model")?;
        let rank: u32 = parts
            .next()
            .context("missing rank in tiktoken.model")?
            .parse()?;
        ranks.insert(decode_base64(b64)?, rank);
    }
    Ok(ranks)
}

fn split_ascii_pieces(text: &str) -> Vec<&[u8]> {
    let b = text.as_bytes();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    let is_letter = |c: u8| c.is_ascii_alphabetic();
    let is_digit = |c: u8| c.is_ascii_digit();
    let is_nl = |c: u8| c == b'\r' || c == b'\n';
    while i < b.len() {
        if b[i] == b'\'' && i + 1 < b.len() {
            let rem = &b[i + 1..];
            let m = if rem.len() >= 2
                && (rem[..2].eq_ignore_ascii_case(b"re")
                    || rem[..2].eq_ignore_ascii_case(b"ve")
                    || rem[..2].eq_ignore_ascii_case(b"ll"))
            {
                Some(3)
            } else if matches!(rem[0].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
                Some(2)
            } else {
                None
            };
            if let Some(len) = m {
                pieces.push(&b[i..i + len]);
                i += len;
                continue;
            }
        }
        if is_letter(b[i]) {
            let start = i;
            while i < b.len() && is_letter(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if !is_nl(b[i]) && !is_digit(b[i]) && i + 1 < b.len() && is_letter(b[i + 1]) {
            let start = i;
            i += 1;
            while i < b.len() && is_letter(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if is_digit(b[i]) {
            pieces.push(&b[i..i + 1]);
            i += 1;
            continue;
        }
        if b[i] == b' '
            && i + 1 < b.len()
            && !b[i + 1].is_ascii_whitespace()
            && !is_letter(b[i + 1])
            && !is_digit(b[i + 1])
        {
            let start = i;
            i += 1;
            while i < b.len() && !b[i].is_ascii_whitespace() && !is_letter(b[i]) && !is_digit(b[i])
            {
                i += 1;
            }
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if !b[i].is_ascii_whitespace() {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && !is_letter(b[i]) && !is_digit(b[i])
            {
                i += 1;
            }
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_whitespace() && !is_nl(b[i]) {
            i += 1;
        }
        if i < b.len() && is_nl(b[i]) {
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }
        if i < b.len() && i - start > 1 {
            i -= 1;
        }
        pieces.push(&b[start..i]);
    }
    pieces
}

fn bpe_encode_piece(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    if let Some(&rank) = ranks.get(piece) {
        return Ok(vec![rank]);
    }
    let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
    while parts.len() > 1 {
        let mut best_rank = u32::MAX;
        let mut best_idx = usize::MAX;
        for i in 0..parts.len() - 1 {
            let merged = &piece[parts[i].0..parts[i + 1].1];
            if let Some(&r) = ranks.get(merged)
                && r < best_rank
            {
                best_rank = r;
                best_idx = i;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        parts[best_idx].1 = parts[best_idx + 1].1;
        parts.remove(best_idx + 1);
    }
    parts
        .into_iter()
        .map(|(s, e)| {
            ranks
                .get(&piece[s..e])
                .copied()
                .with_context(|| format!("missing BPE token for {:?}", &piece[s..e]))
        })
        .collect()
}

fn encode_text(text: &str, ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for piece in split_ascii_pieces(text) {
        ids.extend(bpe_encode_piece(piece, ranks)?);
    }
    Ok(ids)
}

/// Encode a single user prompt with Qwen4's exact chat template matching
/// `bench/decode_bench.py` (`effort` in `{"off", "low", "high"}`).
fn encode_qwen4_chat_prompt(
    user_text: &str,
    effort: &str,
    ranks: &HashMap<Vec<u8>, u32>,
) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    ids.push(IM_START_ID);
    ids.extend(encode_text("system\n", ranks)?);
    ids.extend(encode_text(
        &format!("Reasoning effort is set to {effort}."),
        ranks,
    )?);
    ids.push(IM_END_ID);
    ids.extend(encode_text("\n", ranks)?);

    ids.push(IM_START_ID);
    ids.extend(encode_text("user\n", ranks)?);
    ids.extend(encode_text(user_text, ranks)?);
    ids.push(IM_END_ID);
    ids.extend(encode_text("\n", ranks)?);

    ids.push(IM_START_ID);
    ids.extend(encode_text("assistant\n", ranks)?);
    ids.push(THINK_OPEN_ID);
    if effort == "off" {
        ids.push(THINK_CLOSE_ID);
    }
    Ok(ids)
}

// ---------------------------------------------------------------- 1. camadas

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn idxm_indexer_layer_parity() -> Result<()> {
    let pack_dir = pack_path()?;
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let rows_count = ids.len();
    let cpu_pack = Pack::open(&pack_dir)?;
    let ctx = MetalContext::new()?;
    let gpu_pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let qsa_layers: Vec<usize> = (0..40)
        .filter(|layer| {
            gpu_pack
                .tensor(&format!(
                    "language_model.model.layers.{layer}.self_attn.q_proj.weight"
                ))
                .is_some()
        })
        .collect();
    ensure!(
        qsa_layers.len() == 10,
        "esperado 10 camadas QSA, achei {}",
        qsa_layers.len()
    );

    let mut rows = Vec::new();
    for &layer in &qsa_layers {
        let (input, shape) =
            read_npy_f32(&dumps.join(format!("P3/layer_{layer:02}_prefill_layer_in.npy")))?;
        let (expected_mlx, _) =
            read_npy_f32(&dumps.join(format!("P3/layer_{layer:02}_prefill_layer_out.npy")))?;
        ensure!(
            shape == [rows_count, DECODER_FLAT_HIDDEN],
            "P3 input {layer}"
        );
        let has_mlx_topk_idx = dumps
            .join(format!("P3/layer_{layer:02}_prefill_moe_topk_idx.npy"))
            .exists();
        let gpu = teacher_forced_layer_e7_sparse(
            &ctx, &pipelines, &cpu_pack, &gpu_pack, layer, &input, &ids, None,
        )?;
        let gpu_idx: Vec<usize> = gpu.gpu_idx_asc.iter().map(|&i| i as usize).collect();
        let mut oracle = DecoderLayer::load(&cpu_pack, layer, Precision::Bf16Emu)?;
        let mut state = oracle.initial_state()?;
        let expected_cpu = oracle.forward_with_moe_indices(&input, &ids, &mut state, &gpu_idx)?;
        let mut oracle_own = DecoderLayer::load(&cpu_pack, layer, Precision::Bf16Emu)?;
        let mut state_own = oracle_own.initial_state()?;
        let expected_own = oracle_own.forward(&input, &ids, &mut state_own)?;
        // Determinismo: segunda execução da camada, bit a bit.
        let again = teacher_forced_layer_e7_sparse(
            &ctx, &pipelines, &cpu_pack, &gpu_pack, layer, &input, &ids, None,
        )?;
        let deterministic = bits_equal(&gpu.output_own, &again.output_own);

        let cpu_m = metrics(&expected_cpu, &gpu.output_own);
        let mlx_m = metrics(&expected_mlx, &gpu.output_own);
        let cpu_vs_mlx = metrics(&expected_mlx, &expected_own);
        let mlx_limit = if has_mlx_topk_idx {
            LAYER_MLX_LIMIT
        } else {
            LAYER_MLX_LIMIT.max(1.01 * cpu_vs_mlx.rel_l2)
        };
        let pass = cpu_m.rel_l2 <= LAYER_CPU_LIMIT && mlx_m.rel_l2 <= mlx_limit && deterministic;
        let row = serde_json::json!({
            "layer": layer,
            "cpu_rel_l2": cpu_m.rel_l2,
            "mlx_rel_l2": mlx_m.rel_l2,
            "mlx_limit": mlx_limit,
            "cpu_vs_mlx_rel_l2": cpu_vs_mlx.rel_l2,
            "deterministic": deterministic,
            "pass": pass,
        });
        println!("IDXm layer {row}");
        rows.push(row);
    }
    let pass = rows.iter().all(|r| r["pass"].as_bool() == Some(true));
    gpu::harness::write_json(
        artifacts_dir().join("compare_IDXm_indexer_layers.json"),
        &serde_json::json!({
            "test": "IDXm.indexer_layer_parity",
            "limits": {"cpu_rel_l2": LAYER_CPU_LIMIT, "mlx_rel_l2": LAYER_MLX_LIMIT},
            "pass": pass,
            "layers": rows,
        }),
    )?;
    ensure!(pass, "camada QSA esparsa fora da paridade V12 (E7.1/E7.2)");
    Ok(())
}

// --------------------------------------------------- 2. camada, contexto longo

/// Entrada sintética determinística `[rows, 2048]` com RMS ~0,5 e estrutura
/// por token (para que as chaves do indexer variem com o conteúdo).
fn synthetic_rows(start: usize, rows: usize) -> Vec<f32> {
    let hidden = model::qsa::HIDDEN_SIZE;
    let mut out = Vec::with_capacity(rows * hidden);
    for t in start..start + rows {
        let mut state = 0x2545_f491u32 ^ (t as u32).wrapping_mul(0x9e37_79b9);
        let topic = (t / 97) % 13;
        for i in 0..hidden {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state as f32 / u32::MAX as f32) - 0.5;
            let shared = (((i * 7 + topic * 131) % 251) as f32 / 251.0) - 0.5;
            out.push(0.6 * noise + 0.8 * shared);
        }
    }
    out
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxm_indexer_long_layer() -> Result<()> {
    const LAYER: usize = 3;
    const CAP: usize = 4096;
    const CHUNK: usize = 1024;
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = pipeline_cache(&ctx)?;
    let cfg = IndexerConfig::default();
    let top_k = cfg.block_topk();
    let hidden = model::qsa::HIDDEN_SIZE;
    let weights = QsaWeights::open(&pack, LAYER)?;
    let x_all = synthetic_rows(0, CAP);

    // Saída da atenção esparsa do último chunk, re-despachada sobre os buffers
    // finais (q pós-RoPE, cache KV e listas do indexer).
    struct LastChunk {
        attended: Vec<f32>,
        q_post: Vec<f32>,
    }
    let run_batched = || -> Result<(Vec<f32>, BlkQsa, Vec<u32>, Vec<u32>, Vec<f32>, LastChunk)> {
        let mut arena = Arena::new(&ctx.device);
        let mut block = BlkQsa::open(&ctx, &pack, LAYER, CAP)?;
        block.attach_indexer_with_capacity(&pack, &mut arena, CAP, top_k, 4)?;
        let ws =
            PrefillWorkspace::with_indexer(&mut arena, CHUNK, CAP / cfg.compress_ratio, top_k)?;
        let x = arena.alloc_f32(CHUNK * hidden)?;
        let out = arena.alloc_f32(CHUNK * hidden)?;
        let mut outputs = Vec::with_capacity(CAP * hidden);
        let mut last_ids = Vec::new();
        let mut last_valid = Vec::new();
        let mut last_q = Vec::new();
        for c in 0..CAP / CHUNK {
            x.clone()
                .fill_f32(&x_all[c * CHUNK * hidden..(c + 1) * CHUNK * hidden]);
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step()?;
            qsa_layer_sparse(
                &mut rec,
                &weights,
                &mut block,
                &x,
                &out,
                &ws.qsa_workspace,
                ws.indexer.as_ref().context("scratch do indexer")?,
                &ws.qmm_partials,
                CHUNK,
            )?;
            rec.commit_and_wait()?;
            outputs.extend_from_slice(out.as_f32());
            let iws = ws.indexer.as_ref().context("scratch")?;
            last_ids = iws.ids().as_u32()[..CHUNK * top_k].to_vec();
            last_valid = iws.valid().as_u32()[..CHUNK * top_k].to_vec();
            last_q = iws.queries().as_f32()[..CHUNK * cfg.n_heads * cfg.head_dim].to_vec();
        }
        let heads = gpu::k_attn::QSA_HEADS;
        let dim = gpu::k_attn::QSA_HEAD_DIM;
        let q_post = gpu::k_attn::sub_f32(&ws.qsa_workspace.q_post, CHUNK * heads * dim)?;
        let attended = arena.alloc_f32(CHUNK * heads * dim)?;
        let iws = ws.indexer.as_ref().context("scratch")?;
        let keys = block.cache().keys().clone();
        let values = block.cache().values().clone();
        let args = gpu::k_attn::SparseArgs {
            q: &q_post,
            keys: &keys,
            values: &values,
            out: &attended,
            block_ids: iws.ids(),
            block_valid: iws.valid(),
            heads,
            kv_heads: gpu::k_attn::QSA_KV_HEADS,
            kv_len: block.cache().len(),
            rows: CHUNK,
            top_k,
            ratio: cfg.compress_ratio,
        };
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        gpu::k_attn::sdpa_sparse_gqa_shared(&mut rec, &args)?;
        rec.commit_and_wait()?;
        let last = LastChunk {
            attended: attended.as_f32().to_vec(),
            q_post: q_post.as_f32().to_vec(),
        };
        Ok((outputs, block, last_ids, last_valid, last_q, last))
    };

    let started = Instant::now();
    let (batched, batched_block, ids, valid, q_last, last_chunk) = run_batched()?;
    let batched_s = started.elapsed().as_secs_f64();
    let (again, again_block, _, _, _, _) = run_batched()?;
    let deterministic = bits_equal(&batched, &again)
        && batched_block
            .indexer_cache()
            .map(|c| c.pooled().as_f32().to_vec())
            == again_block
                .indexer_cache()
                .map(|c| c.pooled().as_f32().to_vec());

    // M=1 da mesma camada (o caminho do decode).
    let mut arena = Arena::new(&ctx.device);
    let mut m1 = BlkQsa::open(&ctx, &pack, LAYER, CAP)?;
    m1.attach_indexer_with_capacity(&pack, &mut arena, CAP, top_k, 4)?;
    let qws = QsaWorkspace::new(&mut arena, 1)?;
    let x1 = arena.alloc_f32(hidden)?;
    let o1 = arena.alloc_f32(hidden)?;
    let mut m1_out = Vec::with_capacity(CAP * hidden);
    let started = Instant::now();
    for t in 0..CAP {
        x1.clone().fill_f32(&x_all[t * hidden..(t + 1) * hidden]);
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        m1.forward(&mut rec, &x1, &o1, &qws, 1)?;
        rec.commit_and_wait()?;
        m1_out.extend_from_slice(o1.as_f32());
    }
    let m1_s = started.elapsed().as_secs_f64();

    // Saída: inteira e só nas posições com seleção ativa (visible > top_k blocos).
    let sel_from = (top_k + 1) * cfg.compress_ratio;
    let all_m = metrics(&m1_out, &batched);
    let sel_m = metrics(&m1_out[sel_from * hidden..], &batched[sel_from * hidden..]);
    let mut worst_row = 0.0f64;
    for t in 0..CAP {
        let r = metrics(
            &m1_out[t * hidden..(t + 1) * hidden],
            &batched[t * hidden..(t + 1) * hidden],
        )
        .rel_l2;
        worst_row = worst_row.max(r);
    }

    // Cursor e cache do indexer contra o M=1.
    let bc = batched_block
        .indexer_cache()
        .context("cache do indexer (lote)")?;
    let mc = m1.indexer_cache().context("cache do indexer (M=1)")?;
    let cursor_equal = bc.tokens() == mc.tokens() && bc.blocks() == mc.blocks();
    let dim = bc.head_dim();
    let raw_m = metrics(
        &mc.raw().as_f32()[..mc.tokens() * dim],
        &bc.raw().as_f32()[..bc.tokens() * dim],
    );
    let pooled_m = metrics(
        &mc.pooled().as_f32()[..mc.blocks() * dim],
        &bc.pooled().as_f32()[..bc.blocks() * dim],
    );
    let kv_m = metrics(&m1.cache().keys_f32(), &batched_block.cache().keys_f32());
    let kv_v = metrics(
        &m1.cache().values_f32(),
        &batched_block.cache().values_f32(),
    );

    // Seleção do último chunk contra o oráculo CPU, com as consultas e os
    // blocos pooleados da própria GPU (isola o score/top-k em lote).
    let n_blocks = bc.blocks();
    let pooled = bc.pooled().as_f32()[..n_blocks * dim].to_vec();
    let pos_start = CAP - CHUNK;
    let oracle = select_blocks(&cfg, &q_last, &pooled, n_blocks, pos_start, CHUNK)?;
    let mut mismatched_rows = 0usize;
    for row in 0..CHUNK {
        let got: Vec<u32> = ids[row * top_k..(row + 1) * top_k]
            .iter()
            .zip(&valid[row * top_k..(row + 1) * top_k])
            .filter(|(_, v)| **v != 0)
            .map(|(id, _)| *id)
            .collect();
        if got != oracle.row_selected(row) {
            mismatched_rows += 1;
        }
    }
    let selection_active = (CAP / cfg.compress_ratio) > top_k;

    // Oráculo f64 da atenção esparsa: softmax(scale * q·k) sobre os blocos
    // escolhidos (ordem cronológica) + cauda causal, com o K/V bf16 do cache.
    let heads = gpu::k_attn::QSA_HEADS;
    let kv_heads = gpu::k_attn::QSA_KV_HEADS;
    let hd = gpu::k_attn::QSA_HEAD_DIM;
    let keys = batched_block.cache().keys_f32();
    let values = batched_block.cache().values_f32();
    let scale = gpu::k_attn::QSA_ATTENTION_SCALE as f64;
    let mut reference = vec![0.0f32; CHUNK * heads * hd];
    let mut attended_tokens = 0usize;
    for row in 0..CHUNK {
        let visible = pos_start + row + 1;
        let complete = visible / cfg.compress_ratio;
        let mut tokens: Vec<usize> = Vec::new();
        for slot in 0..top_k {
            if valid[row * top_k + slot] != 0 {
                let blk = ids[row * top_k + slot] as usize;
                if blk < complete {
                    tokens.extend(blk * cfg.compress_ratio..(blk + 1) * cfg.compress_ratio);
                }
            }
        }
        tokens.extend(complete * cfg.compress_ratio..visible);
        attended_tokens = attended_tokens.max(tokens.len());
        for head in 0..heads {
            let kvh = head * kv_heads / heads;
            let q = &last_chunk.q_post[(row * heads + head) * hd..(row * heads + head + 1) * hd];
            let scores: Vec<f64> = tokens
                .iter()
                .map(|&t| {
                    let k = &keys[(t * kv_heads + kvh) * hd..(t * kv_heads + kvh + 1) * hd];
                    scale
                        * q.iter()
                            .zip(k)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum::<f64>()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = weights.iter().sum();
            let out = &mut reference[(row * heads + head) * hd..(row * heads + head + 1) * hd];
            for (w, &t) in weights.iter().zip(&tokens) {
                let v = &values[(t * kv_heads + kvh) * hd..(t * kv_heads + kvh + 1) * hd];
                for d in 0..hd {
                    out[d] += (w / sum * v[d] as f64) as f32;
                }
            }
        }
    }
    let attn_m = metrics(&reference, &last_chunk.attended);
    const ATTN_ORACLE_LIMIT: f64 = 1e-5;

    // Gate do regime com seleção: seleção bit a bit igual à do oráculo CPU,
    // atenção igual ao oráculo f64, determinismo e cursor do indexer igual ao
    // do M=1. As distâncias lote × M=1 (projeções qmm × qmv) são informativas,
    // como o critério lote × decode da V12 (Emenda E7).
    let pass = deterministic
        && cursor_equal
        && selection_active
        && mismatched_rows == 0
        && attn_m.rel_l2 <= ATTN_ORACLE_LIMIT;
    let report = serde_json::json!({
        "test": "IDXm.indexer_long_layer",
        "layer": LAYER,
        "tokens": CAP,
        "chunk": CHUNK,
        "batched_s": batched_s,
        "m1_s": m1_s,
        "out_rel_l2_all": all_m.rel_l2,
        "out_rel_l2_selection_active": sel_m.rel_l2,
        "out_worst_row_rel_l2": worst_row,
        "sparse_attn_vs_f64_oracle_rel_l2": attn_m.rel_l2,
        "sparse_attn_oracle_limit": ATTN_ORACLE_LIMIT,
        "max_attended_tokens": attended_tokens,
        "indexer_cursor_equal": cursor_equal,
        "indexer_raw_rel_l2": raw_m.rel_l2,
        "indexer_pooled_rel_l2": pooled_m.rel_l2,
        "kv_keys_rel_l2": kv_m.rel_l2,
        "kv_values_rel_l2": kv_v.rel_l2,
        "selection_rows_mismatched_vs_cpu_oracle": mismatched_rows,
        "deterministic": deterministic,
        "pass": pass,
    });
    println!("IDXm long layer {report}");
    gpu::harness::write_json(
        artifacts_dir().join("compare_IDXm_long_layer.json"),
        &report,
    )?;
    ensure!(
        pass,
        "camada QSA esparsa em lote fora da paridade contra M=1/oráculo: {report}"
    );
    Ok(())
}

// ------------------------------------------------------------- 3. motor inteiro

fn engine_case(
    label: &str,
    ids: &[u32],
    mlx_last_top1: Option<usize>,
) -> Result<serde_json::Value> {
    let pack_dir = pack_path()?;
    let mut engine = MetalEngine::open(&pack_dir)?;
    let started = Instant::now();
    let (batched, _) = engine.prefill_batched_with_hidden_from(ids, ids.len() - 1)?;
    let batched_s = started.elapsed().as_secs_f64();
    let batched_hidden = engine.v12_last_hidden();
    let batched_state = engine.v12_state_snapshot();
    let batched_idx = engine.idxm_indexer_snapshot();
    let (second, _) = engine.prefill_batched_with_hidden_from(ids, ids.len() - 1)?;
    let second_state = engine.v12_state_snapshot();
    let second_idx = engine.idxm_indexer_snapshot();
    let deterministic = bits_equal(&batched, &second)
        && batched_state.iter().zip(&second_state).all(|(a, b)| {
            a.tensors
                .iter()
                .zip(&b.tensors)
                .all(|(x, y)| bits_equal(x, y))
        })
        && batched_idx.iter().zip(&second_idx).all(|(a, b)| {
            a.1 == b.1 && a.2 == b.2 && bits_equal(&a.3, &b.3) && bits_equal(&a.4, &b.4)
        });

    let started = Instant::now();
    let m1 = LmEngine::prefill(&mut engine, ids)?;
    let m1_s = started.elapsed().as_secs_f64();
    let m1_hidden = engine.v12_last_hidden();
    let m1_state = engine.v12_state_snapshot();
    let m1_idx = engine.idxm_indexer_snapshot();

    let top1_b = top1(&batched);
    let top1_m = top1(&m1);
    let (_, v1, v2) = top2(&m1);
    let m1_margin = v1 - v2;
    let logits_m = metrics(&m1, &batched);
    let hidden_m = metrics(&m1_hidden, &batched_hidden);
    let mut worst_state = (0.0f64, String::new());
    for (b, m) in batched_state.iter().zip(&m1_state) {
        for (i, (x, y)) in b.tensors.iter().zip(&m.tensors).enumerate() {
            let r = metrics(y, x).rel_l2;
            if r > worst_state.0 {
                worst_state = (r, format!("layer {} {} tensor {i}", b.layer, b.kind));
            }
        }
    }
    let mut cursor_equal = true;
    let mut worst_pooled = (0.0f64, 0usize);
    for (b, m) in batched_idx.iter().zip(&m1_idx) {
        cursor_equal &= b.1 == m.1 && b.2 == m.2;
        let r = metrics(&m.4, &b.4).rel_l2;
        if r > worst_pooled.0 {
            worst_pooled = (r, b.0);
        }
    }
    let top1_equal = top1_b == top1_m;
    let top1_mlx_equal = mlx_last_top1.is_none_or(|t| t == top1_b);
    let pass = deterministic && cursor_equal && top1_equal && top1_mlx_equal;
    let row = serde_json::json!({
        "case": label,
        "tokens": ids.len(),
        "batched_s": batched_s,
        "m1_s": m1_s,
        "deterministic": deterministic,
        "top1_batched": top1_b,
        "top1_m1": top1_m,
        "top1_mlx": mlx_last_top1,
        "m1_top1_margin": m1_margin,
        "logits_rel_l2_vs_m1": logits_m.rel_l2,
        "hidden_rel_l2_vs_m1": hidden_m.rel_l2,
        "worst_state_rel_l2_vs_m1": worst_state.0,
        "worst_state_label": worst_state.1,
        "indexer_cursor_equal": cursor_equal,
        "worst_indexer_pooled_rel_l2_vs_m1": worst_pooled.0,
        "worst_indexer_pooled_layer": worst_pooled.1,
        "pass": pass,
    });
    println!("IDXm engine {row}");
    Ok(row)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU, v2 dumps and pack lock"]
fn idxm_indexer_engine_gate() -> Result<()> {
    set_indexer_env();
    let dumps = dumps_path()?;
    let ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let (reference, shape) = read_npy_f32(&dumps.join("P3/global_prefill_logits.npy"))?;
    ensure!(shape == [ids.len(), VOCAB], "shape P3");
    let mlx_last = top1(&reference[(ids.len() - 1) * VOCAB..]);
    let mut rows = vec![engine_case("P3", &ids, Some(mlx_last))?];

    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let text = fs::read_to_string(repo_root().join("bench/decode_bench/prompts/prefill_8k.txt"))?;
    let prompt = encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?;
    rows.push(engine_case("prefill_8k", &prompt, None)?);

    let pass = rows.iter().all(|r| r["pass"].as_bool() == Some(true));
    gpu::harness::write_json(
        artifacts_dir().join("compare_IDXm_engine.json"),
        &serde_json::json!({"test": "IDXm.indexer_engine_gate", "pass": pass, "cases": rows}),
    )?;
    ensure!(pass, "gate do motor com indexer falhou");
    Ok(())
}

// ------------------------------------------------------- 4. E1(b) pós-prefill

fn load_prompt(name: &str, ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    // `file:<caminho>:<max_tokens>`: texto arbitrário (filtrado para ASCII),
    // truncado em `max_tokens` tokens de usuário.
    if let Some(spec) = name.strip_prefix("file:") {
        let (path, max) = spec
            .rsplit_once(':')
            .context("file:<caminho>:<max_tokens>")?;
        let max: usize = max.parse().context("max_tokens")?;
        let raw = fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let ascii: String = raw
            .chars()
            .map(|c| if c.is_ascii() { c } else { '?' })
            .collect();
        let mut user = encode_text(&ascii, ranks)?;
        user.truncate(max);
        let mut ids = encode_qwen4_chat_prompt("", "off", ranks)?;
        // Insere o texto do usuário entre "user\n" e o fim da mensagem.
        let marker = encode_text("user\n", ranks)?;
        let pos = ids
            .windows(marker.len())
            .position(|w| w == marker.as_slice())
            .context("template sem user")?
            + marker.len();
        ids.splice(pos..pos, user);
        return Ok(ids);
    }
    let text = if name == "code" {
        // Fonte Rust congelada (o crate `model` não é editado pelas fatias Metal),
        // só ASCII como o tokenizador de teste exige.
        let raw = fs::read_to_string(repo_root().join("engine/crates/model/src/qsa_indexer.rs"))?;
        let ascii: String = raw
            .chars()
            .map(|c| if c.is_ascii() { c } else { '?' })
            .collect();
        format!("Review this Rust module and list its invariants:\n\n{ascii}")
    } else {
        fs::read_to_string(repo_root().join(format!("bench/decode_bench/prompts/{name}.txt")))?
    };
    encode_qwen4_chat_prompt(text.trim_end(), "off", ranks)
}

/// Greedy com `prefill` + `decode` (depth 0) guardando a margem top1-top2.
fn greedy_ar(
    engine: &mut SpecMetalEngine,
    prompt: &[u32],
    n: usize,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, f64)> {
    let started = Instant::now();
    let mut logits = LmEngine::prefill(engine, prompt)?;
    let prefill_s = started.elapsed().as_secs_f64();
    let mut tokens = Vec::with_capacity(n);
    let mut margins = Vec::with_capacity(n);
    let mut top1s = Vec::with_capacity(n);
    for _ in 0..n {
        let (i1, v1, v2) = top2(&logits);
        tokens.push(i1 as u32);
        margins.push(v1 - v2);
        top1s.push(v1);
        if tokens.len() < n {
            logits = LmEngine::decode(engine, i1 as u32)?;
        }
    }
    Ok((tokens, margins, top1s, prefill_s))
}

fn greedy_spec(
    engine: &mut SpecMetalEngine,
    prompt: &[u32],
    n: usize,
) -> Result<(Vec<u32>, f64, gpu::spec::SpecStats)> {
    let started = Instant::now();
    let logits = engine.prefill(prompt)?;
    let prefill_s = started.elapsed().as_secs_f64();
    let mut policy = SamplerTokenPolicy::greedy(prompt, BTreeSet::new())?;
    let first = policy.sample_initial(&logits)?;
    let mut tokens = vec![first];
    let mut last = first;
    while tokens.len() < n {
        policy.set_max_new_tokens(Some(n - tokens.len()));
        let step = engine.spec_step(last, &mut policy)?;
        ensure!(!step.is_empty(), "spec_step vazio");
        for tok in step {
            tokens.push(tok);
            last = tok;
        }
    }
    tokens.truncate(n);
    Ok((tokens, prefill_s, engine.stats().clone()))
}

/// Pre-existing batched-vs-M=1 divergence accepted by the coordinator
/// (msg_250dab43e0a7; `docs/tasks/_runner/DECISIONS.md`, item
/// "2026-12-16 IDXm — E1(b) do prefill em lote contra o prefill M=1 em
/// contexto longo"). For these prompts the test is a regression guard:
/// first divergent token >= recorded and M=1 margin there <= recorded.
/// Every other prompt (1K, code, extra files) still requires strict E1(b).
const E1B_ACCEPTED_DIVERGENCE: &[(&str, usize, f32)] =
    &[("prefill_8k", 7, 0.625), ("prefill_32k", 11, 1.625)];
const E1B_DECISION_REF: &str = "DECISIONS.md 2026-12-16 IDXm (E1(b) do prefill em lote contra M=1 em contexto longo; msg_250dab43e0a7)";

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock (M=1 de 32K leva ~6 min)"]
fn idxm_e1b_post_prefill() -> Result<()> {
    set_indexer_env();
    let n: usize = std::env::var("LLMH_IDXM_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    ensure!(n >= 64, "LLMH_IDXM_TOKENS deve ser >= 64");
    let names: Vec<String> = std::env::var("LLMH_IDXM_PROMPTS")
        .unwrap_or_else(|_| "decode_1k,prefill_8k,code,prefill_32k".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    let mut rows = Vec::new();
    for name in &names {
        let prompt = load_prompt(name, &ranks)?;
        ensure!(
            engine.trunk().max_context() >= prompt.len() + n,
            "contexto pequeno para {name}"
        );
        // Referência: prefill M=1 + AR (cache opcional em disco por prompt,
        // `LLMH_IDXM_REF_CACHE=<dir>`, chave = hash dos ids + n).
        let key = {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &t in &prompt {
                h = (h ^ t as u64).wrapping_mul(0x0100_0000_01b3);
            }
            format!("{h:016x}_{n}")
        };
        let cache_file = std::env::var_os("LLMH_IDXM_REF_CACHE")
            .map(|dir| PathBuf::from(dir).join(format!("ref_{key}.json")));
        let cached = cache_file
            .as_ref()
            .and_then(|f| fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
        let (ref_tokens, margins, top1s, m1_prefill_s) = if let Some(v) = cached {
            let u = |k: &str| -> Vec<u32> {
                v[k].as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect()
            };
            let f = |k: &str| -> Vec<f32> {
                v[k].as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            };
            (
                u("tokens"),
                f("margins"),
                f("top1s"),
                v["m1_prefill_s"].as_f64().unwrap_or(0.0),
            )
        } else {
            engine.set_batched_prefill(false);
            engine.set_depth(0)?;
            let r = greedy_ar(&mut engine, &prompt, n)?;
            if let Some(f) = &cache_file {
                fs::write(
                    f,
                    serde_json::json!({"tokens": r.0, "margins": r.1, "top1s": r.2, "m1_prefill_s": r.3})
                        .to_string(),
                )?;
            }
            r
        };
        engine.set_batched_prefill(true);
        engine.set_depth(0)?;
        let (d0_tokens, _, _, b_prefill_s) = greedy_ar(&mut engine, &prompt, n)?;
        let with_d2 = std::env::var("LLMH_IDXM_DEPTHS")
            .map(|d| d.contains('2'))
            .unwrap_or(true);
        let (d2_tokens, stats) = if with_d2 {
            engine.set_depth(2)?;
            let (t, _, st) = greedy_spec(&mut engine, &prompt, n)?;
            engine.set_depth(0)?;
            (Some(t), Some(st))
        } else {
            (None, None)
        };
        let mut cases = vec![(0usize, d0_tokens.clone())];
        if let Some(t) = d2_tokens {
            cases.push((2usize, t));
        }
        let mode = if std::env::var("LLMH_IDXM_LEGACY_QSA").as_deref() == Ok("1") {
            "legacy"
        } else if std::env::var("LLMH_IDXM_EXP_MLX_PROJ").as_deref() == Ok("1") {
            "new+mlx_proj"
        } else if std::env::var("LLMH_IDXM_EXP_SPARSE_ALWAYS").as_deref() == Ok("1") {
            "new+sparse_always"
        } else {
            "new"
        };
        for (depth, tokens) in cases.iter().map(|(d, t)| (*d, t)) {
            let first_diff = tokens.iter().zip(&ref_tokens).position(|(a, b)| a != b);
            let (margin, limit) = match first_diff {
                Some(i) => (Some(margins[i]), Some(2.0 * bf16_ulp(top1s[i]))),
                None => (None, None),
            };
            let e1b = match (margin, limit) {
                (Some(m), Some(l)) => m <= l,
                _ => true,
            };
            let guard = E1B_ACCEPTED_DIVERGENCE.iter().find(|(p, _, _)| p == name);
            let (gate, row_pass) = match guard {
                Some(&(_, min_tok, max_margin)) => {
                    let ok = match (first_diff, margin) {
                        (Some(i), Some(m)) => i >= min_tok && m <= max_margin,
                        _ => true,
                    };
                    println!(
                        "IDXm e1b guard prompt={name} depth={depth} first_diff={first_diff:?} margin={margin:?} \
                         (registrado: token>={min_tok}, margem<={max_margin}) guard={} e1b_estrita={} [{E1B_DECISION_REF}]",
                        if ok { "PASS" } else { "FAIL" },
                        if e1b { "passaria" } else { "não passaria" }
                    );
                    ("regression_guard", ok)
                }
                None => ("e1b", e1b),
            };
            let stats = stats.as_ref();
            let row = serde_json::json!({
                "gate": gate,
                "pass": row_pass,
                "mode": mode,
                "prompt": name,
                "prompt_tokens": prompt.len(),
                "gen_tokens": n,
                "depth": depth,
                "m1_prefill_s": m1_prefill_s,
                "batched_prefill_s": b_prefill_s,
                "first_diff": first_diff,
                "ref_margin": margin,
                "two_ulp_bf16": limit,
                "exact": first_diff.is_none(),
                "e1b_pass": e1b,
                "drafted": if depth == 2 { stats.map(|s| s.drafted) } else { None },
                "steps": if depth == 2 { stats.map(|s| s.steps) } else { None },
            });
            println!("IDXm e1b {row}");
            rows.push(row);
        }
    }
    let pass = rows.iter().all(|r| r["pass"].as_bool() == Some(true));
    gpu::harness::write_json(
        artifacts_dir().join(std::env::var("LLMH_IDXM_E1B_OUT").unwrap_or_else(|_| {
            if matches!(std::env::var("LLMH_IDXM_LEGACY_QSA").as_deref(), Ok("1")) {
                "compare_IDXm_e1b_legacy.json".into()
            } else {
                "compare_IDXm_e1b.json".into()
            }
        })),
        &serde_json::json!({"test": "IDXm.e1b_post_prefill", "pass": pass, "rows": rows}),
    )?;
    let failed: Vec<String> = rows
        .iter()
        .filter(|r| r["pass"].as_bool() != Some(true))
        .map(|r| {
            format!(
                "{} depth {} ({}: token {:?}, margem {:?})",
                r["prompt"].as_str().unwrap_or("?"),
                r["depth"],
                r["gate"].as_str().unwrap_or("?"),
                r["first_diff"].as_u64(),
                r["ref_margin"].as_f64()
            )
        })
        .collect();
    ensure!(
        pass,
        "E1(b) pós-prefill falhou: {failed:?}. Prompts com gate e1b exigem divergência <= 2 ULP bf16 \
         contra o prefill M=1; prompts com gate regression_guard exigem token >= e margem <= o registrado \
         em {E1B_DECISION_REF}"
    );
    Ok(())
}
