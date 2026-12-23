//! IDXp — prefill em lote encadeado (`LLMH_IDXP_PREFILL_PIPE`).
//!
//! `idxp_prefill_pipe_ab`: no mesmo motor, alterna o prefill serial (A) e o
//! encadeado (B) em ordem ABBA; exige impressão digital bit a bit igual
//! (logits, hidden final, estado GDN/KV, cache do indexer **e** as linhas de
//! hidden devolvidas para a semeadura do MTP) com `hidden_from` em
//! `P - 1`, `P - 1537` (janela do servidor) e `0` (todas as linhas). Reporta
//! parede e GPU por variante.
//!
//! ```text
//! LLMH_IDXP_PROMPTS=decode_1k,prefill_8k LLMH_IDXP_ROUNDS=3 \
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxp_prefill_pipe \
//!     -- --ignored --nocapture --test-threads=1
//! ```
#![cfg(target_os = "macos")]
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::metal_engine::MetalEngine;

const THINK_OPEN_ID: u32 = 248_068;
const THINK_CLOSE_ID: u32 = 248_069;
const IM_START_ID: u32 = 248_045;
const IM_END_ID: u32 = 248_046;

fn set_env(key: &str, value: &str) {
    // SAFETY: testes rodam com --test-threads=1; ninguém lê o ambiente em paralelo.
    unsafe { std::env::set_var(key, value) };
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

fn load_prompt(name: &str, ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    let text =
        fs::read_to_string(repo_root().join(format!("bench/decode_bench/prompts/{name}.txt")))
            .with_context(|| format!("prompt {name}"))?;
    encode_qwen4_chat_prompt(text.trim_end(), "off", ranks)
}

fn fnv(hash: &mut u64, values: &[f32]) {
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            *hash ^= u64::from(b);
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// Impressão digital de tudo o que o prefill deixa: logits, hidden final,
/// estado GDN/KV de cada camada e cache do indexer.
fn fingerprint(engine: &MetalEngine, logits: &[f32]) -> (u64, u64) {
    let mut h_logits = 0xcbf2_9ce4_8422_2325u64;
    fnv(&mut h_logits, logits);
    let mut h = h_logits;
    fnv(&mut h, &engine.v12_last_hidden());
    for snap in engine.v12_state_snapshot() {
        for t in &snap.tensors {
            fnv(&mut h, t);
        }
    }
    for (layer, tokens, blocks, raw, pooled) in engine.idxm_indexer_snapshot() {
        h ^= (layer as u64) << 32 | (tokens as u64) << 8 | blocks as u64;
        fnv(&mut h, &raw);
        fnv(&mut h, &pooled);
    }
    (h_logits, h)
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxp_prefill_pipe_ab() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXP_PROMPTS")
        .unwrap_or_else(|_| "decode_1k,prefill_8k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let rounds: usize = std::env::var("LLMH_IDXP_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    let mut all_identical = true;
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        let p = ids.len();
        let modes =
            std::env::var("LLMH_IDXP_HIDDEN_FROM").unwrap_or_else(|_| "last,window,all".into());
        let hfs: Vec<usize> = modes
            .split(',')
            .map(|m| match m.trim() {
                "window" => p.saturating_sub(1537),
                "all" => 0,
                _ => p - 1,
            })
            .collect();
        for hidden_from in hfs {
            engine.set_prefill_pipeline(true);
            engine.prefill_batched_with_hidden_from(&ids, hidden_from)?;
            let mut prints: [Option<(u64, u64, u64)>; 2] = [None, None];
            let mut walls: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            let mut gpus: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
            let r = if hidden_from == p - 1 || modes.split(',').count() == 1 {
                rounds
            } else {
                1
            };
            for round in 0..r {
                let order: [usize; 2] = if round % 2 == 0 { [0, 1] } else { [1, 0] };
                for which in order {
                    engine.set_prefill_pipeline(which == 1);
                    gpu::prefill::idxn::take_chunk_gpu();
                    let started = Instant::now();
                    let (logits, hiddens) =
                        engine.prefill_batched_with_hidden_from(&ids, hidden_from)?;
                    let wall = started.elapsed().as_secs_f64();
                    let gpu_total: f64 = gpu::prefill::idxn::take_chunk_gpu().iter().sum();
                    let fp = fingerprint(&engine, &logits);
                    let mut hh = 0xcbf2_9ce4_8422_2325u64;
                    fnv(&mut hh, &hiddens);
                    let fp = (fp.0, fp.1, hh);
                    if let Some(prev) = prints[which] {
                        ensure!(prev == fp, "{name}: variante {which} não determinística");
                    }
                    prints[which] = Some(fp);
                    walls[which].push(wall);
                    gpus[which].push(gpu_total);
                    println!(
                        "IDXp pipe prompt={name} tokens={p} hidden_from={hidden_from} round={round} pipe={} wall={wall:.3}s gpu={gpu_total:.3}s hidden_rows={} fp={:016x}/{:016x}/{:016x}",
                        which == 1,
                        hiddens.len() / 8192,
                        fp.0,
                        fp.1,
                        fp.2
                    );
                }
            }
            let identical = prints[0] == prints[1];
            all_identical &= identical;
            println!(
                "IDXp pipe summary prompt={name} hidden_from={hidden_from} wall serial={:.3}s pipe={:.3}s ratio={:.4} gpu serial={:.3}s pipe={:.3}s bit_identical={identical}",
                median(walls[0].clone()),
                median(walls[1].clone()),
                median(walls[1].clone()) / median(walls[0].clone()),
                median(gpus[0].clone()),
                median(gpus[1].clone()),
            );
        }
    }
    engine.set_prefill_pipeline(true);
    ensure!(all_identical, "prefill encadeado difere do serial");
    Ok(())
}
