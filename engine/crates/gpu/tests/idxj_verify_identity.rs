//! IDXj — identidade bit a bit do verify (logits, argmax e hidden) entre
//! binários: imprime um hash FNV por passo para comparar base x novo.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxj_verify_identity \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//! Variáveis: `LLMH_IDXJ_PROMPT` (padrão `decode_1k`; também `prefill_8k`,
//! `prefill_32k`), `LLMH_IDXJ_ITERS` (padrão 24).
#![cfg(target_os = "macos")]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use gpu::spec::SpecMetalEngine;
use model::engine_api::LmEngine;

const THINK_OPEN_ID: u32 = 248_068;
const THINK_CLOSE_ID: u32 = 248_069;
const IM_START_ID: u32 = 248_045;
const IM_END_ID: u32 = 248_046;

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

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// Verify r = 2, 3, 4 sobre tokens AR (aceite total e rollback parcial),
/// com hash FNV-1a de logits, argmax e pre_mixer_hidden por passo.
#[test]
#[ignore = "GPU + pack; identidade IDXj (lockf, release, --test-threads=1)"]
fn verify_outputs_hash() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let name = std::env::var("LLMH_IDXJ_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let text =
        fs::read_to_string(repo_root().join(format!("bench/decode_bench/prompts/{name}.txt")))?;
    let prompt = encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    engine.set_depth(0)?;
    let mut logits = LmEngine::prefill(&mut engine, &prompt)?;
    let mut toks = Vec::new();
    for _ in 0..40 {
        let t = argmax(&logits);
        toks.push(t);
        logits = LmEngine::decode(&mut engine, t)?;
    }
    LmEngine::prefill(&mut engine, &prompt)?;
    let mut i = 0usize;
    let mut total: u64 = 0xcbf2_9ce4_8422_2325;
    // (rows, n_accept) schedule; exercises every width and rollback depth.
    let schedule = [
        (3, 3),
        (2, 1),
        (4, 2),
        (3, 1),
        (2, 2),
        (4, 4),
        (3, 2),
        (4, 1),
        (2, 1),
        (3, 3),
    ];
    for (step, &(rows, n_accept)) in schedule.iter().enumerate() {
        let vr = engine.trunk_mut().verify_tokens(&toks[i..i + rows])?;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in &vr.logits {
            fnv(&mut h, &v.to_bits().to_le_bytes());
        }
        for t in &vr.argmax_tokens {
            fnv(&mut h, &t.to_le_bytes());
        }
        for v in &vr.pre_mixer_hidden {
            fnv(&mut h, &v.to_bits().to_le_bytes());
        }
        fnv(&mut total, &h.to_le_bytes());
        println!(
            "IDXj ident step={step} rows={rows} accept={n_accept} argmax={:?} hash={h:016x}",
            vr.argmax_tokens
        );
        engine.trunk_mut().commit(n_accept)?;
        i += n_accept;
    }
    // After the chain, one AR decode checks the rolled-back state.
    let l = LmEngine::decode(&mut engine, toks[i])?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in &l {
        fnv(&mut h, &v.to_bits().to_le_bytes());
    }
    fnv(&mut total, &h.to_le_bytes());
    println!("IDXj ident post_decode hash={h:016x}");
    println!("IDXj ident prompt={name} total={total:016x}");
    ensure!(i > 0);
    let _ = (
        BTreeSet::<u32>::new(),
        HashMap::<u32, u32>::new(),
        Path::new("."),
    );
    Ok(())
}
