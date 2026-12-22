//! IDXl — série temporal do tempo de GPU por passo (variância rápida/lenta).
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxl_gpu_series \
//!     <teste> -- --ignored --nocapture --test-threads=1
//! ```
//! Não muda nenhuma matemática: só chama a API pública e grava, por passo, o
//! relógio de parede (ms desde a época Unix, para cruzar com powermetrics,
//! vm_stat e pmset) e os tempos de GPU/parede, em CSV.
//!
//! * `decode_series`: decode M=1 greedy em laço por `LLMH_IDXL_SECS` segundos
//!   (padrão 300). A cada `LLMH_IDXL_SEQ` tokens (padrão 384) faz reset e um
//!   novo prefill do prompt. `LLMH_IDXL_GAP_US` insere uma pausa ociosa da GPU
//!   entre passos (padrão 0). CSV: `LLMH_IDXL_OUT` (padrão
//!   `/tmp/idxl/decode-<gap>.csv`).
//! * `spec_series`: loop especulativo de produção (adaptativo). Por passo:
//!   verify GPU, draft GPU, parede, tokens emitidos. Mesmo esquema de
//!   duração/reset. CSV padrão `/tmp/idxl/spec.csv`.
//!
//! Prompt: `LLMH_IDXL_PROMPT` (nome em bench/decode_bench/prompts ou caminho
//! absoluto; padrão `decode_1k`).
#![cfg(target_os = "macos")]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use gpu::spec::{SamplerTokenPolicy, SpecLmEngine, SpecMetalEngine};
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

fn load_prompt_path(spec: &str) -> Result<(String, Vec<u32>)> {
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let (label, path) = if spec.starts_with('/') {
        (
            spec.rsplit('/').next().unwrap_or(spec).to_string(),
            PathBuf::from(spec),
        )
    } else {
        (
            spec.to_string(),
            repo_root().join(format!("bench/decode_bench/prompts/{spec}.txt")),
        )
    };
    let text = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    Ok((
        label,
        encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?,
    ))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn indexer_on() {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
}

fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1e3)
        .unwrap_or(0.0)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn idle(gap: Duration) {
    if gap.is_zero() {
        return;
    }
    // Espera ativa curta na CPU: a GPU fica ociosa, a thread não dorme.
    let t = Instant::now();
    while t.elapsed() < gap {
        std::hint::spin_loop();
    }
}

fn summary(label: &str, xs: &mut [f64]) {
    if xs.is_empty() {
        return;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| xs[((xs.len() - 1) as f64 * p).round() as usize];
    println!(
        "IDXl {label} n={} p10={:.3} p50={:.3} p90={:.3} p99={:.3} min={:.3} max={:.3}",
        xs.len(),
        q(0.10),
        q(0.50),
        q(0.90),
        q(0.99),
        xs[0],
        xs[xs.len() - 1]
    );
}

#[test]
#[ignore = "GPU + pack; IDXl decode series (lockf, release, --test-threads=1)"]
fn decode_series() -> Result<()> {
    indexer_on();
    let secs = env_usize("LLMH_IDXL_SECS", 300) as u64;
    let seq = env_usize("LLMH_IDXL_SEQ", 384);
    let gap_us = env_usize("LLMH_IDXL_GAP_US", 0) as u64;
    let out =
        std::env::var("LLMH_IDXL_OUT").unwrap_or_else(|_| format!("/tmp/idxl/decode-{gap_us}.csv"));
    let prompt_spec = std::env::var("LLMH_IDXL_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let (label, prompt) = load_prompt_path(&prompt_spec)?;
    let mut engine = SpecMetalEngine::open(pack_path()?, 2)?;
    let mut csv = fs::File::create(&out).with_context(|| format!("create {out}"))?;
    writeln!(csv, "unix_ms,seq,pos,gpu_ms,wall_ms")?;
    let gap = Duration::from_micros(gap_us);
    let t_end = Instant::now() + Duration::from_secs(secs);
    let mut gpus = Vec::new();
    let mut seq_i = 0usize;
    while Instant::now() < t_end {
        let trunk = engine.trunk_mut();
        trunk.reset();
        let logits = trunk.prefill(&prompt)?;
        let mut tok = argmax(&logits);
        for pos in 0..seq {
            idle(gap);
            let t0 = Instant::now();
            let stamp = unix_ms();
            let logits = trunk.decode(tok)?;
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let gpu = trunk.last_gpu_seconds().unwrap_or(f64::NAN) * 1e3;
            writeln!(csv, "{stamp:.3},{seq_i},{pos},{gpu:.4},{wall:.4}")?;
            gpus.push(gpu);
            tok = argmax(&logits);
            if Instant::now() >= t_end {
                break;
            }
        }
        seq_i += 1;
    }
    println!("IDXl decode_series prompt={label} gap_us={gap_us} seqs={seq_i} out={out}");
    summary("decode_gpu_ms", &mut gpus);
    Ok(())
}

#[test]
#[ignore = "GPU + pack; IDXl spec series (lockf, release, --test-threads=1)"]
fn spec_series() -> Result<()> {
    indexer_on();
    let secs = env_usize("LLMH_IDXL_SECS", 300) as u64;
    let seq = env_usize("LLMH_IDXL_SEQ", 384);
    let out = std::env::var("LLMH_IDXL_OUT").unwrap_or_else(|_| "/tmp/idxl/spec.csv".into());
    let prompt_spec = std::env::var("LLMH_IDXL_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let (label, prompt) = load_prompt_path(&prompt_spec)?;
    let mut engine = SpecMetalEngine::open(pack_path()?, 2)?;
    let mut csv = fs::File::create(&out).with_context(|| format!("create {out}"))?;
    writeln!(
        csv,
        "unix_ms,seq,step,emitted,depth_drafted,verify_gpu_ms,draft_gpu_ms,verify_ms,draft_ms,wall_ms"
    )?;
    let t_end = Instant::now() + Duration::from_secs(secs);
    let (mut vg, mut dg) = (Vec::new(), Vec::new());
    let mut seq_i = 0usize;
    while Instant::now() < t_end {
        let logits = engine.prefill(&prompt)?;
        engine.reset_stats();
        let mut policy = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut last = policy.sample_initial(&logits)?;
        let mut produced = 1usize;
        let mut step_i = 0usize;
        while produced < seq && Instant::now() < t_end {
            policy.set_max_new_tokens(Some(seq - produced));
            let before = engine.stats().clone();
            let stamp = unix_ms();
            let t0 = Instant::now();
            let toks = engine.spec_step(last, &mut policy)?;
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            ensure!(!toks.is_empty(), "spec_step vazio");
            let s = engine.stats();
            let drafted: usize = s.drafted_by_depth.iter().sum::<usize>()
                - before.drafted_by_depth.iter().sum::<usize>();
            let v = (s.verify_gpu_s - before.verify_gpu_s) * 1e3;
            let d = (s.draft_gpu_s - before.draft_gpu_s) * 1e3;
            writeln!(
                csv,
                "{stamp:.3},{seq_i},{step_i},{},{drafted},{v:.4},{d:.4},{:.4},{:.4},{wall:.4}",
                toks.len(),
                (s.verify_s - before.verify_s) * 1e3,
                (s.draft_s - before.draft_s) * 1e3
            )?;
            if v > 0.0 {
                vg.push(v);
            }
            if d > 0.0 {
                dg.push(d);
            }
            produced += toks.len();
            last = *toks.last().unwrap();
            step_i += 1;
        }
        seq_i += 1;
    }
    println!("IDXl spec_series prompt={label} seqs={seq_i} out={out}");
    summary("verify_gpu_ms", &mut vg);
    summary("draft_gpu_ms", &mut dg);
    Ok(())
}
