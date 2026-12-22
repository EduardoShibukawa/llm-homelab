//! IDXo — A/B pareado do laço especulativo no mesmo processo.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 cargo test --release -p gpu \
//!     --test idxo_decode_paired -- --ignored --nocapture --test-threads=1
//! ```
//! Um único `SpecMetalEngine` (dois motores no mesmo processo deixam cada
//! passo ~200 ms mais lento nesta máquina: a residência dos pesos alterna
//! entre eles). As variantes são chaves de tempo de execução que não mudam a
//! saída (`LLMH_IDXO_A`, padrão `chain=1`; `LLMH_IDXO_B`, padrão `chain=0`),
//! alternadas passo a passo (a fase inverte a cada rodada), com profundidade
//! fixa (`LLMH_IDXO_DEPTH`, padrão 1) ou adaptativa (`LLMH_IDXO_ADAPTIVE=1`).
//! Mede a parede de cada `spec_step`; o número principal é a mediana da
//! razão A/B entre passos vizinhos (2j, 2j+1) com o mesmo número de drafts,
//! que anula a deriva de clock. Também reporta ms/token por variante e
//! confere que os tokens são os mesmos em todas as rodadas.
//! `LLMH_IDXO_AA=1`: controle A/A (B igual a A).
#![cfg(target_os = "macos")]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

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

fn set_env(key: &str, value: &str) {
    // SAFETY: single-threaded test (`--test-threads=1`) before engine threads.
    unsafe { std::env::set_var(key, value) };
}

fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn apply_variant(e: &mut SpecMetalEngine, spec: &str) -> Result<()> {
    for kv in spec.split(',').filter(|s| !s.is_empty()) {
        match kv.split_once('=') {
            Some(("chain", v)) => e.trunk_mut().set_chained_verify(v == "1")?,
            _ => anyhow::bail!("unknown IDXo variant {kv:?}"),
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU + pack; IDXo paired spec A/B (lockf, release, --test-threads=1)"]
fn idxo_spec_paired() -> Result<()> {
    use std::collections::BTreeMap;
    use std::io::Write;
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    if std::env::var_os("LLMH_IDXO_CHAIN").is_none() {
        set_env("LLMH_IDXO_CHAIN", "1");
    }
    let reps = env_usize("LLMH_IDXO_REPS", 6);
    let tokens = env_usize("LLMH_IDXO_TOKENS", 64);
    let depth = env_usize("LLMH_IDXO_DEPTH", 1);
    let adaptive = std::env::var("LLMH_IDXO_ADAPTIVE").as_deref() == Ok("1");
    let var_a = std::env::var("LLMH_IDXO_A").unwrap_or_else(|_| "chain=1".into());
    let var_b = if std::env::var_os("LLMH_IDXO_AA").is_some() {
        var_a.clone()
    } else {
        std::env::var("LLMH_IDXO_B").unwrap_or_else(|_| "chain=0".into())
    };
    let spec = std::env::var("LLMH_IDXO_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let out = std::env::var("LLMH_IDXO_OUT").unwrap_or_else(|_| "/tmp/idxo/paired.csv".into());
    let (label, prompt) = load_prompt_path(&spec)?;
    let max_depth = if adaptive { depth.max(2) } else { depth };
    let mut e = SpecMetalEngine::open(pack_path()?, max_depth)?;
    e.set_adaptive_depth(adaptive);
    let mut csv = fs::File::create(&out)?;
    writeln!(
        csv,
        "rep,step,variant,drafted,emitted,ms,draft_gpu_ms,verify_gpu_ms"
    )?;

    let mut pair_ratio: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut wall = [0.0f64; 2];
    let mut emitted = [0usize; 2];
    let mut steps = [0usize; 2];
    let mut per_k: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    let mut reference: Option<Vec<u32>> = None;
    let mut tokens_equal = true;
    for rep in 0..=reps {
        e.set_depth(max_depth)?;
        let logits = e.prefill(&prompt)?;
        let mut pol = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut last = pol.sample_initial(&logits)?;
        let mut out_toks = vec![last];
        let mut step_idx = 0usize;
        let mut prev: Option<(usize, usize, f64)> = None; // (variant, drafted, ms)
        while out_toks.len() < tokens {
            let v = (step_idx + rep) % 2;
            apply_variant(&mut e, if v == 0 { &var_a } else { &var_b })?;
            pol.set_max_new_tokens(Some(tokens - out_toks.len()));
            let before = e.stats().clone();
            let t = std::time::Instant::now();
            let toks = e.spec_step(last, &mut pol)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let drafted = e.stats().drafted - before.drafted;
            let dg = (e.stats().draft_gpu_s - before.draft_gpu_s) * 1e3;
            let vg = (e.stats().verify_gpu_s - before.verify_gpu_s) * 1e3;
            ensure!(!toks.is_empty(), "spec_step vazio");
            writeln!(
                csv,
                "{rep},{step_idx},{v},{drafted},{},{ms:.4},{dg:.4},{vg:.4}",
                toks.len()
            )?;
            if rep > 0 {
                wall[v] += ms;
                emitted[v] += toks.len();
                steps[v] += 1;
                per_k.entry((v, drafted)).or_default().push(ms);
                if step_idx % 2 == 1
                    && let Some((pv, pd, pms)) = prev
                    && pd == drafted
                {
                    let (a, b) = if pv == 0 { (pms, ms) } else { (ms, pms) };
                    pair_ratio.entry(drafted).or_default().push(a / b);
                }
            }
            prev = Some((v, drafted, ms));
            last = *toks.last().unwrap();
            out_toks.extend_from_slice(&toks);
            step_idx += 1;
        }
        out_toks.truncate(tokens);
        match &reference {
            None => reference = Some(out_toks),
            Some(r) => tokens_equal &= *r == out_toks,
        }
    }
    println!(
        "IDXo paired prompt={label} reps={reps} tokens={tokens} depth={depth} adaptive={adaptive} A=[{var_a}] B=[{var_b}] out={out}"
    );
    for ((v, k), ms) in &per_k {
        println!(
            "IDXo paired variant={} drafted={k} n={} step_ms_p50={:.3}",
            if *v == 0 { "A" } else { "B" },
            ms.len(),
            median(ms)
        );
    }
    for (k, r) in &pair_ratio {
        println!(
            "IDXo paired drafted={k} pairs={} step_ratio_A/B_p50={:.4}",
            r.len(),
            median(r)
        );
    }
    let all: Vec<f64> = pair_ratio.values().flatten().copied().collect();
    let mpt = |v: usize| wall[v] / emitted[v].max(1) as f64;
    println!(
        "IDXo paired all pairs={} ratio_p50={:.4} | A ms/token={:.3} ({} steps) B ms/token={:.3} ({} steps) | ms/token A/B={:.4} tokens_equal={tokens_equal}",
        all.len(),
        median(&all),
        mpt(0),
        steps[0],
        mpt(1),
        steps[1],
        mpt(0) / mpt(1),
    );
    if !adaptive {
        ensure!(
            tokens_equal,
            "tokens diferentes entre rodadas com profundidade fixa"
        );
    }
    Ok(())
}

/// IDXo: the chained verify must never leave a command buffer waiting for
/// an event that is never signaled. A token source that fails (draft error,
/// PLE gather error) or returns a wrong row 0 makes the call return an error
/// promptly; the engine is reset (a new prefill is required), and after the
/// prefill the speculative loop produces the same tokens as before.
#[test]
#[ignore = "GPU + pack; IDXo chained verify abort paths (lockf, release, --test-threads=1)"]
fn idxo_chain_abort_paths() -> Result<()> {
    use gpu::arena::{Arena, ElementType};
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    set_env("LLMH_IDXO_CHAIN", "1");
    let (_, prompt) = load_prompt_path("decode_1k")?;
    let mut e = SpecMetalEngine::open(pack_path()?, 1)?;
    e.set_adaptive_depth(false);
    let run = |e: &mut SpecMetalEngine| -> Result<Vec<u32>> {
        let logits = e.prefill(&prompt)?;
        let mut pol = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut last = pol.sample_initial(&logits)?;
        let mut out = vec![last];
        while out.len() < 32 {
            pol.set_max_new_tokens(Some(32 - out.len()));
            let toks = e.spec_step(last, &mut pol)?;
            last = *toks.last().unwrap();
            out.extend_from_slice(&toks);
        }
        out.truncate(32);
        Ok(out)
    };
    let reference = run(&mut e)?;
    let mut arena = Arena::new(&e.trunk().metal_context().device);
    let mut src = arena.alloc(4, ElementType::U32)?;
    src.as_bytes_mut()[..4].copy_from_slice(&reference[1].to_le_bytes());

    for case in ["error", "wrong_row0", "wrong_len"] {
        let logits = e.prefill(&prompt)?;
        let last = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap();
        let srcs = [(src.buffer(), src.offset())];
        let t = std::time::Instant::now();
        let r = e
            .trunk_mut()
            .verify_tokens_greedy_chained(2, last, &srcs, &mut || match case {
                "error" => anyhow::bail!("injected token-source failure"),
                "wrong_row0" => Ok(vec![last.wrapping_add(1), reference[1]]),
                _ => Ok(vec![last]),
            });
        let dt = t.elapsed();
        ensure!(r.is_err(), "case {case}: chained verify should fail");
        ensure!(
            dt < std::time::Duration::from_secs(5),
            "case {case}: took {dt:?} (hung CB?)"
        );
        println!(
            "IDXo abort case={case} err={:#} in {:.1} ms",
            r.unwrap_err(),
            dt.as_secs_f64() * 1e3
        );
        // Reset: a verify without a new prefill must be refused.
        let again = e
            .trunk_mut()
            .verify_tokens_greedy_chained(2, last, &srcs, &mut || Ok(vec![last, reference[1]]));
        ensure!(
            again.is_err(),
            "case {case}: engine accepted a verify after an aborted one"
        );
    }
    let after = run(&mut e)?;
    ensure!(after == reference, "tokens after abort recovery differ");
    println!("IDXo abort paths ok; tokens after recovery identical");
    Ok(())
}
