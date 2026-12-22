//! IDXj — perfil do verify (r = 3) contra o decode (M = 1) na GPU.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxj_verify_profile \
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

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn load_prompt(name: &str) -> Result<Vec<u32>> {
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let text_path = match std::env::var_os("LLMH_IDXJ_PROMPT_FILE") {
        Some(p) => PathBuf::from(p),
        None => repo_root().join(format!("bench/decode_bench/prompts/{name}.txt")),
    };
    let text =
        fs::read_to_string(&text_path).with_context(|| format!("read {}", text_path.display()))?;
    encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)
}

fn print_profile(tag: &str, prof: &[(String, usize, f64)]) -> f64 {
    let total: f64 = prof.iter().map(|p| p.2).sum();
    println!(
        "IDXj {tag} per-kernel (isolated replay) total={:.1} us",
        total
    );
    for (name, n, us) in prof {
        println!("IDXj {tag}   {:<44} n={:>4} {:>9.1} us", name, n, us);
    }
    total
}

/// Tempo de GPU por passo: decode M=1 (AR) e verify r=3, mesma posição
/// aproximada, mais o perfil por kernel (replay isolado por nome) de ambos.
#[test]
#[ignore = "GPU + pack; perfil IDXj (lockf, release, --test-threads=1)"]
fn verify_vs_decode_gpu_profile() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: único teste em execução (--test-threads=1).
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let name = std::env::var("LLMH_IDXJ_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let iters: usize = std::env::var("LLMH_IDXJ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let prompt = load_prompt(&name)?;
    let pack = pack_path()?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    engine.set_depth(0)?;
    println!("IDXj prompt={name} tokens={} iters={iters}", prompt.len());

    // AR: decode `iters` tokens greedily, GPU time per token.
    let mut logits = LmEngine::prefill(&mut engine, &prompt)?;
    let mut ar_toks = Vec::new();
    let mut ar_gpu = Vec::new();
    for _ in 0..iters {
        let t = argmax(&logits);
        ar_toks.push(t);
        logits = LmEngine::decode(&mut engine, t)?;
        if let Some(g) = engine.trunk().last_gpu_seconds() {
            ar_gpu.push(g * 1e3);
        }
    }
    let ar_ms = median(&mut ar_gpu);

    // Verify r=3 over the AR tokens (full accept chain, as in the best case).
    LmEngine::prefill(&mut engine, &prompt)?;
    let first = ar_toks[0];
    let mut vf_gpu = Vec::new();
    let (mut uniq_sum, mut uniq_n) = (0f64, 0usize);
    let mut i = 0usize;
    let _ = first;
    let vr_rows: usize = std::env::var("LLMH_IDXJ_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    while i + vr_rows <= ar_toks.len() {
        let rows = &ar_toks[i..i + vr_rows];
        let vr = engine.trunk_mut().verify_tokens_greedy(rows)?;
        if let Some(g) = vr.gpu_seconds {
            vf_gpu.push(g * 1e3);
        }
        if let Ok(ex) = engine.trunk().last_verify_experts() {
            let u = gpu::verify::unique_experts_per_layer(&ex);
            uniq_sum += u.iter().sum::<usize>() as f64 / u.len() as f64;
            uniq_n += 1;
        }
        engine.trunk_mut().commit(vr_rows)?;
        i += vr_rows;
    }
    let vf_ms = median(&mut vf_gpu);
    println!(
        "IDXj moe unique experts per layer (r=3) mean={:.2}",
        uniq_sum / uniq_n.max(1) as f64
    );
    if std::env::var_os("LLMH_IDXJ_REPEAT").is_some() {
        // Same 3 tokens repeated at advancing positions vs. back-to-back replays.
        let rows = [ar_toks[0], ar_toks[1], ar_toks[2]];
        let mut same = Vec::new();
        for _ in 0..12 {
            let vr = engine.trunk_mut().verify_tokens_greedy(&rows)?;
            same.push(vr.gpu_seconds.unwrap_or(0.0) * 1e3);
            engine.trunk_mut().commit(3)?;
        }
        let one = [ar_toks[0]; 3];
        let mut mono = Vec::new();
        for _ in 0..12 {
            let vr = engine.trunk_mut().verify_tokens_greedy(&one)?;
            mono.push(vr.gpu_seconds.unwrap_or(0.0) * 1e3);
            engine.trunk_mut().commit(3)?;
        }
        println!(
            "IDXj repeat same3 med={:.3} {:?}",
            median(&mut same.clone()),
            same
        );
        println!(
            "IDXj repeat mono  med={:.3} {:?}",
            median(&mut mono.clone()),
            mono
        );
    }
    println!(
        "IDXj plan decode={:?} verify3(dispatches,waves,barriers)={:?}",
        engine.trunk().plan_summary().map(|p| (
            p.dispatches_1pass,
            p.waves_1pass,
            p.barriers_1pass,
            p.dispatches_2pass
        )),
        engine.trunk().verify_plan_stats(3)
    );
    println!(
        "IDXj gpu_ms ar_m1={:.3} (n={}) verify_r3={:.3} (n={}) ratio={:.3}",
        ar_ms,
        ar_gpu.len(),
        vf_ms,
        vf_gpu.len(),
        vf_ms / ar_ms
    );
    println!("IDXj ar_gpu_samples={ar_gpu:?}");
    println!("IDXj vf_gpu_samples={vf_gpu:?}");

    if std::env::var_os("LLMH_IDXJ_NO_KERNELS").is_none() {
        let pos = prompt.len() + iters;
        let dec = engine.trunk_mut().profile_decode_kernels(pos)?;
        let ver = engine.trunk_mut().profile_verify_kernels(vr_rows, pos)?;
        let td = print_profile("decode", &dec);
        let tv = print_profile("verify3", &ver);
        let dmap: HashMap<&str, (usize, f64)> =
            dec.iter().map(|(n, c, u)| (n.as_str(), (*c, *u))).collect();
        println!(
            "IDXj delta (verify3 - decode) by kernel, isolated totals {:.1} vs {:.1} us",
            tv, td
        );
        for (n, c, u) in &ver {
            let (dc, du) = dmap.get(n.as_str()).copied().unwrap_or((0, 0.0));
            println!(
                "IDXj delta   {:<44} v_n={:>4} d_n={:>4} v={:>8.1} d={:>8.1} diff={:>8.1}",
                n,
                c,
                dc,
                u,
                du,
                u - du
            );
        }
    }
    if std::env::var_os("LLMH_IDXJ_ABLATION").is_some() {
        let pos = prompt.len() + iters;
        if std::env::var_os("LLMH_IDXJ_FULL_ONLY").is_some() {
            // SAFETY: single-threaded test.
            unsafe { std::env::set_var("LLMH_PROFILE_ONLY_FULL", "1") };
        }
        let (dfull, dab) = engine.trunk_mut().ablation_decode(pos, 7)?;
        let (vfull, vab) = engine.trunk_mut().ablation_verify(3, pos, 7)?;
        println!("IDXj ablation decode full={dfull:.1} us verify3 full={vfull:.1} us");
        let dmap: HashMap<&str, (usize, f64)> =
            dab.iter().map(|(n, c, u)| (n.as_str(), (*c, *u))).collect();
        for (n, c, u) in &vab {
            println!("IDXj abl-verify3 {:<48} n={:>4} crit={:>8.1} us", n, c, u);
        }
        for (n, c, u) in &dab {
            println!("IDXj abl-decode  {:<48} n={:>4} crit={:>8.1} us", n, c, u);
        }
        let _ = dmap;
    }
    ensure!(!vf_gpu.is_empty(), "sem amostras de verify");
    let _ = BTreeSet::<u32>::new();
    Ok(())
}

fn set_env_assignments(spec: &str) {
    for kv in spec.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        // SAFETY: single-threaded test (--test-threads=1).
        unsafe {
            if v.is_empty() {
                std::env::remove_var(k);
            } else {
                std::env::set_var(k, v);
            }
        }
    }
}

/// A/B intercalado no mesmo processo: duas variantes do plano de verify
/// (env lida na construção), alternadas em blocos sobre os mesmos tokens AR.
/// `LLMH_IDXJ_AB_A` / `LLMH_IDXJ_AB_B`: listas `VAR=val,VAR2=` (vazio remove).
#[test]
#[ignore = "GPU + pack; A/B IDXj (lockf, release, --test-threads=1)"]
fn verify_ab_interleaved() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let name = std::env::var("LLMH_IDXJ_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let a_spec = std::env::var("LLMH_IDXJ_AB_A").unwrap_or_default();
    let b_spec = std::env::var("LLMH_IDXJ_AB_B").unwrap_or_default();
    let rounds: usize = std::env::var("LLMH_IDXJ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let k = 4usize;
    let n_tok = rounds * 2 * k * 3 + 3;
    let prompt = load_prompt(&name)?;
    let pack = pack_path()?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    engine.set_depth(0)?;
    let mut logits = LmEngine::prefill(&mut engine, &prompt)?;
    let mut toks = Vec::with_capacity(n_tok);
    for _ in 0..n_tok {
        let t = argmax(&logits);
        toks.push(t);
        logits = LmEngine::decode(&mut engine, t)?;
    }
    // Build both verify states.
    set_env_assignments(&a_spec);
    engine.trunk_mut().swap_verify_state(None)?;
    engine.trunk_mut().prepare_verify()?;
    let mut state_a = engine.trunk_mut().swap_verify_state(None)?;
    set_env_assignments(&b_spec);
    engine.trunk_mut().prepare_verify()?;
    let mut state_b = engine.trunk_mut().swap_verify_state(None)?;

    LmEngine::prefill(&mut engine, &prompt)?;
    let (mut ga, mut gb) = (Vec::new(), Vec::new());
    let (mut mism_a, mut mism_b) = (0usize, 0usize);
    let mut i = 0usize;
    for round in 0..rounds {
        for variant in 0..2 {
            let use_a = (round + variant) % 2 == 0;
            let st = if use_a {
                state_a.take()
            } else {
                state_b.take()
            };
            engine.trunk_mut().swap_verify_state(st)?;
            for _ in 0..k {
                let rows = &toks[i..i + 3];
                let vr = engine.trunk_mut().verify_tokens_greedy(rows)?;
                let g = vr.gpu_seconds.unwrap_or(0.0) * 1e3;
                // Row r predicts toks[i + r + 1].
                let mism = (0..3)
                    .filter(|&r| i + r + 1 < toks.len() && vr.argmax_tokens[r] != toks[i + r + 1])
                    .count();
                engine.trunk_mut().commit(3)?;
                if use_a {
                    ga.push(g);
                    mism_a += mism;
                } else {
                    gb.push(g);
                    mism_b += mism;
                }
                i += 3;
            }
            let back = engine.trunk_mut().swap_verify_state(None)?;
            if use_a {
                state_a = back;
            } else {
                state_b = back;
            }
        }
    }
    let ma = median(&mut ga.clone());
    let mb = median(&mut gb.clone());
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "IDXj AB prompt={name} A=[{a_spec}] B=[{b_spec}] n={} median A={ma:.3} B={mb:.3} ms (B-A={:+.3}) mean A={:.3} B={:.3} argmax_mismatch A={mism_a} B={mism_b}",
        ga.len(),
        mb - ma,
        mean(&ga),
        mean(&gb)
    );
    Ok(())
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

/// Decode especulativo por profundidade: tok/s de parede in-process, aceite
/// por profundidade e ms/passo, para cada prompt de `LLMH_IDXJ_PROMPTS`
/// (lista separada por vírgula; nome em prompts/ ou caminho absoluto) e
/// cada profundidade de `LLMH_IDXJ_DEPTHS` (padrão `1,2`). Compara a saída
/// de cada profundidade com a de depth 0 (primeira divergência).
#[test]
#[ignore = "GPU + pack; IDXj depth sweep (lockf, release, --test-threads=1)"]
fn spec_depth_sweep() -> Result<()> {
    use gpu::spec::{SamplerTokenPolicy, SpecLmEngine};
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let prompts = std::env::var("LLMH_IDXJ_PROMPTS").unwrap_or_else(|_| "decode_1k".into());
    let depths: Vec<usize> = std::env::var("LLMH_IDXJ_DEPTHS")
        .unwrap_or_else(|_| "1,2".into())
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    let n: usize = std::env::var("LLMH_IDXJ_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let reps: usize = std::env::var("LLMH_IDXJ_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let pack = pack_path()?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    for spec in prompts.split(',').filter(|s| !s.is_empty()) {
        let (label, prompt) = load_prompt_path(spec)?;
        let run = |engine: &mut SpecMetalEngine,
                   depth: usize|
         -> Result<(Vec<u32>, f64, gpu::spec::SpecStats)> {
            engine.set_depth(depth)?;
            let logits = engine.prefill(&prompt)?;
            engine.reset_stats();
            let mut policy = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
            let first = policy.sample_initial(&logits)?;
            let mut toks = vec![first];
            let mut last = first;
            let t0 = std::time::Instant::now();
            while toks.len() < n {
                policy.set_max_new_tokens(Some(n - toks.len()));
                let step = engine.spec_step(last, &mut policy)?;
                ensure!(!step.is_empty(), "spec_step vazio");
                for t in step {
                    toks.push(t);
                    last = t;
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            toks.truncate(n);
            Ok((toks, (n - 1) as f64 / dt, engine.stats().clone()))
        };
        let (ar, ar_tps, _) = run(&mut engine, 0)?;
        println!(
            "IDXj sweep prompt={label} tokens={} depth=0 tok/s={ar_tps:.2}",
            prompt.len()
        );
        for &d in &depths {
            for rep in 0..reps {
                let (toks, tps, s) = run(&mut engine, d)?;
                let diff = toks.iter().zip(&ar).position(|(a, b)| a != b);
                let steps = s.steps.max(1) as f64;
                println!(
                    "IDXj sweep prompt={label} depth={d} rep={rep} tok/s={tps:.2} tokens/step={:.3} acc_by_depth={:?}/{:?} steps={} ms/step verify_gpu={:.2} draft_gpu={:.2} first_diff_vs_d0={diff:?}",
                    s.tokens_per_step(),
                    s.accepted_by_depth,
                    s.drafted_by_depth,
                    s.steps,
                    s.verify_gpu_s * 1e3 / steps,
                    s.draft_gpu_s * 1e3 / steps,
                );
            }
        }
    }
    Ok(())
}
