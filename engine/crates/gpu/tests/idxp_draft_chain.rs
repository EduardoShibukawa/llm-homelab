//! IDXp — draft encadeado (`LLMH_IDXP_DRAFT_CHAIN`): identidade, descarte e A/B pareado.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=10240 cargo test --release -p gpu \
//!     --test idxp_draft_chain -- --ignored --nocapture --test-threads=1
//! ```
//! - `idxp_chain_identity`: mesmo motor, draft encadeado ligado × desligado,
//!   profundidades 1/2/3 fixas e um roteiro de profundidades variáveis (o
//!   draft seguinte com `k` diferente do atual). Confere tokens, aceites e
//!   drafts por profundidade, tamanho de cada passo, estado do tronco e o cache
//!   KV da cabeça MTP, bit a bit; e que o caminho encadeado foi usado.
//! - `idxp_chain_discard_paths`: draft já comitado e descartado (token de
//!   parada, troca de profundidade/política/verify no meio, prefill e drop
//!   com draft pendente). Nada pendura e a saída segue igual à referência.
//! - `idxp_spec_paired`: A/B pareado no mesmo processo (método IDXo), em blocos
//!   de 5 passos por variante (ciclo 10, fora de fase com a sonda a cada 12 passos); mede os passos 2 a 5 de cada bloco (regime:
//!   o passo usa o draft encadeado e encadeia o seguinte, contra nenhum dos dois).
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

fn indexer_on() {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn trunk_state_hash(e: &SpecMetalEngine) -> u64 {
    let mut hs = 0xcbf2_9ce4_8422_2325u64;
    for snap in e.trunk().v12_state_snapshot() {
        for t in &snap.tensors {
            for x in t {
                fnv(&mut hs, &x.to_bits().to_le_bytes());
            }
        }
    }
    hs
}

#[derive(Debug, PartialEq)]
struct Trace {
    tokens: Vec<u32>,
    step_lens: Vec<usize>,
    accepted_by_depth: Vec<usize>,
    drafted_by_depth: Vec<usize>,
    /// MTP cache hash after each step.
    mtp_hashes: Vec<u64>,
    trunk_hash: u64,
}

/// Greedy generation of `n` tokens; `stop` makes `stop_at` a stop token.
fn generate(
    e: &mut SpecMetalEngine,
    prompt: &[u32],
    n: usize,
    stop: Option<u32>,
    per_step: &mut dyn FnMut(&mut SpecMetalEngine, usize) -> Result<()>,
) -> Result<(Trace, usize)> {
    let logits = e.prefill(prompt)?;
    e.reset_stats();
    let stops: BTreeSet<u32> = stop.into_iter().collect();
    let mut pol = SamplerTokenPolicy::greedy(prompt, stops)?;
    let mut last = pol.sample_initial(&logits)?;
    let mut tokens = vec![last];
    let mut step_lens = Vec::new();
    let mut mtp_hashes = Vec::new();
    let mut step = 0usize;
    while tokens.len() < n {
        per_step(e, step)?;
        pol.set_max_new_tokens(Some(n - tokens.len()));
        let toks = e.spec_step(last, &mut pol)?;
        ensure!(!toks.is_empty(), "spec_step vazio");
        step_lens.push(toks.len());
        mtp_hashes.push(e.mtp_cache_hash());
        last = *toks.last().unwrap();
        tokens.extend_from_slice(&toks);
        step += 1;
        if stop.is_some_and(|s| s == last) {
            break;
        }
    }
    let s = e.stats().clone();
    Ok((
        Trace {
            tokens,
            step_lens,
            accepted_by_depth: s.accepted_by_depth.to_vec(),
            drafted_by_depth: s.drafted_by_depth.to_vec(),
            mtp_hashes,
            trunk_hash: trunk_state_hash(e),
        },
        s.idxp_chained_steps,
    ))
}

fn prompts() -> Vec<String> {
    std::env::var("LLMH_IDXP_PROMPTS")
        .unwrap_or_else(|_| {
            "decode_1k,/tmp/idxk/idxj-p1k-nonce.txt,/tmp/idxk/idxj-code1k.txt".into()
        })
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

#[test]
#[ignore = "GPU + pack; IDXp chained draft identity (lockf, release, --test-threads=1)"]
fn idxp_chain_identity() -> Result<()> {
    indexer_on();
    let n = env_usize("LLMH_IDXP_TOKENS", 96);
    let mut e = SpecMetalEngine::open(pack_path()?, 3)?;
    // (label, depth, adaptive script)
    let modes: Vec<(&str, usize, Option<Vec<usize>>)> = vec![
        ("k1", 1, None),
        ("k2", 2, None),
        ("k3", 3, None),
        ("script", 3, Some(vec![1, 2, 3, 2, 1, 1, 3, 3, 2])),
    ];
    let mut total = 0xcbf2_9ce4_8422_2325u64;
    for spec in prompts() {
        let (label, prompt) = load_prompt_path(&spec)?;
        for (mode, depth, script) in &modes {
            e.set_depth(*depth)?;
            e.set_adaptive_depth(script.is_some());
            let mut traces = Vec::new();
            for on in [true, false] {
                e.set_draft_chain(on);
                e.set_depth_script(script.clone());
                let (trace, chained) = generate(&mut e, &prompt, n, None, &mut |_, _| Ok(()))?;
                println!(
                    "IDXp ident prompt={label} mode={mode} chain={on} steps={} chained_steps={chained} acc={:?}/{:?} mtp_hash={:016x} trunk_hash={:016x}",
                    trace.step_lens.len(),
                    trace.accepted_by_depth,
                    trace.drafted_by_depth,
                    trace.mtp_hashes.last().copied().unwrap_or(0),
                    trace.trunk_hash
                );
                if on {
                    ensure!(
                        chained > trace.step_lens.len() / 2,
                        "{label}/{mode}: chained draft used in only {chained} steps"
                    );
                } else {
                    ensure!(
                        chained == 0,
                        "{label}/{mode}: chained steps with the chain off"
                    );
                }
                traces.push(trace);
            }
            let diverged = traces[0]
                .mtp_hashes
                .iter()
                .zip(&traces[1].mtp_hashes)
                .position(|(a, b)| a != b);
            ensure!(
                traces[0] == traces[1],
                "{label}/{mode}: chain on/off differ (first MTP cache divergence at step {diverged:?})"
            );
            for t in &traces[0].tokens {
                fnv(&mut total, &t.to_le_bytes());
            }
            fnv(&mut total, &traces[0].trunk_hash.to_le_bytes());
            fnv(
                &mut total,
                &traces[0]
                    .mtp_hashes
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
        }
    }
    e.set_depth_script(None);
    println!("IDXp ident total={total:016x} (on == off in every case)");
    Ok(())
}

#[test]
#[ignore = "GPU + pack; IDXp chained draft discard paths (lockf, release, --test-threads=1)"]
fn idxp_chain_discard_paths() -> Result<()> {
    indexer_on();
    let (_, prompt) = load_prompt_path("decode_1k")?;
    let n = 64;
    let mut e = SpecMetalEngine::open(pack_path()?, 2)?;
    e.set_adaptive_depth(false);
    let none = &mut |_: &mut SpecMetalEngine, _: usize| Ok(());

    e.set_draft_chain(false);
    let (reference, _) = generate(&mut e, &prompt, n, None, none)?;
    e.set_draft_chain(true);
    let (on, chained) = generate(&mut e, &prompt, n, None, none)?;
    ensure!(on == reference && chained > 0, "baseline on/off differ");

    // 1. Stop token in the middle of an accepted window: the draft committed
    //    for the next step is dropped by the next prefill.
    let stop_at = reference.tokens[n / 2];
    let pos = reference.tokens.iter().position(|&t| t == stop_at).unwrap();
    let t = std::time::Instant::now();
    let (stopped, _) = generate(&mut e, &prompt, n, Some(stop_at), none)?;
    ensure!(
        stopped.tokens[..] == reference.tokens[..=pos],
        "stop: tokens differ from the reference prefix"
    );
    println!(
        "IDXp discard case=stop tokens={} draft_pending_after_stop={} in {:.1} ms",
        stopped.tokens.len(),
        e.draft_pending(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let (after, _) = generate(&mut e, &prompt, n, None, none)?;
    ensure!(after == reference, "after stop + prefill: differ");

    // 2. Mid-run switches with a draft pending: chained verify off/on, draft
    //    chain off/on, history policy re-set, budget cut (k changes).
    for case in ["verify_off", "chain_off", "policy", "depth"] {
        let mut hook = |e: &mut SpecMetalEngine, step: usize| -> Result<()> {
            match (case, step % 4) {
                ("verify_off", 1) => e.trunk_mut().set_chained_verify(false)?,
                ("verify_off", 2) => e.trunk_mut().set_chained_verify(true)?,
                ("chain_off", 1) => e.set_draft_chain(false),
                ("chain_off", 2) => e.set_draft_chain(true),
                ("policy", 1) => {
                    let p = e.history_policy();
                    e.set_history_policy(p);
                }
                ("depth", 1) => e.set_depth(2)?,
                _ => {}
            }
            Ok(())
        };
        let t = std::time::Instant::now();
        let (got, chained) = generate(&mut e, &prompt, n, None, &mut hook)?;
        ensure!(got.tokens == reference.tokens, "case {case}: tokens differ");
        ensure!(
            got.trunk_hash == reference.trunk_hash,
            "case {case}: trunk state differs"
        );
        ensure!(
            got.mtp_hashes.last() == reference.mtp_hashes.last(),
            "case {case}: MTP cache differs"
        );
        println!(
            "IDXp discard case={case} chained={chained} discards={} in {:.1} ms",
            e.stats().idxp_discards,
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // 3. Drop the engine with a draft in flight (no hang, no crash).
    {
        let mut pol = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let logits = e.prefill(&prompt)?;
        let last = pol.sample_initial(&logits)?;
        pol.set_max_new_tokens(Some(1000));
        let toks = e.spec_step(last, &mut pol)?;
        let _ = e.spec_step(*toks.last().unwrap(), &mut pol)?;
        let t = std::time::Instant::now();
        drop(e);
        println!(
            "IDXp discard case=drop in {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let _ = t;
    let mut e = SpecMetalEngine::open(pack_path()?, 2)?;
    e.set_adaptive_depth(false);
    let (fresh, _) = generate(&mut e, &prompt, n, None, none)?;
    ensure!(fresh == reference, "fresh engine after drop: differ");
    println!("IDXp discard paths ok");
    Ok(())
}

/// Paired A/B (IDXo method) in blocks of 5 steps per variant; only steps 2-5
/// of each block count (steady state: A = uses the chained draft and
/// chains the next, B = neither). Ratio between the same position of
/// neighbouring A and B blocks with the same number of drafts.
#[test]
#[ignore = "GPU + pack; IDXp paired spec A/B (lockf, release, --test-threads=1)"]
fn idxp_spec_paired() -> Result<()> {
    use std::collections::BTreeMap;
    use std::io::Write;
    indexer_on();
    let reps = env_usize("LLMH_IDXP_REPS", 6);
    let tokens = env_usize("LLMH_IDXP_TOKENS", 96);
    let depth = env_usize("LLMH_IDXP_DEPTH", 1);
    let adaptive = std::env::var("LLMH_IDXP_ADAPTIVE").as_deref() == Ok("1");
    let aa = std::env::var_os("LLMH_IDXP_AA").is_some();
    let spec = std::env::var("LLMH_IDXP_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let out = std::env::var("LLMH_IDXP_OUT").unwrap_or_else(|_| "/tmp/idxp/paired.csv".into());
    let (label, prompt) = load_prompt_path(&spec)?;
    let max_depth = if adaptive { depth.max(2) } else { depth };
    let mut e = SpecMetalEngine::open(pack_path()?, max_depth)?;
    e.set_adaptive_depth(adaptive);
    let mut csv = fs::File::create(&out)?;
    writeln!(
        csv,
        "rep,step,variant,block_pos,chained,drafted,emitted,ms,draft_gpu_ms,verify_gpu_ms"
    )?;
    const BLOCK: usize = 5;
    let mut ratios: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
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
        // (block, block_pos) -> (variant, drafted, ms) of the last block
        let mut prev_block: HashMap<usize, (usize, usize, f64)> = HashMap::new();
        let variant = |s: usize| ((s / BLOCK) + rep) % 2;
        while out_toks.len() < tokens {
            let v = variant(step_idx);
            let pos = step_idx % BLOCK;
            // The draft of step s+1 is chained during step s.
            let next_on = aa || variant(step_idx + 1) == 0;
            e.set_draft_chain(next_on);
            pol.set_max_new_tokens(Some(tokens - out_toks.len()));
            let before = e.stats().clone();
            let t = std::time::Instant::now();
            let toks = e.spec_step(last, &mut pol)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let st = e.stats();
            let drafted = st.drafted - before.drafted;
            let chained = st.idxp_chained_steps - before.idxp_chained_steps;
            let dg = (st.draft_gpu_s - before.draft_gpu_s) * 1e3;
            let vg = (st.verify_gpu_s - before.verify_gpu_s) * 1e3;
            ensure!(!toks.is_empty(), "spec_step vazio");
            writeln!(
                csv,
                "{rep},{step_idx},{v},{pos},{chained},{drafted},{},{ms:.4},{dg:.4},{vg:.4}",
                toks.len()
            )?;
            if rep > 0 && pos > 0 {
                wall[v] += ms;
                emitted[v] += toks.len();
                steps[v] += 1;
                per_k.entry((v, drafted)).or_default().push(ms);
                if let Some(&(pv, pd, pms)) = prev_block.get(&pos)
                    && pv != v
                    && pd == drafted
                {
                    let (a, b) = if pv == 0 { (pms, ms) } else { (ms, pms) };
                    ratios.entry(drafted).or_default().push(a / b);
                }
                prev_block.insert(pos, (v, drafted, ms));
            }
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
        "IDXp paired prompt={label} reps={reps} tokens={tokens} depth={depth} adaptive={adaptive} aa={aa} out={out}"
    );
    for ((v, k), ms) in &per_k {
        println!(
            "IDXp paired variant={} drafted={k} n={} step_ms_p50={:.3}",
            if *v == 0 { "A" } else { "B" },
            ms.len(),
            median(ms)
        );
    }
    for (k, r) in &ratios {
        println!(
            "IDXp paired drafted={k} pairs={} step_ratio_A/B_p50={:.4}",
            r.len(),
            median(r)
        );
    }
    let all: Vec<f64> = ratios.values().flatten().copied().collect();
    let mpt = |v: usize| wall[v] / emitted[v].max(1) as f64;
    println!(
        "IDXp paired all pairs={} ratio_p50={:.4} | A ms/token={:.3} ({} steps) B ms/token={:.3} ({} steps) | ms/token A/B={:.4} tokens_equal={tokens_equal}",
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
