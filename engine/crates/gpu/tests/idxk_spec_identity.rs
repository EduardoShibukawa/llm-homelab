//! IDXk — identidade e decomposição do loop especulativo greedy.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxk_spec_identity \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//! `spec_greedy_identity`: para cada prompt de `LLMH_IDXK_PROMPTS` (nomes em
//! prompts/ ou caminhos absolutos) e cada profundidade fixa de
//! `LLMH_IDXK_DEPTHS` (padrão `1,2`, adaptativo desligado), gera
//! `LLMH_IDXK_TOKENS` tokens greedy e imprime um hash FNV dos tokens, das
//! contagens de aceite e do estado final do trunk (GDN + KV). Rode com o
//! binário base e o novo: os hashes devem ser iguais (mudança só de custo).
//!
//! `spec_step_decomposition`: tok/s de parede e ms/passo decompostos
//! (draft parede/GPU, verify parede/GPU, aceite, commit) com a configuração
//! de produção (adaptativo), `LLMH_IDXK_REPS` repetições por prompt.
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

/// Decode especulativo por profundidade: tok/s de parede in-process, aceite

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn generate(
    engine: &mut SpecMetalEngine,
    prompt: &[u32],
    depth: usize,
    n: usize,
) -> Result<(Vec<u32>, f64, gpu::spec::SpecStats)> {
    engine.set_depth(depth)?;
    let logits = engine.prefill(prompt)?;
    engine.reset_stats();
    let mut policy = SamplerTokenPolicy::greedy(prompt, BTreeSet::new())?;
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
}

fn prompts() -> Vec<String> {
    std::env::var("LLMH_IDXK_PROMPTS")
        .unwrap_or_else(|_| {
            "decode_1k,/tmp/idxk/idxj-p1k-nonce.txt,/tmp/idxk/idxj-code1k.txt".into()
        })
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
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

#[test]
#[ignore = "GPU + pack; IDXk identity (lockf, release, --test-threads=1)"]
fn spec_greedy_identity() -> Result<()> {
    indexer_on();
    let depths: Vec<usize> = std::env::var("LLMH_IDXK_DEPTHS")
        .unwrap_or_else(|_| "1,2".into())
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    let n = env_usize("LLMH_IDXK_TOKENS", 160);
    let mut engine = SpecMetalEngine::open(pack_path()?, 2)?;
    engine.set_adaptive_depth(false);
    let mut total = 0xcbf2_9ce4_8422_2325u64;
    for spec in prompts() {
        let (label, prompt) = load_prompt_path(&spec)?;
        for &d in &depths {
            let (toks, _, s) = generate(&mut engine, &prompt, d, n)?;
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for t in &toks {
                fnv(&mut h, &t.to_le_bytes());
            }
            for v in s.accepted_by_depth.iter().chain(&s.drafted_by_depth) {
                fnv(&mut h, &(*v as u64).to_le_bytes());
            }
            let mut hs = 0xcbf2_9ce4_8422_2325u64;
            for snap in engine.trunk().v12_state_snapshot() {
                for t in &snap.tensors {
                    for x in t {
                        fnv(&mut hs, &x.to_bits().to_le_bytes());
                    }
                }
            }
            fnv(&mut total, &h.to_le_bytes());
            fnv(&mut total, &hs.to_le_bytes());
            println!(
                "IDXk ident prompt={label} depth={d} steps={} rollbacks={} acc={:?}/{:?} tokens_hash={h:016x} state_hash={hs:016x}",
                s.steps, s.rollbacks, s.accepted_by_depth, s.drafted_by_depth
            );
        }
    }
    println!("IDXk ident total={total:016x}");
    // The expected hash only covers the default configuration (prompts, depths
    // and token count). Any LLMH_IDXK_* override skips the comparison.
    //
    // To update it: only after a change that is *meant* to alter greedy
    // output or trunk state (new pack, kernel math, sampling). Run this test on
    // the base commit and on the new tree with the defaults, check that the
    // base still prints the old constant, then copy the new tree's
    // `IDXk ident total=` value here and record both in the slice report.
    let overridden = ["LLMH_IDXK_PROMPTS", "LLMH_IDXK_DEPTHS", "LLMH_IDXK_TOKENS"]
        .iter()
        .any(|k| std::env::var_os(k).is_some());
    if overridden {
        println!("IDXk ident: LLMH_IDXK_* override set, expected-hash check skipped");
    } else {
        // IDXm: o prefill em lote com indexer mudou de numérica (projeções
        // `qmm` da V12, atenção densa da V12 até 2.048 chaves, chunk único até
        // 1.151 linhas). Com `LLMH_IDXM_LEGACY_QSA=1` o prefill volta ao
        // caminho pré-IDXm e o hash tem de ser o antigo: isso prova que
        // decode/verify/spec continuam bit-idênticos.
        //
        // IDXr2: chunk 2048 por padrão (decisão do owner 2026-12-18). O
        // caminho legado faz prefill em chunks de `prefill_chunk()` linhas, então
        // o hash legado depende do chunk efetivo: 2048 (padrão) ou 1024
        // (`LLMH_IDXR_CHUNK=0` ou `LLMH_PREFILL_CHUNK=1024`). O hash padrão
        // é o mesmo nos dois chunks (medido na IDXr).
        let legacy = matches!(std::env::var("LLMH_IDXM_LEGACY_QSA").as_deref(), Ok("1"));
        let chunk = gpu::prefill::prefill_chunk();
        let expected = match (legacy, chunk) {
            (false, _) => EXPECTED_IDENTITY_TOTAL,
            (true, gpu::prefill::PREFILL_CHUNK) => EXPECTED_IDENTITY_TOTAL_PRE_IDXM_CHUNK1024,
            (true, _) => EXPECTED_IDENTITY_TOTAL_PRE_IDXM,
        };
        anyhow::ensure!(
            total == expected,
            "greedy identity hash changed: got {total:016x}, expected {expected:016x} (legacy_qsa={legacy}, chunk={chunk})"
        );
    }
    Ok(())
}

/// `spec_greedy_identity` total for the default configuration since IDXm
/// (new batched prefill with the indexer; decode/spec unchanged).
const EXPECTED_IDENTITY_TOTAL: u64 = 0xf3fd_f743_21a7_9fb7;

/// Total with `LLMH_IDXM_LEGACY_QSA=1` and the default 2048-row prefill chunk.
/// IDXr2: chunk 2048 por padrão (decisão do owner 2026-12-18); was
/// `56e71f8c2d52a7a1` with the 1024 chunk (measured in IDXr with
/// `LLMH_IDXR_CHUNK=1`: `78efbe36f8e3ef38`).
const EXPECTED_IDENTITY_TOTAL_PRE_IDXM: u64 = 0x78ef_be36_f8e3_ef38;

/// Total before IDXm, measured on `judge-IDXij` (641e117) and IDXk (deferred
/// rollback, both modes); required with `LLMH_IDXM_LEGACY_QSA=1` and the 1024
/// chunk (`LLMH_IDXR_CHUNK=0`).
const EXPECTED_IDENTITY_TOTAL_PRE_IDXM_CHUNK1024: u64 = 0x56e7_1f8c_2d52_a7a1;

#[test]
#[ignore = "GPU + pack; IDXk step decomposition (lockf, release, --test-threads=1)"]
fn spec_step_decomposition() -> Result<()> {
    indexer_on();
    let n = env_usize("LLMH_IDXK_TOKENS", 128);
    let reps = env_usize("LLMH_IDXK_REPS", 3);
    let mut engine = SpecMetalEngine::open(pack_path()?, 2)?;
    for spec in prompts() {
        let (label, prompt) = load_prompt_path(&spec)?;
        // Warm-up (sidecar pages, pipelines).
        generate(&mut engine, &prompt, 2, 32)?;
        for rep in 0..reps {
            let (_, tps, s) = generate(&mut engine, &prompt, 2, n)?;
            let st = s.steps.max(1) as f64;
            let ms = |x: f64| x * 1e3 / st;
            let step = ms(s.total_step_s);
            println!(
                "IDXk decomp prompt={label} rep={rep} tok/s={tps:.2} tokens/step={:.3} acc={:?}/{:?} ms/step total={step:.2} draft={:.2} (gpu {:.2}) verify={:.2} (gpu {:.2}) accept={:.3} commit={:.3} hist={:.3} other={:.2} ms/token={:.2} non_gpu/step={:.2}",
                s.tokens_per_step(),
                s.accepted_by_depth,
                s.drafted_by_depth,
                ms(s.draft_s),
                ms(s.draft_gpu_s),
                ms(s.verify_s),
                ms(s.verify_gpu_s),
                ms(s.accept_host_s),
                ms(s.commit_rollback_s),
                ms(s.mtp_update_history_s),
                step - ms(s.draft_s)
                    - ms(s.verify_s)
                    - ms(s.accept_host_s)
                    - ms(s.commit_rollback_s)
                    - ms(s.mtp_update_history_s),
                step / s.tokens_per_step(),
                step - ms(s.draft_gpu_s) - ms(s.verify_gpu_s),
            );
        }
    }
    Ok(())
}
