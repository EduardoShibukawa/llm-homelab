//! IDXm2 — decode/verify depois do prefill em lote novo × legado, no mesmo
//! processo e no mesmo binário (A/B alternado).
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock env LLMH_KV_CAP=32768 cargo test --release -p gpu \
//!     --test idxm2_decode_ab -- --ignored --nocapture --test-threads=1
//! ```
//! Não muda nenhuma matemática: abre dois `SpecMetalEngine` (A = padrão,
//! B = `LLMH_IDXM_LEGACY_QSA=1`, lido na abertura) e alterna A/B por rodada.
//! Por rodada e motor: prefill em lote do prompt, `LLMH_IDXM2_TOKENS` passos
//! de decode M=1 greedy (GPU ms por posição), novo prefill e laço
//! especulativo greedy por profundidade fixa (`LLMH_IDXM2_DEPTHS`, padrão `1,2`; adaptativo
//! desligado salvo `LLMH_IDXM2_ADAPTIVE=1`), registrando verify GPU, draft GPU e
//! rascunhos por passo. CSV em `LLMH_IDXM2_OUT`. Prompt: `LLMH_IDXM2_PROMPT`
//! (padrão `decode_1k`). Rodadas: `LLMH_IDXM2_REPS` (padrão 4).
//! `LLMH_IDXM2_WARM_A`/`_B`: prefills extras descartados antes de cada prefill
//! medido (controle de DVFS: a GPU fica ocupada mais tempo antes do decode).
//! A semeadura MTP (`LLMH_IDXM_MTP_SEED_PLAN`) é global por processo e o cache
//! semeado é bit-idêntico entre os modos (IDXm §7.2); aqui fica no padrão.
#![cfg(target_os = "macos")]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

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

fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn fnv(acc: u64, x: u32) -> u64 {
    let mut h = acc;
    for b in x.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

struct Side {
    name: &'static str,
    /// Prefills extras (descartados) antes de cada prefill medido: controle de
    /// DVFS (GPU ocupada por mais tempo antes do decode, estado idêntico).
    warm_prefills: usize,
    engine: SpecMetalEngine,
    decode_gpu: Vec<f64>,
    /// (profundidade, rascunhos no passo) → verify GPU ms.
    verify_gpu: BTreeMap<(usize, usize), Vec<f64>>,
    /// profundidade → draft GPU ms, passos, rascunhos, emitidos.
    draft_gpu: BTreeMap<usize, Vec<f64>>,
    counts: BTreeMap<usize, (usize, usize, usize)>,
    hash_decode: Option<u64>,
    hash_spec: BTreeMap<usize, u64>,
}

fn open_side(name: &'static str, legacy: bool, depth: usize, adaptive: bool) -> Result<Side> {
    // SAFETY: single-threaded test; o modo é lido na abertura do motor.
    unsafe {
        if legacy {
            std::env::set_var("LLMH_IDXM_LEGACY_QSA", "1");
        } else {
            std::env::remove_var("LLMH_IDXM_LEGACY_QSA");
        }
    }
    let mut engine = SpecMetalEngine::open(pack_path()?, depth)?;
    engine.set_adaptive_depth(adaptive);
    // SAFETY: invariants upheld by caller; see surrounding context.
    unsafe { std::env::remove_var("LLMH_IDXM_LEGACY_QSA") };
    Ok(Side {
        name,
        warm_prefills: 0,
        engine,
        decode_gpu: Vec::new(),
        verify_gpu: BTreeMap::new(),
        draft_gpu: BTreeMap::new(),
        counts: BTreeMap::new(),
        hash_decode: None,
        hash_spec: BTreeMap::new(),
    })
}

fn run_side(
    side: &mut Side,
    rep: usize,
    prompt: &[u32],
    tokens: usize,
    depths: &[usize],
    csv: &mut fs::File,
) -> Result<()> {
    let name = side.name;
    // 1) decode M=1 depois do prefill em lote (estado do tronco pós-prefill).
    for _ in 0..side.warm_prefills {
        side.engine.prefill(prompt)?;
    }
    let logits = side.engine.prefill(prompt)?;
    ensure!(side.engine.batched_prefill(), "prefill em lote desligado");
    let mut tok = argmax(&logits);
    let mut h = fnv(0xcbf2_9ce4_8422_2325, tok);
    for pos in 0..tokens {
        let trunk = side.engine.trunk_mut();
        let logits = trunk.decode(tok)?;
        let gpu = trunk.last_gpu_seconds().unwrap_or(f64::NAN) * 1e3;
        writeln!(
            csv,
            "{:.3},{name},{rep},decode,0,{pos},1,{gpu:.4},0,1",
            unix_ms()
        )?;
        side.decode_gpu.push(gpu);
        tok = argmax(&logits);
        h = fnv(h, tok);
    }
    match side.hash_decode {
        None => side.hash_decode = Some(h),
        Some(prev) => ensure!(
            prev == h,
            "{name}: decode M=1 não determinístico entre rodadas"
        ),
    }
    // 2) laço especulativo greedy depois de um novo prefill em lote, por profundidade.
    for &depth in depths {
        side.engine.set_depth(depth)?;
        for _ in 0..side.warm_prefills {
            side.engine.prefill(prompt)?;
        }
        let logits = side.engine.prefill(prompt)?;
        side.engine.reset_stats();
        let mut policy = SamplerTokenPolicy::greedy(prompt, BTreeSet::new())?;
        let mut last = policy.sample_initial(&logits)?;
        let mut h = fnv(0xcbf2_9ce4_8422_2325, last);
        let mut produced = 1usize;
        while produced < tokens {
            policy.set_max_new_tokens(Some(tokens - produced));
            let before = side.engine.stats().clone();
            let stamp = unix_ms();
            let toks = side.engine.spec_step(last, &mut policy)?;
            ensure!(!toks.is_empty(), "spec_step vazio");
            let s = side.engine.stats();
            let drafted = s.drafted - before.drafted;
            let v = (s.verify_gpu_s - before.verify_gpu_s) * 1e3;
            let d = (s.draft_gpu_s - before.draft_gpu_s) * 1e3;
            let fallback = s.fallback_ar_steps - before.fallback_ar_steps;
            writeln!(
                csv,
                "{stamp:.3},{name},{rep},spec,{depth},{produced},{drafted},{v:.4},{d:.4},{}",
                toks.len()
            )?;
            if fallback == 0 && v > 0.0 {
                side.verify_gpu.entry((depth, drafted)).or_default().push(v);
            }
            if d > 0.0 {
                side.draft_gpu.entry(depth).or_default().push(d);
            }
            let c = side.counts.entry(depth).or_default();
            c.0 += 1;
            c.1 += drafted;
            c.2 += toks.len();
            for &t in &toks {
                h = fnv(h, t);
            }
            produced += toks.len();
            last = *toks.last().unwrap();
        }
        match side.hash_spec.get(&depth) {
            None => {
                side.hash_spec.insert(depth, h);
            }
            Some(&prev) => ensure!(
                prev == h,
                "{name}: laço especulativo depth={depth} não determinístico entre rodadas"
            ),
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU + pack; IDXm2 A/B decode pós-prefill (lockf, release, --test-threads=1)"]
fn decode_ab() -> Result<()> {
    indexer_on();
    let reps = env_usize("LLMH_IDXM2_REPS", 4);
    let tokens = env_usize("LLMH_IDXM2_TOKENS", 64);
    let depths: Vec<usize> = std::env::var("LLMH_IDXM2_DEPTHS")
        .unwrap_or_else(|_| "1,2".into())
        .split(',')
        .map(|x| x.trim().parse().context("LLMH_IDXM2_DEPTHS"))
        .collect::<Result<_>>()?;
    let depth = *depths.iter().max().context("LLMH_IDXM2_DEPTHS vazio")?;
    let adaptive = matches!(std::env::var("LLMH_IDXM2_ADAPTIVE").as_deref(), Ok("1"));
    let prompt_spec = std::env::var("LLMH_IDXM2_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let out = std::env::var("LLMH_IDXM2_OUT").unwrap_or_else(|_| "/tmp/idxm2/inproc.csv".into());
    let (label, prompt) = load_prompt_path(&prompt_spec)?;
    let mut a = open_side("A", false, depth, adaptive)?;
    let mut b = open_side("B", true, depth, adaptive)?;
    a.warm_prefills = env_usize("LLMH_IDXM2_WARM_A", 0);
    b.warm_prefills = env_usize("LLMH_IDXM2_WARM_B", 0);
    let mut csv = fs::File::create(&out).with_context(|| format!("create {out}"))?;
    writeln!(
        csv,
        "unix_ms,side,rep,kind,depth,pos,drafted,verify_or_decode_gpu_ms,draft_gpu_ms,emitted"
    )?;
    // Aquecimento de uma rodada por lado (descartado do resumo, fica no CSV como rep 0).
    for rep in 0..=reps {
        let order: [&mut Side; 2] = if rep % 2 == 0 {
            [&mut a, &mut b]
        } else {
            [&mut b, &mut a]
        };
        for side in order {
            if rep == 0 {
                run_side(side, rep, &prompt, tokens, &depths, &mut csv)?;
                side.decode_gpu.clear();
                side.draft_gpu.clear();
                side.verify_gpu.clear();
                side.counts.clear();
            } else {
                run_side(side, rep, &prompt, tokens, &depths, &mut csv)?;
            }
        }
    }
    println!(
        "IDXm2 decode_ab prompt={label} tokens_prompt={} reps={reps} tokens={tokens} depth={depth} adaptive={adaptive} warm_a={} warm_b={} out={out}",
        prompt.len(),
        a.warm_prefills,
        b.warm_prefills
    );
    for s in [&a, &b] {
        println!(
            "IDXm2 side={} decode_gpu_p50={:.3} n={} hash_decode={:016x}",
            s.name,
            median(&s.decode_gpu),
            s.decode_gpu.len(),
            s.hash_decode.unwrap_or(0)
        );
        for (&d, &(steps, drafted, emitted)) in &s.counts {
            let vb: Vec<String> = s
                .verify_gpu
                .iter()
                .filter(|((dd, _), _)| *dd == d)
                .map(|((_, k), v)| format!("k{k}:n={} p50={:.3}", v.len(), median(v)))
                .collect();
            println!(
                "IDXm2 side={} depth={d} verify_gpu_by_drafted {} | draft_gpu_p50={:.3} | steps={steps} drafted/steps={:.3} tokens/step={:.3} | hash_spec={:016x}",
                s.name,
                vb.join(" "),
                median(s.draft_gpu.get(&d).map(|v| v.as_slice()).unwrap_or(&[])),
                drafted as f64 / steps.max(1) as f64,
                emitted as f64 / steps.max(1) as f64,
                s.hash_spec.get(&d).copied().unwrap_or(0),
            );
        }
    }
    Ok(())
}

/// Passos pareados: os dois motores fazem o prefill e depois alternam passo a
/// passo (A, B, A, B, …), de modo que cada par roda no mesmo estado de DVFS.
/// `forced`: decode M=1 com a MESMA sequência de tokens nos dois (trabalho de
/// MoE idêntico; só muda o estado KV/indexer pós-prefill). Depois, laço
/// especulativo greedy (conteúdo próprio de cada lado) também intercalado por
/// passo. Imprime a mediana da razão A/B por par.
#[test]
#[ignore = "GPU + pack; IDXm2 A/B pareado por passo (lockf, release, --test-threads=1)"]
fn decode_paired() -> Result<()> {
    indexer_on();
    let reps = env_usize("LLMH_IDXM2_REPS", 4);
    let tokens = env_usize("LLMH_IDXM2_TOKENS", 64);
    let depth = env_usize("LLMH_IDXM2_DEPTH", 2);
    let prompt_spec = std::env::var("LLMH_IDXM2_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let out = std::env::var("LLMH_IDXM2_OUT").unwrap_or_else(|_| "/tmp/idxm2/paired.csv".into());
    let (label, prompt) = load_prompt_path(&prompt_spec)?;
    ensure!(prompt.len() > tokens + 8, "prompt curto");
    let mut a = open_side("A", false, depth, false)?;
    // `LLMH_IDXM2_B_ENV="K=V,K=V"`: ambiente do lado B na abertura (padrão:
    // `LLMH_IDXM_LEGACY_QSA=1`). Ex.: `LLMH_IDXM2_INDEXER_STEP_ROWS=1024`.
    let b_env =
        std::env::var("LLMH_IDXM2_B_ENV").unwrap_or_else(|_| "LLMH_IDXM_LEGACY_QSA=1".into());
    let kvs: Vec<(String, String)> = b_env
        .split(',')
        .filter(|kv| !kv.trim().is_empty())
        .map(|kv| {
            let (k, v) = kv
                .split_once('=')
                .context("LLMH_IDXM2_B_ENV: esperado K=V")?;
            Ok((k.trim().to_string(), v.trim().to_string()))
        })
        .collect::<Result<_>>()?;
    // SAFETY: single-threaded test; lido na abertura do motor.
    for (k, v) in &kvs {
        // SAFETY: serialized test/process context; no concurrent env mutation.
        unsafe { std::env::set_var(k, v) };
    }
    let mut b = open_side("B", b_env.contains("LLMH_IDXM_LEGACY_QSA=1"), depth, false)?;
    for (k, _) in &kvs {
        // SAFETY: invariants upheld by caller; see surrounding context.
        unsafe { std::env::remove_var(k) };
    }
    println!("IDXm2 decode_paired B_ENV={b_env}");
    let mut csv = fs::File::create(&out).with_context(|| format!("create {out}"))?;
    writeln!(csv, "unix_ms,rep,kind,pos,drafted_a,drafted_b,a_ms,b_ms")?;
    // Tokens forçados: um trecho do próprio prompt (ids válidos, idênticos nos dois lados).
    let forced: Vec<u32> = prompt[prompt.len() / 2..prompt.len() / 2 + tokens].to_vec();
    let mut ratio_forced = Vec::new();
    let mut ratio_greedy = Vec::new();
    let mut ratio_spec: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let (mut fa, mut fb, mut ga, mut gb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut spec_ms: BTreeMap<(char, usize), Vec<f64>> = BTreeMap::new();
    for rep in 0..=reps {
        let swap = rep % 2 == 1;
        // 1) decode M=1 forçado, pareado.
        for (kind, use_forced) in [("forced", true), ("greedy", false)] {
            let la = a.engine.prefill(&prompt)?;
            let lb = b.engine.prefill(&prompt)?;
            let (mut ta, mut tb) = (argmax(&la), argmax(&lb));
            if use_forced {
                ta = forced[0];
                tb = forced[0];
            }
            for pos in 0..tokens {
                let step = |side: &mut Side, tok: u32| -> Result<(f64, u32)> {
                    let trunk = side.engine.trunk_mut();
                    let logits = trunk.decode(tok)?;
                    Ok((
                        trunk.last_gpu_seconds().unwrap_or(f64::NAN) * 1e3,
                        argmax(&logits),
                    ))
                };
                let stamp = unix_ms();
                let ((ma, na), (mb, nb)) = if swap {
                    let rb = step(&mut b, tb)?;
                    (step(&mut a, ta)?, rb)
                } else {
                    let ra = step(&mut a, ta)?;
                    (ra, step(&mut b, tb)?)
                };
                writeln!(csv, "{stamp:.3},{rep},{kind},{pos},1,1,{ma:.4},{mb:.4}")?;
                if use_forced {
                    let next = forced[(pos + 1).min(tokens - 1)];
                    ta = next;
                    tb = next;
                } else {
                    ta = na;
                    tb = nb;
                }
                if rep > 0 {
                    if use_forced {
                        ratio_forced.push(ma / mb);
                        fa.push(ma);
                        fb.push(mb);
                    } else {
                        ratio_greedy.push(ma / mb);
                        ga.push(ma);
                        gb.push(mb);
                    }
                }
            }
        }
        // 2) laço especulativo intercalado por passo, profundidade fixa.
        let la = a.engine.prefill(&prompt)?;
        let lb = b.engine.prefill(&prompt)?;
        a.engine.reset_stats();
        b.engine.reset_stats();
        let mut pa = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut pb = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut last_a = pa.sample_initial(&la)?;
        let mut last_b = pb.sample_initial(&lb)?;
        let (mut prod_a, mut prod_b) = (1usize, 1usize);
        let mut pos = 0usize;
        while prod_a < tokens && prod_b < tokens {
            let step = |side: &mut Side,
                        pol: &mut SamplerTokenPolicy,
                        last: u32,
                        prod: usize|
             -> Result<(f64, usize, Vec<u32>)> {
                pol.set_max_new_tokens(Some(tokens - prod));
                let before = side.engine.stats().clone();
                let toks = side.engine.spec_step(last, pol)?;
                let s = side.engine.stats();
                let fallback = s.fallback_ar_steps - before.fallback_ar_steps;
                let v = (s.verify_gpu_s - before.verify_gpu_s) * 1e3;
                let d = if fallback == 0 {
                    s.drafted - before.drafted
                } else {
                    usize::MAX
                };
                Ok((v, d, toks))
            };
            let stamp = unix_ms();
            let ((va, da, xa), (vb, db, xb)) = if swap {
                let rb = step(&mut b, &mut pb, last_b, prod_b)?;
                (step(&mut a, &mut pa, last_a, prod_a)?, rb)
            } else {
                let ra = step(&mut a, &mut pa, last_a, prod_a)?;
                (ra, step(&mut b, &mut pb, last_b, prod_b)?)
            };
            ensure!(!xa.is_empty() && !xb.is_empty(), "spec_step vazio");
            writeln!(
                csv,
                "{stamp:.3},{rep},spec,{pos},{},{},{va:.4},{vb:.4}",
                da as isize, db as isize
            )?;
            if rep > 0 && da == db && da != usize::MAX && va > 0.0 && vb > 0.0 {
                ratio_spec.entry(da).or_default().push(va / vb);
                spec_ms.entry(('A', da)).or_default().push(va);
                spec_ms.entry(('B', da)).or_default().push(vb);
            }
            prod_a += xa.len();
            prod_b += xb.len();
            last_a = *xa.last().unwrap();
            last_b = *xb.last().unwrap();
            pos += 1;
        }
    }
    println!(
        "IDXm2 decode_paired prompt={label} tokens_prompt={} reps={reps} tokens={tokens} depth={depth} out={out}",
        prompt.len()
    );
    println!(
        "IDXm2 paired forced  n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
        ratio_forced.len(),
        median(&fa),
        median(&fb),
        median(&ratio_forced)
    );
    println!(
        "IDXm2 paired greedy  n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
        ratio_greedy.len(),
        median(&ga),
        median(&gb),
        median(&ratio_greedy)
    );
    for (k, r) in &ratio_spec {
        println!(
            "IDXm2 paired verify drafted={k} n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
            r.len(),
            median(spec_ms.get(&('A', *k)).map(|v| v.as_slice()).unwrap_or(&[])),
            median(spec_ms.get(&('B', *k)).map(|v| v.as_slice()).unwrap_or(&[])),
            median(r)
        );
    }
    Ok(())
}
