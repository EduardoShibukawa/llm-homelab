//! IDXq — A/B de prefill no mesmo processo com pausa de resfriamento.
//!
//! `idxq_prefill_ab`: como `idxn_prefill_ab` (ABBA por rodada, impressão
//! digital bit a bit de logits, hidden final, estado GDN/KV e cache do
//! indexer), com:
//! - `LLMH_IDXQ_COOL_S`: pausa (s) antes de cada prefill medido, para medir
//!   numa janela fria (o M3 Max cai de ~1370 para ~1130 MHz em ~40 s de carga);
//! - carimbo `unix_ms` de início/fim de cada prefill (casar com o gpufreq);
//! - variante `PIPE=0|1` liga/desliga o prefill encadeado da IDXp
//!   (`MetalEngine::set_prefill_pipeline`); os demais itens viram variáveis de
//!   ambiente (`LLMH_IDXN_KERNELS=none;...`).
//!
//! ```text
//! LLMH_IDXQ_A="PIPE=0" LLMH_IDXQ_B="PIPE=1" LLMH_IDXQ_PROMPTS=prefill_8k LLMH_IDXQ_ROUNDS=3 LLMH_IDXQ_COOL_S=45 \
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxq_prefill \
//!     idxq_prefill_ab -- --ignored --nocapture --test-threads=1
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

fn apply_variant_engine(engine: &mut MetalEngine, spec: &str) {
    for item in spec.split(';').filter(|s| !s.trim().is_empty()) {
        let (k, v) = item.split_once('=').expect("variante: VAR=valor;...");
        if k.trim() == "PIPE" {
            engine.set_prefill_pipeline(v.trim() == "1");
        } else {
            set_env(k.trim(), v.trim());
        }
    }
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxq_prefill_ab() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXQ_PROMPTS")
        .unwrap_or_else(|_| "prefill_8k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let rounds: usize = std::env::var("LLMH_IDXQ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let cool: f64 = std::env::var("LLMH_IDXQ_COOL_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let var_a = std::env::var("LLMH_IDXQ_A").unwrap_or_else(|_| "PIPE=0".into());
    let var_b = std::env::var("LLMH_IDXQ_B").unwrap_or_else(|_| "PIPE=1".into());
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    let mut rows = Vec::new();
    let mut all_identical = true;
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        apply_variant_engine(&mut engine, &var_b);
        engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        gpu::prefill::idxn::take_chunk_gpu();
        let mut per: [Vec<(f64, f64, u128, u128)>; 2] = [Vec::new(), Vec::new()];
        let mut prints: [Option<(u64, u64)>; 2] = [None, None];
        for round in 0..rounds {
            let order: [usize; 2] = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for which in order {
                apply_variant_engine(&mut engine, if which == 0 { &var_a } else { &var_b });
                if cool > 0.0 {
                    std::thread::sleep(std::time::Duration::from_secs_f64(cool));
                }
                let t0 = unix_ms();
                let started = Instant::now();
                let (logits, _) = engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
                let wall = started.elapsed().as_secs_f64();
                let t1 = unix_ms();
                let chunks = gpu::prefill::idxn::take_chunk_gpu();
                let gpu_total: f64 = chunks.iter().sum();
                let fp = fingerprint(&engine, &logits);
                if let Some(prev) = prints[which] {
                    ensure!(prev == fp, "{name}: variante {which} não determinística");
                }
                prints[which] = Some(fp);
                println!(
                    "IDXq ab prompt={name} tokens={} round={round} variant={} t0={t0} t1={t1} wall={wall:.3}s gpu={gpu_total:.3}s chunks={:?} fp={:016x}/{:016x}",
                    ids.len(),
                    if which == 0 { "A" } else { "B" },
                    chunks
                        .iter()
                        .map(|c| (c * 1e3).round() as i64)
                        .collect::<Vec<_>>(),
                    fp.0,
                    fp.1
                );
                per[which].push((wall, gpu_total, t0, t1));
            }
        }
        let identical = prints[0] == prints[1];
        all_identical &= identical;
        let med = |w: usize, f: &dyn Fn(&(f64, f64, u128, u128)) -> f64| {
            median(per[w].iter().map(f).collect())
        };
        let (wa, wb) = (med(0, &|r| r.0), med(1, &|r| r.0));
        let (ga, gb) = (med(0, &|r| r.1), med(1, &|r| r.1));
        let row = serde_json::json!({
            "prompt": name, "tokens": ids.len(), "variant_a": var_a, "variant_b": var_b,
            "rounds": rounds, "cool_s": cool,
            "runs_a": per[0].iter().map(|r| serde_json::json!({"wall_s": r.0, "gpu_s": r.1, "t0_ms": r.2 as u64, "t1_ms": r.3 as u64})).collect::<Vec<_>>(),
            "runs_b": per[1].iter().map(|r| serde_json::json!({"wall_s": r.0, "gpu_s": r.1, "t0_ms": r.2 as u64, "t1_ms": r.3 as u64})).collect::<Vec<_>>(),
            "median_wall_a_s": wa, "median_wall_b_s": wb, "median_gpu_a_s": ga, "median_gpu_b_s": gb,
            "ratio_wall_b_over_a": wb / wa, "ratio_gpu_b_over_a": gb / ga,
            "fingerprint_a": prints[0].map(|p| format!("{:016x}/{:016x}", p.0, p.1)),
            "fingerprint_b": prints[1].map(|p| format!("{:016x}/{:016x}", p.0, p.1)),
            "bit_identical": identical,
        });
        println!("IDXq ab summary {row}");
        rows.push(row);
    }
    if let Ok(out) = std::env::var("LLMH_IDXQ_OUT") {
        fs::write(
            &out,
            serde_json::to_string_pretty(
                &serde_json::json!({"test": "IDXq.prefill_ab", "rows": rows}),
            )?,
        )?;
    }
    ensure!(all_identical, "variantes A/B não são bit a bit iguais");
    Ok(())
}

fn top2(logits: &[f32]) -> (u32, f32, f32) {
    let mut best = (0u32, f32::NEG_INFINITY);
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best.1 {
            second = best.1;
            best = (i as u32, v);
        } else if v > second {
            second = v;
        }
    }
    (best.0, best.1, second)
}

/// Saída greedy AR (prefill em lote + `LmEngine::decode`) com o chunk do processo
/// (`LLMH_PREFILL_CHUNK`): tokens, top-1/top-2 e hash dos logits a cada
/// passo, para comparar chunks diferentes entre processos (regra E1(b)).
#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxq_chunk_greedy() -> Result<()> {
    use model::engine_api::LmEngine;
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXQ_PROMPTS")
        .unwrap_or_else(|_| "prefill_8k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let steps: usize = std::env::var("LLMH_IDXQ_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    let mut rows = Vec::new();
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        LmEngine::reset(&mut engine);
        // Prefill em lote (o caminho do servidor, com o chunk do processo).
        let (mut logits, _) = engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        let mut out = Vec::new();
        for step in 0..steps {
            let (tok, v1, v2) = top2(&logits);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            fnv(&mut h, &logits);
            out.push(serde_json::json!({"step": step, "token": tok, "top1": v1, "top2": v2, "logits_fnv": format!("{h:016x}")}));
            if step + 1 < steps {
                logits = LmEngine::decode(&mut engine, tok)?;
            }
        }
        println!(
            "IDXq greedy prompt={name} chunk={} tokens={:?}",
            gpu::prefill::prefill_chunk(),
            out.iter()
                .map(|r| r["token"].as_u64().unwrap_or(0))
                .collect::<Vec<_>>()
        );
        rows.push(serde_json::json!({"prompt": name, "chunk": gpu::prefill::prefill_chunk(), "steps": out}));
    }
    if let Ok(path) = std::env::var("LLMH_IDXQ_OUT") {
        fs::write(&path, serde_json::to_string_pretty(&rows)?)?;
    }
    Ok(())
}
