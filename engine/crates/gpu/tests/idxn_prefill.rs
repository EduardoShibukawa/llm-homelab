//! IDXn — kernels de prefill (MoE gate_up/down, gdn.in_proj, hc).
//!
//! 1. `idxn_prefill_ab`: motor inteiro com indexer; prefill em lote dos
//!    prompts alternando duas variantes de `LLMH_IDXN_KERNELS` (A/B no mesmo
//!    processo, ordem ABBA por rodada). Mede o tempo de GPU por chunk e exige
//!    que logits, hidden final, estado GDN/KV e cache do indexer sejam
//!    **bit a bit** iguais entre as variantes (os kernels novos preservam a
//!    ordem de acumulação dos antigos).
//! 2. `idxn_profile`: um prefill por prompt (com `LLMH_IDXM_PROFILE_QSA=1`
//!    imprime o perfil por estágio; só proporções).
//!
//! ```text
//! LLMH_IDXN_PROMPTS=decode_1k,prefill_8k LLMH_IDXN_ROUNDS=3 \
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxn_prefill \
//!     idxn_prefill_ab -- --ignored --nocapture --test-threads=1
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

fn apply_variant(spec: &str) {
    for item in spec.split(';').filter(|s| !s.trim().is_empty()) {
        let (k, v) = item.split_once('=').expect("variante: VAR=valor;...");
        set_env(k.trim(), v.trim());
    }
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
fn idxn_prefill_ab() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXN_PROMPTS")
        .unwrap_or_else(|_| "decode_1k,prefill_8k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let rounds: usize = std::env::var("LLMH_IDXN_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let var_a = std::env::var("LLMH_IDXN_A").unwrap_or_else(|_| "LLMH_IDXN_KERNELS=none".into());
    let var_b = std::env::var("LLMH_IDXN_B").unwrap_or_else(|_| "LLMH_IDXN_KERNELS=all".into());
    let require_identity = std::env::var("LLMH_IDXN_ALLOW_DIFF").is_err();
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    let mut rows = Vec::new();
    let mut all_identical = true;
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        // Aquecimento (pipelines, page cache) com a variante B.
        apply_variant(&var_b);
        engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        gpu::prefill::idxn::take_chunk_gpu();
        let mut per: [Vec<(f64, f64, Vec<f64>)>; 2] = [Vec::new(), Vec::new()];
        let mut prints: [Option<(u64, u64)>; 2] = [None, None];
        for round in 0..rounds {
            let order: [usize; 2] = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for which in order {
                apply_variant(if which == 0 { &var_a } else { &var_b });
                let started = Instant::now();
                let (logits, _) = engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
                let wall = started.elapsed().as_secs_f64();
                let chunks = gpu::prefill::idxn::take_chunk_gpu();
                let gpu_total: f64 = chunks.iter().sum();
                let fp = fingerprint(&engine, &logits);
                if let Some(prev) = prints[which] {
                    ensure!(prev == fp, "{name}: variante {which} não determinística");
                }
                prints[which] = Some(fp);
                println!(
                    "IDXn ab prompt={name} tokens={} round={round} variant={} wall={wall:.3}s gpu={gpu_total:.3}s chunks={:?} fp={:016x}/{:016x}",
                    ids.len(),
                    if which == 0 { "A" } else { "B" },
                    chunks
                        .iter()
                        .map(|c| (c * 1e3).round() as i64)
                        .collect::<Vec<_>>(),
                    fp.0,
                    fp.1
                );
                per[which].push((wall, gpu_total, chunks));
            }
        }
        let identical = prints[0] == prints[1];
        all_identical &= identical;
        let med = |w: usize, f: &dyn Fn(&(f64, f64, Vec<f64>)) -> f64| {
            median(per[w].iter().map(f).collect())
        };
        let (wa, wb) = (med(0, &|r| r.0), med(1, &|r| r.0));
        let (ga, gb) = (med(0, &|r| r.1), med(1, &|r| r.1));
        let row = serde_json::json!({
            "prompt": name,
            "tokens": ids.len(),
            "variant_a": var_a,
            "variant_b": var_b,
            "rounds": rounds,
            "wall_a_s": per[0].iter().map(|r| r.0).collect::<Vec<_>>(),
            "wall_b_s": per[1].iter().map(|r| r.0).collect::<Vec<_>>(),
            "gpu_a_s": per[0].iter().map(|r| r.1).collect::<Vec<_>>(),
            "gpu_b_s": per[1].iter().map(|r| r.1).collect::<Vec<_>>(),
            "chunks_gpu_a_s": per[0].iter().map(|r| r.2.clone()).collect::<Vec<_>>(),
            "chunks_gpu_b_s": per[1].iter().map(|r| r.2.clone()).collect::<Vec<_>>(),
            "median_wall_a_s": wa,
            "median_wall_b_s": wb,
            "median_gpu_a_s": ga,
            "median_gpu_b_s": gb,
            "ratio_wall_b_over_a": wb / wa,
            "ratio_gpu_b_over_a": gb / ga,
            "fingerprint_a": prints[0].map(|p| format!("{:016x}/{:016x}", p.0, p.1)),
            "fingerprint_b": prints[1].map(|p| format!("{:016x}/{:016x}", p.0, p.1)),
            "bit_identical": identical,
        });
        println!("IDXn ab summary {row}");
        rows.push(row);
    }
    if let Ok(out) = std::env::var("LLMH_IDXN_OUT") {
        fs::write(
            &out,
            serde_json::to_string_pretty(
                &serde_json::json!({"test": "IDXn.prefill_ab", "rows": rows}),
            )?,
        )?;
    }
    if require_identity {
        ensure!(all_identical, "variantes A/B não são bit a bit iguais");
    }
    Ok(())
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxn_profile() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let names: Vec<String> = std::env::var("LLMH_IDXN_PROMPTS")
        .unwrap_or_else(|_| "decode_1k".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut engine = MetalEngine::open(&pack)?;
    for name in &names {
        let ids = load_prompt(name, &ranks)?;
        engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        gpu::prefill::idxn::take_chunk_gpu();
        eprintln!("IDXn profile begin prompt={name}");
        let started = Instant::now();
        engine.prefill_batched_with_hidden_from(&ids, ids.len() - 1)?;
        let chunks = gpu::prefill::idxn::take_chunk_gpu();
        eprintln!(
            "IDXn profile end prompt={name} tokens={} wall={:.3}s chunks_ms={:?}",
            ids.len(),
            started.elapsed().as_secs_f64(),
            chunks
                .iter()
                .map(|c| (c * 1e3).round() as i64)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

// ------------------------------------------------- micro-bench MoE (kernels)

fn harness_bf16(v: f32) -> f32 {
    f32::from_bits((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000)
}

/// Contagens por expert de uma camada real (log do perfil com
/// `LLMH_IDXN_MOE_STATS=1`), ou uma distribuição sintética enviesada.
fn moe_counts(layer_pick: usize, rows: usize) -> Vec<u32> {
    let path = std::env::var("LLMH_IDXN_COUNTS_LOG")
        .unwrap_or_else(|_| "/tmp/idxn/moe_counts_1k.log".into());
    if let Ok(text) = fs::read_to_string(&path) {
        let tail = text.rsplit("IDXn profile begin").next().unwrap_or("");
        let layers: Vec<Vec<u32>> = tail
            .lines()
            .filter_map(|l| l.split_once("moe_counts rows=").map(|(_, r)| r))
            .filter_map(|r| {
                r.split_once('[')
                    .map(|(_, v)| v.trim_end_matches(']').to_string())
            })
            .map(|v| v.split(", ").filter_map(|x| x.parse().ok()).collect())
            .collect();
        if !layers.is_empty() {
            return layers[layer_pick % layers.len()].clone();
        }
    }
    // Zipf aproximado: soma = rows * 8.
    let total = rows * 8;
    let weights: Vec<f64> = (0..256).map(|i| 1.0 / (1.0 + i as f64).powf(1.1)).collect();
    let sum: f64 = weights.iter().sum();
    let mut counts: Vec<u32> = weights
        .iter()
        .map(|w| (w / sum * total as f64) as u32)
        .collect();
    let short = total as u32 - counts.iter().sum::<u32>();
    counts[0] += short;
    counts
}

#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxn_moe_bench() -> Result<()> {
    use backend::{MetalContext, Recorder};
    use gpu::arena::Arena;
    use gpu::k_gather::GatherMat;
    use gpu::pack::GpuPack;
    use gpu::prefill::{self as pf, PrefillWorkspace, fill_u32, slice_f32};

    const ROWS: usize = 1100;
    let max_pairs = ROWS * 8;
    let reps: usize = std::env::var("LLMH_IDXN_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let layer_picks: Vec<usize> = std::env::var("LLMH_IDXN_BENCH_LAYERS")
        .unwrap_or_else(|_| "0,7,19,33".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let pack_dir = pack_path()?;
    let ctx = MetalContext::new()?;
    let pack = GpuPack::open(&ctx, &pack_dir)?;
    let pipelines = gpu::metal_engine::pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let ws = PrefillWorkspace::new(&mut arena, ROWS)?;
    let moe = &ws.moe_workspace;
    let mut x = arena.alloc_f32(ROWS * 2048)?;
    let mut state = 0x9e37_79b9u32;
    let xs: Vec<f32> = (0..ROWS * 2048)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
        })
        .collect();
    x.fill_f32(&xs);
    let hidden_a = arena.alloc_f32(max_pairs * 512)?;
    let hidden_b = arena.alloc_f32(max_pairs * 512)?;
    let mut hidden_in = arena.alloc_f32(max_pairs * 512)?;
    let hs: Vec<f32> = xs.iter().copied().cycle().take(max_pairs * 512).collect();
    hidden_in.fill_f32(&hs);
    let out_a = arena.alloc_f32(max_pairs * 2048)?;
    let out_b = arena.alloc_f32(max_pairs * 2048)?;

    let mut report = Vec::new();
    for &layer in &layer_picks {
        let counts = moe_counts(layer, 1024);
        let pairs = counts.iter().sum::<u32>() as usize;
        ensure!(
            pairs <= max_pairs && pairs % 8 == 0,
            "contagens: {pairs} pares"
        );
        let mut offsets = Vec::with_capacity(256);
        let mut acc = 0u32;
        for &c in &counts {
            offsets.push(acc);
            acc += c;
        }
        // Tokens distintos por expert (ordem crescente, como a ordenação estável).
        let mut tokens = Vec::with_capacity(pairs);
        for (e, &c) in counts.iter().enumerate() {
            let start = (e * 37) % (pairs / 8);
            let mut t: Vec<u32> = (0..c as usize)
                .map(|i| ((start + i * 7) % (pairs / 8)) as u32)
                .collect();
            t.sort_unstable();
            tokens.extend(t);
        }
        fill_u32(&mut slice_f32(&moe.counts, 0, 256)?, &counts)?;
        fill_u32(&mut slice_f32(&moe.offsets, 0, 256)?, &offsets)?;
        fill_u32(&mut slice_f32(&moe.token_indices, 0, pairs)?, &tokens)?;
        let pair_idx = slice_f32(&moe.pair_indices, 0, pairs)?;
        let token_view = slice_f32(&moe.token_indices, 0, pairs)?;
        let offsets_view = slice_f32(&moe.offsets, 0, 256)?;
        let counts_view = slice_f32(&moe.counts, 0, 256)?;
        let gate = GatherMat::open(
            &pack,
            &format!("language_model.model.layers.{layer}.mlp.switch_mlp.gate_proj"),
            64,
        )?;
        let up = GatherMat::open(
            &pack,
            &format!("language_model.model.layers.{layer}.mlp.switch_mlp.up_proj"),
            64,
        )?;
        let down = GatherMat::open(
            &pack,
            &format!("language_model.model.layers.{layer}.mlp.switch_mlp.down_proj"),
            64,
        )?;

        let time =
            |label: &str, f: &mut dyn FnMut(&mut Recorder<'_>) -> Result<()>| -> Result<f64> {
                let mut samples = Vec::new();
                for _ in 0..reps {
                    let mut rec = Recorder::new(&ctx, &pipelines);
                    rec.begin_step()?;
                    f(&mut rec)?;
                    rec.commit_and_wait()?;
                    samples.push(rec.gpu_seconds().unwrap_or(0.0) * 1e3);
                }
                let m = samples.iter().copied().fold(f64::INFINITY, f64::min);
                println!("IDXn bench layer={layer} {label:28} {m:7.3} ms (min de {reps})");
                Ok(m)
            };
        let variants: Vec<String> = std::env::var("LLMH_IDXN_BENCH_VARIANTS")
            .unwrap_or_else(|_| "v1".into())
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        // gate_up
        let t_old = time("gate_up old", &mut |rec| {
            pf::gather_qmm_rhs_dual_silu_mul(
                rec,
                &gate,
                &up,
                &x,
                &token_view,
                &offsets_view,
                &counts_view,
                &hidden_a,
            )
        })?;
        let mut row = serde_json::json!({"layer": layer, "gate_up_old_ms": t_old});
        for v in &variants {
            let t = time(&format!("gate_up {v}"), &mut |rec| {
                pf::idxn_build_moe_tiles(rec, moe)?;
                pf::idxn_gather_qmm_rhs_dual_v1(rec, &gate, &up, &x, moe, &token_view, &hidden_b)
            })?;
            let same = hidden_a.as_f32()[..pairs * 512]
                .iter()
                .zip(&hidden_b.as_f32()[..pairs * 512])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "IDXn bench layer={layer} gate_up {v}: ratio {:.3} bit_identical={same}",
                t / t_old
            );
            row[format!("gate_up_{v}_ms")] = serde_json::json!(t);
            row[format!("gate_up_{v}_identical")] = serde_json::json!(same);
            ensure!(
                same,
                "gate_up {v} diverge do kernel antigo (camada {layer})"
            );
        }
        let d_old = time("down old", &mut |rec| {
            pf::gather_qmm_rhs_tiled(
                rec,
                &down,
                &hidden_in,
                &pair_idx,
                &offsets_view,
                &counts_view,
                &out_a,
            )
        })?;
        row["down_old_ms"] = serde_json::json!(d_old);
        for v in &variants {
            let t = time(&format!("down {v}"), &mut |rec| {
                pf::idxn_build_moe_tiles(rec, moe)?;
                pf::idxn_gather_qmm_rhs_v1(rec, &down, &hidden_in, &pair_idx, moe, &out_b)
            })?;
            let same = out_a.as_f32()[..pairs * 2048]
                .iter()
                .zip(&out_b.as_f32()[..pairs * 2048])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "IDXn bench layer={layer} down {v}: ratio {:.3} bit_identical={same}",
                t / d_old
            );
            row[format!("down_{v}_ms")] = serde_json::json!(t);
            row[format!("down_{v}_identical")] = serde_json::json!(same);
            ensure!(same, "down {v} diverge do kernel antigo (camada {layer})");
        }
        report.push(row);
    }
    let skip_qmm = std::env::var_os("LLMH_IDXN_SKIP_QMM").is_some();
    // qmm denso (sem split-k): projeções GDN/QSA/shared expert da camada 0/3.
    let ya = arena.alloc_f32(ROWS * 8192)?;
    let yb = arena.alloc_f32(ROWS * 8192)?;
    let mut x4 = arena.alloc_f32(ROWS * 4096)?;
    x4.fill_f32(
        &xs.iter()
            .copied()
            .cycle()
            .take(ROWS * 4096)
            .collect::<Vec<_>>(),
    );
    for base in [
        "language_model.model.layers.0.linear_attn.in_proj_qkv",
        "language_model.model.layers.0.linear_attn.in_proj_z",
        "language_model.model.layers.0.linear_attn.out_proj",
        "language_model.model.layers.3.self_attn.q_proj",
        "language_model.model.layers.0.mlp.shared_expert.gate_proj",
        "language_model.model.layers.0.mlp.shared_expert.down_proj",
        "language_model.model.layers.0.linear_attn.in_proj_b",
        "language_model.model.layers.0.linear_attn.in_proj_a",
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert_gate",
    ] {
        if let Ok(only) = std::env::var("LLMH_IDXN_QMM_ONLY")
            && !base.contains(only.as_str())
        {
            continue;
        }
        if skip_qmm {
            break;
        }
        let mat = gpu::k_qmv::Qmat::open(&pack, base, 64)?;
        let input = if mat.input == 2048 { &x } else { &x4 };
        for rows in [1025usize, 1024] {
            let mut t = [0.0f64; 2];
            for (which, flags) in ["none", "qmm"].iter().enumerate() {
                set_env("LLMH_IDXN_KERNELS", flags);
                gpu::prefill::idxn::refresh_flags();
                let y = if which == 0 { &ya } else { &yb };
                let mut samples = Vec::new();
                for _ in 0..reps {
                    let mut rec = Recorder::new(&ctx, &pipelines);
                    rec.begin_step()?;
                    pf::qmm_project(&mut rec, &mat, input, &ws.qmm_partials, y, rows)?;
                    rec.commit_and_wait()?;
                    samples.push(rec.gpu_seconds().unwrap_or(0.0) * 1e3);
                }
                t[which] = median(samples);
            }
            let n = rows * mat.out;
            let same = ya.as_f32()[..n]
                .iter()
                .zip(&yb.as_f32()[..n])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let tflops =
                2.0 * rows as f64 * mat.out as f64 * mat.input as f64 / (t[1] * 1e-3) / 1e12;
            println!(
                "IDXn bench qmm {base} rows={rows} N={} K={} old {:.3} ms v1 {:.3} ms ratio {:.3} ({tflops:.2} TFLOPS) bit_identical={same}",
                mat.out,
                mat.input,
                t[0],
                t[1],
                t[1] / t[0]
            );
            report.push(serde_json::json!({"qmm": base, "rows": rows, "old_ms": t[0], "v1_ms": t[1], "identical": same}));
            ensure!(same, "qmm v1 diverge em {base} rows={rows}");
        }
    }
    // hc_read (norma + down + silu + up + gate_mean + inject), entrada sintética.
    let mut hyper = arena.alloc_f32(ROWS * 8192)?;
    hyper.fill_f32(
        &xs.iter()
            .map(|v| harness_bf16(*v))
            .cycle()
            .take(ROWS * 8192)
            .collect::<Vec<_>>(),
    );
    let hcw = pf::HcWeights::open(&pack, 5, false)?;
    let mixed_a = arena.alloc_f32(ROWS * 2048)?;
    let inject_a = arena.alloc_f32(ROWS * 4)?;
    for rows in [1025usize, 1024] {
        let mut t = [0.0f64; 2];
        let mut snaps: Vec<Vec<f32>> = Vec::new();
        for (which, flags) in ["none", "hc"].iter().enumerate() {
            set_env("LLMH_IDXN_KERNELS", flags);
            gpu::prefill::idxn::refresh_flags();
            let out = gpu::blk_hc::HcOutputs {
                mixed: slice_f32(&ws.hc_outputs.mixed, 0, rows * 2048)?,
                inject: slice_f32(&ws.hc_outputs.inject, 0, rows * 4)?,
            };
            let hv = slice_f32(&hyper, 0, rows * 8192)?;
            let mut samples = Vec::new();
            for _ in 0..reps {
                let mut rec = Recorder::new(&ctx, &pipelines);
                rec.begin_step()?;
                pf::hc_read(&mut rec, &hcw, &hv, &ws.hc_workspace, &out, rows)?;
                rec.commit_and_wait()?;
                samples.push(rec.gpu_seconds().unwrap_or(0.0) * 1e3);
            }
            t[which] = median(samples);
            let mut snap = out.mixed.as_f32()[..rows * 2048].to_vec();
            snap.extend_from_slice(&out.inject.as_f32()[..rows * 4]);
            snaps.push(snap);
        }
        let _ = (&mixed_a, &inject_a);
        let same = snaps[0]
            .iter()
            .zip(&snaps[1])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "IDXn bench hc_read rows={rows} old {:.3} ms new {:.3} ms ratio {:.3} bit_identical={same}",
            t[0],
            t[1],
            t[1] / t[0]
        );
        report.push(
            serde_json::json!({"hc_read": rows, "old_ms": t[0], "new_ms": t[1], "identical": same}),
        );
        ensure!(same, "hc_read IDXn diverge rows={rows}");
    }
    // Atenção densa do prefill (kv <= 2048), K/V/Q sintéticos em BF16.
    {
        use gpu::k_attn::{KvCacheGpu, TwoPassScratch};
        let (heads, kv_heads, dim) = (16usize, 2usize, 256usize);
        let mut cache = KvCacheGpu::new(&ctx, kv_heads, dim, 2048)?;
        let mut kv = arena.alloc_f32(2048 * kv_heads * dim)?;
        kv.fill_f32(
            &xs.iter()
                .map(|v| harness_bf16(v * 0.25))
                .cycle()
                .take(2048 * kv_heads * dim)
                .collect::<Vec<_>>(),
        );
        let mut vv = arena.alloc_f32(2048 * kv_heads * dim)?;
        vv.fill_f32(
            &xs.iter()
                .rev()
                .map(|v| harness_bf16(*v))
                .cycle()
                .take(2048 * kv_heads * dim)
                .collect::<Vec<_>>(),
        );
        let mut rec = Recorder::new(&ctx, &pipelines);
        rec.begin_step()?;
        cache.append(&mut rec, &kv, &vv, 2048)?;
        rec.commit_and_wait()?;
        let mut qv = arena.alloc_f32(1025 * heads * dim)?;
        qv.fill_f32(
            &xs.iter()
                .map(|v| harness_bf16(*v))
                .cycle()
                .take(1025 * heads * dim)
                .collect::<Vec<_>>(),
        );
        let oa = arena.alloc_f32(1025 * heads * dim)?;
        let ob = arena.alloc_f32(1025 * heads * dim)?;
        let scratch = TwoPassScratch::new(&mut arena, 1025, heads)?;
        for (pos0, kv_len, rows) in [
            (0usize, 1025usize, 1025usize),
            (1024, 2048, 1024),
            (0, 1024, 1024),
        ] {
            let mut t = [0.0f64; 2];
            for (which, flags) in ["none", "attn"].iter().enumerate() {
                set_env("LLMH_IDXN_KERNELS", flags);
                gpu::prefill::idxn::refresh_flags();
                let o = if which == 0 { &oa } else { &ob };
                let mut samples = Vec::new();
                for _ in 0..reps {
                    let mut rec = Recorder::new(&ctx, &pipelines);
                    rec.begin_step()?;
                    pf::prefill_attention(
                        &mut rec,
                        &qv,
                        cache.keys(),
                        cache.values(),
                        o,
                        pos0,
                        kv_len,
                        rows,
                        &scratch,
                    )?;
                    rec.commit_and_wait()?;
                    samples.push(rec.gpu_seconds().unwrap_or(0.0) * 1e3);
                }
                t[which] = samples.iter().copied().fold(f64::INFINITY, f64::min);
            }
            let n = rows * heads * dim;
            let same = oa.as_f32()[..n]
                .iter()
                .zip(&ob.as_f32()[..n])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "IDXn bench attn kv={kv_len} rows={rows} old {:.3} ms new {:.3} ms ratio {:.3} bit_identical={same}",
                t[0],
                t[1],
                t[1] / t[0]
            );
            report.push(serde_json::json!({"attn_kv": kv_len, "rows": rows, "old_ms": t[0], "new_ms": t[1], "identical": same}));
            ensure!(same, "atenção IDXn diverge kv={kv_len}");
        }
    }
    set_env("LLMH_IDXN_KERNELS", "all");
    gpu::prefill::idxn::refresh_flags();
    if let Ok(out) = std::env::var("LLMH_IDXN_OUT") {
        fs::write(
            &out,
            serde_json::to_string_pretty(
                &serde_json::json!({"test": "IDXn.moe_bench", "rows": report}),
            )?,
        )?;
    }
    Ok(())
}

// ------------------------------------- decode pareado (método da IDXm2)

fn argmax_u32(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn median_slice(xs: &[f64]) -> f64 {
    median(xs.to_vec())
}

/// Decode depois do prefill em lote novo (A, `LLMH_IDXN_KERNELS=all`) × base
/// (B, `LLMH_IDXN_KERNELS=none`), dois motores no mesmo processo, passos
/// pareados (a ordem dentro do par inverte a cada rodada), como o
/// `decode_paired` da IDXm2. Os kernels do IDXn só existem no prefill; a
/// variante é escolhida antes de cada prefill (o `LLMH_IDXM2_B_ENV` da IDXm2
/// é lido só na abertura e não serve aqui). `LLMH_IDXN_AA=1`: controle A/A.
/// Também exige que os tokens greedy/especulativos dos dois lados sejam iguais.
#[test]
#[ignore = "requires the aligned pack, Metal GPU and pack lock"]
fn idxn_decode_paired() -> Result<()> {
    use gpu::spec::{SamplerTokenPolicy, SpecLmEngine, SpecMetalEngine};
    use model::engine_api::LmEngine;
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        set_env("LLMH_QSA_INDEXER", "1");
    }
    let env_usize = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let reps = env_usize("LLMH_IDXN_REPS", 4);
    let tokens = env_usize("LLMH_IDXN_TOKENS", 64);
    let depth = env_usize("LLMH_IDXN_DEPTH", 2);
    let aa = std::env::var_os("LLMH_IDXN_AA").is_some();
    let name = std::env::var("LLMH_IDXN_PROMPT").unwrap_or_else(|_| "decode_1k".into());
    let out = std::env::var("LLMH_IDXN_OUT").unwrap_or_else(|_| "/tmp/idxn/paired.csv".into());
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let prompt = load_prompt(&name, &ranks)?;
    let flags_a = "all";
    let flags_b = if aa { "all" } else { "none" };
    let mut a = SpecMetalEngine::open(&pack, depth)?;
    a.set_adaptive_depth(false);
    let mut b = SpecMetalEngine::open(&pack, depth)?;
    b.set_adaptive_depth(false);
    let mut csv = fs::File::create(&out)?;
    writeln!(csv, "rep,kind,pos,drafted_a,drafted_b,a_ms,b_ms")?;
    let forced: Vec<u32> = prompt[prompt.len() / 2..prompt.len() / 2 + tokens].to_vec();
    let prefill = |engine: &mut SpecMetalEngine, flags: &str| -> Result<Vec<f32>> {
        set_env("LLMH_IDXN_KERNELS", flags);
        let logits = engine.prefill(&prompt)?;
        set_env("LLMH_IDXN_KERNELS", "all");
        Ok(logits)
    };
    let (mut fa, mut fb, mut ga, mut gb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut rf, mut rg) = (Vec::new(), Vec::new());
    let mut spec_ms: BTreeMap<(char, usize), Vec<f64>> = BTreeMap::new();
    let mut ratio_spec: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut tokens_equal = true;
    let (mut steps_a, mut steps_b, mut drafted_a, mut drafted_b) = (0usize, 0usize, 0usize, 0usize);
    for rep in 0..=reps {
        let swap = rep % 2 == 1;
        for use_forced in [true, false] {
            let la = prefill(&mut a, flags_a)?;
            let lb = prefill(&mut b, flags_b)?;
            tokens_equal &= la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits());
            let (mut ta, mut tb) = (argmax_u32(&la), argmax_u32(&lb));
            if use_forced {
                ta = forced[0];
                tb = forced[0];
            }
            for pos in 0..tokens {
                let step = |e: &mut SpecMetalEngine, tok: u32| -> Result<(f64, u32)> {
                    let trunk = e.trunk_mut();
                    let logits = trunk.decode(tok)?;
                    Ok((
                        trunk.last_gpu_seconds().unwrap_or(f64::NAN) * 1e3,
                        argmax_u32(&logits),
                    ))
                };
                let ((ma, na), (mb, nb)) = if swap {
                    let rb = step(&mut b, tb)?;
                    (step(&mut a, ta)?, rb)
                } else {
                    let ra = step(&mut a, ta)?;
                    (ra, step(&mut b, tb)?)
                };
                writeln!(
                    csv,
                    "{rep},{},{pos},1,1,{ma:.4},{mb:.4}",
                    if use_forced { "forced" } else { "greedy" }
                )?;
                tokens_equal &= na == nb;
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
                        rf.push(ma / mb);
                        fa.push(ma);
                        fb.push(mb);
                    } else {
                        rg.push(ma / mb);
                        ga.push(ma);
                        gb.push(mb);
                    }
                }
            }
        }
        let la = prefill(&mut a, flags_a)?;
        let lb = prefill(&mut b, flags_b)?;
        a.reset_stats();
        b.reset_stats();
        let mut pa = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut pb = SamplerTokenPolicy::greedy(&prompt, BTreeSet::new())?;
        let mut last_a = pa.sample_initial(&la)?;
        let mut last_b = pb.sample_initial(&lb)?;
        let (mut prod_a, mut prod_b) = (1usize, 1usize);
        let mut pos = 0usize;
        while prod_a < tokens && prod_b < tokens {
            let step = |e: &mut SpecMetalEngine,
                        pol: &mut SamplerTokenPolicy,
                        last: u32,
                        prod: usize|
             -> Result<(f64, usize, Vec<u32>)> {
                pol.set_max_new_tokens(Some(tokens - prod));
                let before = e.stats().clone();
                let toks = e.spec_step(last, pol)?;
                let s = e.stats();
                let fallback = s.fallback_ar_steps - before.fallback_ar_steps;
                let v = (s.verify_gpu_s - before.verify_gpu_s) * 1e3;
                let d = if fallback == 0 {
                    s.drafted - before.drafted
                } else {
                    usize::MAX
                };
                Ok((v, d, toks))
            };
            let ((va, da, xa), (vb, db, xb)) = if swap {
                let rb = step(&mut b, &mut pb, last_b, prod_b)?;
                (step(&mut a, &mut pa, last_a, prod_a)?, rb)
            } else {
                let ra = step(&mut a, &mut pa, last_a, prod_a)?;
                (ra, step(&mut b, &mut pb, last_b, prod_b)?)
            };
            ensure!(!xa.is_empty() && !xb.is_empty(), "spec_step vazio");
            tokens_equal &= xa == xb;
            writeln!(
                csv,
                "{rep},spec,{pos},{},{},{va:.4},{vb:.4}",
                da as isize, db as isize
            )?;
            if rep > 0 {
                steps_a += 1;
                steps_b += 1;
                drafted_a += if da == usize::MAX { 0 } else { da };
                drafted_b += if db == usize::MAX { 0 } else { db };
                if da == db && da != usize::MAX && va > 0.0 && vb > 0.0 {
                    ratio_spec.entry(da).or_default().push(va / vb);
                    spec_ms.entry(('A', da)).or_default().push(va);
                    spec_ms.entry(('B', da)).or_default().push(vb);
                }
            }
            prod_a += xa.len();
            prod_b += xb.len();
            last_a = *xa.last().unwrap();
            last_b = *xb.last().unwrap();
            pos += 1;
        }
    }
    println!(
        "IDXn paired prompt={name} tokens_prompt={} reps={reps} tokens={tokens} depth={depth} A={flags_a} B={flags_b} out={out}",
        prompt.len()
    );
    println!(
        "IDXn paired forced n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
        rf.len(),
        median_slice(&fa),
        median_slice(&fb),
        median_slice(&rf)
    );
    println!(
        "IDXn paired greedy n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
        rg.len(),
        median_slice(&ga),
        median_slice(&gb),
        median_slice(&rg)
    );
    for (k, r) in &ratio_spec {
        println!(
            "IDXn paired verify drafted={k} n={} A_p50={:.3} B_p50={:.3} ratio_A/B_p50={:.4}",
            r.len(),
            median_slice(spec_ms.get(&('A', *k)).map(|v| v.as_slice()).unwrap_or(&[])),
            median_slice(spec_ms.get(&('B', *k)).map(|v| v.as_slice()).unwrap_or(&[])),
            median_slice(r)
        );
    }
    println!(
        "IDXn paired spec steps A/B={steps_a}/{steps_b} drafted A/B={drafted_a}/{drafted_b} tokens_and_logits_equal={tokens_equal}"
    );
    ensure!(tokens_equal, "tokens/logits diferentes entre A e B");
    Ok(())
}
