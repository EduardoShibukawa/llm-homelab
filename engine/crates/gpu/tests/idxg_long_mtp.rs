//! IDXg — MTP depth 2 em contexto longo (>= 8K) com indexer: saída greedy
//! de depth 2 contra depth 0 (AR esparso) pelo critério E1(b) da Emenda E9
//! (exata, ou 1ª divergência em near-tie <= 2 ULP bf16) e taxa de aceite.
//!
//! ```text
//! lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxg_long_mtp \
//!     -- --ignored --nocapture --test-threads=1
//! ```
//! Variáveis: `LLMH_IDXG_PROMPT` (padrão `prefill_8k`; também `prefill_32k`,
//! `decode_1k`), `LLMH_IDXG_TOKENS` (padrão 128, mínimo 64).
#![cfg(target_os = "macos")]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::bench_guard;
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

struct RunOut {
    tokens: Vec<u32>,
    decode_s: f64,
    prefill_s: f64,
    stats: gpu::spec::SpecStats,
}

fn generate(engine: &mut SpecMetalEngine, prompt: &[u32], n: usize) -> Result<RunOut> {
    let t0 = Instant::now();
    let logits = engine.prefill(prompt)?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut policy = SamplerTokenPolicy::greedy(prompt, BTreeSet::new())?;
    let first = policy.sample_initial(&logits)?;
    let mut tokens = vec![first];
    let mut last = first;
    let t1 = Instant::now();
    while tokens.len() < n {
        policy.set_max_new_tokens(Some(n - tokens.len()));
        let step = engine.spec_step(last, &mut policy)?;
        ensure!(!step.is_empty(), "spec_step vazio");
        for tok in step {
            tokens.push(tok);
            last = tok;
        }
    }
    let decode_s = t1.elapsed().as_secs_f64();
    tokens.truncate(n);
    Ok(RunOut {
        tokens,
        decode_s,
        prefill_s,
        stats: engine.stats().clone(),
    })
}

/// Re-roda o AR (depth 0) via `prefill`/`decode` e devolve, por posição
/// gerada, a margem top1-top2 e o logit top1.
fn ar_margins(
    engine: &mut SpecMetalEngine,
    prompt: &[u32],
    tokens: &[u32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    fn top2(logits: &[f32]) -> (usize, f32, f32) {
        let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > v1 {
                v2 = v1;
                v1 = v;
                i1 = i;
            } else if v > v2 {
                v2 = v;
            }
        }
        (i1, v1, v2)
    }
    let mut logits = engine.prefill(prompt)?;
    let mut margins = Vec::with_capacity(tokens.len());
    let mut top1 = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let (i1, v1, v2) = top2(&logits);
        ensure!(i1 as u32 == tok, "AR re-run divergiu de si mesmo");
        margins.push(v1 - v2);
        top1.push(v1);
        logits = LmEngine::decode(engine, tok)?;
    }
    Ok((margins, top1))
}

#[test]
#[ignore = "GPU + pack; IDXg gate (lockf, release, --test-threads=1)"]
fn long_context_mtp_depth2_matches_depth0_greedy() -> Result<()> {
    let guard = bench_guard()?;
    println!(
        "IDXg bench_guard: power={} valid={} gpu_mhz={:?}",
        guard.power, guard.valid, guard.gpu_mhz
    );
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: único teste do binário; nenhuma outra thread lê o ambiente aqui.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let prompt_name =
        std::env::var("LLMH_IDXG_PROMPT").unwrap_or_else(|_| "prefill_8k".to_string());
    let n: usize = std::env::var("LLMH_IDXG_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    ensure!(n >= 64, "LLMH_IDXG_TOKENS deve ser >= 64");

    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    // `LLMH_IDXG_PROMPT_FILE` aponta um texto arbitrário (ASCII).
    let text_path = match std::env::var_os("LLMH_IDXG_PROMPT_FILE") {
        Some(path) => PathBuf::from(path),
        None => repo_root().join(format!("bench/decode_bench/prompts/{prompt_name}.txt")),
    };
    let text =
        fs::read_to_string(&text_path).with_context(|| format!("read {}", text_path.display()))?;
    let prompt = encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?;
    println!("IDXg prompt={prompt_name} tokens={} gen={n}", prompt.len());

    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    ensure!(
        engine.trunk().max_context() >= prompt.len() + n,
        "contexto do tronco pequeno"
    );

    engine.set_depth(2)?;
    let spec = generate(&mut engine, &prompt, n)?;
    engine.set_depth(0)?;
    let ar = generate(&mut engine, &prompt, n)?;
    // Margens top1-top2 do AR (depth 0) para o critério E1(b) da Emenda E9.
    let (margins, top1) = ar_margins(&mut engine, &prompt, &ar.tokens)?;

    let s = &spec.stats;
    println!(
        "IDXg depth2: prefill={:.2}s decode={:.3}s ({:.2} tok/s wall, {} tokens) steps={} \
         fallback_ar={} drafted={} accepted={} accept_rate={:.4} by_depth={:?}/{:?} \
         tokens/step={:.3} window_shifts={} verify_gpu={:.3}s draft_gpu={:.3}s",
        spec.prefill_s,
        spec.decode_s,
        (n - 1) as f64 / spec.decode_s,
        n,
        s.steps,
        s.fallback_ar_steps,
        s.drafted,
        s.accepted_drafts,
        s.acceptance_rate(),
        s.accepted_by_depth,
        s.drafted_by_depth,
        s.tokens_per_step(),
        s.mtp_window_shifts,
        s.verify_gpu_s,
        s.draft_gpu_s,
    );
    println!(
        "IDXg depth0: prefill={:.2}s decode={:.3}s ({:.2} tok/s wall) steps={} fallback_ar={}",
        ar.prefill_s,
        ar.decode_s,
        (n - 1) as f64 / ar.decode_s,
        ar.stats.steps,
        ar.stats.fallback_ar_steps
    );
    let first_diff = spec.tokens.iter().zip(&ar.tokens).position(|(a, b)| a != b);
    println!("IDXg first_diff={first_diff:?}");
    if let Some(i) = first_diff {
        let limit = 2.0 * harness_io::metrics::bf16_ulp(top1[i]);
        println!(
            "IDXg divergence pos={i} ar_tok={} spec_tok={} ar_margin={:.6e} two_ulp_bf16={:.6e} e1b_near_tie={}",
            ar.tokens[i],
            spec.tokens[i],
            margins[i],
            limit,
            margins[i] <= limit
        );
    }
    println!("IDXg depth2 tokens: {:?}", spec.tokens);
    println!("IDXg depth0 tokens: {:?}", ar.tokens);
    // O último passo (1 token restante) é AR por construção (`effective_depth`).
    ensure!(
        s.drafted > 0 && s.fallback_ar_steps <= 1,
        "MTP não ficou ativo (fallback_ar={})",
        s.fallback_ar_steps
    );
    // Critério E1(b) da Emenda E9 (docs/reviews/2026-12-13-emenda-e9-v15-spec.md):
    // saída exata OU primeira divergência com margem AR <= 2 ULP bf16 (inclusive).
    let e1b = match first_diff {
        None => true,
        Some(i) => margins[i] <= 2.0 * harness_io::metrics::bf16_ulp(top1[i]),
    };
    println!("IDXg verdict exact={} e1b_pass={e1b}", first_diff.is_none());
    ensure!(
        e1b,
        "saída greedy depth2 != depth0 na posição {first_diff:?} fora do near-tie E1(b)"
    );
    Ok(())
}

/// Diagnóstico: logits do verify (r = 3) contra os do decode AR nas mesmas
/// posições (rel_l2 e max |Δ| por linha). `LLMH_VERIFY_DENSE=1` faz o A/B.
#[test]
#[ignore = "GPU + pack; diagnóstico IDXg"]
fn verify_rows_match_ar_decode_logits() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: rodado isolado com --test-threads=1.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let prompt_name =
        std::env::var("LLMH_IDXG_PROMPT").unwrap_or_else(|_| "prefill_8k".to_string());
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let text_path = repo_root().join(format!("bench/decode_bench/prompts/{prompt_name}.txt"));
    let text = fs::read_to_string(&text_path)?;
    let prompt = encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    engine.set_depth(0)?;
    let argmax = |l: &[f32]| -> u32 {
        let mut best = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[best] {
                best = i;
            }
        }
        best as u32
    };
    let mut ar_logits = Vec::new();
    let mut toks = Vec::new();
    let mut logits = LmEngine::prefill(&mut engine, &prompt)?;
    for _ in 0..3 {
        let t = argmax(&logits);
        toks.push(t);
        logits = LmEngine::decode(&mut engine, t)?;
        ar_logits.push(logits.clone());
    }
    LmEngine::prefill(&mut engine, &prompt)?;
    let vr = engine.trunk_mut().verify_tokens(&toks)?;
    let vocab = ar_logits[0].len();
    for (r, ar) in ar_logits.iter().enumerate() {
        let v = &vr.logits[r * vocab..(r + 1) * vocab];
        let (mut num, mut den, mut maxd) = (0f64, 0f64, 0f32);
        for (a, b) in v.iter().zip(ar) {
            let d = (a - b) as f64;
            num += d * d;
            den += (*b as f64) * (*b as f64);
            maxd = maxd.max((a - b).abs());
        }
        println!(
            "IDXg verify-vs-AR prompt={prompt_name} dense={} row={r} rel_l2={:.3e} max_abs={:.4} argmax_eq={}",
            std::env::var("LLMH_VERIFY_DENSE").unwrap_or_default(),
            (num / den).sqrt(),
            maxd,
            argmax(v) == argmax(ar)
        );
    }
    engine.trunk_mut().commit(0)?;
    Ok(())
}

/// Diagnóstico kernel-a-kernel: o caminho multi-linha do verify (rows = 3)
/// contra o de decode (rows = 1, posição `pos_start + r`), bit a bit.
#[test]
#[ignore = "GPU; regressão IDXg (score multi-linha)"]
fn indexer_multirow_kernels_match_single_row() -> Result<()> {
    use gpu::arena::{Arena, ElementType};
    use gpu::k_attn::{
        self, KvCacheGpu, QSA_HEAD_DIM, QSA_HEADS, QSA_KV_HEADS, SparseArgs, TwoPassScratch,
        sub_f32,
    };
    use gpu::k_index::{self, IndexDims};
    use objc2_metal::MTLBuffer;
    let ctx = backend::MetalContext::new()?;
    let eng = gpu::metal_engine::pipeline_cache(&ctx)?;
    let ver = gpu::verify::pipeline_cache(&ctx)?;
    let mut arena = Arena::new(&ctx.device);
    let dims = IndexDims::default();
    const ROWS: usize = 3;
    const TOP_K: usize = 512;
    let kv_len = 8083usize; // pos_start = 8080
    let pos_start = kv_len - ROWS;
    let n_blocks = kv_len / dims.ratio;
    let qw = dims.n_heads * dims.head_dim;
    let mut q = arena.alloc_f32(ROWS * qw)?;
    let qd: Vec<f32> = (0..q.elements())
        .map(|i| ((((i * 7919) % 1009) as f32) - 504.0) * 0.003)
        .collect();
    q.fill_f32(&qd);
    let mut pooled_bf16 = arena.alloc_bf16(n_blocks * dims.head_dim)?;
    let pd: Vec<f32> = (0..pooled_bf16.elements())
        .map(|i| ((((i * 104729) % 2003) as f32) - 1001.0) * 0.002)
        .collect();
    pooled_bf16.fill_bf16(&pd);
    let s3 = arena.alloc_f32(ROWS * n_blocks)?;
    let s1 = arena.alloc_f32(n_blocks)?;
    let ids3 = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
    let val3 = arena.alloc(ROWS * TOP_K, ElementType::U32)?;
    let ids1 = arena.alloc(TOP_K, ElementType::U32)?;
    let val1 = arena.alloc(TOP_K, ElementType::U32)?;
    let mut kv = KvCacheGpu::new(&ctx, QSA_KV_HEADS, QSA_HEAD_DIM, 8192)?;
    {
        let n = kv.keys().as_bf16_u16().len();
        let kp = kv.keys().buffer().contents().as_ptr() as *mut u16;
        let vp = kv.values().buffer().contents().as_ptr() as *mut u16;
        for i in 0..n {
            let kf = ((((i * 13) % 127) as f32) - 63.0) * 0.02;
            let vf = ((((i * 17) % 131) as f32) - 65.0) * 0.02;
            // SAFETY: invariants upheld by caller; see surrounding context.
            unsafe {
                *kp.add(i) = (kf.to_bits() >> 16) as u16;
                *vp.add(i) = (vf.to_bits() >> 16) as u16;
            }
        }
    }
    kv.set_len(kv_len)?;
    let aw = QSA_HEADS * QSA_HEAD_DIM;
    let mut qa = arena.alloc_f32(ROWS * aw)?;
    let qad: Vec<f32> = (0..qa.elements())
        .map(|i| ((((i * 19) % 173) as f32) - 86.0) * 0.02)
        .collect();
    qa.fill_f32(&qad);
    let o3 = arena.alloc_f32(ROWS * aw)?;
    let o1 = arena.alloc_f32(aw)?;
    let tp = TwoPassScratch::new(&mut arena, ROWS, QSA_HEADS)?;

    for (lib_name, lib3) in [("verify", &ver), ("engine", &eng)] {
        let mut rec = backend::Recorder::new(&ctx, lib3);
        rec.begin_step()?;
        k_index::score_blocks_bf16(
            &mut rec,
            &dims,
            &q,
            &pooled_bf16,
            &s3,
            ROWS,
            n_blocks,
            pos_start,
        )?;
        k_index::topk_blocks_parallel(&mut rec, &s3, &ids3, &val3, ROWS, n_blocks, TOP_K)?;
        let keys = kv.keys().clone();
        let values = kv.values().clone();
        k_attn::sdpa_sparse_2pass_opt(
            &mut rec,
            &SparseArgs {
                q: &qa,
                keys: &keys,
                values: &values,
                out: &o3,
                block_ids: &ids3,
                block_valid: &val3,
                heads: QSA_HEADS,
                kv_heads: QSA_KV_HEADS,
                kv_len,
                rows: ROWS,
                top_k: TOP_K,
                ratio: dims.ratio,
            },
            &tp,
        )?;
        rec.commit_and_wait()?;
        let s3v = s3.as_f32()[..ROWS * n_blocks].to_vec();
        let i3v = ids3.as_u32()[..ROWS * TOP_K].to_vec();
        let o3v = o3.as_f32()[..ROWS * aw].to_vec();
        for r in 0..ROWS {
            let nb = (pos_start + r + 1) / dims.ratio;
            let qr = sub_f32(&q, (r + 1) * qw)?;
            let mut q1 = arena.alloc_f32(qw)?;
            q1.fill_f32(&qr.as_f32()[r * qw..(r + 1) * qw]);
            let mut qa1 = arena.alloc_f32(aw)?;
            qa1.fill_f32(&qad[r * aw..(r + 1) * aw]);
            let mut rec = backend::Recorder::new(&ctx, &eng);
            rec.begin_step()?;
            let s1v_view = sub_f32(&s1, nb)?;
            k_index::score_blocks_bf16(
                &mut rec,
                &dims,
                &q1,
                &pooled_bf16,
                &s1v_view,
                1,
                nb,
                pos_start + r,
            )?;
            k_index::topk_blocks_parallel(&mut rec, &s1v_view, &ids1, &val1, 1, nb, TOP_K)?;
            let keys = kv.keys().clone();
            let values = kv.values().clone();
            k_attn::sdpa_sparse_2pass_opt(
                &mut rec,
                &SparseArgs {
                    q: &qa1,
                    keys: &keys,
                    values: &values,
                    out: &o1,
                    block_ids: &ids1,
                    block_valid: &val1,
                    heads: QSA_HEADS,
                    kv_heads: QSA_KV_HEADS,
                    kv_len: pos_start + r + 1,
                    rows: 1,
                    top_k: TOP_K,
                    ratio: dims.ratio,
                },
                &tp,
            )?;
            rec.commit_and_wait()?;
            let s_diff = (0..nb)
                .filter(|&b| s3v[r * n_blocks + b].to_bits() != s1.as_f32()[b].to_bits())
                .count();
            let id_diff = (0..TOP_K)
                .filter(|&k| i3v[r * TOP_K + k] != ids1.as_u32()[k])
                .count();
            let o_diff = (0..aw)
                .filter(|&k| o3v[r * aw + k].to_bits() != o1.as_f32()[k].to_bits())
                .count();
            for b in (0..nb)
                .filter(|&b| s3v[r * n_blocks + b].to_bits() != s1.as_f32()[b].to_bits())
                .take(4)
            {
                println!(
                    "  diff blk={b} multi={:e} single={:e}",
                    s3v[r * n_blocks + b],
                    s1.as_f32()[b]
                );
            }
            println!(
                "IDXg kernels lib={lib_name} row={r} score_bit_diffs={s_diff}/{nb} id_diffs={id_diff} attn_bit_diffs={o_diff}/{aw}"
            );
            ensure!(
                s_diff == 0 && id_diff == 0 && o_diff == 0,
                "verify multi-linha != decode linha única (lib={lib_name}, row={r})"
            );
        }
    }
    Ok(())
}

/// Diagnóstico: encadeia verify(r=3)+commit sobre os tokens do AR e compara a
/// cada passo os logits com os do AR. `LLMH_IDXG_CHAIN=accept` (drafts certos,
/// commit 3) ou `reject` (drafts errados, commit 1 => rollback a cada passo).
#[test]
#[ignore = "GPU + pack; diagnóstico IDXg"]
fn verify_commit_chain_matches_ar() -> Result<()> {
    if std::env::var_os("LLMH_QSA_INDEXER").is_none() {
        // SAFETY: rodado isolado com --test-threads=1.
        unsafe { std::env::set_var("LLMH_QSA_INDEXER", "1") };
    }
    let mode = std::env::var("LLMH_IDXG_CHAIN").unwrap_or_else(|_| "accept".into());
    let prompt_name = std::env::var("LLMH_IDXG_PROMPT").unwrap_or_else(|_| "decode_1k".to_string());
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let text = fs::read_to_string(
        repo_root().join(format!("bench/decode_bench/prompts/{prompt_name}.txt")),
    )?;
    let prompt = encode_qwen4_chat_prompt(text.trim_end(), "off", &ranks)?;
    let mut engine = SpecMetalEngine::open(&pack, 2)?;
    engine.set_depth(0)?;
    let argmax = |l: &[f32]| -> u32 {
        let mut best = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[best] {
                best = i;
            }
        }
        best as u32
    };
    // AR: logits[i] = distribuição após ar[i-1]; ar[0] vem do prefill.
    let n = 64usize;
    let mut ar_tok = Vec::new();
    let mut ar_logits = Vec::new();
    let mut logits = LmEngine::prefill(&mut engine, &prompt)?;
    for _ in 0..n {
        let t = argmax(&logits);
        ar_tok.push(t);
        logits = LmEngine::decode(&mut engine, t)?;
        ar_logits.push(logits.clone()); // após ar[i]
    }
    LmEngine::prefill(&mut engine, &prompt)?;
    let vocab = ar_logits[0].len();
    let mut i = 0usize; // ar_tok[i] é o próximo token a entrar
    let mut first_bad = None;
    let (mut max_abs, mut sum_abs, mut count) = (0f32, 0f64, 0usize);
    while i + 3 <= n {
        let toks: Vec<u32> = if mode == "reject" {
            vec![ar_tok[i], 0, 0]
        } else {
            vec![ar_tok[i], ar_tok[i + 1], ar_tok[i + 2]]
        };
        let vr = engine.trunk_mut().verify_tokens(&toks)?;
        let commit = if mode == "reject" { 1 } else { 3 };
        for r in 0..commit {
            let v = &vr.logits[r * vocab..(r + 1) * vocab];
            let ar = &ar_logits[i + r];
            let diffs = v
                .iter()
                .zip(ar)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mad = v
                .iter()
                .zip(ar)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            max_abs = max_abs.max(mad);
            sum_abs += mad as f64;
            count += 1;
            if diffs != 0 && first_bad.is_none() {
                first_bad = Some(i + r);
                println!(
                    "IDXg chain mode={mode} first logits mismatch at ar index {} (row {r}) diffs={diffs}",
                    i + r
                );
            }
        }
        engine.trunk_mut().commit(commit)?;
        i += commit;
    }
    println!(
        "IDXg chain mode={mode} prompt={prompt_name} indexer={} checked={i} first_bad={first_bad:?} max_abs_logit_diff={max_abs:.4} mean_row_max_abs={:.4}",
        std::env::var("LLMH_QSA_INDEXER").unwrap_or_default(),
        sum_abs / count.max(1) as f64
    );
    Ok(())
}
