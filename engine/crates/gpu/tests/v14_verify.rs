#![cfg(target_os = "macos")]
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::{BenchGuard, bench_guard, metrics};
use gpu::metal_engine::{MetalEngine, V12StateSnapshot};
use gpu::mtp::MtpHead;
use gpu::verify::{self, MAX_VERIFY_ROWS, MIN_VERIFY_ROWS, unique_experts_per_layer};
use harness_io::npy::read_npy_i64;
use model::engine_api::LmEngine;
use model::model40::NUM_LAYERS;
use serde::{Deserialize, Serialize};
use serde_json::json;

const VOCAB: usize = 248_320;
const LOGITS_REL_L2_LIMIT: f64 = 1e-2;
const STATE_REL_L2_LIMIT: f64 = 1e-3;
const VERIFY3_OVER_DECODE1_LIMIT: f64 = 1.35;
const PROCESSES: usize = 3;
const WARMUP_STEPS: usize = 4;
const DECODE_BENCH_STEPS: usize = 16;
const VERIFY_BENCH_WINDOWS: usize = 12;
const ROLLBACK_BENCH_WINDOWS: usize = 12;
/// Criterion (d) (owner decision 2026-12-17, item 4): paired ratio
/// verify(3)/decode(1) measured alternately in the same process (paired in
/// the same process, still clock-sensitive: it rises in low-clock windows;
/// the blocking check is new/base via `bench/tools/ab_v14d.py`). `PAIRED_N` pairs (>= 5), each pair a block of
/// `PAIRED_BLOCK` decode steps and `PAIRED_BLOCK` verify(3) windows; the
/// order inside a pair alternates (ABBA) to cancel drift.
const PAIRED_N: usize = 8;
const PAIRED_BLOCK: usize = 4;

const CHILD_ENV: &str = "LLMH_V14_CHILD";
const CHILD_IDX_ENV: &str = "LLMH_V14_CHILD_IDX";
const CHILD_OUT_ENV: &str = "LLMH_V14_CHILD_OUT";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
}

fn pack_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_PACK") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/pack-aligned"))
}

fn dumps_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_DUMPS") {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is required")?;
    Ok(PathBuf::from(home).join(".cache/llm-homelab/dumps/v2"))
}

fn artifacts_dir() -> PathBuf {
    repo_root().join("docs/tasks/TASK-003-artifacts")
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let (ids, shape) = read_npy_i64(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        shape.len() == 1 && !ids.is_empty(),
        "{} must be non-empty [S]",
        path.display()
    );
    ids.into_iter()
        .map(|id| u32::try_from(id).with_context(|| format!("token {id} does not fit u32")))
        .collect()
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn bit_diff_count(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

// ---------------------------------------------------------------------------
// Minimal self-contained Tiktoken BPE encoder for `decode_1k.txt` (pure ASCII)
// ---------------------------------------------------------------------------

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

/// ASCII pre-tokenizer matching Qwen4 / cl100k_base chunks for plain English prose (`decode_1k.txt`).
fn split_ascii_pieces(text: &str) -> Vec<&[u8]> {
    let b = text.as_bytes();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        // Optional single leading non-alnum non-newline char followed by ASCII letters.
        let is_letter = |c: u8| c.is_ascii_alphabetic();
        let is_digit = |c: u8| c.is_ascii_digit();
        let is_nl = |c: u8| c == b'\r' || c == b'\n';

        // Contractions: 's, 't, 're, 've, 'm, 'll, 'd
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

        // [^\r\n\p{L}\p{N}]?\p{L}+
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

        // Single digit (Qwen4 splits digits individually: \p{N}).
        if is_digit(b[i]) {
            pieces.push(&b[i..i + 1]);
            i += 1;
            continue;
        }

        // Punctuation + optional trailing newlines:  ?[^\s\p{L}\p{N}]+[\r\n]*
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

        // Newline sequences
        if is_nl(b[i]) {
            let start = i;
            while i < b.len() && is_nl(b[i]) {
                i += 1;
            }
            pieces.push(&b[start..i]);
            continue;
        }

        // Trailing spaces
        let start = i;
        while i < b.len() && b[i].is_ascii_whitespace() && !is_nl(b[i]) {
            i += 1;
        }
        pieces.push(&b[start..i]);
    }
    pieces
}

fn bpe_encode_piece(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>) -> Result<Vec<u32>> {
    if let Some(&r) = ranks.get(piece) {
        return Ok(vec![r]);
    }
    let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
    while parts.len() > 1 {
        let mut best: Option<(u32, usize)> = None;
        for idx in 0..parts.len() - 1 {
            let slice = &piece[parts[idx].0..parts[idx + 1].1];
            if let Some(&rank) = ranks.get(slice) {
                if best.map_or(true, |(r, _)| rank < r) {
                    best = Some((rank, idx));
                }
            }
        }
        let Some((_, idx)) = best else {
            break;
        };
        parts[idx].1 = parts[idx + 1].1;
        parts.remove(idx + 1);
    }
    parts
        .into_iter()
        .map(|(s, e)| {
            ranks
                .get(&piece[s..e])
                .copied()
                .with_context(|| format!("missing tiktoken rank for {:?}", &piece[s..e]))
        })
        .collect()
}

fn tokenize_decode_1k(pack: &Path) -> Result<Vec<u32>> {
    let prompt_path = repo_root().join("bench/decode_bench/prompts/decode_1k.txt");
    let text = fs::read_to_string(&prompt_path)
        .with_context(|| format!("read {}", prompt_path.display()))?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let mut ids = Vec::with_capacity(1024);
    for piece in split_ascii_pieces(&text) {
        ids.extend(bpe_encode_piece(piece, &ranks)?);
    }
    Ok(ids)
}

// ---------------------------------------------------------------------------
// State comparison helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StateParitySummary {
    worst_gdn_conv_rel_l2: f64,
    worst_gdn_rec_rel_l2: f64,
    worst_qsa_k_rel_l2: f64,
    worst_qsa_v_rel_l2: f64,
    ple_conv_rel_l2: f64,
    ple_history_exact: bool,
    total_state_bit_diffs: usize,
    max_state_rel_l2: f64,
}

fn compare_states(
    reference: &[V12StateSnapshot],
    candidate: &[V12StateSnapshot],
    ref_ple: Option<&(Vec<f32>, [i64; 2])>,
    cand_ple: Option<&(Vec<f32>, [i64; 2])>,
) -> Result<StateParitySummary> {
    ensure!(
        reference.len() == NUM_LAYERS && candidate.len() == NUM_LAYERS,
        "expected {NUM_LAYERS} layer snapshots"
    );
    let mut worst_gdn_conv = 0.0f64;
    let mut worst_gdn_rec = 0.0f64;
    let mut worst_qsa_k = 0.0f64;
    let mut worst_qsa_v = 0.0f64;
    let mut total_bit_diffs = 0usize;

    for (r, c) in reference.iter().zip(candidate.iter()) {
        ensure!(r.layer == c.layer && r.kind == c.kind);
        ensure!(r.tensors.len() == 2 && c.tensors.len() == 2);
        ensure!(
            r.tensors[0].len() == c.tensors[0].len() && r.tensors[1].len() == c.tensors[1].len(),
            "layer {} ({}) state length mismatch: ref=({},{}) cand=({},{})",
            r.layer,
            r.kind,
            r.tensors[0].len(),
            r.tensors[1].len(),
            c.tensors[0].len(),
            c.tensors[1].len()
        );
        let m0 = metrics(&r.tensors[0], &c.tensors[0]);
        let m1 = metrics(&r.tensors[1], &c.tensors[1]);
        let bd0 = bit_diff_count(&r.tensors[0], &c.tensors[0]);
        let bd1 = bit_diff_count(&r.tensors[1], &c.tensors[1]);
        total_bit_diffs += bd0;
        total_bit_diffs += bd1;
        if r.kind == "gdn" {
            worst_gdn_conv = worst_gdn_conv.max(m0.rel_l2);
            worst_gdn_rec = worst_gdn_rec.max(m1.rel_l2);
        } else {
            worst_qsa_k = worst_qsa_k.max(m0.rel_l2);
            worst_qsa_v = worst_qsa_v.max(m1.rel_l2);
        }
    }

    let (ple_conv_rel_l2, ple_history_exact) = match (ref_ple, cand_ple) {
        (Some((rc, rh)), Some((cc, ch))) => {
            total_bit_diffs += bit_diff_count(rc, cc);
            (metrics(rc, cc).rel_l2, rh == ch)
        }
        (None, None) => (0.0, true),
        _ => anyhow::bail!("PLE presence mismatch between reference and candidate"),
    };

    let max_state_rel_l2 = worst_gdn_conv
        .max(worst_gdn_rec)
        .max(worst_qsa_k)
        .max(worst_qsa_v)
        .max(ple_conv_rel_l2);

    Ok(StateParitySummary {
        worst_gdn_conv_rel_l2: worst_gdn_conv,
        worst_gdn_rec_rel_l2: worst_gdn_rec,
        worst_qsa_k_rel_l2: worst_qsa_k,
        worst_qsa_v_rel_l2: worst_qsa_v,
        ple_conv_rel_l2,
        ple_history_exact,
        total_state_bit_diffs: total_bit_diffs,
        max_state_rel_l2,
    })
}

// ---------------------------------------------------------------------------
// Serializable report structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CriterionARow {
    regime: String,
    rows: usize,
    pos0: usize,
    row_rel_l2: Vec<f64>,
    row_bit_diffs: Vec<usize>,
    row_top1_match: Vec<bool>,
    gpu_argmax_match: bool,
    max_logits_rel_l2: f64,
    state: StateParitySummary,
    pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CriterionBRow {
    regime: String,
    rows: usize,
    n_accept: usize,
    logits_bit_diffs: usize,
    logits_rel_l2: f64,
    state_bit_diffs: usize,
    ple_history_exact: bool,
    rollback_ms: f64,
    pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MtpRollbackReport {
    keep_len: usize,
    after_truncate_len: usize,
    logits_bit_diffs: usize,
    hidden_bit_diffs: usize,
    pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct UniqueExpertsReport {
    rows: usize,
    windows: usize,
    mean_u_per_layer: f64,
    min_u_per_layer: f64,
    max_u_per_layer: f64,
    per_layer_mean: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PerfSample {
    decode1_wall_ms: f64,
    decode1_gpu_ms: f64,
    verify2_wall_ms: f64,
    verify2_gpu_ms: f64,
    verify3_wall_ms: f64,
    verify3_gpu_ms: f64,
    verify4_wall_ms: f64,
    verify4_gpu_ms: f64,
    verify3_over_decode1: f64,
    verify3_over_decode1_gpu: f64,
    rollback_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PairedRatio {
    /// Per pair: (decode(1) median ms, verify(3) median ms, ratio).
    pairs: Vec<(f64, f64, f64)>,
    median_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChildReport {
    process_idx: usize,
    on_ac: bool,
    bench_guard: BenchGuard,
    plan_stats_r2: (usize, usize, usize),
    plan_stats_r3: (usize, usize, usize),
    plan_stats_r4: (usize, usize, usize),
    perf_p3: PerfSample,
    paired_p3: PairedRatio,
    perf_decode_1k_diag: Option<PerfSample>,
    criterion_a: Vec<CriterionARow>,
    criterion_b: Vec<CriterionBRow>,
    determinism_r3_bit_identical: bool,
    mtp_rollback: Option<MtpRollbackReport>,
    decode_1k_tokens: usize,
    unique_experts: Vec<UniqueExpertsReport>,
}

// ---------------------------------------------------------------------------
// Benchmarks & Correctness Runners
// ---------------------------------------------------------------------------

fn run_perf_sample(engine: &mut MetalEngine, prompt: &[u32]) -> Result<PerfSample> {
    // 1. Decode(1) baseline
    let first_logits = engine.prefill(prompt)?;
    let mut tok = argmax(&first_logits);
    for _ in 0..WARMUP_STEPS {
        let logits = engine.decode(tok)?;
        tok = argmax(&logits);
    }
    let mut dec_wall = Vec::with_capacity(DECODE_BENCH_STEPS);
    let mut dec_gpu = Vec::with_capacity(DECODE_BENCH_STEPS);
    let mut continuation = Vec::with_capacity(DECODE_BENCH_STEPS + 64);
    for _ in 0..DECODE_BENCH_STEPS {
        let t0 = Instant::now();
        let logits = engine.decode(tok)?;
        dec_wall.push(t0.elapsed().as_secs_f64() * 1e3);
        dec_gpu.push(engine.last_gpu_seconds().unwrap_or(0.0) * 1e3);
        tok = argmax(&logits);
        continuation.push(tok);
    }
    while continuation.len() < 64 {
        let logits = engine.decode(tok)?;
        tok = argmax(&logits);
        continuation.push(tok);
    }

    // 2. Verify(r) for r = 2, 3, 4 (commit(r) zero-copy advance)
    let mut v_wall = [0.0f64; 3];
    let mut v_gpu = [0.0f64; 3];
    for (slot, r) in [2usize, 3, 4].into_iter().enumerate() {
        engine.prefill(prompt)?;
        // Warmup 2 verify windows
        for w in 0..2 {
            let chunk = &continuation[w * r..(w + 1) * r];
            let _ = engine.verify_tokens(chunk)?;
            engine.commit(r)?;
        }
        let mut ws = Vec::with_capacity(VERIFY_BENCH_WINDOWS);
        let mut gs = Vec::with_capacity(VERIFY_BENCH_WINDOWS);
        for w in 0..VERIFY_BENCH_WINDOWS {
            let off = ((w + 2) * r) % (continuation.len() - r);
            let chunk = &continuation[off..off + r];
            let t0 = Instant::now();
            let res = engine.verify_tokens(chunk)?;
            ws.push(t0.elapsed().as_secs_f64() * 1e3);
            gs.push(res.gpu_seconds.unwrap_or(0.0) * 1e3);
            engine.commit(r)?;
        }
        v_wall[slot] = median(&ws);
        v_gpu[slot] = median(&gs);
    }

    // 3. Rollback timing (verify(3) + commit(1))
    engine.prefill(prompt)?;
    let mut rb_ms = Vec::with_capacity(ROLLBACK_BENCH_WINDOWS);
    for w in 0..ROLLBACK_BENCH_WINDOWS + 2 {
        let off = (w * 3) % (continuation.len() - 3);
        let chunk = &continuation[off..off + 3];
        let _ = engine.verify_tokens(chunk)?;
        engine.commit(1)?;
        if w >= 2 {
            if let Some(ms) = engine.last_rollback_ms() {
                rb_ms.push(ms);
            }
        }
    }

    let decode1_wall_ms = median(&dec_wall);
    let decode1_gpu_ms = median(&dec_gpu);
    Ok(PerfSample {
        decode1_wall_ms,
        decode1_gpu_ms,
        verify2_wall_ms: v_wall[0],
        verify2_gpu_ms: v_gpu[0],
        verify3_wall_ms: v_wall[1],
        verify3_gpu_ms: v_gpu[1],
        verify4_wall_ms: v_wall[2],
        verify4_gpu_ms: v_gpu[2],
        verify3_over_decode1: v_wall[1] / decode1_wall_ms,
        verify3_over_decode1_gpu: if decode1_gpu_ms > 0.0 {
            v_gpu[1] / decode1_gpu_ms
        } else {
            0.0
        },
        rollback_ms: median(&rb_ms),
    })
}

fn check_criterion_a(
    engine: &mut MetalEngine,
    prompt: &[u32],
    draft: &[u32],
    regime: &str,
) -> Result<CriterionARow> {
    let rows = draft.len();
    let pos0 = prompt.len();

    // Reference: r sequential M=1 decodes.
    engine.prefill(prompt)?;
    let mut ref_logits = Vec::with_capacity(rows * VOCAB);
    for &tok in draft {
        let logits = engine.decode(tok)?;
        ref_logits.extend_from_slice(&logits);
    }
    let ref_states = engine.v12_state_snapshot();
    let ref_ple = engine.ple_state_snapshot();

    // Candidate: single verify(draft) + commit(r).
    engine.prefill(prompt)?;
    let cand = engine.verify_tokens(draft)?;
    engine.commit(rows)?;
    let cand_states = engine.v12_state_snapshot();
    let cand_ple = engine.ple_state_snapshot();

    let mut row_rel_l2 = Vec::with_capacity(rows);
    let mut row_bit_diffs = Vec::with_capacity(rows);
    let mut row_top1_match = Vec::with_capacity(rows);
    let mut gpu_argmax_match = true;
    for i in 0..rows {
        let r_row = &ref_logits[i * VOCAB..(i + 1) * VOCAB];
        let c_row = &cand.logits[i * VOCAB..(i + 1) * VOCAB];
        let m = metrics(r_row, c_row);
        row_rel_l2.push(m.rel_l2);
        row_bit_diffs.push(bit_diff_count(r_row, c_row));
        let r_top1 = argmax(r_row);
        let c_top1 = argmax(c_row);
        row_top1_match.push(r_top1 == c_top1);
        if cand.argmax_tokens[i] != c_top1 {
            gpu_argmax_match = false;
        }
    }
    let max_logits_rel_l2 = row_rel_l2.iter().copied().fold(0.0f64, f64::max);
    let state = compare_states(
        &ref_states,
        &cand_states,
        ref_ple.as_ref(),
        cand_ple.as_ref(),
    )?;
    let pass = max_logits_rel_l2 <= LOGITS_REL_L2_LIMIT
        && row_top1_match.iter().all(|&ok| ok)
        && gpu_argmax_match
        && state.max_state_rel_l2 <= STATE_REL_L2_LIMIT
        && state.ple_history_exact;

    println!(
        "  [Crit(a) {regime} r={rows}] max_logit_rel_l2={max_logits_rel_l2:.3e} bit_diffs={row_bit_diffs:?} top1_ok={} max_state_rel_l2={:.3e} state_bit_diffs={} pass={pass}",
        row_top1_match.iter().all(|&ok| ok),
        state.max_state_rel_l2,
        state.total_state_bit_diffs
    );
    Ok(CriterionARow {
        regime: regime.to_string(),
        rows,
        pos0,
        row_rel_l2,
        row_bit_diffs,
        row_top1_match,
        gpu_argmax_match,
        max_logits_rel_l2,
        state,
        pass,
    })
}

fn check_criterion_b(
    engine: &mut MetalEngine,
    prompt: &[u32],
    accepted_prefix: &[u32],
    bad_suffix: &[u32],
    correct_tok: u32,
    regime: &str,
) -> Result<CriterionBRow> {
    let n_accept = accepted_prefix.len();
    let rows = n_accept + bad_suffix.len();
    ensure!(n_accept < rows);
    let mut draft = Vec::with_capacity(rows);
    draft.extend_from_slice(accepted_prefix);
    draft.extend_from_slice(bad_suffix);

    // Baseline: never ran speculative verify; only M=1 decode(accepted_prefix) + decode(correct_tok).
    engine.prefill(prompt)?;
    for &tok in accepted_prefix {
        let _ = engine.decode(tok)?;
    }
    let base_logits = engine.decode(correct_tok)?;
    let base_states = engine.v12_state_snapshot();
    let base_ple = engine.ple_state_snapshot();

    // Candidate: verify(draft) + commit(n_accept) + decode(correct_tok).
    engine.prefill(prompt)?;
    let _ = engine.verify(&draft)?;
    engine.commit(n_accept)?;
    let rollback_ms = engine.last_rollback_ms().unwrap_or(0.0);
    let cand_logits = engine.decode(correct_tok)?;
    let cand_states = engine.v12_state_snapshot();
    let cand_ple = engine.ple_state_snapshot();

    let logits_bit_diffs = bit_diff_count(&base_logits, &cand_logits);
    let logits_rel_l2 = metrics(&base_logits, &cand_logits).rel_l2;
    let state = compare_states(
        &base_states,
        &cand_states,
        base_ple.as_ref(),
        cand_ple.as_ref(),
    )?;
    let pass = logits_bit_diffs == 0 && state.total_state_bit_diffs == 0 && state.ple_history_exact;

    println!(
        "  [Crit(b) {regime} r={rows} j={n_accept}] logits_bit_diffs={logits_bit_diffs} state_bit_diffs={} ple_hist_ok={} rollback={rollback_ms:.3}ms pass={pass}",
        state.total_state_bit_diffs, state.ple_history_exact
    );
    Ok(CriterionBRow {
        regime: regime.to_string(),
        rows,
        n_accept,
        logits_bit_diffs,
        logits_rel_l2,
        state_bit_diffs: state.total_state_bit_diffs,
        ple_history_exact: state.ple_history_exact,
        rollback_ms,
        pass,
    })
}

fn check_mtp_rollback(
    pack: &Path,
    engine: &mut MetalEngine,
    prompt: &[u32],
    draft: &[u32],
    correct_tok: u32,
) -> Result<MtpRollbackReport> {
    let mut mtp_base = MtpHead::open(pack)?;
    let mut mtp_cand = MtpHead::open(pack)?;

    engine.prefill(prompt)?;
    let verified = engine.verify_tokens(draft)?;
    let h0 = &verified.pre_mixer_hidden[0..8192];
    let h1 = &verified.pre_mixer_hidden[8192..2 * 8192];
    let h2 = &verified.pre_mixer_hidden[2 * 8192..3 * 8192];

    // Both MTP heads commit row 0 (`keep_len = 1`).
    let _ = mtp_base.update_history(h0, &[draft[0]])?;
    let _ = mtp_cand.update_history(h0, &[draft[0]])?;

    // Speculative draft advances `mtp_cand` by 2 extra rows that get rejected.
    let _ = mtp_cand.draft(h1, draft[1])?;
    let _ = mtp_cand.draft(h2, draft[2])?;
    ensure!(mtp_cand.cache_len() == 3);

    // Commit n_accept = 1 on trunk + truncate MTP KV cache back to keep_len = 1.
    engine.commit_with_mtp(1, &mut mtp_cand, 1)?;
    let after_truncate_len = mtp_cand.cache_len();
    ensure!(after_truncate_len == 1);

    // Next MTP draft on the accepted hidden state + corrected token must be bit-identical!
    let base_out = mtp_base.draft(h1, correct_tok)?;
    let cand_out = mtp_cand.draft(h1, correct_tok)?;
    let logits_bit_diffs = bit_diff_count(&base_out.logits, &cand_out.logits);
    let hidden_bit_diffs = bit_diff_count(&base_out.h_pre_mixer, &cand_out.h_pre_mixer);
    let pass = after_truncate_len == 1 && logits_bit_diffs == 0 && hidden_bit_diffs == 0;
    println!(
        "  [Crit(b) MTP rollback] keep=1 len={after_truncate_len} logits_bit_diffs={logits_bit_diffs} hidden_bit_diffs={hidden_bit_diffs} pass={pass}"
    );
    Ok(MtpRollbackReport {
        keep_len: 1,
        after_truncate_len,
        logits_bit_diffs,
        hidden_bit_diffs,
        pass,
    })
}

fn measure_unique_experts(
    engine: &mut MetalEngine,
    prompt: &[u32],
    continuation: &[u32],
) -> Result<Vec<UniqueExpertsReport>> {
    let mut reports = Vec::new();
    for r in [2usize, 3, 4] {
        let windows = continuation.len() / r;
        ensure!(windows >= 4, "need at least 4 verify windows for U({r})");
        engine.prefill(prompt)?;
        let mut layer_sums = vec![0.0f64; NUM_LAYERS];
        for w in 0..windows {
            let chunk = &continuation[w * r..(w + 1) * r];
            let _ = engine.verify_tokens(chunk)?;
            let per_layer = unique_experts_per_layer(&engine.last_verify_experts()?);
            ensure!(per_layer.len() == NUM_LAYERS);
            for (l, &u) in per_layer.iter().enumerate() {
                layer_sums[l] += u as f64;
            }
            engine.commit(r)?;
        }
        let per_layer_mean: Vec<f64> = layer_sums.iter().map(|s| s / windows as f64).collect();
        let mean_u = per_layer_mean.iter().sum::<f64>() / NUM_LAYERS as f64;
        let min_u = per_layer_mean.iter().copied().fold(f64::INFINITY, f64::min);
        let max_u = per_layer_mean
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  [Crit(c) U({r}) on decode_1k ({windows} windows)] mean={mean_u:.2} min_layer={min_u:.2} max_layer={max_u:.2} (max possible={})",
            r * 8
        );
        reports.push(UniqueExpertsReport {
            rows: r,
            windows,
            mean_u_per_layer: mean_u,
            min_u_per_layer: min_u,
            max_u_per_layer: max_u,
            per_layer_mean,
        });
    }
    Ok(reports)
}

fn run_paired_ratio(engine: &mut MetalEngine, prompt: &[u32]) -> Result<PairedRatio> {
    // Tokens for the verify windows: greedy continuation of the prompt (the
    // content only matters for routing realism, as in `run_perf_sample`).
    let first_logits = engine.prefill(prompt)?;
    let mut tok = argmax(&first_logits);
    let mut continuation = Vec::with_capacity(64);
    while continuation.len() < 64 {
        let logits = engine.decode(tok)?;
        tok = argmax(&logits);
        continuation.push(tok);
    }

    let first_logits = engine.prefill(prompt)?;
    let mut tok = argmax(&first_logits);
    let mut win = 0usize;
    let decode_block = |engine: &mut MetalEngine, tok: &mut u32| -> Result<f64> {
        let mut ms = Vec::with_capacity(PAIRED_BLOCK);
        for _ in 0..PAIRED_BLOCK {
            let t0 = Instant::now();
            let logits = engine.decode(*tok)?;
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            *tok = argmax(&logits);
        }
        Ok(median(&ms))
    };
    let verify_block = |engine: &mut MetalEngine, win: &mut usize| -> Result<f64> {
        let mut ms = Vec::with_capacity(PAIRED_BLOCK);
        for _ in 0..PAIRED_BLOCK {
            let off = (*win * 3) % (continuation.len() - 3);
            *win += 1;
            let chunk = &continuation[off..off + 3];
            let t0 = Instant::now();
            let _ = engine.verify_tokens(chunk)?;
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            engine.commit(3)?;
        }
        Ok(median(&ms))
    };
    // Warmup: one block of each.
    decode_block(engine, &mut tok)?;
    verify_block(engine, &mut win)?;

    let mut pairs = Vec::with_capacity(PAIRED_N);
    for i in 0..PAIRED_N {
        let (d, v) = if i % 2 == 0 {
            let d = decode_block(engine, &mut tok)?;
            (d, verify_block(engine, &mut win)?)
        } else {
            let v = verify_block(engine, &mut win)?;
            (decode_block(engine, &mut tok)?, v)
        };
        pairs.push((d, v, v / d));
    }
    let median_ratio = median(&pairs.iter().map(|p| p.2).collect::<Vec<_>>());
    Ok(PairedRatio {
        pairs,
        median_ratio,
    })
}

fn run_child(process_idx: usize) -> Result<ChildReport> {
    let parity_only = std::env::var("LLMH_GATE_PARITY_ONLY").is_ok_and(|v| v == "1");
    let guard = bench_guard()?;
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let p3 = read_ids(&dumps.join("P3/ids.npy"))?;
    let on_ac = guard.is_ac();

    let mut engine = MetalEngine::open(&pack)?;
    engine.prepare_verify()?;
    let plan_stats_r2 = engine.verify_plan_stats(2).context("missing r=2 plan")?;
    let plan_stats_r3 = engine.verify_plan_stats(3).context("missing r=3 plan")?;
    let plan_stats_r4 = engine.verify_plan_stats(4).context("missing r=4 plan")?;

    let (perf_p3, paired_p3) = if parity_only {
        println!(
            "  [proc {process_idx}] [LLMH_GATE_PARITY_ONLY=1] skipping timing-only passes; Crit(a)/Crit(b)/Det/MTP enforced"
        );
        (
            PerfSample {
                decode1_wall_ms: 0.0,
                decode1_gpu_ms: 0.0,
                verify2_wall_ms: 0.0,
                verify2_gpu_ms: 0.0,
                verify3_wall_ms: 0.0,
                verify3_gpu_ms: 0.0,
                verify4_wall_ms: 0.0,
                verify4_gpu_ms: 0.0,
                verify3_over_decode1: 0.0,
                verify3_over_decode1_gpu: 0.0,
                rollback_ms: 0.0,
            },
            PairedRatio {
                pairs: Vec::new(),
                median_ratio: 0.0,
            },
        )
    } else {
        // Run apples-to-apples performance sample on P3 first (fresh GPU state in each child).
        let perf_p3 = run_perf_sample(&mut engine, &p3)?;
        println!(
            "  [proc {process_idx}] P3 decode(1)={:.3}ms (gpu {:.3}ms) | verify(2)={:.3}ms verify(3)={:.3}ms (gpu {:.3}ms) verify(4)={:.3}ms | ratio={:.4}x (gpu {:.4}x) | rollback={:.3}ms",
            perf_p3.decode1_wall_ms,
            perf_p3.decode1_gpu_ms,
            perf_p3.verify2_wall_ms,
            perf_p3.verify3_wall_ms,
            perf_p3.verify3_gpu_ms,
            perf_p3.verify4_wall_ms,
            perf_p3.verify3_over_decode1,
            perf_p3.verify3_over_decode1_gpu,
            perf_p3.rollback_ms,
        );

        let paired_p3 = run_paired_ratio(&mut engine, &p3)?;
        println!(
            "  [proc {process_idx}] P3 paired verify(3)/decode(1): median={:.4}x pairs={:?}",
            paired_p3.median_ratio,
            paired_p3
                .pairs
                .iter()
                .map(|p| format!("{:.3}/{:.3}={:.4}", p.1, p.0, p.2))
                .collect::<Vec<_>>(),
        );
        (perf_p3, paired_p3)
    };

    let mut criterion_a = Vec::new();
    let mut criterion_b = Vec::new();
    let mut determinism_r3_bit_identical = true;
    let mut mtp_rollback = None;
    let mut unique_experts = Vec::new();
    let mut decode_1k_tokens = 0usize;
    let mut perf_decode_1k_diag = None;

    if process_idx == 0 {
        // Generate realistic greedy tokens after P3.
        let first_logits = engine.prefill(&p3)?;
        let mut greedy = Vec::with_capacity(8);
        let mut tok = argmax(&first_logits);
        for _ in 0..8 {
            greedy.push(tok);
            let logits = engine.decode(tok)?;
            tok = argmax(&logits);
        }

        // Criterion (a): P3 (1-pass SDPA), r ∈ {2, 3, 4}
        for r in [2usize, 3, 4] {
            criterion_a.push(check_criterion_a(
                &mut engine,
                &p3,
                &greedy[..r],
                "P3_1pass",
            )?);
        }

        // Determinism of verify(3)
        engine.prefill(&p3)?;
        let det1 = engine.verify(&greedy[..3])?;
        engine.commit(3)?;
        engine.prefill(&p3)?;
        let det2 = engine.verify(&greedy[..3])?;
        engine.commit(3)?;
        determinism_r3_bit_identical = bit_diff_count(&det1, &det2) == 0;
        println!("  [Determinism verify(3)] bit_identical={determinism_r3_bit_identical}");

        // Criterion (b): P3 (1-pass SDPA), r=3 (j=0,1,2) and r=4 (j=0,1,2,3)
        let bad_pool: [u32; 4] = [42, 1337, 9999, 27182];
        for r in [3usize, 4] {
            for j in 0..r {
                let prefix = &greedy[..j];
                let bad_suffix: Vec<u32> = (0..(r - j))
                    .map(|k| {
                        let cand = bad_pool[k];
                        if cand == greedy[j + k] {
                            cand + 1
                        } else {
                            cand
                        }
                    })
                    .collect();
                let correct_tok = greedy[j];
                criterion_b.push(check_criterion_b(
                    &mut engine,
                    &p3,
                    prefix,
                    &bad_suffix,
                    correct_tok,
                    "P3_1pass",
                )?);
            }
        }

        // Criterion (b) MTP cache truncation via commit_with_mtp
        let draft3 = [greedy[0], bad_pool[0], bad_pool[1]];
        mtp_rollback = Some(check_mtp_rollback(
            &pack,
            &mut engine,
            &p3,
            &draft3,
            greedy[1],
        )?);

        // Tokenize decode_1k and verify 2-pass SDPA regime + Criterion (c) U(r)
        let decode_1k = tokenize_decode_1k(&pack)?;
        decode_1k_tokens = decode_1k.len();
        println!("  [decode_1k] tokenized to {decode_1k_tokens} tokens");

        // Advance to 1024 tokens so verify(3) runs in the 2-pass SDPA regime (kv_len >= 1024).
        let mut prompt_2pass = decode_1k.clone();
        let logits_1k = engine.prefill(&decode_1k)?;
        let mut t = argmax(&logits_1k);
        let mut cont_1k = Vec::with_capacity(48);
        for _ in 0..48 {
            cont_1k.push(t);
            let lg = engine.decode(t)?;
            t = argmax(&lg);
        }
        let mut idx_fill = 0usize;
        while prompt_2pass.len() < 1024 {
            prompt_2pass.push(cont_1k[idx_fill]);
            idx_fill += 1;
        }
        let draft_2pass = &cont_1k[idx_fill..idx_fill + 3];
        criterion_a.push(check_criterion_a(
            &mut engine,
            &prompt_2pass,
            draft_2pass,
            "decode_1k_2pass",
        )?);
        criterion_b.push(check_criterion_b(
            &mut engine,
            &prompt_2pass,
            &draft_2pass[..1],
            &[42, 1337],
            draft_2pass[1],
            "decode_1k_2pass",
        )?);

        if !parity_only {
            // Criterion (c): U(r) for r ∈ {2, 3, 4} over 24 generated tokens after decode_1k.
            unique_experts = measure_unique_experts(&mut engine, &decode_1k, &cont_1k[..24])?;

            // Diagnostic perf sample at 1k+ context (2-pass SDPA)
            let perf_1k = run_perf_sample(&mut engine, &prompt_2pass)?;
            println!(
                "  [diag 2-pass kL=1024] decode(1)={:.3}ms verify(3)={:.3}ms ratio={:.4}x rollback={:.3}ms",
                perf_1k.decode1_wall_ms,
                perf_1k.verify3_wall_ms,
                perf_1k.verify3_over_decode1,
                perf_1k.rollback_ms,
            );
            perf_decode_1k_diag = Some(perf_1k);
        }
    }

    Ok(ChildReport {
        process_idx,
        on_ac,
        bench_guard: guard,
        plan_stats_r2,
        plan_stats_r3,
        plan_stats_r4,
        perf_p3,
        paired_p3,
        perf_decode_1k_diag,
        criterion_a,
        criterion_b,
        determinism_r3_bit_identical,
        mtp_rollback,
        decode_1k_tokens,
        unique_experts,
    })
}

// ---------------------------------------------------------------------------
// Unit tests (no pack required)
// ---------------------------------------------------------------------------

#[test]
fn v14_constants_and_zero_atomics() {
    assert_eq!(MIN_VERIFY_ROWS, 2);
    assert_eq!(MAX_VERIFY_ROWS, 4);
    assert!(!verify::KERNEL_SOURCE.contains("atomic_"));
    assert_eq!(LOGITS_REL_L2_LIMIT, 1e-2);
    assert_eq!(STATE_REL_L2_LIMIT, 1e-3);
    assert_eq!(VERIFY3_OVER_DECODE1_LIMIT, 1.35);
    assert!(PAIRED_N >= 5);
}

#[test]
fn v14_bpe_helpers_roundtrip() -> Result<()> {
    assert_eq!(decode_base64("SGVsbG8=")?, b"Hello");
    assert_eq!(decode_base64("IQ==")?, b"!");
    let pieces = split_ascii_pieces("A local engine.\nDecode 1k.");
    assert!(!pieces.is_empty());
    assert_eq!(pieces.concat(), b"A local engine.\nDecode 1k.");
    Ok(())
}

// ---------------------------------------------------------------------------
// Full real-pack GPU gate (N=3 child processes)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "GPU gate V14; run under lockf with --release --ignored --nocapture"]
fn v14_verify_gate() -> Result<()> {
    if std::env::var(CHILD_ENV).as_deref() == Ok("1") {
        let idx: usize = std::env::var(CHILD_IDX_ENV)
            .unwrap_or_else(|_| "0".into())
            .parse()
            .unwrap_or(0);
        let out_path = std::env::var(CHILD_OUT_ENV).context("CHILD_OUT_ENV missing")?;
        let report = run_child(idx)?;
        fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
        return Ok(());
    }

    let parity_only = std::env::var("LLMH_GATE_PARITY_ONLY").is_ok_and(|v| v == "1");
    let n_procs = if parity_only { 1 } else { PROCESSES };
    let guard = bench_guard()?;
    let exe = std::env::current_exe()?;
    let mut runs = Vec::with_capacity(n_procs);
    for idx in 0..n_procs {
        let out_file =
            std::env::temp_dir().join(format!("llmh-v14-{}-{}.json", std::process::id(), idx));
        let status = Command::new(&exe)
            .args(["--exact", "v14_verify_gate", "--ignored", "--nocapture"])
            .env(CHILD_ENV, "1")
            .env(CHILD_IDX_ENV, idx.to_string())
            .env(CHILD_OUT_ENV, &out_file)
            .status()
            .with_context(|| format!("spawn V14 child {idx}"))?;
        ensure!(status.success(), "V14 child {idx} failed with {status}");
        let data = fs::read(&out_file)?;
        let _ = fs::remove_file(&out_file);
        runs.push(serde_json::from_slice::<ChildReport>(&data)?);
    }

    let med = |f: fn(&ChildReport) -> f64| median(&runs.iter().map(f).collect::<Vec<_>>());
    let decode1_wall_ms = med(|r| r.perf_p3.decode1_wall_ms);
    let decode1_gpu_ms = med(|r| r.perf_p3.decode1_gpu_ms);
    let verify2_wall_ms = med(|r| r.perf_p3.verify2_wall_ms);
    let verify2_gpu_ms = med(|r| r.perf_p3.verify2_gpu_ms);
    let verify3_wall_ms = med(|r| r.perf_p3.verify3_wall_ms);
    let verify3_gpu_ms = med(|r| r.perf_p3.verify3_gpu_ms);
    let verify4_wall_ms = med(|r| r.perf_p3.verify4_wall_ms);
    let verify4_gpu_ms = med(|r| r.perf_p3.verify4_gpu_ms);
    let verify3_over_decode1 = med(|r| r.perf_p3.verify3_over_decode1);
    let verify3_over_decode1_gpu = med(|r| r.perf_p3.verify3_over_decode1_gpu);
    let rollback_ms = med(|r| r.perf_p3.rollback_ms);
    let verify3_over_decode1_paired = med(|r| r.paired_p3.median_ratio);

    let r0 = &runs[0];
    let crit_a_ok = !r0.criterion_a.is_empty() && r0.criterion_a.iter().all(|c| c.pass);
    let crit_b_ok = !r0.criterion_b.is_empty() && r0.criterion_b.iter().all(|c| c.pass);
    let mtp_ok = r0.mtp_rollback.as_ref().map_or(false, |m| m.pass);
    let det_ok = r0.determinism_r3_bit_identical;
    // Criterion (d) (owner decision 2026-12-17 on IDXv, item 3): the blocking
    // check is the new/base ratio of `V14.verify3_over_decode1_paired` in the
    // same window (`bench/tools/ab_v14d.py`, ABBA, N >= 5, A/A <= 1%). The
    // 1.35 ceiling is informative: recorded in the JSON, never fails here.
    let crit_d_ceiling_ok = verify3_over_decode1_paired <= VERIFY3_OVER_DECODE1_LIMIT;
    let ac_ok = runs.iter().all(|r| r.on_ac);

    let u2 = r0
        .unique_experts
        .iter()
        .find(|u| u.rows == 2)
        .map(|u| u.mean_u_per_layer)
        .unwrap_or(0.0);
    let u3 = r0
        .unique_experts
        .iter()
        .find(|u| u.rows == 3)
        .map(|u| u.mean_u_per_layer)
        .unwrap_or(0.0);
    let u4 = r0
        .unique_experts
        .iter()
        .find(|u| u.rows == 4)
        .map(|u| u.mean_u_per_layer)
        .unwrap_or(0.0);

    let max_logit_rel_l2 = r0
        .criterion_a
        .iter()
        .map(|c| c.max_logits_rel_l2)
        .fold(0.0f64, f64::max);
    let max_state_rel_l2 = r0
        .criterion_a
        .iter()
        .map(|c| c.state.max_state_rel_l2)
        .fold(0.0f64, f64::max);

    let art = artifacts_dir();
    fs::create_dir_all(art.join("ratchet_pending"))?;

    let compare_doc = json!({
        "test": "v14_verify",
        "pass": crit_a_ok && crit_b_ok && mtp_ok && det_ok,
        "criterion_a_pass": crit_a_ok,
        "criterion_b_pass": crit_b_ok,
        "mtp_rollback_pass": mtp_ok,
        "determinism_r3_bit_identical": det_ok,
        "max_logits_rel_l2": max_logit_rel_l2,
        "max_state_rel_l2": max_state_rel_l2,
        "limits": {
            "logits_rel_l2": LOGITS_REL_L2_LIMIT,
            "state_rel_l2": STATE_REL_L2_LIMIT,
        },
        "criterion_a": r0.criterion_a,
        "criterion_b": r0.criterion_b,
        "mtp_rollback": r0.mtp_rollback,
        "decode_1k_tokens": r0.decode_1k_tokens,
    });
    fs::write(
        art.join("compare_V14.json"),
        serde_json::to_vec_pretty(&compare_doc)?,
    )?;

    let bench_doc = json!({
        "test": "v14_verify",
        "processes": PROCESSES,
        "on_ac_all": ac_ok,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
        "plan_stats": {
            "r2": {"dispatches_1pass": r0.plan_stats_r2.0, "waves_1pass": r0.plan_stats_r2.1, "barriers_1pass": r0.plan_stats_r2.2},
            "r3": {"dispatches_1pass": r0.plan_stats_r3.0, "waves_1pass": r0.plan_stats_r3.1, "barriers_1pass": r0.plan_stats_r3.2},
            "r4": {"dispatches_1pass": r0.plan_stats_r4.0, "waves_1pass": r0.plan_stats_r4.1, "barriers_1pass": r0.plan_stats_r4.2},
        },
        "metrics": {
            "V14.decode1_ms": decode1_wall_ms,
            "V14.decode1_gpu_ms": decode1_gpu_ms,
            "V14.verify2_ms": verify2_wall_ms,
            "V14.verify2_gpu_ms": verify2_gpu_ms,
            "V14.verify3_ms": verify3_wall_ms,
            "V14.verify3_gpu_ms": verify3_gpu_ms,
            "V14.verify4_ms": verify4_wall_ms,
            "V14.verify4_gpu_ms": verify4_gpu_ms,
            "V14.verify3_over_decode1": verify3_over_decode1,
            "V14.verify3_over_decode1_gpu": verify3_over_decode1_gpu,
            "V14.verify3_over_decode1_paired": verify3_over_decode1_paired,
            "V14.rollback_ms": rollback_ms,
            "V14.unique_experts_r2": u2,
            "V14.unique_experts_r3": u3,
            "V14.unique_experts_r4": u4,
        },
        "criterion_d_limit": VERIFY3_OVER_DECODE1_LIMIT,
        "criterion_d_limit_informative": true,
        "criterion_d_metric": "V14.verify3_over_decode1_paired",
        "criterion_d_paired_n": PAIRED_N,
        "criterion_d_paired_block": PAIRED_BLOCK,
        "criterion_d_ceiling_pass": crit_d_ceiling_ok,
        "criterion_d_blocking": "bench/tools/ab_v14d.py: new/base of V14.verify3_over_decode1_paired <= 1.01 with A/A <= 1% (ABBA, N >= 5 per arm, same window)",
        "unique_experts_decode_1k": r0.unique_experts,
        "perf_decode_1k_diag": r0.perf_decode_1k_diag,
        "per_process": runs.iter().map(|r| json!({
            "process_idx": r.process_idx,
            "on_ac": r.on_ac,
            "perf_p3": r.perf_p3,
            "paired_p3": r.paired_p3,
        })).collect::<Vec<_>>(),
    });
    fs::write(
        art.join("bench_V14.json"),
        serde_json::to_vec_pretty(&bench_doc)?,
    )?;

    let ratchet_pending = json!({
        "metrics": [
            {
                "best": verify3_over_decode1,
                "direction": "min",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V14.json",
                "kind": "path",
                "name": "V14.verify3_over_decode1",
                "path": ["metrics", "V14.verify3_over_decode1"]
            },
            {
                "best": verify3_wall_ms,
                "direction": "min",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V14.json",
                "kind": "path",
                "name": "V14.verify3_ms",
                "path": ["metrics", "V14.verify3_ms"]
            },
            {
                "best": rollback_ms,
                "direction": "min",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V14.json",
                "kind": "path",
                "name": "V14.rollback_ms",
                "path": ["metrics", "V14.rollback_ms"]
            },
            {
                "best": u3,
                "direction": "min",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V14.json",
                "kind": "path",
                "name": "V14.unique_experts_r3",
                "path": ["metrics", "V14.unique_experts_r3"]
            }
        ]
    });
    fs::write(
        art.join("ratchet_pending/V14.json"),
        serde_json::to_vec_pretty(&ratchet_pending)?,
    )?;

    println!(
        "\n=== V14 SUMMARY (median N={n_procs}, parity_only={parity_only}, AC={ac_ok}) ===\n  decode(1)={decode1_wall_ms:.3}ms (gpu {decode1_gpu_ms:.3}ms)\n  verify(2)={verify2_wall_ms:.3}ms verify(3)={verify3_wall_ms:.3}ms (gpu {verify3_gpu_ms:.3}ms) verify(4)={verify4_wall_ms:.3}ms\n  verify(3)/decode(1)={verify3_over_decode1:.4}x (gpu {verify3_over_decode1_gpu:.4}x, informative)\n  paired verify(3)/decode(1)={verify3_over_decode1_paired:.4}x (N={PAIRED_N}, informative ceiling {VERIFY3_OVER_DECODE1_LIMIT}x)\n  rollback={rollback_ms:.3}ms\n  U(2)={u2:.2} U(3)={u3:.2} U(4)={u4:.2}\n  Crit(a)={crit_a_ok} Crit(b)={crit_b_ok} MTP={mtp_ok} Det={det_ok} Crit(d) ceiling (informative)={crit_d_ceiling_ok}; blocking (d) = bench/tools/ab_v14d.py"
    );

    ensure!(crit_a_ok, "Criterion (a) failed");
    ensure!(crit_b_ok, "Criterion (b) failed");
    ensure!(mtp_ok, "MTP cache rollback failed");
    ensure!(det_ok, "verify(3) determinism failed");
    if !crit_d_ceiling_ok {
        println!(
            "  NOTE: paired verify(3)/decode(1) = {verify3_over_decode1_paired:.4} > {VERIFY3_OVER_DECODE1_LIMIT} (informative; run bench/tools/ab_v14d.py for the blocking new/base check)"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IDXv2: one paired-ratio sample per process, for `bench/tools/ab_v14d.py`.
// Same engine setup and `run_paired_ratio` as the gate child (P3), without
// the parity criteria and without writing repo artifacts. Only uses
// `MetalEngine::open`, so this file also builds against older base commits.
// ---------------------------------------------------------------------------

const PROBE_OUT_ENV: &str = "LLMH_V14_PROBE_OUT";

#[test]
#[ignore = "GPU timing probe for bench/tools/ab_v14d.py (lockf, release, AC)"]
fn v14_paired_probe() -> Result<()> {
    if std::env::var("LLMH_GATE_PARITY_ONLY").as_deref() == Ok("1")
        && std::env::var_os(PROBE_OUT_ENV).is_none()
    {
        println!(
            "[LLMH_GATE_PARITY_ONLY=1] skipping timing-only v14_paired_probe (no {PROBE_OUT_ENV})"
        );
        return Ok(());
    }
    let guard = bench_guard()?;
    let p3 = read_ids(&dumps_path()?.join("P3/ids.npy"))?;
    let mut engine = MetalEngine::open(pack_path()?)?;
    engine.prepare_verify()?;
    // Same order as the gate child: the unpaired sample warms the engine first.
    let perf_p3 = run_perf_sample(&mut engine, &p3)?;
    let paired = run_paired_ratio(&mut engine, &p3)?;
    let doc = json!({
        "metric": "V14.verify3_over_decode1_paired",
        "value": paired.median_ratio,
        "paired_n": PAIRED_N,
        "paired_block": PAIRED_BLOCK,
        "pairs": paired.pairs,
        "unpaired_verify3_over_decode1": perf_p3.verify3_over_decode1,
        "power": guard.power,
        "valid": guard.valid,
    });
    println!("V14_PAIRED_PROBE {}", serde_json::to_string(&doc)?);
    if let Some(out) = std::env::var_os(PROBE_OUT_ENV) {
        fs::write(out, serde_json::to_vec_pretty(&doc)?)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LH-I003-S04: In-process Metal GPU-timestamp micro-bench for verify(3) at 1K.
// Uses `res.gpu_seconds` (Metal `GPUStartTime`/`GPUEndTime`). Writes NO repo
// artifacts; only writes JSON to `LLMH_V14_GPU_TS_OUT` when requested.
// ---------------------------------------------------------------------------

const GPU_TS_OUT_ENV: &str = "LLMH_V14_GPU_TS_OUT";
const GPU_TS_WARMUP_WINDOWS: usize = 4;
const GPU_TS_TIMED_WINDOWS: usize = 24;

fn percentile(values: &[f64], p: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[test]
#[ignore = "GPU-timestamp verify(3) micro-bench probe for autoresearch (lockf, release, AC)"]
fn v14_gpu_ts_probe() -> Result<()> {
    if std::env::var("LLMH_GATE_PARITY_ONLY").as_deref() == Ok("1")
        && std::env::var_os(GPU_TS_OUT_ENV).is_none()
    {
        println!(
            "[LLMH_GATE_PARITY_ONLY=1] skipping timing-only v14_gpu_ts_probe (no {GPU_TS_OUT_ENV})"
        );
        return Ok(());
    }
    let guard = bench_guard()?;
    let pack = pack_path()?;
    let mut engine = MetalEngine::open(&pack)?;
    engine.prepare_verify()?;

    let decode_1k = tokenize_decode_1k(&pack)?;
    let mut prompt_2pass = decode_1k.clone();
    let logits_1k = engine.prefill(&decode_1k)?;
    let mut tok = argmax(&logits_1k);
    let mut continuation = Vec::with_capacity(48);
    for _ in 0..48 {
        continuation.push(tok);
        let lg = engine.decode(tok)?;
        tok = argmax(&lg);
    }
    let mut fill_idx = 0usize;
    while prompt_2pass.len() < 1024 {
        prompt_2pass.push(continuation[fill_idx]);
        fill_idx += 1;
    }

    // Re-prefill once to run warmups + timed verify(3) windows back-to-back.
    engine.prefill(&prompt_2pass)?;
    for w in 0..GPU_TS_WARMUP_WINDOWS {
        let off = (w * 3) % (continuation.len() - 3);
        let chunk = &continuation[off..off + 3];
        let _ = engine.verify_tokens(chunk)?;
        engine.commit(3)?;
    }

    let mut gpu_ms = Vec::with_capacity(GPU_TS_TIMED_WINDOWS);
    for w in 0..GPU_TS_TIMED_WINDOWS {
        let off = ((w + GPU_TS_WARMUP_WINDOWS) * 3) % (continuation.len() - 3);
        let chunk = &continuation[off..off + 3];
        let res = engine.verify_tokens(chunk)?;
        if w == 0 {
            ensure!(
                res.argmax_tokens[0] == argmax(&res.logits[..VOCAB]),
                "argmax mismatch in v14_gpu_ts_probe"
            );
        }
        let ms = res.gpu_seconds.unwrap_or(0.0) * 1e3;
        ensure!(
            ms > 0.0,
            "expected positive GPUStartTime/GPUEndTime delta on window {w}, got {ms}"
        );
        gpu_ms.push(ms);
        engine.commit(3)?;
    }

    let verify3_gpu_ms = median(&gpu_ms);
    let verify3_tok_s_gpu = 3000.0 / verify3_gpu_ms;
    let p10_ms = percentile(&gpu_ms, 0.10);
    let p90_ms = percentile(&gpu_ms, 0.90);
    let doc = json!({
        "metric": "verify3_tok_s_gpu",
        "verify3_gpu_ms": verify3_gpu_ms,
        "verify3_tok_s_gpu": verify3_tok_s_gpu,
        "n_windows": GPU_TS_TIMED_WINDOWS,
        "p10_ms": p10_ms,
        "p90_ms": p90_ms,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
    });
    println!("V14_GPU_TS_PROBE {}", serde_json::to_string(&doc)?);
    if let Some(out) = std::env::var_os(GPU_TS_OUT_ENV) {
        fs::write(out, serde_json::to_vec_pretty(&doc)?)?;
    }
    Ok(())
}
