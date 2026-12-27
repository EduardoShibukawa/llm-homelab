#![cfg(target_os = "macos")]
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use gpu::harness::{BenchGuard, bench_guard};
use gpu::metal_engine::MetalEngine;
use gpu::mtp::MtpHead;
use gpu::spec::{
    DEFAULT_MTP_DEPTH, MAX_MTP_DEPTH, MtpHistoryPolicy, SamplerTokenPolicy, SpecLmEngine,
    SpecMetalEngine, TokenPolicy, VerifyStepOutcome, canonical_frspec_ids, parse_mtp_depth,
    sample_from_distribution, speculative_output_marginal, verify_one_token,
};
use harness_io::metrics::bf16_ulp;
use harness_io::npy::read_npy_i64;
use model::engine_api::LmEngine;
use model::sampler::{SamplerConfig, SplitMix64, argmax, shaped_distribution};
use serde::{Deserialize, Serialize};
use serde_json::json;

const THINK_OPEN_ID: u32 = 248_068;
const THINK_CLOSE_ID: u32 = 248_069;
const IM_START_ID: u32 = 248_045;
const IM_END_ID: u32 = 248_046;
const EOS_ID: u32 = 248_044;
const FORCE_CLOSE_BOOST: f32 = 10_000.0;

const GREEDY_TOKENS: usize = 256;
// Plan §V15 absolute thresholds (informative per Emenda E9 §2).
const ACCEPT_OFF_INFO: f64 = 0.63;
const ACCEPT_THINKING_INFO: f64 = 0.51;
// Emenda E9 §2: >= 4 prompts (6 versioned repo prompts: decode_1k, P3, t1..t4)
// mean acceptance >= 0.95 x MTPLX mean (same prompts, depth 2, FRSpec 65K).
const ACCEPT_MTPLX_RATIO_MIN: f64 = 0.95;
const MTPLX_PROMPTS_OFF: [(&str, f64); 6] = [
    ("decode_1k", 144.0 / 222.0),  // 0.648649
    ("P3", 142.0 / 228.0),         // 0.622807
    ("t1_pager", 154.0 / 201.0),   // 0.766169
    ("t2_slugify", 152.0 / 205.0), // 0.741463
    ("t3_dates", 149.0 / 213.0),   // 0.699531
    ("t4_wc_top", 151.0 / 208.0),  // 0.725962
];
const MTPLX_PROMPTS_THINKING_LOW: [(&str, f64); 6] = [
    ("decode_1k", 150.0 / 210.0),  // 0.714286
    ("P3", 140.0 / 230.0),         // 0.608696
    ("t1_pager", 137.0 / 234.0),   // 0.585470
    ("t2_slugify", 143.0 / 221.0), // 0.647059
    ("t3_dates", 131.0 / 229.0),   // 0.572052
    ("t4_wc_top", 134.0 / 242.0),  // 0.553719
];
const DECODE_OFF_TOK_S_MIN: f64 = 96.0;
const CHI2_SAMPLES: usize = 10_000;
const CHI2_P_MIN: f64 = 0.01;
const PROCESSES: usize = 3;
const DEFAULT_COOLDOWN_SECS: u64 = 15;

const P3_USER_TEXT: &str = "Explain entropy in thermodynamics and information theory, highlighting the key differences and connections between the two definitions. Begin with the physical meaning of entropy in a closed system, then introduce Shannon entropy for a discrete probability distribution. Provide one concrete numerical example for each definition and explain what the numerical value means. Discuss disorder, uncertainty, reversible processes, heat, information content, and why the popular analogy between thermodynamic and informational disorder is useful but limited. Include the relevant formulas, define every symbol, and state the units involved. Finally, describe how statistical mechanics connects the two perspectives through microstates and probabilities. Organize the response into short sections so that the comparison is clear.";

const CHILD_ENV: &str = "LLMH_V15_CHILD";
const CHILD_IDX_ENV: &str = "LLMH_V15_CHILD_IDX";
const CHILD_OUT_ENV: &str = "LLMH_V15_CHILD_OUT";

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

/// Read a one-dimensional little-endian int32/uint32 NumPy array. The
/// canonical MTPLX FRSpec artifact uses int32, unlike the dump IDs (int64).
fn read_u32_npy(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() >= 12 && &bytes[..6] == b"\x93NUMPY",
        "invalid .npy magic in {}",
        path.display()
    );
    let major = bytes[6];
    let (header_len, data_offset) = if major == 1 {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (len, 10 + len)
    } else {
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (len, 12 + len)
    };
    ensure!(
        data_offset <= bytes.len(),
        "truncated .npy header in {}",
        path.display()
    );
    let header = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])?;
    ensure!(
        header.contains("'<i4'") || header.contains("'<u4'"),
        "unsupported .npy dtype in {}: {header}",
        path.display()
    );
    let payload = &bytes[data_offset..];
    ensure!(
        payload.len() % 4 == 0,
        "invalid int32 payload length in {}",
        path.display()
    );
    Ok(payload
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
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

fn top_two(logits: &[f32]) -> (u32, u32, f32, f32) {
    let mut top1 = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[top1] {
            top1 = i;
        }
    }
    let mut top2 = if top1 == 0 { 1 } else { 0 };
    for i in 0..logits.len() {
        if i != top1 && logits[i] > logits[top2] {
            top2 = i;
        }
    }
    (top1 as u32, top2 as u32, logits[top1], logits[top2])
}

// ---------------------------------------------------------------------------
// Exact chi-square survival function Q(df/2, x/2) for Criterion (b)
// ---------------------------------------------------------------------------

fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9), accurate to ~1e-15 for z > 0.
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..1000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() < sum.abs() * 1e-15 {
            break;
        }
    }
    sum * (-x + a * x.ln() - ln_gamma(a)).exp()
}

fn gamma_q_cf(a: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=1000 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    (-x + a * x.ln() - ln_gamma(a)).exp() * h
}

/// Upper tail probability `P(Chi2(df) >= chi2)`.
fn chi2_p_value(chi2: f64, df: usize) -> f64 {
    if chi2 <= 0.0 || df == 0 {
        return 1.0;
    }
    let a = 0.5 * df as f64;
    let x = 0.5 * chi2;
    if x < a + 1.0 {
        (1.0 - gamma_p_series(a, x)).clamp(0.0, 1.0)
    } else {
        gamma_q_cf(a, x).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Chi2CaseResult {
    name: String,
    samples: usize,
    df: usize,
    chi2: f64,
    p_value: f64,
    max_marginal_err_vs_target: f64,
    accept_rate: f64,
    pass: bool,
}

fn run_chi2_case(
    name: &str,
    target_p: &[f64],
    draft_q: &[f64],
    samples: usize,
    seed: u64,
) -> Result<Chi2CaseResult> {
    let marginal = speculative_output_marginal(target_p, draft_q)?;
    let max_marginal_err = target_p
        .iter()
        .zip(marginal.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let mut rng = SplitMix64::new(seed);
    let mut counts = vec![0usize; target_p.len()];
    let mut accepted = 0usize;
    for _ in 0..samples {
        let draft = sample_from_distribution(draft_q, &mut rng)? as u32;
        let dec = verify_one_token(target_p, draft_q, draft, &mut rng)?;
        if dec.accepted {
            accepted += 1;
        }
        counts[dec.token_id as usize] += 1;
    }

    let mut chi2 = 0.0f64;
    let mut active_bins = 0usize;
    for (&obs, &prob) in counts.iter().zip(marginal.iter()) {
        let exp = prob * samples as f64;
        if exp > 0.0 {
            active_bins += 1;
            let diff = obs as f64 - exp;
            chi2 += (diff * diff) / exp;
        } else {
            ensure!(obs == 0, "{name}: observed {obs} samples in zero-mass bin");
        }
    }
    let df = active_bins.saturating_sub(1);
    let p_value = chi2_p_value(chi2, df);
    let pass = p_value >= CHI2_P_MIN && max_marginal_err < 1e-11;
    Ok(Chi2CaseResult {
        name: name.to_string(),
        samples,
        df,
        chi2,
        p_value,
        max_marginal_err_vs_target: max_marginal_err,
        accept_rate: accepted as f64 / samples as f64,
        pass,
    })
}

fn run_criterion_b_suite() -> Result<Vec<Chi2CaseResult>> {
    let mut results = Vec::new();
    // 1. Mismatched 8-bin categorical distributions
    results.push(run_chi2_case(
        "mismatched_8bin",
        &[0.05, 0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.05],
        &[0.18, 0.12, 0.25, 0.05, 0.15, 0.10, 0.10, 0.05],
        CHI2_SAMPLES,
        0x5150_0001,
    )?);
    // 2. Support mismatch (draft assigns 0 probability to tokens with positive target mass)
    results.push(run_chi2_case(
        "support_mismatch",
        &[0.25, 0.25, 0.20, 0.15, 0.10, 0.05],
        &[0.00, 0.45, 0.35, 0.20, 0.00, 0.00],
        CHI2_SAMPLES,
        0x5150_0002,
    )?);
    // 3. Shaped distributions produced by `model::sampler::shaped_distribution`
    //    with temperature, top_k, top_p, repetition & frequency penalties.
    let cfg = SamplerConfig {
        temperature: 0.85,
        top_k: 6,
        top_p: 0.92,
        min_p: 0.02,
        repetition_penalty: 1.15,
        presence_penalty: 0.25,
        frequency_penalty: 0.1,
        seed: Some(77),
    };
    let target_logits = [2.4f32, 1.9, 1.6, 1.2, 0.8, 0.5, -0.3, -1.2];
    let draft_logits = [1.7f32, 2.3, 1.1, 1.5, 0.9, 0.2, -0.5, -0.8];
    let target_p = shaped_distribution(&target_logits, &cfg, &[0, 3], &[0, 1, 1])?;
    let draft_q = shaped_distribution(&draft_logits, &cfg, &[0, 3], &[0, 1, 1])?;
    results.push(run_chi2_case(
        "shaped_sampler_penalties",
        &target_p,
        &draft_q,
        CHI2_SAMPLES,
        0x5150_0003,
    )?);
    Ok(results)
}

// ---------------------------------------------------------------------------
// Self-contained Tiktoken BPE encoder + Qwen4 chat template for decode_1k.txt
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

fn stop_set() -> BTreeSet<u32> {
    [EOS_ID, IM_END_ID].into_iter().collect()
}

// ---------------------------------------------------------------------------
// Standalone thinking-budget policy wrapper for Criterion (c) inside gpu tests
// ---------------------------------------------------------------------------

struct BudgetedGreedyPolicy {
    inner: SamplerTokenPolicy,
    in_think: bool,
    reasoning_tokens: usize,
    budget_tokens: usize,
}

impl BudgetedGreedyPolicy {
    fn new(prompt_ids: &[u32], budget_tokens: usize) -> Result<Self> {
        let mut in_think = false;
        for &tok in prompt_ids.iter().rev() {
            if tok == THINK_OPEN_ID {
                in_think = true;
                break;
            }
            if tok == THINK_CLOSE_ID {
                in_think = false;
                break;
            }
        }
        Ok(Self {
            inner: SamplerTokenPolicy::greedy(prompt_ids, stop_set())?,
            in_think,
            reasoning_tokens: 0,
            budget_tokens,
        })
    }

    fn would_apply(&self) -> bool {
        self.in_think && self.reasoning_tokens >= self.budget_tokens
    }

    fn apply_budget(&self, logits: &mut [f32]) {
        if self.would_apply() {
            logits[THINK_CLOSE_ID as usize] += FORCE_CLOSE_BOOST;
        }
    }

    fn observe_token(&mut self, tok: u32) {
        match tok {
            THINK_OPEN_ID => self.in_think = true,
            THINK_CLOSE_ID => self.in_think = false,
            _ if self.in_think => self.reasoning_tokens += 1,
            _ => {}
        }
    }

    fn sample_first(&mut self, logits: &mut [f32]) -> Result<u32> {
        self.apply_budget(logits);
        let tok = self.inner.sample_initial(logits)?;
        self.observe_token(tok);
        Ok(tok)
    }

    fn set_max_new_tokens(&mut self, limit: Option<usize>) {
        self.inner.set_max_new_tokens(limit);
    }
}

impl TokenPolicy for BudgetedGreedyPolicy {
    fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }

    fn can_use_raw_argmax(&self) -> bool {
        self.inner.can_use_raw_argmax() && !self.would_apply()
    }

    fn needs_target_logits(&self, positions: usize) -> bool {
        self.inner.needs_target_logits(positions)
            || self.reasoning_tokens.saturating_add(positions) > self.budget_tokens
    }

    fn max_new_tokens(&self) -> Option<usize> {
        self.inner.max_new_tokens()
    }

    fn is_stop_token(&self, token: u32) -> bool {
        self.inner.is_stop_token(token)
    }

    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)> {
        self.inner.sample_draft(draft_logits)
    }

    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        let argmax_opt = if self.would_apply() {
            self.apply_budget(target_logits);
            None
        } else {
            gpu_argmax
        };
        let out = self
            .inner
            .verify_draft(target_logits, argmax_opt, draft_token, draft_probs)?;
        self.observe_token(out.token);
        Ok(out)
    }

    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32> {
        let argmax_opt = if self.would_apply() {
            self.apply_budget(target_logits);
            None
        } else {
            gpu_argmax
        };
        let tok = self.inner.sample_bonus(target_logits, argmax_opt)?;
        self.observe_token(tok);
        Ok(tok)
    }
}

// ---------------------------------------------------------------------------
// Capturing stochastic policy for the real-pack delivery-path test
// ---------------------------------------------------------------------------

struct StochasticCapturePolicy {
    inner: SamplerTokenPolicy,
    draft_logits: Option<Vec<f32>>,
    draft_probs: Option<Vec<f64>>,
    draft_token: Option<u32>,
    target_logits: Option<Vec<f32>>,
    verified_draft_probs: Option<Vec<f64>>,
}

impl StochasticCapturePolicy {
    fn new(config: SamplerConfig, prompt_ids: &[u32]) -> Result<Self> {
        Ok(Self {
            inner: SamplerTokenPolicy::new(config, prompt_ids, BTreeSet::new())?,
            draft_logits: None,
            draft_probs: None,
            draft_token: None,
            target_logits: None,
            verified_draft_probs: None,
        })
    }

    fn sample_initial(&mut self, logits: &[f32]) -> Result<u32> {
        self.inner.sample_initial(logits)
    }
}

impl TokenPolicy for StochasticCapturePolicy {
    fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }

    fn can_use_raw_argmax(&self) -> bool {
        self.inner.can_use_raw_argmax()
    }

    fn needs_target_logits(&self, positions: usize) -> bool {
        self.inner.needs_target_logits(positions)
    }

    fn max_new_tokens(&self) -> Option<usize> {
        self.inner.max_new_tokens()
    }

    fn is_stop_token(&self, token: u32) -> bool {
        self.inner.is_stop_token(token)
    }

    fn sample_draft(&mut self, draft_logits: &[f32]) -> Result<(u32, Option<Vec<f64>>)> {
        let (token, probs) = self.inner.sample_draft(draft_logits)?;
        if self.draft_logits.is_none() {
            self.draft_logits = Some(draft_logits.to_vec());
            self.draft_probs = probs.clone();
            self.draft_token = Some(token);
        }
        Ok((token, probs))
    }

    fn verify_draft(
        &mut self,
        target_logits: &mut [f32],
        gpu_argmax: Option<u32>,
        draft_token: u32,
        draft_probs: Option<&[f64]>,
    ) -> Result<VerifyStepOutcome> {
        if self.target_logits.is_none() {
            self.target_logits = Some(target_logits.to_vec());
            self.verified_draft_probs = draft_probs.map(<[f64]>::to_vec);
        }
        self.inner
            .verify_draft(target_logits, gpu_argmax, draft_token, draft_probs)
    }

    fn sample_bonus(&mut self, target_logits: &mut [f32], gpu_argmax: Option<u32>) -> Result<u32> {
        self.inner.sample_bonus(target_logits, gpu_argmax)
    }
}

// ---------------------------------------------------------------------------
// Generation helpers & E1(b) evaluator
// ---------------------------------------------------------------------------

struct ArGreedyTrace {
    tokens: Vec<u32>,
    top1_logits: Vec<f32>,
    margins: Vec<f32>,
    decode_s: f64,
}

fn run_ar_greedy(
    engine: &mut MetalEngine,
    prompt_ids: &[u32],
    max_tokens: usize,
    stops: &BTreeSet<u32>,
    batched_prefill: bool,
) -> Result<ArGreedyTrace> {
    let mut logits = if batched_prefill {
        engine.prefill_batched_with_hidden(prompt_ids)?.0
    } else {
        LmEngine::prefill(engine, prompt_ids)?
    };
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut top1_logits = Vec::with_capacity(max_tokens);
    let mut margins = Vec::with_capacity(max_tokens);
    let mut decode_started: Option<Instant> = None;

    for step in 0..max_tokens {
        let (t1, _t2, v1, v2) = top_two(&logits);
        tokens.push(t1);
        top1_logits.push(v1);
        margins.push(v1 - v2);
        if decode_started.is_none() {
            decode_started = Some(Instant::now());
        }
        if stops.contains(&t1) {
            break;
        }
        if step + 1 < max_tokens {
            logits = LmEngine::decode(engine, t1)?;
        }
    }
    let decode_s = decode_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
    Ok(ArGreedyTrace {
        tokens,
        top1_logits,
        margins,
        decode_s,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SpecRunSummary {
    prompt_tokens: usize,
    completion_tokens: usize,
    depth: usize,
    steps: usize,
    drafted: usize,
    accepted_drafts: usize,
    acceptance_rate: f64,
    tokens_per_step: f64,
    drafted_by_depth: [usize; MAX_MTP_DEPTH],
    accepted_by_depth: [usize; MAX_MTP_DEPTH],
    rollbacks: usize,
    decode_s: f64,
    decode_tok_s: f64,
    step_ms: f64,
    draft_ms_per_step: f64,
    draft_gpu_ms_per_step: f64,
    verify_ms_per_step: f64,
    verify_gpu_ms_per_step: f64,
    accept_host_ms_per_step: f64,
    commit_rollback_ms_per_step: f64,
    mtp_update_history_ms_per_step: f64,
    #[serde(skip)]
    tokens: Vec<u32>,
}

fn run_spec_greedy(
    engine: &mut SpecMetalEngine,
    prompt_ids: &[u32],
    max_tokens: usize,
    stops: &BTreeSet<u32>,
) -> Result<SpecRunSummary> {
    let logits = LmEngine::prefill(engine, prompt_ids)?;
    let mut policy = SamplerTokenPolicy::greedy(prompt_ids, stops.clone())?;
    let mut generated = Vec::with_capacity(max_tokens);
    let decode_started = Instant::now();
    if max_tokens > 0 {
        let first = policy.sample_initial(&logits)?;
        generated.push(first);
        if !stops.contains(&first) {
            let mut last = first;
            'outer: while generated.len() < max_tokens {
                let rem = max_tokens - generated.len();
                policy.set_max_new_tokens(Some(rem));
                let batch = engine.spec_step(last, &mut policy)?;
                ensure!(!batch.is_empty(), "spec_step returned empty batch");
                for tok in batch {
                    generated.push(tok);
                    if stops.contains(&tok) {
                        break 'outer;
                    }
                    last = tok;
                    if generated.len() >= max_tokens {
                        break 'outer;
                    }
                }
            }
        }
    }
    let decode_s = decode_started.elapsed().as_secs_f64();
    let st = engine.stats().clone();
    let decode_tokens = generated.len().saturating_sub(1);
    let decode_tok_s = if decode_s > 0.0 {
        decode_tokens as f64 / decode_s
    } else {
        0.0
    };
    let steps_f = st.steps.max(1) as f64;
    Ok(SpecRunSummary {
        prompt_tokens: prompt_ids.len(),
        completion_tokens: generated.len(),
        depth: engine.depth(),
        steps: st.steps,
        drafted: st.drafted,
        accepted_drafts: st.accepted_drafts,
        acceptance_rate: st.acceptance_rate(),
        tokens_per_step: st.tokens_per_step(),
        drafted_by_depth: st.drafted_by_depth,
        accepted_by_depth: st.accepted_by_depth,
        rollbacks: st.rollbacks,
        decode_s,
        decode_tok_s,
        step_ms: 1e3 * st.total_step_s / steps_f,
        draft_ms_per_step: 1e3 * st.draft_s / steps_f,
        draft_gpu_ms_per_step: 1e3 * st.draft_gpu_s / steps_f,
        verify_ms_per_step: 1e3 * st.verify_s / steps_f,
        verify_gpu_ms_per_step: 1e3 * st.verify_gpu_s / steps_f,
        accept_host_ms_per_step: 1e3 * st.accept_host_s / steps_f,
        commit_rollback_ms_per_step: 1e3 * st.commit_rollback_s / steps_f,
        mtp_update_history_ms_per_step: 1e3 * st.mtp_update_history_s / steps_f,
        tokens: generated,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GreedyParityReport {
    label: String,
    prompt_tokens: usize,
    ar_len: usize,
    spec_len: usize,
    matched_prefix: usize,
    exact_match: bool,
    first_divergence: Option<usize>,
    first_divergence_ar_token: Option<u32>,
    first_divergence_spec_token: Option<u32>,
    first_divergence_ar_margin: Option<f32>,
    first_divergence_two_ulp_bf16: Option<f32>,
    e1b_near_tie_pass: bool,
    pass: bool,
}

fn evaluate_e1b_parity(
    label: &str,
    prompt_tokens: usize,
    ar: &ArGreedyTrace,
    spec_tokens: &[u32],
) -> GreedyParityReport {
    let min_len = ar.tokens.len().min(spec_tokens.len());
    let mut matched = 0usize;
    while matched < min_len && ar.tokens[matched] == spec_tokens[matched] {
        matched += 1;
    }
    let exact_match = ar.tokens == spec_tokens;
    let first_divergence = if exact_match { None } else { Some(matched) };
    let (ar_tok, spec_tok, margin, two_ulp, e1b_pass) = if let Some(idx) = first_divergence {
        let m = ar.margins.get(idx).copied();
        let ulp2 = ar.top1_logits.get(idx).map(|&v| 2.0 * bf16_ulp(v));
        let ok = match (m, ulp2) {
            // Emenda E9 §1: E1(b) is inclusive (`<= 2 ULP bf16`) because bf16
            // margins are quantized in exact 1-ULP increments.
            (Some(margin), Some(limit)) => margin <= limit,
            _ => false,
        };
        (
            ar.tokens.get(idx).copied(),
            spec_tokens.get(idx).copied(),
            m,
            ulp2,
            ok,
        )
    } else {
        (None, None, None, None, true)
    };
    GreedyParityReport {
        label: label.to_string(),
        prompt_tokens,
        ar_len: ar.tokens.len(),
        spec_len: spec_tokens.len(),
        matched_prefix: matched,
        exact_match,
        first_divergence,
        first_divergence_ar_token: ar_tok,
        first_divergence_spec_token: spec_tok,
        first_divergence_ar_margin: margin,
        first_divergence_two_ulp_bf16: two_ulp,
        e1b_near_tie_pass: e1b_pass,
        pass: exact_match || e1b_pass,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChildBenchResult {
    process_idx: usize,
    bench_guard: BenchGuard,
    ar_off_tok_s: f64,
    spec_off_d2: SpecRunSummary,
    spec_thinking_low_d2: SpecRunSummary,
    spec_thinking_high_d2: SpecRunSummary,
    depth_sweep: Vec<SpecRunSummary>,
    /// IDXj: k = 2 fixed (`set_adaptive_depth(false)`); the draft-quality
    /// metrics `tokens_per_step_*` come from these runs.
    spec_off_d2_fixed: SpecRunSummary,
    spec_thinking_low_d2_fixed: SpecRunSummary,
}

fn run_bench_child(proc_idx: usize) -> Result<ChildBenchResult> {
    let guard = bench_guard()?;
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let decode_1k_text =
        fs::read_to_string(repo_root().join("bench/decode_bench/prompts/decode_1k.txt"))?;
    let off_ids = encode_qwen4_chat_prompt(&decode_1k_text, "off", &ranks)?;
    let thk_low_ids = encode_qwen4_chat_prompt(&decode_1k_text, "low", &ranks)?;
    let thk_high_ids = encode_qwen4_chat_prompt(&decode_1k_text, "high", &ranks)?;
    let stops = stop_set();

    let mut engine = SpecMetalEngine::open(&pack, DEFAULT_MTP_DEPTH)?;
    engine.set_history_policy(MtpHistoryPolicy::Committed);

    // Warmup both batched prefill and speculative verify/draft pipelines.
    let warmup_prompt = &off_ids[..128.min(off_ids.len())];
    let _ = run_spec_greedy(&mut engine, warmup_prompt, 16, &stops)?;

    // Measure AR (depth 0, plain decode after V12 batched prefill) on decode_1k off (256 tokens).
    engine.set_depth(0)?;
    let ar_trace = run_ar_greedy(engine.trunk_mut(), &off_ids, GREEDY_TOKENS, &stops, true)?;
    let ar_off_tok_s = ar_trace.tokens.len().saturating_sub(1) as f64 / ar_trace.decode_s;

    // Depth sweep: depth 1, 2, 3 on decode_1k off (256 tokens), fixed k
    // (IDXj: adaptive depth off so each entry measures exactly that depth).
    engine.set_adaptive_depth(false);
    let mut depth_sweep = Vec::new();
    let mut spec_off_d2_fixed: Option<SpecRunSummary> = None;
    for depth in 1..=MAX_MTP_DEPTH {
        engine.set_depth(depth)?;
        let summary = run_spec_greedy(&mut engine, &off_ids, GREEDY_TOKENS, &stops)?;
        if depth == DEFAULT_MTP_DEPTH {
            spec_off_d2_fixed = Some(summary.clone());
        }
        depth_sweep.push(summary);
    }
    engine.set_depth(DEFAULT_MTP_DEPTH)?;
    let spec_thinking_low_d2_fixed =
        run_spec_greedy(&mut engine, &thk_low_ids, GREEDY_TOKENS, &stops)?;

    // Production config (IDXj: adaptive depth on, max depth 2): tok/s metrics.
    engine.set_adaptive_depth(true);
    engine.set_depth(DEFAULT_MTP_DEPTH)?;
    // Warm the depth controller so its warm-up probes do not dominate.
    let _ = run_spec_greedy(&mut engine, &off_ids, 64, &stops)?;
    let spec_off_d2 = run_spec_greedy(&mut engine, &off_ids, GREEDY_TOKENS, &stops)?;
    let spec_thinking_low_d2 = run_spec_greedy(&mut engine, &thk_low_ids, GREEDY_TOKENS, &stops)?;
    let spec_thinking_high_d2 = run_spec_greedy(&mut engine, &thk_high_ids, GREEDY_TOKENS, &stops)?;

    Ok(ChildBenchResult {
        process_idx: proc_idx,
        bench_guard: guard,
        ar_off_tok_s,
        spec_off_d2,
        spec_thinking_low_d2,
        spec_thinking_high_d2,
        depth_sweep,
        spec_off_d2_fixed: spec_off_d2_fixed.context("missing depth 2 summary")?,
        spec_thinking_low_d2_fixed,
    })
}

// ---------------------------------------------------------------------------
// Fast non-ignored unit tests (run in `cargo test --workspace`)
// ---------------------------------------------------------------------------

#[test]
fn v15_criterion_b_chi2_marginal_passes() -> Result<()> {
    let cases = run_criterion_b_suite()?;
    for c in &cases {
        println!(
            "chi2 case={}: N={} df={} chi2={:.4} p={:.4} accept={:.4} err={:.2e} pass={}",
            c.name,
            c.samples,
            c.df,
            c.chi2,
            c.p_value,
            c.accept_rate,
            c.max_marginal_err_vs_target,
            c.pass
        );
        assert!(
            c.pass,
            "chi2 case {} failed: p_value={:.6} (< {CHI2_P_MIN}) or marginal_err={:.3e}",
            c.name, c.p_value, c.max_marginal_err_vs_target
        );
    }
    Ok(())
}

#[test]
fn v15_mtp_depth_env_validation() {
    assert_eq!(DEFAULT_MTP_DEPTH, 2);
    assert_eq!(MAX_MTP_DEPTH, 3);
    assert_eq!(parse_mtp_depth("").unwrap(), 2);
    assert_eq!(parse_mtp_depth("0").unwrap(), 0);
    assert_eq!(parse_mtp_depth("1").unwrap(), 1);
    assert_eq!(parse_mtp_depth("2").unwrap(), 2);
    assert_eq!(parse_mtp_depth("3").unwrap(), 3);
    assert!(parse_mtp_depth("4").is_err());
    assert!(parse_mtp_depth("invalid").is_err());
}

#[test]
fn v15_canonical_frspec_matches_mtplx_list() -> Result<()> {
    let builtin = canonical_frspec_ids()?;
    assert_eq!(builtin.len(), 65_536);
    assert!(builtin.windows(2).all(|w| w[0] < w[1]));
    // Optional external copies of the MTPLX list; the local checkout is found
    // through MTPLX_ROOT or $HOME, so no home path is written in the repo.
    let mut candidates = vec![PathBuf::from(
        "/tmp/mtplx-clean-v2/mtplx/data/qwen38_code_ranked_64k.npy",
    )];
    let mtplx_root = std::env::var_os("MTPLX_ROOT")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Projetos/MTPLX")));
    if let Some(root) = mtplx_root {
        candidates.push(root.join("mtplx/data/qwen38_code_ranked_64k.npy"));
    }
    for p in &candidates {
        let path_str = p.display();
        if p.exists() {
            let external = read_u32_npy(p)?;
            assert_eq!(
                builtin, external,
                "embedded canonical FRSpec list must exactly match {path_str}"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Full V15 real-pack GPU gate (run under lockf with --release --ignored)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires aligned pack, Metal GPU, AC power, and /tmp/llmh-pack.lock"]
fn v15_spec_gate() -> Result<()> {
    // Subprocess worker mode for N=3 independent process median benchmarks.
    if std::env::var_os(CHILD_ENV).is_some() {
        let idx: usize = std::env::var(CHILD_IDX_ENV)?.parse()?;
        let out_path = PathBuf::from(std::env::var(CHILD_OUT_ENV)?);
        let res = run_bench_child(idx)?;
        fs::write(&out_path, serde_json::to_vec_pretty(&res)?)?;
        return Ok(());
    }

    let started = Instant::now();
    let guard = bench_guard()?;
    let on_ac = guard.is_ac();
    let pack = pack_path()?;
    let dumps = dumps_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let decode_1k_text =
        fs::read_to_string(repo_root().join("bench/decode_bench/prompts/decode_1k.txt"))?;
    let t1_pager_text =
        fs::read_to_string(repo_root().join("bench/agent/tasks/t1_pager/issue.txt"))?;
    let t2_slugify_text =
        fs::read_to_string(repo_root().join("bench/agent/tasks/t2_slugify/issue.txt"))?;
    let t3_dates_text =
        fs::read_to_string(repo_root().join("bench/agent/tasks/t3_dates/issue.txt"))?;
    let t4_wc_top_text =
        fs::read_to_string(repo_root().join("bench/agent/tasks/t4_wc_top/issue.txt"))?;
    let off_ids = encode_qwen4_chat_prompt(&decode_1k_text, "off", &ranks)?;
    let thk_low_ids = encode_qwen4_chat_prompt(&decode_1k_text, "low", &ranks)?;
    let p3_ids = read_ids(&dumps.join("P3/ids.npy"))?;
    let p3_low_ids = encode_qwen4_chat_prompt(P3_USER_TEXT, "low", &ranks)?;
    let t1_off_ids = encode_qwen4_chat_prompt(&t1_pager_text, "off", &ranks)?;
    let t1_low_ids = encode_qwen4_chat_prompt(&t1_pager_text, "low", &ranks)?;
    let t2_off_ids = encode_qwen4_chat_prompt(&t2_slugify_text, "off", &ranks)?;
    let t2_low_ids = encode_qwen4_chat_prompt(&t2_slugify_text, "low", &ranks)?;
    let t3_off_ids = encode_qwen4_chat_prompt(&t3_dates_text, "off", &ranks)?;
    let t3_low_ids = encode_qwen4_chat_prompt(&t3_dates_text, "low", &ranks)?;
    let t4_off_ids = encode_qwen4_chat_prompt(&t4_wc_top_text, "off", &ranks)?;
    let t4_low_ids = encode_qwen4_chat_prompt(&t4_wc_top_text, "low", &ranks)?;
    let stops = stop_set();

    // Criterion (b): synthetic chi-square test over 10^4 samples (p >= 0.01).
    let mut chi2_cases = run_criterion_b_suite()?;

    // The embedded default must be exactly the canonical MTPLX ranked set;
    // compare against any external copy present on disk (matches unit test).
    let canonical_frspec_builtin = canonical_frspec_ids()?;
    ensure!(
        canonical_frspec_builtin.len() == 65_536
            && canonical_frspec_builtin.windows(2).all(|w| w[0] < w[1]),
        "embedded canonical FRSpec set must contain 65536 strictly sorted IDs"
    );
    let mut frspec_candidates = vec![PathBuf::from(
        "/tmp/mtplx-clean-v2/mtplx/data/qwen38_code_ranked_64k.npy",
    )];
    let mtplx_root = std::env::var_os("MTPLX_ROOT")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Projetos/MTPLX")));
    if let Some(root) = mtplx_root {
        frspec_candidates.push(root.join("mtplx/data/qwen38_code_ranked_64k.npy"));
    }
    let mut canonical_frspec_source = "embedded".to_string();
    let mut canonical_frspec_count = canonical_frspec_builtin.len();
    let mut canonical_frspec_match = true;
    for canonical_frspec_path in &frspec_candidates {
        if canonical_frspec_path.exists() {
            let canonical_frspec_external = read_u32_npy(canonical_frspec_path)?;
            canonical_frspec_match = canonical_frspec_external == canonical_frspec_builtin;
            canonical_frspec_count = canonical_frspec_external.len();
            canonical_frspec_source = canonical_frspec_path.display().to_string();
            ensure!(
                canonical_frspec_match,
                "embedded canonical FRSpec set differs from {}",
                canonical_frspec_path.display()
            );
            break;
        }
    }

    // Criterion (a) + (c) + (d) 6-prompt acceptance + determinism on real pack.
    let mut engine = SpecMetalEngine::open(&pack, DEFAULT_MTP_DEPTH)?;
    engine.set_history_policy(MtpHistoryPolicy::Committed);
    let frspec_vocab = engine.frspec_vocab_size();
    ensure!(
        frspec_vocab == canonical_frspec_builtin.len(),
        "engine FRSpec cardinality {frspec_vocab} differs from canonical {}",
        canonical_frspec_builtin.len()
    );

    // Criterion (a) explicitly compares 256 generated tokens. Ignore stop
    // tokens in this parity-only branch; acceptance/bench runs below retain
    // the production stop behavior.
    let parity_stops = BTreeSet::new();
    let p3_ar = run_ar_greedy(
        engine.trunk_mut(),
        &p3_ids,
        GREEDY_TOKENS,
        &parity_stops,
        true,
    )?;
    let p3_spec_1 = run_spec_greedy(&mut engine, &p3_ids, GREEDY_TOKENS, &parity_stops)?;
    let p3_spec_2 = run_spec_greedy(&mut engine, &p3_ids, GREEDY_TOKENS, &parity_stops)?;
    let p3_deterministic = p3_spec_1.tokens == p3_spec_2.tokens;
    let p3_parity = evaluate_e1b_parity("P3_256", p3_ids.len(), &p3_ar, &p3_spec_1.tokens);

    // decode_1k off: AR greedy 256 tokens vs Spec greedy 256 tokens (depth 2).
    let d1k_ar = run_ar_greedy(
        engine.trunk_mut(),
        &off_ids,
        GREEDY_TOKENS,
        &parity_stops,
        true,
    )?;
    let d1k_parity_spec = run_spec_greedy(&mut engine, &off_ids, GREEDY_TOKENS, &parity_stops)?;
    let d1k_parity = evaluate_e1b_parity(
        "decode_1k_off_256",
        off_ids.len(),
        &d1k_ar,
        &d1k_parity_spec.tokens,
    );
    // IDXj: (a) above runs the production config (adaptive depth on). The
    // draft-quality criterion (d) below compares against MTPLX at depth 2, so
    // it runs with k = 2 fixed; P3 is re-run fixed and must also pass E1(b).
    println!(
        "[IDXj config] crit (a): adaptive depth {} (max {DEFAULT_MTP_DEPTH}); crit (d): k={DEFAULT_MTP_DEPTH} fixed",
        if engine.adaptive_depth() { "ON" } else { "OFF" }
    );
    engine.set_adaptive_depth(false);
    let p3_spec_fixed = run_spec_greedy(&mut engine, &p3_ids, GREEDY_TOKENS, &parity_stops)?;
    let p3_parity_fixed = evaluate_e1b_parity(
        "P3_256_fixed_k",
        p3_ids.len(),
        &p3_ar,
        &p3_spec_fixed.tokens,
    );
    println!(
        "[IDXj] P3 fixed k=2 parity pass={} (adaptive pass={})",
        p3_parity_fixed.pass, p3_parity.pass
    );
    let crit_a_pass = p3_parity.pass && d1k_parity.pass && p3_deterministic && p3_parity_fixed.pass;

    // Keep the production stop behavior for the acceptance comparison.
    let d1k_spec = run_spec_greedy(&mut engine, &off_ids, GREEDY_TOKENS, &stops)?;

    // Criterion (d) per Emenda E9 §2: >= 4 prompts (6 repo prompts) vs MTPLX (off & thinking low).
    let t1_off_spec = run_spec_greedy(&mut engine, &t1_off_ids, GREEDY_TOKENS, &stops)?;
    let t2_off_spec = run_spec_greedy(&mut engine, &t2_off_ids, GREEDY_TOKENS, &stops)?;
    let t3_off_spec = run_spec_greedy(&mut engine, &t3_off_ids, GREEDY_TOKENS, &stops)?;
    let t4_off_spec = run_spec_greedy(&mut engine, &t4_off_ids, GREEDY_TOKENS, &stops)?;
    let d1k_low_spec = run_spec_greedy(&mut engine, &thk_low_ids, GREEDY_TOKENS, &stops)?;
    let p3_low_spec = run_spec_greedy(&mut engine, &p3_low_ids, GREEDY_TOKENS, &stops)?;
    let t1_low_spec = run_spec_greedy(&mut engine, &t1_low_ids, GREEDY_TOKENS, &stops)?;
    let t2_low_spec = run_spec_greedy(&mut engine, &t2_low_ids, GREEDY_TOKENS, &stops)?;
    let t3_low_spec = run_spec_greedy(&mut engine, &t3_low_ids, GREEDY_TOKENS, &stops)?;
    let t4_low_spec = run_spec_greedy(&mut engine, &t4_low_ids, GREEDY_TOKENS, &stops)?;

    let our_prompts_off = [
        ("decode_1k", &d1k_spec),
        ("P3", &p3_spec_fixed),
        ("t1_pager", &t1_off_spec),
        ("t2_slugify", &t2_off_spec),
        ("t3_dates", &t3_off_spec),
        ("t4_wc_top", &t4_off_spec),
    ];
    let our_prompts_low = [
        ("decode_1k", &d1k_low_spec),
        ("P3", &p3_low_spec),
        ("t1_pager", &t1_low_spec),
        ("t2_slugify", &t2_low_spec),
        ("t3_dates", &t3_low_spec),
        ("t4_wc_top", &t4_low_spec),
    ];
    let mean_acc_off = our_prompts_off
        .iter()
        .map(|(_, s)| s.acceptance_rate)
        .sum::<f64>()
        / our_prompts_off.len() as f64;
    let mean_acc_low = our_prompts_low
        .iter()
        .map(|(_, s)| s.acceptance_rate)
        .sum::<f64>()
        / our_prompts_low.len() as f64;
    let mtplx_mean_off =
        MTPLX_PROMPTS_OFF.iter().map(|(_, v)| *v).sum::<f64>() / MTPLX_PROMPTS_OFF.len() as f64;
    let mtplx_mean_low = MTPLX_PROMPTS_THINKING_LOW
        .iter()
        .map(|(_, v)| *v)
        .sum::<f64>()
        / MTPLX_PROMPTS_THINKING_LOW.len() as f64;
    let off_vs_mtplx_ratio = mean_acc_off / mtplx_mean_off;
    let low_vs_mtplx_ratio = mean_acc_low / mtplx_mean_low;
    let mut prompts_off_json = Vec::new();
    for ((name, s), (_, mtplx_acc)) in our_prompts_off.iter().zip(MTPLX_PROMPTS_OFF.iter()) {
        prompts_off_json.push(json!({
            "prompt": name,
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "accepted_drafts": s.accepted_drafts,
            "drafted": s.drafted,
            "our_acceptance": s.acceptance_rate,
            "our_tokens_per_step": s.tokens_per_step,
            "mtplx_acceptance": mtplx_acc,
            "ratio_vs_mtplx": s.acceptance_rate / mtplx_acc,
        }));
    }
    let mut prompts_low_json = Vec::new();
    for ((name, s), (_, mtplx_acc)) in our_prompts_low
        .iter()
        .zip(MTPLX_PROMPTS_THINKING_LOW.iter())
    {
        prompts_low_json.push(json!({
            "prompt": name,
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "accepted_drafts": s.accepted_drafts,
            "drafted": s.drafted,
            "our_acceptance": s.acceptance_rate,
            "our_tokens_per_step": s.tokens_per_step,
            "mtplx_acceptance": mtplx_acc,
            "ratio_vs_mtplx": s.acceptance_rate / mtplx_acc,
        }));
    }

    // Criterion (c): thinking budget identical with spec ON vs OFF across caps (8 and 24).
    const BUDGET_CAPS: [usize; 2] = [8, 24];
    const BUDGET_MAX_TOKENS: usize = 64;
    let mut budget_cases_json = Vec::new();
    let mut crit_c_pass = true;
    for &budget_cap in &BUDGET_CAPS {
        let mut ar_budget_policy = BudgetedGreedyPolicy::new(&thk_low_ids, budget_cap)?;
        let mut ar_budget_logits = engine
            .trunk_mut()
            .prefill_batched_with_hidden(&thk_low_ids)?
            .0;
        let mut ar_budget_tokens = Vec::with_capacity(BUDGET_MAX_TOKENS);
        let mut ar_budget_top1_logits = Vec::with_capacity(BUDGET_MAX_TOKENS);
        let mut ar_budget_margins = Vec::with_capacity(BUDGET_MAX_TOKENS);
        for step in 0..BUDGET_MAX_TOKENS {
            ar_budget_policy.apply_budget(&mut ar_budget_logits);
            let (_t1, _t2, v1, v2) = top_two(&ar_budget_logits);
            ar_budget_top1_logits.push(v1);
            ar_budget_margins.push(v1 - v2);
            let tok = if step == 0 {
                let t = ar_budget_policy.inner.sample_initial(&ar_budget_logits)?;
                ar_budget_policy.observe_token(t);
                t
            } else {
                let t = argmax(&ar_budget_logits) as u32;
                ar_budget_policy.observe_token(t);
                t
            };
            ar_budget_tokens.push(tok);
            if stops.contains(&tok) {
                break;
            }
            if step + 1 < BUDGET_MAX_TOKENS {
                ar_budget_logits = LmEngine::decode(engine.trunk_mut(), tok)?;
            }
        }
        let ar_budget_trace = ArGreedyTrace {
            tokens: ar_budget_tokens.clone(),
            top1_logits: ar_budget_top1_logits,
            margins: ar_budget_margins,
            decode_s: 0.0,
        };

        let mut spec_budget_policy = BudgetedGreedyPolicy::new(&thk_low_ids, budget_cap)?;
        let mut spec_budget_logits = LmEngine::prefill(&mut engine, &thk_low_ids)?;
        let mut spec_budget_tokens = Vec::with_capacity(BUDGET_MAX_TOKENS);
        let first_b = spec_budget_policy.sample_first(&mut spec_budget_logits)?;
        spec_budget_tokens.push(first_b);
        if !stops.contains(&first_b) {
            let mut last = first_b;
            'budget_loop: while spec_budget_tokens.len() < BUDGET_MAX_TOKENS {
                let rem = BUDGET_MAX_TOKENS - spec_budget_tokens.len();
                spec_budget_policy.set_max_new_tokens(Some(rem));
                let batch = engine.spec_step(last, &mut spec_budget_policy)?;
                for tok in batch {
                    spec_budget_tokens.push(tok);
                    if stops.contains(&tok) {
                        break 'budget_loop;
                    }
                    last = tok;
                    if spec_budget_tokens.len() >= BUDGET_MAX_TOKENS {
                        break 'budget_loop;
                    }
                }
            }
        }
        let ar_close_pos = ar_budget_tokens.iter().position(|&t| t == THINK_CLOSE_ID);
        let spec_close_pos = spec_budget_tokens.iter().position(|&t| t == THINK_CLOSE_ID);
        let budget_parity = evaluate_e1b_parity(
            &format!("decode_1k_budget{budget_cap}_64"),
            thk_low_ids.len(),
            &ar_budget_trace,
            &spec_budget_tokens,
        );
        let case_ok = ar_close_pos == Some(budget_cap)
            && spec_close_pos == Some(budget_cap)
            && ar_budget_policy.reasoning_tokens == budget_cap
            && spec_budget_policy.reasoning_tokens == budget_cap;
        crit_c_pass &= case_ok;
        budget_cases_json.push(json!({
            "budget_tokens": budget_cap,
            "max_tokens": BUDGET_MAX_TOKENS,
            "ar_close_pos": ar_close_pos,
            "spec_close_pos": spec_close_pos,
            "ar_reasoning_tokens": ar_budget_policy.reasoning_tokens,
            "spec_reasoning_tokens": spec_budget_policy.reasoning_tokens,
            "exact_token_match": ar_budget_tokens == spec_budget_tokens,
            "informative_parity": budget_parity,
            "pass": case_ok,
        }));
    }

    // Criterion (b), delivered path: exercise the real Metal stochastic draft
    // with FRSpec enabled, cross-check ALL 248,320 draft logits against an
    // independent full-vocab MtpHead oracle (fails immediately if draft_one_logits
    // returns an unwritten/zero/stale buffer), run a 32-token stochastic rollout
    // to verify real acceptance, and check chi-square over 10^4 samples on the
    // real (p, q) pair.
    let (_p3_prefill_l, p3_hiddens) = engine.trunk_mut().prefill_batched_with_hidden(&p3_ids)?;
    let stochastic_config = SamplerConfig {
        temperature: 4.0,
        top_p: 0.95,
        top_k: 32,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: Some(0x5150_0004),
    };
    let mut stochastic_policy = StochasticCapturePolicy::new(stochastic_config.clone(), &p3_ids)?;
    let stochastic_prefill = LmEngine::prefill(&mut engine, &p3_ids)?;
    let stochastic_first = stochastic_policy.sample_initial(&stochastic_prefill)?;
    engine.reset_stats();
    let stochastic_emitted = engine.spec_step(stochastic_first, &mut stochastic_policy)?;
    ensure!(
        !stochastic_emitted.is_empty(),
        "real stochastic speculative step emitted no token"
    );
    let stochastic_draft_logits = stochastic_policy
        .draft_logits
        .clone()
        .context("real stochastic path did not provide draft logits")?;
    let stochastic_q = stochastic_policy
        .draft_probs
        .clone()
        .context("real stochastic path did not provide draft probabilities")?;
    let stochastic_target_logits = stochastic_policy
        .target_logits
        .clone()
        .context("real stochastic path did not provide target logits")?;
    let stochastic_verified_q = stochastic_policy
        .verified_draft_probs
        .clone()
        .context("real stochastic path did not verify a draft distribution")?;
    ensure!(
        stochastic_q.len() == stochastic_target_logits.len(),
        "draft/target vocabulary lengths differ: {} vs {}",
        stochastic_q.len(),
        stochastic_target_logits.len()
    );
    ensure!(
        stochastic_verified_q == stochastic_q,
        "the sampler verified a different q than the draft head produced"
    );

    // Cross-check stochastic_draft_logits against independent full-vocab MtpHead oracle.
    let mut mtp_oracle = MtpHead::open(&pack)?;
    let p3_hist_rows = p3_ids.len() - 1;
    let decoder_flat = p3_hiddens.len() / p3_ids.len();
    let _ = mtp_oracle.update_history(&p3_hiddens[..p3_hist_rows * decoder_flat], &p3_ids[1..])?;
    let oracle_draft = mtp_oracle.draft(
        &p3_hiddens[p3_hist_rows * decoder_flat..p3_ids.len() * decoder_flat],
        stochastic_first,
    )?;
    drop(mtp_oracle);

    let mut frspec_membership = vec![false; stochastic_draft_logits.len()];
    for &id in &canonical_frspec_builtin {
        frspec_membership[id as usize] = true;
    }
    let mut frspec_max_abs_vs_oracle = 0.0f32;
    let mut frspec_min_logit = f32::INFINITY;
    let mut frspec_max_logit = f32::NEG_INFINITY;
    let mut oracle_pruned_best_id = 0u32;
    let mut oracle_pruned_best_val = f32::NEG_INFINITY;
    let mut pruned_non_sentinel = 0usize;
    for (id, (&got, &expected)) in stochastic_draft_logits
        .iter()
        .zip(oracle_draft.logits.iter())
        .enumerate()
    {
        if frspec_membership[id] {
            ensure!(
                got.is_finite(),
                "non-finite FRSpec draft logit at id={id}: {got}"
            );
            let diff = (got - expected).abs();
            if diff > frspec_max_abs_vs_oracle {
                frspec_max_abs_vs_oracle = diff;
            }
            if got < frspec_min_logit {
                frspec_min_logit = got;
            }
            if got > frspec_max_logit {
                frspec_max_logit = got;
            }
            if expected > oracle_pruned_best_val {
                oracle_pruned_best_val = expected;
                oracle_pruned_best_id = id as u32;
            }
        } else {
            if got != -1.0e30f32 {
                pruned_non_sentinel += 1;
            }
            ensure!(
                stochastic_q[id] == 0.0,
                "stochastic draft q has non-zero mass outside canonical FRSpec support: {id}"
            );
        }
    }
    let frspec_draft_spread = frspec_max_logit - frspec_min_logit;
    let stochastic_draft_argmax = argmax(&stochastic_draft_logits) as u32;
    ensure!(
        frspec_max_abs_vs_oracle <= 1e-5,
        "FRSpec stochastic draft logits differ from full-vocab MtpHead oracle: max_abs={frspec_max_abs_vs_oracle:.3e}"
    );
    ensure!(
        pruned_non_sentinel == 0,
        "expected -1e30 sentinel on all pruned rows, found {pruned_non_sentinel} mismatches"
    );
    ensure!(
        frspec_draft_spread > 5.0,
        "FRSpec stochastic draft logits appear flat/unwritten: spread={frspec_draft_spread:.3}"
    );
    ensure!(
        stochastic_draft_argmax == oracle_pruned_best_id,
        "FRSpec stochastic draft argmax {stochastic_draft_argmax} != MtpHead oracle pruned argmax {oracle_pruned_best_id}"
    );

    let prompt_usize: Vec<usize> = p3_ids.iter().map(|&token| token as usize).collect();
    let completion_usize = vec![stochastic_first as usize];
    let stochastic_p = shaped_distribution(
        &stochastic_target_logits,
        &stochastic_config,
        &prompt_usize,
        &completion_usize,
    )?;
    let stochastic_q_expected = shaped_distribution(
        &stochastic_draft_logits,
        &stochastic_config,
        &prompt_usize,
        &completion_usize,
    )?;
    let stochastic_q_max_error = stochastic_q
        .iter()
        .zip(stochastic_q_expected.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        stochastic_q_max_error < 1e-15,
        "captured draft q differs from the CPU-shaped draft row: {stochastic_q_max_error:.3e}"
    );
    ensure!(
        stochastic_q
            .iter()
            .filter(|&&probability| probability > 0.0)
            .count()
            > 1,
        "real stochastic draft q is degenerate"
    );

    // Multi-step real stochastic rollout (32 tokens on P3) verifying real
    // acceptance with FRSpec ON (would collapse near ~0 with an unwritten buffer).
    let rollout_config = SamplerConfig {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 40,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: Some(7),
    };
    let mut rollout_policy = SamplerTokenPolicy::new(rollout_config, &p3_ids, stops.clone())?;
    let rollout_prefill = LmEngine::prefill(&mut engine, &p3_ids)?;
    let mut rollout_tokens = vec![rollout_policy.sample_initial(&rollout_prefill)?];
    let mut rollout_last = rollout_tokens[0];
    while rollout_tokens.len() < 32 {
        let rem = 32 - rollout_tokens.len();
        rollout_policy.set_max_new_tokens(Some(rem));
        let batch = engine.spec_step(rollout_last, &mut rollout_policy)?;
        ensure!(!batch.is_empty(), "stochastic rollout returned empty batch");
        for tok in batch {
            rollout_tokens.push(tok);
            rollout_last = tok;
            if stops.contains(&tok) || rollout_tokens.len() >= 32 {
                break;
            }
        }
        if stops.contains(&rollout_last) {
            break;
        }
    }
    let pack_real_acceptance = engine.stats().acceptance_rate();
    let pack_real_drafted = engine.stats().drafted;
    let pack_real_accepted = engine.stats().accepted_drafts;
    ensure!(
        pack_real_drafted >= 16 && pack_real_acceptance >= 0.25,
        "real stochastic 32-token rollout acceptance too low: {pack_real_acceptance:.4} ({pack_real_accepted}/{pack_real_drafted})"
    );

    let pack_real_chi2 = run_chi2_case(
        "pack_real_stochastic",
        &stochastic_p,
        &stochastic_q,
        CHI2_SAMPLES,
        0x5150_0005,
    )?;
    chi2_cases.push(pack_real_chi2.clone());
    let crit_b_pass = chi2_cases.iter().all(|case| case.pass);

    drop(engine);

    // Criterion (e): N=3 independent subprocesses with thermal cooldown pause (Emenda E9 §4).
    let cooldown_secs: u64 = std::env::var("LLMH_V15_COOLDOWN_S")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_COOLDOWN_SECS);
    let exe = std::env::current_exe()?;
    let mut children = Vec::with_capacity(PROCESSES);
    for idx in 0..PROCESSES {
        if cooldown_secs > 0 {
            std::thread::sleep(std::time::Duration::from_secs(cooldown_secs));
        }
        let tmp = std::env::temp_dir().join(format!(
            "llmh_v15_bench_{}_{}.json",
            std::process::id(),
            idx
        ));
        let status = Command::new(&exe)
            .args(["--exact", "v15_spec_gate", "--ignored", "--nocapture"])
            .env(CHILD_ENV, "1")
            .env(CHILD_IDX_ENV, idx.to_string())
            .env(CHILD_OUT_ENV, &tmp)
            .status()
            .with_context(|| format!("spawn V15 bench child {idx}"))?;
        ensure!(
            status.success(),
            "V15 bench child {idx} exited with {status}"
        );
        let res: ChildBenchResult = serde_json::from_slice(&fs::read(&tmp)?)?;
        let _ = fs::remove_file(&tmp);
        println!(
            "child {idx}: AR={:.2} tok/s | spec_off(d2)={:.2} tok/s (acc={:.4} [{}/{}], tok/step={:.3}, step={:.2} ms: draft={:.2} [gpu {:.2}] + verify={:.2} [gpu {:.2}] + accept={:.2} + commit={:.2} + mtp_hist={:.2}) | thk_low(d2)={:.2} tok/s (acc={:.4} [{}/{}], tok/step={:.3})",
            res.ar_off_tok_s,
            res.spec_off_d2.decode_tok_s,
            res.spec_off_d2.acceptance_rate,
            res.spec_off_d2.accepted_drafts,
            res.spec_off_d2.drafted,
            res.spec_off_d2.tokens_per_step,
            res.spec_off_d2.step_ms,
            res.spec_off_d2.draft_ms_per_step,
            res.spec_off_d2.draft_gpu_ms_per_step,
            res.spec_off_d2.verify_ms_per_step,
            res.spec_off_d2.verify_gpu_ms_per_step,
            res.spec_off_d2.accept_host_ms_per_step,
            res.spec_off_d2.commit_rollback_ms_per_step,
            res.spec_off_d2.mtp_update_history_ms_per_step,
            res.spec_thinking_low_d2.decode_tok_s,
            res.spec_thinking_low_d2.acceptance_rate,
            res.spec_thinking_low_d2.accepted_drafts,
            res.spec_thinking_low_d2.drafted,
            res.spec_thinking_low_d2.tokens_per_step,
        );
        println!(
            "child {idx} [IDXj config] tok/s metrics: adaptive depth ON (max {DEFAULT_MTP_DEPTH}) | tokens_per_step metrics: k={DEFAULT_MTP_DEPTH} FIXED (adaptive OFF): off tok/step={:.3} acc={:.4} tok/s={:.2} | thk_low tok/step={:.3} | adaptive ON off tok/step={:.3}",
            res.spec_off_d2_fixed.tokens_per_step,
            res.spec_off_d2_fixed.acceptance_rate,
            res.spec_off_d2_fixed.decode_tok_s,
            res.spec_thinking_low_d2_fixed.tokens_per_step,
            res.spec_off_d2.tokens_per_step,
        );
        children.push(res);
    }

    let ar_off_tok_s = median(&children.iter().map(|c| c.ar_off_tok_s).collect::<Vec<_>>());
    let decode_tok_s_off = median(
        &children
            .iter()
            .map(|c| c.spec_off_d2.decode_tok_s)
            .collect::<Vec<_>>(),
    );
    let decode_tok_s_thinking_low = median(
        &children
            .iter()
            .map(|c| c.spec_thinking_low_d2.decode_tok_s)
            .collect::<Vec<_>>(),
    );
    let decode_tok_s_thinking_high = median(
        &children
            .iter()
            .map(|c| c.spec_thinking_high_d2.decode_tok_s)
            .collect::<Vec<_>>(),
    );
    let tokens_per_step_off = median(
        &children
            .iter()
            .map(|c| c.spec_off_d2_fixed.tokens_per_step)
            .collect::<Vec<_>>(),
    );
    let tokens_per_step_thinking = median(
        &children
            .iter()
            .map(|c| c.spec_thinking_low_d2_fixed.tokens_per_step)
            .collect::<Vec<_>>(),
    );
    let acceptance_off = median(
        &children
            .iter()
            .map(|c| c.spec_off_d2.acceptance_rate)
            .collect::<Vec<_>>(),
    );
    let acceptance_thinking = median(
        &children
            .iter()
            .map(|c| c.spec_thinking_low_d2.acceptance_rate)
            .collect::<Vec<_>>(),
    );
    let acceptance_thinking_high = median(
        &children
            .iter()
            .map(|c| c.spec_thinking_high_d2.acceptance_rate)
            .collect::<Vec<_>>(),
    );

    let mut depth_sweep_json = Vec::new();
    for d_idx in 0..MAX_MTP_DEPTH {
        let depth = d_idx + 1;
        let tok_s = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].decode_tok_s)
                .collect::<Vec<_>>(),
        );
        let acc = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].acceptance_rate)
                .collect::<Vec<_>>(),
        );
        let tps = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].tokens_per_step)
                .collect::<Vec<_>>(),
        );
        let step_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].step_ms)
                .collect::<Vec<_>>(),
        );
        let draft_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].draft_ms_per_step)
                .collect::<Vec<_>>(),
        );
        let verify_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].verify_ms_per_step)
                .collect::<Vec<_>>(),
        );
        let commit_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].commit_rollback_ms_per_step)
                .collect::<Vec<_>>(),
        );
        let hist_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].mtp_update_history_ms_per_step)
                .collect::<Vec<_>>(),
        );
        let accept_host_ms = median(
            &children
                .iter()
                .map(|c| c.depth_sweep[d_idx].accept_host_ms_per_step)
                .collect::<Vec<_>>(),
        );
        depth_sweep_json.push(json!({
            "depth": depth,
            "decode_tok_s_off": tok_s,
            "acceptance_rate": acc,
            "tokens_per_step": tps,
            "step_ms": step_ms,
            "draft_ms_per_step": draft_ms,
            "verify_ms_per_step": verify_ms,
            "accept_host_ms_per_step": accept_host_ms,
            "commit_rollback_ms_per_step": commit_ms,
            "mtp_update_history_ms_per_step": hist_ms,
        }));
    }

    // Emenda E9 §2: 4-prompt mean >= 0.95 x MTPLX mean (off & thinking).
    let crit_d_pass = off_vs_mtplx_ratio >= ACCEPT_MTPLX_RATIO_MIN
        && low_vs_mtplx_ratio >= ACCEPT_MTPLX_RATIO_MIN;
    let parity_only = std::env::var("LLMH_GATE_PARITY_ONLY").is_ok_and(|v| v == "1");
    let crit_e_pass = decode_tok_s_off >= DECODE_OFF_TOK_S_MIN;
    let all_pass = crit_a_pass && crit_b_pass && crit_c_pass && crit_d_pass && crit_e_pass;

    // Write compare_V15.json, bench_V15.json, and ratchet_pending/V15.json.
    let art_dir = artifacts_dir();
    fs::create_dir_all(art_dir.join("ratchet_pending"))?;

    let compare_json = json!({
        "slice": "V15",
        "on_ac_power": on_ac,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
        "criteria": {
            "a_greedy_parity": {
                "pass": crit_a_pass,
                "p3_deterministic": p3_deterministic,
                "p3": p3_parity,
                "decode_1k_off": d1k_parity,
            },
            "b_sampling_chi2": {
                "pass": crit_b_pass,
                "p_min": CHI2_P_MIN,
                "samples": CHI2_SAMPLES,
                "cases": chi2_cases,
                "canonical_frspec": {
                    "path": canonical_frspec_source,
                    "count": canonical_frspec_count,
                    "exact_set_match": canonical_frspec_match,
                },
                "pack_real_stochastic": {
                    "acceptance_rate_32tok": pack_real_acceptance,
                    "accepted_drafts_32tok": pack_real_accepted,
                    "drafted_32tok": pack_real_drafted,
                    "emitted_tokens_step1": stochastic_emitted.len(),
                    "draft_logits_max_abs_vs_mtp_oracle": frspec_max_abs_vs_oracle,
                    "draft_logits_spread": frspec_draft_spread,
                    "draft_argmax": stochastic_draft_argmax,
                    "oracle_pruned_argmax": oracle_pruned_best_id,
                    "q_max_error_vs_cpu_shaped": stochastic_q_max_error,
                    "chi2": pack_real_chi2,
                },
            },
            "c_thinking_budget": {
                "pass": crit_c_pass,
                "cases": budget_cases_json,
            },
            "d_acceptance": {
                "pass": crit_d_pass,
                "rule": "Emenda E9 §2: >= 4 prompts (6 repo prompts) mean >= 0.95 x MTPLX mean (same prompts, V12 batched prefill, FRSpec 65K)",
                "prompt_count": our_prompts_off.len(),
                "mtplx_ratio_limit": ACCEPT_MTPLX_RATIO_MIN,
                "frspec_vocab": frspec_vocab,
                "our_mean_off": mean_acc_off,
                "mtplx_mean_off": mtplx_mean_off,
                "off_vs_mtplx_ratio": off_vs_mtplx_ratio,
                "our_mean_thinking_low": mean_acc_low,
                "mtplx_mean_thinking_low": mtplx_mean_low,
                "thinking_low_vs_mtplx_ratio": low_vs_mtplx_ratio,
                "prompts_off": prompts_off_json,
                "prompts_thinking_low": prompts_low_json,
                "informative_absolute": {
                    "decode_1k_off_plan_ref": ACCEPT_OFF_INFO,
                    "decode_1k_off_measured": acceptance_off,
                    "decode_1k_off_accepted_drafts": children[0].spec_off_d2.accepted_drafts,
                    "decode_1k_off_drafted": children[0].spec_off_d2.drafted,
                    "decode_1k_thinking_plan_ref": ACCEPT_THINKING_INFO,
                    "decode_1k_thinking_low_measured": acceptance_thinking,
                    "decode_1k_thinking_low_accepted_drafts": children[0].spec_thinking_low_d2.accepted_drafts,
                    "decode_1k_thinking_low_drafted": children[0].spec_thinking_low_d2.drafted,
                    "decode_1k_thinking_high_measured": acceptance_thinking_high,
                },
            },
            "e_decode_speed": {
                "pass": crit_e_pass,
                "limit_tok_s": DECODE_OFF_TOK_S_MIN,
                "decode_tok_s_off": decode_tok_s_off,
                "ar_off_tok_s": ar_off_tok_s,
                "speedup_over_ar": if ar_off_tok_s > 0.0 { decode_tok_s_off / ar_off_tok_s } else { 0.0 },
            },
        },
        "pass": all_pass,
    });
    fs::write(
        art_dir.join("compare_V15.json"),
        serde_json::to_vec_pretty(&compare_json)?,
    )?;

    let bench_json = json!({
        "slice": "V15",
        "on_ac_power": on_ac,
        "power": guard.power,
        "valid": guard.valid,
        "gpu_mhz": guard.gpu_mhz,
        "processes": PROCESSES,
        "elapsed_s": started.elapsed().as_secs_f64(),
        "metrics": {
            "V15.spec.tokens_per_step_off": tokens_per_step_off,
            "V15.spec.tokens_per_step_thinking": tokens_per_step_thinking,
            "V15.spec.decode_tok_s_off": decode_tok_s_off,
        },
        "summary": {
            "ar_off_tok_s": ar_off_tok_s,
            "decode_tok_s_off": decode_tok_s_off,
            "decode_tok_s_thinking_low": decode_tok_s_thinking_low,
            "decode_tok_s_thinking_high": decode_tok_s_thinking_high,
            "acceptance_off": acceptance_off,
            "acceptance_thinking_low": acceptance_thinking,
            "acceptance_thinking_high": acceptance_thinking_high,
            "tokens_per_step_off": tokens_per_step_off,
            "tokens_per_step_thinking": tokens_per_step_thinking,
        },
        "depth_sweep": depth_sweep_json,
        "runs": children,
        "pass": all_pass,
    });
    fs::write(
        art_dir.join("bench_V15.json"),
        serde_json::to_vec_pretty(&bench_json)?,
    )?;

    let ratchet_pending = json!({
        "metrics": [
            {
                "best": tokens_per_step_off,
                "direction": "max",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V15.json",
                "kind": "path",
                "name": "V15.spec.tokens_per_step_off",
                "path": ["metrics", "V15.spec.tokens_per_step_off"]
            },
            {
                "best": tokens_per_step_thinking,
                "direction": "max",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V15.json",
                "kind": "path",
                "name": "V15.spec.tokens_per_step_thinking",
                "path": ["metrics", "V15.spec.tokens_per_step_thinking"]
            },
            {
                "best": decode_tok_s_off,
                "direction": "max",
                "eps": 0.0,
                "file": "docs/tasks/TASK-003-artifacts/bench_V15.json",
                "kind": "path",
                "name": "V15.spec.decode_tok_s_off",
                "path": ["metrics", "V15.spec.decode_tok_s_off"]
            }
        ],
        "informational": {
            "V15.spec.depth_sweep": depth_sweep_json
        }
    });
    fs::write(
        art_dir.join("ratchet_pending/V15.json"),
        serde_json::to_vec_pretty(&ratchet_pending)?,
    )?;

    println!("\n=== V15 Gate Summary (N={PROCESSES}, median, AC={on_ac}) ===");
    println!(
        "  (a) Greedy parity (256 tok): P3 exact={} matched={}/{} e1b={} | decode_1k exact={} matched={}/{} e1b={} | det={} -> {}",
        p3_parity.exact_match,
        p3_parity.matched_prefix,
        p3_parity.ar_len,
        p3_parity.e1b_near_tie_pass,
        d1k_parity.exact_match,
        d1k_parity.matched_prefix,
        d1k_parity.ar_len,
        d1k_parity.e1b_near_tie_pass,
        p3_deterministic,
        crit_a_pass
    );
    println!(
        "  (b) Sampling chi2 (10^4, p>=0.01): {} | canonical FRSpec exact=true ({}) | pack-real acc={:.4}",
        crit_b_pass,
        canonical_frspec_builtin.len(),
        pack_real_acceptance
    );
    println!(
        "  (c) Thinking budget (caps={BUDGET_CAPS:?}): {}",
        crit_c_pass
    );
    println!(
        "  (d) Acceptance {}-prompt mean (E9, depth 2, FRSpec={frspec_vocab}): off={:.4} vs MTPLX {:.4} ({:.3}x >= {ACCEPT_MTPLX_RATIO_MIN}) | thinking_low={:.4} vs MTPLX {:.4} ({:.3}x >= {ACCEPT_MTPLX_RATIO_MIN}) | decode_1k off={:.4} low={:.4} high={:.4} -> {}",
        our_prompts_off.len(),
        mean_acc_off,
        mtplx_mean_off,
        off_vs_mtplx_ratio,
        mean_acc_low,
        mtplx_mean_low,
        low_vs_mtplx_ratio,
        acceptance_off,
        acceptance_thinking,
        acceptance_thinking_high,
        crit_d_pass
    );
    for ((name, s), (_, m)) in our_prompts_off.iter().zip(MTPLX_PROMPTS_OFF.iter()) {
        println!(
            "      off  {name:10}: ours={:.4} ({}/{}) vs MTPLX={:.4} ({:.3}x)",
            s.acceptance_rate,
            s.accepted_drafts,
            s.drafted,
            m,
            s.acceptance_rate / m
        );
    }
    for ((name, s), (_, m)) in our_prompts_low
        .iter()
        .zip(MTPLX_PROMPTS_THINKING_LOW.iter())
    {
        println!(
            "      low  {name:10}: ours={:.4} ({}/{}) vs MTPLX={:.4} ({:.3}x)",
            s.acceptance_rate,
            s.accepted_drafts,
            s.drafted,
            m,
            s.acceptance_rate / m
        );
    }
    println!(
        "  (e) Decode speed (off, cooldown={cooldown_secs}s): spec={:.2} tok/s (>= {DECODE_OFF_TOK_S_MIN}) vs AR={:.2} tok/s ({:.2}x) -> {}",
        decode_tok_s_off,
        ar_off_tok_s,
        decode_tok_s_off / ar_off_tok_s.max(1e-9),
        crit_e_pass
    );
    println!(
        "  Depth sweep (off): {}",
        serde_json::to_string(&depth_sweep_json)?
    );
    println!("V15 gate: {}", if all_pass { "PASS" } else { "FAIL" });

    ensure!(
        crit_a_pass,
        "Criterion (a) failed: P3={p3_parity:?}, d1k={d1k_parity:?}, det={p3_deterministic}"
    );
    ensure!(crit_b_pass, "Criterion (b) chi2 failed: {chi2_cases:?}");
    ensure!(crit_c_pass, "Criterion (c) thinking budget failed");
    ensure!(
        crit_d_pass,
        "Criterion (d) 4-prompt acceptance failed (E9): off={mean_acc_off:.4}/MTPLX {mtplx_mean_off:.4} ({off_vs_mtplx_ratio:.3}x), low={mean_acc_low:.4}/MTPLX {mtplx_mean_low:.4} ({low_vs_mtplx_ratio:.3}x), min ratio {ACCEPT_MTPLX_RATIO_MIN}"
    );
    if parity_only {
        if !crit_e_pass {
            println!(
                "[LLMH_GATE_PARITY_ONLY=1] skipping Criterion (e) absolute tok/s floor (spec={decode_tok_s_off:.2} tok/s, ratio={:.2}x); Criteria (a)-(d) enforced",
                decode_tok_s_off / ar_off_tok_s.max(1e-9)
            );
        }
    } else {
        ensure!(
            crit_e_pass,
            "Criterion (e) decode speed failed: {decode_tok_s_off:.2} tok/s (< {DECODE_OFF_TOK_S_MIN})"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// IDXv instrumentation: reproduces only the `tokens_per_step_thinking` path of
// `run_bench_child` (same engine sequence: warmup, AR, fixed-k sweep 1..=3,
// then thinking-low at k=2) in one process, for bisection. No timing gate.
// ---------------------------------------------------------------------------
#[test]
#[ignore = "IDXv probe; GPU, run under lockf with --release --ignored --nocapture"]
fn idxv_tps_thinking_probe() -> Result<()> {
    let pack = pack_path()?;
    let ranks = load_tiktoken_ranks(&pack.join("tiktoken.model"))?;
    let decode_1k_text =
        fs::read_to_string(repo_root().join("bench/decode_bench/prompts/decode_1k.txt"))?;
    let off_ids = encode_qwen4_chat_prompt(&decode_1k_text, "off", &ranks)?;
    let thk_low_ids = encode_qwen4_chat_prompt(&decode_1k_text, "low", &ranks)?;
    let stops = stop_set();
    let mut engine = SpecMetalEngine::open(&pack, DEFAULT_MTP_DEPTH)?;
    engine.set_history_policy(MtpHistoryPolicy::Committed);
    let warmup_prompt = &off_ids[..128.min(off_ids.len())];
    let _ = run_spec_greedy(&mut engine, warmup_prompt, 16, &stops)?;
    engine.set_depth(0)?;
    let _ = run_ar_greedy(engine.trunk_mut(), &off_ids, GREEDY_TOKENS, &stops, true)?;
    engine.set_adaptive_depth(false);
    let mut sweep = Vec::new();
    for depth in 1..=MAX_MTP_DEPTH {
        engine.set_depth(depth)?;
        let s = run_spec_greedy(&mut engine, &off_ids, GREEDY_TOKENS, &stops)?;
        sweep.push((depth, s.tokens_per_step, s.steps, s.tokens.len()));
    }
    engine.set_depth(DEFAULT_MTP_DEPTH)?;
    let thk = run_spec_greedy(&mut engine, &thk_low_ids, GREEDY_TOKENS, &stops)?;
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in &thk.tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    println!("IDXV_SWEEP {:?}", sweep);
    println!(
        "IDXV_TPS_THINKING tokens_per_step={:.10} steps={} drafted={} accepted={} tokens={} hash={:016x}",
        thk.tokens_per_step,
        thk.steps,
        thk.drafted,
        thk.accepted_drafts,
        thk.tokens.len(),
        h
    );
    println!("IDXV_TOKENS {:?}", thk.tokens);
    Ok(())
}
