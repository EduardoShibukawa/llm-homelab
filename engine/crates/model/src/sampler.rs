use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Sampling controls in the order used by MTPLX.
///
/// Repetition uses prompt and completion tokens. Presence/frequency counts cover
/// completion tokens only, matching the reference implementation.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    /// `None` selects a fresh seed when a [`Sampler`] is created.
    pub seed: Option<u64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SamplerError {
    EmptyLogits,
    NonFiniteLogit {
        index: usize,
        value: f32,
    },
    NonFiniteConfig {
        field: &'static str,
        value: f32,
    },
    InvalidConfig {
        field: &'static str,
        reason: &'static str,
    },
    NumericalFailure {
        index: usize,
    },
    NoProbabilityMass,
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyLogits => write!(f, "logits must not be empty"),
            Self::NonFiniteLogit { index, value } => {
                write!(f, "logit at index {index} is not finite: {value}")
            }
            Self::NonFiniteConfig { field, value } => {
                write!(f, "sampler parameter `{field}` is not finite: {value}")
            }
            Self::InvalidConfig { field, reason } => {
                write!(f, "invalid sampler parameter `{field}`: {reason}")
            }
            Self::NumericalFailure { index } => {
                write!(f, "penalties produced a non-finite logit at index {index}")
            }
            Self::NoProbabilityMass => {
                write!(f, "sampling distribution has no finite positive mass")
            }
        }
    }
}

impl std::error::Error for SamplerError {}

/// SplitMix64, using the reference algorithm by Sebastiano Vigna.
///
/// Every draw consumes one u64. Conversion to f64 uses the upper 53 bits and
/// multiplies by 2^-53, yielding a uniform value in `[0, 1)`.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

/// Stateful request sampler. Sampling a token appends it to completion history;
/// [`Sampler::observe`] does the same for a token drawn elsewhere.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: SplitMix64,
    prompt_tokens: Vec<usize>,
    completion_tokens: Vec<usize>,
    seed: u64,
}

impl Sampler {
    pub fn new(config: SamplerConfig, prompt_tokens: &[usize]) -> Result<Self, SamplerError> {
        validate_config(&config)?;
        let seed = config.seed.unwrap_or_else(random_seed);
        Ok(Self {
            config,
            rng: SplitMix64::new(seed),
            prompt_tokens: prompt_tokens.to_vec(),
            completion_tokens: Vec::new(),
            seed,
        })
    }

    /// The effective seed, including the generated seed when config.seed was None.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn observe_prompt(&mut self, token_ids: &[usize]) {
        self.prompt_tokens.extend_from_slice(token_ids);
    }

    pub fn observe(&mut self, token_id: usize) {
        self.completion_tokens.push(token_id);
    }

    pub fn sample(&mut self, logits: &[f32]) -> Result<usize, SamplerError> {
        let token = try_sample_with_history(
            logits,
            &self.config,
            &self.prompt_tokens,
            &self.completion_tokens,
            &mut self.rng,
        )?;
        self.completion_tokens.push(token);
        Ok(token)
    }
}

/// Build the final probability distribution, before the random draw.
///
/// Controls are applied in this order: repetition, presence/frequency,
/// temperature, top-k, top-p, min-p. Top-p=0 disables top-p, as in MTPLX;
/// top-k=0 disables top-k. Temperature<=0 returns a one-hot argmax row.
/// Fast exact sparse top-k shaped distribution returning only non-zero
/// `(token_id, probability)` entries, avoiding `O(V log V)` sorts and multiple
/// `2 MB` allocations when `top_k > 0` and penalties are inactive.
pub fn shaped_distribution_sparse(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
) -> Result<Vec<(usize, f64)>, SamplerError> {
    validate_config(config)?;
    let has_penalties = config.presence_penalty != 0.0
        || config.frequency_penalty != 0.0
        || config.repetition_penalty != 1.0;
    if config.temperature <= 0.0 || config.top_k == 0 || has_penalties {
        let dense = shaped_distribution(logits, config, prompt_tokens, completion_tokens)?;
        return Ok(dense
            .into_iter()
            .enumerate()
            .filter(|&(_, p)| p > 0.0)
            .collect());
    }
    if logits.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    let temperature = f64::from(config.temperature);
    let k = config.top_k.min(logits.len());

    // Single pass: maintain top-k `(scaled_logit, index)` (largest first, tie by smaller index)
    // and track the global max scaled logit for exact numerical stability.
    let mut top: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
    let mut global_max = f64::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        if !raw.is_finite() {
            return Err(SamplerError::NonFiniteLogit {
                index: i,
                value: raw,
            });
        }
        let s = f64::from(raw) / temperature;
        if s > global_max {
            global_max = s;
        }
        if top.len() < k {
            top.push((s, i));
            if top.len() == k {
                top.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        } else {
            let last = top[k - 1];
            if s > last.0 || (s == last.0 && i < last.1) {
                top[k - 1] = (s, i);
                // Insertion bubble up (k is tiny, e.g. 20).
                let mut pos = k - 1;
                while pos > 0 {
                    let prev = top[pos - 1];
                    let cur = top[pos];
                    if cur.0 > prev.0 || (cur.0 == prev.0 && cur.1 < prev.1) {
                        top.swap(pos - 1, pos);
                        pos -= 1;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }

    // If nucleus filtering is active, compute exact global softmax denominator
    // with zero allocations so top_p matches MTPLX's original-probability mass.
    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(k);
    if config.top_p > 0.0 && config.top_p < 1.0 {
        let mut sum_all_exp = 0.0f64;
        for &raw in logits {
            let s = f64::from(raw) / temperature;
            sum_all_exp += (s - global_max).exp();
        }
        let inv_sum = 1.0 / sum_all_exp;
        let top_p = f64::from(config.top_p);
        let mut cumulative = 0.0f64;
        for &(s, idx) in &top {
            if cumulative >= top_p {
                break;
            }
            let p_orig = (s - global_max).exp() * inv_sum;
            entries.push((idx, p_orig));
            cumulative += p_orig;
        }
    } else {
        for &(s, idx) in &top {
            entries.push((idx, (s - global_max).exp()));
        }
    }

    // Normalize surviving entries.
    let sum: f64 = entries.iter().map(|&(_, p)| p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SamplerError::NoProbabilityMass);
    }
    let inv = 1.0 / sum;
    for (_, p) in &mut entries {
        *p *= inv;
    }

    // min_p filter relative to max of shaped, normalized row.
    if config.min_p > 0.0 {
        let max_p = entries.iter().map(|&(_, p)| p).fold(0.0f64, f64::max);
        let threshold = f64::from(config.min_p) * max_p;
        entries.retain(|&(_, p)| p >= threshold);
        let sum2: f64 = entries.iter().map(|&(_, p)| p).sum();
        if !sum2.is_finite() || sum2 <= 0.0 {
            return Err(SamplerError::NoProbabilityMass);
        }
        let inv2 = 1.0 / sum2;
        for (_, p) in &mut entries {
            *p *= inv2;
        }
    }
    Ok(entries)
}

/// Fast exact top-k shaped distribution from pre-sorted GPU `(token_id, logit)`
/// candidates (descending by logit, ties by smaller token id).
///
/// Mirrors [`shaped_distribution_sparse`] when `temperature > 0`, `top_k > 0`,
/// and penalties are inactive, without scanning the full vocabulary on CPU.
/// When `top_p` is in `(0, 1)`, nucleus mass is accumulated over the top-k
/// softmax denominator (exact up to the negligible tail outside top-k).
pub fn shaped_distribution_from_topk(
    candidates: &[(u32, f32)],
    config: &SamplerConfig,
) -> Result<Vec<(usize, f64)>, SamplerError> {
    validate_config(config)?;
    if candidates.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    let temperature = f64::from(config.temperature);
    let k = if config.top_k == 0 {
        candidates.len()
    } else {
        config.top_k.min(candidates.len())
    };
    let mut top: Vec<(f64, usize)> = Vec::with_capacity(k);
    for &(id, raw) in candidates.iter().take(k) {
        if !raw.is_finite() {
            return Err(SamplerError::NonFiniteLogit {
                index: id as usize,
                value: raw,
            });
        }
        top.push((f64::from(raw) / temperature, id as usize));
    }
    top.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let global_max = top[0].0;

    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(k);
    if config.top_p > 0.0 && config.top_p < 1.0 {
        let mut sum_exp = 0.0f64;
        for &(s, _) in &top {
            sum_exp += (s - global_max).exp();
        }
        let inv_sum = 1.0 / sum_exp;
        let top_p = f64::from(config.top_p);
        let mut cumulative = 0.0f64;
        for &(s, idx) in &top {
            if cumulative >= top_p {
                break;
            }
            let p_orig = (s - global_max).exp() * inv_sum;
            entries.push((idx, p_orig));
            cumulative += p_orig;
        }
    } else {
        for &(s, idx) in &top {
            entries.push((idx, (s - global_max).exp()));
        }
    }

    let sum: f64 = entries.iter().map(|&(_, p)| p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SamplerError::NoProbabilityMass);
    }
    let inv = 1.0 / sum;
    for (_, p) in &mut entries {
        *p *= inv;
    }

    if config.min_p > 0.0 {
        let max_p = entries.iter().map(|&(_, p)| p).fold(0.0f64, f64::max);
        let threshold = f64::from(config.min_p) * max_p;
        entries.retain(|&(_, p)| p >= threshold);
        let sum2: f64 = entries.iter().map(|&(_, p)| p).sum();
        if !sum2.is_finite() || sum2 <= 0.0 {
            return Err(SamplerError::NoProbabilityMass);
        }
        let inv2 = 1.0 / sum2;
        for (_, p) in &mut entries {
            *p *= inv2;
        }
    }
    Ok(entries)
}

pub fn shaped_distribution(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
) -> Result<Vec<f64>, SamplerError> {
    validate_config(config)?;
    let has_penalties = config.presence_penalty != 0.0
        || config.frequency_penalty != 0.0
        || config.repetition_penalty != 1.0;
    if config.temperature > 0.0 && config.top_k > 0 && !has_penalties {
        let sparse = shaped_distribution_sparse(logits, config, prompt_tokens, completion_tokens)?;
        let mut dense = vec![0.0f64; logits.len()];
        for (idx, p) in sparse {
            dense[idx] = p;
        }
        return Ok(dense);
    }
    let adjusted = adjust_logits(logits, config, prompt_tokens, completion_tokens)?;

    if config.temperature <= 0.0 {
        let mut one_hot = vec![0.0; adjusted.len()];
        one_hot[argmax_f64(&adjusted)] = 1.0;
        return Ok(one_hot);
    }

    // Stable softmax in f64. Dividing before subtracting the maximum preserves
    // the reference's temperature semantics without overflow for finite f32 input.
    let temperature = f64::from(config.temperature);
    let scaled: Vec<f64> = adjusted.iter().map(|value| value / temperature).collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<f64> = scaled.iter().map(|value| (value - max).exp()).collect();
    normalize(&mut probs)?;

    // Ranking by probability is also ranking by scaled logit. total_cmp is safe
    // here because all probabilities are finite and non-negative.
    let mut ranked: Vec<usize> = (0..probs.len()).collect();
    ranked.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then_with(|| a.cmp(b)));

    let mut keep = vec![true; probs.len()];
    if config.top_k > 0 {
        keep.fill(false);
        for &index in ranked.iter().take(config.top_k.min(probs.len())) {
            keep[index] = true;
        }
    }

    // MTPLX computes nucleus mass over the top-k-ranked original probabilities,
    // then renormalizes the intersection. The token crossing top-p is included.
    if config.top_p > 0.0 && config.top_p < 1.0 {
        let top_p = f64::from(config.top_p);
        let mut cumulative = 0.0;
        let mut nucleus = vec![false; probs.len()];
        for &index in &ranked {
            if !keep[index] {
                continue;
            }
            if cumulative >= top_p {
                break;
            }
            nucleus[index] = true;
            cumulative += probs[index];
        }
        for index in 0..keep.len() {
            keep[index] &= nucleus[index];
        }
    }

    for (index, probability) in probs.iter_mut().enumerate() {
        if !keep[index] {
            *probability = 0.0;
        }
    }
    normalize(&mut probs)?;

    // min_p is relative to the maximum of the already shaped, normalized row.
    if config.min_p > 0.0 {
        let max_probability = probs.iter().copied().fold(0.0f64, f64::max);
        let threshold = f64::from(config.min_p) * max_probability;
        for probability in &mut probs {
            if *probability < threshold {
                *probability = 0.0;
            }
        }
        normalize(&mut probs)?;
    }

    Ok(probs)
}

/// One stochastic draw without token history.
pub fn try_sample(logits: &[f32], config: &SamplerConfig) -> Result<usize, SamplerError> {
    Sampler::new(config.clone(), &[])?.sample(logits)
}

/// One stochastic draw with explicit history and caller-owned RNG state.
pub fn try_sample_with_history(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
    rng: &mut SplitMix64,
) -> Result<usize, SamplerError> {
    if config.temperature <= 0.0 {
        validate_config(config)?;
        return greedy_token(logits, config, prompt_tokens, completion_tokens);
    }
    let has_penalties = config.presence_penalty != 0.0
        || config.frequency_penalty != 0.0
        || config.repetition_penalty != 1.0;
    if config.top_k > 0 && !has_penalties {
        let entries = shaped_distribution_sparse(logits, config, prompt_tokens, completion_tokens)?;
        let draw = rng.next_f64();
        let mut cumulative = 0.0;
        let mut last_nonzero = None;
        for (index, probability) in entries {
            if probability <= 0.0 {
                continue;
            }
            last_nonzero = Some(index);
            cumulative += probability;
            if draw < cumulative {
                return Ok(index);
            }
        }
        return last_nonzero.ok_or(SamplerError::NoProbabilityMass);
    }
    let probs = shaped_distribution(logits, config, prompt_tokens, completion_tokens)?;

    let draw = rng.next_f64();
    let mut cumulative = 0.0;
    let mut last_nonzero = None;
    for (index, &probability) in probs.iter().enumerate() {
        if probability <= 0.0 {
            continue;
        }
        last_nonzero = Some(index);
        cumulative += probability;
        if draw < cumulative {
            return Ok(index);
        }
    }

    // Rounding can leave cumulative infinitesimally below one. There is always
    // at least one non-zero probability after successful normalization.
    last_nonzero.ok_or(SamplerError::NoProbabilityMass)
}

/// Backward-compatible adapter for `generate.rs`.
///
/// New code should use [`try_sample`] or [`Sampler`] so numerical/configuration
/// failures remain visible. This legacy signature cannot return an error; it
/// returns token 0 on failure and uses seed 0 when config.seed is None to avoid
/// introducing nondeterminism into the old generator.
pub fn sample(logits: &[f32], config: &SamplerConfig) -> usize {
    let mut rng = SplitMix64::new(config.seed.unwrap_or(0));
    match try_sample_with_history(logits, config, &[], &[], &mut rng) {
        Ok(token) => token,
        Err(_) => 0,
    }
}

/// Deterministic argmax; exact ties select the lower vocabulary index.
pub fn argmax(logits: &[f32]) -> usize {
    let Some((&first, rest)) = logits.split_first() else {
        return 0;
    };
    let mut best = 0;
    let mut best_value = first;
    for (index, &value) in rest.iter().enumerate() {
        if value > best_value {
            best = index + 1;
            best_value = value;
        }
    }
    best
}

/// Greedy (`temperature <= 0`) token without materializing the vocab-sized
/// f64 rows of [`shaped_distribution`] (IDXi: ~1 ms/token on a 248K vocab).
///
/// Same result and same errors as `argmax_f64(&shaped_distribution(..))`:
/// the one-hot row's argmax is the first maximum of the adjusted logits, and
/// penalties only move the (few) tokens present in the history, which are
/// applied here sparsely with the exact arithmetic of [`adjust_logits`].
fn greedy_token(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
) -> Result<usize, SamplerError> {
    if logits.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    if let Some(index) = logits.iter().position(|value| !value.is_finite()) {
        return Err(SamplerError::NonFiniteLogit {
            index,
            value: logits[index],
        });
    }

    // (index, seen-in-history, completion count) for every in-vocab history token.
    let mut touched: Vec<(usize, bool, u64)> = Vec::new();
    {
        let mut marks: std::collections::BTreeMap<usize, (bool, u64)> =
            std::collections::BTreeMap::new();
        for &token in prompt_tokens.iter().chain(completion_tokens) {
            if token < logits.len() {
                marks.entry(token).or_insert((false, 0)).0 = true;
            }
        }
        for &token in completion_tokens {
            if token < logits.len() {
                let entry = marks.entry(token).or_insert((false, 0));
                entry.1 = entry.1.saturating_add(1);
            }
        }
        touched.extend(
            marks
                .into_iter()
                .map(|(index, (seen, count))| (index, seen, count)),
        );
    }

    let repetition = f64::from(config.repetition_penalty);
    let presence = f64::from(config.presence_penalty);
    let frequency = f64::from(config.frequency_penalty);
    let mut overrides: Vec<(usize, f64)> = Vec::with_capacity(touched.len());
    for (index, seen, count) in touched {
        let mut value = f64::from(logits[index]);
        if seen && repetition != 1.0 {
            if value > 0.0 {
                value /= repetition;
            } else if value < 0.0 {
                value *= repetition;
            }
        }
        if count > 0 {
            value -= presence + frequency * count as f64;
        }
        if !value.is_finite() {
            return Err(SamplerError::NumericalFailure { index });
        }
        overrides.push((index, value));
    }

    let mut next_override = overrides.iter().peekable();
    let mut best = 0;
    let mut best_value = f64::NEG_INFINITY;
    for (index, &raw) in logits.iter().enumerate() {
        let value = match next_override.peek() {
            Some(&&(o_index, o_value)) if o_index == index => {
                next_override.next();
                o_value
            }
            _ => f64::from(raw),
        };
        if index == 0 || value > best_value {
            best = index;
            best_value = value;
        }
    }
    Ok(best)
}

fn adjust_logits(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
) -> Result<Vec<f64>, SamplerError> {
    if logits.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    let mut adjusted = Vec::with_capacity(logits.len());
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(SamplerError::NonFiniteLogit { index, value });
        }
        adjusted.push(f64::from(value));
    }

    let mut repetition_seen = vec![false; logits.len()];
    for &token in prompt_tokens.iter().chain(completion_tokens) {
        if let Some(seen) = repetition_seen.get_mut(token) {
            *seen = true;
        }
    }
    let mut completion_counts = vec![0u64; logits.len()];
    for &token in completion_tokens {
        if let Some(count) = completion_counts.get_mut(token) {
            *count = count.saturating_add(1);
        }
    }

    let repetition = f64::from(config.repetition_penalty);
    let presence = f64::from(config.presence_penalty);
    let frequency = f64::from(config.frequency_penalty);
    for index in 0..adjusted.len() {
        if repetition_seen[index] && repetition != 1.0 {
            if adjusted[index] > 0.0 {
                adjusted[index] /= repetition;
            } else if adjusted[index] < 0.0 {
                adjusted[index] *= repetition;
            }
        }
        let count = completion_counts[index];
        if count > 0 {
            adjusted[index] -= presence + frequency * count as f64;
        }
        if !adjusted[index].is_finite() {
            return Err(SamplerError::NumericalFailure { index });
        }
    }
    Ok(adjusted)
}

fn normalize(probs: &mut [f64]) -> Result<(), SamplerError> {
    let sum: f64 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SamplerError::NoProbabilityMass);
    }
    for probability in probs {
        *probability /= sum;
    }
    Ok(())
}

fn argmax_f64(values: &[f64]) -> usize {
    let mut best = 0;
    let mut best_value = values[0];
    for (index, &value) in values.iter().enumerate().skip(1) {
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    best
}

fn validate_config(config: &SamplerConfig) -> Result<(), SamplerError> {
    for (field, value) in [
        ("temperature", config.temperature),
        ("top_p", config.top_p),
        ("min_p", config.min_p),
        ("presence_penalty", config.presence_penalty),
        ("frequency_penalty", config.frequency_penalty),
        ("repetition_penalty", config.repetition_penalty),
    ] {
        if !value.is_finite() {
            return Err(SamplerError::NonFiniteConfig { field, value });
        }
    }
    if !(0.0..=1.0).contains(&config.top_p) {
        return Err(SamplerError::InvalidConfig {
            field: "top_p",
            reason: "expected a value in [0, 1]",
        });
    }
    if !(0.0..=1.0).contains(&config.min_p) {
        return Err(SamplerError::InvalidConfig {
            field: "min_p",
            reason: "expected a value in [0, 1]",
        });
    }
    if config.repetition_penalty <= 0.0 {
        return Err(SamplerError::InvalidConfig {
            field: "repetition_penalty",
            reason: "expected a positive value",
        });
    }
    for (field, value) in [
        ("presence_penalty", config.presence_penalty),
        ("frequency_penalty", config.frequency_penalty),
    ] {
        if !(-2.0..=2.0).contains(&value) {
            return Err(SamplerError::InvalidConfig {
                field,
                reason: "expected a value in [-2, 2]",
            });
        }
    }
    Ok(())
}

fn random_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos() as u64,
        Err(_) => 0,
    };
    let pid = u64::from(std::process::id());
    SplitMix64::new(nanos ^ pid.rotate_left(21) ^ counter.rotate_left(42)).next_u64()
}

#[cfg(test)]
mod idxi_greedy_tests {
    use super::*;

    fn reference(
        logits: &[f32],
        config: &SamplerConfig,
        prompt: &[usize],
        completion: &[usize],
    ) -> Result<usize, SamplerError> {
        let probs = shaped_distribution(logits, config, prompt, completion)?;
        Ok(argmax_f64(&probs))
    }

    #[test]
    fn greedy_fast_path_matches_shaped_distribution() {
        let mut rng = SplitMix64::new(7);
        for case in 0..400 {
            let vocab = 1 + (rng.next_u64() % 300) as usize;
            let mut logits: Vec<f32> = (0..vocab)
                .map(|_| ((rng.next_f64() - 0.5) * 20.0) as f32)
                .collect();
            // Force exact ties and sign edge cases.
            if vocab > 4 {
                logits[vocab / 2] = logits[1];
                logits[2] = 0.0;
            }
            let history = |rng: &mut SplitMix64, n: usize| -> Vec<usize> {
                (0..n)
                    .map(|_| (rng.next_u64() % (vocab as u64 + 3)) as usize)
                    .collect()
            };
            let prompt = history(&mut rng, (case % 7) * 3);
            let completion = history(&mut rng, case % 11);
            let config = SamplerConfig {
                temperature: 0.0,
                repetition_penalty: [1.0, 1.1, 0.8][case % 3],
                presence_penalty: [0.0, 0.5, 1.5][(case / 3) % 3],
                frequency_penalty: [0.0, 0.25][(case / 9) % 2],
                seed: Some(1),
                ..SamplerConfig::default()
            };
            let mut sampler_rng = SplitMix64::new(1);
            let fast =
                try_sample_with_history(&logits, &config, &prompt, &completion, &mut sampler_rng);
            assert_eq!(
                fast,
                reference(&logits, &config, &prompt, &completion),
                "case {case}"
            );
        }
    }

    #[test]
    fn greedy_fast_path_keeps_errors() {
        let config = SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        };
        let mut rng = SplitMix64::new(1);
        let bad = [0.0, f32::NAN, f32::INFINITY];
        // NaN != NaN, so compare the rendered errors.
        assert_eq!(
            format!(
                "{:?}",
                try_sample_with_history(&bad, &config, &[], &[], &mut rng)
            ),
            format!("{:?}", reference(&bad, &config, &[], &[]))
        );
        assert_eq!(
            try_sample_with_history(&[], &config, &[], &[], &mut rng),
            Err(SamplerError::EmptyLogits)
        );
    }
}

#[cfg(test)]
fn arq7_proptest_config() -> proptest::test_runner::Config {
    proptest::test_runner::contextualize_config(proptest::test_runner::Config {
        rng_algorithm: proptest::test_runner::RngAlgorithm::ChaCha,
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x4152_5137_5341_4d50),
        failure_persistence: Some(Box::new(
            proptest::test_runner::FileFailurePersistence::SourceParallel("proptest-regressions"),
        )),
        ..proptest::test_runner::Config::default()
    })
}

#[cfg(test)]
mod arq7_greedy;
#[cfg(test)]
mod arq7_nonfinite;
#[cfg(test)]
mod arq7_tie;

#[cfg(test)]
mod topk_candidates_tests {
    use super::*;

    #[test]
    fn shaped_distribution_from_topk_matches_sparse_without_penalties() {
        let mut logits = vec![-12.0f32; 32];
        for i in 0..8 {
            logits[i] = (8 - i) as f32;
        }
        let config = SamplerConfig {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: Some(7),
        };
        let sparse = shaped_distribution_sparse(&logits, &config, &[], &[]).unwrap();
        let mut sorted: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        sorted.truncate(8);
        let from_topk = shaped_distribution_from_topk(&sorted, &config).unwrap();

        assert_eq!(from_topk.len(), sparse.len());
        for (&(ti, tp), &(si, sp)) in from_topk.iter().zip(sparse.iter()) {
            assert_eq!(ti, si);
            assert!(
                (tp - sp).abs() < 1e-6,
                "token {ti}: from_topk={tp} vs sparse={sp}"
            );
        }
    }
}
