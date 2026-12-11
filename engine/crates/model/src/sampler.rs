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
pub fn shaped_distribution(
    logits: &[f32],
    config: &SamplerConfig,
    prompt_tokens: &[usize],
    completion_tokens: &[usize],
) -> Result<Vec<f64>, SamplerError> {
    validate_config(config)?;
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
    let probs = shaped_distribution(logits, config, prompt_tokens, completion_tokens)?;
    if config.temperature <= 0.0 {
        return Ok(argmax_f64(&probs));
    }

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
