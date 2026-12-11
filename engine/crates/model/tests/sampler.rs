use model::sampler::{
    Sampler, SamplerConfig, SamplerError, SplitMix64, argmax, sample, shaped_distribution,
    try_sample, try_sample_with_history,
};

fn neutral_config() -> SamplerConfig {
    SamplerConfig {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        seed: Some(7),
    }
}

fn reference_softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<f64> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = probs.iter().sum();
    for probability in &mut probs {
        *probability /= sum;
    }
    probs
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-7,
            "index {index}: actual={actual:.16}, expected={expected:.16}"
        );
    }
}

fn distribution(logits: &[f32], config: &SamplerConfig) -> Vec<f64> {
    shaped_distribution(logits, config, &[], &[]).expect("valid synthetic distribution")
}

#[test]
fn defaults_match_spec_001() {
    let config = SamplerConfig::default();
    assert_eq!(config.temperature, 1.0);
    assert_eq!(config.top_p, 0.95);
    assert_eq!(config.top_k, 20);
    assert_eq!(config.min_p, 0.0);
    assert_eq!(config.presence_penalty, 0.0);
    assert_eq!(config.frequency_penalty, 0.0);
    assert_eq!(config.repetition_penalty, 1.0);
    assert_eq!(config.seed, None);
}

#[test]
fn splitmix64_matches_reference_vectors() {
    let mut rng = SplitMix64::new(0);
    assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
}

#[test]
fn repetition_penalty_uses_prompt_and_completion_once_per_token() {
    let config = SamplerConfig {
        repetition_penalty: 2.0,
        ..neutral_config()
    };
    // Positive logits are divided and negative logits are multiplied. Token 1
    // occurs twice but repetition is presence-based, not count-based.
    let actual = shaped_distribution(&[4.0, -4.0, 1.0], &config, &[0], &[1, 1])
        .expect("repetition distribution");
    assert_close(&actual, &reference_softmax(&[2.0, -8.0, 1.0]));
}

#[test]
fn presence_and_frequency_penalties_use_completion_counts() {
    let config = SamplerConfig {
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..neutral_config()
    };
    // token 0: 2 - 0.5 - 2*0.25 = 1
    // token 1: 1 - 0.5 - 1*0.25 = 0.25
    // token 2 is prompt-only, so OpenAI-style presence/frequency do not apply.
    let actual = shaped_distribution(&[2.0, 1.0, 0.0, -1.0], &config, &[2], &[0, 0, 1])
        .expect("penalty distribution");
    assert_close(&actual, &reference_softmax(&[1.0, 0.25, 0.0, -1.0]));
}

#[test]
fn penalties_precede_temperature_and_greedy_argmax() {
    let config = SamplerConfig {
        temperature: 2.0,
        repetition_penalty: 2.0,
        ..neutral_config()
    };
    let actual =
        shaped_distribution(&[4.0, 0.0], &config, &[0], &[]).expect("temperature distribution");
    assert_close(&actual, &reference_softmax(&[1.0, 0.0]));

    let greedy = SamplerConfig {
        temperature: 0.0,
        repetition_penalty: 4.0,
        ..neutral_config()
    };
    // Raw argmax is token 1; repetition changes it to token 0 before argmax.
    let mut sampler = Sampler::new(greedy, &[1]).expect("greedy sampler");
    assert_eq!(sampler.sample(&[1.0, 2.0]).expect("greedy draw"), 0);
}

#[test]
fn top_k_filters_and_breaks_ties_by_lower_index() {
    let logits = [4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 1.0f32.ln()];
    let config = SamplerConfig {
        top_k: 2,
        ..neutral_config()
    };
    assert_close(
        &distribution(&logits, &config),
        &[4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0],
    );

    let tied = SamplerConfig {
        top_k: 1,
        ..neutral_config()
    };
    let mut sampler = Sampler::new(tied, &[]).expect("tied sampler");
    for _ in 0..32 {
        assert_eq!(sampler.sample(&[1.0, 1.0, 0.0]).expect("tied draw"), 0);
    }
}

#[test]
fn top_k_one_is_argmax_for_every_draw() {
    let config = SamplerConfig {
        top_k: 1,
        ..neutral_config()
    };
    let logits = [-2.0, 3.0, 3.0, 1.0];
    let mut sampler = Sampler::new(config, &[]).expect("top-k sampler");
    for _ in 0..100 {
        assert_eq!(
            sampler.sample(&logits).expect("top-k draw"),
            argmax(&logits)
        );
    }
}

#[test]
fn top_p_includes_the_token_crossing_the_nucleus() {
    let logits = [4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 1.0f32.ln()];
    let config = SamplerConfig {
        top_p: 0.5,
        ..neutral_config()
    };
    // Original probabilities are [0.4, 0.3, 0.2, 0.1]. The second token
    // crosses 0.5 and remains; final normalization gives [4/7, 3/7].
    assert_close(
        &distribution(&logits, &config),
        &[4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0],
    );
}

#[test]
fn top_k_then_top_p_uses_top_k_ranked_mass() {
    let logits = [4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 1.0f32.ln()];
    let config = SamplerConfig {
        top_k: 2,
        top_p: 0.5,
        ..neutral_config()
    };
    // MTPLX does not renormalize between the two masks: cumulative mass is
    // 0.4 then 0.7, so both tokens survive top-p=0.5.
    assert_close(
        &distribution(&logits, &config),
        &[4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0],
    );
}

#[test]
fn min_p_is_relative_to_the_shaped_maximum() {
    let logits = [4.0f32.ln(), 3.0f32.ln(), 2.0f32.ln(), 1.0f32.ln()];
    let config = SamplerConfig {
        min_p: 0.3,
        ..neutral_config()
    };
    // threshold = 0.3*0.4 = 0.12, so only p=0.1 is removed.
    assert_close(
        &distribution(&logits, &config),
        &[4.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 0.0],
    );
}

#[test]
fn same_seed_reproduces_one_hundred_draws() {
    let config = SamplerConfig {
        seed: Some(0x5eed_cafe_dead_beef),
        ..neutral_config()
    };
    let logits = [0.1, -0.5, 2.0, 0.7, 1.2, -1.0, 0.0, 0.4];
    let mut left = Sampler::new(config.clone(), &[3, 7]).expect("left sampler");
    let mut right = Sampler::new(config, &[3, 7]).expect("right sampler");
    let left_draws: Vec<usize> = (0..100)
        .map(|_| left.sample(&logits).expect("left draw"))
        .collect();
    let right_draws: Vec<usize> = (0..100)
        .map(|_| right.sample(&logits).expect("right draw"))
        .collect();
    assert_eq!(left_draws, right_draws);
    assert!(left_draws.iter().any(|&token| token != left_draws[0]));
}

#[test]
fn unfiltered_sampling_matches_softmax_chi_square() {
    const DRAWS: usize = 100_000;
    const CHI_SQUARE_CRITICAL_99_DF7: f64 = 18.475;

    let config = SamplerConfig {
        seed: Some(0x0123_4567_89ab_cdef),
        ..neutral_config()
    };
    let logits = [-1.2, -0.4, 0.0, 0.3, 0.8, 1.1, 1.7, 2.0];
    let expected = distribution(&logits, &config);
    let mut observed = [0usize; 8];
    let mut sampler = Sampler::new(config, &[]).expect("chi-square sampler");
    for _ in 0..DRAWS {
        observed[sampler.sample(&logits).expect("statistical draw")] += 1;
    }

    let chi_square: f64 = observed
        .iter()
        .zip(&expected)
        .map(|(&count, &probability)| {
            let expected_count = DRAWS as f64 * probability;
            let delta = count as f64 - expected_count;
            delta * delta / expected_count
        })
        .sum();
    println!(
        "chi_square={chi_square:.6}, df=7, critical_p_0_01={CHI_SQUARE_CRITICAL_99_DF7}, draws={DRAWS}, observed={observed:?}"
    );
    assert!(
        chi_square < CHI_SQUARE_CRITICAL_99_DF7,
        "chi-square {chi_square} exceeds 18.475 (p <= 0.01)"
    );
}

#[test]
fn stateful_history_and_caller_owned_rng_are_equivalent() {
    let config = SamplerConfig {
        repetition_penalty: 1.7,
        presence_penalty: 0.2,
        frequency_penalty: 0.1,
        ..neutral_config()
    };
    let logits = [1.0, 0.5, -0.25, 2.0];
    let prompt = [0, 3];
    let completion = [1, 1, 2];
    let mut stateful = Sampler::new(config.clone(), &prompt).expect("stateful sampler");
    for &token in &completion {
        stateful.observe(token);
    }
    let mut rng = SplitMix64::new(config.seed.expect("test seed"));
    let expected = try_sample_with_history(&logits, &config, &prompt, &completion, &mut rng)
        .expect("explicit-history draw");
    assert_eq!(stateful.sample(&logits).expect("stateful draw"), expected);
}

#[test]
fn non_finite_logits_return_typed_errors() {
    for (index, value) in [(0, f32::NAN), (1, f32::INFINITY), (2, f32::NEG_INFINITY)] {
        let mut logits = [0.0, 1.0, 2.0];
        logits[index] = value;
        let error = try_sample(&logits, &neutral_config()).expect_err("non-finite logit");
        match error {
            SamplerError::NonFiniteLogit {
                index: actual,
                value: actual_value,
            } => {
                assert_eq!(actual, index);
                if value.is_nan() {
                    assert!(actual_value.is_nan());
                } else {
                    assert_eq!(actual_value, value);
                }
            }
            other => panic!("wrong error variant: {other:?}"),
        }
    }
}

#[test]
fn invalid_inputs_and_configs_return_typed_errors() {
    assert_eq!(
        try_sample(&[], &neutral_config()).expect_err("empty logits"),
        SamplerError::EmptyLogits
    );
    let invalid_top_p = SamplerConfig {
        top_p: 1.01,
        ..neutral_config()
    };
    assert!(matches!(
        try_sample(&[0.0], &invalid_top_p),
        Err(SamplerError::InvalidConfig { field: "top_p", .. })
    ));
    let invalid_repetition = SamplerConfig {
        repetition_penalty: 0.0,
        ..neutral_config()
    };
    assert!(matches!(
        try_sample(&[0.0], &invalid_repetition),
        Err(SamplerError::InvalidConfig {
            field: "repetition_penalty",
            ..
        })
    ));
    let non_finite_config = SamplerConfig {
        temperature: f32::NAN,
        ..neutral_config()
    };
    assert!(matches!(
        try_sample(&[0.0], &non_finite_config),
        Err(SamplerError::NonFiniteConfig {
            field: "temperature",
            ..
        })
    ));
}

#[test]
fn legacy_sample_signature_remains_available() {
    let config = SamplerConfig::default();
    let first = sample(&[0.0, 0.1, 5.0, 0.0], &config);
    let second = sample(&[0.0, 0.1, 5.0, 0.0], &config);
    assert_eq!(first, second);
}
