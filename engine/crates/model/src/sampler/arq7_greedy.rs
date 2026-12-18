use super::*;
use proptest::prelude::*;

fn sampler_case() -> impl Strategy<Value = (Vec<f32>, Vec<usize>, Vec<usize>, SamplerConfig)> {
    (
        prop::collection::vec(-10_000.0f32..10_000.0f32, 3..64),
        prop::collection::vec(0usize..64, 0..12),
        prop::collection::vec(0usize..64, 0..12),
        0.5f32..2.0f32,
        -2.0f32..2.0f32,
        -2.0f32..2.0f32,
    )
        .prop_map(
            |(
                mut logits,
                prompt,
                completion,
                repetition_penalty,
                presence_penalty,
                frequency_penalty,
            )| {
                // Force an exact raw tie. Histories exclude the tied tokens, so
                // their adjusted values remain equal after every penalty.
                logits[1] = logits[0];
                let tied_token_count = logits.len() - 2;
                let map_history = |history: Vec<usize>| {
                    history
                        .into_iter()
                        .map(|token| 2 + token % tied_token_count)
                        .collect()
                };
                let config = SamplerConfig {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.0,
                    repetition_penalty,
                    presence_penalty,
                    frequency_penalty,
                    seed: Some(1),
                };
                (logits, map_history(prompt), map_history(completion), config)
            },
        )
}

proptest! {
    #![proptest_config(arq7_proptest_config())]

    #[test]
    fn greedy_fast_path_matches_reference(
        (logits, prompt, completion, config) in sampler_case()
    ) {
        let mut rng = SplitMix64::new(1);
        let fast = try_sample_with_history(&logits, &config, &prompt, &completion, &mut rng)
            .expect("greedy fast path should accept finite logits");
        let reference_distribution = shaped_distribution(&logits, &config, &prompt, &completion)
            .expect("reference distribution should accept finite logits");
        let reference_token = reference_distribution
            .iter()
            .position(|&probability| probability == 1.0)
            .expect("greedy reference distribution should be one-hot");

        // Independently apply the documented tie rule: the first maximum of
        // the adjusted logits wins. This is intentionally not the raw argmax.
        let adjusted = adjust_logits(&logits, &config, &prompt, &completion)
            .expect("adjusted logits should be finite");
        let reference_token_from_adjusted = adjusted
            .iter()
            .enumerate()
            .skip(1)
            .fold((0, adjusted[0]), |(best, best_value), (index, &value)| {
                if value > best_value {
                    (index, value)
                } else {
                    (best, best_value)
                }
            })
            .0;

        prop_assert_eq!(adjusted[0], adjusted[1], "the forced tie must survive penalties");
        prop_assert_eq!(fast, reference_token);
        prop_assert_eq!(fast, reference_token_from_adjusted);
    }
}
