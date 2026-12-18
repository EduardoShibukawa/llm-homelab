use super::*;
use proptest::prelude::*;

fn tie_case() -> impl Strategy<Value = (Vec<f32>, Vec<usize>, Vec<usize>, SamplerConfig)> {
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
                // Tokens 0 and 1 are the global maximum. The large gap keeps
                // every other token below them even after bounded penalties.
                let tied_value = logits[0];
                logits[1] = tied_value;
                for value in &mut logits[2..] {
                    *value = tied_value - 100_000.0;
                }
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
    fn greedy_ties_select_lowest_adjusted_index(
        (logits, prompt, completion, config) in tie_case()
    ) {
        let adjusted = adjust_logits(&logits, &config, &prompt, &completion)
            .expect("adjusted logits should be finite");
        prop_assert_eq!(adjusted[0], adjusted[1]);
        prop_assert!(adjusted[2..].iter().all(|&value| value < adjusted[0]));

        let mut rng = SplitMix64::new(1);
        let fast = try_sample_with_history(&logits, &config, &prompt, &completion, &mut rng)
            .expect("greedy fast path should accept finite logits");
        let reference_distribution = shaped_distribution(&logits, &config, &prompt, &completion)
            .expect("reference distribution should accept finite logits");
        let reference_token = reference_distribution
            .iter()
            .position(|&probability| probability == 1.0)
            .expect("greedy reference distribution should be one-hot");

        prop_assert_eq!(fast, 0, "an adjusted tie must select the lower token index");
        prop_assert_eq!(reference_token, 0);
    }
}
