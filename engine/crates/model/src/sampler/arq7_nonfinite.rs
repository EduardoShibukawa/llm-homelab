use super::*;
use proptest::prelude::*;

fn nonfinite_case() -> impl Strategy<Value = (Vec<f32>, usize)> {
    (
        0usize..3,
        0usize..16,
        prop::collection::vec(-100.0f32..100.0f32, 1..16),
    )
        .prop_flat_map(|(kind, position, mut logits)| {
            let index = position % logits.len();
            logits[index] = match kind {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
            Just((logits, index))
        })
}

proptest! {
    #![proptest_config(arq7_proptest_config())]

    #[test]
    fn greedy_rejects_nonfinite_logits_like_the_reference(
        (logits, index) in nonfinite_case()
    ) {
        let config = SamplerConfig {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: Some(1),
        };
        let mut rng = SplitMix64::new(1);
        let fast = try_sample_with_history(&logits, &config, &[], &[], &mut rng);
        let reference = shaped_distribution(&logits, &config, &[], &[]);
        let fast_debug = format!("{fast:?}");
        let reference_debug = format!("{reference:?}");

        prop_assert!(
            matches!(
                &fast,
                Err(SamplerError::NonFiniteLogit { index: error_index, .. })
                    if error_index == &index
            ),
            "the fast path must reject the non-finite logit at index {index}"
        );
        prop_assert_eq!(fast_debug, reference_debug);
    }
}
