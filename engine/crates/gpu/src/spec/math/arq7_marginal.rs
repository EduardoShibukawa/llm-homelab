use super::*;
use proptest::prelude::*;

fn valid_distributions() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    prop::collection::vec((1e-9f64..1e9f64, 1e-9f64..1e9f64), 1..32).prop_map(|weights| {
        let target_sum: f64 = weights.iter().map(|(target, _)| *target).sum();
        let draft_sum: f64 = weights.iter().map(|(_, draft)| *draft).sum();
        let target = weights
            .iter()
            .map(|(target, _)| target / target_sum)
            .collect::<Vec<_>>();
        let draft = weights
            .iter()
            .map(|(_, draft)| draft / draft_sum)
            .collect::<Vec<_>>();
        (target, draft)
    })
}

proptest! {
    #![proptest_config(arq7_proptest_config())]

    #[test]
    fn speculative_marginal_recovers_target(
        (target, draft) in valid_distributions()
    ) {
        let marginal = speculative_output_marginal(&target, &draft)
            .expect("valid distributions should produce a marginal");

        prop_assert_eq!(marginal.len(), target.len());
        prop_assert!(marginal.iter().all(|value| value.is_finite() && *value >= 0.0));
        let marginal_sum: f64 = marginal.iter().sum();
        prop_assert!((marginal_sum - 1.0).abs() < 1e-12, "marginal sum was {marginal_sum}");
        for (index, (&target_probability, &marginal_probability)) in
            target.iter().zip(marginal.iter()).enumerate()
        {
            // Match the tolerance used by the existing exact-marginal test.
            prop_assert!(
                (target_probability - marginal_probability).abs() < 1e-12,
                "marginal mismatch at token {index}: target={target_probability}, marginal={marginal_probability}"
            );
        }
    }
}
