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
    fn residual_distribution_is_nonnegative_and_normalized(
        (target, draft) in valid_distributions()
    ) {
        let residual = residual_distribution(&target, &draft)
            .expect("valid distributions should produce a residual");

        prop_assert_eq!(residual.len(), target.len());
        prop_assert!(residual.iter().all(|value| value.is_finite() && *value >= 0.0));
        let total: f64 = residual.iter().sum();
        prop_assert!((total - 1.0).abs() < 1e-12, "residual sum was {total}");
    }
}
