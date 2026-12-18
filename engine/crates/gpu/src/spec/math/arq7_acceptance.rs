use super::*;
use proptest::prelude::*;

fn valid_distributions() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, usize)> {
    (
        prop::collection::vec((1e-9f64..1e9f64, 1e-9f64..1e9f64), 1..32),
        0usize..32,
    )
        .prop_map(|(weights, token)| {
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
            let token = token % target.len();
            (target, draft, token)
        })
}

proptest! {
    #![proptest_config(arq7_proptest_config())]

    #[test]
    fn acceptance_probability_is_the_bounded_ratio(
        (target, draft, token) in valid_distributions()
    ) {
        let actual = acceptance_probability(&target, &draft, token);
        let expected = (target[token] / draft[token]).min(1.0);

        prop_assert!(actual.is_finite());
        prop_assert!((0.0..=1.0).contains(&actual));
        prop_assert_eq!(actual, expected);
    }
}
