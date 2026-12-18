use super::*;
use proptest::prelude::*;

proptest! {
    #![proptest_config(arq7_proptest_config())]

    #[test]
    fn depth_controller_stays_in_range_and_keeps_probing(
        (max_k, acceptance_bits) in (
            1usize..=MAX_MTP_DEPTH,
            prop::collection::vec(any::<bool>(), 576..768),
        )
    ) {
        const STEPS: usize = 192;
        let mut controller = DepthController::default();
        let mut last_selected = [0usize; MAX_MTP_DEPTH + 1];
        let mut largest_gap = [0usize; MAX_MTP_DEPTH + 1];

        for step in 1..=STEPS {
            let selected = controller.choose(max_k);
            prop_assert!(
                (1..=max_k).contains(&selected),
                "choose({max_k}) returned {selected}"
            );

            let bit_start = (step - 1) * 3;
            let accepted = acceptance_bits[bit_start..]
                .iter()
                .take(selected)
                .take_while(|&&accepted| accepted)
                .count();
            let elapsed_s = 0.01 + 0.005 * selected as f64 + if accepted < selected { 0.001 } else { 0.0 };
            controller.observe(selected, accepted, selected, elapsed_s);

            if last_selected[selected] != 0 {
                largest_gap[selected] = largest_gap[selected].max(step - last_selected[selected]);
            }
            last_selected[selected] = step;
        }

        for depth in 1..=max_k {
            prop_assert!(
                controller.cost_obs[depth] > 0,
                "depth {depth} was never measured"
            );
            prop_assert!(
                largest_gap[depth] <= DepthController::PROBE_EVERY * max_k,
                "depth {depth} was not selected for {} consecutive steps",
                largest_gap[depth]
            );
        }
    }
}
