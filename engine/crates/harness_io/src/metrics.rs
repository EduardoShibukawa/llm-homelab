use serde::{Deserialize, Serialize};

fn assert_same_len(reference: &[f32], candidate: &[f32]) {
    assert_eq!(
        reference.len(),
        candidate.len(),
        "metric inputs must have the same length"
    );
}

/// Relative L2 error: ||reference - candidate||_2 / ||reference||_2.
pub fn rel_l2(reference: &[f32], candidate: &[f32]) -> f64 {
    assert_same_len(reference, candidate);
    let mut difference_squared = 0.0f64;
    let mut reference_squared = 0.0f64;
    for (&reference, &candidate) in reference.iter().zip(candidate) {
        let difference = reference as f64 - candidate as f64;
        difference_squared += difference * difference;
        let reference = reference as f64;
        reference_squared += reference * reference;
    }
    if reference_squared == 0.0 {
        if difference_squared == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (difference_squared / reference_squared).sqrt()
    }
}

/// Maximum absolute element-wise error.
pub fn max_abs(reference: &[f32], candidate: &[f32]) -> f64 {
    assert_same_len(reference, candidate);
    reference
        .iter()
        .zip(candidate)
        .map(|(&reference, &candidate)| (reference as f64 - candidate as f64).abs())
        .fold(0.0, f64::max)
}

/// Cosine similarity in float64, or zero when either vector has zero norm.
pub fn cosine(reference: &[f32], candidate: &[f32]) -> f64 {
    assert_same_len(reference, candidate);
    let mut dot = 0.0f64;
    let mut reference_squared = 0.0f64;
    let mut candidate_squared = 0.0f64;
    for (&reference, &candidate) in reference.iter().zip(candidate) {
        let reference = reference as f64;
        let candidate = candidate as f64;
        dot += reference * candidate;
        reference_squared += reference * reference;
        candidate_squared += candidate * candidate;
    }
    let denominator = reference_squared.sqrt() * candidate_squared.sqrt();
    if denominator == 0.0 {
        0.0
    } else {
        dot / denominator
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    assert!(!logits.is_empty(), "log-softmax requires non-empty logits");
    let maximum = logits
        .iter()
        .map(|&value| value as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp = logits
        .iter()
        .map(|&value| ((value as f64) - maximum).exp())
        .sum::<f64>();
    let log_normalizer = maximum + sum_exp.ln();
    logits
        .iter()
        .map(|&value| (value as f64) - log_normalizer)
        .collect()
}

/// KL(reference || candidate), with both inputs interpreted as unnormalized logits.
pub fn kl_from_logits(reference: &[f32], candidate: &[f32]) -> f64 {
    assert_same_len(reference, candidate);
    let reference_log_probs = log_softmax(reference);
    let candidate_log_probs = log_softmax(candidate);
    reference_log_probs
        .iter()
        .zip(candidate_log_probs)
        .map(|(&reference_log_prob, candidate_log_prob)| {
            let probability = reference_log_prob.exp();
            if probability == 0.0 {
                0.0
            } else {
                probability * (reference_log_prob - candidate_log_prob)
            }
        })
        .sum()
}

/// Return up to `k` `(index, value)` pairs in descending value order.
/// Ties are resolved by ascending index; NaNs use IEEE total ordering.
pub fn topk(values: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed = values.iter().copied().enumerate().collect::<Vec<_>>();
    indexed.sort_by(|(left_index, left), (right_index, right)| {
        right
            .total_cmp(left)
            .then_with(|| left_index.cmp(right_index))
    });
    indexed.truncate(k.min(indexed.len()));
    indexed
}

/// Distance between adjacent BF16 values in the binade containing `value`.
pub fn bf16_ulp(value: f32) -> f32 {
    if value.is_nan() || value.is_infinite() {
        return f32::NAN;
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return f32::from_bits(1 << 16);
    }
    // Truncation, rather than rounding, keeps values just below a binade
    // boundary in the binade where the original value actually resides.
    let truncated = f32::from_bits(magnitude.to_bits() & 0xffff_0000);
    let bf16_bits = (truncated.to_bits() >> 16) as u16;
    let exponent = ((bf16_bits >> 7) & 0xff) as i32;
    if exponent == 0 {
        // Smallest positive BF16 subnormal: 2^-133.
        f32::from_bits(1 << 16)
    } else {
        2.0f32.powi(exponent - 127 - 7)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub test: String,
    pub tensor: String,
    pub rel_l2: f64,
    pub max_abs: f64,
    pub cos: f64,
    pub pass: bool,
}

impl ParityReport {
    pub fn new(
        test: impl Into<String>,
        tensor: impl Into<String>,
        reference: &[f32],
        candidate: &[f32],
        pass: bool,
    ) -> Self {
        Self {
            test: test.into(),
            tensor: tensor.into(),
            rel_l2: rel_l2(reference, candidate),
            max_abs: max_abs(reference, candidate),
            cos: cosine(reference, candidate),
            pass,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_match_simple_values() {
        let reference = [3.0, 4.0];
        let candidate = [3.0, 3.0];
        assert_eq!(rel_l2(&reference, &candidate), 0.2);
        assert_eq!(max_abs(&reference, &candidate), 1.0);
        let expected_cosine = 21.0 / (5.0 * 18.0f64.sqrt());
        assert!((cosine(&reference, &candidate) - expected_cosine).abs() < 1e-15);
        assert_eq!(rel_l2(&[0.0], &[0.0]), 0.0);
        assert_eq!(rel_l2(&[0.0], &[1.0]), f64::INFINITY);
        assert_eq!(cosine(&[0.0], &[1.0]), 0.0);
    }

    #[test]
    fn kl_is_stable_and_directional() {
        let logits = [1000.0, 999.0, -1000.0];
        assert!(kl_from_logits(&logits, &logits).abs() < 1e-15);
        let kl = kl_from_logits(&logits, &[1000.0, 998.0, -1000.0]);
        assert!(kl > 0.0 && kl < 1.0, "unexpected KL {kl}");
    }

    #[test]
    fn topk_orders_values_and_breaks_ties_by_index() {
        assert_eq!(
            topk(&[1.0, 3.0, 3.0, 2.0], 3),
            vec![(1, 3.0), (2, 3.0), (3, 2.0)]
        );
        assert!(topk(&[1.0], 0).is_empty());
        assert_eq!(topk(&[1.0], 5), vec![(0, 1.0)]);
    }

    #[test]
    fn bf16_ulp_covers_normals_subnormals_and_boundaries() {
        assert_eq!(bf16_ulp(1.0), 2.0f32.powi(-7));
        assert_eq!(bf16_ulp(-40.0), 0.25);
        assert_eq!(bf16_ulp(f32::from_bits(0x3f7fffff)), 2.0f32.powi(-8));
        assert_eq!(bf16_ulp(0.0), f32::from_bits(1 << 16));
        assert!(bf16_ulp(f32::NAN).is_nan());
        assert!(bf16_ulp(f32::INFINITY).is_nan());
    }

    #[test]
    fn parity_report_serializes_contract_fields() {
        let report = ParityReport::new("unit", "activation", &[1.0], &[1.0], true);
        let json = serde_json::to_value(report).unwrap();
        for field in ["test", "tensor", "rel_l2", "max_abs", "cos", "pass"] {
            assert!(json.get(field).is_some(), "missing field {field}");
        }
    }
}
