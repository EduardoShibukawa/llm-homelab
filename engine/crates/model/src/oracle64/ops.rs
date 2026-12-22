use anyhow::{Result, ensure};

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub fn softmax(logits: &[f64]) -> Result<Vec<f64>> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
        "softmax requires finite non-empty logits"
    );
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut output: Vec<f64> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum = output.iter().sum::<f64>();
    ensure!(
        sum.is_finite() && sum > 0.0,
        "softmax normalizer is invalid"
    );
    for value in &mut output {
        *value /= sum;
    }
    Ok(output)
}

pub fn rms_norm(x: &[f64], weight: &[f64], eps: f64) -> Result<Vec<f64>> {
    ensure!(
        !x.is_empty() && x.len() == weight.len(),
        "RMS norm shape mismatch"
    );
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inverse = (mean + eps).sqrt().recip();
    Ok(x.iter().zip(weight).map(|(v, w)| v * inverse * w).collect())
}

/// Grouped RMS norm over consecutive streams of `width` values.
pub fn grouped_rms_norm(x: &[f64], weight: &[f64], width: usize, eps: f64) -> Result<Vec<f64>> {
    ensure!(
        width > 0 && !x.is_empty() && x.len() == weight.len() && x.len() % width == 0,
        "grouped RMS norm shape mismatch"
    );
    let mut output = vec![0.0; x.len()];
    for group in 0..x.len() / width {
        let start = group * width;
        let mean = x[start..start + width].iter().map(|v| v * v).sum::<f64>() / width as f64;
        let inverse = (mean + eps).sqrt().recip();
        for column in 0..width {
            output[start + column] = x[start + column] * inverse * weight[start + column];
        }
    }
    Ok(output)
}

pub fn l2_normalize(x: &mut [f64], scale: f64) {
    let norm = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt().recip();
    for value in x {
        *value *= norm * scale;
    }
}

pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_math_uses_float64() {
        let p = softmax(&[0.0, 1.0, -1.0]).unwrap();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-15);
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-15);
        let n = rms_norm(&[1.0, 2.0], &[1.0, 1.0], 0.0).unwrap();
        assert!((n[0] - (2.0f64 / 5.0).sqrt()).abs() < 1e-15);
    }
}
