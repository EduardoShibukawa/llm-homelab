//! Tiers de paridade do engine, para os testes CUDA.
//!
//! Cópia fiel de `engine/crates/gpu/src/harness.rs` (`Tier`, `metrics`,
//! `compare`, `bf16_bits`, `ulp_distance`): o `gpu` só compila no macOS, então
//! o CUDA não pode importar de lá. Quando a fronteira comum existir, isto sobe
//! para `harness-io` e as duas cópias viram uma.

use harness_io::metrics::{bf16_ulp, cosine, max_abs, rel_l2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierKind {
    /// T0: idêntico na granularidade BF16.
    Exact,
    /// T1, operações lineares (mismatch_frac <= 1e-3).
    Linear,
    /// T1, operações com exp/sigmoid/softplus/silu/cos/sin/rsqrt (<= 2e-2).
    Transcendental,
    /// T2: estado recorrente f32.
    State,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tier {
    pub kind: TierKind,
    pub mismatch_frac_limit: f64,
    pub rel_l2_limit: Option<f64>,
    pub max_ulp_bf16: u32,
}

impl Tier {
    pub const T0: Tier = Tier {
        kind: TierKind::Exact,
        mismatch_frac_limit: 0.0,
        rel_l2_limit: None,
        max_ulp_bf16: 0,
    };

    pub const T1: Tier = Tier {
        kind: TierKind::Linear,
        mismatch_frac_limit: 1e-3,
        rel_l2_limit: Some(3e-3),
        max_ulp_bf16: 1,
    };

    pub const T1_TRANSCENDENTAL: Tier = Tier {
        kind: TierKind::Transcendental,
        mismatch_frac_limit: 2e-2,
        rel_l2_limit: Some(3e-3),
        max_ulp_bf16: 1,
    };

    /// T2 com limite explícito de `rel_l2`.
    pub const fn t2(rel_l2_limit: f64) -> Tier {
        Tier {
            kind: TierKind::State,
            mismatch_frac_limit: f64::INFINITY,
            rel_l2_limit: Some(rel_l2_limit),
            max_ulp_bf16: u32::MAX,
        }
    }

    pub fn label(&self) -> &'static str {
        match self.kind {
            TierKind::Exact => "T0",
            TierKind::Linear | TierKind::Transcendental => "T1",
            TierKind::State => "T2",
        }
    }
}

/// Uma linha do relatório de paridade.
#[derive(Debug, Clone)]
pub struct ParityRow {
    pub test: String,
    pub tensor: String,
    pub tier: String,
    pub mismatch_frac: f64,
    pub max_ulp_bf16: u32,
    pub rel_l2: f64,
    pub max_abs: f64,
    pub cos: f64,
    pub pass: bool,
}

impl ParityRow {
    /// Linha `PARITY {json}` que o script do Colab recolhe do stdout.
    pub fn report_line(&self) -> String {
        format!(
            "PARITY {{\"test\":\"{}\",\"tensor\":\"{}\",\"tier\":\"{}\",\"mismatch_frac\":{},\"max_ulp_bf16\":{},\"rel_l2\":{},\"max_abs\":{},\"pass\":{}}}",
            self.test,
            self.tensor,
            self.tier,
            json_number(self.mismatch_frac),
            self.max_ulp_bf16,
            json_number(self.rel_l2),
            json_number(self.max_abs),
            self.pass
        )
    }
}

fn json_number(value: f64) -> String {
    if value.is_finite() {
        format!("{value:e}")
    } else {
        "null".to_string()
    }
}

/// Compara `candidate` com `reference` sob `tier`.
pub fn compare(
    tier: Tier,
    test: impl Into<String>,
    tensor: impl Into<String>,
    reference: &[f32],
    candidate: &[f32],
) -> ParityRow {
    assert_eq!(
        reference.len(),
        candidate.len(),
        "parity metrics need equal lengths"
    );
    let mut mismatches = 0usize;
    let mut max_ulp = 0u32;
    for (&a, &b) in reference.iter().zip(candidate) {
        if bf16_bits(a) != bf16_bits(b) {
            mismatches += 1;
        }
        max_ulp = max_ulp.max(ulp_distance(a, b));
    }
    let mismatch_frac = mismatches as f64 / reference.len() as f64;
    let rel_l2 = rel_l2(reference, candidate);
    let pass = max_ulp <= tier.max_ulp_bf16
        && mismatch_frac <= tier.mismatch_frac_limit + f64::EPSILON
        && tier.rel_l2_limit.is_none_or(|limit| rel_l2 <= limit);
    ParityRow {
        test: test.into(),
        tensor: tensor.into(),
        tier: tier.label().to_string(),
        mismatch_frac,
        max_ulp_bf16: max_ulp,
        rel_l2,
        max_abs: max_abs(reference, candidate),
        cos: cosine(reference, candidate),
        pass,
    }
}

/// f32 → bits BF16 com arredondamento ao par mais próximo.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    (rounded >> 16) as u16
}

/// Bits BF16 → f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Distância em ULP BF16 (mesma definição do `gpu::harness`).
pub fn ulp_distance(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        // NaN == NaN conta como idêntico; NaN contra número, não.
        return if a.is_nan() && b.is_nan() {
            0
        } else {
            u32::MAX
        };
    }
    if a == b {
        return 0;
    }
    let (left, right) = (bf16_bits(a) as i32, bf16_bits(b) as i32);
    if left == right {
        return 0;
    }
    if (left & 0x8000) == (right & 0x8000) {
        (left - right).unsigned_abs()
    } else {
        let magnitude = a.abs().max(b.abs());
        if magnitude == 0.0 {
            return 0;
        }
        (((a - b).abs() / bf16_ulp(magnitude)) as u32).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_vectors_pass_t0() {
        let values = [1.0f32, -2.5, 3.25, 0.0];
        assert!(compare(Tier::T0, "t", "x", &values, &values).pass);
    }

    #[test]
    fn one_bf16_ulp_fails_t0_and_passes_t1_on_long_vectors() {
        let reference = vec![1.0f32; 2000];
        let mut candidate = reference.clone();
        candidate[0] = bf16_to_f32(bf16_bits(1.0) + 1);
        assert!(!compare(Tier::T0, "t", "x", &reference, &candidate).pass);
        assert!(compare(Tier::T1, "t", "x", &reference, &candidate).pass);
    }

    #[test]
    fn bf16_rounding_is_round_to_nearest_even() {
        // 1 + 2^-8 fica exatamente no meio: arredonda para o par (1.0).
        assert_eq!(bf16_bits(1.0 + 2f32.powi(-8)), bf16_bits(1.0));
        assert_eq!(bf16_to_f32(bf16_bits(-3.5)), -3.5);
    }
}
