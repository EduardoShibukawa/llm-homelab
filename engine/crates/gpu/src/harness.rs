//! Parity harness shared by every GPU slice.
//!
//! Each kernel test prints one JSON line per tensor and writes
//! `docs/tasks/TASK-003-artifacts/compare_V<x>.json`, so the judge (and the
//! ratchet) can compare numbers across slices without reading the logs:
//!
//! ```text
//! {"test","tensor","tier","mismatch_frac","max_ulp_bf16","rel_l2","max_abs","pass"}
//! ```
//!
//! Tiers are the ones fixed by the V1 plan, §2:
//! - `T0` (exato): identical after rounding to BF16 — `mismatch_frac == 0` and
//!   `max_ulp_bf16 == 0` (kernels that port the MLX order of operations without
//!   transcendentais). `rel_l2` fica apenas informativo: dois f32 que caem no
//!   mesmo BF16 são indistinguíveis para o engine;
//! - `T1` (≤ 1 ULP BF16): `max_ulp_bf16 <= 1`, `mismatch_frac <= 1e-3` for
//!   linear ops (or `<= 2e-2` with `exp/sigmoid/softplus/silu/cos/sin/rsqrt`),
//!   `rel_l2 <= 3e-3`;
//! - `T2` (estado f32): recurrent state, `rel_l2 <= 1e-5` per step and
//!   `<= 1e-4` after 156 steps (P3).
//!
//! Definitions used here:
//! `mismatch_frac` — fraction of elements whose BF16-rounded values differ;
//! `max_ulp_bf16`  — largest distance in BF16 ULP between the rounded values
//! (absolute difference of the bit patterns, with `-0.0` normalised to `0.0`);
//! `rel_l2` / `max_abs` / `cos` — the metrics of `harness_io`.

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use harness_io::metrics::{bf16_ulp, cosine, max_abs, rel_l2};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierKind {
    /// T0: identical at BF16 granularity.
    Exact,
    /// T1, linear ops (mismatch_frac <= 1e-3).
    Linear,
    /// T1, ops with exp/sigmoid/softplus/silu/cos/sin/rsqrt (<= 2e-2).
    Transcendental,
    /// T2: recurrent f32 state.
    State,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tier {
    pub kind: TierKind,
    pub mismatch_frac_limit: f64,
    /// `None` = `rel_l2` apenas informativo (T0 julga pelos bits de BF16).
    pub rel_l2_limit: Option<f64>,
    pub max_ulp_bf16: u32,
}

/// Metadata captured by the common benchmark guard.
///
/// `valid` is false when a caller explicitly allowed a battery-powered debug
/// run. Such a run may continue for diagnostics, but its timings must never be
/// treated as admissible benchmark evidence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchGuard {
    pub power: String,
    pub valid: bool,
    #[serde(default)]
    pub gpu_mhz: Option<f64>,
}

impl BenchGuard {
    pub fn is_ac(&self) -> bool {
        self.power == "AC Power"
    }
}

/// Parse `pmset -g batt` output and enforce the benchmark power policy.
///
/// This pure entry point keeps the detection testable without changing the
/// machine's actual power source. `allow_battery` is the explicit debug
/// override controlled by `LLMH_ALLOW_BATTERY=1`.
pub fn bench_guard_from_power_output(output: &str, allow_battery: bool) -> Result<BenchGuard> {
    let power = if output.contains("AC Power") {
        "AC Power"
    } else if output.contains("Battery Power") {
        "Battery Power"
    } else {
        "Unknown"
    };

    if power != "AC Power" {
        if power == "Battery Power" && allow_battery {
            return Ok(BenchGuard {
                power: power.to_string(),
                valid: false,
                gpu_mhz: bench_gpu_mhz(),
            });
        }
        anyhow::bail!(
            "benchmark requires AC power (pmset -g batt reported {power:?}); \
             set LLMH_ALLOW_BATTERY=1 only for debugging (results are invalid)"
        );
    }

    Ok(BenchGuard {
        power: power.to_string(),
        valid: true,
        gpu_mhz: bench_gpu_mhz(),
    })
}

/// Fail early unless the benchmark host is on AC power and return metadata to
/// embed in the benchmark JSON.
pub fn bench_guard() -> Result<BenchGuard> {
    let output = Command::new("pmset")
        .args(["-g", "batt"])
        .output()
        .context("run pmset -g batt")?;
    if !output.status.success() {
        anyhow::bail!(
            "pmset -g batt failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let allow_battery = std::env::var("LLMH_ALLOW_BATTERY").as_deref() == Ok("1");
    bench_guard_from_power_output(&String::from_utf8_lossy(&output.stdout), allow_battery)
}

fn bench_gpu_mhz() -> Option<f64> {
    let value = std::env::var("LLMH_BENCH_GPU_MHZ").ok()?;
    let value = value.trim().parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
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

    /// T2 with an explicit `rel_l2` limit (1e-5 per step, 1e-4 after P3).
    pub const fn t2(rel_l2_limit: f64) -> Tier {
        Tier {
            kind: TierKind::State,
            // Estado f32: o critério é o rel_l2; BF16 não é a granularidade.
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

/// Round-to-nearest-even to BF16 and return the 16-bit pattern.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    (rounded >> 16) as u16
}

/// BF16 bits → f32 (a BF16 value is the high half of an IEEE-754 f32).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Distance in BF16 ULP (absolute difference of the rounded bit patterns).
///
/// Values that cross zero are reported in BF16 ULP of the larger magnitude,
/// because the bit-pattern difference of `+x` and `-x` is not a linear measure.
pub fn ulp_distance(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        // NaN == NaN is "identical" for parity purposes; NaN vs a number is not.
        return if a.is_nan() && b.is_nan() { 0 } else { u32::MAX };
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParityRow {
    pub test: String,
    pub tensor: String,
    pub tier: String,
    pub mismatch_frac: f64,
    pub max_ulp_bf16: u32,
    pub rel_l2: f64,
    pub max_abs: f64,
    pub pass: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ParityMetrics {
    pub mismatch_frac: f64,
    pub max_ulp_bf16: u32,
    pub rel_l2: f64,
    pub max_abs: f64,
    pub cos: f64,
}

pub fn metrics(reference: &[f32], candidate: &[f32]) -> ParityMetrics {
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
    ParityMetrics {
        mismatch_frac: mismatches as f64 / reference.len() as f64,
        max_ulp_bf16: max_ulp,
        rel_l2: rel_l2(reference, candidate),
        max_abs: max_abs(reference, candidate),
        cos: cosine(reference, candidate),
    }
}

/// Compare `candidate` against `reference` under `tier`, producing one row.
pub fn compare(
    tier: Tier,
    test: impl Into<String>,
    tensor: impl Into<String>,
    reference: &[f32],
    candidate: &[f32],
) -> ParityRow {
    let measured = metrics(reference, candidate);
    let pass = measured.max_ulp_bf16 <= tier.max_ulp_bf16
        && measured.mismatch_frac <= tier.mismatch_frac_limit + f64::EPSILON
        && tier
            .rel_l2_limit
            .is_none_or(|limit| measured.rel_l2 <= limit);
    ParityRow {
        test: test.into(),
        tensor: tensor.into(),
        tier: tier.label().to_string(),
        mismatch_frac: measured.mismatch_frac,
        max_ulp_bf16: measured.max_ulp_bf16,
        rel_l2: measured.rel_l2,
        max_abs: measured.max_abs,
        pass,
    }
}

pub fn all_pass(rows: &[ParityRow]) -> bool {
    !rows.is_empty() && rows.iter().all(|row| row.pass)
}

/// BF16 ULP of a value, re-exported from `harness_io` for convenience.
pub fn ulp_bf16(value: f32) -> f32 {
    bf16_ulp(value)
}

#[derive(Debug, Serialize)]
pub struct CompareArtifact {
    pub test: String,
    pub pass: bool,
    pub rows: Vec<ParityRow>,
}

pub fn write_compare_json(path: impl AsRef<Path>, artifact: &CompareArtifact) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(artifact)
        .context("serialize compare artifact")?;
    std::fs::write(path, format!("{json}\n")).with_context(|| format!("write {}", path.display()))
}

pub fn write_json(path: impl AsRef<Path>, value: &impl Serialize) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(value).context("serialize json")?;
    std::fs::write(path, format!("{json}\n")).with_context(|| format!("write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_guard_accepts_ac_and_rejects_battery() {
        let guard = bench_guard_from_power_output("Now drawing from 'AC Power'", false).unwrap();
        assert_eq!(guard.power, "AC Power");
        assert!(guard.valid);
        assert!(guard.is_ac());

        let error = bench_guard_from_power_output("Now drawing from 'Battery Power'", false)
            .expect_err("battery must be rejected");
        assert!(error.to_string().contains("requires AC power"));
    }

    #[test]
    fn bench_guard_debug_override_marks_battery_invalid() {
        let guard =
            bench_guard_from_power_output("Now drawing from 'Battery Power'", true).unwrap();
        assert_eq!(guard.power, "Battery Power");
        assert!(!guard.valid);
        assert!(!guard.is_ac());

        let error = bench_guard_from_power_output("unrecognized power state", true)
            .expect_err("unknown power state must not be treated as battery");
        assert!(error.to_string().contains("requires AC power"));
    }

    #[test]
    fn bf16_rounding_matches_expected_patterns() {
        assert_eq!(bf16_bits(1.0), 0x3F80);
        assert_eq!(bf16_bits(2.0), 0x4000);
        assert_eq!(bf16_bits(-1.0), 0xBF80);
        // round-to-nearest-even: the BF16 ULP at 1.0 is 2^-7, so 1.0 + 2^-8 is
        // a tie and must round to the even mantissa (0x3F80), while one half of
        // that above the tie rounds up to 0x3F81.
        assert_eq!(bf16_bits(1.0), 0x3F80);
        assert_eq!(bf16_bits(1.0 + 2.0f32.powi(-8)), 0x3F80);
        assert_eq!(bf16_bits(1.0 + 2.0f32.powi(-8) + 2.0f32.powi(-9)), 0x3F81);
    }

    #[test]
    fn ulp_distance_counts_bf16_steps() {
        assert_eq!(ulp_distance(1.0, 1.0), 0);
        assert_eq!(ulp_distance(1.0, 1.0 + 2.0f32.powi(-7)), 1);
        assert_eq!(ulp_distance(1.0, 1.0 + 2.0f32.powi(-6)), 2);
        assert_eq!(ulp_distance(0.0, -0.0), 0);
        assert_eq!(ulp_distance(f32::NAN, f32::NAN), 0);
        assert_eq!(ulp_distance(f32::NAN, 1.0), u32::MAX);
    }

    #[test]
    fn tiers_apply_their_thresholds() {
        let reference = vec![1.0f32, 2.0, 3.0];
        let identical = reference.clone();
        let row = compare(Tier::T0, "unit", "a", &reference, &identical);
        assert!(row.pass && row.mismatch_frac == 0.0 && row.max_ulp_bf16 == 0);

        // `mismatch_frac` is a fraction, so the T1/T0 comparison needs a
        // realistic vector length: one element of 1024 differing by 1 BF16 ULP
        // is 9.8e-4, inside the T1 limit and fatal for T0.
        let mut one_ulp = vec![1.0f32; 1024];
        one_ulp[7] = 1.0 + 2.0f32.powi(-7);
        let t0 = compare(Tier::T0, "unit", "b", &vec![1.0f32; 1024], &one_ulp);
        let t1 = compare(Tier::T1, "unit", "b", &vec![1.0f32; 1024], &one_ulp);
        assert!(!t0.pass, "T0 must reject a 1 ULP difference");
        assert!(t1.pass, "T1 accepts 1 ULP");
        assert_eq!(t1.max_ulp_bf16, 1);
        assert!((t1.mismatch_frac - 1.0 / 1024.0).abs() < 1e-12);
    }

    #[test]
    fn rel_l2_violations_fail_even_without_mismatches() {
        let reference = vec![1.0f32, 2.0, 3.0];
        let candidate = vec![1.5f32, 2.5, 3.5];
        let row = compare(Tier::T1, "unit", "c", &reference, &candidate);
        assert!(!row.pass);
        assert!(row.rel_l2 > Tier::T1.rel_l2_limit.unwrap());
    }

    #[test]
    fn t0_judges_bf16_bits_not_f32_bits() {
        // O caminho lento da V0b é bit-idêntico em BF16 (mismatch 0, ULP 0) mas
        // difere do oráculo em ~4e-8 de rel_l2 por contração FMA: T0 tem de
        // passar, porque BF16 não vê a diferença.
        let reference = vec![1.0f32; 64];
        let mut candidate = reference.clone();
        candidate[3] = f32::from_bits(1.0f32.to_bits() + 4);
        let row = compare(Tier::T0, "unit", "f32-noise", &reference, &candidate);
        assert!(row.pass, "{row:?}");
        assert!(row.mismatch_frac == 0.0 && row.max_ulp_bf16 == 0);
        // Um passo de BF16 inteiro, no entanto, quebra o T0.
        candidate[3] = 1.0 + 2.0f32.powi(-7);
        let row = compare(Tier::T0, "unit", "one-bf16-step", &reference, &candidate);
        assert!(!row.pass);
    }
}