use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use harness_io::metrics::max_abs;
use loader::Pack;
use model::dequant::dequant_affine_u32;
use model::engine_api::{LmEngine, MockEngine};
use model::precision::{Precision, round_bf16, rp};
use model::qlinear::{DenseBf16, QLinear};

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "llmh-s0-{}-{}-{tag}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path)
            .with_context(|| format!("create test directory {}", path.display()))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct SyntheticQuantized {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    x: Vec<f32>,
    out: usize,
    input: usize,
    groups: usize,
    group_size: usize,
    kpacked: usize,
    bits: u8,
}

fn bf16_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| half::bf16::from_f32(value).to_le_bytes())
        .collect()
}

fn synthetic_quantized(bits: u8, out: usize, group_size: usize, seed: usize) -> SyntheticQuantized {
    assert!(matches!(bits, 4 | 8));
    let groups = 2;
    let input = groups * group_size;
    let values_per_word = 32 / bits as usize;
    let kpacked = input / values_per_word;
    let modulus = 1usize << bits;
    let mut weight = Vec::with_capacity(out * kpacked * 4);
    for word_index in 0..out * kpacked {
        let mut word = 0u32;
        for slot in 0..values_per_word {
            let value = (word_index * 7 + slot * 5 + seed * 3 + 1) % modulus;
            word |= (value as u32) << (slot * bits as usize);
        }
        weight.extend_from_slice(&word.to_le_bytes());
    }
    let scales = bf16_bytes(
        (0..out * groups).map(|index| 0.125 + ((index * 3 + seed) % 7) as f32 * 0.03125),
    );
    let biases =
        bf16_bytes((0..out * groups).map(|index| ((index * 5 + seed) % 9) as f32 * 0.0625 - 0.25));
    let x = (0..3 * input)
        .map(|index| ((index * 11 + seed * 13) % 23) as f32 * 0.125 - 1.25)
        .collect();
    SyntheticQuantized {
        weight,
        scales,
        biases,
        x,
        out,
        input,
        groups,
        group_size,
        kpacked,
        bits,
    }
}

fn scalar_reference(case: &SyntheticQuantized, rows: usize) -> Result<Vec<f32>> {
    let weights = dequant_affine_u32(
        &case.weight,
        &case.scales,
        Some(&case.biases),
        case.out,
        case.input,
        case.bits,
        case.group_size,
        "BF16",
    )?;
    let mut output = vec![0.0f32; rows * case.out];
    for input_row in 0..rows {
        for output_row in 0..case.out {
            let mut accumulator = 0.0f32;
            for column in 0..case.input {
                accumulator += weights[output_row * case.input + column]
                    * case.x[input_row * case.input + column];
            }
            output[input_row * case.out + output_row] = accumulator;
        }
    }
    Ok(output)
}

#[test]
fn qlinear_matches_scalar_reference_for_4_and_8_bit_with_three_rows() -> Result<()> {
    for bits in [4, 8] {
        let case = synthetic_quantized(bits, 5, 8, bits as usize);
        let linear = QLinear::from_bytes(
            &case.weight,
            &case.scales,
            &case.biases,
            case.out,
            case.kpacked,
            case.groups,
            case.group_size,
        )?;
        assert_eq!(linear.bits(), bits);
        assert_eq!(linear.in_features(), case.input);
        assert_eq!(linear.out_features(), case.out);
        assert_eq!(linear.group_size(), case.group_size);
        let actual = linear.forward(&case.x, 3);
        let expected = scalar_reference(&case, 3)?;
        let error = max_abs(&expected, &actual);
        assert!(
            error <= 1e-5,
            "{bits}-bit QLinear max_abs={error}, expected <= 1e-5"
        );
    }
    Ok(())
}

fn write_expert_pack(directory: &Path, cases: &[SyntheticQuantized]) -> Result<()> {
    let experts = cases.len();
    let out = cases[0].out;
    let kpacked = cases[0].kpacked;
    let groups = cases[0].groups;
    let mut weight = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    for case in cases {
        assert_eq!(
            (case.out, case.kpacked, case.groups),
            (out, kpacked, groups)
        );
        weight.extend_from_slice(&case.weight);
        scales.extend_from_slice(&case.scales);
        biases.extend_from_slice(&case.biases);
    }
    let scales_offset = weight.len();
    let biases_offset = scales_offset + scales.len();
    let payload_end = biases_offset + biases.len();
    let header = serde_json::json!({
        "experts.up.weight": {
            "dtype": "U32",
            "shape": [experts, out, kpacked],
            "data_offsets": [0, scales_offset]
        },
        "experts.up.scales": {
            "dtype": "BF16",
            "shape": [experts, out, groups],
            "data_offsets": [scales_offset, biases_offset]
        },
        "experts.up.biases": {
            "dtype": "BF16",
            "shape": [experts, out, groups],
            "data_offsets": [biases_offset, payload_end]
        }
    });
    let header = serde_json::to_vec(&header)?;
    let path = directory.join("model.safetensors");
    let mut file =
        File::create(&path).with_context(|| format!("create synthetic pack {}", path.display()))?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.write_all(&weight)?;
    file.write_all(&scales)?;
    file.write_all(&biases)?;
    file.flush()?;
    Ok(())
}

#[test]
fn qlinear_expert_matches_each_manual_3d_slice() -> Result<()> {
    let directory = TestDir::new("expert-pack")?;
    let cases = (0..3)
        .map(|expert| synthetic_quantized(4, 4, 8, expert + 10))
        .collect::<Vec<_>>();
    write_expert_pack(directory.path(), &cases)?;
    let pack = Pack::open(directory.path())?;
    for (expert, case) in cases.iter().enumerate() {
        let linear = QLinear::expert(&pack, "experts.up", expert)?;
        assert_eq!(linear.bits(), 4);
        assert_eq!(linear.group_size(), 8);
        let actual = linear.forward(&case.x, 3);
        let expected = scalar_reference(case, 3)?;
        let error = max_abs(&expected, &actual);
        assert!(
            error <= 1e-5,
            "expert {expert} max_abs={error}, expected <= 1e-5"
        );
    }
    assert!(QLinear::expert(&pack, "experts.up", cases.len()).is_err());
    Ok(())
}

#[test]
fn dense_bf16_matches_scalar_reference() -> Result<()> {
    let out = 3;
    let input = 8;
    let rows = 3;
    let values = (0..out * input)
        .map(|index| (index % 13) as f32 * 0.25 - 1.5)
        .collect::<Vec<_>>();
    let weight = bf16_bytes(values.iter().copied());
    let linear = DenseBf16::from_bytes(&weight, out, input)?;
    let x = (0..rows * input)
        .map(|index| (index % 11) as f32 * 0.125 - 0.5)
        .collect::<Vec<_>>();
    let actual = linear.forward(&x, rows);
    let mut expected = vec![0.0f32; rows * out];
    for input_row in 0..rows {
        for output_row in 0..out {
            let mut accumulator = 0.0f32;
            for column in 0..input {
                let decoded = half::bf16::from_f32(values[output_row * input + column]).to_f32();
                accumulator += decoded * x[input_row * input + column];
            }
            expected[input_row * out + output_row] = accumulator;
        }
    }
    assert!(max_abs(&expected, &actual) <= 1e-6);
    Ok(())
}

#[test]
fn bf16_rounding_and_precision_toggle_follow_contract() {
    assert_eq!(round_bf16(1.0), 1.0);
    assert_eq!(round_bf16(1.00390625), 1.0);
    assert_eq!(round_bf16(1.01171875), 1.015625);
    assert!(round_bf16(f32::NAN).is_nan());

    let mut values = [1.00390625, 1.01171875];
    rp(&mut values, Precision::F32);
    assert_eq!(values, [1.00390625, 1.01171875]);
    rp(&mut values, Precision::Bf16Emu);
    assert_eq!(values, [1.0, 1.015625]);
}

#[test]
fn mock_engine_is_deterministic_and_enforces_context() -> Result<()> {
    let mut engine = MockEngine::new(16, 4);
    let prefill = engine.prefill(&[1, 2])?;
    let decoded = engine.decode(3)?;
    assert_eq!(prefill.len(), engine.vocab());
    assert_eq!(decoded.len(), engine.vocab());
    assert_eq!(engine.max_context(), 4);
    assert_eq!(engine.history(), &[1, 2, 3]);
    engine.reset();
    assert_eq!(engine.prefill(&[1, 2])?, prefill);
    assert_eq!(engine.decode(3)?, decoded);
    assert!(engine.prefill(&[0; 5]).is_err());
    assert!(engine.decode(16).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the real model pack; release benchmark"]
fn qlinear_bench_lm_head() -> Result<()> {
    let pack_path = std::env::var_os("PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").expect("HOME must be set when PACK is absent");
            PathBuf::from(home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed")
        });
    let pack = Pack::open(&pack_path)
        .with_context(|| format!("open real pack {}", pack_path.display()))?;
    let linear = QLinear::new(&pack, "language_model.lm_head", 64)?;
    assert_eq!(linear.bits(), 8);
    assert_eq!(linear.group_size(), 64);
    assert_eq!(linear.in_features(), 2048);
    let x = (0..linear.in_features())
        .map(|index| (index % 17) as f32 * 0.0625 - 0.5)
        .collect::<Vec<_>>();

    let warmup = linear.forward(&x, 1);
    std::hint::black_box(&warmup);
    const ITERATIONS: usize = 3;
    let started = Instant::now();
    let mut checksum = 0.0f64;
    for _ in 0..ITERATIONS {
        let output = linear.forward(&x, 1);
        assert_eq!(output.len(), linear.out_features());
        checksum += output
            .iter()
            .step_by(4096)
            .map(|&value| value as f64)
            .sum::<f64>();
        std::hint::black_box(&output);
    }
    let seconds = started.elapsed().as_secs_f64();
    std::hint::black_box(checksum);
    let total_bytes = linear.storage_bytes() * ITERATIONS;
    let gbps = total_bytes as f64 / seconds / 1e9;
    assert!(seconds > 0.0 && gbps.is_finite());
    println!(
        "{{\"test\":\"qlinear_bench_lm_head\",\"rows\":1,\"iterations\":{ITERATIONS},\"bytes_per_run\":{},\"seconds\":{seconds:.6},\"gbps\":{gbps:.6}}}",
        linear.storage_bytes()
    );
    Ok(())
}
