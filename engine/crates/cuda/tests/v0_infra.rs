//! Gate da V0b em CUDA: os quatro kernels de `kernels/v0_infra.cu` contra a
//! referência CPU, com os mesmos dados sintéticos do teste Metal
//! `gpu/tests/v0_infra.rs::gemv_4bit_matches_cpu_on_synthetic_tensor`.
//!
//! Precisa de GPU NVIDIA (roda no Colab pelo `scripts/colab/validate_cuda.py`):
//!
//! ```bash
//! cargo test --release -p cuda --features cuda --test v0_infra -- --nocapture
//! ```
//!
//! Gates:
//! 1. `v0_scale_f32` T0 (y = 2x é exato em f32);
//! 2. `v0_gemv_naive` T1 contra a referência CPU;
//! 3. `v0_gemv_4bit` T1 contra a referência CPU, em dois shapes;
//! 4. determinismo: duas execuções do GEMV dão os mesmos bits.
#![cfg(feature = "cuda")]

use cuda::CudaBackend;
use cuda::parity::{Tier, bf16_bits, bf16_to_f32, compare};
use cuda::v0_infra::{Q4Weights, V0Kernels};

struct Synthetic {
    k: usize,
    n: usize,
    gs: usize,
    weight: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
    x: Vec<f32>,
}

/// Mesmos geradores (LCG) e mesmas sementes do teste Metal.
fn synthetic(n: usize, k: usize, gs: usize) -> Synthetic {
    let groups = k / gs;
    let mut weight = vec![0u32; n * k / 8];
    let mut state = 0x1234_5678u32;
    for word in weight.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *word = state;
    }
    let mut scales = vec![0u16; n * groups];
    let mut biases = vec![0u16; n * groups];
    let mut state = 0x9e37_79b9u32;
    for index in 0..n * groups {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let scale = 0.02f32 + (state >> 16) as f32 / 65536.0 / 50.0;
        let bias = -0.01f32 + (state & 0xFFFF) as f32 / 65536.0 / 100.0;
        scales[index] = bf16_bits(scale);
        biases[index] = bf16_bits(bias);
    }
    let mut x = vec![0f32; k];
    let mut state = 0xdead_beefu32;
    for value in x.iter_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *value = (state as i32 as f32) / 2147483648.0 / 16.0;
    }
    Synthetic {
        k,
        n,
        gs,
        weight,
        scales,
        biases,
        x,
    }
}

/// Referência CPU do teste Metal: w = q*s + b, 4 acumuladores f32.
fn reference(data: &Synthetic) -> Vec<f32> {
    let (k, n, gs) = (data.k, data.n, data.gs);
    let groups = k / gs;
    let mut out = vec![0f32; n];
    for (row, slot) in out.iter_mut().enumerate() {
        let mut accumulators = [0f32; 4];
        for column in 0..k {
            let word = data.weight[row * (k / 8) + column / 8];
            let nibble = (word >> (4 * (column % 8))) & 0xF;
            let scale = bf16_to_f32(data.scales[row * groups + column / gs]);
            let bias = bf16_to_f32(data.biases[row * groups + column / gs]);
            let dequantized = nibble as f32 * scale + bias;
            accumulators[column % 4] += dequantized * data.x[column];
        }
        *slot = (accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]);
    }
    out
}

/// BF16 empacotado dois por U32 (baixo = índice par), como no pack.
fn pack_bf16(values: &[u16]) -> Vec<u32> {
    values
        .chunks(2)
        .map(|pair| pair[0] as u32 | (pair.get(1).copied().unwrap_or(0) as u32) << 16)
        .collect()
}

fn upload(backend: &CudaBackend, data: &Synthetic) -> Q4Weights {
    let stream = backend.stream();
    Q4Weights {
        w: stream.clone_htod(&data.weight).expect("w"),
        scales: stream.clone_htod(&pack_bf16(&data.scales)).expect("scales"),
        biases: stream.clone_htod(&pack_bf16(&data.biases)).expect("biases"),
        k: data.k,
        n: data.n,
        group_size: data.gs,
    }
}

fn open() -> (CudaBackend, V0Kernels) {
    let backend = CudaBackend::open(0).unwrap_or_else(|error| panic!("{error:#}"));
    let info = backend.info();
    println!(
        "DEVICE {{\"name\":\"{}\",\"compute_capability\":\"{}.{}\",\"total_mem_bytes\":{}}}",
        info.name, info.compute_capability.0, info.compute_capability.1, info.total_mem_bytes
    );
    let kernels = V0Kernels::load(&backend).unwrap_or_else(|error| panic!("{error:#}"));
    (backend, kernels)
}

#[test]
fn noop_writes_one() {
    let (backend, kernels) = open();
    let mut out = backend.stream().alloc_zeros::<f32>(1).expect("alloc");
    kernels.noop(&backend, &mut out).expect("noop");
    let host = backend.stream().clone_dtoh(&out).expect("dtov");
    assert_eq!(host, vec![1.0]);
}

#[test]
fn scale_f32_is_exact_t0() {
    let (backend, kernels) = open();
    let data = synthetic(8, 4096, 64);
    let stream = backend.stream();
    let x = stream.clone_htod(&data.x).expect("x");
    let mut y = stream.alloc_zeros::<f32>(data.x.len()).expect("y");
    kernels.scale_f32(&backend, &x, &mut y).expect("scale");
    let got = stream.clone_dtoh(&y).expect("dtov");
    let want: Vec<f32> = data.x.iter().map(|v| v * 2.0).collect();
    let row = compare(Tier::T0, "cuda.V0b.scale_f32", "activation", &want, &got);
    println!("{}", row.report_line());
    assert!(row.pass, "{row:?}");
    assert!(
        want.iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn gemv_naive_matches_cpu_t1() {
    let (backend, kernels) = open();
    let data = synthetic(64, 512, 64);
    let want = reference(&data);
    let weights = upload(&backend, &data);
    let stream = backend.stream();
    let x = stream.clone_htod(&data.x).expect("x");
    let mut y = stream.alloc_zeros::<f32>(data.n).expect("y");
    kernels
        .gemv_naive(&backend, &x, &weights, &mut y)
        .expect("naive");
    let got = stream.clone_dtoh(&y).expect("dtov");
    let row = compare(
        Tier::T1,
        "cuda.V0b.gemv_naive",
        "synthetic q4/g64",
        &want,
        &got,
    );
    println!("{}", row.report_line());
    assert!(row.pass, "{row:?}");
}

#[test]
fn gemv_4bit_matches_cpu_t1_and_is_deterministic() {
    let (backend, kernels) = open();
    for (n, k) in [(64usize, 512usize), (1024, 4096)] {
        let data = synthetic(n, k, 64);
        let want = reference(&data);
        let weights = upload(&backend, &data);
        let stream = backend.stream();
        let x = stream.clone_htod(&data.x).expect("x");
        let mut first = stream.alloc_zeros::<f32>(n).expect("y1");
        let mut second = stream.alloc_zeros::<f32>(n).expect("y2");
        kernels
            .gemv_4bit(&backend, &x, &weights, &mut first)
            .expect("gemv 1");
        kernels
            .gemv_4bit(&backend, &x, &weights, &mut second)
            .expect("gemv 2");
        let got = stream.clone_dtoh(&first).expect("dtov 1");
        let again = stream.clone_dtoh(&second).expect("dtov 2");
        let tensor = format!("synthetic q4/g64 {n}x{k}");
        let row = compare(Tier::T1, "cuda.V0b.gemv_4bit", tensor, &want, &got);
        println!("{}", row.report_line());
        assert!(row.pass, "{row:?}");
        assert!(
            got.iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "duas execuções do gemv_4bit deram bits diferentes ({n}x{k})"
        );
    }
}
