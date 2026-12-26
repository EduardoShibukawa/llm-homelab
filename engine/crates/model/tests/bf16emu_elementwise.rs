//! Bf16Emu: funções elementares contra tabelas exaustivas do MLX 0.32.2
//! (todas as entradas BF16 finitas). Requer `S5A_ELEM=<dir>` com as tabelas
//! geradas pelo probe; sem ele o teste é pulado.

use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::read_npy_f32;
use model::mlx_emu::emu;

fn check(label: &str, x: &[f32], reference: &[f32], f: impl Fn(f32) -> f32) -> usize {
    let mut mismatches = Vec::new();
    for (&input, &expected) in x.iter().zip(reference) {
        let got = f(input);
        let same = got.to_bits() == expected.to_bits()
            || (got == 0.0 && expected == 0.0)
            || (got.is_nan() && expected.is_nan());
        // Metal flushes subnormal operands/results to zero (FTZ); values
        // below 1e-30 only arise from that underflow and are ignored.
        let subnormal = got.abs() < 1e-30 && expected.abs() < 1e-30;
        if !same && !subnormal {
            mismatches.push((input, expected, got));
        }
    }
    println!(
        "{label}: {} mismatches of {}; first {:?}",
        mismatches.len(),
        x.len(),
        &mismatches[..mismatches.len().min(6)]
    );
    mismatches.len()
}

#[test]
#[ignore = "requires S5A_ELEM reference tables"]
fn elementwise_tables() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_ELEM").map(PathBuf::from) else {
        eprintln!("skip: S5A_ELEM not set");
        return Ok(());
    };
    let load = |name: &str| -> Result<Vec<f32>> { Ok(read_npy_f32(dir.join(name))?.0) };
    let x = load("x.npy")?;
    let mut bad = 0;
    bad += check(
        "sigmoid (eager)",
        &x,
        &load("sigmoid.npy")?,
        emu::sigmoid_bf16,
    );
    bad += check(
        "silu (nn.silu, compiled)",
        &x,
        &load("silu_compiled.npy")?,
        emu::silu_bf16,
    );
    bad += check(
        "x*sigmoid(x) (eager)",
        &x,
        &load("silu_eager.npy")?,
        emu::silu_bf16_eager,
    );
    bad += check("swiglu(g, 1)", &x, &load("swiglu_u1.npy")?, |g| {
        emu::swiglu_bf16(g, 1.0)
    });
    bad += check("swiglu(g, 3)", &x, &load("swiglu_u3.npy")?, |g| {
        emu::swiglu_bf16(g, 3.0)
    });
    assert_eq!(bad, 0, "elementwise emulation mismatches");
    Ok(())
}
