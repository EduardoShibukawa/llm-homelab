//! Diagnóstico S5a (Bf16Emu): estágios do hyper-connection read contra o MLX
//! (probe `hc_probe.py`). Requer `S5A_HC_STAGES=<dir>`.

use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::mlx_emu::dense::{DenseMat, dense_kernel, matmul};
use model::mlx_emu::emu;
use model::precision::round_bf16;

fn report(label: &str, reference: &[f32], candidate: &[f32]) {
    assert_eq!(reference.len(), candidate.len(), "{label}: length");
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    println!(
        "  {label:<26} exact {exact:>8}/{:<8} ({:.5})",
        reference.len(),
        exact as f64 / reference.len() as f64
    );
}

#[test]
#[ignore = "requires S5A_HC_STAGES reference captures and the real model pack"]
fn hc_stages_against_mlx() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_HC_STAGES").map(PathBuf::from) else {
        eprintln!("skip: S5A_HC_STAGES not set");
        return Ok(());
    };
    let home = std::env::var("HOME")?;
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    for tag in ["P1", "P2", "P3"] {
        for layer in [0usize, 3] {
            for role in ["attn", "mlp"] {
                let load = |name: &str| -> Result<Vec<f32>> {
                    Ok(read_npy_f32(dir.join(format!("{tag}_L{layer:02}_{role}_{name}.npy")))?.0)
                };
                if !dir.join(format!("{tag}_L{layer:02}_{role}_x.npy")).exists() {
                    continue;
                }
                let base = format!("language_model.model.layers.{layer}.{role}_hyper_connection");
                let x = load("x")?;
                let rows = x.len() / 8192;
                println!("== {tag} layer {layer} {role} rows={rows}");
                let (norm_w, _) = {
                    let (file, meta) = pack.tensor(&format!("{base}.hc_norm.weight")).unwrap();
                    let bytes = file.view_bytes(&format!("{base}.hc_norm.weight"))?;
                    let v: Vec<f32> = bytes
                        .chunks_exact(2)
                        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect();
                    (v, meta.shape.clone())
                };
                let mut normed = Vec::new();
                for row in x.chunks_exact(8192) {
                    normed.extend(emu::grouped_rms_norm(row, &norm_w, 2048, 1e-6));
                }
                report("normed", &load("normed")?, &normed);
                let normed = load("normed")?;
                let down = DenseMat::from_pack(&pack, &format!("{base}.input_mix_weight_down"))?;
                let up = DenseMat::from_pack(&pack, &format!("{base}.input_mix_weight_up"))?;
                let inj = DenseMat::from_pack(&pack, &format!("{base}.block_inject_weight"))?;
                println!(
                    "  kernels: down {:?} up {:?} inject {:?}",
                    dense_kernel(rows, 256, 8192),
                    dense_kernel(rows, 8192, 256),
                    dense_kernel(rows, 4, 8192)
                );
                report("down matmul", &load("down")?, &matmul(&down, &normed, rows));
                let div: Vec<f32> = load("down")?.iter().map(|v| round_bf16(v / 4.0)).collect();
                report("div 4", &load("div")?, &div);
                let silu: Vec<f32> = load("div")?.iter().map(|&v| emu::silu_bf16(v)).collect();
                report("silu", &load("silu")?, &silu);
                report(
                    "up matmul",
                    &load("up")?,
                    &matmul(&up, &load("silu")?, rows),
                );
                let sig: Vec<f32> = load("up")?.iter().map(|&v| emu::sigmoid_bf16(v)).collect();
                report("sigmoid", &load("sig")?, &sig);
                let s = load("sig")?;
                let prod: Vec<f32> = s
                    .iter()
                    .zip(&normed)
                    .map(|(a, b)| round_bf16(a * b))
                    .collect();
                report("prod", &load("prod")?, &prod);
                let p = load("prod")?;
                let mut mean = Vec::new();
                for row in p.chunks_exact(8192) {
                    mean.extend(emu::mean_streams(row, 4, 2048));
                }
                report("mean", &load("mean")?, &mean);
                report(
                    "inject logits",
                    &load("logits")?,
                    &matmul(&inj, &normed, rows),
                );
                let l4: Vec<f32> = load("logits")?
                    .iter()
                    .map(|v| round_bf16(v / 4.0))
                    .collect();
                report("logits/4", &load("lg4")?, &l4);
                let ls: Vec<f32> = load("lg4")?.iter().map(|&v| emu::sigmoid_bf16(v)).collect();
                report("sigmoid(l/4)", &load("lsig")?, &ls);
                let i2: Vec<f32> = load("lsig")?.iter().map(|v| round_bf16(2.0 * v)).collect();
                report("inject", &load("inject")?, &i2);
            }
        }
    }
    Ok(())
}
