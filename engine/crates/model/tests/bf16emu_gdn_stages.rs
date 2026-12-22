//! Diagnóstico S5a (Bf16Emu): estágios do GatedDeltaNet contra o MLX
//! (probe `gdn_probe.py`). Requer `S5A_GDN_STAGES=<dir>`. Cada estágio usa a
//! entrada MLX daquele estágio.

use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::gdn::emu_stages as st;
use model::mlx_emu::qk;

fn report(label: &str, reference: &[f32], candidate: &[f32]) {
    assert_eq!(reference.len(), candidate.len(), "{label}: length");
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    let worst = reference
        .iter()
        .zip(candidate)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  {label:<30} exact {exact:>8}/{:<8} ({:.5}) max_abs {worst:.3e}",
        reference.len(),
        exact as f64 / reference.len() as f64
    );
}

fn bf16_tensor(pack: &Pack, name: &str) -> Result<Vec<f32>> {
    let (file, _) = pack.tensor(name).unwrap();
    Ok(file
        .view_bytes(name)?
        .chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect())
}

#[test]
#[ignore = "requires S5A_GDN_STAGES reference captures and the real model pack"]
fn gdn_stages_against_mlx() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_GDN_STAGES").map(PathBuf::from) else {
        eprintln!("skip: S5A_GDN_STAGES not set");
        return Ok(());
    };
    let home = std::env::var("HOME")?;
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    for tag in ["P1", "P2", "P3"] {
        for layer in [0usize, 12] {
            if !dir.join(format!("{tag}_L{layer:02}_x.npy")).exists() {
                continue;
            }
            let load = |name: &str| -> Result<Vec<f32>> {
                Ok(read_npy_f32(dir.join(format!("{tag}_L{layer:02}_{name}.npy")))?.0)
            };
            let prefix = format!("language_model.model.layers.{layer}.linear_attn");
            let x = load("x")?;
            let rows = x.len() / 2048;
            println!("== {tag} layer {layer} rows={rows}");
            for (name, proj) in [
                ("qkv", "in_proj_qkv"),
                ("z", "in_proj_z"),
                ("b", "in_proj_b"),
                ("a", "in_proj_a"),
            ] {
                let mat = qk::QMat::from_pack(&pack, &format!("{prefix}.{proj}"))?;
                report(
                    &format!("proj {name}"),
                    &load(name)?,
                    &qk::forward(&mat, &x, rows),
                );
            }
            let conv_w = bf16_tensor(&pack, &format!("{prefix}.conv1d.weight"))?;
            let mut state = vec![0.0f32; 3 * 8192];
            let conv = st::conv1d(&load("qkv")?, rows, &conv_w, &mut state);
            report("conv1d", &load("conv")?, &conv);
            let silu: Vec<f32> = load("conv")?
                .iter()
                .map(|&v| model::mlx_emu::emu::silu_bf16(v))
                .collect();
            report("conv silu", &load("conv_silu")?, &silu);
            let (q_l2, q, k, v) = st::split_l2norm(&load("conv_silu")?, rows);
            report("q l2norm", &load("q_l2")?, &q_l2);
            report("q (scaled)", &load("q")?, &q);
            report("k l2norm", &load("k")?, &k);
            report("v", &load("v")?, &v);
            let a_log = load("A_log")?;
            let dt_bias = load("dt_bias")?;
            let a = load("a")?;
            let b = load("b")?;
            let (g, beta, a_plus, softplus) = st::gates(&a, &b, &a_log, &dt_bias);
            report("a + dt_bias", &load("a_plus_dt")?, &a_plus);
            report("softplus", &load("softplus")?, &softplus);
            report("g (compute_g)", &load("g")?, &g);
            report("beta", &load("beta")?, &beta);
            let mut rec = vec![0.0f32; 32 * 128 * 128];
            let y = st::recurrence(
                &load("q")?,
                &load("k")?,
                &load("v")?,
                &load("g")?,
                &load("beta")?,
                &mut rec,
            );
            report("recurrence y", &load("y")?, &y);
            report("recurrence state", &load("state")?, &rec);
            let norm_w = bf16_tensor(&pack, &format!("{prefix}.norm.weight"))?;
            let normed = st::rms_norm_heads(&load("y")?, &norm_w);
            report("rms_norm", &load("normed")?, &normed);
            let gated = st::sigmoid_gate(&load("normed")?, &load("z")?);
            report("sigmoid gate", &load("gated")?, &gated);
            let out = qk::QMat::from_pack(&pack, &format!("{prefix}.out_proj"))?;
            report(
                "out_proj",
                &load("out")?,
                &qk::forward(&out, &load("gated")?, rows),
            );
        }
    }
    Ok(())
}
