//! Diagnóstico S5a (Bf16Emu): atenção QSA (fallback não fundido) contra o
//! MLX (probe `qsa_probe.py`). Requer `S5A_QSA_STAGES=<dir>`.

use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::mlx_emu::{attn, emu, qk};
use model::precision::round_bf16;

fn report(label: &str, reference: &[f32], candidate: &[f32]) {
    assert_eq!(reference.len(), candidate.len(), "{label}: length");
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    println!(
        "  {label:<20} exact {exact:>9}/{:<9} ({:.5})",
        reference.len(),
        exact as f64 / reference.len() as f64
    );
}

#[test]
#[ignore = "requires S5A_QSA_STAGES reference captures and the real model pack"]
fn qsa_attention_against_mlx() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_QSA_STAGES").map(PathBuf::from) else {
        eprintln!("skip: S5A_QSA_STAGES not set");
        return Ok(());
    };
    for tag in ["P2", "P3"] {
        let load = |name: &str| -> Result<Vec<f32>> {
            Ok(read_npy_f32(dir.join(format!("{tag}_L03_{name}.npy")))?.0)
        };
        let qr = load("qr")?; // [16,S,256]
        let kr = load("kr")?; // [2,S,256]
        let vr = load("vr")?;
        let s = qr.len() / (16 * 256);
        println!("== {tag} S={s}");
        let scores_ref = load("scores")?; // [2,8,S,S]
        let masked_ref = load("masked")?;
        let probs_ref = load("probs")?;
        let pv_ref = load("pv")?; // [2,8,S,256]
        let scale = round_bf16(1.0 / 16.0);
        let mut scores = vec![0.0f32; scores_ref.len()];
        for head in 0..16 {
            let kv = head / 8;
            for i in 0..s {
                let q = &qr[(head * s + i) * 256..(head * s + i + 1) * 256];
                let qs: Vec<f32> = q.iter().map(|&v| round_bf16(scale * v)).collect();
                for t in 0..s {
                    let k = &kr[(kv * s + t) * 256..(kv * s + t + 1) * 256];
                    scores[(head * s + i) * s + t] =
                        round_bf16(attn::steel_dot_strided(256, |d| qs[d], |d| k[d]));
                }
            }
        }
        report("scores", &scores_ref, &scores);
        let mut probs = Vec::with_capacity(probs_ref.len());
        for row in masked_ref.chunks_exact(s) {
            probs.extend(emu::softmax_precise_row(row));
        }
        report("softmax", &probs_ref, &probs);
        let mut pv = vec![0.0f32; pv_ref.len()];
        for head in 0..16 {
            let kv = head / 8;
            for i in 0..s {
                let p = &probs_ref[(head * s + i) * s..(head * s + i + 1) * s];
                for d in 0..256 {
                    pv[(head * s + i) * 256 + d] = round_bf16(attn::steel_dot_strided(
                        s,
                        |t| p[t],
                        |t| vr[(kv * s + t) * 256 + d],
                    ));
                }
            }
        }
        report("P @ V", &pv_ref, &pv);
        // Full row helper.
        let mut full = vec![0.0f32; pv_ref.len()];
        for head in 0..16 {
            let kv = head / 8;
            for i in 0..s {
                let q = &qr[(head * s + i) * 256..(head * s + i + 1) * 256];
                attn::unfused_row(
                    q,
                    1.0 / 16.0,
                    i,
                    s,
                    s,
                    |t, d| kr[(kv * s + t) * 256 + d],
                    |t, d| vr[(kv * s + t) * 256 + d],
                    &mut full[(head * s + i) * 256..(head * s + i + 1) * 256],
                );
            }
        }
        report("unfused_row (all)", &pv_ref, &full);
        // Projections, norms, RoPE, gate and o_proj.
        let home = std::env::var("HOME")?;
        let pack = Pack::open(format!(
            "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
        ))?;
        let base = "language_model.model.layers.3.self_attn";
        let x = load("x")?;
        for (name, proj) in [
            ("q_proj", "q_proj"),
            ("k_proj", "k_proj"),
            ("v_proj", "v_proj"),
        ] {
            let mat = qk::QMat::from_pack(&pack, &format!("{base}.{proj}"))?;
            report(name, &load(name)?, &qk::forward(&mat, &x, s));
        }
        let read_norm = |name: &str| -> Result<Vec<f32>> {
            let (file, _) = pack.tensor(name).unwrap();
            Ok(file
                .view_bytes(name)?
                .chunks_exact(2)
                .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        };
        let qn_w = read_norm(&format!("{base}.q_norm.weight"))?;
        let q_proj = load("q_proj")?;
        let mut q_norm = Vec::new();
        for row in 0..s {
            for head in 0..16 {
                let start = (row * 16 + head) * 512;
                q_norm.extend(emu::rms_norm_row(
                    &q_proj[start..start + 256],
                    Some(&qn_w),
                    256,
                    1e-6,
                ));
            }
        }
        report("q_norm", &load("q_norm")?, &q_norm);
        let q_norm_ref = load("q_norm")?;
        let mut roped = Vec::new();
        for row in 0..s {
            for head in 0..16 {
                let mut h =
                    q_norm_ref[(row * 16 + head) * 256..(row * 16 + head + 1) * 256].to_vec();
                model::qsa::apply_partial_rope(&mut h, row)?;
                for v in &mut h[..64] {
                    *v = round_bf16(*v);
                }
                roped.push(h);
            }
        }
        let mut roped_hm = vec![0.0f32; qr.len()];
        for row in 0..s {
            for head in 0..16 {
                roped_hm[(head * s + row) * 256..(head * s + row + 1) * 256]
                    .copy_from_slice(&roped[row * 16 + head]);
            }
        }
        report("rope q", &qr, &roped_hm);
        let gate = load("gate")?;
        let attn_out = load("attn_out")?;
        let gated: Vec<f32> = attn_out
            .iter()
            .zip(&gate)
            .map(|(&a, &g)| round_bf16(a * emu::sigmoid_bf16(g)))
            .collect();
        report("gated", &load("gated")?, &gated);
        let o = qk::QMat::from_pack(&pack, &format!("{base}.o_proj"))?;
        report(
            "o_proj",
            &load("o_proj")?,
            &qk::forward(&o, &load("gated")?, s),
        );
    }
    Ok(())
}
