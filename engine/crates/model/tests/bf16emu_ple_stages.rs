//! Diagnóstico S5a (Bf16Emu): PLE (camada 1) contra o MLX (probe
//! `ple_probe.py`). Requer `S5A_PLE_STAGES=<dir>`.

use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::read_npy_f32;
use loader::Pack;
use model::ple::PleWeights;

fn report(label: &str, reference: &[f32], candidate: &[f32]) {
    assert_eq!(reference.len(), candidate.len(), "{label}: length");
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    println!(
        "  {label:<20} exact {exact:>8}/{:<8} ({:.5})",
        reference.len(),
        exact as f64 / reference.len() as f64
    );
}

#[test]
#[ignore = "requires S5A_PLE_STAGES reference captures and the real model pack"]
fn ple_against_mlx() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_PLE_STAGES").map(PathBuf::from) else {
        eprintln!("skip: S5A_PLE_STAGES not set");
        return Ok(());
    };
    let home = std::env::var("HOME")?;
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    let weights = PleWeights::load(&pack, 1)?;
    for tag in ["P1", "P2", "P3"] {
        if !dir.join(format!("{tag}_hidden.npy")).exists() {
            continue;
        }
        let load = |name: &str| -> Result<Vec<f32>> {
            Ok(read_npy_f32(dir.join(format!("{tag}_{name}.npy")))?.0)
        };
        let hidden = load("hidden")?;
        let rows = hidden.len() / 8192;
        println!("== {tag} rows={rows}");
        let conv_state = vec![0.0f32; 9 * 8192];
        let (out, _) =
            weights.forward_embedding_bf16emu(&hidden, &load("emb")?, rows, &conv_state)?;
        report("ple out", &load("out")?, &out);
    }
    Ok(())
}
