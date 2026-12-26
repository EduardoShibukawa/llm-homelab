//! Diagnóstico S5a (Bf16Emu): compara cada estágio do bloco MoE emulado com
//! os intermediários reais do MLX 0.32.2 (probe `moe_probe.py`, sob lockf).
//! Cada estágio recebe a ENTRADA do MLX daquele estágio, então a contagem de
//! elementos bit-exatos isola o kernel.
//!
//! Requer `S5A_MOE_STAGES=<dir>` com os `.npy` do probe; sem ele o teste é
//! pulado (é `#[ignore]` de qualquer forma).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use harness_io::npy::{read_npy_f32, read_npy_i64};
use loader::Pack;
use model::mlx_emu::{emu, qk};
use model::precision::round_bf16;

const HIDDEN: usize = 2048;
const INTER: usize = 512;
const E: usize = 256;
const K: usize = 8;

fn report(label: &str, reference: &[f32], candidate: &[f32]) -> f64 {
    assert_eq!(reference.len(), candidate.len(), "{label}: length");
    let exact = reference
        .iter()
        .zip(candidate)
        .filter(|(a, b)| a.to_bits() == b.to_bits() || (**a == 0.0 && **b == 0.0))
        .count();
    let fraction = exact as f64 / reference.len() as f64;
    println!(
        "  {label:<34} exact {exact:>8}/{:<8} ({:.5})",
        reference.len(),
        fraction
    );
    fraction
}

#[test]
#[ignore = "requires S5A_MOE_STAGES reference captures and the real model pack"]
fn moe_stages_against_mlx() -> Result<()> {
    let Some(dir) = std::env::var_os("S5A_MOE_STAGES").map(PathBuf::from) else {
        eprintln!("skip: S5A_MOE_STAGES not set");
        return Ok(());
    };
    let home = std::env::var("HOME")?;
    let pack = Pack::open(format!(
        "{home}/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"
    ))?;
    let load = |tag: &str, layer: usize, name: &str| -> Result<Vec<f32>> {
        Ok(read_npy_f32(dir.join(format!("{tag}_L{layer:02}_{name}.npy")))?.0)
    };
    for tag in ["P1", "P2", "P3"] {
        for layer in [0usize, 3, 12, 23] {
            if !dir.join(format!("{tag}_L{layer:02}_x.npy")).exists() {
                continue;
            }
            println!("== {tag} layer {layer}");
            let prefix = format!("language_model.model.layers.{layer}.mlp");
            let x = load(tag, layer, "x")?;
            let rows = x.len() / HIDDEN;
            // Router.
            let router = qk::QMat::from_pack(&pack, &format!("{prefix}.gate"))?;
            let logits = qk::forward(&router, &x, rows);
            report(
                "router_logits",
                &load(tag, layer, "router_logits")?,
                &logits,
            );
            let ref_logits = load(tag, layer, "router_logits")?;
            let mut probs = Vec::new();
            for row in ref_logits.chunks_exact(E) {
                probs.extend(emu::softmax_precise_row(row));
            }
            report(
                "probs (softmax precise)",
                &load(tag, layer, "probs")?,
                &probs,
            );
            // Scores from the reference raw scores.
            let raw = load(tag, layer, "scores_raw")?;
            let mut sums = Vec::new();
            let mut scores = Vec::new();
            for chunk in raw.chunks_exact(K) {
                let sum = emu::sum_bf16_last_axis(chunk);
                sums.push(sum);
                for &value in chunk {
                    scores.push(round_bf16(value / sum));
                }
            }
            report("scores_sum", &load(tag, layer, "scores_sum")?, &sums);
            report("scores", &load(tag, layer, "scores")?, &scores);
            // Experts.
            let (inds, _) = read_npy_i64(dir.join(format!("{tag}_L{layer:02}_inds.npy")))?;
            let total_pairs = rows * K;
            let mut by_expert: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (pair, &expert) in inds.iter().enumerate() {
                by_expert.entry(expert as usize).or_default().push(pair);
            }
            let ref_up = load(tag, layer, "e_up")?;
            let ref_gate = load(tag, layer, "e_gate")?;
            let ref_act = load(tag, layer, "e_act")?;
            let ref_down = load(tag, layer, "e_down")?;
            let mut up = vec![0.0f32; total_pairs * INTER];
            let mut gate = vec![0.0f32; total_pairs * INTER];
            let mut down = vec![0.0f32; total_pairs * HIDDEN];
            for (&expert, pairs) in &by_expert {
                let n = pairs.len();
                let mut batch = vec![0.0f32; n * HIDDEN];
                let mut act = vec![0.0f32; n * INTER];
                for (local, &pair) in pairs.iter().enumerate() {
                    let token = pair / K;
                    batch[local * HIDDEN..(local + 1) * HIDDEN]
                        .copy_from_slice(&x[token * HIDDEN..(token + 1) * HIDDEN]);
                    act[local * INTER..(local + 1) * INTER]
                        .copy_from_slice(&ref_act[pair * INTER..(pair + 1) * INTER]);
                }
                let mats = [
                    qk::QMat::expert_from_pack(
                        &pack,
                        &format!("{prefix}.switch_mlp.up_proj"),
                        expert,
                    )?,
                    qk::QMat::expert_from_pack(
                        &pack,
                        &format!("{prefix}.switch_mlp.gate_proj"),
                        expert,
                    )?,
                    qk::QMat::expert_from_pack(
                        &pack,
                        &format!("{prefix}.switch_mlp.down_proj"),
                        expert,
                    )?,
                ];
                let u = qk::gather(&mats[0], &batch, n, total_pairs, E);
                let g = qk::gather(&mats[1], &batch, n, total_pairs, E);
                let d = qk::gather(&mats[2], &act, n, total_pairs, E);
                for (local, &pair) in pairs.iter().enumerate() {
                    up[pair * INTER..(pair + 1) * INTER]
                        .copy_from_slice(&u[local * INTER..(local + 1) * INTER]);
                    gate[pair * INTER..(pair + 1) * INTER]
                        .copy_from_slice(&g[local * INTER..(local + 1) * INTER]);
                    down[pair * HIDDEN..(pair + 1) * HIDDEN]
                        .copy_from_slice(&d[local * HIDDEN..(local + 1) * HIDDEN]);
                }
            }
            report("expert up", &ref_up, &up);
            report("expert gate", &ref_gate, &gate);
            report("expert down (act ref)", &ref_down, &down);
            let act: Vec<f32> = ref_gate
                .iter()
                .zip(&ref_up)
                .map(|(&g, &u)| emu::swiglu_bf16(g, u))
                .collect();
            report("expert swiglu", &ref_act, &act);
            // Weighted product and combine.
            let ref_scores = load(tag, layer, "scores")?;
            let mut wprod = vec![0.0f32; total_pairs * HIDDEN];
            for pair in 0..total_pairs {
                for h in 0..HIDDEN {
                    wprod[pair * HIDDEN + h] =
                        round_bf16(ref_down[pair * HIDDEN + h] * ref_scores[pair]);
                }
            }
            report("w * y", &load(tag, layer, "wprod")?, &wprod);
            let ref_wprod = load(tag, layer, "wprod")?;
            let ycomb = emu::sum_axis_m2_bf16(&ref_wprod, rows, K, HIDDEN);
            report("sum over k", &load(tag, layer, "ycomb")?, &ycomb);
            // Shared expert.
            let s_gate_m =
                qk::QMat::from_pack(&pack, &format!("{prefix}.shared_expert.gate_proj"))?;
            let s_up_m = qk::QMat::from_pack(&pack, &format!("{prefix}.shared_expert.up_proj"))?;
            let s_down_m =
                qk::QMat::from_pack(&pack, &format!("{prefix}.shared_expert.down_proj"))?;
            let sg_m = qk::QMat::from_pack(&pack, &format!("{prefix}.shared_expert_gate"))?;
            report(
                "shared gate_proj",
                &load(tag, layer, "s_gate")?,
                &qk::forward(&s_gate_m, &x, rows),
            );
            report(
                "shared up_proj",
                &load(tag, layer, "s_up")?,
                &qk::forward(&s_up_m, &x, rows),
            );
            let ref_sg = load(tag, layer, "s_gate")?;
            let ref_su = load(tag, layer, "s_up")?;
            let s_act: Vec<f32> = ref_sg
                .iter()
                .zip(&ref_su)
                .map(|(&g, &u)| emu::swiglu_bf16(g, u))
                .collect();
            report("shared swiglu", &load(tag, layer, "s_act")?, &s_act);
            report(
                "shared down_proj (act ref)",
                &load(tag, layer, "s_down")?,
                &qk::forward(&s_down_m, &load(tag, layer, "s_act")?, rows),
            );
            report(
                "shared_expert_gate logit",
                &load(tag, layer, "sg_logit")?,
                &qk::forward(&sg_m, &x, rows),
            );
            let sig: Vec<f32> = load(tag, layer, "sg_logit")?
                .iter()
                .map(|&v| emu::sigmoid_bf16(v))
                .collect();
            report("sigmoid(shared gate)", &load(tag, layer, "sg_sig")?, &sig);
            let ref_sig = load(tag, layer, "sg_sig")?;
            let ref_sd = load(tag, layer, "s_down")?;
            let shared_y: Vec<f32> = (0..rows * HIDDEN)
                .map(|i| round_bf16(ref_sig[i / HIDDEN] * ref_sd[i]))
                .collect();
            report("shared_y", &load(tag, layer, "shared_y")?, &shared_y);
            let ref_yc = load(tag, layer, "ycomb")?;
            let ref_sy = load(tag, layer, "shared_y")?;
            let out: Vec<f32> = ref_yc
                .iter()
                .zip(&ref_sy)
                .map(|(&a, &b)| round_bf16(a + b))
                .collect();
            report("y + shared", &load(tag, layer, "out")?, &out);
        }
    }
    Ok(())
}
