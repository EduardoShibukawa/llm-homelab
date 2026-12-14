//! IDXa — paridade do oráculo do indexer QSA contra a referência MLX.
//!
//! As capturas vêm de `engine/scripts/capture_idxa_indexer.py`, que roda as
//! próprias funções do `qwen4_exp.py` (pooling e seleção) com pesos
//! determinísticos. Dois casos: 513 blocos (o orçamento de 512 obriga a
//! descartar um) e 16 blocos (regime denso, ninguém é descartado).
//!
//! Rode com:
//! `cargo test --release -p model --test idxa_indexer_parity`

use std::path::PathBuf;

use anyhow::{Context, Result};
use harness_io::npy::{read_npy_f32, read_npy_i64};
use model::qsa_indexer::{IndexerConfig, prepare_blocks, prepare_queries, select_blocks};

fn capture_root() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LLMH_IDXA_CAPTURE") {
        return Ok(PathBuf::from(path));
    }
    // `engine/crates/model` -> raiz do projeto.
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.pop();
    path.pop();
    Ok(path.join("docs/tasks/TASK-003-artifacts"))
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in got.iter().zip(want) {
        let d = (*a - *b) as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

fn max_abs(got: &[f32], want: &[f32]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (*a - *b).abs() as f64)
        .fold(0.0f64, f64::max)
}

/// Piso do pooling contra a referência.
///
/// O `nn.RMSNorm` do MLX calcula em bf16 quando a entrada é bf16: medido aqui,
/// ele difere 2,7e-3 (rel) de uma norma em f32 sobre a mesma entrada. O oráculo
/// usa f32 de propósito; exigir bit-exatidão obrigaria a copiar a perda de
/// precisão da referência. O piso de 1e-2 é o mesmo do gate de camada contra o
/// MLX, e o que o motor realmente consome (a lista de blocos) é comparado
/// exato.
const POOLING_FLOOR: f64 = 1e-2;

fn check_case(dir: &str) -> Result<()> {
    let root = capture_root()?.join(dir);
    let cfg = IndexerConfig::default();
    let (raw, raw_shape) = read_npy_f32(root.join("raw_keys.npy"))?;
    let (weight, _) = read_npy_f32(root.join("norm_weight.npy"))?;
    let (q, _) = read_npy_f32(root.join("q.npy"))?;
    let (pooled_ref, pooled_shape) = read_npy_f32(root.join("pooled.npy"))?;
    let (selected_ref, _) = read_npy_i64(root.join("selected_ids.npy"))?;
    let tokens = raw_shape[0];
    let n_blocks = pooled_shape[0];
    let pos_start = tokens - 1;

    let mut pooled = Vec::new();
    let n = prepare_blocks(&cfg, &raw, &weight, &mut pooled)?;
    assert_eq!(n, n_blocks, "{dir}: número de blocos");
    let l2 = rel_l2(&pooled, &pooled_ref);
    let worst = max_abs(&pooled, &pooled_ref);
    println!("{dir}: pooled rel_l2={l2:.3e} max_abs={worst:.3e}");
    let mut worst_idx: Vec<usize> = (0..pooled.len()).collect();
    worst_idx.sort_by(|a, b| {
        let da = (pooled[*a] - pooled_ref[*a]).abs();
        let db = (pooled[*b] - pooled_ref[*b]).abs();
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });
    for i in worst_idx.iter().take(5) {
        println!(
            "  bloco {} dim {}: ora {:.6} ref {:.6}",
            i / cfg.head_dim,
            i % cfg.head_dim,
            pooled[*i],
            pooled_ref[*i]
        );
    }

    let selection = select_blocks(&cfg, &q, &pooled_ref, n_blocks, pos_start, 1)?;
    let got: Vec<u32> = selection.row_selected(0);
    let want: Vec<u32> = selected_ref.iter().map(|v| *v as u32).collect();
    let missing: Vec<u32> = want
        .iter()
        .copied()
        .filter(|id| !got.contains(id))
        .collect();
    let extra: Vec<u32> = got
        .iter()
        .copied()
        .filter(|id| !want.contains(id))
        .collect();
    println!(
        "{dir}: seleção {} blocos, top_k {} (referência {}), faltando {missing:?}, sobrando {extra:?}",
        got.len(),
        selection.top_k,
        want.len()
    );

    assert!(n_blocks > 0, "{dir}: captura vazia");
    assert!(
        l2 < POOLING_FLOOR,
        "{dir}: pooling divergiu (rel_l2 {l2:.3e}, max_abs {worst:.3e}, piso {POOLING_FLOOR:.0e})"
    );
    // E o fim do caminho: selecionar com o NOSSO pooled tem de dar a mesma lista.
    let ours = select_blocks(&cfg, &q, &pooled, n_blocks, pos_start, 1)?;
    assert_eq!(
        ours.row_selected(0),
        selection.row_selected(0),
        "{dir}: a seleção mudou quando usou o pooled do oráculo"
    );
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{dir}: seleção diferente da referência; faltando {missing:?}, sobrando {extra:?}"
    );
    Ok(())
}

/// Preparação das consultas: RMSNorm por cabeça e RoPE parcial na posição.
fn check_query_preparation(dir: &str) -> Result<()> {
    let root = capture_root()?.join(dir);
    let cfg = IndexerConfig::default();
    let (raw, _) = read_npy_f32(root.join("q_raw.npy"))?;
    let (weight, _) = read_npy_f32(root.join("q_norm_weight.npy"))?;
    let (want, _) = read_npy_f32(root.join("q_prepared.npy"))?;
    // A captura usa uma consulta na última posição do prompt.
    let (keys, keys_shape) = read_npy_f32(root.join("raw_keys.npy"))?;
    let pos_start = keys_shape[0] - 1;
    assert!(!keys.is_empty());
    let mut got = Vec::new();
    prepare_queries(&cfg, &raw, &weight, pos_start, 1, &mut got)?;
    let l2 = rel_l2(&got, &want);
    let worst = max_abs(&got, &want);
    println!("{dir}: q preparada rel_l2={l2:.3e} max_abs={worst:.3e}");
    assert!(
        l2 < POOLING_FLOOR,
        "{dir}: preparação da consulta divergiu (rel_l2 {l2:.3e}, max_abs {worst:.3e})"
    );
    Ok(())
}

#[test]
fn query_preparation_matches_the_mlx_reference() -> Result<()> {
    check_query_preparation("capture_idxa").context("caso acima do orçamento (513 blocos)")?;
    check_query_preparation("capture_idxa_dense").context("caso denso (16 blocos)")?;
    Ok(())
}

#[test]
fn indexer_matches_the_mlx_reference() -> Result<()> {
    check_case("capture_idxa").context("caso acima do orçamento (513 blocos)")?;
    check_case("capture_idxa_dense").context("caso denso (16 blocos)")?;
    Ok(())
}
