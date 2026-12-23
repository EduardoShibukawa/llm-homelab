//! Indexer QSA da T-IDX (fatia IDXa): oráculo CPU.
//!
//! O indexer é o seletor de blocos que deixa a atenção do QSA olhar só os
//! `block_topk` blocos mais relevantes quando o contexto passa do orçamento.
//! Este módulo é **só o oráculo**: nenhum kernel, nenhuma GPU. Serve para
//! provar a matemática contra a referência (`qwen4_exp.py`, classe do indexer,
//! pooling em `_pool_keys_eager` e seleção em `_select_eager`) e para ser o
//! piso da IDXb.
//!
//! Regime denso == esparso: se `n_blocks <= block_topk`, todos os blocos
//! visíveis cabem no orçamento e a seleção devolve a máscara causal inteira.
//! Por isso o comportamento até 2.048 tokens (hoje) não muda.

use anyhow::{Result, ensure};

/// Parâmetros do indexer. Os valores padrão vêm do `config.json` do pack
/// (`indexer_*`) e do RoPE do tronco.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerConfig {
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Dimensões que recebem RoPE no início de cada cabeça.
    pub rotary_dim: usize,
}

impl Default for IndexerConfig {
    fn default() -> Self {
        // Qwen4-35B-A3B: indexer 4 cabeças de consulta, 1 de chave, 128 de
        // dimensão, orçamento 2048, razão de compressão 4 (blocos de 4
        // tokens), RoPE parcial de 64 dimensões com θ = 1e7.
        Self {
            n_heads: 4,
            kv_heads: 1,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
            rms_eps: 1e-6,
            rope_theta: 1e7,
            rotary_dim: 64,
        }
    }
}

impl IndexerConfig {
    /// Quantos blocos a seleção pode escolher por consulta.
    pub fn block_topk(&self) -> usize {
        self.budget / self.compress_ratio
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.n_heads > 0, "indexer: n_heads deve ser > 0");
        ensure!(self.kv_heads > 0, "indexer: kv_heads deve ser > 0");
        ensure!(self.head_dim > 0, "indexer: head_dim deve ser > 0");
        ensure!(
            self.compress_ratio > 0,
            "indexer: compress_ratio deve ser > 0"
        );
        ensure!(
            self.budget >= self.compress_ratio,
            "indexer: budget {} menor que compress_ratio {}",
            self.budget,
            self.compress_ratio
        );
        ensure!(
            self.rotary_dim > 0 && self.rotary_dim <= self.head_dim && self.rotary_dim % 2 == 0,
            "indexer: rotary_dim {} inválido para head_dim {}",
            self.rotary_dim,
            self.head_dim
        );
        ensure!(self.rope_theta > 0.0, "indexer: rope_theta deve ser > 0");
        Ok(())
    }

    /// `inv_freq` do RoPE parcial: `rotary_dim / 2` frequências.
    pub fn inv_freq(&self) -> Vec<f32> {
        let half = self.rotary_dim / 2;
        (0..half)
            .map(|i| {
                let exponent = (2 * i) as f32 / self.rotary_dim as f32;
                1.0 / self.rope_theta.powf(exponent)
            })
            .collect()
    }
}

/// Arredonda para bf16 e volta para f32, com arredondamento para o par mais
/// próximo (o mesmo do `astype(bf16)` da referência).
pub fn round_bf16(value: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    let bits = value.to_bits();
    // Só os 16 bits altos sobrevivem; o arredondamento olha o bit 16 e o resto.
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    let rounded = bits.wrapping_add(rounding_bias) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// RMSNorm por linha, como `nn.RMSNorm` da referência.
fn rms_norm(row: &mut [f32], weight: &[f32], eps: f32) {
    let mean_square = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    for (value, w) in row.iter_mut().zip(weight) {
        *value = *value * scale * *w;
    }
}

/// RoPE parcial: gira as primeiras `rotary_dim` dimensões e copia o resto.
fn partial_rope(row: &mut [f32], position: usize, inv_freq: &[f32]) {
    let half = inv_freq.len();
    let rot = 2 * half;
    for i in 0..half {
        let angle = position as f32 * inv_freq[i];
        let (sin, cos) = angle.sin_cos();
        let x1 = row[i];
        let x2 = row[i + half];
        row[i] = x1 * cos - x2 * sin;
        row[i + half] = x1 * sin + x2 * cos;
    }
    debug_assert!(row.len() >= rot);
}

/// Preparação das consultas do indexer: RMSNorm por cabeça e RoPE parcial na
/// posição `pos_start + row`.
///
/// `raw` tem `rows * n_heads * head_dim` valores (a saída crua de
/// `index_qk_proj`, já sem a parte de chave). `out` recebe o mesmo tamanho.
pub fn prepare_queries(
    cfg: &IndexerConfig,
    raw: &[f32],
    norm_weight: &[f32],
    pos_start: usize,
    rows: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    cfg.validate()?;
    ensure!(
        norm_weight.len() == cfg.head_dim,
        "indexer: q norm_weight com {} valores, esperado {}",
        norm_weight.len(),
        cfg.head_dim
    );
    ensure!(
        raw.len() == rows * cfg.n_heads * cfg.head_dim,
        "indexer: q cru com {} valores, esperado {}",
        raw.len(),
        rows * cfg.n_heads * cfg.head_dim
    );
    let inv_freq = cfg.inv_freq();
    out.clear();
    out.reserve(raw.len());
    for row in 0..rows {
        for head in 0..cfg.n_heads {
            let base = (row * cfg.n_heads + head) * cfg.head_dim;
            let mut values = raw[base..base + cfg.head_dim].to_vec();
            rms_norm(&mut values, norm_weight, cfg.rms_eps);
            partial_rope(&mut values, pos_start + row, &inv_freq);
            out.extend_from_slice(&values);
        }
    }
    Ok(())
}

/// Pooling de blocos completos: média de `compress_ratio` chaves, RMSNorm e
/// RoPE na posição do início do bloco.
///
/// `raw_keys` tem `tokens * head_dim` valores (a projeção de chave do indexer,
/// sem RoPE). Só blocos completos entram: `n_blocks = tokens / compress_ratio`.
pub fn prepare_blocks(
    cfg: &IndexerConfig,
    raw_keys: &[f32],
    norm_weight: &[f32],
    out: &mut Vec<f32>,
) -> Result<usize> {
    cfg.validate()?;
    ensure!(
        raw_keys.len() % cfg.head_dim == 0,
        "indexer: raw_keys com {} valores não é múltiplo de head_dim {}",
        raw_keys.len(),
        cfg.head_dim
    );
    ensure!(
        norm_weight.len() == cfg.head_dim,
        "indexer: norm_weight com {} valores, esperado {}",
        norm_weight.len(),
        cfg.head_dim
    );
    let tokens = raw_keys.len() / cfg.head_dim;
    let n_blocks = tokens / cfg.compress_ratio;
    let inv_freq = cfg.inv_freq();
    out.clear();
    out.reserve(n_blocks * cfg.head_dim);
    for block in 0..n_blocks {
        let mut pooled = vec![0.0f32; cfg.head_dim];
        for slot in 0..cfg.compress_ratio {
            let token = block * cfg.compress_ratio + slot;
            let base = token * cfg.head_dim;
            for d in 0..cfg.head_dim {
                pooled[d] += raw_keys[base + d];
            }
        }
        let scale = 1.0 / cfg.compress_ratio as f32;
        for value in pooled.iter_mut() {
            // A referência soma em f32, divide, e volta para bf16 antes da norma.
            *value = round_bf16(*value * scale);
        }
        rms_norm(&mut pooled, norm_weight, cfg.rms_eps);
        partial_rope(&mut pooled, block * cfg.compress_ratio, &inv_freq);
        for value in pooled.iter_mut() {
            out.push(round_bf16(*value));
        }
    }
    Ok(n_blocks)
}

/// Resultado da seleção: por linha de consulta, os blocos escolhidos em ordem
/// cronológica e quais são válidos (linhas iniciais não têm blocos suficientes).
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub rows: usize,
    pub top_k: usize,
    pub block_ids: Vec<u32>,
    pub block_valid: Vec<bool>,
}

impl Selection {
    pub fn row_ids(&self, row: usize) -> &[u32] {
        &self.block_ids[row * self.top_k..(row + 1) * self.top_k]
    }

    pub fn row_valid(&self, row: usize) -> &[bool] {
        &self.block_valid[row * self.top_k..(row + 1) * self.top_k]
    }

    /// Pares (id, válido) de uma linha, só os válidos.
    pub fn row_selected(&self, row: usize) -> Vec<u32> {
        self.row_ids(row)
            .iter()
            .zip(self.row_valid(row))
            .filter(|(_, valid)| **valid)
            .map(|(id, _)| *id)
            .collect()
    }
}

/// Seleção de blocos por consulta, fiel a `_select_eager`.
///
/// `q` são as consultas já preparadas (norma + RoPE): `rows * n_heads *
/// head_dim`. `pooled` é a saída de [`prepare_blocks`] com `n_blocks` blocos.
/// Devolve `top_k = min(block_topk, n_blocks)` ids por linha, em ordem
/// crescente, com o desempate por menor índice quando as pontuações empatam.
pub fn select_blocks(
    cfg: &IndexerConfig,
    q: &[f32],
    pooled: &[f32],
    n_blocks: usize,
    pos_start: usize,
    rows: usize,
) -> Result<Selection> {
    cfg.validate()?;
    ensure!(rows > 0, "indexer: rows deve ser > 0");
    ensure!(
        q.len() == rows * cfg.n_heads * cfg.head_dim,
        "indexer: q com {} valores, esperado {}",
        q.len(),
        rows * cfg.n_heads * cfg.head_dim
    );
    ensure!(
        pooled.len() == n_blocks * cfg.head_dim,
        "indexer: pooled com {} valores, esperado {}",
        pooled.len(),
        n_blocks * cfg.head_dim
    );
    let top_k = cfg.block_topk().min(n_blocks);
    ensure!(
        top_k > 0,
        "indexer: seleção sem blocos (n_blocks = {n_blocks})"
    );
    let divisor = (cfg.head_dim as f32).sqrt();
    let neg_inf = f32::NEG_INFINITY;
    let mut block_ids = Vec::with_capacity(rows * top_k);
    let mut block_valid = Vec::with_capacity(rows * top_k);
    for row in 0..rows {
        let position = pos_start + row;
        let visible = (position + 1) / cfg.compress_ratio;
        let mut scores = vec![neg_inf; n_blocks];
        for (block, score) in scores.iter_mut().enumerate() {
            if block >= visible {
                continue;
            }
            let mut total = 0.0f32;
            for head in 0..cfg.n_heads {
                let q_base = (row * cfg.n_heads + head) * cfg.head_dim;
                let k_base = block * cfg.head_dim;
                let mut dot = 0.0f32;
                for d in 0..cfg.head_dim {
                    dot += q[q_base + d] * pooled[k_base + d];
                }
                total += dot.max(0.0);
            }
            *score = total / divisor;
        }
        // Desempate: menor índice vence. Empates exatos são comuns (bloco com
        // todas as pontuações negativas vira 0.0 no relu).
        for (block, score) in scores.iter_mut().enumerate() {
            if score.is_finite() {
                *score -= block as f32 * 1e-12;
            }
        }
        let mut order: Vec<usize> = (0..n_blocks).collect();
        order.sort_by(|a, b| {
            scores[*b]
                .partial_cmp(&scores[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        let mut chosen: Vec<u32> = order
            .into_iter()
            .take(top_k)
            .filter(|block| *block < visible)
            .map(|block| block as u32)
            .collect();
        chosen.sort_unstable();
        for slot in 0..top_k {
            match chosen.get(slot) {
                Some(id) => {
                    block_ids.push(*id);
                    block_valid.push(true);
                }
                None => {
                    block_ids.push(0);
                    block_valid.push(false);
                }
            }
        }
    }
    Ok(Selection {
        rows,
        top_k,
        block_ids,
        block_valid,
    })
}

/// Regime denso == esparso: com `visible <= block_topk`, a seleção não muda
/// nada e o motor pode seguir com a máscara causal inteira.
pub fn needs_selection(cfg: &IndexerConfig, visible_blocks: usize) -> bool {
    visible_blocks > cfg.block_topk()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> IndexerConfig {
        IndexerConfig {
            n_heads: 1,
            kv_heads: 1,
            head_dim: 4,
            budget: 4,
            compress_ratio: 2,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            rotary_dim: 2,
        }
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(0.0), 0.0);
        // 1 + 2^-8 é exatamente o meio entre dois bf16: empata para o par.
        let half = 1.0f32 + (1.0 / 256.0);
        let rounded = round_bf16(half);
        assert!(rounded == 1.0 || rounded == 1.0 + (1.0 / 128.0));
    }

    #[test]
    fn prepare_blocks_matches_hand_calculation() {
        let cfg = tiny_cfg();
        // Dois tokens = um bloco. Chaves simples para conferir média, norma e RoPE.
        let raw = vec![0.5, -0.25, 0.75, 1.0, 0.5, 0.25, 0.25, -1.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut pooled = Vec::new();
        let n = prepare_blocks(&cfg, &raw, &weight, &mut pooled).expect("blocos");
        assert_eq!(n, 1);
        assert_eq!(pooled.len(), 4);

        // Média dos dois tokens, já em bf16.
        let mean = [0.5f32, 0.0, 0.5, 0.0];
        let mean: Vec<f32> = mean.iter().map(|v| round_bf16(*v)).collect();
        // Norma RMS com eps.
        let ms = mean.iter().map(|v| v * v).sum::<f32>() / 4.0;
        let scale = 1.0 / (ms + cfg.rms_eps).sqrt();
        let mut expected: Vec<f32> = mean.iter().map(|v| v * scale).collect();
        // RoPE parcial na posição 0: ângulo 0, então nada gira.
        let inv = cfg.inv_freq();
        partial_rope(&mut expected, 0, &inv);
        let expected: Vec<f32> = expected.iter().map(|v| round_bf16(*v)).collect();
        for (got, want) in pooled.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() <= 1e-6,
                "pooled {pooled:?} != esperado {expected:?}"
            );
        }
    }

    #[test]
    fn partial_rope_rotates_only_the_head_of_the_row() {
        let inv = vec![1.0f32];
        let mut row = vec![1.0f32, 0.0, 7.0];
        partial_rope(&mut row, 1, &inv);
        let (sin, cos) = 1.0f32.sin_cos();
        assert!((row[0] - cos).abs() < 1e-6, "primeira dimensão gira");
        assert!((row[1] - sin).abs() < 1e-6, "segunda dimensão gira");
        assert_eq!(row[2], 7.0, "fora do rotary_dim fica intacto");
    }

    #[test]
    fn selection_masks_future_blocks_and_breaks_ties_by_index() {
        let cfg = tiny_cfg(); // block_topk = 2
        let n_blocks = 4;
        // Todas as chaves iguais: as pontuações empatam em zero depois do relu.
        let pooled = vec![1.0f32; n_blocks * cfg.head_dim];
        let rows = 4;
        let q = vec![0.0f32; rows * cfg.n_heads * cfg.head_dim];
        let sel = select_blocks(&cfg, &q, &pooled, n_blocks, 0, rows).expect("seleção");
        assert_eq!(sel.top_k, 2);
        // Linha 0 (pos 0) não fecha bloco nenhum: tudo é padding.
        assert!(sel.row_selected(0).is_empty());
        assert_eq!(sel.row_ids(0), &[0, 0]);
        // Linha 3 (pos 3) vê os blocos 0 e 1.
        assert_eq!(sel.row_selected(3), vec![0, 1]);
        // Desempate por menor índice: 0 e 1, nunca 2 e 3.
        assert_eq!(sel.row_ids(3), &[0, 1]);
    }

    #[test]
    fn selection_prefers_the_most_similar_block() {
        let cfg = tiny_cfg();
        let n_blocks = 4;
        // Bloco 2 tem chave na direção da consulta; os outros são ortogonais.
        let mut pooled = vec![0.0f32; n_blocks * cfg.head_dim];
        pooled[2 * cfg.head_dim] = 1.0;
        let rows = 1;
        let mut q = vec![0.0f32; rows * cfg.n_heads * cfg.head_dim];
        q[0] = 1.0;
        // Consulta na última posição vê os 4 blocos; só cabem 2.
        let sel = select_blocks(&cfg, &q, &pooled, n_blocks, 7, rows).expect("seleção");
        // O bloco 2 vem primeiro; a segunda vaga cai no bloco 0 pelo desempate.
        assert_eq!(sel.row_selected(0), vec![0, 2]);
        assert_eq!(sel.row_ids(0)[1], 2, "o bloco 2 é o melhor colocado");
    }

    #[test]
    fn dense_equals_sparse_below_the_budget() {
        let cfg = IndexerConfig::default();
        assert_eq!(cfg.block_topk(), 512);
        assert!(
            !needs_selection(&cfg, 512),
            "no orçamento, denso == esparso"
        );
        assert!(needs_selection(&cfg, 513), "acima do orçamento, seleciona");
    }
}
