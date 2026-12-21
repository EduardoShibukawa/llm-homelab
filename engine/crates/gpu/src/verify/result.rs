//! V14 verify — tipos de resultado e janela pendente.
//!
//! - **Camada:** strategies (verify), tipos de dados sem GPU.
//! - **Responsabilidade:** limites de largura (`MIN/MAX_VERIFY_ROWS`),
//!   [`VerifyResult`], [`PendingVerify`], `U(r)` por camada e os históricos
//!   de n-grama do PLE por prefixo aceito.
//! - **Quem pode depender:** `metal_engine` (runtime), `spec` e testes; tudo
//!   reexportado por `crate::verify`.
//! - **Paridade:** testes unitários deste arquivo; uso ponta a ponta em
//!   `tests/v14_verify.rs`.

use std::collections::HashSet;

use backend::RecorderStats;
use model::ple::PLE_CONTEXT_LEN;

pub const MIN_VERIFY_ROWS: usize = 2;
pub const MAX_VERIFY_ROWS: usize = 4;

/// Output of one speculative verification pass `verify(tokens)`.
#[derive(Debug, Clone)]
pub struct VerifyResult {
    /// Row-major logits `[rows, vocab]`. Empty when `CopyLogits::No` or `CopyLogits::TopK`.
    pub logits: Vec<f32>,
    /// Per-row GPU top-k `(token_id, logit)` pairs sorted descending when
    /// `CopyLogits::TopK(k)` was requested; empty otherwise.
    pub topk: Vec<Vec<(u32, f32)>>,
    /// Greedy argmax token per verified row `[rows]`.
    pub argmax_tokens: Vec<u32>,
    /// Greedy argmax logit value per verified row `[rows]`.
    pub argmax_vals: Vec<f32>,
    /// Pre-mixer widened hidden states `[rows, 8192]` (for V15 MTP history updates).
    pub pre_mixer_hidden: Vec<f32>,
    /// Number of verified rows (`r ∈ {2, 3, 4}`).
    pub rows: usize,
    /// GPU execution time reported by Metal timestamps.
    pub gpu_seconds: Option<f64>,
    /// Host/GPU recorder statistics.
    pub stats: RecorderStats,
}

/// Pending uncommitted verification window held by `MetalEngine`.
#[derive(Debug, Clone)]
pub struct PendingVerify {
    pub base_pos: usize,
    pub tokens: Vec<u32>,
    /// PLE n-gram history snapshots: index `0` is pre-verify; index `k` (`1..=r`)
    /// is the history immediately after accepting `tokens[0..k]`.
    pub ple_histories: Vec<[i64; PLE_CONTEXT_LEN]>,
}

/// Count unique routed experts per layer across `rows` verified tokens (`U(r)`).
pub fn unique_experts_per_layer(experts_by_layer: &[Vec<u32>]) -> Vec<usize> {
    experts_by_layer
        .iter()
        .map(|layer_ids| {
            let unique: HashSet<u32> = layer_ids.iter().copied().collect();
            unique.len()
        })
        .collect()
}

/// Compute all `r + 1` PLE n-gram histories for `tokens` starting from `initial`:
/// `out[0] = initial`, `out[k] = history after tokens[0..k]`.
pub fn ple_prefix_histories(
    initial: [i64; PLE_CONTEXT_LEN],
    tokens: &[u32],
) -> Vec<[i64; PLE_CONTEXT_LEN]> {
    let mut out = Vec::with_capacity(tokens.len() + 1);
    let mut cur = initial;
    out.push(cur);
    for &tok in tokens {
        cur = [cur[1], i64::from(tok)];
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_prefix_histories_track_sliding_window() {
        let hist = ple_prefix_histories([10, 20], &[30, 40, 50]);
        assert_eq!(hist, vec![[10, 20], [20, 30], [30, 40], [40, 50]]);
    }

    #[test]
    fn unique_experts_counts_deduplicate_per_layer() {
        let per_layer = vec![
            vec![1, 2, 3, 1, 2, 4],
            vec![5, 5, 5, 5],
        ];
        assert_eq!(unique_experts_per_layer(&per_layer), vec![4, 1]);
    }
}
