// owned by S3b
//! Bloco MoE esparso (fatia S3b): roteador top-8 sobre 256 experts + shared expert.
//!
//! Referência: `qwen3_next.py:327-353` (`Qwen3NextSparseMoeBlock.__call__`) e
//! `switch_layers.py` (`SwitchGLU`: `down(silu(gate) · up)`), mais
//! `qwen4_exp.py:1382-1475`, que roteia igual. O shared expert usa
//! `sigmoid(shared_expert_gate(x)) · shared_expert(x)`
//! (`mtplx/attention_math.py:39-45`, `attention_gate`).
//!
//! Convenções:
//! - softmax em f32 sobre os 256 experts **antes** do top-k (`precise=True`);
//! - top-8 por probabilidade bf16, desempate na fronteira -> maior índice;
//! - `w = top / Σ top` (`norm_topk_prob=True` neste modelo);
//! - `y = Σ_e w_e · down_e(silu(gate_e x) · up_e x) + shared`;
//! - sem materializar experts inteiros: cada expert selecionado é dequantizado
//!   uma linha por vez pelo `QLinear`, e apenas para os tokens que o rotearam.

use std::borrow::Cow;
use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use loader::Pack;

use crate::precision::{round_bf16, rp, Precision};
use crate::mlx_emu::emu;
use crate::mlx_emu::qk::{self, QMat};
use crate::qlinear::QLinear;

/// Grupo de quantização do trunk MoE (4-bit experts e 8-bit roteador/shared, todos g64).
pub const MOE_GROUP_SIZE: usize = 64;
/// Número de experts roteados.
pub const NUM_EXPERTS: usize = 256;
/// Experts selecionados por token.
pub const TOP_K: usize = 8;
/// Largura oculta (entrada/saída do bloco).
pub const HIDDEN: usize = 2048;
/// Largura intermediária dos experts (roteados e shared).
pub const INTERMEDIATE: usize = 512;

/// `silu(x) = x · sigmoid(x)`, igual ao `nn.silu` do MLX.
///
/// A referência calcula `x * mx.sigmoid(x)` como **duas** operações bf16
/// (o sigmoid arredonda antes da multiplicação); `x / (1 + e^-x)` em f32 dá
/// resultados diferentes em ~1 ULP bf16 e não fecha a paridade.
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `sigmoid(x)`, igual ao `mx.sigmoid` do MLX.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Arredondamento escalar na fronteira de um tensor (no-op em `F32`).
#[inline]
fn round_scalar(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => value,
        Precision::Bf16Emu => round_bf16(value),
    }
}

/// `silu` com as fronteiras bf16 da referência (`v` e `sigmoid(v)` já bf16).
#[inline]
fn silu_at(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => value * sigmoid(value),
        // MLX `mx.sigmoid` on BF16 rounds every step (validated bit-exact).
        Precision::Bf16Emu => emu::silu_bf16(value),
    }
}

/// `sigmoid` at the tensor boundary of the selected precision.
#[inline]
fn sigmoid_at(value: f32, precision: Precision) -> f32 {
    match precision {
        Precision::F32 => sigmoid(value),
        Precision::Bf16Emu => emu::sigmoid_bf16(value),
    }
}

/// Softmax em f32 de uma linha de logits (equivalente ao `precise=True` do MLX).
pub fn softmax_row(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum: f32 = values.iter().sum();
    for value in &mut values {
        *value /= sum;
    }
    values
}

/// Top-`TOP_K` de uma linha de probabilidades bf16 do roteador, em ordem
/// descendente por probabilidade com empate resolvido pelo maior índice.
/// Isso seleciona o mesmo conjunto que `mx.argpartition(kth=-8)[..., -8:]`;
/// `route` restaura a ordem ascendente do MLX para a redução dos scores.
pub fn select_topk(probs: &[f32]) -> Result<Vec<usize>> {
    if probs.len() != NUM_EXPERTS {
        bail!(
            "router probabilities must have {NUM_EXPERTS} entries, got {}",
            probs.len()
        );
    }
    let mut order: Vec<usize> = (0..NUM_EXPERTS).collect();
    order.sort_by(|&left, &right| {
        probs[right]
            .total_cmp(&probs[left])
            .then_with(|| right.cmp(&left))
    });
    order.truncate(TOP_K);
    Ok(order)
}

/// Pesos normalizados `w = p_idx / Σ p_idx` para uma seleção de experts (f32 puro).
pub fn normalize_weights(probs: &[f32], indices: &[usize]) -> Result<Vec<f32>> {
    normalize_weights_with(probs, indices, Precision::F32)
}

/// Como `normalize_weights`, mas emulando as fronteiras bf16 da referência
/// (`scores.sum(...)` devolve bf16 e a divisão também).
fn normalize_weights_with(
    probs: &[f32],
    indices: &[usize],
    precision: Precision,
) -> Result<Vec<f32>> {
    if probs.len() != NUM_EXPERTS {
        bail!(
            "router probabilities must have {NUM_EXPERTS} entries, got {}",
            probs.len()
        );
    }
    if indices.len() != TOP_K {
        bail!("expected {TOP_K} expert indices, got {}", indices.len());
    }
    let mut raw = Vec::with_capacity(TOP_K);
    let mut sum = 0.0f32;
    for &expert in indices {
        let probability = *probs
            .get(expert)
            .with_context(|| format!("expert index {expert} is outside 0..{NUM_EXPERTS}"))?;
        raw.push(probability);
        sum = round_scalar(sum + probability, precision);
    }
    if !sum.is_finite() || sum <= 0.0 {
        bail!("top-{TOP_K} probability mass is not positive and finite (sum={sum})");
    }
    let sum = round_scalar(sum, precision);
    Ok(raw
        .into_iter()
        .map(|probability| round_scalar(probability / sum, precision))
        .collect())
}

/// Projection wrapper that dispatches between the scalar float path
/// (`F32`) and the exact MLX 0.32.2 kernel emulation (`Bf16Emu`), which lives
/// in `qsa::qk` and is validated bit-for-bit against MLX on real pack weights.
///
/// The router, shared expert and routed experts all run through this wrapper;
/// only the SwitchGLU gather path needs the pair-count criterion below.
/// Which quantized-matmul emulation reads this projection.
///
/// The trunk is uniformly group-64 and goes through the validated
/// `mlx_emu::qk`; explicit non-64 groups (the MTP head's group-32 experts)
/// go through the group-parameterized port in `crate::mtp::qk32`, proven
/// bit-identical to `qk` on the trunk tensors by `parity_v13a_mtp`.
enum MoeMat<'a> {
    Group64(qk::QMat<'a>),
    Grouped(crate::mtp::qk32::Mat<'a>),
}

struct MoeLinear<'a> {
    base: QLinear<'a>,
    matrix: MoeMat<'a>,
}

impl<'a> MoeLinear<'a> {
    fn new(pack: &'a Pack, base: &str, group_size: usize) -> Result<Self> {
        let linear = QLinear::new(pack, base, group_size)?;
        let matrix = qk::QMat::from_pack(pack, base)?;
        Ok(Self {
            base: linear,
            matrix: MoeMat::Group64(matrix),
        })
    }

    fn expert(pack: &'a Pack, base: &str, expert: usize) -> Result<Self> {
        let linear = QLinear::expert(pack, base, expert)?;
        let matrix = QMat::expert_from_pack(pack, base, expert)?;
        Ok(Self {
            base: linear,
            matrix: MoeMat::Group64(matrix),
        })
    }

    /// Select expert `expert` with an explicit group size (MTP head: group-32
    /// experts, while its router/shared expert stay group-64).
    fn expert_with_group_size(
        pack: &'a Pack,
        base: &str,
        expert: usize,
        group_size: usize,
    ) -> Result<Self> {
        let linear = QLinear::expert_with_group_size(pack, base, expert, group_size)?;
        let matrix = crate::mtp::qk32::Mat::expert_from_pack(pack, base, expert, group_size)?;
        Ok(Self {
            base: linear,
            matrix: MoeMat::Grouped(matrix),
        })
    }

    fn out_features(&self) -> usize {
        self.base.out_features()
    }

    fn in_features(&self) -> usize {
        self.base.in_features()
    }

    fn bits(&self) -> u8 {
        self.base.bits()
    }

    /// Router/shared path: MLX `quantized_matmul` over all `rows` tokens.
    fn forward(&self, x: &[f32], rows: usize, precision: Precision) -> Vec<f32> {
        if precision == Precision::Bf16Emu {
            match &self.matrix {
                MoeMat::Group64(matrix) => qk::forward(matrix, x, rows),
                MoeMat::Grouped(matrix) => matrix.forward(x, rows),
            }
        } else {
            self.base.forward(x, rows)
        }
    }

    /// SwitchGLU gather: one (token, expert) pair per row, so MLX always runs
    /// `M == 1`; the kernel choice depends only on the total pair count
    /// `R = tokens * top_k` (`docs/reference/mlx-0.32.2-quantized-dispatch.md`
    /// §2): `R >= 64` (the SwitchGLU sort) with `R / E >= 4` selects
    /// `gather_qmm_rhs` (BF16 weights, f32 sequential, one BF16 store), while
    /// every other regime uses `gather_qmv` with float dequantization.
    fn gather_forward(
        &self,
        x: &[f32],
        rows: usize,
        precision: Precision,
        total_pairs: usize,
    ) -> Vec<f32> {
        if precision == Precision::Bf16Emu {
            match &self.matrix {
                MoeMat::Group64(matrix) => {
                    qk::gather(matrix, x, rows, total_pairs, NUM_EXPERTS)
                }
                MoeMat::Grouped(matrix) => {
                    matrix.gather(x, rows, total_pairs, NUM_EXPERTS)
                }
            }
        } else {
            self.base.forward(x, rows)
        }
    }
}

/// Pesos MoE de uma camada, lidos sob demanda do pack (nada materializado em f32).
pub struct MoeWeights<'a> {
    pack: &'a Pack,
    router: MoeLinear<'a>,
    shared_gate: MoeLinear<'a>,
    shared_up: MoeLinear<'a>,
    shared_down: MoeLinear<'a>,
    shared_switch: MoeLinear<'a>,
    expert_gate_base: String,
    expert_up_base: String,
    expert_down_base: String,
    /// Group size of the routed experts (`MOE_GROUP_SIZE` for the trunk; the
    /// MTP head's experts are group-32 while its router/shared stay group-64).
    expert_group_size: usize,
    precision: Precision,
}

/// Read expert `expert` of a 3-D projection with the block's expert group size.
/// The trunk's uniform group-64 keeps using `MoeLinear::expert`; any other
/// group size (the MTP head's group-32 experts) goes through the
/// group-parameterized emulation.
fn expert_linear<'a>(
    pack: &'a Pack,
    base: &str,
    expert: usize,
    group_size: usize,
) -> Result<MoeLinear<'a>> {
    if group_size == MOE_GROUP_SIZE {
        MoeLinear::expert(pack, base, expert)
    } else {
        MoeLinear::expert_with_group_size(pack, base, expert, group_size)
    }
}

impl<'a> MoeWeights<'a> {
    /// Abre os tensores MoE da camada `layer` (0-indexed, trunk).
    ///
    /// O padrão é `Precision::Bf16Emu`: a referência MTPLX roda o bloco em
    /// bf16 e a paridade só fecha emulando essas fronteiras (ver
    /// `Precision`/`rp` da S0). Use `open_with_precision` para o modo f32 puro.
    pub fn open(pack: &'a Pack, layer: usize) -> Result<Self> {
        Self::open_with_precision(pack, layer, Precision::Bf16Emu)
    }

    /// Como `open`, com precisão explícita.
    pub fn open_with_precision(pack: &'a Pack, layer: usize, precision: Precision) -> Result<Self> {
        Self::open_with_prefix(
            pack,
            &format!("language_model.model.layers.{layer}.mlp"),
            MOE_GROUP_SIZE,
            MOE_GROUP_SIZE,
            precision,
        )
    }

    /// Open the MoE of any layer prefix with explicit group sizes.
    ///
    /// `expert_group_size` is the quantization group of the routed experts and
    /// `dense_group_size` the group of the router and shared expert. The trunk
    /// is uniformly group-64; the MTP head (`mtp.layers.0.mlp`) ships group-32
    /// experts on a group-64 router/shared expert, so both are parameters.
    /// Shapes, routing and arithmetic are identical to `open_with_precision`.
    pub fn open_with_prefix(
        pack: &'a Pack,
        prefix: &str,
        expert_group_size: usize,
        dense_group_size: usize,
        precision: Precision,
    ) -> Result<Self> {
        let label = prefix.to_string();
        let context = |what: &str| format!("{label} MoE {what}");
        let router = MoeLinear::new(pack, &format!("{prefix}.gate"), dense_group_size)
            .with_context(|| context("router"))?;
        expect_dims(&router, "router", NUM_EXPERTS, HIDDEN, 8)?;

        let shared_gate = MoeLinear::new(
            pack,
            &format!("{prefix}.shared_expert.gate_proj"),
            dense_group_size,
        )
        .with_context(|| context("shared expert gate"))?;
        expect_dims(&shared_gate, "shared expert gate", INTERMEDIATE, HIDDEN, 8)?;
        let shared_up = MoeLinear::new(
            pack,
            &format!("{prefix}.shared_expert.up_proj"),
            dense_group_size,
        )
        .with_context(|| context("shared expert up"))?;
        expect_dims(&shared_up, "shared expert up", INTERMEDIATE, HIDDEN, 8)?;
        let shared_down = MoeLinear::new(
            pack,
            &format!("{prefix}.shared_expert.down_proj"),
            dense_group_size,
        )
        .with_context(|| context("shared expert down"))?;
        expect_dims(&shared_down, "shared expert down", HIDDEN, INTERMEDIATE, 8)?;
        let shared_switch = MoeLinear::new(
            pack,
            &format!("{prefix}.shared_expert_gate"),
            dense_group_size,
        )
        .with_context(|| context("shared expert gate projection"))?;
        expect_dims(
            &shared_switch,
            "shared expert gate projection",
            1,
            HIDDEN,
            8,
        )?;

        let expert_gate_base = format!("{prefix}.switch_mlp.gate_proj");
        let expert_up_base = format!("{prefix}.switch_mlp.up_proj");
        let expert_down_base = format!("{prefix}.switch_mlp.down_proj");
        // Falha rápida em erro de shape: abre o expert 0 de cada projeção.
        let probe_gate = expert_linear(pack, &expert_gate_base, 0, expert_group_size)
            .with_context(|| context("expert gate"))?;
        expect_dims(&probe_gate, "expert gate", INTERMEDIATE, HIDDEN, 4)?;
        let probe_up = expert_linear(pack, &expert_up_base, 0, expert_group_size)
            .with_context(|| context("expert up"))?;
        expect_dims(&probe_up, "expert up", INTERMEDIATE, HIDDEN, 4)?;
        let probe_down = expert_linear(pack, &expert_down_base, 0, expert_group_size)
            .with_context(|| context("expert down"))?;
        expect_dims(&probe_down, "expert down", HIDDEN, INTERMEDIATE, 4)?;

        Ok(Self {
            pack,
            router,
            shared_gate,
            shared_up,
            shared_down,
            shared_switch,
            expert_gate_base,
            expert_up_base,
            expert_down_base,
            expert_group_size,
            precision,
        })
    }

    /// Número de experts roteados.
    pub fn num_experts(&self) -> usize {
        NUM_EXPERTS
    }

    /// Precisão em uso neste bloco.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// `softmax_f32(roteador · x)` para `x` `[rows, HIDDEN]` → `[rows, NUM_EXPERTS]`.
    ///
    /// Em `Bf16Emu` as duas fronteiras bf16 da referência são aplicadas: a
    /// saída do `gate` (matmul quantizado sobre x bf16) e a saída do softmax
    /// (`precise=True` devolve bf16 quando a entrada é bf16).
    pub fn router_probs(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        self.check_input(x, rows)?;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let x = self.prepare_input(x, rows)?;
        let mut logits = self.router.forward(x.as_ref(), rows, self.precision);
        rp(&mut logits, self.precision);
        let mut probs = Vec::with_capacity(rows * NUM_EXPERTS);
        for row in logits.chunks_exact(NUM_EXPERTS) {
            match self.precision {
                Precision::F32 => probs.extend(softmax_row(row)),
                // `softmax.h` single-row kernel: reciprocal multiply, BF16 store.
                Precision::Bf16Emu => probs.extend(emu::softmax_precise_row(row)),
            }
        }
        Ok(probs)
    }

    /// Roteamento próprio: probabilidades + top-8 (ordem descendente) + pesos normalizados.
    pub fn route(&self, x: &[f32], rows: usize) -> Result<MoeRouting> {
        let router_probs = self.router_probs(x, rows)?;
        let mut topk_idx = Vec::with_capacity(rows * TOP_K);
        let mut topk_probs = Vec::with_capacity(rows * TOP_K);
        let mut execution_idx = Vec::with_capacity(rows * TOP_K);
        let mut execution_weights = Vec::with_capacity(rows * TOP_K);
        for (row, probabilities) in router_probs.chunks_exact(NUM_EXPERTS).enumerate() {
            let indices = select_topk(probabilities)?;
            // `argpartition(...)[..., -k:]` materializa os oito slots em
            // `(probabilidade, índice)` ascendente. Na fronteira, reter os
            // últimos oito escolhe o maior índice; dentro da seleção, essa é
            // a ordem da redução bf16. A API pública continua descendente.
            let mut execution_slots: Vec<usize> = (0..TOP_K).collect();
            execution_slots.sort_by(|&left, &right| {
                let left_expert = indices[left];
                let right_expert = indices[right];
                probabilities[left_expert]
                    .total_cmp(&probabilities[right_expert])
                    .then_with(|| left_expert.cmp(&right_expert))
            });
            let ordered: Vec<usize> = execution_slots.iter().map(|&slot| indices[slot]).collect();
            let ordered_weights = normalize_weights_with(probabilities, &ordered, self.precision)?;
            let mut weights = vec![0.0f32; TOP_K];
            for (ordered_slot, &public_slot) in execution_slots.iter().enumerate() {
                weights[public_slot] = ordered_weights[ordered_slot];
            }
            topk_idx.extend(indices);
            topk_probs.extend(weights);
            execution_idx.extend(ordered);
            execution_weights.extend(ordered_weights);
            debug_assert_eq!(row * TOP_K + TOP_K, topk_idx.len());
        }
        Ok(MoeRouting {
            router_probs,
            topk_idx,
            topk_probs,
            execution_idx,
            execution_weights,
        })
    }

    /// Forward completo com roteamento próprio.
    pub fn forward(&self, x: &[f32], rows: usize) -> Result<MoeForward> {
        let routing = self.route(x, rows)?;
        let y = self.combine(x, rows, &routing.execution_idx, &routing.execution_weights)?;
        Ok(MoeForward { routing, y })
    }

    /// Forward com roteamento **forçado** pelos índices de referência
    /// (`teacher-forcing`); os pesos vêm das probabilidades do nosso roteador
    /// renormalizadas sobre esses índices, o que também testa o roteador.
    pub fn forward_forced(&self, x: &[f32], rows: usize, forced_idx: &[usize]) -> Result<Vec<f32>> {
        if forced_idx.len() != rows * TOP_K {
            bail!(
                "forced routing needs {TOP_K} indices per row: got {} for {rows} rows",
                forced_idx.len()
            );
        }
        for &expert in forced_idx {
            if expert >= NUM_EXPERTS {
                bail!("forced expert index {expert} is outside 0..{NUM_EXPERTS}");
            }
        }
        let probs = self.router_probs(x, rows)?;
        let mut weights = Vec::with_capacity(rows * TOP_K);
        for row in 0..rows {
            let probabilities = &probs[row * NUM_EXPERTS..(row + 1) * NUM_EXPERTS];
            weights.extend(normalize_weights_with(
                probabilities,
                &forced_idx[row * TOP_K..(row + 1) * TOP_K],
                self.precision,
            )?);
        }
        self.combine(x, rows, forced_idx, &weights)
    }

    /// Forward com índices e pesos explícitos (usado pelos testes de paridade).
    pub fn forward_with_weights(
        &self,
        x: &[f32],
        rows: usize,
        indices: &[usize],
        weights: &[f32],
    ) -> Result<Vec<f32>> {
        if indices.len() != rows * TOP_K || weights.len() != rows * TOP_K {
            bail!(
                "MoE selection must provide exactly {TOP_K} experts and weights per row, got {} and {} for {rows} rows",
                indices.len(),
                weights.len()
            );
        }
        self.combine(x, rows, indices, weights)
    }

    /// Núcleo: shared expert com gate sigmoidal + soma ponderada dos experts roteados.
    ///
    /// Em `Bf16Emu` as fronteiras bf16 da referência são reproduzidas: saídas
    /// de matmul quantizado, `silu(gate) * up`, saída do `down`, produto
    /// `w * y_e`, a soma dos 8 experts e a soma final com o shared
    /// (`qwen3_next.py:327-353`, `switch_layers.py`).
    fn combine(
        &self,
        x: &[f32],
        rows: usize,
        indices: &[usize],
        weights: &[f32],
    ) -> Result<Vec<f32>> {
        self.check_input(x, rows)?;
        if indices.len() != rows * TOP_K || weights.len() != rows * TOP_K {
            bail!(
                "MoE selection must provide exactly {TOP_K} experts and weights per row, got {} and {} for {rows} rows",
                indices.len(),
                weights.len()
            );
        }
        for &expert in indices {
            if expert >= NUM_EXPERTS {
                bail!("expert index {expert} is outside 0..{NUM_EXPERTS}");
            }
        }
        for &weight in weights {
            if !weight.is_finite() {
                bail!("expert weight {weight} is not finite");
            }
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let x = self.prepare_input(x, rows)?;
        let precision = self.precision;
        // Os termos ficam na ordem original dos slots: a redução do MLX é
        // sequencial e materializa cada adição em bf16.
        let mut terms = vec![0.0f32; rows * TOP_K * HIDDEN];

        // Experts roteados, agrupados por expert: cada matriz de expert é
        // dequantizada uma única vez para todos os tokens que a rotearam.
        let mut by_expert: BTreeMap<usize, Vec<(usize, usize, f32)>> = BTreeMap::new();
        for row in 0..rows {
            for slot in 0..TOP_K {
                let expert = indices[row * TOP_K + slot];
                let weight = weights[row * TOP_K + slot];
                by_expert
                    .entry(expert)
                    .or_default()
                    .push((row, slot, weight));
            }
        }
        let pack = self.pack;
        for (expert, members) in by_expert {
            let gate = expert_linear(
                pack,
                &self.expert_gate_base,
                expert,
                self.expert_group_size,
            )
            .with_context(|| format!("expert {expert} gate"))?;
            let up = expert_linear(
                pack,
                &self.expert_up_base,
                expert,
                self.expert_group_size,
            )
            .with_context(|| format!("expert {expert} up"))?;
            let down = expert_linear(
                pack,
                &self.expert_down_base,
                expert,
                self.expert_group_size,
            )
            .with_context(|| format!("expert {expert} down"))?;
            let batch_rows = members.len();
            let mut batch = vec![0.0f32; batch_rows * HIDDEN];
            for (local, &(row, _, _)) in members.iter().enumerate() {
                batch[local * HIDDEN..(local + 1) * HIDDEN]
                    .copy_from_slice(&x[row * HIDDEN..(row + 1) * HIDDEN]);
            }
            let total_pairs = rows * TOP_K;
            let mut gate_out = gate.gather_forward(&batch, batch_rows, precision, total_pairs);
            rp(&mut gate_out, precision);
            let mut up_out = up.gather_forward(&batch, batch_rows, precision, total_pairs);
            rp(&mut up_out, precision);
            let mut hidden = vec![0.0f32; batch_rows * INTERMEDIATE];
            for (value, (gate_value, up_value)) in
                hidden.iter_mut().zip(gate_out.iter().zip(up_out.iter()))
            {
                // swiglu: nn.silu(gate) * up, dois produtos bf16 na referência.
                *value = round_scalar(silu_at(*gate_value, precision) * *up_value, precision);
            }
            rp(&mut hidden, precision);
            let mut expert_out = down.gather_forward(&hidden, batch_rows, precision, total_pairs);
            rp(&mut expert_out, precision);
            for (local, &(row, slot, weight)) in members.iter().enumerate() {
                let source = &expert_out[local * HIDDEN..(local + 1) * HIDDEN];
                let start = (row * TOP_K + slot) * HIDDEN;
                let term = &mut terms[start..start + HIDDEN];
                for (value, expert_value) in term.iter_mut().zip(source) {
                    *value = round_scalar(weight * expert_value, precision);
                }
            }
        }
        // `(y * scores).sum(axis=-2)`: cada adição é bf16, na ordem dos slots.
        let mut y = vec![0.0f32; rows * HIDDEN];
        for row in 0..rows {
            let out = &mut y[row * HIDDEN..(row + 1) * HIDDEN];
            for slot in 0..TOP_K {
                let start = (row * TOP_K + slot) * HIDDEN;
                let term = &terms[start..start + HIDDEN];
                for (value, term) in out.iter_mut().zip(term) {
                    *value = round_scalar(*value + *term, precision);
                }
            }
        }

        // Shared expert: sigmoid(shared_expert_gate · x) · down_s(silu(gate_s x) · up_s x).
        let mut shared_gate_out = self.shared_gate.forward(x.as_ref(), rows, precision);
        rp(&mut shared_gate_out, precision);
        let mut shared_up_out = self.shared_up.forward(x.as_ref(), rows, precision);
        rp(&mut shared_up_out, precision);
        let mut shared_hidden = vec![0.0f32; rows * INTERMEDIATE];
        for (hidden, (gate, up)) in shared_hidden
            .iter_mut()
            .zip(shared_gate_out.iter().zip(shared_up_out.iter()))
        {
            *hidden = round_scalar(silu_at(*gate, precision) * *up, precision);
        }
        rp(&mut shared_hidden, precision);
        let mut shared_out = self.shared_down.forward(&shared_hidden, rows, precision);
        rp(&mut shared_out, precision);
        let mut switch = self.shared_switch.forward(x.as_ref(), rows, precision);
        rp(&mut switch, precision);
        for (row, out) in y.chunks_exact_mut(HIDDEN).enumerate() {
            let gain = sigmoid_at(switch[row], precision);
            let source = &shared_out[row * HIDDEN..(row + 1) * HIDDEN];
            for (value, shared) in out.iter_mut().zip(source) {
                // y = y + shared_y, ambos bf16 na referência.
                *value = round_scalar(*value + round_scalar(gain * shared, precision), precision);
            }
        }
        Ok(y)
    }

    fn prepare_input<'b>(&self, x: &'b [f32], rows: usize) -> Result<Cow<'b, [f32]>> {
        self.check_input(x, rows)?;
        if self.precision == Precision::Bf16Emu {
            let mut rounded = x.to_vec();
            rp(&mut rounded, self.precision);
            Ok(Cow::Owned(rounded))
        } else {
            Ok(Cow::Borrowed(x))
        }
    }

    fn check_input(&self, x: &[f32], rows: usize) -> Result<()> {
        if x.len() != rows * HIDDEN {
            bail!(
                "MoE input must be [rows, {HIDDEN}], got {} values for {rows} rows",
                x.len()
            );
        }
        Ok(())
    }
}

/// Resultado do roteamento próprio.
pub struct MoeRouting {
    /// `[rows, NUM_EXPERTS]`, softmax f32 do roteador.
    pub router_probs: Vec<f32>,
    /// `[rows, TOP_K]`, índices descendentes por `(probabilidade, índice)`.
    pub topk_idx: Vec<usize>,
    /// `[rows, TOP_K]`, pesos normalizados alinhados a `topk_idx`.
    pub topk_probs: Vec<f32>,
    /// Ordem ascendente do `argpartition`, usada na redução interna.
    execution_idx: Vec<usize>,
    execution_weights: Vec<f32>,
}

/// Saída do forward completo.
pub struct MoeForward {
    pub routing: MoeRouting,
    /// `[rows, HIDDEN]`.
    pub y: Vec<f32>,
}

fn expect_dims(
    linear: &MoeLinear<'_>,
    label: &str,
    out: usize,
    input: usize,
    bits: u8,
) -> Result<()> {
    if linear.out_features() != out || linear.in_features() != input || linear.bits() != bits {
        bail!(
            "{label}: expected a {out}x{input} {bits}-bit matrix, got {}x{} {}-bit",
            linear.out_features(),
            linear.in_features(),
            linear.bits()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_row_sums_to_one() {
        let logits = vec![0.0, 1.0, -1.0, 2.0];
        let probs = softmax_row(&logits);
        assert_eq!(probs.len(), 4);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum was {sum}");
        // ordem preservada: logit maior -> prob maior
        assert!(probs[3] > probs[1] && probs[1] > probs[0] && probs[0] > probs[2]);
    }

    #[test]
    fn select_topk_orders_descending_with_higher_index_tiebreak() {
        let mut probs = vec![0.0f32; NUM_EXPERTS];
        probs[7] = 0.5;
        probs[200] = 0.25;
        probs[3] = 0.25; // empate com 200: maior índice vem primeiro
        probs[99] = 0.125;
        let rest = (NUM_EXPERTS - 4) as f32;
        for (index, value) in probs.iter_mut().enumerate() {
            if !matches!(index, 7 | 200 | 3 | 99) {
                *value = 0.125 / rest;
            }
        }
        let selected = select_topk(&probs).unwrap();
        // Quatro probabilidades distinguidas + os quatro maiores índices do resto.
        assert_eq!(selected, vec![7, 200, 3, 99, 255, 254, 253, 252]);
    }

    #[test]
    fn select_topk_all_equal_returns_highest_indices() {
        let probs = vec![1.0f32 / NUM_EXPERTS as f32; NUM_EXPERTS];
        let selected = select_topk(&probs).unwrap();
        assert_eq!(selected, vec![255, 254, 253, 252, 251, 250, 249, 248]);
    }

    #[test]
    fn normalize_weights_renormalizes_the_selection() {
        let mut probs = vec![0.0f32; NUM_EXPERTS];
        probs[10] = 0.2;
        probs[20] = 0.6;
        probs[30] = 0.2;
        for (index, value) in probs.iter_mut().enumerate() {
            if !matches!(index, 10 | 20 | 30) {
                *value = 1e-6;
            }
        }
        let indices = select_topk(&probs).unwrap();
        // As três probabilidades distinguidas vêm primeiro; o empate usa o maior índice.
        assert_eq!(&indices[..3], &[20, 30, 10]);
        let weights = normalize_weights(&probs, &indices).unwrap();
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum was {sum}");
        // A massa dos cinco slots uniformes (1e-6 cada) é desprezível.
        assert!((weights[0] - 0.6).abs() < 1e-5);
        assert!((weights[1] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn normalize_weights_rejects_bad_shapes() {
        let probs = vec![0.0f32; NUM_EXPERTS];
        assert!(normalize_weights(&probs, &[0, 1, 2]).is_err());
        assert!(normalize_weights(&[0.0, 1.0], &[0, 1, 2]).is_err());
        assert!(normalize_weights(&probs, &[0, 1, 2, 3, 4, 5, 6, NUM_EXPERTS]).is_err());
    }

    #[test]
    fn select_topk_rejects_wrong_length() {
        assert!(select_topk(&[0.5, 0.5]).is_err());
    }

    #[test]
    fn silu_matches_definition() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-7);
        assert!((silu(-2.0) - (-2.0 / (1.0 + 2.0f32.exp()))).abs() < 1e-7);
    }
}
