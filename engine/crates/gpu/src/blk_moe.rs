//! V2b — bloco MoE de decode (M = 1) na GPU. Owner: V2b.
//!
//! Composição de um passo inteiro do `Qwen3NextSparseMoeBlock`
//! (`qwen3_next.py:327-353` + `switch_layers.py`), na ordem e com as fronteiras
//! bf16 do oráculo `model::moe_block` (`MoeWeights::forward` em `Bf16Emu`):
//!
//! ```text
//! logits  = qmv(router, x)                    [V1]  q8/g64, 256 x 2048
//! probs   = softmax_precise(logits)           [V2a] saída bf16
//! idx     = top-8 (empate -> maior índice)    [V2a] ordem de execução = ascendente
//! w       = p / Σ p  (norm_topk_prob)         [V2a] soma sequencial em bf16
//! pairs   = repeat_row(x)                     [V2b] 8 pares (token, expert)
//! gate    = gather_qmv(switch.gate_proj)      [V2a] q4/g64, 512 x 2048
//! up      = gather_qmv(switch.up_proj)        [V2a] q4/g64, 512 x 2048
//! hidden  = round(silu(gate) * up)            [V3]  swiglu bf16
//! experts = gather_qmv(switch.down_proj)      [V2a] q4/g64, 2048 x 512
//! shared  = down(silu(gate) * up)             [V1+V3] shared expert q8/g64
//! gain    = sigmoid(qmv(shared_expert_gate))   [V1+V3] gate sigmoidal
//! y       = Σ_slot round(w * experts_slot) + round(gain * shared)   [V2b]
//! ```
//!
//! Nada é fundido aqui (fusões são da V11b) e nenhum peso é copiado: as oito
//! matrizes vêm do pack realinhado via [`crate::pack::GpuPack`]. Um passo
//! inteiro cabe num único command buffer — o motor (V9) só sincroniza no fim.
//!
//! Os únicos kernels próprios da fatia estão em `kernels/blk_moe.metal`
//! (`k_moe_repeat_row` e `k_moe_combine`); todo o resto é reuso das APIs já
//! aprovadas pelas fatias irmãs (V1/V2a/V3), nunca reimplementação.

use anyhow::{Context, Result, anyhow, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};

use crate::arena::{Arena, BufView, ElementType};
use crate::k_elem::{mul_rp, sigmoid, silu};
use crate::k_gather::{
    GatherMat, fill_indices, gather_qmv, router_normalize, router_softmax, router_topk,
};
use crate::k_qmv::{Qmat, qmv};
use crate::pack::GpuPack;

/// MSL próprio da fatia (os dois kernels acima).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/blk_moe.metal");

pub const KERNEL_REPEAT_ROW: &str = "k_moe_repeat_row";
pub const KERNEL_COMBINE: &str = "k_moe_combine";

/// Threads por threadgroup dos kernels próprios da fatia.
pub const MOE_THREADS: usize = 256;

/// Experts roteados por token (`model::moe_block::NUM_EXPERTS`).
pub const NUM_EXPERTS: usize = model::moe_block::NUM_EXPERTS;
/// Experts selecionados por token (`model::moe_block::TOP_K`).
pub const TOP_K: usize = model::moe_block::TOP_K;
/// Largura oculta do bloco (`model::moe_block::HIDDEN`).
pub const HIDDEN: usize = model::moe_block::HIDDEN;
/// Largura intermediária dos experts (`model::moe_block::INTERMEDIATE`).
pub const INTERMEDIATE: usize = model::moe_block::INTERMEDIATE;

/// Dispatches de um passo de decode completo (roteador + 3 gathers + swiglu ×2
/// + shared + combine). Serve de documentação e de regressão barata: se uma
/// fusão da V11b mudar essa conta, o teste que a acompanha avisa.
pub const DISPATCHES_PER_STEP: usize = 18;

// --------------------------------------------------------------- pesos MoE

/// Uma projeção densa (router, shared expert) ou 3-D (experts roteados).
macro_rules! open_dense {
    ($pack:expr, $base:expr, $group:expr, $out:expr, $input:expr, $bits:expr, $label:expr) => {{
        let mat =
            Qmat::open($pack, $base, $group).with_context(|| format!("{}: {}", $label, $base))?;
        ensure!(
            mat.out == $out && mat.input == $input && (mat.bits == $bits || mat.bits == 8),
            "{}: {} é {}x{} {}-bit, esperado {}x{} {}-bit",
            $label,
            $base,
            mat.out,
            mat.input,
            mat.bits,
            $out,
            $input,
            $bits
        );
        mat
    }};
}

macro_rules! open_gather {
    ($pack:expr, $base:expr, $group:expr, $out:expr, $input:expr, $bits:expr, $label:expr) => {{
        let mat = GatherMat::open($pack, $base, $group)
            .with_context(|| format!("{}: {}", $label, $base))?;
        ensure!(
            mat.out == $out && mat.input == $input && (mat.bits == $bits || mat.bits == 8),
            "{}: {} é {}x{} {}-bit, esperado {}x{} {}-bit",
            $label,
            $base,
            mat.out,
            mat.input,
            mat.bits,
            $out,
            $input,
            $bits
        );
        mat
    }};
}

/// Pesos do bloco MoE de uma camada (tronco ou cabeça MTP).
#[derive(Debug, Clone)]
pub struct MoeBlock {
    prefix: String,
    router: Qmat,
    shared_gate: Qmat,
    shared_up: Qmat,
    shared_down: Qmat,
    shared_switch: Qmat,
    expert_gate: GatherMat,
    expert_up: GatherMat,
    expert_down: GatherMat,
    expert_group_size: usize,
    dense_group_size: usize,
}

impl MoeBlock {
    /// Abre o MoE da camada `layer` do tronco (grupo único para experts e
    /// projeções densas — o tronco é uniformemente group-64).
    pub fn open(pack: &GpuPack, layer: usize, group_size: usize) -> Result<Self> {
        Self::open_with_prefix(
            pack,
            &format!("language_model.model.layers.{layer}.mlp"),
            group_size,
            group_size,
        )
        .with_context(|| format!("camada {layer}: abrir bloco MoE"))
    }

    /// Abre o MoE de qualquer prefixo com grupos explícitos.
    ///
    /// Espelha `MoeWeights::open_with_prefix` do oráculo: o tronco é
    /// uniformemente group-64, e a cabeça MTP (`mtp.layers.0.mlp`) tem experts
    /// group-32 com router/shared em group-64 — a V13b usa exatamente isso.
    pub fn open_with_prefix(
        pack: &GpuPack,
        prefix: &str,
        expert_group_size: usize,
        dense_group_size: usize,
    ) -> Result<Self> {
        let router = open_dense!(
            pack,
            &format!("{prefix}.gate"),
            dense_group_size,
            NUM_EXPERTS,
            HIDDEN,
            8,
            "router"
        );
        let shared_gate = open_dense!(
            pack,
            &format!("{prefix}.shared_expert.gate_proj"),
            dense_group_size,
            INTERMEDIATE,
            HIDDEN,
            8,
            "shared expert gate"
        );
        let shared_up = open_dense!(
            pack,
            &format!("{prefix}.shared_expert.up_proj"),
            dense_group_size,
            INTERMEDIATE,
            HIDDEN,
            8,
            "shared expert up"
        );
        let shared_down = open_dense!(
            pack,
            &format!("{prefix}.shared_expert.down_proj"),
            dense_group_size,
            HIDDEN,
            INTERMEDIATE,
            8,
            "shared expert down"
        );
        let shared_switch = open_dense!(
            pack,
            &format!("{prefix}.shared_expert_gate"),
            dense_group_size,
            1,
            HIDDEN,
            8,
            "shared expert gate projection"
        );
        // Experts: MTPLX usa switch_mlp.{gate,up,down}_proj separados.
        // HF qwen3_5_moe usa experts.gate_up_proj (fused) + experts.down_proj (sem .weight).
        let (expert_gate, expert_up) = if pack
            .tensor(&format!("{prefix}.switch_mlp.gate_proj.weight"))
            .is_some()
        {
            let gate = open_gather!(
                pack,
                &format!("{prefix}.switch_mlp.gate_proj"),
                expert_group_size,
                INTERMEDIATE,
                HIDDEN,
                4,
                "expert gate"
            );
            let up = open_gather!(
                pack,
                &format!("{prefix}.switch_mlp.up_proj"),
                expert_group_size,
                INTERMEDIATE,
                HIDDEN,
                4,
                "expert up"
            );
            (gate, up)
        } else {
            // HF fused gate_up_proj: [E, 2*INTERMEDIATE, HIDDEN]
            let fused = GatherMat::open(
                pack,
                &format!("{prefix}.experts.gate_up_proj"),
                expert_group_size,
            )
            .with_context(|| format!("{prefix}: HF fused experts.gate_up_proj"))?;
            ensure!(
                fused.out == INTERMEDIATE * 2 && fused.input == HIDDEN,
                "{prefix}: fused gate_up_proj shape inesperado {}x{} (esperado {}x{})",
                fused.out,
                fused.input,
                INTERMEDIATE * 2,
                HIDDEN
            );
            fused
                .split_gate_up()
                .with_context(|| format!("{prefix}: split gate_up_proj"))?
        };
        let expert_down = if pack
            .tensor(&format!("{prefix}.switch_mlp.down_proj.weight"))
            .is_some()
        {
            open_gather!(
                pack,
                &format!("{prefix}.switch_mlp.down_proj"),
                expert_group_size,
                HIDDEN,
                INTERMEDIATE,
                4,
                "expert down"
            )
        } else {
            open_gather!(
                pack,
                &format!("{prefix}.experts.down_proj"),
                expert_group_size,
                HIDDEN,
                INTERMEDIATE,
                4,
                "expert down (HF)"
            )
        };
        // A réplica da entrada usa K do gate/up dos experts: tem de ser a largura
        // oculta do bloco (é a linha que o decode passa adiante).
        ensure!(
            expert_gate.input == HIDDEN && expert_up.input == HIDDEN,
            "{prefix}: experts gate/up com K={}/{}, esperado {HIDDEN}",
            expert_gate.input,
            expert_up.input
        );
        Ok(Self {
            prefix: prefix.to_string(),
            router,
            shared_gate,
            shared_up,
            shared_down,
            shared_switch,
            expert_gate,
            expert_up,
            expert_down,
            expert_group_size,
            dense_group_size,
        })
    }

    /// Prefixo dos tensores no pack.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Grupo de quantização dos experts roteados.
    pub fn expert_group_size(&self) -> usize {
        self.expert_group_size
    }

    /// Grupo de quantização do router e do shared expert.
    pub fn dense_group_size(&self) -> usize {
        self.dense_group_size
    }

    /// Kernel que o despacho do MLX escolheria para cada matriz (documentação e
    /// diagnóstico; o caminho é decidido dentro de cada wrapper).
    pub fn kernel_names(&self) -> Vec<(&'static str, &'static str)> {
        vec![
            ("router", self.router.kernel_name()),
            ("shared_gate", self.shared_gate.kernel_name()),
            ("shared_up", self.shared_up.kernel_name()),
            ("shared_down", self.shared_down.kernel_name()),
            ("shared_expert_gate", self.shared_switch.kernel_name()),
            ("expert_gate", self.expert_gate.kernel_name()),
            ("expert_up", self.expert_up.kernel_name()),
            ("expert_down", self.expert_down.kernel_name()),
        ]
    }

    /// Bytes lidos por um passo de decode (pesos dos 8 experts selecionados +
    /// shared + router + ativações), mesma convenção de contagem da V1/V2a.
    pub fn bytes_per_step(&self, expert_indices: &[u32]) -> usize {
        let experts = [&self.expert_gate, &self.expert_up, &self.expert_down]
            .iter()
            .map(|mat| mat.bytes_per_pairs(expert_indices))
            .sum::<usize>();
        let dense = self.router.bytes_per_dispatch()
            + self.shared_gate.bytes_per_dispatch()
            + self.shared_up.bytes_per_dispatch()
            + self.shared_down.bytes_per_dispatch()
            + self.shared_switch.bytes_per_dispatch();
        experts + dense
    }

    /// Área de ativações de um passo (`pairs` = `TOP_K` no decode).
    pub fn workspace(&self, arena: &mut Arena, pairs: usize) -> Result<MoeWorkspace> {
        MoeWorkspace::new(arena, pairs)
            .with_context(|| format!("{}: área de ativações do MoE", self.prefix))
    }

    /// Passo completo com roteamento próprio (o caminho de produção).
    pub fn decode(
        &self,
        rec: &mut Recorder<'_>,
        ws: &mut MoeWorkspace,
        x: &BufView,
        y: &BufView,
    ) -> Result<MoeStep> {
        self.check_views(ws, x, y)?;
        self.route(rec, ws, x)?;
        self.combine(rec, ws, x, y)?;
        Ok(MoeStep {
            dispatches: rec.stats().dispatches,
            command_buffers: rec.stats().command_buffers,
        })
    }

    /// Passo com roteamento **forçado** por índices de referência
    /// (`teacher-forcing`), como `MoeWeights::forward_forced`.
    ///
    /// `indices` vem na ordem de execução (ascendente por (probabilidade,
    /// índice) — a ordem do `argpartition` do MLX). `weights = None` renorma-
    /// liza as probabilidades do nosso próprio roteador sobre esses índices
    /// (exatamente o que o oráculo faz); `Some(w)` usa os pesos da referência
    /// e dispensa o roteador por completo.
    pub fn decode_forced(
        &self,
        rec: &mut Recorder<'_>,
        ws: &mut MoeWorkspace,
        x: &BufView,
        y: &BufView,
        indices: &[u32],
        weights: Option<&[f32]>,
    ) -> Result<MoeStep> {
        self.check_views(ws, x, y)?;
        ensure!(
            indices.len() == ws.pairs,
            "{}: roteamento forçado precisa de {} índices, vieram {}",
            self.prefix,
            ws.pairs,
            indices.len()
        );
        for &expert in indices {
            ensure!(
                usize::try_from(expert).is_ok_and(|expert| expert < NUM_EXPERTS),
                "{}: índice de expert {expert} fora de 0..{NUM_EXPERTS}",
                self.prefix
            );
        }
        match weights {
            None => {
                // Probs do nosso roteador (qmv + softmax) e normalização sobre
                // os índices forçados — o `forward_forced` do oráculo.
                self.router_probs(rec, ws, x)?;
                fill_indices(&mut ws.idx_asc, indices);
                // O kernel de normalização só lê `idx_asc`; `idx_desc` fica com
                // o inverso (a ordem descendente do mesmo conjunto), que é o que
                // o readback público mostraria.
                let mut reversed = indices.to_vec();
                reversed.reverse();
                fill_indices(&mut ws.idx_desc, &reversed);
                router_normalize(
                    rec,
                    &ws.probs,
                    &ws.idx_asc,
                    &ws.idx_desc,
                    &ws.w_asc,
                    &ws.w_desc,
                    NUM_EXPERTS,
                    TOP_K,
                )?;
            }
            Some(values) => {
                ensure!(
                    values.len() == ws.pairs,
                    "{}: {} pesos para {} slots",
                    self.prefix,
                    values.len(),
                    ws.pairs
                );
                for &weight in values {
                    ensure!(
                        weight.is_finite(),
                        "{}: peso de expert {weight} não é finito",
                        self.prefix
                    );
                }
                fill_indices(&mut ws.idx_asc, indices);
                let mut reversed = indices.to_vec();
                reversed.reverse();
                fill_indices(&mut ws.idx_desc, &reversed);
                ws.w_asc.fill_f32(values);
            }
        }
        self.combine(rec, ws, x, y)?;
        Ok(MoeStep {
            dispatches: rec.stats().dispatches,
            command_buffers: rec.stats().command_buffers,
        })
    }

    /// Roteador: `qmv` do `gate` + softmax preciso (saída bf16).
    fn router_probs(
        &self,
        rec: &mut Recorder<'_>,
        ws: &mut MoeWorkspace,
        x: &BufView,
    ) -> Result<()> {
        qmv(rec, &self.router, x, &ws.logits)?;
        router_softmax(rec, &ws.logits, &ws.probs, NUM_EXPERTS)?;
        Ok(())
    }

    /// Roteamento próprio: probs → top-8 → pesos normalizados.
    fn route(&self, rec: &mut Recorder<'_>, ws: &mut MoeWorkspace, x: &BufView) -> Result<()> {
        self.router_probs(rec, ws, x)?;
        router_topk(
            rec,
            &ws.probs,
            &ws.idx_desc,
            &ws.idx_asc,
            NUM_EXPERTS,
            TOP_K,
        )?;
        router_normalize(
            rec,
            &ws.probs,
            &ws.idx_asc,
            &ws.idx_desc,
            &ws.w_asc,
            &ws.w_desc,
            NUM_EXPERTS,
            TOP_K,
        )?;
        Ok(())
    }

    /// Experts roteados + shared expert, somando na ordem do oráculo.
    fn combine(
        &self,
        rec: &mut Recorder<'_>,
        ws: &mut MoeWorkspace,
        x: &BufView,
        y: &BufView,
    ) -> Result<()> {
        let pairs = ws.pairs;
        // 1. a linha do token replicada nos `pairs` pares (K do gate/up).
        repeat_row(rec, x, &ws.x_pairs, self.expert_gate.input, pairs)?;
        // 2. gate e up dos 8 experts selecionados (índices lidos do buffer GPU).
        gather_qmv(
            rec,
            &self.expert_gate,
            &ws.x_pairs,
            &ws.idx_asc,
            &ws.gate,
            pairs,
        )?;
        gather_qmv(
            rec,
            &self.expert_up,
            &ws.x_pairs,
            &ws.idx_asc,
            &ws.up,
            pairs,
        )?;
        // 3. swiglu bf16: `round_bf16(silu(gate) * up)` — dois produtos na
        //    referência, e é por isso que são dois kernels (silu e mul_rp).
        silu(rec, &ws.gate, &ws.gate)?;
        mul_rp(rec, &ws.gate, &ws.up, &ws.hidden)?;
        // 4. down dos experts: K = INTERMEDIATE, e a ativação já é [pairs, K].
        gather_qmv(
            rec,
            &self.expert_down,
            &ws.hidden,
            &ws.idx_asc,
            &ws.expert_out,
            pairs,
        )?;
        // 5. shared expert (q8) com gate sigmoidal.
        qmv(rec, &self.shared_gate, x, &ws.shared_gate)?;
        qmv(rec, &self.shared_up, x, &ws.shared_up)?;
        silu(rec, &ws.shared_gate, &ws.shared_gate)?;
        mul_rp(rec, &ws.shared_gate, &ws.shared_up, &ws.shared_hidden)?;
        qmv(rec, &self.shared_down, &ws.shared_hidden, &ws.shared_out)?;
        qmv(rec, &self.shared_switch, x, &ws.switch)?;
        sigmoid(rec, &ws.switch, &ws.gain)?;
        // 6. combine na ordem do MLX (soma sequencial em bf16 + shared no fim).
        moe_combine(
            rec,
            &ws.expert_out,
            &ws.w_asc,
            &ws.shared_out,
            &ws.gain,
            y,
            pairs,
            HIDDEN,
        )?;
        Ok(())
    }

    /// Conferências de forma antes de qualquer dispatch (nada de pânico depois).
    fn check_views(&self, ws: &MoeWorkspace, x: &BufView, y: &BufView) -> Result<()> {
        ensure!(
            ws.pairs == TOP_K,
            "{}: o passo de decode usa {TOP_K} slots, a área tem {}",
            self.prefix,
            ws.pairs
        );
        ensure!(
            x.elements() >= HIDDEN,
            "{}: entrada com {} elementos < {HIDDEN}",
            self.prefix,
            x.elements()
        );
        ensure!(
            y.len_bytes() >= HIDDEN * 4,
            "{}: saída de {} B não cabe {HIDDEN} f32",
            self.prefix,
            y.len_bytes()
        );
        ensure!(
            ws.x_pairs.elements() == ws.pairs * self.expert_gate.input
                && ws.gate.elements() == ws.pairs * INTERMEDIATE
                && ws.hidden.elements() == ws.pairs * INTERMEDIATE
                && ws.expert_out.elements() == ws.pairs * HIDDEN
                && ws.idx_asc.elements() == ws.pairs
                && ws.w_asc.elements() == ws.pairs,
            "{}: área de ativações incompatível com o bloco",
            self.prefix
        );
        Ok(())
    }
}

/// Contabilidade de um passo (leitura depois do `commit`, sem sincronizar).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeStep {
    /// Dispatches codificados desde o último `reset_stats` do `Recorder`.
    pub dispatches: usize,
    /// Command buffers codificados desde o último `reset_stats`.
    pub command_buffers: usize,
}

// ------------------------------------------------------------ área de ativações

/// Ativações de um passo do bloco MoE (uma linha, `pairs` experts).
#[derive(Debug)]
pub struct MoeWorkspace {
    pairs: usize,
    /// Logits do roteador `[NUM_EXPERTS]`.
    pub logits: BufView,
    /// Probabilidades do roteador `[NUM_EXPERTS]` (bf16).
    pub probs: BufView,
    /// Top-8 na ordem pública (probabilidade desc, empate pelo maior índice).
    pub idx_desc: BufView,
    /// Top-8 na ordem de execução (`argpartition`, ascendente).
    pub idx_asc: BufView,
    /// Pesos normalizados alinhados a `idx_desc`.
    pub w_desc: BufView,
    /// Pesos normalizados alinhados a `idx_asc` (a ordem da redução).
    pub w_asc: BufView,
    /// Linha de entrada replicada nos pares `[pairs, K_expert]`.
    pub x_pairs: BufView,
    /// Saída do `gate_proj` dos experts `[pairs, INTERMEDIATE]` (vira silu).
    pub gate: BufView,
    /// Saída do `up_proj` dos experts `[pairs, INTERMEDIATE]`.
    pub up: BufView,
    /// Saída do swiglu `[pairs, INTERMEDIATE]`.
    pub hidden: BufView,
    /// Saída do `down_proj` dos experts `[pairs, HIDDEN]`.
    pub expert_out: BufView,
    /// Shared expert: gate, up, swiglu e down.
    pub shared_gate: BufView,
    /// Shared expert: `up_proj`.
    pub shared_up: BufView,
    /// Shared expert: swiglu.
    pub shared_hidden: BufView,
    /// Shared expert: `down_proj`.
    pub shared_out: BufView,
    /// `shared_expert_gate · x` (um valor).
    pub switch: BufView,
    /// `sigmoid(switch)` (um valor).
    pub gain: BufView,
}

impl MoeWorkspace {
    /// Reserva a área de um passo com `pairs` pares (o decode usa `TOP_K`).
    pub fn new(arena: &mut Arena, pairs: usize) -> Result<Self> {
        ensure!(pairs > 0, "área do MoE precisa de ao menos um par");
        // `pairs * HIDDEN` (replicação e saída dos experts) é a maior visão.
        let capacity = pairs
            .checked_mul(HIDDEN)
            .ok_or_else(|| anyhow!("área do MoE estoura: {pairs} x {HIDDEN}"))?;
        let intermediate = pairs
            .checked_mul(INTERMEDIATE)
            .ok_or_else(|| anyhow!("área do MoE estoura: {pairs} x {INTERMEDIATE}"))?;
        ensure!(
            u32::try_from(pairs).is_ok()
                && u32::try_from(intermediate).is_ok()
                && u32::try_from(capacity).is_ok(),
            "área do MoE não cabe em u32"
        );
        Ok(Self {
            pairs,
            logits: arena.alloc_f32(NUM_EXPERTS)?,
            probs: arena.alloc_f32(NUM_EXPERTS)?,
            idx_desc: arena.alloc(pairs, ElementType::U32)?,
            idx_asc: arena.alloc(pairs, ElementType::U32)?,
            w_desc: arena.alloc_f32(pairs)?,
            w_asc: arena.alloc_f32(pairs)?,
            x_pairs: arena.alloc_f32(capacity)?,
            gate: arena.alloc_f32(intermediate)?,
            up: arena.alloc_f32(intermediate)?,
            hidden: arena.alloc_f32(intermediate)?,
            expert_out: arena.alloc_f32(capacity)?,
            shared_gate: arena.alloc_f32(INTERMEDIATE)?,
            shared_up: arena.alloc_f32(INTERMEDIATE)?,
            shared_hidden: arena.alloc_f32(INTERMEDIATE)?,
            shared_out: arena.alloc_f32(HIDDEN)?,
            switch: arena.alloc_f32(1)?,
            gain: arena.alloc_f32(1)?,
        })
    }

    /// Pares por passo.
    pub fn pairs(&self) -> usize {
        self.pairs
    }

    /// Roteamento decidido pelo passo (requer o command buffer já comitado).
    ///
    /// Só tem sentido depois de [`MoeBlock::decode`] ou de
    /// [`MoeBlock::decode_forced`] com `weights = None`: o caminho com pesos
    /// explícitos não codifica o roteador, e as visões ficam com o valor do
    /// passo anterior.
    pub fn routing(&self) -> MoeRouting {
        MoeRouting {
            topk_idx: self.idx_desc.as_u32().to_vec(),
            topk_probs: self.w_desc.as_f32().to_vec(),
            execution_idx: self.idx_asc.as_u32().to_vec(),
            execution_weights: self.w_asc.as_f32().to_vec(),
        }
    }
}

/// Roteamento lido da GPU (equivalente a `model::moe_block::MoeRouting`).
#[derive(Debug, Clone, PartialEq)]
pub struct MoeRouting {
    /// Índices na ordem pública (probabilidade desc, empate pelo maior índice).
    pub topk_idx: Vec<u32>,
    /// Pesos normalizados alinhados a `topk_idx`.
    pub topk_probs: Vec<f32>,
    /// Índices na ordem de execução (`argpartition`).
    pub execution_idx: Vec<u32>,
    /// Pesos normalizados alinhados a `execution_idx`.
    pub execution_weights: Vec<f32>,
}

// ------------------------------------------------------------------ kernels

fn repeat_key() -> PipelineKey {
    PipelineKey::new(KERNEL_REPEAT_ROW)
}

fn combine_key() -> PipelineKey {
    PipelineKey::new(KERNEL_COMBINE)
}

fn linear_shape(elements: usize) -> DispatchShape {
    DispatchShape::linear(elements.div_ceil(MOE_THREADS), MOE_THREADS)
}

/// `y[pair * k + j] = round_bf16(x[j])` (réplica da linha do token).
pub fn repeat_row(
    rec: &mut Recorder<'_>,
    x: &BufView,
    y: &BufView,
    width: usize,
    pairs: usize,
) -> Result<()> {
    ensure!(
        width > 0 && pairs > 0,
        "repeat_row: width/pairs devem ser > 0"
    );
    ensure!(
        x.elements() >= width,
        "repeat_row: entrada com {} elementos < {width}",
        x.elements()
    );
    let total = pairs
        .checked_mul(width)
        .ok_or_else(|| anyhow!("repeat_row: {pairs} x {width} estoura"))?;
    ensure!(
        y.len_bytes() >= total * 4,
        "repeat_row: saída de {} B não cabe {total} f32",
        y.len_bytes()
    );
    ensure!(
        u32::try_from(width).is_ok() && u32::try_from(pairs).is_ok(),
        "repeat_row: {pairs} x {width} não cabe em u32"
    );
    ensure!(
        x.offset().is_multiple_of(4) && y.offset().is_multiple_of(4),
        "repeat_row: visões desalinhadas (x+{}, y+{})",
        x.offset(),
        y.offset()
    );
    rec.dispatch(
        &repeat_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[width as u32, pairs as u32],
        2,
        linear_shape(total),
    )
}

/// Combine do bloco: soma ponderada dos experts + shared expert.
pub fn moe_combine(
    rec: &mut Recorder<'_>,
    experts: &BufView,
    weights: &BufView,
    shared: &BufView,
    gain: &BufView,
    y: &BufView,
    slots: usize,
    hidden: usize,
) -> Result<()> {
    ensure!(
        slots > 0 && hidden > 0,
        "moe_combine: slots/hidden devem ser > 0"
    );
    ensure!(
        experts.elements() == slots * hidden,
        "moe_combine: experts com {} elementos != {slots} x {hidden}",
        experts.elements()
    );
    ensure!(
        weights.elements() >= slots,
        "moe_combine: weights com {} elementos < {slots}",
        weights.elements()
    );
    ensure!(
        shared.elements() >= hidden && gain.elements() >= 1,
        "moe_combine: shared={} (min {hidden}) gain={} (min 1)",
        shared.elements(),
        gain.elements()
    );
    ensure!(
        y.len_bytes() >= hidden * 4,
        "moe_combine: saída de {} B não cabe {hidden} f32",
        y.len_bytes()
    );
    ensure!(
        u32::try_from(slots).is_ok() && u32::try_from(hidden).is_ok(),
        "moe_combine: {slots} x {hidden} não cabe em u32"
    );
    for (view, label) in [
        (&experts, "experts"),
        (&weights, "weights"),
        (&shared, "shared"),
        (&gain, "gain"),
        (&y, "y"),
    ] {
        ensure!(
            view.offset() % 4 == 0,
            "moe_combine: vista {label} desalinhada (+{})",
            view.offset()
        );
    }
    rec.dispatch(
        &combine_key(),
        &[
            (experts.buffer(), experts.offset()),
            (weights.buffer(), weights.offset()),
            (shared.buffer(), shared.offset()),
            (gain.buffer(), gain.offset()),
            (y.buffer(), y.offset()),
        ],
        &[slots as u32, hidden as u32],
        5,
        linear_shape(hidden),
    )
}

// -------------------------------------------------------- biblioteca combinada

/// Identificadores de escopo de arquivo de cada região (helpers `inline` e
/// constantes). Sem o rename, concatenar as quatro regiões numa única
/// MTLLibrary seria erro de redefinição — `round_to_bf16` e `bf16_element`
/// existem em mais de uma fatia, e `SIMD_WIDTH`/`ROWS_PER_THREADGROUP` também.
const KQMV_FILE_SCOPE: &[&str] = &[
    "SIMD_WIDTH",
    "NUM_SIMDGROUPS",
    "RESULTS_PER_SIMDGROUP",
    "ROWS_PER_THREADGROUP",
    "round_to_bf16",
    "bf16_element",
    "nibble_at",
    "word_half",
    "load_qmv_x",
    "load_qmv_x_safe",
    "qdot_full",
    "qdot_partial",
];

const KGATHER_FILE_SCOPE: &[&str] = &[
    "SIMD_WIDTH",
    "NUM_SIMDGROUPS_PER_TG",
    "RESULTS_PER_SIMDGROUP",
    "ROWS_PER_THREADGROUP",
    "round_to_bf16",
    "bf16_element",
    "nibble_at",
    "word_half",
    "load_qmv_x",
    "load_qmv_x_safe",
    "qdot_full",
    "qdot_partial",
    "TOPK_EXPERTS",
];

const KELEM_FILE_SCOPE: &[&str] = &[
    "ELEM_THREADS",
    "bf16_element",
    "round_bf16_f32",
    "sigmoid_bf16_f32",
    "sigmoid_compiled_f32",
];

/// Fonte MSL combinado dos kernels que um passo do bloco codifica: V1 (`qmv`),
/// V2a (roteador e `gather_qmv`), V3 (elementwise) e V2b (réplica e combine).
///
/// Um `PipelineCache` compila **uma** MTLLibrary, então o motor (V9) precisa
/// desta função em vez de quatro caches separados. O rename é mecânico sobre o
/// texto (definição e usos) e não muda semântica; nenhum arquivo de outra fatia
/// é alterado. Até que os helpers comuns sejam consolidados num arquivo só
/// (sugestão ao coordenador), este é o caminho.
pub fn kernel_source() -> String {
    let regions: [(&str, &str, &[&str]); 4] = [
        ("kqmv", crate::k_qmv::KERNEL_SOURCE, KQMV_FILE_SCOPE),
        (
            "kgather",
            crate::k_gather::KERNEL_SOURCE,
            KGATHER_FILE_SCOPE,
        ),
        ("kelem", crate::k_elem::KERNEL_SOURCE, KELEM_FILE_SCOPE),
        // `blk_moe.metal` já usa prefixos `moe_`: nada a renomear.
        ("blkmoe", KERNEL_SOURCE, &[]),
    ];
    let mut source = String::with_capacity(192 * 1024);
    source.push_str(
        "// Biblioteca combinada do bloco MoE: V1 (qmv) + V2a (roteador, gather) + V3 (elementwise) + V2b (réplica, combine).\n",
    );
    source.push_str("// Identificadores de escopo de arquivo renomeados por região para não haver redefinição.\n");
    for (label, text, names) in regions {
        for name in names {
            source.push_str(&format!("#define {name} {label}_{name}\n"));
        }
        source.push_str(text);
        source.push('\n');
        for name in names {
            source.push_str(&format!("#undef {name}\n"));
        }
    }
    source
}

/// `PipelineCache` combinado (V1 + V2a + V3 + V2b) para o bloco.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

// ------------------------------------------------------------------- testes

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_the_cpu_oracle() {
        assert_eq!(NUM_EXPERTS, 256);
        assert_eq!(TOP_K, 8);
        assert_eq!(HIDDEN, 2048);
        assert_eq!(INTERMEDIATE, 512);
    }

    #[test]
    fn kernel_source_has_both_kernels() {
        for kernel in [KERNEL_REPEAT_ROW, KERNEL_COMBINE] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        assert!(KERNEL_SOURCE.contains("moe_round_bf16_f32"));
        // Nome único: nenhuma *definição* de helper das outras fatias aqui (o
        // nome aparece em comentários, e é isso que este teste não pode olhar).
        for foreign in ["round_to_bf16", "round_bf16_f32", "bf16_element"] {
            assert!(
                !KERNEL_SOURCE.contains(&format!("float {foreign}(")),
                "definição de {foreign} não deveria existir em blk_moe.metal"
            );
        }
    }

    #[test]
    fn combined_source_renames_every_file_scope_identifier() {
        let source = kernel_source();
        // Cada região aparece exatamente uma vez, com um rename em volta.
        for (label, text) in [
            ("kqmv", crate::k_qmv::KERNEL_SOURCE),
            ("kgather", crate::k_gather::KERNEL_SOURCE),
            ("kelem", crate::k_elem::KERNEL_SOURCE),
            ("blkmoe", KERNEL_SOURCE),
        ] {
            assert_eq!(
                source.matches(text).count(),
                1,
                "região {label} deveria aparecer exatamente uma vez"
            );
        }
        let renames = KQMV_FILE_SCOPE.len() + KGATHER_FILE_SCOPE.len() + KELEM_FILE_SCOPE.len();
        assert_eq!(
            source.matches("#define ").count(),
            renames,
            "cada identificador de escopo de arquivo deveria ser renomeado uma vez"
        );
        assert_eq!(source.matches("#undef ").count(), renames);
        for name in KQMV_FILE_SCOPE {
            assert!(source.contains(&format!("#define {name} kqmv_{name}\n")));
            assert!(source.contains(&format!("#undef {name}\n")));
        }
        for name in KGATHER_FILE_SCOPE {
            assert!(source.contains(&format!("#define {name} kgather_{name}\n")));
        }
        for name in KELEM_FILE_SCOPE {
            assert!(source.contains(&format!("#define {name} kelem_{name}\n")));
        }
        // As quatro regiões estão lá, uma vez cada.
        assert!(source.contains(crate::k_qmv::KERNEL_SOURCE));
        assert!(source.contains(crate::k_gather::KERNEL_SOURCE));
        assert!(source.contains(crate::k_elem::KERNEL_SOURCE));
        assert!(source.contains(KERNEL_SOURCE));
    }

    #[test]
    fn every_kernel_name_is_unique_across_regions() {
        let names = [
            "k_qmv_fast_q4",
            "k_qmv_fast_q8",
            "k_qmv_slow_q4",
            "k_qmv_slow_q8",
            "k_router_softmax",
            "k_router_topk",
            "k_router_norm",
            "k_gather_fast_q4",
            "k_gather_slow_q8",
            "k_round_bf16",
            "k_add_rp",
            "k_mul_rp",
            "k_sigmoid_bf16",
            "k_sigmoid_compiled",
            "k_silu_compiled",
            "k_rms_norm_row",
            "k_mean_streams",
            "k_embed_rows",
            "k_tile_embed",
            "k_moe_repeat_row",
            "k_moe_combine",
        ];
        let source = kernel_source();
        for name in names {
            assert_eq!(
                source.matches(&format!("kernel void {name}(")).count(),
                1,
                "kernel {name} deveria aparecer exatamente uma vez"
            );
        }
    }

    #[test]
    fn dispatch_count_documents_the_composition() {
        // roteador (qmv + softmax + topk + norm) + repeat + 3 gathers + 2 swiglu
        // (2 kernels cada) + 5 qmv do shared/sigmoid + combine.
        assert_eq!(DISPATCHES_PER_STEP, 18);
    }

    #[test]
    fn grids_cover_every_element() {
        // Combine: um thread por coluna da largura oculta (a grade cobre
        // exatamente `hidden` threads, sem sobra nem falta).
        let combine = linear_shape(HIDDEN);
        assert_eq!(
            combine.threadgroups.width * combine.threads_per_threadgroup.width,
            HIDDEN
        );
        assert_eq!(combine.threads_per_threadgroup.width, MOE_THREADS);
        // Réplica: um thread por elemento replicado (`pairs` x K).
        let repeat = linear_shape(TOP_K * HIDDEN);
        assert_eq!(
            repeat.threadgroups.width * repeat.threads_per_threadgroup.width,
            TOP_K * HIDDEN
        );
    }
}
