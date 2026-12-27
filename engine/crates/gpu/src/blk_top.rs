//! V4b — topo do modelo na GPU: mixer final, `lm_head` q8 e argmax.
//! Owner: V4b (plano V1 §3).
//!
//! O caminho do oráculo `model::top_head::top_mixer` +
//! `lm_head_with_precision` (`Precision::Bf16Emu`) e o argmax do
//! `greedy_token` dos testes S8 (empate pelo **índice menor**):
//!
//! ```text
//! mixed  = top_mixer(layer_39_out)   [8192 -> 2048]   cadeia do HcBlock
//! logits = lm_head(mixed)            [2048 -> 248320] q8/g64, despacho do MLX
//! token  = argmax(logits)            redução determinística em 2 passadas
//! ```
//!
//! O mixer é a **mesma** cadeia do `hc_read` sem o ramo do inject
//! ([`crate::blk_hc::HcBlock::read_mixed_only`]) — os pesos vivem em
//! `language_model.model.hyper_connection_mixer`.
//!
//! Dependência: `blk_top` importa `HcBlock`/`HcWorkspace` da camada inferior
//! `blk_hc` para o caminho do mixer (sem inject). Esta é uma dependência de baixo para
//! cima: bloco não importa da estratégia de topo.
//!
//! O `lm_head` segue o despacho do `quantized_matmul` do MLX 0.32.2
//! (`mlx_emu::qk::batch_limit`): `qmv`/`qmv_fast` com M = 1 (V1), `qmv_wide`
//! para 2 <= M < VL (V8a) e `qmm` para M >= VL. A forma `qmm` reusada aqui é a
//! referência da V7 (`k_attn::qmm_batched`, um thread por saída); o `qmm`
//! tilado é da V8b e substituirá o despacho sem mudar a aritmética.
//!
//! O argmax roda **na GPU** (proibição expressa da fatia: nada de ler os
//! logits na CPU para achar o maior). Duas passagens determinísticas, sem
//! atômicas, devolvem 4 bytes por linha ao host — o token — mais o valor do
//! máximo (útil para margens e para o `verify` da V15). O comparador é uma
//! ordem total (valor decrescente, índice crescente), então o resultado não
//! depende da ordem de agendamento e o empate resolve pelo índice menor.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2_metal::MTLSize;

use crate::arena::{Arena, BufView};
use crate::blk_hc::{HcBlock, HcWorkspace};
use crate::k_attn::{self, qmm_batched};
use crate::k_qmv::{self, Qmat};
use crate::k_qmv_wide;
use crate::pack::GpuPack;

/// MSL próprio desta fatia (argmax).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/blk_top.metal");

pub const KERNEL_ARGMAX_BLOCK: &str = "k_argmax_block";
pub const KERNEL_ARGMAX_REDUCE: &str = "k_argmax_reduce";
pub const KERNEL_TOPK_BLOCK: &str = "k_topk_block";
pub const KERNEL_TOPK_REDUCE: &str = "k_topk_reduce";
/// Máximo de `K` suportado pelos kernels de top-k desta fatia.
pub const MAX_TOPK: usize = 64;

/// Base do mixer final no pack.
pub const MIXER_BASE: &str = "language_model.model.hyper_connection_mixer";
/// Base do `lm_head` no pack (q8, grupo 64, vocabulário do tronco).
pub const LM_HEAD_BASE: &str = "language_model.lm_head";
/// Grupo de quantização do `lm_head` (`top_head.rs:166`).
pub const LM_HEAD_GROUP_SIZE: usize = 64;
/// Bits do `lm_head` (validado em [`TopHead::open`], como no oráculo).
pub const LM_HEAD_BITS: u8 = 8;

/// Threads por threadgroup das duas passagens do argmax.
pub const ARGMAX_THREADS: usize = 256;
/// Elementos por thread na passagem 1 (`CHUNK = THREADS * PER_THREAD`).
pub const ARGMAX_PER_THREAD: usize = 32;
/// Elementos por threadgroup na passagem 1.
pub const ARGMAX_CHUNK: usize = ARGMAX_THREADS * ARGMAX_PER_THREAD;
/// Máximo de candidatos por linha na passagem 2 (array de threadgroup).
pub const ARGMAX_MAX_CHUNKS: usize = 256;

/// Candidatos que a passagem 1 produz para `vocab` logits.
pub fn argmax_chunks(vocab: usize) -> usize {
    ensure_vocab(vocab);
    vocab.div_ceil(ARGMAX_CHUNK)
}

fn ensure_vocab(vocab: usize) {
    assert!(vocab > 0, "argmax: vocabulário vazio");
}

pub fn argmax_block_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ARGMAX_BLOCK)
}
pub fn argmax_reduce_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ARGMAX_REDUCE)
}
pub fn topk_block_key() -> PipelineKey {
    PipelineKey::new(KERNEL_TOPK_BLOCK)
}
pub fn topk_reduce_key() -> PipelineKey {
    PipelineKey::new(KERNEL_TOPK_REDUCE)
}

/// Scratch do argmax: `chunks` candidatos (valor f32 + índice u32) por linha.
#[derive(Debug, Clone)]
pub struct ArgmaxScratch {
    capacity: usize,
    chunks: usize,
    vocab: usize,
    cand_val: BufView,
    cand_idx: BufView,
}

impl ArgmaxScratch {
    /// Aloca o scratch para `capacity` linhas de `vocab` logits.
    pub fn new(arena: &mut Arena, capacity: usize, vocab: usize) -> Result<Self> {
        ensure!(capacity >= 1, "ArgmaxScratch: capacity deve ser >= 1");
        let chunks = argmax_chunks(vocab);
        ensure!(
            chunks <= ARGMAX_MAX_CHUNKS,
            "ArgmaxScratch: vocab {vocab} exige {chunks} candidatos, acima do \
             limite {ARGMAX_MAX_CHUNKS} do kernel"
        );
        Ok(Self {
            capacity,
            chunks,
            vocab,
            cand_val: arena.alloc_f32(capacity * chunks)?,
            cand_idx: arena.alloc(capacity * chunks, crate::arena::ElementType::U32)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn chunks(&self) -> usize {
        self.chunks
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
}

/// Argmax determinístico em duas passagens sobre `logits` `[rows, vocab]`.
///
/// Escreve `tokens[row]` (u32) e `max_val[row]` (f32). `scratch` tem de ter
/// sido alocado para o mesmo `vocab`.
pub fn argmax(
    rec: &mut Recorder<'_>,
    logits: &BufView,
    scratch: &ArgmaxScratch,
    tokens: &BufView,
    max_val: &BufView,
    vocab: usize,
    rows: usize,
) -> Result<()> {
    ensure!(rows >= 1, "argmax: rows deve ser >= 1");
    let chunks = argmax_chunks(vocab);
    ensure!(
        scratch.chunks() == chunks && scratch.vocab() == vocab,
        "argmax: scratch tem {} chunks/vocab {}, esperado {}/{}",
        scratch.chunks(),
        scratch.vocab(),
        chunks,
        vocab
    );
    ensure!(
        logits.elements() == rows * vocab,
        "argmax: logits com {} elementos, esperado {} x {vocab}",
        logits.elements(),
        rows
    );
    ensure!(
        tokens.elements() == rows && max_val.elements() == rows,
        "argmax: tokens/max_val com {}/{} elementos, esperado {rows}",
        tokens.elements(),
        max_val.elements()
    );
    // Passagem 1: um threadgroup por (linha, pedaço).
    rec.dispatch(
        &argmax_block_key(),
        &[
            (logits.buffer(), logits.offset()),
            (scratch.cand_val.buffer(), scratch.cand_val.offset()),
            (scratch.cand_idx.buffer(), scratch.cand_idx.offset()),
        ],
        &[vocab as u32, chunks as u32],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: chunks,
                height: rows,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: ARGMAX_THREADS,
                height: 1,
                depth: 1,
            },
        },
    )?;
    rec.memory_barrier()?;
    // Passagem 2: um threadgroup por linha.
    rec.dispatch(
        &argmax_reduce_key(),
        &[
            (scratch.cand_val.buffer(), scratch.cand_val.offset()),
            (scratch.cand_idx.buffer(), scratch.cand_idx.offset()),
            (tokens.buffer(), tokens.offset()),
            (max_val.buffer(), max_val.offset()),
        ],
        &[chunks as u32],
        4,
        DispatchShape::linear(rows, ARGMAX_THREADS),
    )
}

/// Scratch do top-k: `chunks * k` candidatos (valor f32 + índice u32) por linha.
#[derive(Debug, Clone)]
pub struct TopkScratch {
    capacity: usize,
    chunks: usize,
    vocab: usize,
    k: usize,
    cand_val: BufView,
    cand_idx: BufView,
}

impl TopkScratch {
    /// Aloca o scratch para `capacity` linhas de `vocab` logits, com `k`
    /// candidatos por pedaço.
    pub fn new(arena: &mut Arena, capacity: usize, vocab: usize, k: usize) -> Result<Self> {
        ensure!(capacity >= 1, "TopkScratch: capacity deve ser >= 1");
        ensure!(
            (1..=MAX_TOPK).contains(&k),
            "TopkScratch: k={k} fora de 1..={MAX_TOPK}"
        );
        let chunks = argmax_chunks(vocab);
        ensure!(
            chunks <= ARGMAX_MAX_CHUNKS,
            "TopkScratch: vocab {vocab} exige {chunks} candidatos, acima do \
             limite {ARGMAX_MAX_CHUNKS} do kernel"
        );
        Ok(Self {
            capacity,
            chunks,
            vocab,
            k,
            cand_val: arena.alloc_f32(capacity * chunks * k)?,
            cand_idx: arena.alloc(capacity * chunks * k, crate::arena::ElementType::U32)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn chunks(&self) -> usize {
        self.chunks
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn k(&self) -> usize {
        self.k
    }
}

/// Top-K determinístico em duas passagens sobre `logits` `[rows, vocab]`.
///
/// Escreve `out_vals[row, k]` (f32) e `out_idxs[row, k]` (u32), ordenados de
/// forma decrescente (valor maior vence; no empate, índice menor vence). NaN é
/// tratado como `-INFINITY`. Posições além de `vocab` (quando `k > vocab`)
/// recebem o sentinela `(-INFINITY, 0xFFFFFFFF)`. `scratch` tem de ter sido
/// alocado para o mesmo `vocab` e `k`.
pub fn topk_rows(
    rec: &mut Recorder<'_>,
    logits: &BufView,
    scratch: &TopkScratch,
    out_vals: &BufView,
    out_idxs: &BufView,
    vocab: usize,
    rows: usize,
    k: usize,
) -> Result<()> {
    ensure!(rows >= 1, "topk: rows deve ser >= 1");
    ensure!(
        (1..=MAX_TOPK).contains(&k),
        "topk: k={k} fora de 1..={MAX_TOPK}"
    );
    let chunks = argmax_chunks(vocab);
    ensure!(
        scratch.chunks() == chunks && scratch.vocab() == vocab && scratch.k() == k,
        "topk: scratch com chunks={}/vocab={}/k={}, esperado {}/{}/{}",
        scratch.chunks(),
        scratch.vocab(),
        scratch.k(),
        chunks,
        vocab,
        k
    );
    ensure!(
        rows <= scratch.capacity(),
        "topk: rows={rows} acima da capacity={}",
        scratch.capacity()
    );
    ensure!(
        logits.elements() == rows * vocab,
        "topk: logits com {} elementos, esperado {} x {vocab}",
        logits.elements(),
        rows
    );
    ensure!(
        out_vals.elements() == rows * k && out_idxs.elements() == rows * k,
        "topk: out_vals/out_idxs com {}/{} elementos, esperado {} x {k}",
        out_vals.elements(),
        out_idxs.elements(),
        rows
    );
    // Passagem 1: um threadgroup por (linha, pedaço), K iterações de argmax.
    rec.dispatch(
        &topk_block_key(),
        &[
            (logits.buffer(), logits.offset()),
            (scratch.cand_val.buffer(), scratch.cand_val.offset()),
            (scratch.cand_idx.buffer(), scratch.cand_idx.offset()),
        ],
        &[vocab as u32, chunks as u32, k as u32],
        3,
        DispatchShape {
            threadgroups: MTLSize {
                width: chunks,
                height: rows,
                depth: 1,
            },
            threads_per_threadgroup: MTLSize {
                width: ARGMAX_THREADS,
                height: 1,
                depth: 1,
            },
        },
    )?;
    if rec.dispatch_type() == objc2_metal::MTLDispatchType::Concurrent {
        rec.memory_barrier()?;
    }
    // Passagem 2: um threadgroup por linha reduz `chunks * k` candidatos.
    let cand_count = chunks * k;
    rec.dispatch(
        &topk_reduce_key(),
        &[
            (scratch.cand_val.buffer(), scratch.cand_val.offset()),
            (scratch.cand_idx.buffer(), scratch.cand_idx.offset()),
            (out_vals.buffer(), out_vals.offset()),
            (out_idxs.buffer(), out_idxs.offset()),
        ],
        &[cand_count as u32, k as u32],
        4,
        DispatchShape::linear(rows, ARGMAX_THREADS),
    )
}

/// Cabeça do topo: mixer (opcional, HC) + `lm_head` (+ argmax).
#[derive(Debug, Clone)]
pub struct TopHead {
    mixer: Option<HcBlock>,
    lm_head: Qmat,
    hidden: usize,
}

impl TopHead {
    /// Abre o mixer final e o `lm_head` compartilhado do tronco.
    /// Tolerante a modelos sem hyper_connection_mixer (HF) e com lm_head denso.
    pub fn open(pack: &GpuPack) -> Result<Self> {
        let mixer = if pack
            .tensor(&format!("{MIXER_BASE}.hc_norm.weight"))
            .is_some()
        {
            Some(
                HcBlock::open(pack, MIXER_BASE, false)
                    .with_context(|| format!("{MIXER_BASE}: mixer do topo"))?,
            )
        } else {
            None
        };
        let lm_head = Qmat::open(pack, LM_HEAD_BASE, LM_HEAD_GROUP_SIZE)
            .with_context(|| format!("{LM_HEAD_BASE}: matriz quantizada/densa inválida"))?;
        let hidden = mixer.as_ref().map(|m| m.hidden()).unwrap_or(lm_head.input);
        if let Some(mixer) = mixer.as_ref() {
            ensure!(
                lm_head.input == mixer.hidden(),
                "{LM_HEAD_BASE}: lm_head input {} difere da saída do mixer {}",
                lm_head.input,
                mixer.hidden()
            );
        }
        // Mantém o caminho MTPLX estritamente validado.
        if mixer.is_some() {
            ensure!(
                lm_head.bits == LM_HEAD_BITS && lm_head.group_size == LM_HEAD_GROUP_SIZE,
                "{LM_HEAD_BASE}: bits={} gs={}; esperado {LM_HEAD_BITS}, {LM_HEAD_GROUP_SIZE}",
                lm_head.bits,
                lm_head.group_size
            );
        }
        Ok(Self {
            mixer,
            lm_head,
            hidden,
        })
    }

    /// Mixer final (acesso direto, para testes e para o motor).
    pub fn mixer(&self) -> Option<&HcBlock> {
        self.mixer.as_ref()
    }

    /// `lm_head` q8 do tronco (acesso direto).
    pub fn lm_head(&self) -> &Qmat {
        &self.lm_head
    }

    /// Vocabulário (linhas do `lm_head`).
    pub fn vocab(&self) -> usize {
        self.lm_head.out
    }

    /// `top_mixer`: `[rows, 8192] -> [rows, 2048]` (ou no-op quando sem HC).
    pub fn top_mixer(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        ws: &HcWorkspace,
        mixed: &BufView,
        rows: usize,
    ) -> Result<()> {
        if let Some(mixer) = self.mixer.as_ref() {
            mixer.read_mixed_only(rec, hyper, ws, mixed, rows)
        } else {
            ensure!(
                hyper.elements() == rows * self.hidden && mixed.elements() == rows * self.hidden,
                "top_mixer(no-hc): hyper/mixed shape mismatch (hyper={}, mixed={}, rows={}, hidden={})",
                hyper.elements(),
                mixed.elements(),
                rows,
                self.hidden
            );
            // No HC mixer: caller should pass hyper as logits input; copy not available here.
            // Use hyper directly by requiring same buffer/offset in step().
            Ok(())
        }
    }

    /// `lm_head` no despacho do MLX por número de linhas: `qmv` (M = 1),
    /// `qmv_wide` (2 <= M < VL) e `qmm` (M >= VL, forma de referência da V7
    /// até o `qmm` tilado da V8b).
    pub fn logits(
        &self,
        rec: &mut Recorder<'_>,
        x: &BufView,
        y: &BufView,
        rows: usize,
    ) -> Result<()> {
        ensure!(rows >= 1, "{}: lm_head exige rows >= 1", LM_HEAD_BASE);
        ensure!(
            x.elements() == rows * self.lm_head.input && y.elements() == rows * self.lm_head.out,
            "{}: x/y com {}/{} elementos, esperado {}/{} para rows={rows}",
            LM_HEAD_BASE,
            x.elements(),
            y.elements(),
            rows * self.lm_head.input,
            rows * self.lm_head.out
        );
        let limit = k_qmv_wide::batch_limit(self.lm_head.input, self.lm_head.out);
        if rows == 1 {
            k_qmv::qmv(rec, &self.lm_head, x, y)
        } else if rows < limit {
            k_qmv_wide::qmv_wide(rec, &self.lm_head, x, y, rows)
        } else {
            qmm_batched(rec, &self.lm_head, x, y, rows)
        }
    }

    /// Nome do kernel que [`Self::logits`] escolheria para `rows` (documentação
    /// e teste).
    pub fn logits_kernel_name(&self, rows: usize) -> &'static str {
        let limit = k_qmv_wide::batch_limit(self.lm_head.input, self.lm_head.out);
        if rows == 1 {
            self.lm_head.kernel_name()
        } else if rows < limit {
            k_qmv_wide::kernel_name(self.lm_head.bits, rows)
        } else {
            k_attn::KERNEL_QSA_QMM
        }
    }

    /// Argmax dos logits deste modelo (atalho para [`argmax`]).
    pub fn argmax(
        &self,
        rec: &mut Recorder<'_>,
        logits: &BufView,
        scratch: &ArgmaxScratch,
        tokens: &BufView,
        max_val: &BufView,
        rows: usize,
    ) -> Result<()> {
        argmax(rec, logits, scratch, tokens, max_val, self.vocab(), rows)
    }

    /// Um passo do topo inteiro (decode M = 1 ou lote): mixer -> lm_head ->
    /// argmax, tudo num único command buffer.
    pub fn step(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        ws: &HcWorkspace,
        out: &TopOutputs,
        scratch: &ArgmaxScratch,
        rows: usize,
    ) -> Result<()> {
        let mixed_in = if self.mixer.is_some() {
            self.top_mixer(rec, hyper, ws, &out.mixed, rows)?;
            &out.mixed
        } else {
            // No HC mixer: assume hyper already holds [rows, hidden] logits input.
            hyper
        };
        self.logits(rec, mixed_in, &out.logits, rows)?;
        self.argmax(rec, &out.logits, scratch, &out.tokens, &out.max_val, rows)
    }
}

/// Saídas de um passo do topo: `mixed` `[capacity, 2048]`, `logits`
/// `[capacity, vocab]`, `tokens`/`max_val` `[capacity]`.
#[derive(Debug, Clone)]
pub struct TopOutputs {
    pub mixed: BufView,
    pub logits: BufView,
    pub tokens: BufView,
    pub max_val: BufView,
}

impl TopOutputs {
    pub fn new(arena: &mut Arena, capacity: usize, hidden: usize, vocab: usize) -> Result<Self> {
        ensure!(
            capacity >= 1 && hidden >= 1 && vocab >= 1,
            "TopOutputs: geometria degenerada"
        );
        Ok(Self {
            mixed: arena.alloc_f32(capacity * hidden)?,
            logits: arena.alloc_f32(capacity * vocab)?,
            tokens: arena.alloc(capacity, crate::arena::ElementType::U32)?,
            max_val: arena.alloc_f32(capacity)?,
        })
    }
}

/// Biblioteca MSL combinada dos kernels que [`TopHead`] codifica: V3 (normas,
/// sigmoid, `mul_rp`, `mean_streams`), V4a (matmuls densos do mixer), V4b
/// (`k_hc_*` + argmax), V1 (`qmv`), V8a (`qmv_wide`) e V7 (`qmm` de referência
/// para o lote). Mesmo shim de rename de `blk_qsa::kernel_source`.
pub fn kernel_source() -> String {
    let regions: [(&str, &str); 7] = [
        ("ve3b", crate::k_elem::KERNEL_SOURCE),
        ("v4a", crate::k_dense::KERNEL_SOURCE),
        ("v4bhc", crate::blk_hc::KERNEL_SOURCE),
        ("v1", crate::k_qmv::KERNEL_SOURCE),
        ("v8a", crate::k_qmv_wide::KERNEL_SOURCE),
        ("v7", k_attn::KERNEL_SOURCE),
        ("v4btop", KERNEL_SOURCE),
    ];
    let mut source = String::with_capacity(192 * 1024);
    source.push_str(
        "// Biblioteca combinada do topo: V3 + V4a + V4b (HC/argmax) + V1 + V8a + V7 (qmm de referência).\n",
    );
    source.push_str("// `bf16_element` é renomeado por região para evitar a redefinição entre fontes de fatias irmãs.\n");
    for (label, text) in regions {
        source.push_str(&format!("#define bf16_element {label}_bf16_element\n"));
        source.push_str(text);
        source.push_str("\n#undef bf16_element\n");
    }
    source
}

/// `PipelineCache` combinado do topo.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_chunks_cover_the_vocabulary() {
        assert_eq!(argmax_chunks(1), 1);
        assert_eq!(argmax_chunks(ARGMAX_CHUNK), 1);
        assert_eq!(argmax_chunks(ARGMAX_CHUNK + 1), 2);
        assert_eq!(argmax_chunks(248_320), 31);
        assert_eq!(argmax_chunks(256 * ARGMAX_CHUNK), ARGMAX_MAX_CHUNKS);
        assert_eq!(ARGMAX_THREADS % 32, 0);
        assert_eq!(ARGMAX_CHUNK, 8192);
    }

    #[test]
    fn kernel_sources_are_embedded() {
        for kernel in [
            KERNEL_ARGMAX_BLOCK,
            KERNEL_ARGMAX_REDUCE,
            KERNEL_TOPK_BLOCK,
            KERNEL_TOPK_REDUCE,
        ] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
        assert!(!KERNEL_SOURCE.contains("atomic"));
    }

    #[test]
    fn combined_source_has_every_kernel_exactly_once() {
        let source = kernel_source();
        // Kernels declarados literalmente: a forma `kernel void NAME(` isola a
        // declaração dos comentários. Os instanciados por macro da V8a não têm
        // essa forma — o nome aparece uma única vez na invocação da macro.
        for kernel in [
            KERNEL_ARGMAX_BLOCK,
            KERNEL_ARGMAX_REDUCE,
            KERNEL_TOPK_BLOCK,
            KERNEL_TOPK_REDUCE,
            crate::blk_hc::KERNEL_WRITE,
            crate::blk_hc::KERNEL_DOWN_SILU,
            crate::blk_hc::KERNEL_SIGMOID,
            k_qmv::KERNEL_FAST_Q8,
            k_qmv::KERNEL_SLOW_Q8,
            k_attn::KERNEL_QSA_QMM,
            crate::k_elem::KERNEL_MEAN_STREAMS,
        ] {
            assert!(
                source.contains(kernel),
                "kernel {kernel} ausente do combinado"
            );
            assert_eq!(
                source.matches(&format!("kernel void {kernel}(")).count(),
                1,
                "kernel {kernel} deveria aparecer exatamente uma vez"
            );
        }
        for kernel in ["k_qmv_wide_q4_m12", "k_gather_qmv_fast_q4"] {
            assert_eq!(
                source.matches(kernel).count(),
                1,
                "kernel {kernel} (macro da V8a) deveria aparecer exatamente uma vez"
            );
        }
        // O shim de rename precisa cobrir todas as regiões.
        assert_eq!(source.matches("#define bf16_element").count(), 7);
        assert_eq!(source.matches("#undef bf16_element").count(), 7);
    }

    /// Argmax sintético (sem pack): empates, NaN, negativos e o sentinela de
    /// pedaço vazio, contra uma reimplementação do `greedy_token` dos testes
    /// S8. Roda sem `--ignored` (só precisa de GPU).
    #[test]
    fn synthetic_argmax_matches_the_cpu_greedy_rule() {
        use crate::harness::{Tier, compare};
        use backend::MetalContext;

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };

        let vocab = 20_001usize; // não múltiplo do pedaço: 3 pedaços, último parcial
        let rows = 5usize;
        let mut state = 0x0bad_f00du32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let mut logits: Vec<f32> = Vec::with_capacity(rows * vocab);
        for _ in 0..rows * vocab {
            logits.push((next() as i32 as f32) / 2147483648.0 / 128.0);
        }
        // Linha 0: máximo empatado em três posições (vence o menor índice) e
        // um NaN no meio (nunca vence, como o `>` do Rust).
        for index in [11usize, 7_000, 19_999] {
            logits[index] = 4.0;
        }
        logits[5_000] = f32::NAN;
        // Linha 1: todos iguais (empate global -> índice 0).
        for value in logits[vocab..2 * vocab].iter_mut() {
            *value = -1.5;
        }
        // Linha 2: máximo na última posição do vocabulário.
        logits[2 * vocab + vocab - 1] = 9.0;
        // Linha 3 (P3): NaN em `logits[0]` com finitos grandes nas demais
        // posições -> `greedy_token` mantém índice 0 (`x > NaN` é falso).
        logits[3 * vocab] = f32::NAN;
        logits[3 * vocab + 123] = 42.0;
        logits[3 * vocab + vocab - 1] = 100.0;
        // Linha 4 (P3): todos NaN -> `greedy_token` devolve índice 0.
        for value in logits[4 * vocab..5 * vocab].iter_mut() {
            *value = f32::NAN;
        }

        // Oráculo: `greedy_token` (primeiro índice vence no empate; NaN em 0 mantém 0).
        let mut expected_tokens = Vec::with_capacity(rows);
        for row in 0..rows {
            let values = &logits[row * vocab..(row + 1) * vocab];
            let mut best = 0usize;
            for index in 1..values.len() {
                if values[index] > values[best] {
                    best = index;
                }
            }
            expected_tokens.push(best as u32);
        }
        assert_eq!(expected_tokens, vec![11, 0, (vocab - 1) as u32, 0, 0]);

        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut logits_view = arena.alloc_f32(rows * vocab).expect("logits");
        logits_view.fill_f32(&logits);
        let scratch = ArgmaxScratch::new(&mut arena, rows, vocab).expect("scratch");
        let mut tokens = arena
            .alloc(rows, crate::arena::ElementType::U32)
            .expect("tokens");
        let mut max_val = arena.alloc_f32(rows).expect("max_val");

        let pipelines = pipeline_cache(&ctx).expect("compilar kernels do topo");
        let mut recorder = Recorder::new(&ctx, &pipelines);
        recorder.begin_step().expect("begin");
        argmax(
            &mut recorder,
            &logits_view,
            &scratch,
            &mut tokens,
            &mut max_val,
            vocab,
            rows,
        )
        .expect("argmax");
        recorder.commit_and_wait().expect("commit");

        let expected_max: Vec<f32> = (0..rows)
            .map(|row| logits[row * vocab + expected_tokens[row] as usize])
            .collect();
        let tokens_row = compare(
            Tier::T0,
            "V4b.argmax_synthetic",
            format!("argmax [{rows}, {vocab}]"),
            &expected_tokens
                .iter()
                .map(|&t| t as f32)
                .collect::<Vec<_>>(),
            &tokens
                .as_u32()
                .iter()
                .map(|&t| t as f32)
                .collect::<Vec<_>>(),
        );
        assert!(tokens_row.pass, "argmax diverge: {tokens_row:?}");
        // Compara max_val nas linhas finitas (0..3) em T0 e valida NaN nas
        // linhas 3 (NaN em logits[0]) e 4 (todos NaN).
        let value_row = compare(
            Tier::T0,
            "V4b.argmax_value_synthetic",
            "argmax max_val [3 linhas finitas]",
            &expected_max[..3],
            &max_val.as_f32()[..3],
        );
        assert!(value_row.pass, "valor do argmax diverge: {value_row:?}");
        assert!(
            max_val.as_f32()[3].is_nan(),
            "linha 3 (NaN em logits[0]) deveria manter max_val=NaN, veio {}",
            max_val.as_f32()[3]
        );
        assert!(
            max_val.as_f32()[4].is_nan(),
            "linha 4 (todos NaN) deveria manter max_val=NaN, veio {}",
            max_val.as_f32()[4]
        );
        assert_eq!(tokens.as_u32(), &expected_tokens);
        assert_eq!(scratch.chunks(), 3);

        // Determinismo: segunda execução bit a bit.
        let mut tokens_b = arena
            .alloc(rows, crate::arena::ElementType::U32)
            .expect("tokens b");
        let mut max_val_b = arena.alloc_f32(rows).expect("max_val b");
        recorder.begin_step().expect("begin 2");
        argmax(
            &mut recorder,
            &logits_view,
            &scratch,
            &mut tokens_b,
            &mut max_val_b,
            vocab,
            rows,
        )
        .expect("argmax 2");
        recorder.commit_and_wait().expect("commit 2");
        assert_eq!(tokens_b.as_u32(), tokens.as_u32());
        for (a, b) in max_val_b.as_f32().iter().zip(max_val.as_f32()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// Top-k sintético (sem pack): empates, NaN, negativos, pedaço parcial e o
    /// sentinela, contra um sort completo na CPU (NaN tratado como -inf).
    /// Paridade exata T0 em índices e valores, incluindo o desempate pelo menor
    /// índice. Precisa de GPU; fica `#[ignore]` para não pesar no gate CPU-only.
    #[test]
    #[ignore]
    fn synthetic_topk_matches_the_cpu_full_sort() {
        use crate::harness::{Tier, compare};
        use backend::MetalContext;

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };

        let vocab = 20_001usize; // 3 pedaços, último parcial
        let rows = 4usize;
        let k = 20usize;
        let sentinel_idx = 0xFFFF_FFFFu32;
        let mut state = 0x0bad_f00du32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let mut logits: Vec<f32> = Vec::with_capacity(rows * vocab);
        for _ in 0..rows * vocab {
            logits.push((next() as i32 as f32) / 2147483648.0 / 128.0);
        }
        // Linha 0: máximos empatados em três posições (vence o menor índice) e
        // um NaN no meio (tratado como -inf, nunca entra no top-k).
        for index in [11usize, 7_000, 19_999] {
            logits[index] = 4.0;
        }
        logits[5_000] = f32::NAN;
        // Linha 1: todos iguais (empate global -> índices 0..k).
        for value in logits[vocab..2 * vocab].iter_mut() {
            *value = -1.5;
        }
        // Linha 2: os k maiores concentrados na cauda do vocabulário.
        for slot in 0..k {
            logits[2 * vocab + vocab - 1 - slot] = 9.0 - slot as f32 * 0.1;
        }
        // Linha 3: todos NaN -> top-k fica preenchido pelo sentinela.
        for value in logits[3 * vocab..4 * vocab].iter_mut() {
            *value = f32::NAN;
        }

        // Oráculo: sort completo por (valor desc, índice asc), NaN -> -inf.
        let mut expected_idxs: Vec<u32> = Vec::with_capacity(rows * k);
        let mut expected_vals: Vec<f32> = Vec::with_capacity(rows * k);
        for row in 0..rows {
            let values = &logits[row * vocab..(row + 1) * vocab];
            let mut pairs: Vec<(f32, u32)> = values
                .iter()
                .enumerate()
                .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32))
                .collect();
            pairs.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            for slot in 0..k {
                if slot < pairs.len() {
                    expected_vals.push(pairs[slot].0);
                    expected_idxs.push(pairs[slot].1);
                } else {
                    expected_vals.push(f32::NEG_INFINITY);
                    expected_idxs.push(sentinel_idx);
                }
            }
        }
        // Linha 0: [11, 7000, 19999] empatados em 4.0 -> índices 11, 7000, 19999.
        assert_eq!(&expected_idxs[0..3], &[11, 7_000, 19_999]);
        // Linha 1: todos -1.5 -> índices 0, 1, 2, ... k-1.
        assert_eq!(expected_idxs[k..2 * k], (0..k as u32).collect::<Vec<_>>());
        // Linha 3: todos NaN -> mapeados para -inf, empatados -> índices 0, 1, ..., k-1.
        assert_eq!(
            expected_idxs[3 * k..4 * k],
            (0..k as u32).collect::<Vec<_>>()
        );
        for slot in 0..k {
            assert!(expected_vals[3 * k + slot].is_infinite());
            assert!(expected_vals[3 * k + slot] < 0.0);
        }

        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut logits_view = arena.alloc_f32(rows * vocab).expect("logits");
        logits_view.fill_f32(&logits);
        let scratch = TopkScratch::new(&mut arena, rows, vocab, k).expect("scratch");
        let mut out_vals = arena.alloc_f32(rows * k).expect("out_vals");
        let mut out_idxs = arena
            .alloc(rows * k, crate::arena::ElementType::U32)
            .expect("out_idxs");

        let pipelines = pipeline_cache(&ctx).expect("compilar kernels do topo");
        let mut recorder = Recorder::new(&ctx, &pipelines);
        recorder.begin_step().expect("begin");
        topk_rows(
            &mut recorder,
            &logits_view,
            &scratch,
            &mut out_vals,
            &mut out_idxs,
            vocab,
            rows,
            k,
        )
        .expect("topk");
        recorder.commit_and_wait().expect("commit");

        assert_eq!(
            out_idxs.as_u32(),
            expected_idxs.as_slice(),
            "topk índices divergem"
        );

        let val_row = compare(
            Tier::T0,
            "V4b.topk_value_synthetic",
            format!("topk valores [{rows}, {vocab}] k={k}"),
            &expected_vals,
            out_vals.as_f32(),
        );
        assert!(val_row.pass, "valor do top-k diverge: {val_row:?}");

        let idx_row = compare(
            Tier::T0,
            "V4b.topk_idx_synthetic",
            format!("topk índices [{rows}, {vocab}] k={k}"),
            &expected_idxs.iter().map(|&i| i as f32).collect::<Vec<_>>(),
            &out_idxs
                .as_u32()
                .iter()
                .map(|&i| i as f32)
                .collect::<Vec<_>>(),
        );
        assert!(idx_row.pass, "índice do top-k diverge: {idx_row:?}");

        // Determinismo: segunda execução bit a bit.
        let mut out_vals_b = arena.alloc_f32(rows * k).expect("out_vals b");
        let mut out_idxs_b = arena
            .alloc(rows * k, crate::arena::ElementType::U32)
            .expect("out_idxs b");
        recorder.begin_step().expect("begin 2");
        topk_rows(
            &mut recorder,
            &logits_view,
            &scratch,
            &mut out_vals_b,
            &mut out_idxs_b,
            vocab,
            rows,
            k,
        )
        .expect("topk 2");
        recorder.commit_and_wait().expect("commit 2");
        assert_eq!(out_idxs_b.as_u32(), out_idxs.as_u32());
        for (a, b) in out_vals_b.as_f32().iter().zip(out_vals.as_f32()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
