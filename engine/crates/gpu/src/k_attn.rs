//! V7 — QSA de decode na GPU: RoPE parcial, cache de KV BF16, `sdpa_vector` /
//! `sdpa_vector_2pass` e gate de saída (plano V1 §3, fatia V7).
//!
//! O módulo é a camada de *kernel*: recebe ativações da arena (`BufView`) e o
//! cache de KV (dois `GpuTensor` BF16 donos dos seus buffers), e só codifica
//! dispatches. A composição em bloco (`q/k/v/o` → normas → RoPE → atenção →
//! gate → `o_proj`) fica na camada de blocos (QSA).
//!
//! Oráculo: `model::qsa` (`apply_partial_rope_at` para o RoPE,
//! `dense_attention_head` para o `sdpa_vector`, `Qsa::forward_with_precision`
//! para o bloco). A aritmética é a do MLX 0.32.2 no M3 Max
//! (`docs/reference/mlx-0.32.2-quantized-dispatch.md` §5): `scale` em f32
//! depois do produto escalar, `exp` preciso, máximo global, normalizador em
//! f32, **divisão no fim** e um único arredondamento BF16 na saída.
//!
//! RoPE: as tabelas `cos`/`sin` são calculadas no **host**
//! ([`rope_tables_rows`]) e passadas ao kernel, como o MLX faz. Além de ser a
//! arquitetura da referência, isso torna o kernel bit a bit igual ao oráculo:
//! as transcendentais do Metal (`cos`/`sin`) divergem do `cosf`/`sinf` da CPU e
//! essa divergência apareceria nas dimensões rotacionadas.
//!
//! Cache de KV: BF16, layout `[token, kv_head, head_dim]` row-major — o mesmo
//! do `kvcache.rs` do oráculo. `append` escreve um bloco contíguo por passo e
//! `truncate(len)` é O(1) no host (nenhum kernel, nenhuma cópia): a V14 depende
//! disso para o rollback. O cap é configurável (padrão 2.048 = cap denso do
//! MVP; a trilha T-IDX levanta para 65.536).
//!
//! Ordem de soma (correção da rodada de 12-12, veredito do juiz):
//! - os dots de atenção são **sequenciais por token** (um thread por token),
//!   bit a bit contra o oráculo — a soma "8 dims por lane + simd_sum" do
//!   kernel do MLX deslocava elementos de cancelamento em até 15 ULP de BF16;
//! - `metal::precise::exp` no lugar do `exp` puro do MSL (que é o
//!   `fast::exp`: até 58 ULP f32 de diferença do `expf` do oráculo);
//! - o `sdpa_vector_2pass` usa 32 blocos de chaves intercaladas com parciais
//!   **BF16** (o dtype do intermediário do MLX) e somas/máximos em f32, com um
//!   segundo kernel de combinação — a estrutura de `sdpa_vector_2pass_1/2`;
//! - `sdpa_unfused` porta a composição não fundida (`attn::unfused_row`) que
//!   o MLX usa para q_len > 8 em D=256, para o prefill ser comparado como-por-
//!   como contra os dumps do MLX.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};

use crate::arena::{Arena, BufView};
use crate::pack::GpuTensor;

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_attn.metal");

pub const KERNEL_SPLIT_Q_GATE: &str = "k_split_q_gate";
pub const KERNEL_ROPE_PARTIAL: &str = "k_rope_partial";
/// `RMSNorm` (peso BF16) + `RoPE` parcial fundidos num dispatch (S2).
pub const KERNEL_NORM_ROPE_PARTIAL: &str = "k_norm_rope_partial";
pub const KERNEL_KV_APPEND: &str = "k_kv_append";
pub const KERNEL_SDPA_VECTOR: &str = "k_sdpa_vector";
/// int8 KV (audit #5): apenso contíguo e SDPA densa de token único sobre
/// `int8_t` + expoentes `exp2` por grupo de 32 (ver [`KvCacheInt8`]).
pub const KERNEL_KV_APPEND_I8: &str = "k_kv_append_i8";
pub const KERNEL_SDPA_VECTOR_I8: &str = "k_sdpa_vector_i8";
pub const KERNEL_SDPA_2PASS: &str = "k_sdpa_vector_2pass_1";
pub const KERNEL_SDPA_2PASS_COMBINE: &str = "k_sdpa_vector_2pass_2";
pub const KERNEL_SDPA_UNFUSED: &str = "k_sdpa_unfused";
/// Atenção esparsa: só os blocos escolhidos pelo indexer mais a cauda.
pub const KERNEL_ATTN_SPARSE: &str = "k_attn_sparse";
/// Atenção esparsa 2-pass (M=1 decode, 64 TGs × 8 SGs GQA cooperativo).
pub const KERNEL_ATTN_SPARSE_2PASS_1: &str = "k_attn_sparse_2pass_1";
pub const KERNEL_ATTN_SPARSE_2PASS_2: &str = "k_attn_sparse_2pass_2";
/// Atenção esparsa 2-pass sobre KV int8 (audit #5): mesmo passo 1 do BF16,
/// lendo `KvCacheInt8` (`int8_t` + expoentes `exp2` por grupo de 32).
/// O passo 2 é o `k_attn_sparse_2pass_2` BF16 reutilizado sem alteração.
pub const KERNEL_ATTN_SPARSE_2PASS_1_I8: &str = "k_attn_sparse_2pass_1_i8";
/// Partições por cabeça do `k_attn_sparse_2pass` (32 partições × 2 KV = 64 TGs).
pub const SPARSE_2PASS_PARTS: usize = 32;
pub const KERNEL_OUTPUT_GATE: &str = "k_qsa_output_gate";
/// Projeção quantizada em lote (`qmm_t`/`qmm_t_splitk` do MLX, M >= VL).
pub const KERNEL_QSA_QMM: &str = "k_qsa_qmm";
/// Teto de partições do split-k compilado no kernel (`QSA_QMM_MAX_SPLIT_K`).
pub const QSA_QMM_MAX_SPLIT_K: usize = 64;

/// `qsa.rs:16` `HEAD_DIM`.
pub const QSA_HEAD_DIM: usize = model::qsa::HEAD_DIM;
/// `qsa.rs:12` `NUM_HEADS` (cabeças de query; GQA 16/2 = 8).
pub const QSA_HEADS: usize = model::qsa::NUM_HEADS;
/// `qsa.rs:13` `NUM_KV_HEADS`.
pub const QSA_KV_HEADS: usize = model::qsa::NUM_KV_HEADS;
/// `qsa.rs:15` `ROTARY_DIM` (RoPE parcial de 64 dims).
pub const QSA_ROTARY_DIM: usize = model::qsa::ROTARY_DIM;
/// `qsa.rs:14` `ROPE_THETA`.
pub const QSA_ROPE_THETA: f32 = model::qsa::ROPE_THETA;
/// `qsa.rs:17` `ATTENTION_SCALE` (1/16).
pub const QSA_ATTENTION_SCALE: f32 = model::qsa::ATTENTION_SCALE;
/// Largura do stream de cada cabeça em `q_proj` (q + gate de saída).
pub const QSA_Q_STREAM: usize = 2 * QSA_HEAD_DIM;
/// Cap denso padrão do cache (`kvcache.rs:4` `DEFAULT_MAX_CONTEXT`).
pub const DEFAULT_KV_CAP: usize = model::kvcache::DEFAULT_MAX_CONTEXT;
/// A partir deste `kL` o despachador do MLX usa `sdpa_vector_2pass`
/// (`scaled_dot_product_attention.cpp:871-879`, dispositivo 's').
pub const SDPA_2PASS_MIN_KEYS: usize = 1024;
/// Teto do cache no kernel (`threadgroup float scores[QSA_MAX_KEYS]`).
pub const MAX_KV_CAP: usize = 262_144;
/// Blocos do `sdpa_vector_2pass` (E4 / V11b: 256 blocos intercalados).
pub const SDPA_2PASS_BLOCKS: usize = 256;
/// Threads por threadgroup do `k_sdpa_unfused` (1 simdgroup).
pub const SDPA_THREADS: usize = 32;
/// Threads por threadgroup do `k_sdpa_vector` (1-pass) e `k_sdpa_vector_2pass_2` (8 simdgroups).
pub const SDPA_PARALLEL_THREADS: usize = 256;
/// Threads por threadgroup do `k_norm_rope_partial` (2 simdgroups, 4 dims/thread).
pub const NORM_ROPE_THREADS: usize = 64;

/// Frequências inversas do RoPE parcial, calculadas com a **mesma expressão**
/// do oráculo (`qsa.rs:363` `rope_tables`): `1 / theta^(2f/64)` em f32.
///
/// Exposto para o teste comparar o `pow`/`cos`/`sin` do Metal com os do Rust;
/// o kernel calcula tudo em MSL (nenhum buffer de constante extra).
pub fn rope_inverse_frequencies() -> [f32; QSA_ROTARY_DIM / 2] {
    let mut frequencies = [0.0f32; QSA_ROTARY_DIM / 2];
    for (index, slot) in frequencies.iter_mut().enumerate() {
        let exponent = (2 * index) as f32 / QSA_ROTARY_DIM as f32;
        *slot = 1.0f32 / QSA_ROPE_THETA.powf(exponent);
    }
    frequencies
}

/// Tabela `cos/sin` do oráculo para uma posição (`qsa.rs:363`), com
/// `ROTARY_DIM` entradas (frequência `index % 32`).
pub fn rope_tables(position: usize) -> ([f32; QSA_ROTARY_DIM], [f32; QSA_ROTARY_DIM]) {
    let mut cos = [0.0f32; QSA_ROTARY_DIM];
    let mut sin = [0.0f32; QSA_ROTARY_DIM];
    let frequencies = rope_inverse_frequencies();
    for index in 0..QSA_ROTARY_DIM {
        let angle = position as f32 * frequencies[index % (QSA_ROTARY_DIM / 2)];
        cos[index] = angle.cos();
        sin[index] = angle.sin();
    }
    (cos, sin)
}

/// Tabelas do kernel de RoPE para `positions` (uma linha por posição): 32
/// cossenos seguidos de 32 senos, `[rows, 64]` em f32. Mesma aritmética de
/// [`rope_tables`], que é a de `qsa.rs:363`.
pub fn rope_tables_rows(positions: &[usize]) -> Vec<f32> {
    let mut tables = Vec::with_capacity(positions.len() * QSA_ROTARY_DIM);
    for &position in positions {
        let (cos, sin) = rope_tables(position);
        tables.extend_from_slice(&cos[..QSA_ROTARY_DIM / 2]);
        tables.extend_from_slice(&sin[..QSA_ROTARY_DIM / 2]);
    }
    tables
}

// ------------------------------------------------------------------ helpers

/// Sub-visão f32 dos primeiros `elements` elementos de `view` (mesmo buffer,
/// mesmo offset). O workspace de um bloco é pré-alocado para a capacidade
/// máxima de linhas e cada passo usa a fatia dos primeiros `rows` — sem
/// realocação e sem zerar a arena entre passos.
pub fn sub_f32(view: &BufView, elements: usize) -> Result<BufView> {
    ensure!(
        elements <= view.elements(),
        "sub_f32: {elements} elementos acima dos {} da vista",
        view.elements()
    );
    let mut slice = view.clone();
    slice.rebind(view.offset(), elements, 4);
    Ok(slice)
}

fn split_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SPLIT_Q_GATE)
}

fn rope_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ROPE_PARTIAL)
}

fn norm_rope_key() -> PipelineKey {
    PipelineKey::new(KERNEL_NORM_ROPE_PARTIAL)
}

fn kv_append_key() -> PipelineKey {
    PipelineKey::new(KERNEL_KV_APPEND)
}

fn kv_append_i8_key() -> PipelineKey {
    PipelineKey::new(KERNEL_KV_APPEND_I8)
}

fn sdpa_vector_i8_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SDPA_VECTOR_I8)
}

fn sdpa_key(two_pass: bool) -> PipelineKey {
    PipelineKey::new(if two_pass {
        KERNEL_SDPA_2PASS
    } else {
        KERNEL_SDPA_VECTOR
    })
}

fn sdpa_combine_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SDPA_2PASS_COMBINE)
}

fn sdpa_unfused_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SDPA_UNFUSED)
}

fn attn_sparse_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ATTN_SPARSE)
}

fn attn_sparse_2pass_1_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ATTN_SPARSE_2PASS_1)
}

fn attn_sparse_2pass_2_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ATTN_SPARSE_2PASS_2)
}

fn attn_sparse_2pass_1_i8_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ATTN_SPARSE_2PASS_1_I8)
}

/// Argumentos da atenção esparsa.
pub struct SparseArgs<'a> {
    pub q: &'a BufView,
    pub keys: &'a GpuTensor,
    pub values: &'a GpuTensor,
    pub out: &'a BufView,
    /// Ids dos blocos escolhidos, `[rows, top_k]` (crescentes, inválidos no fim).
    pub block_ids: &'a BufView,
    /// 1 para cada id válido, `[rows, top_k]`.
    pub block_valid: &'a BufView,
    pub heads: usize,
    pub kv_heads: usize,
    /// Total de tokens no cache (as linhas de query ficam no fim).
    pub kv_len: usize,
    pub rows: usize,
    pub top_k: usize,
    pub ratio: usize,
}

impl SparseArgs<'_> {
    fn validate(&self) -> Result<()> {
        let elements = self.rows * head_elements(self.heads)?;
        ensure!(
            self.q.elements() == elements && self.out.elements() == elements,
            "k_attn_sparse: q/out com {}/{} elementos, esperado {elements}",
            self.q.elements(),
            self.out.elements()
        );
        ensure!(
            self.keys.shape.len() == 3
                && self.keys.shape[1] == self.kv_heads
                && self.keys.shape[2] == QSA_HEAD_DIM,
            "k_attn_sparse: keys {:?} não é [tokens, {} , {QSA_HEAD_DIM}]",
            self.keys.shape,
            self.kv_heads
        );
        ensure!(
            self.values.shape == self.keys.shape,
            "k_attn_sparse: values {:?} diferente de keys {:?}",
            self.values.shape,
            self.keys.shape
        );
        ensure!(
            self.kv_len >= self.rows && self.kv_len <= self.keys.shape[0],
            "k_attn_sparse: kv_len {} fora de [{}, {}]",
            self.kv_len,
            self.rows,
            self.keys.shape[0]
        );
        let slots = self.rows * self.top_k;
        ensure!(
            self.block_ids.elements() >= slots && self.block_valid.elements() >= slots,
            "k_attn_sparse: lista de blocos pequena"
        );
        ensure!(
            self.top_k > 0 && self.ratio > 0,
            "k_attn_sparse: top_k/ratio devem ser positivos"
        );
        Ok(())
    }
}

/// Atenção esparsa: cada consulta lê só os blocos escolhidos pelo indexer mais
/// a cauda incompleta.
pub fn sdpa_sparse(rec: &mut Recorder<'_>, args: &SparseArgs<'_>) -> Result<()> {
    args.validate()?;
    rec.dispatch(
        &attn_sparse_key(),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (args.out.buffer(), args.out.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        6,
        DispatchShape::linear(args.rows * args.heads, SDPA_THREADS),
    )
}

/// Atenção esparsa 2-pass (M=1 / decode): 32 partições por cabeça KV com
/// carregamento cooperativo GQA-8 e redução em f32 sem barreiras no passo 2.
/// Reutiliza `TwoPassScratch` já alocado em `QsaWorkspace` (32 partições f32
/// cabem com 4× de folga nos 256 blocos BF16 do scratch).
pub fn sdpa_sparse_2pass(
    rec: &mut Recorder<'_>,
    args: &SparseArgs<'_>,
    scratch: &TwoPassScratch,
) -> Result<()> {
    args.validate()?;
    ensure!(
        args.rows <= scratch.capacity_rows,
        "sdpa_sparse_2pass: rows {} acima da capacidade {} do scratch",
        args.rows,
        scratch.capacity_rows
    );
    ensure!(
        scratch.heads == args.heads,
        "sdpa_sparse_2pass: scratch para {} cabeças, passo tem {}",
        scratch.heads,
        args.heads
    );
    ensure!(
        args.heads.is_multiple_of(args.kv_heads),
        "sdpa_sparse_2pass: heads {} não é múltiplo de kv_heads {}",
        args.heads,
        args.kv_heads
    );
    let gqa = args.heads / args.kv_heads;
    ensure!(
        (1..=8).contains(&gqa),
        "sdpa_sparse_2pass: GQA factor {gqa} fora do limite 1..=8"
    );
    rec.dispatch(
        &attn_sparse_2pass_1_key(),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        8,
        DispatchShape::linear(args.rows * args.kv_heads * SPARSE_2PASS_PARTS, gqa * 32),
    )?;
    rec.dispatch(
        &attn_sparse_2pass_2_key(),
        &[
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (args.out.buffer(), args.out.offset()),
        ],
        &[args.heads as u32, args.rows as u32],
        4,
        DispatchShape::linear(args.rows * args.heads * 4, SDPA_THREADS * 2),
    )
}

/// Atenção esparsa 2-pass sobre KV int8 (audit #5): mesma atenção de
/// [`sdpa_sparse_2pass`], mas o passo 1 (`k_attn_sparse_2pass_1_i8`) lê o
/// [`KvCacheInt8`] (`int8_t` + expoentes `exp2` por grupo de 32, aritmética de
/// `k_sdpa_vector_i8`). As parciais f32 gravadas têm o mesmo layout que o
/// passo 1 BF16 produz, então o passo 2 é o `k_attn_sparse_2pass_2` existente
/// reutilizado verbatim — nenhum kernel BF16 é tocado.
pub fn sdpa_sparse_2pass_i8(
    rec: &mut Recorder<'_>,
    q: &BufView,
    cache: &KvCacheInt8,
    out: &BufView,
    block_ids: &BufView,
    block_valid: &BufView,
    scratch: &TwoPassScratch,
    heads: usize,
    rows: usize,
    top_k: usize,
    ratio: usize,
) -> Result<()> {
    ensure!(
        cache.head_dim() == QSA_HEAD_DIM,
        "sdpa_sparse_2pass_i8: exige head_dim={QSA_HEAD_DIM} (recebeu {})",
        cache.head_dim()
    );
    ensure!(
        rows > 0 && top_k > 0 && ratio > 0,
        "sdpa_sparse_2pass_i8: rows/top_k/ratio devem ser positivos"
    );
    let per_row = head_elements(heads)?;
    let elements = rows * per_row;
    ensure!(
        q.elements() == elements && out.elements() == elements,
        "sdpa_sparse_2pass_i8: q/out com {}/{} elementos, esperado {elements}",
        q.elements(),
        out.elements()
    );
    let kv_heads = cache.kv_heads();
    ensure!(
        heads.is_multiple_of(kv_heads),
        "sdpa_sparse_2pass_i8: heads {heads} não é múltiplo de kv_heads {kv_heads}"
    );
    let gqa = heads / kv_heads;
    ensure!(
        (1..=8).contains(&gqa),
        "sdpa_sparse_2pass_i8: GQA factor {gqa} fora do limite 1..=8"
    );
    ensure!(
        cache.len() >= rows,
        "sdpa_sparse_2pass_i8: cache com {} tokens < {} linhas",
        cache.len(),
        rows
    );
    let slots = rows * top_k;
    ensure!(
        block_ids.elements() >= slots && block_valid.elements() >= slots,
        "sdpa_sparse_2pass_i8: lista de blocos pequena ({} < {slots})",
        block_ids.elements().min(block_valid.elements())
    );
    ensure!(
        rows <= scratch.capacity_rows,
        "sdpa_sparse_2pass_i8: rows {rows} acima da capacidade {} do scratch",
        scratch.capacity_rows
    );
    ensure!(
        scratch.heads == heads,
        "sdpa_sparse_2pass_i8: scratch para {} cabeças, passo tem {heads}",
        scratch.heads
    );
    rec.dispatch(
        &attn_sparse_2pass_1_i8_key(),
        &[
            (q.buffer(), q.offset()),
            (cache.keys.buffer(), cache.keys.offset),
            (cache.values.buffer(), cache.values.offset),
            (cache.k_scales.buffer(), cache.k_scales.offset),
            (cache.v_scales.buffer(), cache.v_scales.offset),
            (cache.k_mins.buffer(), cache.k_mins.offset),
            (cache.v_mins.buffer(), cache.v_mins.offset),
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (block_ids.buffer(), block_ids.offset()),
            (block_valid.buffer(), block_valid.offset()),
        ],
        &[
            heads as u32,
            kv_heads as u32,
            cache.len() as u32,
            rows as u32,
            top_k as u32,
            ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        12,
        DispatchShape::linear(rows * kv_heads * SPARSE_2PASS_PARTS, gqa * 32),
    )?;
    rec.dispatch(
        &attn_sparse_2pass_2_key(),
        &[
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (out.buffer(), out.offset()),
        ],
        &[heads as u32, rows as u32],
        4,
        DispatchShape::linear(rows * heads * 4, SDPA_THREADS * 2),
    )
}

/// Atenção esparsa 1-pass otimizada (zero barreiras, busca binária de `n_valid`, 8x menos `exp`).
pub fn sdpa_sparse_gqa(rec: &mut Recorder<'_>, args: &SparseArgs<'_>) -> Result<()> {
    args.validate()?;
    rec.dispatch(
        &PipelineKey::new(crate::k_index::KERNEL_ATTN_SPARSE_GQA),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (args.out.buffer(), args.out.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        6,
        DispatchShape::linear(args.rows * args.heads, SDPA_THREADS),
    )
}

/// IDXm — mesma atenção de [`sdpa_sparse_gqa`] (bit a bit), com um
/// threadgroup por `(linha, cabeça KV)` e um simdgroup por cabeça de consulta
/// do grupo: cada par de blocos de K/V vai uma vez para a memória do
/// threadgroup e serve às 8 cabeças. Usado pelo prefill em lote com indexer.
pub fn sdpa_sparse_gqa_shared(rec: &mut Recorder<'_>, args: &SparseArgs<'_>) -> Result<()> {
    args.validate()?;
    ensure!(
        args.kv_heads > 0 && args.heads == args.kv_heads * 8 && args.ratio == 4,
        "sdpa_sparse_gqa_shared: exige GQA 8 e ratio 4 (heads {}, kv_heads {}, ratio {})",
        args.heads,
        args.kv_heads,
        args.ratio
    );
    rec.dispatch(
        &PipelineKey::new(crate::k_index::KERNEL_ATTN_SPARSE_GQA_SHARED),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (args.out.buffer(), args.out.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        6,
        DispatchShape::linear(args.rows * args.kv_heads, SDPA_THREADS * 8),
    )
}

/// Atenção esparsa 2-pass otimizada (chunks contíguos + tiles de 8 tokens + metade das barreiras).
pub fn sdpa_sparse_2pass_opt(
    rec: &mut Recorder<'_>,
    args: &SparseArgs<'_>,
    scratch: &TwoPassScratch,
) -> Result<()> {
    args.validate()?;
    ensure!(
        args.rows <= scratch.capacity_rows,
        "sdpa_sparse_2pass_opt: rows {} acima da capacidade {} do scratch",
        args.rows,
        scratch.capacity_rows
    );
    ensure!(
        scratch.heads == args.heads,
        "sdpa_sparse_2pass_opt: scratch para {} cabeças, passo tem {}",
        scratch.heads,
        args.heads
    );
    ensure!(
        args.heads.is_multiple_of(args.kv_heads),
        "sdpa_sparse_2pass_opt: heads {} não é múltiplo de kv_heads {}",
        args.heads,
        args.kv_heads
    );
    let gqa = args.heads / args.kv_heads;
    ensure!(
        (1..=8).contains(&gqa),
        "sdpa_sparse_2pass_opt: GQA factor {gqa} fora do limite 1..=8"
    );
    rec.dispatch(
        &PipelineKey::new(crate::k_index::KERNEL_ATTN_SPARSE_2PASS_1_OPT),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        8,
        DispatchShape::linear(args.rows * args.kv_heads * SPARSE_2PASS_PARTS, gqa * 32),
    )?;
    rec.dispatch(
        &attn_sparse_2pass_2_key(),
        &[
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (args.out.buffer(), args.out.offset()),
        ],
        &[args.heads as u32, args.rows as u32],
        4,
        DispatchShape::linear(args.rows * args.heads * 4, SDPA_THREADS * 2),
    )
}

/// Atenção esparsa 2-pass otimizada fundida com `k_qsa_output_gate` no passo 2.
pub fn sdpa_sparse_2pass_gated(
    rec: &mut Recorder<'_>,
    args: &SparseArgs<'_>,
    scratch: &TwoPassScratch,
    gate: &BufView,
) -> Result<()> {
    args.validate()?;
    ensure!(
        gate.elements() == args.out.elements(),
        "sdpa_sparse_2pass_gated: gate {} != out {}",
        gate.elements(),
        args.out.elements()
    );
    ensure!(
        args.rows <= scratch.capacity_rows && scratch.heads == args.heads,
        "sdpa_sparse_2pass_gated: scratch incompatível"
    );
    let gqa = args.heads / args.kv_heads;
    ensure!(
        (1..=8).contains(&gqa),
        "sdpa_sparse_2pass_gated: GQA {gqa} inválido"
    );
    rec.dispatch(
        &PipelineKey::new(crate::k_index::KERNEL_ATTN_SPARSE_2PASS_1_OPT),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (args.block_ids.buffer(), args.block_ids.offset()),
            (args.block_valid.buffer(), args.block_valid.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            args.top_k as u32,
            args.ratio as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        8,
        DispatchShape::linear(args.rows * args.kv_heads * SPARSE_2PASS_PARTS, gqa * 32),
    )?;
    rec.dispatch(
        &PipelineKey::new(crate::k_index::KERNEL_ATTN_SPARSE_2PASS_2_GATE),
        &[
            (scratch.partials.buffer(), scratch.partials.offset()),
            (scratch.sums.buffer(), scratch.sums.offset()),
            (scratch.maxs.buffer(), scratch.maxs.offset()),
            (gate.buffer(), gate.offset()),
            (args.out.buffer(), args.out.offset()),
        ],
        &[args.heads as u32, args.rows as u32],
        5,
        DispatchShape::linear(args.rows * args.heads * 4, SDPA_THREADS * 2),
    )
}

/// Scratch do `sdpa_vector_2pass` (por passo, dono de um `BufView` da arena).
///
/// A referência do MLX grava as parciais por bloco num buffer do dtype da
/// atenção (BF16) e as somas/máximos em f32; o passo 2 combina pelo máximo
/// global. Este scratch reproduz exatamente esse contrato:
/// `partials` `[rows, heads, blocks, head_dim]` BF16 empacotado 2 por word e
/// `sums`/`maxs` `[rows, heads, blocks]` f32.
#[derive(Debug, Clone)]
pub struct TwoPassScratch {
    partials: BufView,
    sums: BufView,
    maxs: BufView,
    capacity_rows: usize,
    heads: usize,
}

impl TwoPassScratch {
    /// Aloca o scratch para `capacity_rows` linhas de query.
    pub fn new(arena: &mut Arena, capacity_rows: usize, heads: usize) -> Result<Self> {
        ensure!(
            capacity_rows >= 1,
            "TwoPassScratch: capacity_rows deve ser >= 1"
        );
        ensure!(heads > 0, "TwoPassScratch: heads deve ser > 0");
        let slots = capacity_rows
            .checked_mul(heads)
            .and_then(|size| size.checked_mul(SDPA_2PASS_BLOCKS))
            .context("TwoPassScratch: slots estouram")?;
        let partials = arena.alloc_bf16(slots * QSA_HEAD_DIM)?;
        let sums = arena.alloc_f32(slots)?;
        let maxs = arena.alloc_f32(slots)?;
        Ok(Self {
            partials,
            sums,
            maxs,
            capacity_rows,
            heads,
        })
    }

    /// Linhas de query suportadas.
    pub fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }

    fn check(&self, args: &SdpaArgs<'_>) -> Result<()> {
        ensure!(
            args.rows <= self.capacity_rows,
            "TwoPassScratch: {} linhas acima da capacidade {}",
            args.rows,
            self.capacity_rows
        );
        ensure!(
            self.heads == args.heads,
            "TwoPassScratch: scratch para {} cabeças, passo tem {}",
            self.heads,
            args.heads
        );
        Ok(())
    }
}

fn output_gate_key() -> PipelineKey {
    PipelineKey::new(KERNEL_OUTPUT_GATE)
}

/// Elementos de ativação por linha: `heads * 256`.
fn head_elements(heads: usize) -> Result<usize> {
    ensure!(heads > 0, "attn: heads deve ser > 0");
    Ok(heads * QSA_HEAD_DIM)
}

/// `[rows, heads, 512]` (stream de `q_proj`) → `q` + `gate` `[rows, heads, 256]`.
pub fn split_q_gate(
    rec: &mut Recorder<'_>,
    q_projected: &BufView,
    q: &BufView,
    gate: &BufView,
    heads: usize,
) -> Result<()> {
    let per_head = head_elements(heads)?;
    let rows = q_projected
        .elements()
        .checked_div(2 * per_head)
        .context("split_q_gate: q_projected não é múltiplo de heads*512")?;
    ensure!(
        q.elements() == rows * per_head,
        "split_q_gate: q com {} elementos, esperado {}",
        q.elements(),
        rows * per_head
    );
    ensure!(
        gate.elements() == rows * per_head,
        "split_q_gate: gate com {} elementos, esperado {}",
        gate.elements(),
        rows * per_head
    );
    rec.dispatch(
        &split_key(),
        &[
            (q_projected.buffer(), q_projected.offset()),
            (q.buffer(), q.offset()),
            (gate.buffer(), gate.offset()),
        ],
        &[(rows * per_head) as u32],
        3,
        DispatchShape::linear((rows * per_head / 4).div_ceil(256), 256),
    )
}

/// RoPE parcial não intercalado de `x` `[rows, heads, 256]` → `y`.
///
/// `tables` tem `rows * QSA_ROTARY_DIM` elementos (32 cossenos + 32 senos por
/// linha, ver [`rope_tables_rows`]) e carrega as posições: a linha `r` usa o
/// bloco `r`. As 64 primeiras dims são rotacionadas e arredondadas para BF16
/// (a fronteira `rp(Bf16Emu)` do oráculo); as outras 192 passam intactas.
pub fn rope_partial(
    rec: &mut Recorder<'_>,
    x: &BufView,
    y: &BufView,
    tables: &BufView,
    heads: usize,
) -> Result<()> {
    let per_row = head_elements(heads)?;
    let rows = x
        .elements()
        .checked_div(per_row)
        .context("rope_partial: x não é múltiplo de heads*256")?;
    ensure!(rows > 0, "rope_partial: rows deve ser > 0");
    ensure!(
        x.elements() == rows * per_row && y.elements() == rows * per_row,
        "rope_partial: x/y com {}/{} elementos, esperado {}",
        x.elements(),
        y.elements(),
        rows * per_row
    );
    ensure!(
        tables.elements() == rows * QSA_ROTARY_DIM,
        "rope_partial: tabelas com {} elementos, esperado {} (32 cos + 32 senos por linha)",
        tables.elements(),
        rows * QSA_ROTARY_DIM
    );
    rec.dispatch(
        &rope_key(),
        &[
            (x.buffer(), x.offset()),
            (y.buffer(), y.offset()),
            (tables.buffer(), tables.offset()),
        ],
        &[heads as u32],
        3,
        DispatchShape::linear(rows * heads, QSA_HEAD_DIM),
    )
}

/// `RMSNorm` (peso BF16) + `RoPE` parcial fundidos: `x` `[rows, heads, 256]` →
/// `y`, bit a bit igual a `k_rms_norm_row` (grupo 256) seguido de
/// `k_rope_partial`.
///
/// `weight` é o tensor BF16 de `QSA_HEAD_DIM` elementos (`q_norm`/`k_norm`);
/// `tables` tem `rows * QSA_ROTARY_DIM` elementos (32 cossenos + 32 senos por
/// linha, ver [`rope_tables_rows`]). `eps` é o mesmo `RMS_NORM_EPS` do
/// caminho não fundido.
pub fn norm_rope_partial(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    tables: &BufView,
    heads: usize,
    eps: f32,
) -> Result<()> {
    let per_row = head_elements(heads)?;
    let rows = x
        .elements()
        .checked_div(per_row)
        .context("norm_rope_partial: x não é múltiplo de heads*256")?;
    ensure!(rows > 0, "norm_rope_partial: rows deve ser > 0");
    ensure!(
        x.elements() == rows * per_row && y.elements() == rows * per_row,
        "norm_rope_partial: x/y com {}/{} elementos, esperado {}",
        x.elements(),
        y.elements(),
        rows * per_row
    );
    ensure!(
        weight.elements() == QSA_HEAD_DIM,
        "norm_rope_partial: peso {} tem {} elementos, esperado {QSA_HEAD_DIM}",
        weight.name,
        weight.elements()
    );
    ensure!(
        tables.elements() == rows * QSA_ROTARY_DIM,
        "norm_rope_partial: tabelas com {} elementos, esperado {} (32 cos + 32 senos por linha)",
        tables.elements(),
        rows * QSA_ROTARY_DIM
    );
    ensure!(
        x.offset().is_multiple_of(4),
        "norm_rope_partial: x com offset {}, não alinhado a 4 B",
        x.offset()
    );
    ensure!(
        y.offset().is_multiple_of(4),
        "norm_rope_partial: y com offset {}, não alinhado a 4 B",
        y.offset()
    );
    ensure!(
        tables.offset().is_multiple_of(4),
        "norm_rope_partial: tabelas com offset {}, não alinhado a 4 B",
        tables.offset()
    );
    ensure!(
        weight.offset.is_multiple_of(4),
        "norm_rope_partial: peso {} com offset {}, não alinhado a 4 B",
        weight.name,
        weight.offset
    );
    rec.dispatch(
        &norm_rope_key(),
        &[
            (x.buffer(), x.offset()),
            (weight.buffer(), weight.offset),
            (y.buffer(), y.offset()),
            (tables.buffer(), tables.offset()),
        ],
        &[heads as u32, eps.to_bits()],
        4,
        DispatchShape::linear(rows * heads, NORM_ROPE_THREADS),
    )
}

/// Cache de KV BF16 de uma camada QSA, dono dos próprios buffers.
///
/// `keys`/`values` são `GpuTensor` *detached* (BF16 `[cap, kv_heads, head_dim]`):
/// o buffer é de ativação, criado uma vez por camada, e o handle o mantém
/// vivo. Nenhum peso é copiado para cá.
#[derive(Debug, Clone)]
pub struct KvCacheGpu {
    keys: GpuTensor,
    values: GpuTensor,
    len: usize,
}

impl KvCacheGpu {
    /// Aloca o cache com `cap` tokens (`cap <= MAX_KV_CAP`).
    pub fn new(ctx: &MetalContext, kv_heads: usize, head_dim: usize, cap: usize) -> Result<Self> {
        ensure!(
            kv_heads > 0 && head_dim > 0,
            "KvCacheGpu: geometria degenerada"
        );
        ensure!(cap > 0, "KvCacheGpu: cap deve ser > 0");
        ensure!(
            cap <= MAX_KV_CAP,
            "KvCacheGpu: cap {cap} acima do teto {MAX_KV_CAP} do kernel \
             (a trilha T-IDX levanta o limite)"
        );
        let elements = cap
            .checked_mul(kv_heads)
            .and_then(|size| size.checked_mul(head_dim))
            .context("KvCacheGpu: tamanho estoura")?;
        let bytes = elements
            .checked_mul(2)
            .context("KvCacheGpu: bytes estouram")?;
        ctx.ensure_buffer_capacity(bytes)?;
        let keys_buffer = ctx.buffer_zeros(bytes)?;
        let values_buffer = ctx.buffer_zeros(bytes)?;
        let shape = vec![cap, kv_heads, head_dim];
        Ok(Self {
            keys: GpuTensor::detached(
                "kvcache.keys",
                "gpu",
                keys_buffer,
                0,
                shape.clone(),
                loader::DType::BF16,
            ),
            values: GpuTensor::detached(
                "kvcache.values",
                "gpu",
                values_buffer,
                0,
                shape,
                loader::DType::BF16,
            ),
            len: 0,
        })
    }

    /// Cap configurado na construção.
    pub fn cap(&self) -> usize {
        self.keys.shape[0]
    }

    pub fn kv_heads(&self) -> usize {
        self.keys.shape[1]
    }

    pub fn head_dim(&self) -> usize {
        self.keys.shape[2]
    }

    /// Tokos válidos no cache (`KvCache::len`).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Máscara causal: a linha `row` de um passo que começa em `pos0` vê
    /// `pos0 + row + 1` tokens.
    pub fn visible(&self, pos0: usize, row: usize) -> usize {
        pos0 + row + 1
    }

    /// `KvCache::append`: grava `rows` linhas `[rows, kv_heads, head_dim]` em
    /// f32 (valores BF16) a partir do token `len`. Erro antes do dispatch se
    /// não couber.
    pub fn append(
        &mut self,
        rec: &mut Recorder<'_>,
        k: &BufView,
        v: &BufView,
        rows: usize,
    ) -> Result<()> {
        ensure!(rows > 0, "KvCacheGpu::append: rows deve ser > 0");
        let per_row = self.kv_heads() * self.head_dim();
        let expected = rows * per_row;
        ensure!(
            k.elements() == expected && v.elements() == expected,
            "KvCacheGpu::append: k/v com {}/{} elementos, esperado {}",
            k.elements(),
            v.elements(),
            expected
        );
        let new_len = self
            .len
            .checked_add(rows)
            .context("KvCacheGpu: overflow de tokens")?;
        ensure!(
            new_len <= self.cap(),
            "cache KV cheio: {new_len} > {} (cap do MVP; a trilha T-IDX sobe o limite)",
            self.cap()
        );
        let pairs = expected
            .checked_div(2)
            .context("KvCacheGpu: head_dim*kv_heads deve ser par")?;
        rec.dispatch(
            &kv_append_key(),
            &[
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (self.keys.buffer(), self.keys.offset),
                (self.values.buffer(), self.values.offset),
            ],
            &[self.kv_heads() as u32, self.len as u32, pairs as u32],
            4,
            DispatchShape::linear(pairs.div_ceil(256), 256),
        )?;
        self.len = new_len;
        Ok(())
    }

    /// Descarta os `drop` tokens mais antigos movendo os `len - drop` restantes
    /// para o início (memmove no host; buffers `StorageModeShared`). Só pode
    /// ser chamado sem trabalho de GPU em voo sobre o cache. Usado pela janela
    /// deslizante da cabeça MTP (IDXg): as chaves já carregam o RoPE absoluto,
    /// então as distâncias relativas consulta/chave se preservam.
    pub fn shift_front(&mut self, drop: usize) -> Result<()> {
        ensure!(
            drop <= self.len,
            "KvCacheGpu::shift_front: {drop} > {} tokens válidos",
            self.len
        );
        if drop == 0 {
            return Ok(());
        }
        let per_token = self.kv_heads() * self.head_dim();
        let keep = self.len - drop;
        for tensor in [&self.keys, &self.values] {
            let base = tensor.buffer.contents().as_ptr() as *mut u16;
            // SAFETY: shared-storage buffer of `cap * per_token` u16 words;
            // `drop + keep <= len <= cap`; ranges may overlap (ptr::copy).
            // SAFETY: invariants upheld by caller; see surrounding context.
            unsafe {
                let base = base.add(tensor.offset / 2);
                std::ptr::copy(base.add(drop * per_token), base, keep * per_token);
            }
        }
        self.len = keep;
        Ok(())
    }

    /// `KvCache::truncate`: O(1) no host — só muda o comprimento lógico. Os
    /// dispatches seguintes reescrevem as posições; a atenção nunca lê além de
    /// `len` (é isso que torna o rollback da V14 bit a bit reproduzível).
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.len,
            "KvCacheGpu::truncate: {len} > {} tokens válidos",
            self.len
        );
        self.len = len;
        Ok(())
    }

    /// Sincroniza o comprimento lógico após dispatches pré-resolvidos
    /// (`DecodePlan` / `VerifyPlan`), validando o cap do cache.
    pub fn set_len(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.cap(),
            "KvCacheGpu::set_len: {len} > cap {}",
            self.cap()
        );
        self.len = len;
        Ok(())
    }

    /// `KvCache::clear`.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Buffer do cache de chaves (leitura do kernel de atenção).
    pub fn keys(&self) -> &GpuTensor {
        &self.keys
    }

    /// Buffer do cache de valores.
    pub fn values(&self) -> &GpuTensor {
        &self.values
    }

    /// Elementos BF16 **válidos** do cache de chaves (`len` tokens; acesso do
    /// host, testes). O buffer tem `cap` tokens; além de `len` há lixo.
    pub fn keys_f32(&self) -> Vec<f32> {
        bf16_words_to_f32(&self.keys.as_bf16_u16()[..self.len * self.kv_heads() * self.head_dim()])
    }

    /// Elementos BF16 válidos do cache de valores (`len` tokens).
    pub fn values_f32(&self) -> Vec<f32> {
        bf16_words_to_f32(
            &self.values.as_bf16_u16()[..self.len * self.kv_heads() * self.head_dim()],
        )
    }

    /// Chaves em `[kv_head, token, head_dim]`, o layout dos dumps MLX.
    pub fn keys_head_major(&self) -> Vec<f32> {
        to_head_major(&self.keys_f32(), self.len, self.kv_heads(), self.head_dim())
    }

    /// Valores em `[kv_head, token, head_dim]`.
    pub fn values_head_major(&self) -> Vec<f32> {
        to_head_major(
            &self.values_f32(),
            self.len,
            self.kv_heads(),
            self.head_dim(),
        )
    }

    /// Raw BF16 byte snapshot of the first `len` tokens (`keys || values`).
    pub fn snapshot_kv_bytes(&self, len: usize) -> Result<Vec<u8>> {
        ensure!(
            len <= self.len && len <= self.cap(),
            "KvCacheGpu::snapshot_kv_bytes: {len} > len {} (cap {})",
            self.len,
            self.cap()
        );
        let words = len * self.kv_heads() * self.head_dim();
        let half_bytes = words * std::mem::size_of::<u16>();
        let mut out = vec![0u8; half_bytes * 2];
        if half_bytes > 0 {
            let k_ptr = self.keys.buffer.contents().as_ptr() as *const u8;
            let v_ptr = self.values.buffer.contents().as_ptr() as *const u8;
            // SAFETY: shared MTLBuffers hold `cap * kv_heads * head_dim` u16 values;
            // `len <= cap` and `half_bytes` fits inside each tensor slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_ptr.add(self.keys.offset),
                    out.as_mut_ptr(),
                    half_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    v_ptr.add(self.values.offset),
                    out.as_mut_ptr().add(half_bytes),
                    half_bytes,
                );
            }
        }
        Ok(out)
    }

    /// Snapshot the last `tail_len` tokens (`keys || values`) as raw BF16 bytes
    /// without mutating the live cache.
    pub fn snapshot_kv_tail_bytes(&self, tail_len: usize) -> Result<Vec<u8>> {
        ensure!(
            tail_len <= self.len && tail_len <= self.cap(),
            "KvCacheGpu::snapshot_kv_tail_bytes: {tail_len} > len {} (cap {})",
            self.len,
            self.cap()
        );
        let start_tok = self.len - tail_len;
        let row_bytes = self.kv_heads() * self.head_dim() * std::mem::size_of::<u16>();
        let byte_off = start_tok * row_bytes;
        let half_bytes = tail_len * row_bytes;
        let mut out = vec![0u8; half_bytes * 2];
        if half_bytes > 0 {
            let k_ptr = self.keys.buffer.contents().as_ptr() as *const u8;
            let v_ptr = self.values.buffer.contents().as_ptr() as *const u8;
            // SAFETY: shared MTLBuffers hold `cap` rows of `row_bytes`;
            // `start_tok + tail_len == self.len <= self.cap()`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_ptr.add(self.keys.offset + byte_off),
                    out.as_mut_ptr(),
                    half_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    v_ptr.add(self.values.offset + byte_off),
                    out.as_mut_ptr().add(half_bytes),
                    half_bytes,
                );
            }
        }
        Ok(out)
    }

    /// Restore a raw BF16 byte snapshot (`keys || values`) for `len` tokens.
    pub fn restore_kv_bytes(&mut self, len: usize, bytes: &[u8]) -> Result<()> {
        ensure!(
            len <= self.cap(),
            "KvCacheGpu::restore_kv_bytes: {len} > cap {}",
            self.cap()
        );
        let words = len * self.kv_heads() * self.head_dim();
        let half_bytes = words * std::mem::size_of::<u16>();
        ensure!(
            bytes.len() == half_bytes * 2,
            "KvCacheGpu::restore_kv_bytes: expected {} bytes for len {len}, got {}",
            half_bytes * 2,
            bytes.len()
        );
        if half_bytes > 0 {
            let k_ptr = self.keys.buffer.contents().as_ptr() as *mut u8;
            let v_ptr = self.values.buffer.contents().as_ptr() as *mut u8;
            // SAFETY: exclusive `&mut self` access; shared MTLBuffers hold `cap` tokens;
            // `len <= cap` and `bytes` length was validated above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    k_ptr.add(self.keys.offset),
                    half_bytes,
                );
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(half_bytes),
                    v_ptr.add(self.values.offset),
                    half_bytes,
                );
            }
        }
        self.len = len;
        Ok(())
    }
}

fn bf16_words_to_f32(words: &[u16]) -> Vec<f32> {
    words
        .iter()
        .map(|&bits| crate::harness::bf16_to_f32(bits))
        .collect()
}

/// Bytes vivos do cache KV int8 assimétrico (K+V `u8` + `scale`/`min` `f16`
/// por grupo de 16): `1 + 2·(2/16) = 1.25` byte por valor contra `2` do BF16
/// (1.60× menor). Helper `const` para o teste de geometria rodar sem
/// dispositivo Metal.
pub const fn kv_int8_bytes(cap: usize, kv_heads: usize, head_dim: usize) -> usize {
    let values = cap * kv_heads * head_dim;
    // K/V `u8` (1 B/elem cada) + 4 buffers `f16` (scales+mins de K e V, 2 B por
    // grupo de 16): `2*values + 4*(values/16)*2 = 2.5*values` = 1.25 B/elem.
    2 * values + 4 * (values / crate::kv_quant::KV_INT8_G16) * 2
}

/// Cache de KV int8 assimétrico `u8` por grupo de 16 ([`crate::kv_quant`]) de
/// uma camada QSA, dono dos próprios buffers — o bloco de construção int8 do
/// `LLMH_KV_DTYPE=int8` (audit #5), isolado do caminho BF16 de [`KvCacheGpu`].
///
/// Layout: `keys`/`values` em `u8` `[cap, kv_heads, head_dim]` e
/// `k_scales`/`v_scales` + `k_mins`/`v_mins` em `f16`
/// `[cap, kv_heads, groups]` guardando `scale = (vmax - vmin) / 255` e o `min`
/// por grupo de 16 (o valor reconstruído é `q * scale + min`). A mesma
/// aritmética vale em CPU ([`crate::kv_quant::quantize_u8_group16_asym`]) e GPU
/// (`k_kv_append_i8` / `k_sdpa_vector_i8` em `k_attn.metal`).
#[derive(Debug, Clone)]
pub struct KvCacheInt8 {
    keys: GpuTensor,
    values: GpuTensor,
    k_scales: GpuTensor,
    v_scales: GpuTensor,
    k_mins: GpuTensor,
    v_mins: GpuTensor,
    kv_heads: usize,
    head_dim: usize,
    cap: usize,
    len: usize,
    groups: usize,
}

impl KvCacheInt8 {
    /// Aloca o cache com `cap` tokens (`head_dim` múltiplo de 16).
    pub fn new(ctx: &MetalContext, kv_heads: usize, head_dim: usize, cap: usize) -> Result<Self> {
        ensure!(
            kv_heads > 0 && head_dim > 0,
            "KvCacheInt8: geometria degenerada"
        );
        ensure!(
            head_dim % crate::kv_quant::KV_INT8_G16 == 0,
            "KvCacheInt8: head_dim {head_dim} deve ser múltiplo de {}",
            crate::kv_quant::KV_INT8_G16
        );
        ensure!(cap > 0, "KvCacheInt8: cap deve ser > 0");
        let groups = head_dim / crate::kv_quant::KV_INT8_G16;
        let value_bytes = cap
            .checked_mul(kv_heads)
            .and_then(|size| size.checked_mul(head_dim))
            .context("KvCacheInt8: tamanho estoura")?;
        let scale_bytes = (value_bytes / crate::kv_quant::KV_INT8_G16) * 2;
        ctx.ensure_buffer_capacity(value_bytes.max(scale_bytes))?;
        let keys_buffer = ctx.buffer_zeros(value_bytes)?;
        let values_buffer = ctx.buffer_zeros(value_bytes)?;
        let k_scales_buffer = ctx.buffer_zeros(scale_bytes)?;
        let v_scales_buffer = ctx.buffer_zeros(scale_bytes)?;
        let k_mins_buffer = ctx.buffer_zeros(scale_bytes)?;
        let v_mins_buffer = ctx.buffer_zeros(scale_bytes)?;
        let value_shape = vec![cap, kv_heads, head_dim];
        let scale_shape = vec![cap, kv_heads, groups];
        Ok(Self {
            keys: GpuTensor::detached(
                "kvcache_i8.keys",
                "gpu",
                keys_buffer,
                0,
                value_shape.clone(),
                loader::DType::U8,
            ),
            values: GpuTensor::detached(
                "kvcache_i8.values",
                "gpu",
                values_buffer,
                0,
                value_shape,
                loader::DType::U8,
            ),
            k_scales: GpuTensor::detached(
                "kvcache_i8.k_scales",
                "gpu",
                k_scales_buffer,
                0,
                scale_shape.clone(),
                loader::DType::F16,
            ),
            v_scales: GpuTensor::detached(
                "kvcache_i8.v_scales",
                "gpu",
                v_scales_buffer,
                0,
                scale_shape.clone(),
                loader::DType::F16,
            ),
            k_mins: GpuTensor::detached(
                "kvcache_i8.k_mins",
                "gpu",
                k_mins_buffer,
                0,
                scale_shape.clone(),
                loader::DType::F16,
            ),
            v_mins: GpuTensor::detached(
                "kvcache_i8.v_mins",
                "gpu",
                v_mins_buffer,
                0,
                scale_shape,
                loader::DType::F16,
            ),
            kv_heads,
            head_dim,
            cap,
            len: 0,
            groups,
        })
    }

    /// Cap configurado na construção.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Cabeças KV do cache.
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Dimensão por cabeça (múltiplo de 16).
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Grupos de 16 por vetor (`head_dim / 16`).
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Tokens válidos no cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `KvCache::clear`.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// `KvCache::truncate`: O(1) no host — só muda o comprimento lógico.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.len,
            "KvCacheInt8::truncate: {len} > {} tokens válidos",
            self.len
        );
        self.len = len;
        Ok(())
    }

    /// Sincroniza o comprimento lógico após o caminho de decode/verify,
    /// validando o cap do cache (mesma checagem de [`KvCacheGpu::set_len`]).
    pub fn set_len(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.cap,
            "KvCacheInt8::set_len: {len} > cap {}",
            self.cap
        );
        self.len = len;
        Ok(())
    }

    /// Restaura um snapshot BF16 bruto (`keys || values`, o layout de
    /// [`KvCacheGpu::snapshot_kv_bytes`]) re-quantizando cada grupo de 16 para
    /// o layout int8 assimétrico do cache (`u8` + `scale`/`min` `f16`, ver
    /// [`crate::kv_quant::quantize_u8_group16_asym`]).
    pub fn restore_from_bf16_bytes(&mut self, len: usize, bytes: &[u8]) -> Result<()> {
        ensure!(
            len <= self.cap,
            "KvCacheInt8::restore_from_bf16_bytes: {len} > cap {}",
            self.cap
        );
        let words = len
            .checked_mul(self.kv_heads)
            .and_then(|size| size.checked_mul(self.head_dim))
            .context("KvCacheInt8::restore_from_bf16_bytes: tamanho estoura")?;
        let half_bytes = words * std::mem::size_of::<u16>();
        ensure!(
            bytes.len() == half_bytes * 2,
            "KvCacheInt8::restore_from_bf16_bytes: expected {} bytes for len {len}, got {}",
            half_bytes * 2,
            bytes.len()
        );
        if len == 0 {
            self.len = 0;
            return Ok(());
        }
        // Metades `keys`/`values` BF16 -> f32 (`bf16 as u32 << 16`).
        let decode_half = |src: &[u8]| -> Vec<f32> {
            src.chunks_exact(2)
                .map(|pair| {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect()
        };
        let k_f32 = decode_half(&bytes[..half_bytes]);
        let v_f32 = decode_half(&bytes[half_bytes..]);
        // `head_dim` é múltiplo de 16 e o layout é `[token, kv_head, head_dim]`,
        // então um único quantize cobre todos os grupos de 16 na ordem exata do
        // buffer `[cap, kv_heads, groups]`.
        let (k_quants, k_scales, k_mins) = crate::kv_quant::quantize_u8_group16_asym(&k_f32);
        let (v_quants, v_scales, v_mins) = crate::kv_quant::quantize_u8_group16_asym(&v_f32);
        let k_ptr = self.keys.buffer.contents().as_ptr() as *mut u8;
        let v_ptr = self.values.buffer.contents().as_ptr() as *mut u8;
        let ks_ptr = self.k_scales.buffer.contents().as_ptr() as *mut u8;
        let vs_ptr = self.v_scales.buffer.contents().as_ptr() as *mut u8;
        let km_ptr = self.k_mins.buffer.contents().as_ptr() as *mut u8;
        let vm_ptr = self.v_mins.buffer.contents().as_ptr() as *mut u8;
        // SAFETY: acesso exclusivo via `&mut self`; os buffers compartilhados
        // guardam `cap` tokens e `len <= cap`, então os slices `words` /
        // `(words / 16) * 2` cabem em cada tensor.
        unsafe {
            std::ptr::copy_nonoverlapping(k_quants.as_ptr(), k_ptr.add(self.keys.offset), words);
            std::ptr::copy_nonoverlapping(v_quants.as_ptr(), v_ptr.add(self.values.offset), words);
            std::ptr::copy_nonoverlapping(
                k_scales.as_ptr().cast::<u8>(),
                ks_ptr.add(self.k_scales.offset),
                k_scales.len() * 2,
            );
            std::ptr::copy_nonoverlapping(
                v_scales.as_ptr().cast::<u8>(),
                vs_ptr.add(self.v_scales.offset),
                v_scales.len() * 2,
            );
            std::ptr::copy_nonoverlapping(
                k_mins.as_ptr().cast::<u8>(),
                km_ptr.add(self.k_mins.offset),
                k_mins.len() * 2,
            );
            std::ptr::copy_nonoverlapping(
                v_mins.as_ptr().cast::<u8>(),
                vm_ptr.add(self.v_mins.offset),
                v_mins.len() * 2,
            );
        }
        self.len = len;
        Ok(())
    }

    /// Bytes vivos do cache (K+V + expoentes; sem padding de arena).
    pub fn byte_size(&self) -> usize {
        kv_int8_bytes(self.cap, self.kv_heads, self.head_dim)
    }

    /// Anexa `rows` linhas `[rows, kv_heads, head_dim]` em f32 no cache int8 a
    /// partir do token `len`. Erro antes do dispatch se não couber.
    pub fn append(
        &mut self,
        rec: &mut Recorder<'_>,
        k: &BufView,
        v: &BufView,
        rows: usize,
    ) -> Result<()> {
        ensure!(rows > 0, "KvCacheInt8::append: rows deve ser > 0");
        let expected = rows * self.kv_heads * self.head_dim;
        ensure!(
            k.elements() == expected && v.elements() == expected,
            "KvCacheInt8::append: k/v com {}/{} elementos, esperado {}",
            k.elements(),
            v.elements(),
            expected
        );
        let new_len = self
            .len
            .checked_add(rows)
            .context("KvCacheInt8: overflow de tokens")?;
        ensure!(
            new_len <= self.cap,
            "cache KV int8 cheio: {new_len} > {}",
            self.cap
        );
        let threads = rows * self.kv_heads * self.groups;
        rec.dispatch(
            &kv_append_i8_key(),
            &[
                (k.buffer(), k.offset()),
                (v.buffer(), v.offset()),
                (self.keys.buffer(), self.keys.offset),
                (self.values.buffer(), self.values.offset),
                (self.k_scales.buffer(), self.k_scales.offset),
                (self.v_scales.buffer(), self.v_scales.offset),
                (self.k_mins.buffer(), self.k_mins.offset),
                (self.v_mins.buffer(), self.v_mins.offset),
            ],
            &[
                self.kv_heads as u32,
                self.len as u32,
                rows as u32,
                self.groups as u32,
            ],
            8,
            DispatchShape::linear(threads.div_ceil(256), 256),
        )?;
        self.len = new_len;
        Ok(())
    }

    /// SDPA densa int8 de token único (`head_dim = 256`, 1 simdgroup por cabeça
    /// de query): lê todos os `len` tokens do cache, softmax online com as
    /// escalas `exp2` por grupo e saída f32 arredondada para BF16.
    pub fn sdpa_vector(
        &self,
        rec: &mut Recorder<'_>,
        q: &BufView,
        out: &BufView,
        heads: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            self.head_dim == QSA_HEAD_DIM,
            "KvCacheInt8::sdpa_vector: exige head_dim={QSA_HEAD_DIM} (recebeu {})",
            self.head_dim
        );
        ensure!(
            heads > 0 && heads.is_multiple_of(self.kv_heads),
            "KvCacheInt8::sdpa_vector: GQA exige heads {heads} múltiplo de kv_heads {}",
            self.kv_heads
        );
        ensure!(self.len > 0, "KvCacheInt8::sdpa_vector: cache vazio");
        let elements = heads * self.head_dim;
        ensure!(
            q.elements() == elements && out.elements() == elements,
            "KvCacheInt8::sdpa_vector: q/out com {}/{} elementos, esperado {}",
            q.elements(),
            out.elements(),
            elements
        );
        rec.dispatch(
            &sdpa_vector_i8_key(),
            &[
                (q.buffer(), q.offset()),
                (self.keys.buffer(), self.keys.offset),
                (self.values.buffer(), self.values.offset),
                (self.k_scales.buffer(), self.k_scales.offset),
                (self.v_scales.buffer(), self.v_scales.offset),
                (self.k_mins.buffer(), self.k_mins.offset),
                (self.v_mins.buffer(), self.v_mins.offset),
                (out.buffer(), out.offset()),
            ],
            &[
                heads as u32,
                self.kv_heads as u32,
                self.len as u32,
                scale.to_bits(),
            ],
            8,
            DispatchShape::linear(heads, 32),
        )
    }
}

fn to_head_major(values: &[f32], tokens: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; tokens * heads * head_dim];
    for head in 0..heads {
        for token in 0..tokens {
            let source = (token * heads + head) * head_dim;
            let destination = (head * tokens + token) * head_dim;
            output[destination..destination + head_dim]
                .copy_from_slice(&values[source..source + head_dim]);
        }
    }
    output
}

/// Geometria de um dispatch de atenção.
///
/// `kv_len` é o total de tokens no cache (`cap` lógico do passo) e `pos0` a
/// posição da linha 0 — a linha `row` atende `pos0 + row + 1` tokens, sempre
/// dentro do cache.
#[derive(Debug, Clone, Copy)]
pub struct SdpaArgs<'a> {
    pub q: &'a BufView,
    pub keys: &'a GpuTensor,
    pub values: &'a GpuTensor,
    pub out: &'a BufView,
    /// Cabeças de query (16 no tronco).
    pub heads: usize,
    pub kv_heads: usize,
    /// Total de tokens no cache (>= `pos0 + rows`).
    pub kv_len: usize,
    /// Posição da linha 0.
    pub pos0: usize,
    /// Linhas de query no passo (decode 1, verify 2..4).
    pub rows: usize,
    /// Scratch parciais/somas/maximos do 2-pass (por passo).
    pub scratch: &'a TwoPassScratch,
}

impl<'a> SdpaArgs<'a> {
    fn validate(&self) -> Result<()> {
        let per_row = head_elements(self.heads)?;
        let q_elements = self.rows * per_row;
        ensure!(
            self.q.elements() == q_elements,
            "sdpa: q tem {} elementos, esperado {}",
            self.q.elements(),
            q_elements
        );
        ensure!(
            self.out.elements() == q_elements,
            "sdpa: out tem {} elementos, esperado {}",
            self.out.elements(),
            q_elements
        );
        ensure!(self.rows > 0, "sdpa: rows deve ser > 0");
        ensure!(self.kv_heads > 0, "sdpa: kv_heads deve ser > 0");
        ensure!(
            self.heads.is_multiple_of(self.kv_heads),
            "sdpa: GQA exige heads {} múltiplo de kv_heads {}",
            self.heads,
            self.kv_heads
        );
        ensure!(
            self.keys.shape == self.values.shape
                && self.keys.shape[0] >= self.kv_len
                && self.keys.shape[1] == self.kv_heads
                && self.keys.shape[2] == QSA_HEAD_DIM,
            "sdpa: cache {:?} incompatível com kv_len={} kv_heads={}",
            self.keys.shape,
            self.kv_len,
            self.kv_heads
        );
        let needed = self
            .pos0
            .checked_add(self.rows)
            .context("sdpa: pos0+rows estoura")?;
        ensure!(
            needed <= self.kv_len,
            "sdpa: pos0 {} + rows {} > kv_len {}",
            self.pos0,
            self.rows,
            self.kv_len
        );
        ensure!(
            self.q.offset().is_multiple_of(4) && self.out.offset().is_multiple_of(4),
            "sdpa: ativações desalinhadas (q+{} out+{})",
            self.q.offset(),
            self.out.offset()
        );
        ensure!(
            self.keys.offset.is_multiple_of(4) && self.values.offset.is_multiple_of(4),
            "sdpa: cache de KV desalinhado"
        );
        Ok(())
    }

    fn scale(&self) -> f32 {
        QSA_ATTENTION_SCALE
    }
}

/// `sdpa_vector` (q_len <= 4): maximo global, `metal::precise::exp`,
/// normalizador em f32 e divisao no fim, num unico passe sobre as chaves. Os
/// scores vem de dots **sequenciais** (um thread por token), bit a bit contra
/// o oraculo.
pub fn sdpa_vector(rec: &mut Recorder<'_>, args: &SdpaArgs<'_>) -> Result<()> {
    args.validate()?;
    rec.dispatch(
        &sdpa_key(false),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (args.out.buffer(), args.out.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.pos0 as u32,
            args.scale().to_bits(),
        ],
        4,
        DispatchShape::linear(args.rows * args.heads, SDPA_PARALLEL_THREADS),
    )
}

/// `sdpa_vector_2pass` (kL >= 1024, E4): 256 blocos de chaves intercaladas com
/// carregamento cooperativo GQA por cabeça KV no passo 1, parciais em **BF16**
/// e somas/maximos em f32; o passo 2 combina em 8 simdgroups pelo maximo
/// global e divide no fim. Dois dispatches, um command buffer.
pub fn sdpa_vector_2pass(rec: &mut Recorder<'_>, args: &SdpaArgs<'_>) -> Result<()> {
    args.validate()?;
    args.scratch.check(args)?;
    let gqa = args.heads / args.kv_heads;
    ensure!(
        (1..=8).contains(&gqa),
        "sdpa_vector_2pass: GQA factor {gqa} fora do limite 1..=8 do kernel"
    );
    rec.dispatch(
        &sdpa_key(true),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (
                args.scratch.partials.buffer(),
                args.scratch.partials.offset(),
            ),
            (args.scratch.sums.buffer(), args.scratch.sums.offset()),
            (args.scratch.maxs.buffer(), args.scratch.maxs.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.pos0 as u32,
            args.scale().to_bits(),
            args.rows as u32,
        ],
        6,
        DispatchShape::linear(
            args.rows * args.kv_heads * (SDPA_2PASS_BLOCKS / 8),
            gqa * 32,
        ),
    )?;
    rec.dispatch(
        &sdpa_combine_key(),
        &[
            (
                args.scratch.partials.buffer(),
                args.scratch.partials.offset(),
            ),
            (args.scratch.sums.buffer(), args.scratch.sums.offset()),
            (args.scratch.maxs.buffer(), args.scratch.maxs.offset()),
            (args.out.buffer(), args.out.offset()),
        ],
        &[args.heads as u32, args.rows as u32],
        4,
        DispatchShape::linear(args.rows * args.heads * 4, SDPA_THREADS * 2),
    )
}

/// Despachante: a partir de `SDPA_2PASS_MIN_KEYS` tokens visiveis, o MLX usa o
/// caminho de dois passes (`scaled_dot_product_attention.cpp:871-879`).
pub fn sdpa(rec: &mut Recorder<'_>, args: &SdpaArgs<'_>) -> Result<()> {
    let visible = args.pos0 + args.rows;
    if visible >= SDPA_2PASS_MIN_KEYS {
        sdpa_vector_2pass(rec, args)
    } else {
        sdpa_vector(rec, args)
    }
}

/// Argumentos da composicao **nao fundida** (q_len > 4): um passo com `rows`
/// linhas de query sobre um cache de `kv_len` tokens, mascara causal com
/// offset `kv_len - rows` (`attn::unfused_row`, receita Sec. 5).
#[derive(Debug, Clone, Copy)]
pub struct UnfusedArgs<'a> {
    pub q: &'a BufView,
    pub keys: &'a GpuTensor,
    pub values: &'a GpuTensor,
    pub out: &'a BufView,
    pub heads: usize,
    pub kv_heads: usize,
    /// Total de tokens no cache (>= `rows`; as linhas ficam no fim).
    pub kv_len: usize,
    /// Linhas de query do passo (> 4).
    pub rows: usize,
}

impl<'a> UnfusedArgs<'a> {
    fn validate(&self) -> Result<()> {
        let per_row = head_elements(self.heads)?;
        let elements = self.rows * per_row;
        ensure!(
            self.q.elements() == elements && self.out.elements() == elements,
            "sdpa_unfused: q/out com {}/{} elementos, esperado {}",
            self.q.elements(),
            self.out.elements(),
            elements
        );
        ensure!(
            self.rows > 4,
            "sdpa_unfused: q_len {} <= 4 usa o sdpa_vector",
            self.rows
        );
        ensure!(self.kv_heads > 0, "sdpa_unfused: kv_heads deve ser > 0");
        ensure!(
            self.heads.is_multiple_of(self.kv_heads),
            "sdpa_unfused: GQA exige heads {} multiplo de kv_heads {}",
            self.heads,
            self.kv_heads
        );
        ensure!(
            self.kv_len >= self.rows,
            "sdpa_unfused: cache com {} tokens < {} linhas",
            self.kv_len,
            self.rows
        );
        ensure!(
            self.keys.shape == self.values.shape
                && self.keys.shape[0] >= self.kv_len
                && self.keys.shape[1] == self.kv_heads
                && self.keys.shape[2] == QSA_HEAD_DIM,
            "sdpa_unfused: cache {:?} incompativel com kv_len={} kv_heads={}",
            self.keys.shape,
            self.kv_len,
            self.kv_heads
        );
        ensure!(
            self.q.offset().is_multiple_of(4) && self.out.offset().is_multiple_of(4),
            "sdpa_unfused: ativacoes desalinhadas (q+{} out+{})",
            self.q.offset(),
            self.out.offset()
        );
        ensure!(
            self.keys.offset.is_multiple_of(4) && self.values.offset.is_multiple_of(4),
            "sdpa_unfused: cache de KV desalinhado"
        );
        Ok(())
    }
}

/// Composicao nao fundida do MLX para q_len > 4 (`attn::unfused_row`).
pub fn sdpa_unfused(rec: &mut Recorder<'_>, args: &UnfusedArgs<'_>) -> Result<()> {
    args.validate()?;
    rec.dispatch(
        &sdpa_unfused_key(),
        &[
            (args.q.buffer(), args.q.offset()),
            (args.keys.buffer(), args.keys.offset),
            (args.values.buffer(), args.values.offset),
            (args.out.buffer(), args.out.offset()),
        ],
        &[
            args.heads as u32,
            args.kv_heads as u32,
            args.kv_len as u32,
            args.rows as u32,
            QSA_ATTENTION_SCALE.to_bits(),
        ],
        4,
        DispatchShape::linear(args.rows * args.heads, SDPA_THREADS),
    )
}
/// `qsa.rs:277-287`: `round_bf16(atendido * sigmoid_bf16(gate))` sobre
/// `[rows, heads, 256]`.
pub fn qsa_output_gate(
    rec: &mut Recorder<'_>,
    attended: &BufView,
    gate: &BufView,
    y: &BufView,
) -> Result<()> {
    ensure!(
        attended.elements() == gate.elements() && attended.elements() == y.elements(),
        "qsa_output_gate: {}/{}/{} elementos",
        attended.elements(),
        gate.elements(),
        y.elements()
    );
    rec.dispatch(
        &output_gate_key(),
        &[
            (attended.buffer(), attended.offset()),
            (gate.buffer(), gate.offset()),
            (y.buffer(), y.offset()),
        ],
        &[attended.elements() as u32],
        3,
        DispatchShape::linear((attended.elements() / 4).div_ceil(256), 256),
    )
}

/// Projeção quantizada **em lote** com a aritmética do `qmm_t` /
/// `qmm_t_splitk` do MLX 0.32.2 (`x` `[rows, K]` → `y` `[rows, N]`).
///
/// O MLX usa este caminho quando `rows >= batch_limit(K, N)` (13 ou 15 no
/// M3 Max); o split-k é o de `mlx_emu::qk::choose_split_k`. Oráculo:
/// `mlx_emu::qk::forward` com `rows >= VL` (que a S4b validou bit a bit
/// contra o MLX). Forma de referência (um thread por saída, sem tiles): é a
/// projeção do prefill do bloco QSA até que o `qmm` tilado da V8b exista.
pub fn qmm_batched(
    rec: &mut Recorder<'_>,
    mat: &crate::k_qmv::Qmat,
    x: &BufView,
    y: &BufView,
    rows: usize,
) -> Result<()> {
    let limit = model::mlx_emu::qk::batch_limit(mat.input, mat.out);
    ensure!(
        rows >= limit,
        "{}: qmm_batched exige rows >= VL={limit} (recebeu {rows}); abaixo disso o MLX usa qmv/qmv_wide",
        mat.weight.name
    );
    ensure!(
        matches!(mat.bits, 4 | 8),
        "{}: bits {} não suportado",
        mat.weight.name,
        mat.bits
    );
    ensure!(
        mat.group_size > 0 && mat.input.is_multiple_of(mat.group_size),
        "{}: K={} não é múltiplo de gs={}",
        mat.weight.name,
        mat.input,
        mat.group_size
    );
    let split_k = model::mlx_emu::qk::choose_split_k(rows, mat.out, mat.input, mat.group_size);
    ensure!(
        (1..=QSA_QMM_MAX_SPLIT_K).contains(&split_k) && mat.input.is_multiple_of(split_k),
        "{}: split_k {split_k} fora do suportado (1..={QSA_QMM_MAX_SPLIT_K})",
        mat.weight.name
    );
    ensure!(
        x.elements() >= rows * mat.input && y.elements() >= rows * mat.out,
        "{}: x/y com {}/{} elementos, esperado {}/{}",
        mat.weight.name,
        x.elements(),
        y.elements(),
        rows * mat.input,
        rows * mat.out
    );
    ensure!(
        x.offset().is_multiple_of(4) && y.offset().is_multiple_of(4),
        "qmm_batched: ativações desalinhadas"
    );
    for tensor in [&mat.weight, &mat.scales, &mat.biases] {
        ensure!(
            tensor.offset % 4 == 0,
            "{}: offset {} não alinhado a 4 B",
            tensor.name,
            tensor.offset
        );
    }
    let total = rows
        .checked_mul(mat.out)
        .context("qmm_batched: rows*N estoura")?;
    ensure!(
        u32::try_from(total).is_ok(),
        "qmm_batched: rows*N não cabe em u32"
    );
    rec.dispatch(
        &PipelineKey::new(KERNEL_QSA_QMM),
        &[
            (x.buffer(), x.offset()),
            (mat.weight.buffer(), mat.weight.offset),
            (mat.scales.buffer(), mat.scales.offset),
            (mat.biases.buffer(), mat.biases.offset),
            (y.buffer(), y.offset()),
        ],
        &[
            mat.input as u32,
            mat.out as u32,
            rows as u32,
            mat.group_size as u32,
            mat.bits as u32,
            split_k as u32,
        ],
        5,
        DispatchShape::linear(total.div_ceil(256), 256),
    )
}

/// Compila os kernels da V7 neste contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_snapshot_tail_bytes_roundtrips_with_restore() {
        let ctx = MetalContext::new().expect("MetalContext");
        let kv_heads = 2usize;
        let head_dim = 4usize;
        let mut src = KvCacheGpu::new(&ctx, kv_heads, head_dim, 8).expect("src");
        let row_elems = kv_heads * head_dim;
        let total = 5usize;
        let mut k_bytes = Vec::with_capacity(total * row_elems * 2);
        let mut v_bytes = Vec::with_capacity(total * row_elems * 2);
        for t in 0..total {
            for i in 0..row_elems {
                k_bytes.extend_from_slice(&((100 + t * 10 + i) as u16).to_le_bytes());
                v_bytes.extend_from_slice(&((500 + t * 10 + i) as u16).to_le_bytes());
            }
        }
        // SAFETY: test owns `src` exclusively and writes within its `cap=8` shared buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(
                k_bytes.as_ptr(),
                src.keys.buffer.contents().as_ptr() as *mut u8,
                k_bytes.len(),
            );
            std::ptr::copy_nonoverlapping(
                v_bytes.as_ptr(),
                src.values.buffer.contents().as_ptr() as *mut u8,
                v_bytes.len(),
            );
        }
        src.set_len(total).expect("set_len");

        let tail = src.snapshot_kv_tail_bytes(2).expect("tail");
        let mut dst = KvCacheGpu::new(&ctx, kv_heads, head_dim, 8).expect("dst");
        dst.restore_kv_bytes(2, &tail).expect("restore");
        assert_eq!(dst.len(), 2);
        let full_dst = dst.snapshot_kv_bytes(2).expect("full_dst");
        assert_eq!(full_dst, tail);
        let start = 3 * row_elems * 2;
        assert_eq!(&tail[..2 * row_elems * 2], &k_bytes[start..]);
        assert_eq!(&tail[2 * row_elems * 2..], &v_bytes[start..]);
    }

    #[test]
    fn kernel_source_has_every_kernel() {
        for kernel in [
            KERNEL_SPLIT_Q_GATE,
            KERNEL_ROPE_PARTIAL,
            KERNEL_NORM_ROPE_PARTIAL,
            KERNEL_KV_APPEND,
            KERNEL_KV_APPEND_I8,
            KERNEL_SDPA_VECTOR,
            KERNEL_SDPA_VECTOR_I8,
            KERNEL_SDPA_2PASS,
            KERNEL_SDPA_2PASS_COMBINE,
            KERNEL_SDPA_UNFUSED,
            KERNEL_ATTN_SPARSE,
            KERNEL_ATTN_SPARSE_2PASS_1,
            KERNEL_ATTN_SPARSE_2PASS_2,
            KERNEL_ATTN_SPARSE_2PASS_1_I8,
            KERNEL_OUTPUT_GATE,
            KERNEL_QSA_QMM,
        ] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        // Os helpers têm nomes próprios: nenhum colide com os de k_qmv/k_elem.
        for helper in ["attn_round_to_bf16", "attn_bf16_at", "attn_sigmoid_bf16"] {
            assert!(KERNEL_SOURCE.contains(helper), "helper {helper} ausente");
        }
        // Os helpers das fatias irmãs são `round_to_bf16` (V1) e `round_bf16_f32`
        // (V3): nenhuma *definição* igual aqui (os nossos são `attn_*`, para que
        // as três bibliotecas possam ser concatenadas num só `MTLLibrary`).
        for foreign in ["float round_to_bf16", "float round_bf16_f32"] {
            assert!(
                !KERNEL_SOURCE.contains(foreign),
                "definição de helper de outra fatia ({foreign}) não pode aparecer aqui"
            );
        }
    }

    #[test]
    fn rope_frequencies_match_the_oracle_expression() {
        let frequencies = rope_inverse_frequencies();
        for (index, &value) in frequencies.iter().enumerate() {
            let exponent = (2 * index) as f32 / QSA_ROTARY_DIM as f32;
            let expected = 1.0f32 / QSA_ROPE_THETA.powf(exponent);
            assert_eq!(value.to_bits(), expected.to_bits(), "frequência {index}");
        }
        // theta^(-2*31/64) ~ 1e-6.8; a primeira é 1.
        assert_eq!(frequencies[0], 1.0);
        assert!(frequencies[QSA_ROTARY_DIM / 2 - 1] < 1e-3);
    }

    #[test]
    fn rope_tables_repeat_every_half_rotation() {
        let (cos, sin) = rope_tables(37);
        for dim in (QSA_ROTARY_DIM / 2)..QSA_ROTARY_DIM {
            assert_eq!(cos[dim].to_bits(), cos[dim - 32].to_bits());
            assert_eq!(sin[dim].to_bits(), sin[dim - 32].to_bits());
        }
        // posição 0 é identidade (cos = 1, sin = 0) em todas as dimensões.
        let (cos_zero, sin_zero) = rope_tables(0);
        assert!(cos_zero.iter().all(|&value| value == 1.0));
        assert!(sin_zero.iter().all(|&value| value == 0.0));
    }

    #[test]
    fn rope_tables_rows_match_the_oracle_tables() {
        for &position in &[0usize, 1, 37, 156, 1024, 2047] {
            let rows = rope_tables_rows(&[position, position + 1]);
            let (cos, sin) = rope_tables(position);
            assert_eq!(rows.len(), 2 * QSA_ROTARY_DIM);
            for frequency in 0..QSA_ROTARY_DIM / 2 {
                assert_eq!(rows[frequency].to_bits(), cos[frequency].to_bits());
                assert_eq!(
                    rows[QSA_ROTARY_DIM / 2 + frequency].to_bits(),
                    sin[frequency].to_bits()
                );
            }
        }
    }

    #[test]
    fn attention_scale_is_one_sixteenth() {
        assert_eq!(QSA_ATTENTION_SCALE, 0.0625);
        assert_eq!(QSA_HEADS / QSA_KV_HEADS, 8, "GQA 16/2 = 8");
    }

    #[test]
    fn two_pass_threshold_matches_the_mlx_dispatch() {
        assert_eq!(SDPA_2PASS_MIN_KEYS, 1024);
        assert_eq!(DEFAULT_KV_CAP, 2048);
        assert_eq!(MAX_KV_CAP, 262_144);
        assert_eq!(SDPA_2PASS_BLOCKS, 256);
        // teto de tokens por bloco do 2-pass: 262144 / 256 = 1024 (o denso só usa até 2048)
        assert_eq!(MAX_KV_CAP / SDPA_2PASS_BLOCKS, 1024);
    }

    #[test]
    fn kv_cache_int8_geometry_near_half_bf16() {
        // Aritmética pura (sem dispositivo Metal): 1 B por valor + escala f16 (2 B)
        // por grupo de 8, K e V — `1 + 2/8 = 1.25` byte por valor contra `2` do BF16.
        let (cap, kv_heads, head_dim) = (DEFAULT_KV_CAP, 2usize, QSA_HEAD_DIM);
        let values = cap * kv_heads * head_dim;
        let bf16_bytes = 4 * values;
        let i8_bytes = kv_int8_bytes(cap, kv_heads, head_dim);
        assert_eq!(i8_bytes, bf16_bytes / 2 + bf16_bytes / 8);
        assert!(i8_bytes < bf16_bytes);
        let ratio = i8_bytes as f64 / bf16_bytes as f64;
        assert!(ratio < 0.65, "int8/bf16 = {ratio}");
        assert!(
            (ratio - (1.0 + 2.0 / 8.0) / 2.0).abs() < 1e-9,
            "ratio={ratio}"
        );
        // Geometria de grupos: head_dim/16 grupos (scale+min) por vetor (1 por 2 lanes de 8 dims).
        assert_eq!(head_dim / crate::kv_quant::KV_INT8_G16, 16);
    }

    #[test]
    #[ignore = "GPU parity test; run under lockf when GPU is idle"]
    fn gpu_kv_cache_int8_matches_bf16() {
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = pipeline_cache(&ctx).expect("compile k_attn.metal");

        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        let n_tokens = 64usize;
        let scale = QSA_ATTENTION_SCALE;

        let mut arena = Arena::new(&ctx.device);
        let mut bf16_cache = KvCacheGpu::new(&ctx, kv_heads, head_dim, n_tokens).unwrap();
        let mut i8_cache = KvCacheInt8::new(&ctx, kv_heads, head_dim, n_tokens).unwrap();

        let mut k_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut v_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut q_data = vec![0.0f32; heads * head_dim];
        for (i, x) in k_data.iter_mut().enumerate() {
            *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
        }
        for (i, x) in v_data.iter_mut().enumerate() {
            *x = (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        for (i, x) in q_data.iter_mut().enumerate() {
            *x = (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02;
        }

        let mut k_in = arena.alloc_f32(k_data.len()).unwrap();
        let mut v_in = arena.alloc_f32(v_data.len()).unwrap();
        let mut q_in = arena.alloc_f32(q_data.len()).unwrap();
        let out_bf16 = arena.alloc_f32(heads * head_dim).unwrap();
        let out_i8 = arena.alloc_f32(heads * head_dim).unwrap();
        k_in.fill_f32(&k_data);
        v_in.fill_f32(&v_data);
        q_in.fill_f32(&q_data);

        // O 1-pass também carrega o scratch em `SdpaArgs` (não o lê).
        let scratch = TwoPassScratch::new(&mut arena, 1, heads).unwrap();

        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            bf16_cache.append(&mut rec, &k_in, &v_in, n_tokens).unwrap();
            let args = SdpaArgs {
                q: &q_in,
                keys: bf16_cache.keys(),
                values: bf16_cache.values(),
                out: &out_bf16,
                heads,
                kv_heads,
                kv_len: n_tokens,
                pos0: n_tokens - 1,
                rows: 1,
                scratch: &scratch,
            };
            sdpa_vector(&mut rec, &args).unwrap();
            rec.commit_and_wait().unwrap();
        }
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            i8_cache.append(&mut rec, &k_in, &v_in, n_tokens).unwrap();
            i8_cache
                .sdpa_vector(&mut rec, &q_in, &out_i8, heads, scale)
                .unwrap();
            rec.commit_and_wait().unwrap();
        }

        let (max_abs, rel_l2) =
            crate::kv_quant::max_abs_and_rel_l2(&out_bf16.as_f32(), &out_i8.as_f32());
        println!("gpu_kv_cache_int8_matches_bf16: max_abs={max_abs} rel_l2={rel_l2}");
        assert!(
            rel_l2 < 0.03,
            "int8 KV sai longe do BF16: max_abs={max_abs} rel_l2={rel_l2}"
        );
    }

    #[test]
    #[ignore = "GPU parity test; run under lockf when GPU is idle"]
    fn gpu_sparse_2pass_i8_matches_bf16() {
        let ctx = MetalContext::new().expect("metal context");
        let pipelines = pipeline_cache(&ctx).expect("compile k_attn.metal");

        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = QSA_HEAD_DIM;
        // kv_len = 130, ratio = 4 -> 32 blocos completos + cauda de 2 tokens
        // ([128, 130)) exercida pela partição 0.
        let n_tokens = 130usize;
        let ratio = 4usize;
        let top_k = 16usize;
        let rows = 1usize;

        let mut arena = Arena::new(&ctx.device);
        let mut bf16_cache = KvCacheGpu::new(&ctx, kv_heads, head_dim, n_tokens).unwrap();
        let mut i8_cache = KvCacheInt8::new(&ctx, kv_heads, head_dim, n_tokens).unwrap();

        let mut k_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut v_data = vec![0.0f32; n_tokens * kv_heads * head_dim];
        let mut q_data = vec![0.0f32; rows * heads * head_dim];
        for (i, x) in k_data.iter_mut().enumerate() {
            *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02;
        }
        for (i, x) in v_data.iter_mut().enumerate() {
            *x = (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02;
        }
        for (i, x) in q_data.iter_mut().enumerate() {
            *x = (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02;
        }

        let mut k_in = arena.alloc_f32(k_data.len()).unwrap();
        let mut v_in = arena.alloc_f32(v_data.len()).unwrap();
        let mut q_in = arena.alloc_f32(q_data.len()).unwrap();
        let out_bf16 = arena.alloc_f32(rows * heads * head_dim).unwrap();
        let out_i8 = arena.alloc_f32(rows * heads * head_dim).unwrap();
        k_in.fill_f32(&k_data);
        v_in.fill_f32(&v_data);
        q_in.fill_f32(&q_data);

        // Seleção determinística: blocos pares 0, 2, ..., 30 (16 dos 32),
        // todos válidos — a mesma lista alimenta os dois caminhos.
        let mut block_ids = arena
            .alloc(rows * top_k, crate::arena::ElementType::U32)
            .unwrap();
        let mut block_valid = arena
            .alloc(rows * top_k, crate::arena::ElementType::U32)
            .unwrap();
        let ids: Vec<u32> = (0..top_k as u32).map(|slot| slot * 2).collect();
        {
            let bytes = block_ids.as_bytes_mut();
            for (i, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                chunk.copy_from_slice(&ids[i].to_ne_bytes());
            }
            for chunk in block_valid.as_bytes_mut().chunks_exact_mut(4) {
                chunk.copy_from_slice(&1u32.to_ne_bytes());
            }
        }

        let scratch = TwoPassScratch::new(&mut arena, rows, heads).unwrap();

        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            bf16_cache.append(&mut rec, &k_in, &v_in, n_tokens).unwrap();
            let args = SparseArgs {
                q: &q_in,
                keys: bf16_cache.keys(),
                values: bf16_cache.values(),
                out: &out_bf16,
                block_ids: &block_ids,
                block_valid: &block_valid,
                heads,
                kv_heads,
                kv_len: n_tokens,
                rows,
                top_k,
                ratio,
            };
            sdpa_sparse_2pass(&mut rec, &args, &scratch).unwrap();
            rec.commit_and_wait().unwrap();
        }
        {
            let mut rec = Recorder::new(&ctx, &pipelines);
            rec.begin_step().unwrap();
            i8_cache.append(&mut rec, &k_in, &v_in, n_tokens).unwrap();
            sdpa_sparse_2pass_i8(
                &mut rec,
                &q_in,
                &i8_cache,
                &out_i8,
                &block_ids,
                &block_valid,
                &scratch,
                heads,
                rows,
                top_k,
                ratio,
            )
            .unwrap();
            rec.commit_and_wait().unwrap();
        }

        let (max_abs, rel_l2) =
            crate::kv_quant::max_abs_and_rel_l2(&out_bf16.as_f32(), &out_i8.as_f32());
        println!("gpu_sparse_2pass_i8_matches_bf16: max_abs={max_abs} rel_l2={rel_l2}");
        assert!(
            rel_l2 < 0.03,
            "esparsa int8 2-pass sai longe do BF16: max_abs={max_abs} rel_l2={rel_l2}"
        );
    }
}
