//! V3 — kernels elemento a elemento, normas e embed (plano V1 §3, fatia V3).
//!
//! Porta para MSL da aritmética que `model::mlx_emu::emu` e `model::precision`
//! já emulam na CPU (e que foi validada bit a bit contra o MLX 0.32.2):
//! RMSNorm (`rms_norm_row`/`grouped_rms_norm`), `mx.mean` dos streams,
//! sigmoid/silu (eager e JIT), `round_bf16`, somas e produtos de fronteira com
//! arredondamento BF16 (`rp`), o gather do embedding q8 e o `mx.tile` da
//! entrada do decodificador.
//!
//! Nenhuma fusão aqui: normas fundidas em matmul são da V11b.
//!
//! ## Uso
//!
//! Todos os wrappers recebem `BufView` (ativações da arena) e, quando há peso,
//! `GpuTensor` (pack no-copy ou buffer sintético): são eles que sabem o offset
//! dentro do buffer, o que evita o clássico bug de esquecer o `offset` no
//! `setBuffer`.

use anyhow::{Result, anyhow, ensure};

use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::arena::BufView;
use crate::pack::GpuTensor;

/// MSL compilado uma vez por processo (ver `backend::PipelineCache`).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/k_elem.metal");

pub const KERNEL_ROUND_BF16: &str = "k_round_bf16";
pub const KERNEL_ADD_RP: &str = "k_add_rp";
pub const KERNEL_MUL_RP: &str = "k_mul_rp";
pub const KERNEL_SIGMOID_BF16: &str = "k_sigmoid_bf16";
pub const KERNEL_SIGMOID_COMPILED: &str = "k_sigmoid_compiled";
pub const KERNEL_SILU_COMPILED: &str = "k_silu_compiled";
pub const KERNEL_SILU_EAGER: &str = "k_silu_eager";
pub const KERNEL_RMS_NORM_ROW: &str = "k_rms_norm_row";
pub const KERNEL_MEAN_STREAMS: &str = "k_mean_streams";
pub const KERNEL_EMBED_ROWS: &str = "k_embed_rows";
pub const KERNEL_TILE_EMBED: &str = "k_tile_embed";

/// Threads por threadgroup dos kernels elemento a elemento.
pub const ELEM_THREADS: usize = 256;
/// Threads por threadgroup do gather de embedding / tile (largura da linha).
pub const ROW_THREADS: usize = 256;
/// Grupo máximo suportado num único threadgroup (rota `rms_single_row`).
pub const MAX_NORM_GROUP: usize = 4096;
/// EPS padrão das normas do modelo (`gdn.rs`/`qsa.rs`/`ple.rs`/`hc.rs`).
pub const RMS_NORM_EPS: f32 = 1e-6;
/// Tamanho de grupo do embedding (8 bits, `model40.rs`).
pub const EMBED_GROUP_SIZE: usize = 64;

pub fn round_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ROUND_BF16)
}
pub fn add_key() -> PipelineKey {
    PipelineKey::new(KERNEL_ADD_RP)
}
pub fn mul_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MUL_RP)
}
pub fn sigmoid_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SIGMOID_BF16)
}
pub fn sigmoid_compiled_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SIGMOID_COMPILED)
}
pub fn silu_compiled_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SILU_COMPILED)
}
pub fn silu_eager_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SILU_EAGER)
}
pub fn rms_norm_key() -> PipelineKey {
    PipelineKey::new(KERNEL_RMS_NORM_ROW)
}
pub fn mean_streams_key() -> PipelineKey {
    PipelineKey::new(KERNEL_MEAN_STREAMS)
}
pub fn embed_rows_key() -> PipelineKey {
    PipelineKey::new(KERNEL_EMBED_ROWS)
}
pub fn tile_embed_key() -> PipelineKey {
    PipelineKey::new(KERNEL_TILE_EMBED)
}

/// Threads de um threadgroup de RMSNorm para `group` (múltiplo de 32, >= 32) e
/// número de simdgroups — a mesma conta do oráculo (`group/4` threads,
/// `ceil(threads/32)` simdgroups).
pub fn norm_threads(group: usize) -> (usize, usize) {
    let threads = group.div_ceil(4).max(32);
    let padded = threads.div_ceil(32) * 32;
    (padded, padded / 32)
}

fn elem_shape(n: usize) -> DispatchShape {
    DispatchShape::linear(n.div_ceil(ELEM_THREADS), ELEM_THREADS)
}

/// `y = round_bf16(x)` — o `rp` das fronteiras de tensor.
pub fn round_bf16(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(x, y, "round_bf16")?;
    rec.dispatch(
        &round_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[x.elements() as u32],
        2,
        elem_shape(x.elements()),
    )
}

/// `y = round_bf16(a + b)`.
pub fn add_rp(rec: &mut Recorder<'_>, a: &BufView, b: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(a, y, "add_rp")?;
    ensure_same_len(a, b, "add_rp")?;
    rec.dispatch(
        &add_key(),
        &[
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (y.buffer(), y.offset()),
        ],
        &[a.elements() as u32],
        3,
        elem_shape(a.elements()),
    )
}

/// `y = round_bf16(a * b)`.
pub fn mul_rp(rec: &mut Recorder<'_>, a: &BufView, b: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(a, y, "mul_rp")?;
    ensure_same_len(a, b, "mul_rp")?;
    rec.dispatch(
        &mul_key(),
        &[
            (a.buffer(), a.offset()),
            (b.buffer(), b.offset()),
            (y.buffer(), y.offset()),
        ],
        &[a.elements() as u32],
        3,
        elem_shape(a.elements()),
    )
}

/// `y = mx.sigmoid(x)` em BF16 (eager).
pub fn sigmoid(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(x, y, "sigmoid")?;
    rec.dispatch(
        &sigmoid_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[x.elements() as u32],
        2,
        elem_shape(x.elements()),
    )
}

/// `y = mx.sigmoid(x)` como vista dentro de um kernel `mx.compile`d (JIT): a
/// única diferença é o quirck em `x = -6.84375`.
pub fn sigmoid_compiled(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(x, y, "sigmoid_compiled")?;
    rec.dispatch(
        &sigmoid_compiled_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[x.elements() as u32],
        2,
        elem_shape(x.elements()),
    )
}

/// `y = nn.silu(x)` compilado: `round_bf16(x * sigmoid_jit(x))`.
pub fn silu(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(x, y, "silu")?;
    rec.dispatch(
        &silu_compiled_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[x.elements() as u32],
        2,
        elem_shape(x.elements()),
    )
}

/// `y = x * mx.sigmoid(x)` eager (dois kernels no MLX).
pub fn silu_eager(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure_same_len(x, y, "silu_eager")?;
    rec.dispatch(
        &silu_eager_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[x.elements() as u32],
        2,
        elem_shape(x.elements()),
    )
}

/// RMSNorm de cada grupo contíguo de `group` elementos de `x`
/// (`mx.fast.rms_norm(x, weight, eps)` quando há peso, senão apenas a
/// normalização). `x` é `[rows * group]` e `y` tem o mesmo tamanho.
///
/// `weight` é um tensor BF16 de `group` elementos (o pack guarda as normas em
/// BF16); `None` corresponde ao `None` de `GroupedRMSNorm`.
pub fn rms_norm_row(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: Option<&GpuTensor>,
    y: &BufView,
    group: usize,
    eps: f32,
) -> Result<()> {
    ensure!(group > 0, "rms_norm_row: group deve ser > 0");
    ensure!(
        group <= MAX_NORM_GROUP,
        "rms_norm_row: group {group} acima de {MAX_NORM_GROUP} (a rota rms_single_row \
         do MLX usa um threadgroup por grupo)"
    );
    let rows = ensure_grouped(x, y, group, "rms_norm_row")?;
    if let Some(weight) = weight {
        // O peso cadenseia a um grupo só (q_norm/k_norm, norma do GDN).
        ensure!(
            weight.elements() == group,
            "peso {} tem {} elementos, esperado {group}",
            weight.name,
            weight.elements()
        );
        ensure!(
            weight.offset % 4 == 0,
            "peso {} no offset {}, não alinhado a 4 B",
            weight.name,
            weight.offset
        );
    }
    rms_norm_dispatch(
        rec,
        x,
        weight.is_some(),
        weight_binding(weight, x),
        y,
        group,
        eps,
        1,
        rows,
    )
}

/// `GroupedRMSNorm`: grupos contíguos de `group` com o peso de **largura
/// total da linha** aplicado depois — o mesmo kernel de [`rms_norm_row`], com as
/// checagens de forma do `mlx_emu::emu::grouped_rms_norm` (o peso de uma linha,
/// e `x` com quantas linhas forem).
pub fn grouped_rms_norm(
    rec: &mut Recorder<'_>,
    x: &BufView,
    weight: &GpuTensor,
    y: &BufView,
    group: usize,
    eps: f32,
) -> Result<()> {
    ensure!(group > 0, "grouped_rms_norm: group deve ser > 0");
    ensure!(
        group <= MAX_NORM_GROUP,
        "grouped_rms_norm: group {group} acima de {MAX_NORM_GROUP}"
    );
    ensure!(
        weight.elements().is_multiple_of(group),
        "peso {} tem {} elementos, não é múltiplo do grupo {group}",
        weight.name,
        weight.elements()
    );
    ensure!(
        weight.offset.is_multiple_of(4),
        "peso {} no offset {}, não alinhado a 4 B",
        weight.name,
        weight.offset
    );
    let groups_per_row = weight.elements() / group;
    let rows = ensure_grouped(x, y, weight.elements(), "grouped_rms_norm")?;
    rms_norm_dispatch(
        rec,
        x,
        true,
        weight_binding(Some(weight), x),
        y,
        group,
        eps,
        groups_per_row,
        rows * groups_per_row,
    )
}

/// Buffer do peso, ou o próprio `x` quando não há peso (o kernel só lê o peso
/// quando `has_weight != 0`). Nunca devolve `None`: `x` sempre existe.
fn weight_binding<'a>(
    weight: Option<&'a GpuTensor>,
    x: &'a BufView,
) -> (&'a ProtocolObject<dyn MTLBuffer>, usize) {
    match weight {
        Some(weight) => (weight.buffer(), weight.offset),
        None => (x.buffer(), x.offset()),
    }
}

#[allow(clippy::too_many_arguments)]
fn rms_norm_dispatch(
    rec: &mut Recorder<'_>,
    x: &BufView,
    has_weight: bool,
    weight: (&ProtocolObject<dyn MTLBuffer>, usize),
    y: &BufView,
    group: usize,
    eps: f32,
    groups_per_row: usize,
    threadgroups: usize,
) -> Result<()> {
    let (threads, simdgroups) = norm_threads(group);
    debug_assert!(
        (1..=32).contains(&simdgroups),
        "grupo {group} exige {simdgroups} simdgroups"
    );
    rec.dispatch(
        &rms_norm_key(),
        &[
            (x.buffer(), x.offset()),
            weight,
            (y.buffer(), y.offset()),
        ],
        &[
            group as u32,
            threads as u32,
            u32::from(has_weight),
            eps.to_bits(),
            groups_per_row as u32,
        ],
        3,
        DispatchShape::linear(threadgroups, threads),
    )
}

/// `mx.mean(values, axis=-2)` sobre `streams` planos contíguos de `width`.
/// Entrada `[rows, streams, width]`, saída `[rows, width]`.
pub fn mean_streams(
    rec: &mut Recorder<'_>,
    values: &BufView,
    y: &BufView,
    streams: usize,
    width: usize,
) -> Result<()> {
    ensure!(streams > 0, "mean_streams: streams deve ser > 0");
    ensure!(width > 0, "mean_streams: width deve ser > 0");
    ensure!(
        values.elements().is_multiple_of(streams * width),
        "mean_streams: {} valores não preenchem {} streams x {width}",
        values.elements(),
        streams
    );
    let rows = values.elements() / (streams * width);
    ensure!(
        y.elements() == rows * width,
        "mean_streams: saída com {} elementos, esperado {}",
        y.elements(),
        rows * width
    );
    let n_out = rows * width;
    rec.dispatch(
        &mean_streams_key(),
        &[(values.buffer(), values.offset()), (y.buffer(), y.offset())],
        &[n_out as u32, streams as u32, width as u32],
        2,
        elem_shape(n_out),
    )
}

/// Gather do embedding quantizado (8 bits / grupo 64 / BF16) para os `ids` do
/// buffer `tokens`, com dequantização `round(q*s + b)`.
///
/// `weight` é `[vocab, hidden/4]` U32; `scales`/`biases` são `[vocab,
/// hidden/EMBED_GROUP_SIZE]` BF16. A saída é `[ids, hidden]` BF16 (f32 com os
/// bits altos zerados).
#[allow(clippy::too_many_arguments)]
pub fn embed_rows(
    rec: &mut Recorder<'_>,
    weight: &GpuTensor,
    scales: &GpuTensor,
    biases: &GpuTensor,
    tokens: &BufView,
    y: &BufView,
    hidden: usize,
) -> Result<()> {
    ensure!(
        hidden.is_multiple_of(4) && hidden.is_multiple_of(EMBED_GROUP_SIZE),
        "embed_rows: hidden {hidden} não é múltiplo de 4 e de {EMBED_GROUP_SIZE}"
    );
    let row_words = hidden / 4;
    let groups = hidden / EMBED_GROUP_SIZE;
    ensure!(
        weight.shape.len() == 2 && weight.shape[1] == row_words,
        "peso {} tem shape {:?}, esperado [vocab, {row_words}]",
        weight.name,
        weight.shape
    );
    for (tensor, label) in [(scales, "scales"), (biases, "biases")] {
        ensure!(
            tensor.shape == scales.shape && tensor.shape[1] == groups,
            "{label} {} tem shape {:?}, esperado [vocab, {groups}]",
            tensor.name,
            tensor.shape
        );
    }
    let vocab = weight.shape[0];
    ensure!(
        scales.shape[0] == vocab && biases.shape[0] == vocab,
        "vocabulário inconsistente: peso {vocab}, escalas {}, viéses {}",
        scales.shape[0],
        biases.shape[0]
    );
    for tensor in [weight, scales, biases] {
        ensure!(
            tensor.offset % 4 == 0,
            "{} no offset {}, não alinhado a 4 B",
            tensor.name,
            tensor.offset
        );
    }
    let rows = tokens.elements();
    ensure!(
        y.elements() == rows * hidden,
        "embed_rows: saída com {} elementos, esperado {} x {hidden}",
        y.elements(),
        rows
    );
    // O id é lido no kernel na GPU; a validação de vocabulário é feita aqui
    // para o erro sair antes do dispatch (caminho de usuário, sem unwrap).
    for &id in tokens.as_u32().iter() {
        ensure!(
            (id as usize) < vocab,
            "token id {id} fora do vocabulário ({vocab})"
        );
    }
    rec.dispatch(
        &embed_rows_key(),
        &[
            (weight.buffer(), weight.offset),
            (scales.buffer(), scales.offset),
            (biases.buffer(), biases.offset),
            (tokens.buffer(), tokens.offset()),
            (y.buffer(), y.offset()),
        ],
        &[hidden as u32, EMBED_GROUP_SIZE as u32, groups as u32],
        5,
        DispatchShape::linear(rows, ROW_THREADS),
    )
}

/// `mx.tile(embed(ids), (1, 1, streams))`: replica cada linha de `width`
/// elementos em `streams` planos contíguos. Entrada `[rows, width]`, saída
/// `[rows, streams, width]`.
pub fn tile_embed(
    rec: &mut Recorder<'_>,
    x: &BufView,
    y: &BufView,
    width: usize,
    streams: usize,
) -> Result<()> {
    ensure!(width > 0 && streams > 0, "tile_embed: width/streams > 0");
    ensure!(
        x.elements().is_multiple_of(width),
        "tile_embed: {} valores não preenchem linhas de {width}",
        x.elements()
    );
    let rows = x.elements() / width;
    let flat = rows
        .checked_mul(streams)
        .and_then(|value| value.checked_mul(width))
        .ok_or_else(|| anyhow!("tile_embed: tamanho de saída estoura"))?;
    ensure!(
        y.elements() == flat,
        "tile_embed: saída com {} elementos, esperado {flat}",
        y.elements()
    );
    ensure!(
        flat <= u32::MAX as usize,
        "tile_embed: {flat} elementos não cabem no índice de 32 bits do kernel"
    );
    rec.dispatch(
        &tile_embed_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[width as u32, streams as u32],
        2,
        DispatchShape::linear(rows * streams, ROW_THREADS),
    )
}

fn ensure_same_len(a: &BufView, b: &BufView, label: &str) -> Result<()> {
    ensure!(
        a.elements() == b.elements(),
        "{label}: {} e {} elementos",
        a.elements(),
        b.elements()
    );
    Ok(())
}

/// Confere `x`/`y` como `[rows, group]` e devolve `rows`.
fn ensure_grouped(x: &BufView, y: &BufView, group: usize, label: &str) -> Result<usize> {
    ensure_same_len(x, y, label)?;
    ensure!(
        x.elements().is_multiple_of(group),
        "{label}: {} valores não preenchem grupos de {group}",
        x.elements()
    );
    Ok(x.elements() / group)
}

/// Compila os kernels da V3 neste contexto.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, KERNEL_SOURCE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_threads_match_the_oracle_partition() {
        // `group/4` threads, arredondados para múltiplo de 32 (o oráculo faz
        // `ceil(threads/32)` simdgroups).
        assert_eq!(norm_threads(8), (32, 1));
        assert_eq!(norm_threads(128), (32, 1));
        assert_eq!(norm_threads(130), (64, 2));
        assert_eq!(norm_threads(2048), (512, 16));
        assert_eq!(norm_threads(4096), (1024, 32));
        // `group` que não é múltiplo de 4 continua coberto: as lanes extras não
        // leem nada (mesma semântica do bounds check do oráculo).
        assert_eq!(norm_threads(6), (32, 1));
    }

    #[test]
    fn msl_keeps_the_exact_arithmetic_contract() {
        // Redução xor explícita (2º butterfly) e `exp` preciso; transcendentais
        // rápidas, inversa rápida de raiz e contração implícita são proibidas
        // pela receita de precisão (`docs/reference/...quantized-dispatch.md`).
        assert!(KERNEL_SOURCE.contains("simd_shuffle_xor"));
        assert!(KERNEL_SOURCE.contains("simd_sum"));
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
        assert!(!KERNEL_SOURCE.contains("fast::"));
        assert!(!KERNEL_SOURCE.contains("rsqrt"));
        // A única FMA explícita é a da norma (o oráculo contrai o quadrado por
        // thread com `mul_add`); o embed usa mul e add separados.
        assert_eq!(KERNEL_SOURCE.matches("fma(").count(), 1);
    }

    #[test]
    fn kernel_sources_are_embedded() {
        for kernel in [
            KERNEL_ROUND_BF16,
            KERNEL_ADD_RP,
            KERNEL_MUL_RP,
            KERNEL_SIGMOID_BF16,
            KERNEL_SIGMOID_COMPILED,
            KERNEL_SILU_COMPILED,
            KERNEL_SILU_EAGER,
            KERNEL_RMS_NORM_ROW,
            KERNEL_MEAN_STREAMS,
            KERNEL_EMBED_ROWS,
            KERNEL_TILE_EMBED,
        ] {
            assert!(
                KERNEL_SOURCE.contains(kernel),
                "kernel {kernel} ausente do MSL"
            );
        }
    }

    #[test]
    fn element_threads_are_multiple_of_32() {
        // Reduções simd_sum/simd_shuffle_xor exigem simdgroups completos.
        assert_eq!(ELEM_THREADS % 32, 0);
        assert_eq!(ROW_THREADS % 32, 0);
        assert_eq!(elem_shape(0).threadgroups.width, 0);
        assert_eq!(elem_shape(257).threadgroups.width, 2);
    }
}