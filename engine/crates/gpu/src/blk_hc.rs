//! V4b — hiper-conexão (`hc_read`/`hc_write`) na GPU. Owner: V4b (plano V1 §3).
//!
//! Porta da cadeia do oráculo `model::hc::hc_read_with_precision`
//! (`Precision::Bf16Emu`, `hc.rs:253-380`) e `hc_write` (`hc.rs:385-434`),
//! composta com os kernels já validados das fatias irmãs:
//!
//! ```text
//! normed  = grouped_rms_norm(hyper, hc_norm.weight, hidden, eps)   [V3]
//! lowrank = down(normed)        [256 x 8192, BF16]                 [V4a]
//! mix     = silu_jit(round_bf16(lowrank / n_streams))              [V4b]
//! gates   = sigmoid_eager(up(mix))       [8192 x 256, BF16]        [V4a + V3]
//! product = round_bf16(gates * normed)                             [V3]
//! mixed   = mean_streams(product, n_streams, hidden)               [V3]
//! inject  = round_bf16(2 * sigmoid_eager(round_bf16(               [V4b]
//!               block_inject(normed) / n_streams)))   [4 x 8192]   [V4a]
//! ```
//!
//! `hc_write` é um kernel só (`k_hc_write`): produto e soma são fronteiras de
//! tensor BF16 sobre o stream **não normalizado**.
//!
//! Fidelidade ao oráculo, etapa por etapa:
//! - a norma agrupada, os matmuls densos, o sigmoid eager, o `mul_rp` e o
//!   `mean_streams` são os próprios kernels da V3/V4a (T0/T1 nos gates delas);
//! - os três kernels novos deste arquivo (`k_hc_down_silu`, `k_hc_inject`,
//!   `k_hc_write`) estão em `kernels/blk_hc.metal` e reproduzem as fronteiras
//!   BF16 exatas do oráculo (inclusive o quirck do JIT no silu e o sigmoid
//!   **eager** no ramo do inject).
//!
//! O mixer do topo (`model::top_head::top_mixer`) é a MESMA cadeia sem o ramo
//! do inject — exposto como [`HcBlock::read_mixed_only`] e usado pelo
//! bloco de topo.
//!
//! Nenhum peso é copiado: `norm`/`down`/`up`/`block_inject` são tensores do
//! pack realinhado (no-copy). Um `hc_read`/`hc_write` inteiro cabe num único
//! command buffer; não há sincronização dentro do bloco.
//!
//! Fronteiras `rp` do decodificador (`decoder.rs:236-278`): o oráculo aplica
//! `rp` nas saídas dos blocos porque materializa tensores BF16 entre eles. As
//! saídas desta composição já são BF16 (todos os estágios arredondam), então o
//! `rp` do chamador é no-op em `Bf16Emu`; o motor (V9) aplica
//! `k_elem::round_bf16` nas fronteiras de qualquer forma, por simetria.

use anyhow::{Context, Result, ensure};
use backend::{DispatchShape, MetalContext, PipelineCache, PipelineKey, Recorder};

use crate::arena::{Arena, BufView};
use crate::k_attn::sub_f32;
use crate::k_dense;
use crate::k_elem;
use crate::pack::GpuPack;
use crate::pack::GpuTensor;

/// MSL próprio desta fatia (3 kernels).
pub const KERNEL_SOURCE: &str = include_str!("../kernels/blk_hc.metal");

pub const KERNEL_DOWN_SILU: &str = "k_hc_down_silu";
pub const KERNEL_SIGMOID: &str = "k_hc_sigmoid";
pub const KERNEL_INJECT: &str = "k_hc_inject";
pub const KERNEL_WRITE: &str = "k_hc_write";

/// EPS das normas do modelo (`hc.rs:181` e `top_head.rs:16`).
pub const HC_EPS: f32 = 1e-6;
/// Threads por threadgroup dos kernels elemento a elemento desta fatia.
pub const HC_ELEM_THREADS: usize = 256;

/// Geometria do tronco (validada contra o pack em [`HcBlock::open`]).
pub const HC_HIDDEN: usize = 2048;
/// Streams da hiper-conexão (`tile_embed` replica o embedding 4x).
pub const HC_STREAMS: usize = 4;
/// Largura do espaço de baixo posto do mixer (`lowrank`).
pub const HC_LOWRANK: usize = 256;

pub fn down_silu_key() -> PipelineKey {
    PipelineKey::new(KERNEL_DOWN_SILU)
}
pub fn sigmoid_key() -> PipelineKey {
    PipelineKey::new(KERNEL_SIGMOID)
}
pub fn inject_key() -> PipelineKey {
    PipelineKey::new(KERNEL_INJECT)
}
pub fn write_key() -> PipelineKey {
    PipelineKey::new(KERNEL_WRITE)
}

fn elem_shape(n: usize) -> DispatchShape {
    DispatchShape::linear(n.div_ceil(HC_ELEM_THREADS), HC_ELEM_THREADS)
}

/// `mix = silu_jit(round_bf16(x / n_streams))` in-place (elementwise).
pub fn down_silu(rec: &mut Recorder<'_>, x: &mut BufView, n_streams: usize) -> Result<()> {
    ensure!(n_streams > 0, "down_silu: n_streams deve ser > 0");
    let n = x.elements();
    rec.dispatch(
        &down_silu_key(),
        &[(x.buffer(), x.offset()), (x.buffer(), x.offset())],
        &[n as u32, n_streams as u32],
        2,
        elem_shape(n),
    )
}

/// `gates = sigmoid_eager(x)` in-place (elementwise, bit-exato a
/// `mlx_emu::emu::sigmoid_bf16` em toda a grade BF16).
pub fn hc_sigmoid(rec: &mut Recorder<'_>, x: &BufView, y: &BufView) -> Result<()> {
    ensure!(
        x.elements() == y.elements(),
        "hc_sigmoid: x e y com {} e {} elementos",
        x.elements(),
        y.elements()
    );
    let n = x.elements();
    rec.dispatch(
        &sigmoid_key(),
        &[(x.buffer(), x.offset()), (y.buffer(), y.offset())],
        &[n as u32],
        2,
        elem_shape(n),
    )
}

/// `inject = round_bf16(2 * sigmoid_eager(round_bf16(x / n_streams)))` in-place.
pub fn inject_gate(rec: &mut Recorder<'_>, x: &mut BufView, n_streams: usize) -> Result<()> {
    ensure!(n_streams > 0, "inject_gate: n_streams deve ser > 0");
    let n = x.elements();
    rec.dispatch(
        &inject_key(),
        &[(x.buffer(), x.offset()), (x.buffer(), x.offset())],
        &[n as u32, n_streams as u32],
        2,
        elem_shape(n),
    )
}

/// `y = hc_write(hyper, block_out, inject)` (pode ser in-place em `hyper`).
pub fn hc_write(
    rec: &mut Recorder<'_>,
    hyper: &BufView,
    block_out: &BufView,
    inject: &BufView,
    y: &BufView,
    flat: usize,
    hidden: usize,
    n_streams: usize,
) -> Result<()> {
    ensure!(
        flat == hidden * n_streams,
        "hc_write: flat {flat} != hidden {hidden} x n_streams {n_streams}"
    );
    ensure!(
        hyper.elements() == y.elements(),
        "hc_write: hyper e y com {} e {} elementos",
        hyper.elements(),
        y.elements()
    );
    let total = hyper.elements();
    rec.dispatch(
        &write_key(),
        &[
            (hyper.buffer(), hyper.offset()),
            (block_out.buffer(), block_out.offset()),
            (inject.buffer(), inject.offset()),
            (y.buffer(), y.offset()),
        ],
        &[total as u32, flat as u32, hidden as u32, n_streams as u32],
        4,
        elem_shape(total),
    )
}

/// Uma hiper-conexão (attn, mlp ou o mixer do topo) com os pesos do pack.
#[derive(Debug, Clone)]
pub struct HcBlock {
    base: String,
    hidden: usize,
    n_streams: usize,
    lowrank: usize,
    eps: f32,
    norm: GpuTensor,
    down: GpuTensor,
    up: GpuTensor,
    /// `block_inject_weight` — `None` no mixer do topo (que não tem o ramo).
    inject: Option<GpuTensor>,
}

impl HcBlock {
    /// Abre `{base}` com `{input_mix_weight_down,input_mix_weight_up,
    /// block_inject_weight,hc_norm.weight}`.
    ///
    /// `with_inject = false` abre apenas o caminho do mixer (a norma e os dois
    /// matmuls), que é o que `top_mixer` do oráculo executa.
    pub fn open(pack: &GpuPack, base: &str, with_inject: bool) -> Result<Self> {
        let norm = tensor(pack, &format!("{base}.hc_norm.weight"))?;
        let down = tensor(pack, &format!("{base}.input_mix_weight_down.weight"))?;
        let up = tensor(pack, &format!("{base}.input_mix_weight_up.weight"))?;
        let inject = if with_inject {
            Some(tensor(pack, &format!("{base}.block_inject_weight.weight"))?)
        } else {
            None
        };
        Self::from_tensors(base, norm, down, up, inject)
    }

    /// Constrói a partir dos tensores (pack no-copy ou buffer sintético).
    pub fn from_tensors(
        base: &str,
        norm: GpuTensor,
        down: GpuTensor,
        up: GpuTensor,
        inject: Option<GpuTensor>,
    ) -> Result<Self> {
        ensure!(
            norm.dtype == loader::DType::BF16
                && down.dtype == loader::DType::BF16
                && up.dtype == loader::DType::BF16,
            "{base}: norma/down/up devem ser BF16"
        );
        ensure!(
            norm.shape.len() == 1,
            "{base}: hc_norm.weight deve ser 1-D, veio {:?}",
            norm.shape
        );
        ensure!(
            down.shape.len() == 2 && up.shape.len() == 2,
            "{base}: down/up devem ser 2-D [out, in]"
        );
        let lowrank = down.shape[0];
        let flat = down.shape[1];
        ensure!(
            up.shape == vec![flat, lowrank],
            "{base}: up é {:?}, esperado [{flat}, {lowrank}]",
            up.shape
        );
        ensure!(
            norm.elements() == flat,
            "{base}: norma tem {} elementos, esperado {flat}",
            norm.elements()
        );
        let (hidden, n_streams) = if let Some(inject) = &inject {
            ensure!(
                inject.dtype == loader::DType::BF16 && inject.shape.len() == 2,
                "{base}: block_inject deve ser BF16 2-D"
            );
            let streams = inject.shape[0];
            ensure!(
                inject.shape[1] == flat,
                "{base}: inject tem largura {}, esperado {flat}",
                inject.shape[1]
            );
            ensure!(
                flat.is_multiple_of(streams),
                "{base}: flat {flat} não divide por {streams} streams"
            );
            (flat / streams, streams)
        } else {
            // Sem inject (mixer do topo): a geometria vem do down — 4 streams
            // de 2048 no pack. Validada contra HC_STREAMS/HC_HIDDEN abaixo.
            ensure!(
                flat == HC_HIDDEN * HC_STREAMS,
                "{base}: sem inject, flat {flat} deveria ser {} ({} x {})",
                HC_HIDDEN * HC_STREAMS,
                HC_HIDDEN,
                HC_STREAMS
            );
            (HC_HIDDEN, HC_STREAMS)
        };
        ensure!(
            hidden * n_streams == flat && hidden > 0 && n_streams > 0 && lowrank > 0,
            "{base}: geometria inválida hidden={hidden} streams={n_streams} lowrank={lowrank}"
        );
        // Alinhamentos exigidos pelos kernels da V3/V4a (o pack realinhado da
        // V0a alinha tudo a 256 B; buffers sintéticos precisam respeitar).
        for (tensor, label) in [(&norm, "hc_norm"), (&down, "down"), (&up, "up")] {
            ensure!(
                tensor.offset % 4 == 0,
                "{base}.{label}: offset {} não alinhado a 4 B",
                tensor.offset
            );
        }
        ensure!(
            down.offset.is_multiple_of(8) && up.offset.is_multiple_of(8),
            "{base}: down/up no offset {}/{}, não alinhados a 8 B",
            down.offset,
            up.offset
        );
        if let Some(inject) = &inject {
            ensure!(
                inject.offset % 8 == 0,
                "{base}.block_inject: offset {} não alinhado a 8 B",
                inject.offset
            );
        }
        Ok(Self {
            base: base.to_string(),
            hidden,
            n_streams,
            lowrank,
            eps: HC_EPS,
            norm,
            down,
            up,
            inject,
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn n_streams(&self) -> usize {
        self.n_streams
    }
    pub fn lowrank(&self) -> usize {
        self.lowrank
    }
    /// Largura do stream (`n_streams * hidden`).
    pub fn flat(&self) -> usize {
        self.hidden * self.n_streams
    }
    /// EPS da norma (igual ao do oráculo).
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// `hc_read` completo: `(mixed, inject)` a partir do stream `hyper`.
    ///
    /// `out.mixed`/`out.inject` devem ter exatamente `rows` linhas (sub-visões
    /// de um workspace de capacidade maior são aceitas).
    pub fn read(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        ws: &HcWorkspace,
        out: &HcOutputs,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            self.inject.is_some(),
            "{}: bloco sem block_inject não faz hc_read completo",
            self.base
        );
        self.check_geometry(hyper, rows)?;
        ensure!(
            out.mixed.elements() == rows * self.hidden,
            "{}: mixed com {} elementos, esperado {}",
            self.base,
            out.mixed.elements(),
            rows * self.hidden
        );
        ensure!(
            out.inject.elements() == rows * self.n_streams,
            "{}: inject com {} elementos, esperado {}",
            self.base,
            out.inject.elements(),
            rows * self.n_streams
        );
        let inject = sub_f32(&out.inject, rows * self.n_streams)?;
        self.read_into(rec, hyper, ws, &out.mixed, Some(&inject), rows)
    }

    /// Cadeia do `top_mixer`: só o `mixed`, sem o ramo do inject.
    pub fn read_mixed_only(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        ws: &HcWorkspace,
        mixed: &BufView,
        rows: usize,
    ) -> Result<()> {
        self.check_geometry(hyper, rows)?;
        ensure!(
            mixed.elements() == rows * self.hidden,
            "{}: mixed com {} elementos, esperado {}",
            self.base,
            mixed.elements(),
            rows * self.hidden
        );
        self.read_into(rec, hyper, ws, mixed, None, rows)
    }

    /// `hc_write`: soma a saída do bloco nos streams não normalizados.
    ///
    /// `y` pode ser o próprio `hyper` (in-place).
    pub fn write(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        block_out: &BufView,
        inject: &BufView,
        y: &BufView,
        rows: usize,
    ) -> Result<()> {
        let flat = self.flat();
        ensure!(rows >= 1, "{}: hc_write exige rows >= 1", self.base);
        ensure!(
            hyper.elements() == rows * flat
                && y.elements() == rows * flat
                && block_out.elements() == rows * self.hidden
                && inject.elements() == rows * self.n_streams,
            "{}: hc_write com hyper={} y={} block_out={} inject={}, esperado \
             [{rows}, {flat}]/[{rows}, {flat}]/[{rows}, {}]/[{rows}, {}]",
            self.base,
            hyper.elements(),
            y.elements(),
            block_out.elements(),
            inject.elements(),
            self.hidden,
            self.n_streams
        );
        hc_write(
            rec,
            hyper,
            block_out,
            inject,
            y,
            flat,
            self.hidden,
            self.n_streams,
        )
    }

    fn check_geometry(&self, hyper: &BufView, rows: usize) -> Result<()> {
        ensure!(rows >= 1, "{}: rows deve ser >= 1", self.base);
        let expected = rows
            .checked_mul(self.flat())
            .with_context(|| format!("{}: rows*flat estoura", self.base))?;
        ensure!(
            hyper.elements() == expected,
            "{}: hyper com {} elementos, esperado {expected} para rows={rows}",
            self.base,
            hyper.elements()
        );
        ensure!(
            hyper.offset().is_multiple_of(4),
            "{}: hyper no offset {}, não alinhado a 4 B",
            self.base,
            hyper.offset()
        );
        Ok(())
    }

    /// A cadeia compartilhada por [`Self::read`] e [`Self::read_mixed_only`].
    fn read_into(
        &self,
        rec: &mut Recorder<'_>,
        hyper: &BufView,
        ws: &HcWorkspace,
        mixed: &BufView,
        inject_out: Option<&BufView>,
        rows: usize,
    ) -> Result<()> {
        let flat = self.flat();
        let normed = sub_f32(&ws.normed, rows * flat)?;
        let mut mix = sub_f32(&ws.mix, rows * self.lowrank)?;
        let gates = sub_f32(&ws.gates, rows * flat)?;
        let product = sub_f32(&ws.product, rows * flat)?;
        let mixed = sub_f32(mixed, rows * self.hidden)?;

        // 1. norma agrupada (V3): um threadgroup por grupo de `hidden`.
        k_elem::grouped_rms_norm(rec, hyper, &self.norm, &normed, self.hidden, self.eps)?;
        // 2/3. down (V4a) + divisão/silu (V4b), in-place.
        k_dense::matmul(rec, &normed, &self.down, &mix, rows)?;
        down_silu(rec, &mut mix, self.n_streams)?;
        // 4/5. up (V4a) + sigmoid eager exato (V4b), in-place.
        k_dense::matmul(rec, &mix, &self.up, &gates, rows)?;
        hc_sigmoid(rec, &gates, &gates)?;
        // 6/7. produto arredondado (V3) + mean dos streams (V3).
        k_elem::mul_rp(rec, &gates, &normed, &product)?;
        k_elem::mean_streams(rec, &product, &mixed, self.n_streams, self.hidden)?;
        // 8. inject: block_inject (V4a) + 2*sigmoid(÷streams) (V4b).
        if let (Some(inject_out), Some(inject_weight)) = (inject_out, &self.inject) {
            let mut inject_view = sub_f32(inject_out, rows * self.n_streams)?;
            k_dense::matmul(rec, &normed, inject_weight, &inject_view, rows)?;
            inject_gate(rec, &mut inject_view, self.n_streams)?;
        } else if inject_out.is_some() {
            unreachable!("read_into com inject sem peso foi barrado em read()");
        }
        Ok(())
    }
}

/// Workspace de um `HcBlock` para até `capacity` linhas.
#[derive(Debug, Clone)]
pub struct HcWorkspace {
    capacity: usize,
    hidden: usize,
    n_streams: usize,
    lowrank: usize,
    /// Saída da norma agrupada: `[capacity, flat]`.
    pub normed: BufView,
    /// Saída de `down` e entrada de `up`: `[capacity, lowrank]` (o `mix`).
    pub mix: BufView,
    /// Saída de `up` (vira os gates): `[capacity, flat]`.
    pub gates: BufView,
    /// `round_bf16(gates * normed)`: `[capacity, flat]`.
    pub product: BufView,
}

impl HcWorkspace {
    pub fn new(
        arena: &mut Arena,
        capacity: usize,
        hidden: usize,
        n_streams: usize,
        lowrank: usize,
    ) -> Result<Self> {
        ensure!(
            capacity >= 1 && hidden >= 1 && n_streams >= 1 && lowrank >= 1,
            "HcWorkspace: geometria degenerada"
        );
        let flat = hidden * n_streams;
        Ok(Self {
            capacity,
            hidden,
            n_streams,
            lowrank,
            normed: arena.alloc_f32(capacity * flat)?,
            mix: arena.alloc_f32(capacity * lowrank)?,
            gates: arena.alloc_f32(capacity * flat)?,
            product: arena.alloc_f32(capacity * flat)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn n_streams(&self) -> usize {
        self.n_streams
    }
    pub fn lowrank(&self) -> usize {
        self.lowrank
    }
}

/// Saídas de um `hc_read`: `mixed` `[capacity, hidden]` e `inject`
/// `[capacity, n_streams]`.
#[derive(Debug, Clone)]
pub struct HcOutputs {
    pub mixed: BufView,
    pub inject: BufView,
}

impl HcOutputs {
    pub fn new(
        arena: &mut Arena,
        capacity: usize,
        hidden: usize,
        n_streams: usize,
    ) -> Result<Self> {
        ensure!(
            capacity >= 1 && hidden >= 1 && n_streams >= 1,
            "HcOutputs: geometria degenerada"
        );
        Ok(Self {
            mixed: arena.alloc_f32(capacity * hidden)?,
            inject: arena.alloc_f32(capacity * n_streams)?,
        })
    }
}

/// Tensor do pack com o nome completo (`.weight`/`.scales`... já inclusos).
fn tensor(pack: &GpuPack, name: &str) -> Result<GpuTensor> {
    pack.tensor(name)
        .cloned()
        .with_context(|| format!("tensor {name} ausente no pack"))
}

/// Biblioteca MSL combinada dos kernels que [`HcBlock`] codifica: V3 (normas,
/// sigmoid, `mul_rp`, `mean_streams`), V4a (matmuls densos) e V4b (os três
/// kernels deste arquivo).
///
/// Um `PipelineCache` compila **uma** MTLLibrary por fonte; concatenar sem
/// renomear colidiria em `bf16_element` (definido em `k_qmv.metal` e
/// `k_elem.metal`). O shim `#define`/`#undef` renomeia as ocorrências dentro de
/// cada região — transformação mecânica, sem mudança de semântica — e nenhum
/// arquivo de outra fatia é alterado (mesmo padrão de `blk_qsa`).
pub fn kernel_source() -> String {
    let regions: [(&str, &str); 3] = [
        ("ve3b", crate::k_elem::KERNEL_SOURCE),
        ("v4a", crate::k_dense::KERNEL_SOURCE),
        ("v4b", KERNEL_SOURCE),
    ];
    let mut source = String::with_capacity(96 * 1024);
    source.push_str(
        "// Biblioteca combinada do bloco HC: V3 (normas/elementwise) + V4a (denso) + V4b (HC).\n",
    );
    source.push_str("// `bf16_element` é renomeado por região para evitar a redefinição entre k_qmv.metal e k_elem.metal.\n");
    for (label, text) in regions {
        source.push_str(&format!("#define bf16_element {label}_bf16_element\n"));
        source.push_str(text);
        source.push_str("\n#undef bf16_element\n");
    }
    source
}

/// `PipelineCache` combinado (V3 + V4a + V4b) para o bloco HC / mixer.
pub fn pipeline_cache(ctx: &MetalContext) -> Result<PipelineCache> {
    PipelineCache::new(ctx, &kernel_source())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_sources_are_embedded() {
        for kernel in [
            KERNEL_DOWN_SILU,
            KERNEL_SIGMOID,
            KERNEL_INJECT,
            KERNEL_WRITE,
        ] {
            assert!(KERNEL_SOURCE.contains(kernel), "kernel {kernel} ausente");
        }
        assert!(KERNEL_SOURCE.contains("fp contract(off)"));
        assert!(KERNEL_SOURCE.contains("hc_sigmoid_compiled"));
        assert!(
            KERNEL_SOURCE.contains("0x3A8C0000"),
            "quirck do JIT ausente"
        );
    }

    #[test]
    fn combined_source_has_every_kernel_exactly_once() {
        let source = kernel_source();
        for kernel in [
            KERNEL_DOWN_SILU,
            KERNEL_SIGMOID,
            KERNEL_INJECT,
            KERNEL_WRITE,
            k_elem::KERNEL_RMS_NORM_ROW,
            k_elem::KERNEL_SIGMOID_BF16,
            k_elem::KERNEL_MUL_RP,
            k_elem::KERNEL_MEAN_STREAMS,
            k_dense::KERNEL_GEMV_BN1,
            k_dense::KERNEL_GEMV_BN8,
            k_dense::KERNEL_STEEL,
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
    }

    #[test]
    fn geometry_constants_match_the_pack_contract() {
        assert_eq!(HC_HIDDEN * HC_STREAMS, 8192);
        assert_eq!(HC_HIDDEN, model::qsa::HIDDEN_SIZE);
        assert_eq!(HC_EPS, model::qsa::RMS_NORM_EPS);
    }

    /// Kernels V4b sobre tensor **sintético** (sem pack): a aritmética é
    /// comparada a uma reimplementação local do oráculo (`hc.rs`), com o
    /// silu compiled e o sigmoid eager replicados passo a passo. Roda sem
    /// `--ignored` (só precisa de GPU).
    #[test]
    fn synthetic_hc_kernels_match_the_cpu_formula() {
        use crate::harness::{Tier, compare};
        use backend::MetalContext;

        let ctx = match MetalContext::new() {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("skip: no Metal device ({error})");
                return;
            }
        };

        // Oráculo local dos três kernels (réplica passo a passo do `hc.rs`).
        let round = |value: f32| -> f32 {
            let bits = value.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
            f32::from_bits(rounded)
        };
        let sigmoid_eager = |value: f32| -> f32 {
            let exp = round(value.abs().exp());
            let den = round(1.0 + exp);
            let rec = round(1.0 / den);
            if value < 0.0 { rec } else { round(1.0 - rec) }
        };
        let silu_compiled = |value: f32| -> f32 {
            let sigmoid = if value == -6.84375 {
                f32::from_bits(0x3A8C_0000)
            } else {
                sigmoid_eager(value)
            };
            round(value * sigmoid)
        };

        let n_streams = 4usize;
        let hidden = 8usize;
        let flat = hidden * n_streams;
        let rows = 2usize;
        let lowrank = 6usize;
        // Gerador determinístico (LCG), com alguns zeros e o valor do quirck.
        let mut state = 0x1357_9bdfu32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let lowrank_in: Vec<f32> = (0..rows * lowrank)
            .map(|index| {
                if index == 3 {
                    -6.84375 // quirck do JIT no silu
                } else if index % 11 == 0 {
                    0.0
                } else {
                    (next() as i32 as f32) / 2147483648.0 / 8.0
                }
            })
            .collect();
        let inject_in: Vec<f32> = (0..rows * n_streams)
            .map(|index| {
                if index % 7 == 0 {
                    0.0
                } else {
                    (next() as i32 as f32) / 2147483648.0 / 16.0
                }
            })
            .collect();
        let hyper: Vec<f32> = (0..rows * flat)
            .map(|index| {
                if index % 13 == 0 {
                    0.0
                } else {
                    (next() as i32 as f32) / 2147483648.0 / 64.0
                }
            })
            .collect();
        let block_out: Vec<f32> = (0..rows * hidden)
            .map(|_index| (next() as i32 as f32) / 2147483648.0 / 32.0)
            .collect();

        let expected_mix: Vec<f32> = lowrank_in
            .iter()
            .map(|&value| silu_compiled(round(value / n_streams as f32)))
            .collect();
        let expected_inject: Vec<f32> = inject_in
            .iter()
            .map(|&value| round(2.0 * sigmoid_eager(round(value / n_streams as f32))))
            .collect();
        let mut expected_hyper = hyper.clone();
        for row in 0..rows {
            for stream in 0..n_streams {
                let gate = expected_inject[row * n_streams + stream];
                for column in 0..hidden {
                    let index = row * flat + stream * hidden + column;
                    let product = round(gate * block_out[row * hidden + column]);
                    expected_hyper[index] = round(expected_hyper[index] + product);
                }
            }
        }

        let device = ctx.device.clone();
        let mut arena = Arena::new(&device);
        let mut mix_view = arena.alloc_f32(rows * lowrank).expect("mix");
        mix_view.fill_f32(&lowrank_in);
        let mut inject_view = arena.alloc_f32(rows * n_streams).expect("inject");
        inject_view.fill_f32(&inject_in);
        let mut hyper_view = arena.alloc_f32(rows * flat).expect("hyper");
        hyper_view.fill_f32(&hyper);
        let mut block_view = arena.alloc_f32(rows * hidden).expect("block");
        block_view.fill_f32(&block_out);
        let mut write_view = arena.alloc_f32(rows * flat).expect("write");

        // Os kernels V4b não usam pesos: um tensor sintético qualquer satisfaz
        // a assinatura (o dispatch só precisa dos buffers de ativação).
        let pipelines = pipeline_cache(&ctx).expect("compilar kernels V4b");
        let mut recorder = Recorder::new(&ctx, &pipelines);
        recorder.begin_step().expect("begin");
        down_silu(&mut recorder, &mut mix_view, n_streams).expect("down_silu");
        inject_gate(&mut recorder, &mut inject_view, n_streams).expect("inject");
        hc_write(
            &mut recorder,
            &hyper_view,
            &block_view,
            &inject_view,
            &mut write_view,
            flat,
            hidden,
            n_streams,
        )
        .expect("hc_write");
        recorder.commit_and_wait().expect("commit");

        let mix_row = compare(
            Tier::T0,
            "V4b.hc_down_silu_synthetic",
            format!("silu(÷{n_streams}) [{rows}, {lowrank}]"),
            &expected_mix,
            mix_view.as_f32(),
        );
        assert!(mix_row.pass, "down_silu diverge: {mix_row:?}");
        // O valor do quirck do JIT tem de aparecer na saída.
        assert_eq!(
            mix_view.as_f32()[3].to_bits(),
            expected_mix[3].to_bits(),
            "quirck do JIT em -6.84375 não reproduzido"
        );
        let inject_row = compare(
            Tier::T0,
            "V4b.hc_inject_synthetic",
            format!("2*sigmoid(÷{n_streams}) [{rows}, {n_streams}]"),
            &expected_inject,
            inject_view.as_f32(),
        );
        assert!(inject_row.pass, "inject diverge: {inject_row:?}");
        let write_row = compare(
            Tier::T0,
            "V4b.hc_write_synthetic",
            format!("write [{rows}, {flat}]"),
            &expected_hyper,
            write_view.as_f32(),
        );
        assert!(write_row.pass, "hc_write diverge: {write_row:?}");

        // Grade exaustiva de todos os 65 536 padrões BF16 para `k_hc_sigmoid`:
        // garante 0 divergências contra `model::mlx_emu::emu::sigmoid_bf16`
        // (incluindo `x = -6.84375`, onde o `exp` não-`precise` divergia).
        let mut grid_in = Vec::with_capacity(65_536);
        let mut grid_ref = Vec::with_capacity(65_536);
        for raw in 0u32..=0xFFFF {
            let value = f32::from_bits(raw << 16);
            if value.is_nan() {
                continue;
            }
            // Ignora subnormais de f32 (hardware Apple GPU aplica FTZ/DAZ).
            if value != 0.0 && value.abs() < f32::MIN_POSITIVE * 4.0 {
                continue;
            }
            let expected = model::mlx_emu::emu::sigmoid_bf16(value);
            // A GPU Apple zera saídas subnormais (FTZ/DAZ); pule apenas
            // entradas cuja saída esperada é subnormal em f32 (ex. x ≈ -88.5).
            if expected != 0.0 && expected.abs() < f32::MIN_POSITIVE * 4.0 {
                continue;
            }
            grid_in.push(value);
            grid_ref.push(expected);
        }
        let mut sig_in = arena.alloc_f32(grid_in.len()).expect("sig_in");
        sig_in.fill_f32(&grid_in);
        let sig_out = arena.alloc_f32(grid_in.len()).expect("sig_out");
        recorder.begin_step().expect("begin sig");
        hc_sigmoid(&mut recorder, &sig_in, &sig_out).expect("hc_sigmoid");
        recorder.commit_and_wait().expect("commit sig");
        let sig_row = compare(
            Tier::T0,
            "V4b.hc_sigmoid_exhaustive",
            format!("sigmoid eager BF16 [{} valores]", grid_in.len()),
            &grid_ref,
            sig_out.as_f32(),
        );
        assert!(
            sig_row.pass,
            "k_hc_sigmoid diverge na grade BF16: {sig_row:?}"
        );
    }
}
