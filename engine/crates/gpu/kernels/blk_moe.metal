// V2b — bloco MoE de decode (M = 1) na GPU (plano V1 §3, fatia V2b).
// Owner: V2b.
//
// A V2b é uma fatia de COMPOSIÇÃO: o roteador (softmax preciso, top-8 estável,
// normalização) e os `gather_qmv` vêm da V2a (`k_gather.metal`), as projeções
// densas vêm da V1 (`k_qmv.metal`) e `silu`/`mul_rp`/`sigmoid` vêm da V3
// (`k_elem.metal`). Aqui existem apenas DOIS kernels — nada é fundido nesta
// fatia (fusões são da V11b):
//
//   k_moe_repeat_row — réplica da linha de entrada nos `pairs` pares
//        (token, expert) do SwitchGLU (`_gather_sort` do MLX:
//        `x.flatten(0, -3)[order // k]`), já com o arredondamento bf16 do
//        `prepare_input` do oráculo (`moe_block.rs`).
//   k_moe_combine    — `(y * scores).sum(axis=-2)` dos experts roteados + shared
//        expert, na ORDEM EXATA de `moe_block::combine` (`moe_block.rs:455`):
//        cada produto e cada soma arredondam em bf16; os 8 slots são somados na
//        ordem de execução (ascendente do `argpartition`, que é a ordem em que
//        `execution_idx`/`execution_weights` chegam); o shared entra por
//        último, como `y = round(y + round(sigmoid(shared_gate) * shared_y))`.
//
// Os helpers têm prefixo `moe_` de propósito: este arquivo é concatenado com
// k_qmv/k_gather/k_elem numa única MTLLibrary (ver `blk_moe::kernel_source`), e
// essas fatias definem `round_to_bf16`/`round_bf16_f32`/`bf16_element` — nome
// único aqui evita redefinição sem renomear arquivo alheio.

#include <metal_stdlib>
using namespace metal;

// Todas as operações aritméricas deste arquivo são separadas (mul e add), como
// as do oráculo: uma FMA contraída arredondaria diferente em bf16.
#pragma clang fp contract(off)

/// `model::precision::round_bf16`: round-to-nearest-even f32 -> bf16, com NaN
/// devolvido sem toque (o truque de bits sozinho corromperia NaN quietos com
/// muitas casas de mantissa: `0x7FFFFFFF + 0x7FFF` estoura o expoente).
inline float moe_round_bf16_f32(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

// ----------------------------------------------------- 1. réplica da entrada

/// `y[pair * k + j] = round_bf16(x[j])` para `pairs` pares.
///
/// É o `_gather_sort` do SwitchGLU do MLX (`switch_layers.py`), que replica a
/// linha do token uma vez por expert selecionado, e o `prepare_input` do
/// oráculo, que arredonda a entrada em bf16 antes de todos os caminhos
/// (router, experts e shared expert). O arredondamento é idempotente: os
/// kernels `qmv`/`gather_qmv` arredondam x de novo ao ler.
kernel void k_moe_repeat_row(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      k [[buffer(2)]],
    constant uint&      pairs [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = pairs * k;
    if (tid >= total) return;
    y[tid] = moe_round_bf16_f32(x[tid % k]);
}

// ------------------------------------------------------------- 2. combine

/// Soma ponderada dos experts roteados + shared expert, uma coluna `j` da
/// largura oculta por thread.
///
/// `experts` é `[slots, hidden]` na ordem de execução (slot 0 = menor
/// probabilidade), `weights` são os pesos normalizados `w = p / Σ p` na mesma
/// ordem, `shared` é a saída do shared expert e `gain` o
/// `sigmoid(shared_expert_gate · x)` (um valor por linha).
///
/// A ordem é a do oráculo, e não uma soma em árvore: o MLX materializa cada
/// adição em bf16 (`(y * scores).sum(axis=-2)`), então uma redução paralela
/// mudaria o resultado.
kernel void k_moe_combine(
    device const float*  experts [[buffer(0)]],
    device const float*  weights [[buffer(1)]],
    device const float*  shared  [[buffer(2)]],
    device const float*  gain    [[buffer(3)]],
    device float*        y       [[buffer(4)]],
    constant uint&       slots   [[buffer(5)]],
    constant uint&       hidden  [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= hidden) return;
    float accumulator = 0.0f;
    for (uint slot = 0; slot < slots; ++slot) {
        const float term =
            moe_round_bf16_f32(weights[slot] * experts[size_t(slot) * hidden + tid]);
        accumulator = moe_round_bf16_f32(accumulator + term);
    }
    // Shared expert por último, com o gate sigmoidal.
    const float shared_term = moe_round_bf16_f32(gain[0] * shared[tid]);
    y[tid] = moe_round_bf16_f32(accumulator + shared_term);
}