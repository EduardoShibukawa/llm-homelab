// owned by V4b — kernels Metal da fatia V4b (HC read/write, top mixer).
// Owner: V4b (plano V1 §3). ORÁCULO: `model::hc` (`hc_read`/`hc_write`) e
// `model::top_head` (`top_mixer`), ambos em `Precision::Bf16Emu`, já validados
// bit a bit contra o MLX 0.32.2 (receita `docs/reference/mlx-0.32.2-quantized-dispatch.md`).
//
// Estes três kernels são as ÚNICAS etapas da cadeia da hiper-conexão que não
// existiam como kernel pronto:
//
// 1. `k_hc_down_silu` = `mix = nn.silu(down(normed) / hc_count)` do oráculo
//    (`hc.rs:~330`): a divisão por `hc_count` arredonda em BF16 (fronteira de
//    tensor) e o `nn.silu` é a variante **compiled** (`x * sigmoid_jit(x)`,
//    com o quirck do JIT em `x = -6.84375`, `mlx_emu.rs:732`). `hc_count` é
//    potência de 2 (4 streams no pack), então a divisão é exata — o
//    arredondamento explícito só garante fidelidade a qualquer `n_streams`.
// 2. `k_hc_inject` = `inject = 2.0 * mx.sigmoid(block_inject(normed) /
//    hc_count)` (`hc.rs:~370`): sigmoid **eager** (`1/(1+exp(|x|))`, cada passo
//    arredondado), NÃO o compiled — é o que o oráculo aplica neste ramo.
// 3. `k_hc_write` = `hyper[s,c,:] + round_bf16(inject[s] * block_out)`
//    (`hc.rs:385-434`): produto e soma são fronteiras de tensor BF16 separadas
//    sobre o stream **não normalizado**.
//
// As outras etapas (norma agrupada, matmuls densos down/up/inject, sigmoid
// eager, `mul_rp` e `mean_streams`) são os kernels já validados da V3 (`k_elem`)
// e da V4a (`k_dense`): a composição está em `blk_hc.rs`.
//
// Sem contração FMA implícita (pragma) e transcendentais precisas (`exp` do
// Metal, não `fast::exp` — o MLX usa o `exp` preciso neste caminho).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

/// `model::precision::round_bf16`: round-to-nearest-even to BF16. NaN devolve
/// a entrada (o truque de bits sozinho corromperia NaN quietos).
inline float hc_round_bf16(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

/// `mlx_emu::emu::sigmoid_bf16` (eager): `1/(1+exp(|x|))` com cada passo
/// arredondado em BF16. Usa `precise::exp` para evitar a divergência de 1 ULP
/// do `exp` padrão do Metal em `x = -6.84375` (`exp(6.84375) = 938.000048`,
/// 1 ULP f32 acima do ponto médio BF16 `938.0`).
inline float hc_sigmoid_bf16(float value) {
    const float exponential = hc_round_bf16(precise::exp(abs(value)));
    const float denominator = hc_round_bf16(1.0f + exponential);
    const float reciprocal = hc_round_bf16(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return hc_round_bf16(1.0f - reciprocal);
}

/// `mlx_emu::emu::sigmoid_bf16_compiled` (JIT): igual ao eager exceto em
/// `x = -6.84375`, onde o `exp` fundido cai do outro lado da fronteira BF16.
inline float hc_sigmoid_compiled(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return hc_sigmoid_bf16(value);
}

/// `mix = nn.silu(down(normed) / hc_count)` — divisão arredondada + silu
/// compilado, elemento a elemento (entrada `[rows, lowrank]`).
kernel void k_hc_down_silu(
    device const float* x       [[buffer(0)]],
    device float*       y       [[buffer(1)]],
    constant uint&      n          [[buffer(2)]],
    constant uint&      n_streams  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const float scaled = hc_round_bf16(x[tid] / (float)n_streams);
    y[tid] = hc_round_bf16(scaled * hc_sigmoid_compiled(scaled));
}

/// `gates = mx.sigmoid(up(mix))` (eager): `hc_sigmoid_bf16`, elemento a
/// elemento (entrada `[rows, flat]`). Substitui `k_elem::sigmoid` nesta cadeia
/// para eliminar a divergência de 1 ULP do `exp` não-`precise` em `-6.84375`.
kernel void k_hc_sigmoid(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = hc_sigmoid_bf16(x[tid]);
}

/// `inject = 2.0 * mx.sigmoid(block_inject(normed) / hc_count)` — sigmoid
/// **eager**, elemento a elemento (entrada `[rows, n_streams]`).
kernel void k_hc_inject(
    device const float* x       [[buffer(0)]],
    device float*       y       [[buffer(1)]],
    constant uint&      n          [[buffer(2)]],
    constant uint&      n_streams  [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const float scaled = hc_round_bf16(x[tid] / (float)n_streams);
    y[tid] = hc_round_bf16(2.0f * hc_sigmoid_bf16(scaled));
}

/// `hc_write`: escreve a saída do bloco nos streams **não normalizados**.
///
/// Grade 1-D sobre `rows * flat` (256 threads por threadgroup, como os
/// elementwise da V3): `row`/`col` vêm de divisão e resto por `flat`. O gate
/// do stream é `inject[row * n_streams + col / hidden]` e o valor do bloco é
/// `block_out[row * hidden + col % hidden]`.
///
/// `y` pode ser o próprio `hyper` (in-place): cada thread lê só o elemento que
/// sobrescreve.
kernel void k_hc_write(
    device const float* hyper     [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject    [[buffer(2)]],
    device float*       y         [[buffer(3)]],
    constant uint&      total      [[buffer(4)]],
    constant uint&      flat       [[buffer(5)]],
    constant uint&      hidden     [[buffer(6)]],
    constant uint&      n_streams  [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= total) return;
    const uint row = tid / flat;
    const uint col = tid - row * flat;
    const uint stream = col / hidden;
    const uint column = col - stream * hidden;
    const float gate = inject[size_t(row) * n_streams + stream];
    const float product = hc_round_bf16(gate * block_out[size_t(row) * hidden + column]);
    y[tid] = hc_round_bf16(hyper[tid] + product);
}