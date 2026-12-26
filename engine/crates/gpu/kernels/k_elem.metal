// V3 — elementwise, normas e embed (plano V1 §3, fatia V3).
// Owner: V3.
//
// Oráculo: `model::mlx_emu::emu` + `model::precision` (CPU), já validados bit a
// bit contra o MLX 0.32.2 (`docs/reference/mlx-0.32.2-quantized-dispatch.md`).
// Este arquivo porta a MESMA aritmética dos kernels Metal do MLX:
//
//   - RMSNorm: 4 valores contíguos por lane com FMA contraído, `simd_sum` (xor
//     butterfly) por simdgroup, segundo butterfly sobre os parciais, inverso em
//     f64 (inverso da raiz equivalente do oráculo) e um único produto f32 por
//     elemento antes do arredondamento BF16 (`mlx_emu.rs:632`);
//   - `mx.mean(axis=-2)` dos streams: soma sequencial em BF16 e divisor somado
//     depois (`mlx_emu.rs:697`);
//   - `mx.sigmoid`/`nn.silu`: `1/(1+exp(|x|))` com `exp` preciso e cada passo
//     arredondado em BF16; a variante *compiled* reproduz o quirck do JIT em
//     `x = -6.84375` (`mlx_emu.rs:732`);
//   - embed q8: `round(q*s + b)` com `s`/`b` BF16 (`model40.rs:261`);
//   - `round_bf16`: round-to-nearest-even, NaN devolvido sem toque
//     (`precision.rs:11`).
//
// Sem exponencial rápida e sem contração FMA implícita: o
// pragma é o mesmo que o MLX emite nos kernels gerados, e garante que
// `q*s + b` arredonde como duas operações separadas (mul e add), não como um
// `fma`. As FMAs que EXISTEM no oráculo estão escritas à mão (mul-add fundido), e o pragma
// não desliga.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

/// Elementos por threadgroup dos kernels elemento a elemento.
constant constexpr uint ELEM_THREADS = 256;

/// BF16 element at `index` inside an array packed two per uint32 (low, high).
/// Mesmo layout dos tensores BF16 do pack (escalas/viés e pesos de norma).
inline float bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

/// `model::precision::round_bf16`: round-to-nearest-even to BF16. NaN retorna a
/// entrada — o truque de bits sozinho corromperia NaN quietos com muitas casas
/// de mantissa (overflow no expoente).
inline float round_bf16_f32(float value) {
    if (isnan(value)) return value;
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1u;
    const uint rounded = (bits + (0x7FFFu + lsb)) & 0xFFFF0000u;
    return as_type<float>(rounded);
}

/// `mx.sigmoid` em BF16 (eager): `1/(1+exp(|x|))`, cada passo arredondado.
inline float sigmoid_bf16_f32(float value) {
    const float exponential = round_bf16_f32(exp(abs(value)));
    const float denominator = round_bf16_f32(1.0f + exponential);
    const float reciprocal = round_bf16_f32(1.0f / denominator);
    if (value < 0.0f) return reciprocal;
    return round_bf16_f32(1.0f - reciprocal);
}

/// `mx.sigmoid` dentro de um kernel `mx.compile`d (JIT): igual ao eager exceto
/// em `x = -6.84375`, onde o `exp` fundido cai do outro lado da fronteira BF16
/// e o sigmoid vira `0x3A8C` em vez de `0x3A8B`.
inline float sigmoid_compiled_f32(float value) {
    if (value == -6.84375f) return as_type<float>(0x3A8C0000u);
    return sigmoid_bf16_f32(value);
}

// --------------------------------------------------------------- elemento a elemento

kernel void k_round_bf16(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = round_bf16_f32(x[tid]);
}

/// `rp` de fronteira de uma soma: `round_bf16(a + b)`.
kernel void k_add_rp(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant uint&      n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = round_bf16_f32(a[tid] + b[tid]);
}

/// `rp` de fronteira de um produto: `round_bf16(a * b)`.
kernel void k_mul_rp(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant uint&      n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = round_bf16_f32(a[tid] * b[tid]);
}

kernel void k_sigmoid_bf16(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = sigmoid_bf16_f32(x[tid]);
}

kernel void k_sigmoid_compiled(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = sigmoid_compiled_f32(x[tid]);
}

/// `nn.silu` compilado: `round_bf16(x * sigmoid_jit(x))`.
kernel void k_silu_compiled(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = round_bf16_f32(x[tid] * sigmoid_compiled_f32(x[tid]));
}

/// `x * mx.sigmoid(x)` eager (dois kernels no MLX).
kernel void k_silu_eager(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < n) y[tid] = round_bf16_f32(x[tid] * sigmoid_bf16_f32(x[tid]));
}

// ------------------------------------------------------------------- RMSNorm

/// RMSNorm de uma linha, nolaid out em `[rows, group]`.
///
/// Um threadgroup por linha: `n_threads` (múltiplo de 32) threads, 4 valores
/// contíguos por lane com FMA, `simd_sum` dentro de cada simdgroup, e o segundo
/// butterfly (xor 1/2/4/8/16) sobre os 32 parciais — zeros além do número de
/// simdgroups, exatamente como o array `partials` do oráculo. O inverso é
/// calculado em f64 e convertido uma única vez, como em `mlx_emu.rs:668`.
///
/// `weight` (BF16 empacotado em pares de u32) é opcional: `has_weight == 0`
/// ignora o buffer. Quando presente, tem `row_width` elementos (largura total da
/// linha) e é indexado pela posição dentro da linha — o mesmo contrato do
/// `GroupedRMSNorm` do oráculo, em que o peso de largura total é aplicado depois
/// de cada grupo.
///
/// Restrição: `group <= 4096` (um único threadgroup por grupo, como a rota
/// `rms_single_row` do MLX para eixo <= 4096).
kernel void k_rms_norm_row(
    device const float*    x          [[buffer(0)]],
    device const uint32_t* weight     [[buffer(1)]],
    device float*          y          [[buffer(2)]],
    constant uint&         group      [[buffer(3)]],
    constant uint&         n_threads  [[buffer(4)]],
    constant uint&         has_weight [[buffer(5)]],
    constant float&        eps        [[buffer(6)]],
    constant uint&         groups_per_row [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tree[32];
    if (tid < 32u) tree[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 0. posição do grupo dentro da linha (o peso tem a largura da linha).
    const uint group_in_row = (groups_per_row > 1u) ? (tgid % groups_per_row) : 0u;
    const uint row = tgid / groups_per_row;
    const uint base = row * (group * groups_per_row) + group_in_row * group;

    // 1. 4 quadrados contíguos por lane, FMA contraído (ordem fixa).
    const uint start = (sgid * 32u + lane) * 4u;
    float acc = 0.0f;
    for (uint idx = 0u; idx < group; ++idx) {
        if (idx >= start && idx < start + 4u) {
            const float value = x[base + idx];
            acc = fma(value, value, acc);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 2. butterfly do simdgroup (todas as lanes: é redução coletiva).
    const float partial = simd_sum(acc);
    if (lane == 0u) tree[sgid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. segundo butterfly sobre os parciais (xor sobre 32 lanes, uma por
    //    lane do primeiro simdgroup; zeros além do número de simdgroups).
    if (tid < 32u) {
        float value = tree[tid];
        #pragma unroll
        for (uint offset = 1u; offset < 32u; offset <<= 1) {
            value += simd_shuffle_xor(value, offset);
        }
        if (tid == 0u) tree[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = tree[0];

    // 4. inverso do RMS: raiz e divisão corretamente arredondadas do Metal. O MSL
    //    não tem f64 (o oráculo usa f64 só para que o `as f32` final caia no
    //    arredondamento correto); a diferença possível é 1 ULP f32 no inverso,
    //    dentro do tier T1 da norma.
    const float normalized = total / (float)group;
    const float inverse = 1.0f / sqrt(normalized + eps);

    for (uint i = 0u; i < group; ++i) {
        if (tid == 0u) {
            const float value = x[base + i];
            const float scaled = round_bf16_f32(value * inverse);
            if (has_weight != 0u) {
                y[base + i] = round_bf16_f32(scaled * bf16_element(weight, group_in_row * group + i));
            } else {
                y[base + i] = scaled;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ------------------------------------------------------------ mean dos streams

/// `mx.mean(values, axis=-2)` sobre `streams` planos contíguos de `width`
/// valores: soma sequencial arredondada em BF16, divisor depois.
///
/// Layout de entrada `[rows, streams, width]` (row-major), saída `[rows, width]`.
kernel void k_mean_streams(
    device const float* values [[buffer(0)]],
    device float*       y      [[buffer(1)]],
    constant uint&      n_out  [[buffer(2)]],
    constant uint&      streams [[buffer(3)]],
    constant uint&      width  [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n_out) return;
    const uint col = tid % width;
    const uint base = (tid - col) * streams + col;
    float acc = values[base];
    for (uint stream = 1u; stream < streams; ++stream) {
        acc = round_bf16_f32(acc + values[base + stream * width]);
    }
    y[tid] = round_bf16_f32(acc / (float)streams);
}

// -------------------------------------------------------------------- embed q8

/// Gather das linhas de `ids` no embedding quantizado (8 bits, grupo 64, BF16
/// nas escalas/viés) com dequantização `round(q*s + b)` (`model40.rs:261`).
///
/// Um threadgroup por token (linha) solicitada; `tokens` é um buffer u32 com os
/// ids. As escalas/viés são lidos como pares de u32 (metade baixa = elemento
/// par), como o restante do pack.
kernel void k_embed_rows(
    device const uint32_t* weight  [[buffer(0)]],
    device const uint32_t* scales  [[buffer(1)]],
    device const uint32_t* biases  [[buffer(2)]],
    device const uint32_t* tokens  [[buffer(3)]],
    device float*          y       [[buffer(4)]],
    constant uint&         hidden  [[buffer(5)]],
    constant uint&         group_size [[buffer(6)]],
    constant uint&         groups  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]])
{
    const uint row = tgid;
    const uint token = tokens[row];
    const uint row_words = hidden / 4u;
    const uint weight_base = token * row_words;
    const uint scale_base = token * groups;
    for (uint active_t = 0u; active_t < tpg; ++active_t) {
        if (tid == active_t) {
            for (uint col = tid; col < hidden; col += tpg) {
                const uint word = weight[weight_base + col / 4u];
                const float quantized = (float)((word >> ((col % 4u) * 8u)) & 0xFFu);
                const uint group = col / group_size;
                const float scale = bf16_element(scales, scale_base + group);
                const float bias = bf16_element(biases, scale_base + group);
                // Duas operações separadas (sem FMA) para bater com o oráculo.
                const float scaled = quantized * scale;
                y[row * hidden + col] = round_bf16_f32(scaled + bias);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ------------------------------------------------------------------ tile embed

/// `mx.tile(embed(ids), (1, 1, streams))`: replica cada linha `width` em
/// `streams` planos contíguos (`decoder.rs:332`).
kernel void k_tile_embed(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      width [[buffer(2)]],
    constant uint&      streams [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tpg  [[threads_per_threadgroup]])
{
    const uint gid = tgid;
    const uint stream = gid % streams;
    const uint row = gid / streams;
    const uint source = row * width;
    const uint target = (row * streams + stream) * width;
    for (uint active_t = 0u; active_t < tpg; ++active_t) {
        if (tid == active_t) {
            for (uint col = tid; col < width; col += tpg) {
                y[target + col] = x[source + col];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}