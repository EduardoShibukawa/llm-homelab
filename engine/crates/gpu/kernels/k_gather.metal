// owned by V2a
// V2a — router MoE na GPU (softmax preciso + top-8 estável + normalização dos
// pesos) e `gather_qmv` dos experts 3-D `[E, out, kpacked]` (M = 1 por par).
// Owner: V2a (plano V1 §3). Portas fiéis do MLX 0.32.2 no M3 Max
// (`applegpu_g15s`), receita autoritativa:
// docs/reference/mlx-0.32.2-quantized-dispatch.md §4 (qmv/gather_qmv), §6
// (softmax preciso e argsort estável).
//
// 1. `k_router_softmax` = `block_softmax_precise_bfloat16` (`softmax.h:10-90`):
//    cada thread lê N_READS = 4 valores, máximo via `simd_max` + redução entre
//    simdgroups, `e = fast::exp(x - max)` em f32, soma sequencial dos 4 por
//    thread, `simd_sum` e redução entre simdgroups, multiplicação pelo
//    **recíproco** e um único arredondamento bf16 na saída. `fast::exp` é o
//    mesmo `exp` do MLX (não usar `expf` preciso aqui — ver §6 da receita).
// 2. `k_router_topk` = a semântica do argsort **estável** do MLX (rede bitônica
//    sobre (probabilidade, índice), comparador lexicográfico estrito) seguida
//    de `argpartition(kth=-k)[..., -k:]`: os últimos `k` da ordem ascendente.
//    Consequência: no empate da fronteira vence o **índice maior**; dentro da
//    seleção a ordem é ascendente por (prob, índice). O kernel escreve as duas
//    ordens: `idx_desc` (ordem pública, igual a `select_topk` do oráculo) e
//    `idx_asc` (ordem de execução, igual ao `argpartition`).
// 3. `k_router_norm` = `norm_topk_prob=True` do MLX (`w = p / Σ p`), com as
//    fronteiras bf16 da referência: a soma é sequencial de 8 em 8 **em bf16**
//    na ordem de execução (ascendente), e a divisão arredonda uma vez. É o
//    `normalize_weights_with(..., Bf16Emu)` do oráculo (`moe_block.rs:443`).
// 4. `k_gather_qmv_*` = `gather_qmv` (`Q.h`, `Q.cpp:1905`): um par
//    (token, expert) por threadgroup, o índice do expert vem de um **buffer
//    GPU** (nenhum readback) e desloca o ponteiro do peso/scales/biases do
//    expert `[E, out, kpacked]`. A aritmética é a porta literal de
//    `qmv_fast_impl`/`qmv_impl` da V1 — mesma ordem de soma, mesmo
//    `fma(scale, accum, sum*bias)`, mesmo `simd_sum` xor, mesmo arredondamento
//    único — porque o SwitchGLU passa M = 1 por par e o MLX **nunca** usa
//    `qmv_wide` nesse caminho (ver §2 da receita).
//
// Os helpers de peso (`round_to_bf16`, `bf16_element`, `word_half`,
// `load_qmv_x`, `qdot_full`, `qdot_partial`) são cópia fiel dos de
// `kernels/k_qmv.metal` (V1): cada arquivo MSL é compilado isolado pelo
// `PipelineCache`, então a porta precisa ser repetida para não divergir.

#include <metal_stdlib>
using namespace metal;

// O kernel porte a MESMA aritmética do MLX: sem contração FMA escondida, para
// que a ordem de soma do oráculo (Rust, sem contração) seja reproduzida bit a
// bit. Habilitado depois de o teste sintético do gather acusar 1 ULP bf16 em
// ~0,26% dos elementos exatamente onde o compilador fundia x*q + x*q
// (plano V1 §2: "Se uma contração FMA impedir o T0, documentar e aplicar
// #pragma METAL fp contract(off)").
#pragma METAL fp contract(off)

constant constexpr uint SIMD_WIDTH = 32;
constant constexpr uint NUM_SIMDGROUPS_PER_TG = 2;
constant constexpr uint RESULTS_PER_SIMDGROUP = 4;
constant constexpr uint ROWS_PER_THREADGROUP = NUM_SIMDGROUPS_PER_TG * RESULTS_PER_SIMDGROUP;

// Arredondamento RNE f32 -> bf16 (bits altos). Espelha `bf16_bits` do harness
// Rust e o `round_bf16` do oráculo CPU: mesmo resultado bit a bit.
inline float round_to_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint lsb = (bits >> 16) & 1;
    return as_type<float>(((bits + 0x7FFFu + lsb) >> 16) << 16);
}

// Elemento bf16 de um array de BF16 empacotados 2 por uint32 (low, high),
// como o pack grava (elemento 2j no meio abaixo, 2j+1 no meio alto).
inline float bf16_element(device const uint32_t* packed, uint index) {
    const uint word = packed[index >> 1];
    return (index & 1u) != 0u ? as_type<float>(word & 0xFFFF0000u)
                              : as_type<float>(word << 16);
}

// Nibble `position` (0 = baixo, 1 = alto) de um byte.
inline float nibble_at(uint byte, uint position) {
    return float((byte >> (4u * position)) & 0xFu);
}

// Meio (16 bits) da word do grupo `g` da lane: `g` par -> meio baixo da word
// g/2, `g` ímpar -> meio alto. É o `ws[g]` (uint16) do MLX, já em uint.
inline uint word_half(const device uint32_t* wl, uint g) {
    const uint word = wl[g >> 1];
    return (g & 1u) != 0u ? (word >> 16) : (word & 0xFFFFu);
}

// `load_vector` do MLX (quantized.h:29): x em bf16 na thread, soma de 4 em
// aritmética bf16 nos 4 bits e pré-escala por potências de 2 dos nibbles 1..3.
// Cópia fiel de `kernels/k_qmv.metal` (V1) — o SwitchGLU roda o MESMO kernel.
template <uint BITS, uint VPT>
inline void load_qmv_x(
    device const float* xv,
    thread float* x_thread,
    thread float& sum) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = round_to_bf16(xv[i]);
    }
    sum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint i = 0; i < VPT; i += 4u) {
            const float partial = round_to_bf16(round_to_bf16(round_to_bf16(
                x_thread[i] + x_thread[i + 1]) + x_thread[i + 2]) + x_thread[i + 3]);
            sum += partial;
            x_thread[i + 1] /= 16.0f;
            x_thread[i + 2] /= 256.0f;
            x_thread[i + 3] /= 4096.0f;
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < VPT; ++i) {
            sum += x_thread[i];
        }
    }
}

// `load_vector_safe` (quantized.h:108): apenas `remaining` valores são lidos
// (bloco parcial), o resto de x_thread fica zero. Sem pré-escala.
template <uint BITS, uint VPT>
inline void load_qmv_x_safe(
    device const float* xv,
    thread float* x_thread,
    thread float& sum,
    uint remaining) {
    #pragma unroll
    for (uint i = 0; i < VPT; ++i) {
        x_thread[i] = (i < remaining) ? round_to_bf16(xv[i]) : 0.0f;
    }
    sum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const float partial = round_to_bf16(round_to_bf16(round_to_bf16(
                x_thread[4 * g] + x_thread[4 * g + 1]) + x_thread[4 * g + 2])
                + x_thread[4 * g + 3]);
            sum += partial;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            sum += x_thread[i];
        }
    }
}

// `qdot` (quantized.h:191) sobre um bloco inteiro: lê as words da lane e
// devolve `fma(scale, accum, sum * bias)`.
template <uint BITS, uint VPT>
inline float qdot_full(
    const device uint32_t* wl,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (BITS == 4u) {
        #pragma unroll
        for (uint g = 0; g < VPT / 4u; ++g) {
            const uint packed = word_half(wl, g);
            const float p = x_thread[4 * g + 0] * float(packed & 0x000Fu)
                          + x_thread[4 * g + 1] * float(packed & 0x00F0u)
                          + x_thread[4 * g + 2] * float(packed & 0x0F00u)
                          + x_thread[4 * g + 3] * float(packed & 0xF000u);
            accum += p;
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < VPT; ++i) {
            const uint word = wl[i >> 2];
            const uint q = (word >> (8u * (i & 3u))) & 0xFFu;
            accum += x_thread[i] * float(q);
        }
    }
    return fma(scale, accum, sum * bias);
}

// `qdot_safe` (quantized.h:~300): bloco parcial, `remaining` valores válidos
// na lane. A leitura é por byte para nunca passar do fim da linha do peso.
template <uint BITS>
inline float qdot_partial(
    const device uint8_t* wb,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    uint remaining) {
    float accum = 0.0f;
    if (BITS == 4u) {
        for (uint g = 0; g < remaining / 4u; ++g) {
            const uint lo = wb[2 * g + 0];
            const uint hi = wb[2 * g + 1];
            const float p = x_thread[4 * g + 0] * nibble_at(lo, 0)
                          + x_thread[4 * g + 1] * nibble_at(lo, 1)
                          + x_thread[4 * g + 2] * nibble_at(hi, 0)
                          + x_thread[4 * g + 3] * nibble_at(hi, 1);
            accum += p;
        }
    } else {
        for (uint i = 0; i < remaining; ++i) {
            accum += x_thread[i] * float(wb[i]);
        }
    }
    return fma(scale, accum, sum * bias);
}

// ---------------------------------------------------------------- 1. softmax
// `block_softmax_precise_bfloat16` (`softmax.h:10-90`), uma threadgroup por
// linha de `experts` logits. `threads = experts / N_READS` e precisa ser
// múltiplo de 32 (o wrapper Rust garante), para que `simdgroups` seja inteiro.
kernel void k_router_softmax(
    device const float* logits [[buffer(0)]],
    device float* probs [[buffer(1)]],
    constant uint32_t& experts [[buffer(2)]],
    constant uint32_t& threads [[buffer(3)]],
    constant uint32_t& simdgroups [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint N_READS = 4;
    threadgroup float tg_max[NUM_SIMDGROUPS_PER_TG * 32];
    threadgroup float tg_sum[NUM_SIMDGROUPS_PER_TG * 32];

    // `thread_index_in_threadgroup` não coexiste com `thread_index_in_simdgroup`
    // no Metal; a posição linear é derivada (mesma estrutura da V1).
    const uint t = sg * SIMD_WIDTH + sl;
    const uint base = t * N_READS;
    device const float* row = logits + size_t(tid.x) * experts;
    device float* out = probs + size_t(tid.x) * experts;

    float v[N_READS];
    #pragma unroll
    for (uint i = 0; i < N_READS; ++i) {
        const uint index = base + i;
        v[i] = (index < experts) ? row[index] : -INFINITY;
    }
    float thread_max = max(max(v[0], v[1]), max(v[2], v[3]));
    const float lane_max = simd_max(thread_max);
    if (sl == 0u) {
        tg_max[sg] = lane_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = tg_max[0];
    for (uint g = 1; g < simdgroups; ++g) {
        row_max = max(row_max, tg_max[g]);
    }

    float e[N_READS];
    #pragma unroll
    for (uint i = 0; i < N_READS; ++i) {
        e[i] = fast::exp(v[i] - row_max);
    }
    // Soma sequencial dos N_READS do thread (igual ao `sum` do softmax.h).
    float thread_sum = ((e[0] + e[1]) + e[2]) + e[3];
    const float lane_sum = simd_sum(thread_sum);
    if (sl == 0u) {
        tg_sum[sg] = lane_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = tg_sum[0];
    for (uint g = 1; g < simdgroups; ++g) {
        total = total + tg_sum[g];
    }
    // Multiplicação pelo recíproco (é o que o MLX faz), não divisão.
    const float normalizer = 1.0f / total;

    #pragma unroll
    for (uint i = 0; i < N_READS; ++i) {
        const uint index = base + i;
        if (index < experts) {
            out[index] = round_to_bf16(e[i] * normalizer);
        }
    }
}

// ------------------------------------------------------------ 2. top-k estável
// Argsort estável de `MAX_EXPERTS` probabilidades por rede bitônica sobre o
// par (probabilidade, índice) com comparador lexicográfico **estrito**, e
// `argpartition(kth=-k)[..., -k:]`: os `k` últimos da ordem ascendente.
constant constexpr uint TOPK_EXPERTS = 256;

kernel void k_router_topk(
    device const float* probs [[buffer(0)]],
    device uint32_t* idx_desc [[buffer(1)]],
    device uint32_t* idx_asc [[buffer(2)]],
    constant uint32_t& experts [[buffer(3)]],
    constant uint32_t& k [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float tg_val[TOPK_EXPERTS];
    threadgroup uint tg_idx[TOPK_EXPERTS];

    const uint i = sg * SIMD_WIDTH + sl;
    const uint base = tid.x * experts;
    // Slots além de `experts` entram com -INFINITY: ficam no fim do ascendente e
    // nunca são selecionados.
    tg_val[i] = (i < experts) ? probs[base + i] : -INFINITY;
    tg_idx[i] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Rede bitônica (n = TOPK_EXPERTS, potência de 2) sobre (valor, índice).
    // Cada passo RELEE a própria posição do threadgroup: depois de uma troca
    // cruzada quem trocou escreveu nas duas posições, e o registro local do
    // elemento da outra ponta ficaria obsoleto (foi exatamente o bug que o
    // teste sintético de empate pegou).
    for (uint size = 2; size <= TOPK_EXPERTS; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            const uint l = i ^ stride;
            if (l > i) {
                const float v = tg_val[i];
                const uint iv = tg_idx[i];
                const bool ascending = (i & size) == 0u;
                // Comparador pela ORDEM TOTAL (probabilidade, índice): no ramo
                // ascendente troca quando o elemento de i é maior; no
                // descendente, quando é menor. Os dois ramos usam o MESMO
                // desempate (`iv < tg_idx[l]` na direção da ordem) — inverter o
                // desempate no ramo descendente quebra a estabilidade e a rede
                // deixa de produzir a ordem do `argpartition`.
                const bool greater = ascending
                    ? ((v > tg_val[l]) || (v == tg_val[l] && iv > tg_idx[l]))
                    : ((v < tg_val[l]) || (v == tg_val[l] && iv < tg_idx[l]));
                if (greater) {
                    const float next_value = tg_val[l];
                    const uint next_index = tg_idx[l];
                    tg_val[l] = v;
                    tg_idx[l] = iv;
                    tg_val[i] = next_value;
                    tg_idx[i] = next_index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // `argpartition(...)[..., -k:]` = os k últimos do ascendente. `idx_asc` é
    // a ordem de execução; `idx_desc` é a ordem pública (o inverso).
    if (i < k) {
        const uint asc_slot = TOPK_EXPERTS - k + i;
        const uint expert = tg_idx[asc_slot];
        idx_asc[size_t(tid.x) * k + i] = expert;
        idx_desc[size_t(tid.x) * k + (k - 1u - i)] = expert;
    }
}

// ------------------------------------------------------- 3. pesos normalizados
// `norm_topk_prob=True` do MLX: `w = p / Σ p`, com a soma sequencial **em
// bf16** na ordem de execução (`idx_asc`) e a divisão arredondada uma vez.
// `k <= 16` (threadgroup array) e `threads == k`.
kernel void k_router_norm(
    device const float* probs [[buffer(0)]],
    device const uint32_t* idx_asc [[buffer(1)]],
    device const uint32_t* idx_desc [[buffer(2)]],
    device float* w_asc [[buffer(3)]],
    device float* w_desc [[buffer(4)]],
    constant uint32_t& experts [[buffer(5)]],
    constant uint32_t& k [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
    constexpr uint MAX_K = 16;
    threadgroup float tg_k[MAX_K];
    // Inicializado em 0 apenas para silenciar o aviso do compilador: o valor
    // real sempre vem do  antes da barreira.
    threadgroup float tg_sum = 0.0f;
    const uint t = sg * SIMD_WIDTH + sl;

    device const float* row = probs + size_t(tid.x) * experts;
    if (t == 0u) {
        float sum = 0.0f;
        for (uint j = 0; j < k; ++j) {
            const uint expert = idx_asc[size_t(tid.x) * k + j];
            const float p = (expert < experts) ? row[expert] : 0.0f;
            tg_k[j] = p;
            sum = round_to_bf16(sum + p);
        }
        tg_sum = round_to_bf16(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Slot `t` da ordem descendente = slot `k-1-t` da ascendente.
    const float probability = tg_sum > 0.0f ? tg_k[t] / tg_sum : 0.0f;
    const float probability_desc = tg_sum > 0.0f ? tg_k[k - 1u - t] / tg_sum : 0.0f;
    w_asc[size_t(tid.x) * k + t] = round_to_bf16(probability);
    w_desc[size_t(tid.x) * k + t] = round_to_bf16(probability_desc);
}

// ------------------------------------------------------------- 4. gather_qmv
// `gather_qmv(_fast)` (`Q.h`, `Q.cpp:1905`): um par (token, expert) por
// threadgroup, com o índice do expert lido de buffer GPU. Grade
// (pares, ceil(out/8)): `tid.x` é o par, `tid.y` cobre as linhas de saída.
template <uint BITS, bool FAST>
METAL_FUNC void gather_qmv_impl(
    device const float* x,
    device const uint32_t* w,
    device const uint32_t* scales,
    device const uint32_t* biases,
    device const uint32_t* indices,
    device float* y,
    constant uint32_t& in_vec_size,
    constant uint32_t& out_vec_size,
    constant uint32_t& group_size,
    constant uint32_t& experts,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
    constexpr uint PACKS_PER_THREAD = FAST ? 2u : 1u;
    constexpr uint PACK_FACTOR = 32 / BITS;
    constexpr uint VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
    constexpr uint BLOCK = VALUES_PER_THREAD * SIMD_WIDTH;
    constexpr uint BLOCK_WORDS = BLOCK * BITS / 32;

    const uint pair = tid.x;
    const uint expert = indices[pair];
    // Índice fora da faixa não pode acontecer com índices vindos do router,
    // mas leitura fora do buffer é inaceitável: grava zero.
    if (expert >= experts) {
        device float* zeroed = y + size_t(pair) * out_vec_size;
        for (uint n = simd_lid; n < out_vec_size; n += SIMD_WIDTH) {
            zeroed[n] = 0.0f;
        }
        return;
    }

    const uint out_row =
        tid.y * ROWS_PER_THREADGROUP + simd_gid * RESULTS_PER_SIMDGROUP;
    // Mesma guarda do `qmv_impl` da V1: threadgroups além de N não existem.
    // Sem ela, `out_row` grande faria `row_limit` submergir (uint) e o kernel
    // escreveria fora da linha do expert.
    if (int(out_row) >= int(out_vec_size)) {
        return;
    }
    const uint words_per_row = in_vec_size * BITS / 32;
    const uint groups_per_row = in_vec_size / group_size;
    const uint scale_step = group_size / VALUES_PER_THREAD;
    const uint lane_group = simd_lid / scale_step;
    // Base do expert dentro dos tensores 3-D [E, out, ...] (em elementos).
    const size_t expert_weight_base =
        size_t(expert) * out_vec_size * words_per_row;
    const size_t expert_scale_base =
        size_t(expert) * out_vec_size * groups_per_row;

    // Offset por lane do bloco inicial (igual ao `qmv_fast_impl` da V1: cada
    // lane lê `VALUES_PER_THREAD` valores a partir da sua posição).
    device const float* xv =
        x + size_t(pair) * in_vec_size + size_t(simd_lid) * VALUES_PER_THREAD;
    thread float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0.0f, 0.0f, 0.0f, 0.0f};
    device float* yv = y + size_t(pair) * out_vec_size + out_row;

    if (FAST) {
        device const uint32_t* wl =
            w + expert_weight_base + size_t(out_row) * words_per_row
            + size_t(simd_lid) * PACKS_PER_THREAD;
        for (uint k = 0; k < in_vec_size; k += BLOCK) {
            float sum = 0.0f;
            load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
            const uint g_pass = k / group_size;
            #pragma unroll
            for (uint row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
                const device uint32_t* wr =
                    wl + size_t(row) * words_per_row + BLOCK_WORDS * (k / BLOCK);
                const float s = bf16_element(
                    scales,
                    expert_scale_base + size_t(out_row + row) * groups_per_row
                        + g_pass + lane_group);
                const float b = bf16_element(
                    biases,
                    expert_scale_base + size_t(out_row + row) * groups_per_row
                        + g_pass + lane_group);
                result[row] += qdot_full<BITS, VALUES_PER_THREAD>(wr, x_thread, s, b, sum);
            }
            xv += BLOCK;
        }
    } else {
        // Ramo protegido (N < 8): cada threadgroup cobre até 8 linhas e as
        // últimas tiles são recuadas, igual a `qmv_impl` da V1.
        const uint base_row =
            (out_vec_size < ROWS_PER_THREADGROUP)
                ? out_row
                : uint(min(int(out_vec_size) - int(RESULTS_PER_SIMDGROUP), int(out_row)));
        const uint row_limit =
            (out_vec_size < ROWS_PER_THREADGROUP)
                ? min(RESULTS_PER_SIMDGROUP, out_vec_size - out_row)
                : RESULTS_PER_SIMDGROUP;
        device float* yv_guarded = y + size_t(pair) * out_vec_size + base_row;
        device const uint32_t* wl_guarded =
            w + expert_weight_base + size_t(base_row) * words_per_row
            + size_t(simd_lid) * PACKS_PER_THREAD;
        const int full_limit = int(in_vec_size) - int(BLOCK);
        int k = 0;
        for (; k < full_limit; k += int(BLOCK)) {
            float sum = 0.0f;
            load_qmv_x<BITS, VALUES_PER_THREAD>(xv, x_thread, sum);
            const uint g_pass = uint(k) / group_size;
            for (uint row = 0; row < row_limit; ++row) {
                const device uint32_t* wr = wl_guarded
                    + size_t(row) * words_per_row + BLOCK_WORDS * (uint(k) / BLOCK);
                const float s = bf16_element(
                    scales,
                    expert_scale_base + size_t(base_row + row) * groups_per_row
                        + g_pass + lane_group);
                const float b = bf16_element(
                    biases,
                    expert_scale_base + size_t(base_row + row) * groups_per_row
                        + g_pass + lane_group);
                result[row] += qdot_full<BITS, VALUES_PER_THREAD>(wr, x_thread, s, b, sum);
            }
            xv += BLOCK;
        }
        const int available = int(in_vec_size) - k - int(simd_lid) * int(VALUES_PER_THREAD);
        const uint remaining = uint(min(max(available, 0), int(VALUES_PER_THREAD)));
        if (remaining > 0u) {
            float sum = 0.0f;
            load_qmv_x_safe<BITS, VALUES_PER_THREAD>(xv, x_thread, sum, remaining);
            const uint g_pass = uint(k) / group_size;
            for (uint row = 0; row < row_limit; ++row) {
                const device uint8_t* wb = (device const uint8_t*)(wl_guarded
                    + size_t(row) * words_per_row
                    + BLOCK_WORDS * (uint(k) / BLOCK));
                const float s = bf16_element(
                    scales,
                    expert_scale_base + size_t(base_row + row) * groups_per_row
                        + g_pass + lane_group);
                const float b = bf16_element(
                    biases,
                    expert_scale_base + size_t(base_row + row) * groups_per_row
                        + g_pass + lane_group);
                result[row] += qdot_partial<BITS>(wb, x_thread, s, b, sum, remaining);
            }
        }
        for (uint row = 0; row < row_limit; ++row) {
            result[row] = simd_sum(result[row]);
            if (simd_lid == 0u) {
                yv_guarded[row] = round_to_bf16(result[row]);
            }
        }
        return;
    }

    #pragma unroll
    for (uint row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
        result[row] = simd_sum(result[row]);
        if (simd_lid == 0u) {
            yv[row] = round_to_bf16(result[row]);
        }
    }
}

kernel void k_gather_fast_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint32_t& in_vec_size [[buffer(6)]],
    constant uint32_t& out_vec_size [[buffer(7)]],
    constant uint32_t& group_size [[buffer(8)]],
    constant uint32_t& experts [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    gather_qmv_impl<4, true>(
        x, w, scales, biases, indices, y, in_vec_size, out_vec_size, group_size,
        experts, tid, simd_gid, simd_lid);
}

kernel void k_gather_fast_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint32_t& in_vec_size [[buffer(6)]],
    constant uint32_t& out_vec_size [[buffer(7)]],
    constant uint32_t& group_size [[buffer(8)]],
    constant uint32_t& experts [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    gather_qmv_impl<8, true>(
        x, w, scales, biases, indices, y, in_vec_size, out_vec_size, group_size,
        experts, tid, simd_gid, simd_lid);
}

kernel void k_gather_slow_q4(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint32_t& in_vec_size [[buffer(6)]],
    constant uint32_t& out_vec_size [[buffer(7)]],
    constant uint32_t& group_size [[buffer(8)]],
    constant uint32_t& experts [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    gather_qmv_impl<4, false>(
        x, w, scales, biases, indices, y, in_vec_size, out_vec_size, group_size,
        experts, tid, simd_gid, simd_lid);
}

kernel void k_gather_slow_q8(
    device const float* x [[buffer(0)]],
    device const uint32_t* w [[buffer(1)]],
    device const uint32_t* scales [[buffer(2)]],
    device const uint32_t* biases [[buffer(3)]],
    device const uint32_t* indices [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint32_t& in_vec_size [[buffer(6)]],
    constant uint32_t& out_vec_size [[buffer(7)]],
    constant uint32_t& group_size [[buffer(8)]],
    constant uint32_t& experts [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    gather_qmv_impl<8, false>(
        x, w, scales, biases, indices, y, in_vec_size, out_vec_size, group_size,
        experts, tid, simd_gid, simd_lid);
}