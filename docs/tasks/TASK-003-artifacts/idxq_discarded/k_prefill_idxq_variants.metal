// IDXq — kernels de prefill II.
//
// Concatenado depois de `k_prefill_idxn.metal` (fim da translation unit do
// prefill): usa `IDX_QSA_*` e `idx_count_valid_blocks` de `k_index.metal`.
//
// Regra de paridade: cada valor de saída é calculado com a MESMA sequência de
// operações do kernel que substitui; só muda onde os operandos moram e
// quantos blocos são carregados por barreira.

// ------------------------------------------- atenção esparsa de prefill (QSA)

// Variante de `k_attn_sparse_gqa_shared`: um threadgroup por (linha, cabeça
// KV), um simdgroup por cabeça de consulta do grupo GQA (8).
//  - PPB pares de blocos (8 tokens cada) carregados por barreira: mais cargas
//    em voo e menos barreiras.
//  - KF/VF: K/V guardados em f32 na memória do threadgroup (o bf16 -> f32 é
//    exato: `as_type<float>(w << 16)`), então as 8 cabeças não repetem o
//    desempacotamento.
// A aritmética por cabeça (pares de blocos, máximo do par, exp, soma, ordem
// dos acúmulos) é a mesma da original.

constant constexpr uint IDXQ_HW = IDX_QSA_HEAD_DIM >> 1;  // palavras u32 por token

template <bool F>
inline void idxq_store8(threadgroup void* base, uint t, uint word, uint4 w) {
    if (F) {
        threadgroup float* dst = (threadgroup float*)base + t * IDX_QSA_HEAD_DIM + (word << 1);
        *((threadgroup float4*)dst) = float4(
            as_type<float>(w.x << 16), as_type<float>(w.x & 0xFFFF0000u),
            as_type<float>(w.y << 16), as_type<float>(w.y & 0xFFFF0000u));
        *((threadgroup float4*)(dst + 4)) = float4(
            as_type<float>(w.z << 16), as_type<float>(w.z & 0xFFFF0000u),
            as_type<float>(w.w << 16), as_type<float>(w.w & 0xFFFF0000u));
    } else {
        *((threadgroup uint4*)((threadgroup uint32_t*)base + t * IDXQ_HW + word)) = w;
    }
}

template <bool F>
inline void idxq_load8(threadgroup const void* base, uint t, uint lane_w, thread float* v) {
    if (F) {
        threadgroup const float* src = (threadgroup const float*)base + t * IDX_QSA_HEAD_DIM + (lane_w << 1);
        const float4 a = *((threadgroup const float4*)src);
        const float4 b = *((threadgroup const float4*)(src + 4));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const uint4 w = *((threadgroup const uint4*)((threadgroup const uint32_t*)base + t * IDXQ_HW + lane_w));
        v[0] = as_type<float>(w.x << 16); v[1] = as_type<float>(w.x & 0xFFFF0000u);
        v[2] = as_type<float>(w.y << 16); v[3] = as_type<float>(w.y & 0xFFFF0000u);
        v[4] = as_type<float>(w.z << 16); v[5] = as_type<float>(w.z & 0xFFFF0000u);
        v[6] = as_type<float>(w.w << 16); v[7] = as_type<float>(w.w & 0xFFFF0000u);
    }
}

template <uint PPB, bool KF, bool VF>
inline void idxq_attn_sparse_shared(
    device const float*    q,
    device const uint32_t* kcache,
    device const uint32_t* vcache,
    device float*          out,
    device const uint*     block_ids,
    device const uint*     block_valid,
    uint heads, uint kv_heads, uint kv_len, uint q_len, uint top_k, uint ratio, float scale,
    threadgroup void* sk,
    threadgroup void* sv,
    uint tg, uint tid, uint sg, uint lane)
{
    const uint group = heads / kv_heads;
    const uint tg_row = tg / kv_heads;
    const uint tgid = tg_row * heads + (tg - tg_row * kv_heads) * group + sg;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;
    const uint kstep = KF ? (8u * IDX_QSA_HEAD_DIM) : (8u * IDXQ_HW);   // elementos por par
    const uint vstep = VF ? (8u * IDX_QSA_HEAD_DIM) : (8u * IDXQ_HW);

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    uint slot = 0u;
    for (; slot + 1u < n_valid; ) {
        const uint np = min(PPB, (n_valid - slot) >> 1);
        // Carga cooperativa de np pares: token t (0..7) do par, 128 palavras
        // por token; 256 threads x 1 uint4 de K e 1 de V por par.
        {
            const uint t = tid >> 5u;
            const uint word = (tid & 31u) << 2u;
            #pragma unroll
            for (uint p = 0u; p < PPB; ++p) {
                if (p < np) {
                    const uint blk = row_ids[slot + 2u * p + ((t < 4u) ? 0u : 1u)];
                    if (blk < complete_blocks) {
                        const uint tok = blk * 4u + (t & 3u);
                        const uint src = tok * kv_stride_w + kv_offset_w + word;
                        const uint4 kw = *reinterpret_cast<device const uint4*>(kcache + src);
                        const uint4 vw = *reinterpret_cast<device const uint4*>(vcache + src);
                        idxq_store8<KF>((threadgroup char*)sk + p * kstep * 4u, t, word, kw);
                        idxq_store8<VF>((threadgroup char*)sv + p * vstep * 4u, t, word, vw);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0u; p < np; ++p) {
            const uint blk0 = row_ids[slot + 2u * p];
            const uint blk1 = row_ids[slot + 2u * p + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;
            threadgroup const char* pk = (threadgroup const char*)sk + p * kstep * 4u;
            threadgroup const char* pv = (threadgroup const char*)sv + p * vstep * 4u;

            float s[8];
            if (ok0) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    float k[8];
                    idxq_load8<KF>(pk, b, lane_w, k);
                    float pp = 0.0f;
                    pp += q_lane[0] * k[0];
                    pp += q_lane[1] * k[1];
                    pp += q_lane[2] * k[2];
                    pp += q_lane[3] * k[3];
                    pp += q_lane[4] * k[4];
                    pp += q_lane[5] * k[5];
                    pp += q_lane[6] * k[6];
                    pp += q_lane[7] * k[7];
                    s[b] = simd_sum(pp);
                }
            } else {
                s[0] = -INFINITY; s[1] = -INFINITY; s[2] = -INFINITY; s[3] = -INFINITY;
            }
            if (ok1) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    float k[8];
                    idxq_load8<KF>(pk, 4u + b, lane_w, k);
                    float pp = 0.0f;
                    pp += q_lane[0] * k[0];
                    pp += q_lane[1] * k[1];
                    pp += q_lane[2] * k[2];
                    pp += q_lane[3] * k[3];
                    pp += q_lane[4] * k[4];
                    pp += q_lane[5] * k[5];
                    pp += q_lane[6] * k[6];
                    pp += q_lane[7] * k[7];
                    s[4u + b] = simd_sum(pp);
                }
            } else {
                s[4] = -INFINITY; s[5] = -INFINITY; s[6] = -INFINITY; s[7] = -INFINITY;
            }

            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    float v[8];
                    idxq_load8<VF>(pv, b, lane_w, v);
                    acc[0] += wb * v[0];
                    acc[1] += wb * v[1];
                    acc[2] += wb * v[2];
                    acc[3] += wb * v[3];
                    acc[4] += wb * v[4];
                    acc[5] += wb * v[5];
                    acc[6] += wb * v[6];
                    acc[7] += wb * v[7];
                }
            }
            if (ok1) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    float v[8];
                    idxq_load8<VF>(pv, 4u + b, lane_w, v);
                    acc[0] += wb * v[0];
                    acc[1] += wb * v[1];
                    acc[2] += wb * v[2];
                    acc[3] += wb * v[3];
                    acc[4] += wb * v[4];
                    acc[5] += wb * v[5];
                    acc[6] += wb * v[6];
                    acc[7] += wb * v[7];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += 2u * np;
    }
    if (slot < n_valid) {
        const uint blk = row_ids[slot];
        if (blk < complete_blocks) {
            const uint first = blk * 4u;
            float s[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                float p = 0.0f;
                p += q_lane[0] * as_type<float>(kw.x << 16);
                p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                p += q_lane[2] * as_type<float>(kw.y << 16);
                p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                p += q_lane[4] * as_type<float>(kw.z << 16);
                p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                p += q_lane[6] * as_type<float>(kw.w << 16);
                p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                s[b] = simd_sum(p);
            }
            const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            running_sum += simd_sum(my_w);
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const float wb = simd_broadcast(my_w, b);
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                acc[0] += wb * as_type<float>(vw.x << 16);
                acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                acc[2] += wb * as_type<float>(vw.y << 16);
                acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                acc[4] += wb * as_type<float>(vw.z << 16);
                acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                acc[6] += wb * as_type<float>(vw.w << 16);
                acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
            }
        }
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        float p = 0.0f;
        p += q_lane[0] * as_type<float>(kw.x << 16);
        p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
        p += q_lane[2] * as_type<float>(kw.y << 16);
        p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
        p += q_lane[4] * as_type<float>(kw.z << 16);
        p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
        p += q_lane[6] * as_type<float>(kw.w << 16);
        p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
        const float score = simd_sum(p);
        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

#define IDXQ_ATTN_SPARSE_KERNEL(NAME, PPB, KF, VF)                                \
kernel void NAME(                                                                 \
    device const float*    q           [[buffer(0)]],                             \
    device const uint32_t* kcache      [[buffer(1)]],                             \
    device const uint32_t* vcache      [[buffer(2)]],                             \
    device float*          out         [[buffer(3)]],                             \
    device const uint*     block_ids   [[buffer(4)]],                             \
    device const uint*     block_valid [[buffer(5)]],                             \
    constant uint&         heads       [[buffer(6)]],                             \
    constant uint&         kv_heads    [[buffer(7)]],                             \
    constant uint&         kv_len      [[buffer(8)]],                             \
    constant uint&         q_len       [[buffer(9)]],                             \
    constant uint&         top_k       [[buffer(10)]],                            \
    constant uint&         ratio       [[buffer(11)]],                            \
    constant float&        scale       [[buffer(12)]],                            \
    uint tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    threadgroup float sk[PPB * 8u * ((KF) ? IDX_QSA_HEAD_DIM : IDXQ_HW)];         \
    threadgroup float sv[PPB * 8u * ((VF) ? IDX_QSA_HEAD_DIM : IDXQ_HW)];         \
    idxq_attn_sparse_shared<PPB, KF, VF>(q, kcache, vcache, out, block_ids,       \
        block_valid, heads, kv_heads, kv_len, q_len, top_k, ratio, scale,         \
        sk, sv, tg, tid, sg, lane);                                               \
}

IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p1_ff, 1u, true, true)
IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p2_ff, 2u, true, true)
IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p2_bb, 2u, false, false)
IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p4_bb, 4u, false, false)
IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p1_bb, 1u, false, false)
IDXQ_ATTN_SPARSE_KERNEL(k_prefill_idxq_sparse_p2_fb, 2u, true, false)
#undef IDXQ_ATTN_SPARSE_KERNEL

// ---- H cabeças por simdgroup: cada token de K/V é desempacotado uma vez e
// serve a H cabeças (a ordem das contas de cada cabeça não muda). SHM: K/V
// passam pela memória do threadgroup (PPB pares por barreira); sem SHM, cada
// simdgroup lê do dispositivo (sem barreiras).

inline void idxq_unpack8(uint4 w, thread float* v) {
    v[0] = as_type<float>(w.x << 16); v[1] = as_type<float>(w.x & 0xFFFF0000u);
    v[2] = as_type<float>(w.y << 16); v[3] = as_type<float>(w.y & 0xFFFF0000u);
    v[4] = as_type<float>(w.z << 16); v[5] = as_type<float>(w.z & 0xFFFF0000u);
    v[6] = as_type<float>(w.w << 16); v[7] = as_type<float>(w.w & 0xFFFF0000u);
}

template <uint H, uint PPB, bool SHM>
inline void idxq_attn_sparse_multi(
    device const float*    q,
    device const uint32_t* kcache,
    device const uint32_t* vcache,
    device float*          out,
    device const uint*     block_ids,
    device const uint*     block_valid,
    uint heads, uint kv_heads, uint kv_len, uint q_len, uint top_k, uint ratio, float scale,
    threadgroup uint32_t* sk,
    threadgroup uint32_t* sv,
    uint tg, uint tid, uint sg, uint lane)
{
    constexpr uint NSG = 8u / H;
    constexpr uint NTH = NSG * 32u;
    const uint group = heads / kv_heads;            // 8
    const uint tg_row = tg / kv_heads;
    const uint kv_head = tg - tg_row * kv_heads;
    const uint row = tg_row;
    const uint head0 = kv_head * group + sg * H;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    float q_lane[H][IDX_QSA_DIMS_PER_LANE];
    float acc[H][IDX_QSA_DIMS_PER_LANE];
    float running_max[H];
    float running_sum[H];
    #pragma unroll
    for (uint h = 0u; h < H; ++h) {
        const uint q_base = (row * heads + head0 + h) * IDX_QSA_HEAD_DIM;
        const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
        const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
        q_lane[h][0] = scale * q0.x; q_lane[h][1] = scale * q0.y;
        q_lane[h][2] = scale * q0.z; q_lane[h][3] = scale * q0.w;
        q_lane[h][4] = scale * q1.x; q_lane[h][5] = scale * q1.y;
        q_lane[h][6] = scale * q1.z; q_lane[h][7] = scale * q1.w;
        #pragma unroll
        for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[h][j] = 0.0f;
        running_max[h] = -INFINITY;
        running_sum[h] = 0.0f;
    }

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    uint slot = 0u;
    for (; slot + 1u < n_valid; ) {
        const uint np = SHM ? min(PPB, (n_valid - slot) >> 1) : 1u;
        if (SHM) {
            #pragma unroll
            for (uint p = 0u; p < PPB; ++p) {
                if (p < np) {
                    #pragma unroll
                    for (uint i = tid; i < 256u; i += NTH) {
                        const uint t = i >> 5u;
                        const uint word = (i & 31u) << 2u;
                        const uint blk = row_ids[slot + 2u * p + ((t < 4u) ? 0u : 1u)];
                        if (blk < complete_blocks) {
                            const uint tok = blk * 4u + (t & 3u);
                            const uint src = tok * kv_stride_w + kv_offset_w + word;
                            const uint dst = (p * 8u + t) * IDXQ_HW + word;
                            *reinterpret_cast<threadgroup uint4*>(sk + dst) =
                                *reinterpret_cast<device const uint4*>(kcache + src);
                            *reinterpret_cast<threadgroup uint4*>(sv + dst) =
                                *reinterpret_cast<device const uint4*>(vcache + src);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint p = 0u; p < np; ++p) {
            const uint blk0 = row_ids[slot + 2u * p];
            const uint blk1 = row_ids[slot + 2u * p + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;
            float s[H][8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                const bool okb = (b < 4u) ? ok0 : ok1;
                if (okb) {
                    uint4 kw;
                    if (SHM) {
                        kw = *reinterpret_cast<threadgroup const uint4*>(sk + (p * 8u + b) * IDXQ_HW + lane_w);
                    } else {
                        const uint tok = ((b < 4u) ? blk0 : blk1) * 4u + (b & 3u);
                        kw = *reinterpret_cast<device const uint4*>(kcache + tok * kv_stride_w + kv_offset_w + lane_w);
                    }
                    float k[8];
                    idxq_unpack8(kw, k);
                    #pragma unroll
                    for (uint h = 0u; h < H; ++h) {
                        float pp = 0.0f;
                        pp += q_lane[h][0] * k[0];
                        pp += q_lane[h][1] * k[1];
                        pp += q_lane[h][2] * k[2];
                        pp += q_lane[h][3] * k[3];
                        pp += q_lane[h][4] * k[4];
                        pp += q_lane[h][5] * k[5];
                        pp += q_lane[h][6] * k[6];
                        pp += q_lane[h][7] * k[7];
                        s[h][b] = simd_sum(pp);
                    }
                } else {
                    #pragma unroll
                    for (uint h = 0u; h < H; ++h) s[h][b] = -INFINITY;
                }
            }
            float my_w[H];
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const float m0 = max(max(s[h][0], s[h][1]), max(s[h][2], s[h][3]));
                const float m1 = max(max(s[h][4], s[h][5]), max(s[h][6], s[h][7]));
                const float bmax = max(m0, m1);
                if (bmax > running_max[h]) {
                    const float factor = (running_max[h] > -INFINITY)
                        ? metal::precise::exp(running_max[h] - bmax)
                        : 0.0f;
                    running_sum[h] *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[h][j] *= factor;
                    running_max[h] = bmax;
                }
                float w = 0.0f;
                if (lane < 8u) {
                    const bool bok = (lane < 4u) ? ok0 : ok1;
                    float sl = s[h][0];
                    #pragma unroll
                    for (uint b = 1u; b < 8u; ++b) sl = (lane == b) ? s[h][b] : sl;
                    w = bok ? metal::precise::exp(sl - running_max[h]) : 0.0f;
                }
                running_sum[h] += simd_sum(w);
                my_w[h] = w;
            }
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                const bool okb = (b < 4u) ? ok0 : ok1;
                if (okb) {
                    uint4 vw;
                    if (SHM) {
                        vw = *reinterpret_cast<threadgroup const uint4*>(sv + (p * 8u + b) * IDXQ_HW + lane_w);
                    } else {
                        const uint tok = ((b < 4u) ? blk0 : blk1) * 4u + (b & 3u);
                        vw = *reinterpret_cast<device const uint4*>(vcache + tok * kv_stride_w + kv_offset_w + lane_w);
                    }
                    float v[8];
                    idxq_unpack8(vw, v);
                    #pragma unroll
                    for (uint h = 0u; h < H; ++h) {
                        const float wb = simd_broadcast(my_w[h], b);
                        acc[h][0] += wb * v[0];
                        acc[h][1] += wb * v[1];
                        acc[h][2] += wb * v[2];
                        acc[h][3] += wb * v[3];
                        acc[h][4] += wb * v[4];
                        acc[h][5] += wb * v[5];
                        acc[h][6] += wb * v[6];
                        acc[h][7] += wb * v[7];
                    }
                }
            }
        }
        if (SHM) threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += 2u * np;
    }
    if (slot < n_valid) {
        const uint blk = row_ids[slot];
        if (blk < complete_blocks) {
            const uint first = blk * 4u;
            float s[H][4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                float k[8];
                idxq_unpack8(kw, k);
                #pragma unroll
                for (uint h = 0u; h < H; ++h) {
                    float pp = 0.0f;
                    pp += q_lane[h][0] * k[0];
                    pp += q_lane[h][1] * k[1];
                    pp += q_lane[h][2] * k[2];
                    pp += q_lane[h][3] * k[3];
                    pp += q_lane[h][4] * k[4];
                    pp += q_lane[h][5] * k[5];
                    pp += q_lane[h][6] * k[6];
                    pp += q_lane[h][7] * k[7];
                    s[h][b] = simd_sum(pp);
                }
            }
            float my_w[H];
            #pragma unroll
            for (uint h = 0u; h < H; ++h) {
                const float bmax = max(max(s[h][0], s[h][1]), max(s[h][2], s[h][3]));
                if (bmax > running_max[h]) {
                    const float factor = (running_max[h] > -INFINITY)
                        ? metal::precise::exp(running_max[h] - bmax)
                        : 0.0f;
                    running_sum[h] *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[h][j] *= factor;
                    running_max[h] = bmax;
                }
                float sl = s[h][0];
                #pragma unroll
                for (uint b = 1u; b < 4u; ++b) sl = (lane == b) ? s[h][b] : sl;
                const float w = (lane < 4u) ? metal::precise::exp(sl - running_max[h]) : 0.0f;
                running_sum[h] += simd_sum(w);
                my_w[h] = w;
            }
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                float v[8];
                idxq_unpack8(vw, v);
                #pragma unroll
                for (uint h = 0u; h < H; ++h) {
                    const float wb = simd_broadcast(my_w[h], b);
                    acc[h][0] += wb * v[0];
                    acc[h][1] += wb * v[1];
                    acc[h][2] += wb * v[2];
                    acc[h][3] += wb * v[3];
                    acc[h][4] += wb * v[4];
                    acc[h][5] += wb * v[5];
                    acc[h][6] += wb * v[6];
                    acc[h][7] += wb * v[7];
                }
            }
        }
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        float k[8];
        float v[8];
        idxq_unpack8(kw, k);
        idxq_unpack8(vw, v);
        #pragma unroll
        for (uint h = 0u; h < H; ++h) {
            float p = 0.0f;
            p += q_lane[h][0] * k[0];
            p += q_lane[h][1] * k[1];
            p += q_lane[h][2] * k[2];
            p += q_lane[h][3] * k[3];
            p += q_lane[h][4] * k[4];
            p += q_lane[h][5] * k[5];
            p += q_lane[h][6] * k[6];
            p += q_lane[h][7] * k[7];
            const float score = simd_sum(p);
            float weight;
            if (score > running_max[h]) {
                const float factor = (running_max[h] > -INFINITY)
                    ? metal::precise::exp(running_max[h] - score)
                    : 0.0f;
                running_sum[h] *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[h][j] *= factor;
                running_max[h] = score;
                weight = 1.0f;
            } else {
                weight = metal::precise::exp(score - running_max[h]);
            }
            running_sum[h] += weight;
            acc[h][0] += weight * v[0];
            acc[h][1] += weight * v[1];
            acc[h][2] += weight * v[2];
            acc[h][3] += weight * v[3];
            acc[h][4] += weight * v[4];
            acc[h][5] += weight * v[5];
            acc[h][6] += weight * v[6];
            acc[h][7] += weight * v[7];
        }
    }

    #pragma unroll
    for (uint h = 0u; h < H; ++h) {
        const uint q_base = (row * heads + head0 + h) * IDX_QSA_HEAD_DIM;
        const float reciprocal = running_sum[h] > 0.0f ? 1.0f / running_sum[h] : 0.0f;
        device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
        out4[0] = float4(acc[h][0] * reciprocal, acc[h][1] * reciprocal, acc[h][2] * reciprocal, acc[h][3] * reciprocal);
        out4[1] = float4(acc[h][4] * reciprocal, acc[h][5] * reciprocal, acc[h][6] * reciprocal, acc[h][7] * reciprocal);
    }
}

#define IDXQ_ATTN_MULTI_KERNEL(NAME, H, PPB, SHM)                                 \
kernel void NAME(                                                                 \
    device const float*    q           [[buffer(0)]],                             \
    device const uint32_t* kcache      [[buffer(1)]],                             \
    device const uint32_t* vcache      [[buffer(2)]],                             \
    device float*          out         [[buffer(3)]],                             \
    device const uint*     block_ids   [[buffer(4)]],                             \
    device const uint*     block_valid [[buffer(5)]],                             \
    constant uint&         heads       [[buffer(6)]],                             \
    constant uint&         kv_heads    [[buffer(7)]],                             \
    constant uint&         kv_len      [[buffer(8)]],                             \
    constant uint&         q_len       [[buffer(9)]],                             \
    constant uint&         top_k       [[buffer(10)]],                            \
    constant uint&         ratio       [[buffer(11)]],                            \
    constant float&        scale       [[buffer(12)]],                            \
    uint tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    threadgroup uint32_t sk[(SHM) ? PPB * 8u * IDXQ_HW : 4u];                     \
    threadgroup uint32_t sv[(SHM) ? PPB * 8u * IDXQ_HW : 4u];                     \
    idxq_attn_sparse_multi<H, PPB, SHM>(q, kcache, vcache, out, block_ids,        \
        block_valid, heads, kv_heads, kv_len, q_len, top_k, ratio, scale,         \
        sk, sv, tg, tid, sg, lane);                                               \
}

IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h2_s1, 2u, 1u, true)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h2_s2, 2u, 2u, true)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h4_s1, 4u, 1u, true)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h4_s2, 4u, 2u, true)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h4_d, 4u, 1u, false)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h8_d, 8u, 1u, false)
IDXQ_ATTN_MULTI_KERNEL(k_prefill_idxq_sparse_h2_d, 2u, 1u, false)
#undef IDXQ_ATTN_MULTI_KERNEL

// ---- Redução transposta: o `simd_sum` do hardware é a borboleta
// `x += shuffle_xor(x, d)` com d = 1, 2, 4, 8, 16 (bit a bit; teste
// `idxq_simd_sum_order_probe`). As 8 somas dos scores de um par de blocos são
// feitas com a mesma árvore, mas cada shuffle carrega metade dos valores
// ainda vivos: 4 + 2 + 1 + 1 + 1 = 9 shuffles em vez de 8 x 5 = 40. Cada
// soma parcial é `próprio + parceiro`, a mesma adição (comutativa) da
// borboleta, então os scores são bit a bit iguais aos do `simd_sum`.
// Depois da redução, a pista L guarda o score do token b = bitrev3(L & 7).

inline uint idxq_bitrev3(uint x) {
    return ((x & 1u) << 2) | (x & 2u) | ((x >> 2) & 1u);
}

/// p[0..7] por pista -> score do token bitrev3(lane & 7), igual ao `simd_sum(p[b])`.
inline float idxq_transpose_sum8(thread const float* p, uint lane) {
    const bool b0 = (lane & 1u) != 0u;
    float w[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float send = b0 ? p[i] : p[i + 4u];
        const float keep = b0 ? p[i + 4u] : p[i];
        w[i] = keep + simd_shuffle_xor(send, 1u);
    }
    const bool b1 = (lane & 2u) != 0u;
    float x[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const float send = b1 ? w[i] : w[i + 2u];
        const float keep = b1 ? w[i + 2u] : w[i];
        x[i] = keep + simd_shuffle_xor(send, 2u);
    }
    const bool b2 = (lane & 4u) != 0u;
    const float send = b2 ? x[0] : x[1];
    const float keep = b2 ? x[1] : x[0];
    float y = keep + simd_shuffle_xor(send, 4u);
    y += simd_shuffle_xor(y, 8u);
    y += simd_shuffle_xor(y, 16u);
    return y;
}

template <uint PPB>
inline void idxq_attn_sparse_t(
    device const float*    q,
    device const uint32_t* kcache,
    device const uint32_t* vcache,
    device float*          out,
    device const uint*     block_ids,
    device const uint*     block_valid,
    uint heads, uint kv_heads, uint kv_len, uint q_len, uint top_k, uint ratio, float scale,
    threadgroup uint32_t* sk,
    threadgroup uint32_t* sv,
    uint tg, uint tid, uint sg, uint lane)
{
    const uint group = heads / kv_heads;
    const uint tg_row = tg / kv_heads;
    const uint tgid = tg_row * heads + (tg - tg_row * kv_heads) * group + sg;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;
    const uint my_b = idxq_bitrev3(lane & 7u);      // token cujo score esta pista guarda
    const uint src_lane = idxq_bitrev3(lane & 7u);  // pista que guarda o score do token `lane`

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    uint slot = 0u;
    for (; slot + 1u < n_valid; ) {
        const uint np = min(PPB, (n_valid - slot) >> 1);
        {
            const uint t = tid >> 5u;
            const uint word = (tid & 31u) << 2u;
            #pragma unroll
            for (uint p = 0u; p < PPB; ++p) {
                if (p < np) {
                    const uint blk = row_ids[slot + 2u * p + ((t < 4u) ? 0u : 1u)];
                    if (blk < complete_blocks) {
                        const uint tok = blk * 4u + (t & 3u);
                        const uint src = tok * kv_stride_w + kv_offset_w + word;
                        const uint dst = (p * 8u + t) * IDXQ_HW + word;
                        *reinterpret_cast<threadgroup uint4*>(sk + dst) =
                            *reinterpret_cast<device const uint4*>(kcache + src);
                        *reinterpret_cast<threadgroup uint4*>(sv + dst) =
                            *reinterpret_cast<device const uint4*>(vcache + src);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0u; p < np; ++p) {
            const uint blk0 = row_ids[slot + 2u * p];
            const uint blk1 = row_ids[slot + 2u * p + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;
            threadgroup const uint32_t* pk = sk + p * 8u * IDXQ_HW;
            threadgroup const uint32_t* pv = sv + p * 8u * IDXQ_HW;

            // Produtos parciais dos 8 tokens (os de um bloco fora da faixa
            // são descartados depois da redução).
            float part[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(pk + b * IDXQ_HW + lane_w);
                float pp = 0.0f;
                pp += q_lane[0] * as_type<float>(kw.x << 16);
                pp += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                pp += q_lane[2] * as_type<float>(kw.y << 16);
                pp += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                pp += q_lane[4] * as_type<float>(kw.z << 16);
                pp += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                pp += q_lane[6] * as_type<float>(kw.w << 16);
                pp += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                part[b] = pp;
            }
            float score = idxq_transpose_sum8(part, lane);
            const bool mine_ok = (my_b < 4u) ? ok0 : ok1;
            score = mine_ok ? score : -INFINITY;
            // max dos 8 scores (exato em qualquer ordem).
            float bmax = max(score, simd_shuffle_xor(score, 1u));
            bmax = max(bmax, simd_shuffle_xor(bmax, 2u));
            bmax = max(bmax, simd_shuffle_xor(bmax, 4u));
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            // Peso do token `lane` na pista `lane` (< 8), como na original.
            const float s_lane = simd_shuffle(score, src_lane);
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s_lane - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(pv + b * IDXQ_HW + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (ok1) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(pv + (4u + b) * IDXQ_HW + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += 2u * np;
    }
    if (slot < n_valid) {
        const uint blk = row_ids[slot];
        if (blk < complete_blocks) {
            const uint first = blk * 4u;
            float s[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                float p = 0.0f;
                p += q_lane[0] * as_type<float>(kw.x << 16);
                p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                p += q_lane[2] * as_type<float>(kw.y << 16);
                p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                p += q_lane[4] * as_type<float>(kw.z << 16);
                p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                p += q_lane[6] * as_type<float>(kw.w << 16);
                p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                s[b] = simd_sum(p);
            }
            const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            running_sum += simd_sum(my_w);
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                const float wb = simd_broadcast(my_w, b);
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                acc[0] += wb * as_type<float>(vw.x << 16);
                acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                acc[2] += wb * as_type<float>(vw.y << 16);
                acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                acc[4] += wb * as_type<float>(vw.z << 16);
                acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                acc[6] += wb * as_type<float>(vw.w << 16);
                acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
            }
        }
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        float p = 0.0f;
        p += q_lane[0] * as_type<float>(kw.x << 16);
        p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
        p += q_lane[2] * as_type<float>(kw.y << 16);
        p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
        p += q_lane[4] * as_type<float>(kw.z << 16);
        p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
        p += q_lane[6] * as_type<float>(kw.w << 16);
        p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
        const float score = simd_sum(p);
        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

#define IDXQ_ATTN_T_KERNEL(NAME, PPB)                                             \
kernel void NAME(                                                                 \
    device const float*    q           [[buffer(0)]],                             \
    device const uint32_t* kcache      [[buffer(1)]],                             \
    device const uint32_t* vcache      [[buffer(2)]],                             \
    device float*          out         [[buffer(3)]],                             \
    device const uint*     block_ids   [[buffer(4)]],                             \
    device const uint*     block_valid [[buffer(5)]],                             \
    constant uint&         heads       [[buffer(6)]],                             \
    constant uint&         kv_heads    [[buffer(7)]],                             \
    constant uint&         kv_len      [[buffer(8)]],                             \
    constant uint&         q_len       [[buffer(9)]],                             \
    constant uint&         top_k       [[buffer(10)]],                            \
    constant uint&         ratio       [[buffer(11)]],                            \
    constant float&        scale       [[buffer(12)]],                            \
    uint tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    threadgroup uint32_t sk[PPB * 8u * IDXQ_HW];                                  \
    threadgroup uint32_t sv[PPB * 8u * IDXQ_HW];                                  \
    idxq_attn_sparse_t<PPB>(q, kcache, vcache, out, block_ids, block_valid,       \
        heads, kv_heads, kv_len, q_len, top_k, ratio, scale,                      \
        sk, sv, tg, tid, sg, lane);                                               \
}

IDXQ_ATTN_T_KERNEL(k_prefill_idxq_sparse_t1, 1u)
IDXQ_ATTN_T_KERNEL(k_prefill_idxq_sparse_t2, 2u)
#undef IDXQ_ATTN_T_KERNEL

// ---- ablação (diagnóstico, temporário)
template <uint MODE>
inline void idxq_abl_impl(
    device const float*    q          ,
    device const uint32_t* kcache     ,
    device const uint32_t* vcache     ,
    device float*          out        ,
    device const uint*     block_ids  ,
    device const uint*     block_valid,
    uint         heads      ,
    uint         kv_heads   ,
    uint         kv_len     ,
    uint         q_len      ,
    uint         top_k      ,
    uint         ratio      ,
    float        scale      ,
    uint tg, uint tid, uint sg, uint lane, threadgroup uint32_t* sk, threadgroup uint32_t* sv)
{
    // IDXm: um threadgroup por (linha, cabeça KV), um simdgroup por cabeça de
    // consulta do grupo GQA (8). Cada par de blocos (8 tokens) de K/V é lido
    // uma vez da memória do dispositivo para a memória do threadgroup e
    // reutilizado pelas 8 cabeças; a aritmética por cabeça é a mesma de
    // `k_attn_sparse_gqa` (mesmos valores, mesma ordem).
    const uint group = heads / kv_heads;
    const uint tg_row = tg / kv_heads;
    const uint tgid = tg_row * heads + (tg - tg_row * kv_heads) * group + sg;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    if (ratio == 4u) {
        uint slot = 0u;
        for (; slot + 1u < n_valid; slot += 2u) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            if (!ok0 && !ok1) continue;

            // Carga cooperativa: token t (0..7) da cabeça KV, 128 palavras
            // por token; 256 threads x 1 uint4 de K e 1 de V.
            {
                const uint t = tid >> 5u;
                const uint word = (tid & 31u) << 2u;
                const bool ok = (t < 4u) ? ok0 : ok1;
                if (ok && !(MODE & 1u)) {
                    const uint tok = ((t < 4u) ? blk0 : blk1) * 4u + (t & 3u);
                    const uint src = tok * kv_stride_w + kv_offset_w + word;
                    *reinterpret_cast<threadgroup uint4*>(sk + t * (IDX_QSA_HEAD_DIM >> 1) + word) =
                        *reinterpret_cast<device const uint4*>(kcache + src);
                    *reinterpret_cast<threadgroup uint4*>(sv + t * (IDX_QSA_HEAD_DIM >> 1) + word) =
                        *reinterpret_cast<device const uint4*>(vcache + src);
                }
            }
            if (!(MODE & 2u)) threadgroup_barrier(mem_flags::mem_threadgroup);

            float s[8];
            if (ok0 && !(MODE & 8u)) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        sk + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
            } else {
                s[0] = (MODE & 8u) ? q_lane[0] : -INFINITY; s[1] = (MODE & 8u) ? q_lane[1] : -INFINITY; s[2] = (MODE & 8u) ? q_lane[2] : -INFINITY; s[3] = (MODE & 8u) ? q_lane[3] : -INFINITY;
            }
            if (ok1 && !(MODE & 8u)) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        sk + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[4u + b] = simd_sum(p);
                }
            } else {
                s[4] = (MODE & 8u) ? q_lane[4] : -INFINITY; s[5] = (MODE & 8u) ? q_lane[5] : -INFINITY; s[6] = (MODE & 8u) ? q_lane[6] : -INFINITY; s[7] = (MODE & 8u) ? q_lane[7] : -INFINITY;
            }

            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0 && !(MODE & 4u)) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        sv + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (ok1 && !(MODE & 4u)) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        sv + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (!(MODE & 2u)) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (slot < n_valid) {
            const uint blk = row_ids[slot];
            if (blk < complete_blocks) {
                const uint first = blk * 4u;
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = bmax;
                }
                const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
                running_sum += simd_sum(my_w);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
    } else {
        for (uint slot = 0u; slot < n_valid; ++slot) {
            const uint blk = row_ids[slot];
            if (blk >= complete_blocks) continue;
            const uint first = blk * ratio;
            for (uint t = first; t < first + ratio; ++t) {
                const uint4 kw = *reinterpret_cast<device const uint4*>(
                    kcache + t * kv_stride_w + kv_offset_w + lane_w);
                float p = 0.0f;
                p += q_lane[0] * as_type<float>(kw.x << 16);
                p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                p += q_lane[2] * as_type<float>(kw.y << 16);
                p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                p += q_lane[4] * as_type<float>(kw.z << 16);
                p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                p += q_lane[6] * as_type<float>(kw.w << 16);
                p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                const float score = simd_sum(p);
                float weight;
                if (score > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - score)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = score;
                    weight = 1.0f;
                } else {
                    weight = metal::precise::exp(score - running_max);
                }
                running_sum += weight;
                const uint4 vw = *reinterpret_cast<device const uint4*>(
                    vcache + t * kv_stride_w + kv_offset_w + lane_w);
                acc[0] += weight * as_type<float>(vw.x << 16);
                acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
                acc[2] += weight * as_type<float>(vw.y << 16);
                acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
                acc[4] += weight * as_type<float>(vw.z << 16);
                acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
                acc[6] += weight * as_type<float>(vw.w << 16);
                acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
            }
        }
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        float p = 0.0f;
        p += q_lane[0] * as_type<float>(kw.x << 16);
        p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
        p += q_lane[2] * as_type<float>(kw.y << 16);
        p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
        p += q_lane[4] * as_type<float>(kw.z << 16);
        p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
        p += q_lane[6] * as_type<float>(kw.w << 16);
        p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
        const float score = simd_sum(p);
        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

#define IDXQ_ABL_KERNEL(NAME, MODE)                                               \
kernel void NAME(                                                                 \
    device const float*    q           [[buffer(0)]],                             \
    device const uint32_t* kcache      [[buffer(1)]],                             \
    device const uint32_t* vcache      [[buffer(2)]],                             \
    device float*          out         [[buffer(3)]],                             \
    device const uint*     block_ids   [[buffer(4)]],                             \
    device const uint*     block_valid [[buffer(5)]],                             \
    constant uint&         heads       [[buffer(6)]],                             \
    constant uint&         kv_heads    [[buffer(7)]],                             \
    constant uint&         kv_len      [[buffer(8)]],                             \
    constant uint&         q_len       [[buffer(9)]],                             \
    constant uint&         top_k       [[buffer(10)]],                            \
    constant uint&         ratio       [[buffer(11)]],                            \
    constant float&        scale       [[buffer(12)]],                            \
    uint tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    threadgroup uint32_t sk[8u * IDXQ_HW];                                        \
    threadgroup uint32_t sv[8u * IDXQ_HW];                                        \
    idxq_abl_impl<MODE>(q, kcache, vcache, out, block_ids, block_valid,           \
        heads, kv_heads, kv_len, q_len, top_k, ratio, scale, tg, tid, sg, lane, sk, sv); \
}
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_0, 0u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_1, 1u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_2, 2u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_4, 4u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_8, 8u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_12, 12u)
IDXQ_ABL_KERNEL(k_prefill_idxq_abl_3, 3u)
#undef IDXQ_ABL_KERNEL

// ---- prefetch em registradores + buffer duplo
template <uint MODE>
inline void idxq_pf_impl(
    device const float*    q          ,
    device const uint32_t* kcache     ,
    device const uint32_t* vcache     ,
    device float*          out        ,
    device const uint*     block_ids  ,
    device const uint*     block_valid,
    uint         heads      ,
    uint         kv_heads   ,
    uint         kv_len     ,
    uint         q_len      ,
    uint         top_k      ,
    uint         ratio      ,
    float        scale      ,
    uint tg, uint tid, uint sg, uint lane, threadgroup uint32_t* sk, threadgroup uint32_t* sv)
{
    // IDXm: um threadgroup por (linha, cabeça KV), um simdgroup por cabeça de
    // consulta do grupo GQA (8). Cada par de blocos (8 tokens) de K/V é lido
    // uma vez da memória do dispositivo para a memória do threadgroup e
    // reutilizado pelas 8 cabeças; a aritmética por cabeça é a mesma de
    // `k_attn_sparse_gqa` (mesmos valores, mesma ordem).
    const uint group = heads / kv_heads;
    const uint tg_row = tg / kv_heads;
    const uint tgid = tg_row * heads + (tg - tg_row * kv_heads) * group + sg;
    const uint row = tgid / heads;
    const uint head = tgid - row * heads;
    const uint kv_head = (head * kv_heads) / heads;
    const uint dim0 = lane * IDX_QSA_DIMS_PER_LANE;
    const uint q_base = tgid * IDX_QSA_HEAD_DIM;
    const uint kv_offset_w = (kv_head * IDX_QSA_HEAD_DIM) >> 1;
    const uint kv_stride_w = (kv_heads * IDX_QSA_HEAD_DIM) >> 1;
    const uint lane_w = dim0 >> 1;

    const uint visible = kv_len - q_len + row + 1u;
    const uint complete_blocks = visible / ratio;
    const uint tail_start = complete_blocks * ratio;

    const float4 q0 = *reinterpret_cast<device const float4*>(q + q_base + dim0);
    const float4 q1 = *reinterpret_cast<device const float4*>(q + q_base + dim0 + 4u);
    const float q_lane[IDX_QSA_DIMS_PER_LANE] = {
        scale * q0.x, scale * q0.y, scale * q0.z, scale * q0.w,
        scale * q1.x, scale * q1.y, scale * q1.z, scale * q1.w,
    };

    float acc[IDX_QSA_DIMS_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const device uint* row_ids = block_ids + row * top_k;
    const device uint* row_valid = block_valid + row * top_k;
    const uint n_valid = simd_broadcast(lane == 0u ? idx_count_valid_blocks(row_valid, top_k) : 0u, 0u);

    if (ratio == 4u) {
        // IDXq: K/V do par seguinte vão para registradores enquanto o par
        // atual é calculado; memória do threadgroup em dois buffers, uma
        // barreira por par. A conta de cada par é a da original.
        const uint t = tid >> 5u;
        const uint word = (tid & 31u) << 2u;
        const uint tdst = t * IDXQ_HW + word;
        uint slot = 0u;
        // Primeiro par com algum bloco na faixa (os pares todos fora são pulados, como na original).
        uint4 rk = uint4(0u);
        uint4 rv = uint4(0u);
        uint cur = 0u;
        bool have = false;
        for (; slot + 1u < n_valid; slot += 2u) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            if (blk0 < complete_blocks || blk1 < complete_blocks) { have = true; break; }
        }
        if (have) {
            const uint blk = row_ids[slot + ((t < 4u) ? 0u : 1u)];
            if (blk < complete_blocks) {
                const uint src = (blk * 4u + (t & 3u)) * kv_stride_w + kv_offset_w + word;
                rk = *reinterpret_cast<device const uint4*>(kcache + src);
                rv = *reinterpret_cast<device const uint4*>(vcache + src);
            }
            *reinterpret_cast<threadgroup uint4*>(sk + tdst) = rk;
            *reinterpret_cast<threadgroup uint4*>(sv + tdst) = rv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        while (have) {
            const uint blk0 = row_ids[slot];
            const uint blk1 = row_ids[slot + 1u];
            const bool ok0 = (blk0 < complete_blocks);
            const bool ok1 = (blk1 < complete_blocks);
            // Próximo par com algum bloco na faixa.
            uint next = slot + 2u;
            bool have_next = false;
            for (; next + 1u < n_valid; next += 2u) {
                if (row_ids[next] < complete_blocks || row_ids[next + 1u] < complete_blocks) { have_next = true; break; }
            }
            if (have_next) {
                const uint blk = row_ids[next + ((t < 4u) ? 0u : 1u)];
                if (blk < complete_blocks) {
                    const uint src = (blk * 4u + (t & 3u)) * kv_stride_w + kv_offset_w + word;
                    rk = *reinterpret_cast<device const uint4*>(kcache + src);
                    rv = *reinterpret_cast<device const uint4*>(vcache + src);
                }
            }
            threadgroup const uint32_t* ck = sk + cur * 8u * IDXQ_HW;
            threadgroup const uint32_t* cv = sv + cur * 8u * IDXQ_HW;
            float s[8];
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        ck + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
            } else {
                s[0] = -INFINITY; s[1] = -INFINITY; s[2] = -INFINITY; s[3] = -INFINITY;
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<threadgroup const uint4*>(
                        ck + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[4u + b] = simd_sum(p);
                }
            } else {
                s[4] = -INFINITY; s[5] = -INFINITY; s[6] = -INFINITY; s[7] = -INFINITY;
            }

            const float m0 = max(max(s[0], s[1]), max(s[2], s[3]));
            const float m1 = max(max(s[4], s[5]), max(s[6], s[7]));
            const float bmax = max(m0, m1);
            if (bmax > running_max) {
                const float factor = (running_max > -INFINITY)
                    ? metal::precise::exp(running_max - bmax)
                    : 0.0f;
                running_sum *= factor;
                #pragma unroll
                for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                running_max = bmax;
            }
            float my_w = 0.0f;
            if (lane < 8u) {
                const bool bok = (lane < 4u) ? ok0 : ok1;
                my_w = bok ? metal::precise::exp(s[lane] - running_max) : 0.0f;
            }
            running_sum += simd_sum(my_w);
            if (ok0) {
                const uint first0 = blk0 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        cv + b * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (ok1) {
                const uint first1 = blk1 * 4u;
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, 4u + b);
                    const uint4 vw = *reinterpret_cast<threadgroup const uint4*>(
                        cv + (4u + b) * (IDX_QSA_HEAD_DIM >> 1) + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
            if (have_next) {
                cur ^= 1u;
                *reinterpret_cast<threadgroup uint4*>(sk + cur * 8u * IDXQ_HW + tdst) = rk;
                *reinterpret_cast<threadgroup uint4*>(sv + cur * 8u * IDXQ_HW + tdst) = rv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            slot = next;
            have = have_next;
        }
        slot = n_valid & ~1u;
        if (slot < n_valid) {
            const uint blk = row_ids[slot];
            if (blk < complete_blocks) {
                const uint first = blk * 4u;
                float s[4];
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint4 kw = *reinterpret_cast<device const uint4*>(
                        kcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    float p = 0.0f;
                    p += q_lane[0] * as_type<float>(kw.x << 16);
                    p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
                    p += q_lane[2] * as_type<float>(kw.y << 16);
                    p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
                    p += q_lane[4] * as_type<float>(kw.z << 16);
                    p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
                    p += q_lane[6] * as_type<float>(kw.w << 16);
                    p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
                    s[b] = simd_sum(p);
                }
                const float bmax = max(max(s[0], s[1]), max(s[2], s[3]));
                if (bmax > running_max) {
                    const float factor = (running_max > -INFINITY)
                        ? metal::precise::exp(running_max - bmax)
                        : 0.0f;
                    running_sum *= factor;
                    #pragma unroll
                    for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
                    running_max = bmax;
                }
                const float my_w = (lane < 4u) ? metal::precise::exp(s[lane] - running_max) : 0.0f;
                running_sum += simd_sum(my_w);
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const float wb = simd_broadcast(my_w, b);
                    const uint4 vw = *reinterpret_cast<device const uint4*>(
                        vcache + (first + b) * kv_stride_w + kv_offset_w + lane_w);
                    acc[0] += wb * as_type<float>(vw.x << 16);
                    acc[1] += wb * as_type<float>(vw.x & 0xFFFF0000u);
                    acc[2] += wb * as_type<float>(vw.y << 16);
                    acc[3] += wb * as_type<float>(vw.y & 0xFFFF0000u);
                    acc[4] += wb * as_type<float>(vw.z << 16);
                    acc[5] += wb * as_type<float>(vw.z & 0xFFFF0000u);
                    acc[6] += wb * as_type<float>(vw.w << 16);
                    acc[7] += wb * as_type<float>(vw.w & 0xFFFF0000u);
                }
            }
        }
    }

    for (uint t = tail_start; t < visible; ++t) {
        const uint4 kw = *reinterpret_cast<device const uint4*>(
            kcache + t * kv_stride_w + kv_offset_w + lane_w);
        float p = 0.0f;
        p += q_lane[0] * as_type<float>(kw.x << 16);
        p += q_lane[1] * as_type<float>(kw.x & 0xFFFF0000u);
        p += q_lane[2] * as_type<float>(kw.y << 16);
        p += q_lane[3] * as_type<float>(kw.y & 0xFFFF0000u);
        p += q_lane[4] * as_type<float>(kw.z << 16);
        p += q_lane[5] * as_type<float>(kw.z & 0xFFFF0000u);
        p += q_lane[6] * as_type<float>(kw.w << 16);
        p += q_lane[7] * as_type<float>(kw.w & 0xFFFF0000u);
        const float score = simd_sum(p);
        float weight;
        if (score > running_max) {
            const float factor = (running_max > -INFINITY)
                ? metal::precise::exp(running_max - score)
                : 0.0f;
            running_sum *= factor;
            #pragma unroll
            for (uint j = 0u; j < IDX_QSA_DIMS_PER_LANE; ++j) acc[j] *= factor;
            running_max = score;
            weight = 1.0f;
        } else {
            weight = metal::precise::exp(score - running_max);
        }
        running_sum += weight;
        const uint4 vw = *reinterpret_cast<device const uint4*>(
            vcache + t * kv_stride_w + kv_offset_w + lane_w);
        acc[0] += weight * as_type<float>(vw.x << 16);
        acc[1] += weight * as_type<float>(vw.x & 0xFFFF0000u);
        acc[2] += weight * as_type<float>(vw.y << 16);
        acc[3] += weight * as_type<float>(vw.y & 0xFFFF0000u);
        acc[4] += weight * as_type<float>(vw.z << 16);
        acc[5] += weight * as_type<float>(vw.z & 0xFFFF0000u);
        acc[6] += weight * as_type<float>(vw.w << 16);
        acc[7] += weight * as_type<float>(vw.w & 0xFFFF0000u);
    }

    const float reciprocal = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    device float4* out4 = reinterpret_cast<device float4*>(out + q_base + dim0);
    out4[0] = float4(acc[0] * reciprocal, acc[1] * reciprocal, acc[2] * reciprocal, acc[3] * reciprocal);
    out4[1] = float4(acc[4] * reciprocal, acc[5] * reciprocal, acc[6] * reciprocal, acc[7] * reciprocal);
}

#define IDXQ_PF_KERNEL(NAME, MODE)                                                \
kernel void NAME(                                                                 \
    device const float*    q           [[buffer(0)]],                             \
    device const uint32_t* kcache      [[buffer(1)]],                             \
    device const uint32_t* vcache      [[buffer(2)]],                             \
    device float*          out         [[buffer(3)]],                             \
    device const uint*     block_ids   [[buffer(4)]],                             \
    device const uint*     block_valid [[buffer(5)]],                             \
    constant uint&         heads       [[buffer(6)]],                             \
    constant uint&         kv_heads    [[buffer(7)]],                             \
    constant uint&         kv_len      [[buffer(8)]],                             \
    constant uint&         q_len       [[buffer(9)]],                             \
    constant uint&         top_k       [[buffer(10)]],                            \
    constant uint&         ratio       [[buffer(11)]],                            \
    constant float&        scale       [[buffer(12)]],                            \
    uint tg [[threadgroup_position_in_grid]],                                     \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    threadgroup uint32_t sk[16u * IDXQ_HW];                                       \
    threadgroup uint32_t sv[16u * IDXQ_HW];                                       \
    idxq_pf_impl<MODE>(q, kcache, vcache, out, block_ids, block_valid,            \
        heads, kv_heads, kv_len, q_len, top_k, ratio, scale, tg, tid, sg, lane, sk, sv); \
}
IDXQ_PF_KERNEL(k_prefill_idxq_sparse_pf, 0u)
#undef IDXQ_PF_KERNEL
