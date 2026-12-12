// owned by V4b — kernels Metal da fatia V4b (argmax determinístico do top head).
// Owner: V4b (plano V1 §3).
//
// `argmax` na GPU, em **duas passagens determinísticas**, sem atômicas e sem
// ler os logits na CPU (proibição expressa da fatia V4b): o passo de decode
// devolve ao host apenas 4 bytes por linha (o token).
//
// - passagem 1 (`k_argmax_block`): grade `(chunks, rows)`, um threadgroup de
//   256 threads por pedaço de `TOP_ARGMAX_CHUNK` logits. Cada thread percorre
//   o pedaço em passos de 256 elementos (leitura coalescente) mantendo o melhor
//   par (valor, índice); redução em árvore dentro do threadgroup (stride
//   fixo 128/64/.../1, com barreira) escreve um candidato por pedaço.
// - passagem 2 (`k_argmax_reduce`): um threadgroup por linha reduz os
//   `chunks <= TOP_ARGMAX_MAX_CHUNKS` candidatos e grava `(token, valor)`.
//
// O comparador é uma ORDEM TOTAL (valor decrescente, índice crescente), que é
// associativa e comutativa: o resultado não depende da ordem de agendamento,
// e o empate de fronteira resolve pelo **índice menor**, igual ao
// `greedy_token` dos testes S8 (`if logits[i] > logits[best]`: o primeiro
// índice vence). NaN nunca vence (mesma semântica do `>` do Rust). Threads sem
// elemento válido carregam o sentinela `(-inf, 0xFFFFFFFF)`, que perde de
// qualquer índice real.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint TOP_ARGMAX_THREADS = 256;
constant constexpr uint TOP_ARGMAX_PER_THREAD = 32;
constant constexpr uint TOP_ARGMAX_CHUNK = TOP_ARGMAX_THREADS * TOP_ARGMAX_PER_THREAD;
constant constexpr uint TOP_ARGMAX_MAX_CHUNKS = 256;
constant constexpr uint TOP_ARGMAX_SENTINEL = 0xFFFFFFFFu;

/// `(v, i)` deve substituir `(bv, bi)`? Ordem total: valor maior, ou valor
/// igual e índice menor. NaN **nunca** vence — mesma semântica do `>` do
/// `greedy_token` dos testes S8 (`if logits[i] > logits[best]`), em que NaN
/// comparado com qualquer coisa dá falso. Sem essa guarda o NaN venceria o
/// sentinela `(-inf, 0xFFFFFFFF)` pelo desempate de índice.
inline bool top_argmax_better(float v, uint i, float bv, uint bi) {
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    if (v > bv) return true;
    if (v < bv) return false;
    return i < bi;
}

/// Redução em árvore dentro do threadgroup (stride fixo, barreira por nível).
inline void top_argmax_tree(
    threadgroup float* tg_val,
    threadgroup uint* tg_idx,
    uint t) {
    for (uint stride = TOP_ARGMAX_THREADS >> 1u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            if (top_argmax_better(
                    tg_val[t + stride], tg_idx[t + stride], tg_val[t], tg_idx[t])) {
                tg_val[t] = tg_val[t + stride];
                tg_idx[t] = tg_idx[t + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_argmax_block(
    device const float* logits   [[buffer(0)]],
    device float*       cand_val [[buffer(1)]],
    device uint32_t*    cand_idx [[buffer(2)]],
    constant uint&      vocab    [[buffer(3)]],
    constant uint&      chunks   [[buffer(4)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 t2  [[thread_position_in_threadgroup]]) {
    threadgroup float tg_val[TOP_ARGMAX_THREADS];
    threadgroup uint tg_idx[TOP_ARGMAX_THREADS];

    const uint row = tid.y;
    const uint chunk = tid.x;
    const uint t = t2.x;
    device const float* row_logits = logits + size_t(row) * vocab;
    const uint base = chunk * TOP_ARGMAX_CHUNK;

    float best = -INFINITY;
    uint best_index = TOP_ARGMAX_SENTINEL;
    for (uint i = 0u; i < TOP_ARGMAX_PER_THREAD; ++i) {
        const uint index = base + i * TOP_ARGMAX_THREADS + t;
        if (index < vocab) {
            const float value = row_logits[index];
            if (top_argmax_better(value, index, best, best_index)) {
                best = value;
                best_index = index;
            }
        }
    }

    tg_val[t] = best;
    tg_idx[t] = best_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top_argmax_tree(tg_val, tg_idx, t);
    if (t == 0u) {
        cand_val[size_t(row) * chunks + chunk] = tg_val[0];
        cand_idx[size_t(row) * chunks + chunk] = tg_idx[0];
    }
}

kernel void k_argmax_reduce(
    device const float*    cand_val [[buffer(0)]],
    device const uint32_t* cand_idx [[buffer(1)]],
    device uint32_t*       tokens   [[buffer(2)]],
    device float*          max_val  [[buffer(3)]],
    constant uint&         chunks   [[buffer(4)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 t2  [[thread_position_in_threadgroup]]) {
    threadgroup float tg_val[TOP_ARGMAX_THREADS];
    threadgroup uint tg_idx[TOP_ARGMAX_THREADS];
    const uint t = t2.x;

    const uint row = tid.x;
    float best = -INFINITY;
    uint best_index = TOP_ARGMAX_SENTINEL;
    if (t < chunks) {
        best = cand_val[size_t(row) * chunks + t];
        best_index = cand_idx[size_t(row) * chunks + t];
    }

    tg_val[t] = best;
    tg_idx[t] = best_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top_argmax_tree(tg_val, tg_idx, t);
    if (t == 0u) {
        // O vencedor está na raiz da árvore (`tg_*[0]`), NÃO no registro
        // local do thread 0 — só coincidem quando o candidato do thread 0 já é
        // o máximo (foi exatamente o bug que o teste sintético pegou: 2 de 3
        // linhas certas "por sorte" e a terceira errada).
        tokens[row] = tg_idx[0];
        max_val[row] = tg_val[0];
    }
}