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
// O comparador é uma ORDEM TOTAL (associativa e comutativa, portanto
// independente da ordem de agendamento), equivalente à regra do `greedy_token`
// dos testes S8 (`best = 0; for i in 1..n { if logits[i] > logits[best] { best = i; } }`):
// - se `logits[0]` é NaN, nenhuma comparação `logits[i] > NaN` é verdadeira,
//   então `(NaN, 0)` vence tudo (mantém índice 0 — cobre também o caso de
//   todos NaN);
// - caso contrário, valores finitos/±inf vencem qualquer NaN em `i > 0`, em
//   ordem de valor decrescente e desempate pelo **índice menor**;
// - threads sem elemento válido carregam o sentinela `(-inf, 0xFFFFFFFF)`, que
//   perde de qualquer índice real (inclusive `-inf` em índice `< 0xFFFFFFFF`).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant constexpr uint TOP_ARGMAX_THREADS = 256;
constant constexpr uint TOP_ARGMAX_PER_THREAD = 32;
constant constexpr uint TOP_ARGMAX_CHUNK = TOP_ARGMAX_THREADS * TOP_ARGMAX_PER_THREAD;
constant constexpr uint TOP_ARGMAX_MAX_CHUNKS = 256;
constant constexpr uint TOP_ARGMAX_SENTINEL = 0xFFFFFFFFu;

/// `(v, i)` deve substituir `(bv, bi)`? Ordem total equivalente a
/// `greedy_token` (`best = 0; if logits[i] > logits[best] { best = i; }`):
/// 1. `(NaN, 0)` é o topo da ordem (se `logits[0]` é NaN, nenhum elemento
///    satisfaz `x > NaN`, logo índice 0 permanece vencedor — inclusive quando
///    todos os logits são NaN);
/// 2. qualquer valor não-NaN vence `(NaN, i)` com `i > 0`;
/// 3. entre não-NaN, vence o maior valor; no empate, vence o índice menor.
inline bool top_argmax_better(float v, uint i, float bv, uint bi) {
    const bool v_nan0 = (i == 0u) && isnan(v);
    const bool bv_nan0 = (bi == 0u) && isnan(bv);
    if (bv_nan0) return false;
    if (v_nan0) return true;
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

/// Comparador de ordem total para o top-k: NaN é tratado como `-INFINITY`
/// (nunca vence), valor decrescente, desempate pelo índice menor. Os kernels
/// convertem NaN em `-INFINITY` na leitura; os guardas `isnan` aqui são defesa
/// extra (a passagem 2 lê candidatos já limpos).
inline bool topk_better(float v, uint i, float bv, uint bi) {
    if (isnan(v)) return false;
    if (isnan(bv)) return true;
    if (v > bv) return true;
    if (v < bv) return false;
    return i < bi;
}

/// Redução em árvore dentro do threadgroup (idêntica a `top_argmax_tree`,
/// porém com o comparador `topk_better`).
inline void topk_tree(
    threadgroup float* tg_val,
    threadgroup uint* tg_idx,
    uint t) {
    for (uint stride = TOP_ARGMAX_THREADS >> 1u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            if (topk_better(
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

// ---------------------------------------------------------------------------
// `k_topk_block` + `k_topk_reduce`: top-K determinístico (1 <= K <= 64) na GPU,
// espelhando o padrão de duas passagens do argmax. Em vez de mutar/mascarar o
// vencedor local, cada iteração `k` roda a redução `argmax` paralela de novo,
// restringindo os candidatos aos "estritamente piores que o vencedor anterior"
// (`(v < pv) || (v == pv && i > pi)`), o que enumera os K melhores na ordem
// decrescente do comparador, sem qualquer mutação local.
// ---------------------------------------------------------------------------

/// Passagem 1: grade `(chunks, rows)`. Cada threadgroup extrai até `topk`
/// melhores `(valor, índice)` do seu pedaço de vocabulário em `cand_val` /
/// `cand_idx` `[row, chunk, topk]`.
kernel void k_topk_block(
    device const float* logits   [[buffer(0)]],
    device float*       cand_val [[buffer(1)]],
    device uint32_t*    cand_idx [[buffer(2)]],
    constant uint&      vocab    [[buffer(3)]],
    constant uint&      chunks   [[buffer(4)]],
    constant uint&      topk     [[buffer(5)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 t2  [[thread_position_in_threadgroup]]) {
    threadgroup float tg_val[TOP_ARGMAX_THREADS];
    threadgroup uint  tg_idx[TOP_ARGMAX_THREADS];
    threadgroup float sh_prev_val;
    threadgroup uint  sh_prev_idx;

    const uint row = tid.y;
    const uint chunk = tid.x;
    const uint t = t2.x;
    device const float* row_logits = logits + size_t(row) * vocab;
    const uint base = chunk * TOP_ARGMAX_CHUNK;

    for (uint k = 0u; k < topk; ++k) {
        if (t == 0u) {
            // Publica o vencedor da iteração anterior (`tg_*[0]`) para todos os
            // threads. Na iteração 0 não há vencedor: todo candidato é válido.
            sh_prev_val = (k == 0u) ? -INFINITY : tg_val[0];
            sh_prev_idx = (k == 0u) ? TOP_ARGMAX_SENTINEL : tg_idx[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float best = -INFINITY;
        uint best_index = TOP_ARGMAX_SENTINEL;
        for (uint i = 0u; i < TOP_ARGMAX_PER_THREAD; ++i) {
            const uint index = base + i * TOP_ARGMAX_THREADS + t;
            if (index < vocab) {
                float value = row_logits[index];
                if (isnan(value)) { value = -INFINITY; }
                const bool eligible = (k == 0u)
                    || topk_better(sh_prev_val, sh_prev_idx, value, index);
                if (eligible && topk_better(value, index, best, best_index)) {
                    best = value;
                    best_index = index;
                }
            }
        }

        tg_val[t] = best;
        tg_idx[t] = best_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_tree(tg_val, tg_idx, t);
        if (t == 0u) {
            cand_val[(size_t(row) * chunks + chunk) * topk + k] = tg_val[0];
            cand_idx[(size_t(row) * chunks + chunk) * topk + k] = tg_idx[0];
        }
    }
}

/// Passagem 2: grade `(rows)`. Reduz `chunks * topk` candidatos nos `topk`
/// finais ordenados desc em `out_val` / `out_idx` `[row, topk]`.
kernel void k_topk_reduce(
    device const float*    cand_val   [[buffer(0)]],
    device const uint32_t* cand_idx   [[buffer(1)]],
    device float*          out_val    [[buffer(2)]],
    device uint32_t*       out_idx    [[buffer(3)]],
    constant uint&         cand_count [[buffer(4)]],
    constant uint&         topk       [[buffer(5)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint2 t2  [[thread_position_in_threadgroup]]) {
    threadgroup float tg_val[TOP_ARGMAX_THREADS];
    threadgroup uint  tg_idx[TOP_ARGMAX_THREADS];
    threadgroup float sh_prev_val;
    threadgroup uint  sh_prev_idx;

    const uint row = tid.x;
    const uint t = t2.x;
    device const float* row_cand_val = cand_val + size_t(row) * cand_count;
    device const uint32_t* row_cand_idx = cand_idx + size_t(row) * cand_count;

    for (uint k = 0u; k < topk; ++k) {
        if (t == 0u) {
            sh_prev_val = (k == 0u) ? -INFINITY : tg_val[0];
            sh_prev_idx = (k == 0u) ? TOP_ARGMAX_SENTINEL : tg_idx[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float best = -INFINITY;
        uint best_index = TOP_ARGMAX_SENTINEL;
        for (uint c = t; c < cand_count; c += TOP_ARGMAX_THREADS) {
            float value = row_cand_val[c];
            uint index = row_cand_idx[c];
            if (isnan(value)) { value = -INFINITY; }
            const bool eligible = (k == 0u)
                || topk_better(sh_prev_val, sh_prev_idx, value, index);
            if (eligible && topk_better(value, index, best, best_index)) {
                best = value;
                best_index = index;
            }
        }

        tg_val[t] = best;
        tg_idx[t] = best_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_tree(tg_val, tg_idx, t);
        if (t == 0u) {
            out_val[size_t(row) * topk + k] = tg_val[0];
            out_idx[size_t(row) * topk + k] = tg_idx[0];
        }
    }
}