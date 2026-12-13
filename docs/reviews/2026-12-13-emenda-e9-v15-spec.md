---
id: EMENDA-E9
title: "Emenda E9 — V15: comparação de aceitação no mesmo texto, FRSpec no draft, verify otimizável, borda da regra E1(b)"
date: 2026-12-13
status: aprovada pela coordenadora (autoridade delegada pelo owner); revisão do owner ao final da V1
---

# Emenda E9 — V15

## Evidência (relatório parcial do worker V15, Antigravity, 12-13 ~19:40)
- (a) P3 PASS; decode_1k diverge na posição 24 com margem AR = 0,25 = **exatamente** 2 ULP bf16 (regra E1(b) escrita como "< 2 ULP"); causa provada sem MTP: empate MoE top-8 entre `qmv_wide` (verify) e `qmv_fast` (decode); `spec.rs` sem bug.
- (d) aceitação off (depth 2, decode_1k) 0,5805; **MTPLX medido no mesmo prompt: 0,6239** (também < 0,63). A diferença vem do nosso prefill M=1 divergir do prefill em lote do MTPLX no token 5 (empate MoE, E1/E7) → outra continuação de 256 tokens. thinking_low 0,7028 (MTPLX 0,7190).
- (e) decode off a frio: 90,75 tok/s (AR 73,16). MTPLX hoje: 98,62 tok/s com **FRSpec** (poda do vocabulário do draft para 65K) + verify compilado. Passo nosso: draft+hist 4,69 ms + verify(3) 18,74 ms + commit 0,37 ms. Throttling térmico visível em execuções longas sem pausa (AR 73 → 52).

## Decisão
1. **(a) borda:** a regra E1(b) passa a ser inclusiva — primeira divergência aceita se a margem AR ≤ 2 ULP bf16 (valores de margem bf16 são quantizados; margem = 2 ULP é a mesma classe de quase-empate). Continua exigindo determinismo e que só a primeira divergência seja avaliada.
2. **(d) mesmo texto:** a aceitação é comparada com o MTPLX **no mesmo texto**: o bench do spec usa o prefill em lote da V12 (como o MTPLX) e mede em ≥ 4 prompts (decode_1k, P3 e 2 outros), comparando com o MTPLX nos mesmos prompts. Critério: média nossa ≥ 0,95 × média MTPLX (off e thinking). O número absoluto 0,63 vira informativo (vinha de uma medição do MTPLX que hoje deu 0,6239).
3. **(e) caminhos autorizados:** (i) **FRSpec no draft** — portar a poda de vocabulário do lm_head do draft como o MTPLX faz (o verify segue com o vocabulário completo, então a saída não muda; só a aceitação pode mudar, e é medida); (ii) otimizar `verify.rs` (verify(3)), mantendo `v14_verify` (a)–(d) verde; (iii) usar o prefill em lote da V12 no TTFT. Meta mantida: **≥ 96 tok/s off**.
4. **Protocolo de medição:** máquina fria, pausa de resfriamento entre execuções, N=3 mediana, AC, sob lock — o mesmo da V16a — para não medir throttling térmico.
