# Re-estimativa Fase 0 por Rota (TASK-000 item 20)

**Escopo:** Fase 0 apenas (PLANO_ENGINE.md:275-288). Fusão de kernels = Fase 4 (fora do escopo).

**Critério de contagem de kernels fundidos:** Uma função exportada em `mtplx.kernels/*` = 1 kernel fundido (critério: `kernel_mtplx` contém `mtplx.kernels` no inventário). Não agrupa variantes do mesmo kernel.

---

## Rota mlx-c híbrida

**Premissa:** Reusa kernels Metal do MLX (`quantized_matmul`, `rms_norm`, `conv1d`, `gather_qmm`, `matmul`, `softmax`). Fase 0 = kernels individuais corretos e lentos. Fusão = Fase 4.

### Unidades de trabalho Fase 0

1. 91 ops individuais (kernels não fundidos) — MLX cobre ~80% via `quantized_matmul`, `rms_norm`, `conv1d`, `gather_qmm`, `matmul`, `softmax`
2. Loader + sidecar: safetensors streaming, n-gram SSD mmap
3. Tokenizer/Encoder: `tiktoken.model`, `encoding_qwen4.py`
4. Sampling/API + Paridade: top-k/p/temp, HTTP/SSE server, KL, top-1, erro relativo, golden tests

**Total kernels fundidos Fase 4:** 24  
**Total unidades trabalho Fase 0:** 95

**Fatores de esforço:** Qualitativos (ops individuais × complexidade, integração MLX, paridade). Fusão (24 kernels) é trabalho Fase 4.

**Semanas estimadas:** `null` (não derivável sem base quantitativa)

**Observação:** Inventário real dá 24 kernels `mtplx.kernels` (QSA 11, GDN 6, HC 4, MoE 3). Critério: kernels em `mtplx.kernels/*` com implementação Metal fundida.

**Diferença HC/MTP vs r6:** O inventário r6 reportava HC=6 (incluía 2 itens que não são `mtplx.kernels`) e MTP=1 (`mtp_attention` usa `DecoderLayer`, não `mtplx.kernels`). O r8 corrige: HC=4 (os 4 kernels HC reais em `mtplx.kernels`: `fused_hyper_read`, `fused_hyper_read_v3`, `hc_verify_read.read_rows`, `hc_prefill.hc_prefill_read`), MTP=0.

---

## Rota do zero

**Premissa:** Implementa todos os Metal shaders, dispatch, memory management sem MLX.

**Diferencial vs mlx-c:** +Metal shaders custom (91 ops Fase 0 + 24 kernels Fase 4), +dispatch pipeline, +memory mgmt, -MLX dependency

### Unidades de trabalho adicionais Fase 0

1. 91 ops individuais: Metal shaders para `quantized_matmul` 4/8-bit, `rms_norm`, `conv1d`, `gather_qmm`, `matmul`, `softmax` (MLX não reusado)
2. Dispatch pipeline próprio (command buffers, synchronization)
3. Memory management próprio (allocators, pools, COW)

### Unidades de trabalho adicionais Fase 4

1. Metal shaders custom para 24 kernels fundidos (`mtplx.kernels`)
2. Graph capture próprio (sem `mx.compile`)

**Total unidades trabalho Fase 0:** 95  
**Total unidades trabalho Fase 4:** 24

**Justificativa mesmas unidades Fase 0:** A Fase 0 em ambas rotas corresponde às mesmas 91 ops individuais + 4 integrações definidas no escopo da Fase 0 (PLANO_ENGINE.md:275-288). A diferença entre rotas está na IMPLEMENTAÇÃO dessas 95 unidades: mlx-c reusa kernels MLX (~80%), enquanto do zero exige escrever os Metal shaders correspondentes. As 95 unidades de TRABALHO são as mesmas; o ESFORÇO por unidade difere.

**Fatores de esforço:** Qualitativos (shader effort, dispatch overhead, memory mgmt effort)

**Semanas estimadas:** `null` (não derivável sem base quantitativa)

**Observação:** Fase 0 = 95 unidades (91 ops + 4 integrações); Fase 4 = 24 kernels fundidos.

---

## Premissas × Fatores × Fonte

| Premissa | Fator | Fonte |
|---|---|---|
| 24 kernels fundidos MTPLX (`mtplx.kernels`) | Inventário corrigido (91 ops → 24 `mtplx.kernels`) | `op_inventory_qwen4_exp.json` |
| MLX cobre 80%+ kernels individuais | `mx.quantized_matmul`, `rms_norm`, `conv1d`, `gather_qmm`, `matmul`, `softmax` | `qwen4_exp.py` imports |
| Quantized matmul 4/8-bit | 282 overrides 8-bit g64 no pack | `config.json` quantization |
| Tokenizer real | `tiktoken.model`, `encoding_qwen4.py` | Pack assets |
| Encoder real | `encoding_qwen4.py` (1.165 linhas) | Pack assets |
| Paridade critérios | KL<1e-3, top-1≥99.5%, rel_err<1e-2 | `PLANO_ENGINE.md` |
| Validação objetiva | `make test`, `pytest` | CI scripts |

---

## Reconciliação 24 vs 27

**Explicação:** O número 27 (r6) vinha de contagem por componente que incluía itens fora de `mtplx.kernels`. A diferença real vem de:
- **HC: 6 → 4** — r6 contava 2 itens que não são `mtplx.kernels`; o inventário atual mantém só os 4 HC reais em `mtplx.kernels`: `fused_hyper_read`, `fused_hyper_read_v3`, `hc_verify_read.read_rows`, `hc_prefill.hc_prefill_read`.
- **MTP: 1 → 0** — r6 contava `mtp_attention`; correção: usa `DecoderLayer`, não é kernel `mtplx.kernels`.

QSA (11), GDN (6), HC (4), MoE (3) = 24. PLE/RoPE = 0.

### Detalhe por componente

| Componente | Kernels `mtplx.kernels` |
|---|---|
| QSA | 11 |
| GDN | 6 |
| HC | 4 |
| MoE | 3 |
| MTP | 0 |
| PLE | 0 |
| RoPE | 0 |
| **Total** | **24** |

---

## Reconciliação de estimativas anteriores

**Status:** TODAS REJEITADAS — não derivam da Fase 0 pura

| Estimativa | Motivo |
|---|---|
| 6-10 semanas (mlx-c) | Inclui fusão kernels (Fase 4), graph capture |
| 14-22 semanas (do zero) | Inclui fases 3, 4, 5 |
| 23 semanas (mlx-c híbrida) | Constante sem derivação, inclui Fase 4/5 |
| 54 semanas (do zero) | Constante sem derivação, inclui Fase 3/4/5 |

**Conclusão:** Fase 0 pura não permite derivação de semanas sem premissas quantitativas de produtividade.

---

## Recomendação

1. Rastrear em unidades de trabalho Fase 0: 91 ops individuais + 4 integrações = 95 unidades
2. Rastrear em unidades de trabalho Fase 4: 24 kernels fundidos (`mtplx.kernels`: QSA 11, GDN 6, HC 4, MoE 3)
3. Medir velocidade empírica: concluir 1 op individual + integração → medir tempo real → extrapolar Fase 0; concluir 1 kernel fundido → medir Fase 4
4. Não fixar semanas a priori: sem medição empírica, qualquer número é especulativo
5. Marcar estimativas anteriores (6-10, 14-22, 23, 54) como REJEITADAS para planejamento

---

## Compatibilidade com escopo

- **Kernels fundidos na Fase 0:** `false`
- **Justificativa:** PLANO_ENGINE.md:275-288 define Fase 0 como "kernels corretos e lentos". Fusão de kernels = Fase 4. Kernels fundidos do inventário são TRABALHO DA FASE 4, não Fase 0. A Fase 0 implementa kernels individuais (não fundidos) + integrações.
- **Unidades Fase 0 real:** 91 ops individuais (não fundidas) + 4 integrações = 95 unidades de trabalho Fase 0
- **Contagem dupla esclarecida:** As 24 ops fundidas do inventário **são um subconjunto das 91 ops** (24 ⊂ 91). Nas 91 aparecem como ops não fundidas; na Fase 4 a fusão é retrabalho sobre essas mesmas ops. Não há sobreposição na contagem de unidades de trabalho: Fase 0 = 91 ops individuais + 4 integrações = 95; Fase 4 = 24 kernels fundidos (retrabalho de fusão).