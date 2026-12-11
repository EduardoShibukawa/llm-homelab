---
id: ASR-002
title: "ASR-002: Correção Numérica"
type: asr
status: approved
layer: "3. Architecturally Significant Requirements (ASRs)"
updated: 2026-12-10
---

# ASR-002: Correção Numérica

## Referência

- **Primária**: MTPLX (`qwen4_exp.py` com fusões desligadas, flags listadas na TASK-000 item 2)
- Nunca comparar com o checkpoint bf16 original (ruído da quantização é ordens de grandeza maior que as tolerâncias)
- **Secundária**: HF `qwen4_moe` camada a camada (pesos desquantizados, entrada capturada do dump) — não o modelo inteiro em bf16 (~70 GB, não cabe)
- **mlx-lm**: apenas para blocos `qwen3_5`/`qwen3_next` (não tem Qwen4)

## Tolerâncias (corrigidas)

### Por camada
- Erro relativo ‖Δ‖/‖ref‖ < 1e-2 (bf16)
- Entrada: teacher-forced da referência

### Logits
- KL(ref‖engine) < 1e-3 por token
- Concordância de top-1 ≥ 99.5% em teacher forcing

### Greedy decode
- Idêntico até a primeira posição em que a margem top1−top2 da referência for < ε
- Conta-se a divergência só fora de quase-empates
- "Bit-exato" fica só para o próprio engine: MTP × AR no mesmo caminho e determinismo run a run
- Tolerância para divergência por ordem de redução: removida (bit-exato é no mesmo caminho, não há divergência a tolerar)

### Tokenizer
- Golden tests: encode/decode byte a byte contra Python
- Gerados automaticamente a partir de centenas de conversas

### Encoder de chat
- Golden tests: output byte a byte contra Python (814 + 351 = 1.165 linhas)
- Inclui parser de tool calls
- Reasoning levels: xhigh, high, low, off (não medium)

### Estado GDN
- Snapshot/restore/rollback: paridade de estado após aceitar/rejeitar tokens
- Golden tests para estado GDN (2 slots; 4 na camada da PLE: conv, recorrente, PLE conv, histórico de n-gramas)

### Estado PLE
- Snapshot/restore/rollback: conv dilatada (9 posições) + histórico de n-gramas
- Golden tests para PLE (conv dilatada + histórico de n-gramas)

### Estado QSA (cache do indexer)
- Snapshot/restore/rollback: KV + raw_keys + pooled (invariante posicional)
- Golden tests para QSA (incluindo meio de bloco, restore de sub-prefixo)

### Estado cabeça MTP
- Snapshot/restore/rollback: QSACache próprio
- Golden tests para cabeça MTP

### Speculative decoding (MTP)
- Para greedy: bit-exato MTP × AR no mesmo caminho
- Para sampling: rejection sampling preserva a distribuição (não "output idêntico")


## Como medir

1. Dump teacher-forced por camada (referência: MTPLX)
2. Comparar erro relativo por camada
3. Comparar KL e top-1 dos logits
4. Greedy decode em N prompts fixos, comparar token a token (com quase-empates)
5. Golden tests do tokenizer e encoder (gerados do Python)
6. Golden tests do estado GDN, PLE, QSA e cabeça MTP (snapshot/restore/rollback)

## Configuração de benchmark

- Contexto fixo
- Na tomada
- Nenhum outro servidor rodando
- Memória medida com contexto definido (ASR-001)