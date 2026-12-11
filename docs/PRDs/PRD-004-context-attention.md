---
id: PRD-004
title: "PRD-004: Context Attention (QSA indexer_budget)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-004: Context Attention (QSA indexer_budget)

## Contexto

O vídeo sobre otimização do Qwen 4 35B sugere ajustar a atenção ao contexto. No entanto, o Qwen4-35B-A3B **não tem sliding window**. O que ele tem é o **QSA** (Qwen Sparse Attention): um indexer que seleciona blocos de tokens até `indexer_budget` (2048). Acima de 2048 tokens, a atenção é **esparsa** (top 512 blocos de 4 tokens + cauda). Abaixo de 2048, é **densa**. Em agente de código, praticamente todo prompt passa de 2K tokens, então o modo normal de operação é esparso.

## Fatos corrigidos

- O Qwen4-35B-A3B **não tem sliding window** — QSA (sparse) acima de 2048 tokens, densa abaixo
- As camadas GDN são recorrentes e não podem ser "full"
- O que ele tem é o **QSA**: indexer com `indexer_budget` (padrão 2048, compress_ratio 4)
- **Attention sink (StreamingLLM)** só faz sentido com KV descartado (janela deslizante). Com KV completo, os primeiros tokens já são atendidos. Remover.
- **"chunked"** (atender chunks separadamente) é mudança de arquitetura que precisa de treino. Em inferência, piora. Remover.

## O único knob real: indexer_budget

- `indexer_budget`: número de tokens que o indexer seleciona
  - Default: 2048 (código)
  - Aumentar → mais contexto atendido, mais compute (O(n) em atenção)
  - Desligar seleção → atenção densa (mais compute, menos alucinações?)
  - Testável no MTPLX hoje

## YaRN > 262K

- Viável, MTPLX já faz YaRN estático para 1M
- Memória do KV:
  - Por token: ~25.5 KB (KV 20 KB + raw_keys 2.5 KB + pooled 0.6 KB + cabeça MTP)
  - Em 262K: ~6.6 GB
  - Em 1M: ~25,5 GiB (requer KV q4)
- Definir quantização de KV para contextos longos

## Classificação

**Experimento** — testar no MTPLX antes de escrever no engine.

- Hipótese: aumentar indexer_budget reduz alucinações
- Eval: subconjunto de código + 3D + s2_kv_wal, N ≥ 3 seeds
- Medir: tok/s, pass@1, alucinações
- Variantes: indexer_budget padrão (2048) × 4× (8192) × denso (sem seleção)

## Critérios de aceite (experimento)

- [ ] indexer_budget 4× vs padrão: alucinações reduzem ≥ 20%?
- [ ] indexer_budget 4× vs padrão: tok/s não cai mais de 30%?
- [ ] indexer_budget denso vs padrão: alucinações reduzem ≥ 30%?
- [ ] indexer_budget denso vs padrão: tok/s não cai mais de 50%?
- Se sim → o engine implementa como perfil de carga (fixado na carga, ver SPEC-001 › Campos de configuração de carga); no MTPLX o experimento usa o parâmetro de request
- Se não → descartar

## Removidos (não aplicáveis)

- ~~attention_sink~~ (no-op com KV completo, degrada se implementado como eviction)
- ~~chunked attention~~ (mudança de arquitetura, precisa de treino)
- ~~sliding window~~ (modelo não tem)
- ~~full context attention~~ (não existe; o padrão é esparsa acima de 2048)