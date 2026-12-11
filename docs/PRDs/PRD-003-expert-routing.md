---
id: PRD-003
title: "PRD-003: Expert Routing (Experimento)"
type: prd
status: approved
layer: "4. Product Requirements Documents (PRDs)"
updated: 2026-12-10
---

# PRD-003: Expert Routing (Experimento)

## Contexto

O vídeo sobre otimização do Qwen 4 35B sugere aumentar experts por token (8→16) para melhorar matemática. No entanto, o modelo foi treinado com top-8 e `norm_topk_prob=True`.

## Fatos corrigidos

- O modelo tem **256** experts (não 128)
- `num_experts_per_token=1 → greedy` mistura conceitos (greedy é de sampling, não de roteamento)
- `expert_load_balancing: aux_loss` é termo de **treinamento** (não faz nada em inferência)
- `bias` em inferência altera o modelo
- `top_p`/`adaptive` routing são pesquisa, não feature

## Custo real em decode

- Expert: 3 × 2048 × 512 ≈ 3,1M params ≈ 1,8 MB (q4/g64)
- Top-8 × 40 camadas: ~0,57 GB/token
- Top-16 × 40 camadas: ~1,13 GB/token (+30% de bytes)
- Impacto: −20–25% de tok/s em AR
- Pior aceitação do MTP (draft head treinado com top-8)
- Verify mais caro (união de experts entre k+1 tokens)

## Classificação

**Experimento** — testar no MTPLX antes de escrever no engine.

- Hipótese: top-16 melhora pass@1 em matemática
- Eval: subconjunto de matemática + s2_kv_wal, N ≥ 3 seeds
- Medir: tok/s, pass@1, aceitação MTP
- Se provar ganho: configuração de carga do modelo (perfil "math"), não campo de request
- Se não provar ganho: descartar

## Por request quebra grafos compilados

O MTPLX compila por `top_k` (M4Geometry). Mudar por request complica batching contínuo. Se o experimento provar ganho, fazer como configuração de carga.

## Critérios de aceite (experimento)

- [ ] top-16 vs top-8 em matemática: pass@1 melhora ≥ 5 pontos?
- [ ] top-16 vs top-8: tok/s não cai mais de 25%?
- [ ] top-16 vs top-8: aceitação MTP não cai mais de 10%?
- Se todos sim → implementar como perfil de modelo
- Se algum não → descartar