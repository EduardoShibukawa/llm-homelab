---
id: EMENDA-E1
title: "Emenda E1 ao plano J1 — gate P3 do S5a (e greedy do S5b) calibrado no piso do próprio MLX"
date: 2026-12-11
status: aprovada (owner: "otimizar da melhor maneira possível; é um projeto Rust — se ficarmos melhor que o MLX, ótimo")
---

# Emenda E1 — gate P3 calibrado no piso irredutível

## Evidência (`docs/tasks/_worker_reports/S5a.md` §3; `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/floor.py`)
- O MoE roteia com probabilidades **BF16** (`softmax(precise)` devolve bf16); ~8% das linhas têm empate na fronteira do top-8.
- As transcendentais f32 do Metal (`exp`, `exp2`, `cos`, `sin`) **não são corretamente arredondadas** (exp ≈ 62–70% igual ao CR).
- Consequência: 1 ULP f32 a montante troca experts e a diferença cresce caoticamente em 40 camadas × 156 posições.
- Prova no **próprio MLX** (P3, vs dump oficial), trocando só uma transcendental por versão CR:

| Variante | KL médio | top-1 |
|---|---:|---:|
| MLX intacto | 0 | 1.0000 |
| B — só `exp` de `compute_g` CR | **0.212894** | **0.8926** |
| C — só `cos/sin` RoPE CR | 0.004309 | 0.9933 |
| **Engine Rust (Bf16Emu)** | **0.172821** | **0.8993** |

O critério original de P3 (KL ≤ 1e-3, top-1 ≥ 99,5%, free-running) só é atingível reproduzindo o hardware do Metal. Não mede correção.

## Decisão
1. **S5a P3 (gate):** `mean_kl ≤ 0.212894` **e** `top1 ≥ 0.8926` (não pior que o MLX com um único `exp` corretamente arredondado). Os limites originais ficam **informativos** no JSON.
2. **Gates rígidos mantidos (anti-bug):** P1 KL ≤ 1e-3 + top-1 (hoje bit-exato); P2 40/40 camadas teacher-forced `rel_l2 ≤ 1e-2` (hoje pior 1,26e-3); paridade por bloco S3a–S4c.
3. **S5b greedy:** mesma lógica. Gate = (a) consistência interna exata do cache: `prefill(n) + decode` ≡ `prefill(n+1)` dentro de 1e-5 nos logits (F32) e top-1 idêntico; (b) greedy de 32 tokens vs MTPLX com primeira divergência **não anterior** à da variante B do MLX (medir com `floor.py` adaptado para greedy), ou divergência só em posição com margem ref < 2 ULP bf16.
4. **Direção do produto:** o engine não precisa imitar os erros do Metal. O modo `F32` (mais preciso) pode ser o padrão de produção se não custar desempenho relevante (decidir na S8 com números). "Melhor que o MLX" é aceitável e desejável.

## Emenda E1.1 — escopo de arquivos da S5a (coordenador, ratificação explícita)
A rodada S5a foi delegada a um subagente Claude com autorização do coordenador para alinhar o `Bf16Emu` à receita MLX 0.32.2 em todos os blocos. Ficam **ratificados** como editáveis pela S5a (rodada de 12-11):
- `engine/crates/model/src/{model40.rs,decoder.rs,qsa.rs,moe_block.rs,gdn.rs,hc.rs,ple.rs,top_head.rs,precision.rs,mlx_emu.rs (novo)}` e a linha `pub mod mlx_emu;` em `engine/crates/model/src/lib.rs`;
- `engine/crates/model/tests/{parity_s5a_full.rs,bf16emu_*.rs (novos)}`; remoção de `tests/s5a_stages_diag.rs` (diagnóstico temporário);
- `engine/crates/model/tests/parity_s3d_layer0.rs` apenas para aposentar a premissa obsoleta "camada 1/PLE deve ser rejeitada" (invalidada pela S4c);
- `docs/tasks/TASK-002-artifacts/s5a_bf16emu_probes/` (probes MLX + README).
Condição: gates S3a/S3b/S3c/S4a/S4b/S4c/S5a verdes e `ratchet.py check` OK.

## Emenda E1.2 — base do KL do P3
O piso `0.212894` é a média de KL **sobre as posições elegíveis** (excluídos quase-empates < 2 ULP bf16) da variante B; a média sobre todas as 156 posições da variante B é `0.205212`. O gate compara **média elegível ≤ 0.212894** e top-1 elegível ≥ 0.8926; a média sobre todas as posições é registrada como informativa (com o piso correspondente 0.205212).
