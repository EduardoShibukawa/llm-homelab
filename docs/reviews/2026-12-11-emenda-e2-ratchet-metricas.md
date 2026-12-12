---
id: EMENDA-E2
title: "Emenda E2 — ratchet de métricas: nunca piorar, sempre melhorar; o MLX é só o ponto de partida"
date: 2026-12-11
status: aprovada (owner: "não só o MLX, mas esse pode ser o inicial e termos métricas e nunca piorar, sempre melhorar")
---

# Emenda E2 — Ratchet de métricas

## Regra
- Cada métrica rastreada tem um `best` em `docs/benchmarks/ratchet.json`. O `best` é o limite: qualquer resultado pior (além de `eps`) **reprova** o gate, mesmo que o limite absoluto do plano passe.
- Quando uma fatia aprovada por juiz melhora uma métrica, o driver roda `ratchet.py update` e o novo valor vira o limite (histórico registrado).
- Ferramenta: `docs/tasks/_runner/ratchet.py {check|update|show}`. Workers e juízes rodam `check`; só o coordenador/driver roda `update` após PASS.

## Ponto de partida (seed 12-11)
- P3 vs MLX: KL 0.172821 / top-1 0.8993 (piso do MLX com 1 `exp` CR: 0.2129 / 0.8926 — Emenda E1).
- P1 vs MLX: KL 0 (bit-exato). P2: pior camada 1.26e-3.
- Paridade por bloco S1–S4c: máximo `rel_l2` de cada `compare_*.json`.

## Além do MLX (métricas a adicionar)
O MLX tem erros próprios (bf16 no qmm, transcendentais do Metal não CR). Para medir quando ficamos **melhores** que ele:
1. **Oráculo de alta precisão:** forward de referência em f64 (numpy/Rust f64, pesos desquantizados exatos, transcendentais CR) para P1/P2/P3. Métricas: `KL(oráculo‖engine)` e `KL(oráculo‖MLX)`. Meta: engine ≤ MLX, depois ratchet para baixo.
2. **Qualidade de tarefa:** LiveBench/harness (MVP-β) e taxa de tool-call válido — ratchet para cima.
3. **Desempenho (S8 em diante):** decode tok/s, prefill tok/s, startup, RSS de pico — ratchet (tok/s para cima, RSS/startup para baixo), medidos com máquina ociosa e N≥3 repetições (usar mediana).
Cada nova métrica entra em `ratchet.json` com o valor medido como `best` inicial.

## E2.1 — Escopo por máquina (12-12)
- **Correção** (KL, rel_l2, paridade, top-1, tokens iguais): `best` global, independente de hardware.
- **Desempenho** (tok/s, GB/s, µs/dispatch, startup, RSS, latência): `best` **por máquina** (`scope: machine`, `by_machine[<id>]`). O id é o sha1 de modelo + chip + RAM + núcleos P/E + núcleos de GPU + versão major do macOS (`ratchet.py` → `machine_profile()`; perfis em `machines`). Numa máquina nova, a primeira medição vira a linha de base dela, sem regressão falsa.
- Bests de desempenho só sobem com medição **na tomada (AC)**; com bateria, o ratchet não atualiza.
- Alvos V1 (`targets`) referem-se à máquina `05f31e0b530b`. Em outra máquina, re-medir o MTPLX antes de comparar.
- Métricas novas são classificadas automaticamente pelo nome (padrão de desempenho) ou explicitamente por `"scope": "machine"`/`"global"` em `ratchet_pending/*.json`.

## E2.2 — Só o best da máquina bloqueia (owner, 12-12)
- **Toda** métrica (correção e desempenho) bloqueia apenas contra o `best` **da própria máquina** (`by_machine[<id>]`). Motivo: na GPU, até métricas de correção variam com o hardware, porque as transcendentais do Metal mudam entre gerações de chip.
- `best_global_informational`, o melhor entre todas as máquinas, é só referência e **nunca bloqueia**.
- `kind_class` ∈ {`perf`, `correctness`}. Bests de `perf` só sobem na tomada (AC); bests de `correctness` sobem em qualquer energia.
- Numa máquina nova, a primeira medição de cada métrica vira a linha de base dela.
