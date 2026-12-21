---
id: SPEC-CHORO-REASONER-GRAMMAR
title: "Constrained Decoding Ciente de <think> (reasoner_grammar_backend)"
type: spec
status: draft
layer: "5. Technical Specifications (Specs)"
updated: 2026-12-21
---

# Spec — `reasoner_grammar_backend` + FSM Comprimida (`choro`)

Inspirado no `sgl-project/sglang` (`reasoner_grammar_backend` + `XGrammar`/`LLGuidance`).

## Problema
Hoje `response_format` (`b56b2a7`) injeta instrução no system prompt e extrai JSON no pós-processamento (`server/src/lib.rs`). Isso resolve o caso comum, mas:
- não impede geração de tokens inválidos no meio do JSON;
- não protege contra `reasoning_tokens` consumindo 100% de `max_tokens` (como visto no `greenfield_visual.py` com `T=0.0`).

## Escopo (2 fatias pequenas)
1. **G1 — Reserva de output para thinking (`server/src/thinking.rs`):**
   - Quando `enable_thinking` está ativo e `thinking_budget` não é informado, reservar um teto explícito de tokens para o conteúdo visível (ex.: fechar `</think>` antes de esgotar `max_tokens`).
   - Teste unitário garantindo que nenhum request `response_format: json_*` retorna `content == ""` por estouro de thinking.
2. **G2 — Máscara FSM comprimida pós-`</think>` (`server/src/grammar.rs`):**
   - Integrar `llguidance` (crate Rust puro, zero Python) atrás de flag/feature opcional.
   - Enquanto o parser estiver dentro de `<think>...</think>`, **não** mascarar logits; assim que `</think>` fechar (ou quando `enable_thinking: false`), aplicar a máscara binária sobre o vocab de saída para garantir 100% de aderência ao `json_schema`.
   - Benchmark obrigatório: overhead por token `< 1 ms` em `spec_prof:` e `agentsview recall extract doctor` + `bench_coding_agent.py --mode quality` (`5/5 PASS`).

## Critérios de aceite
- Zero regressão em requests sem `response_format` (zero overhead no caminho default).
- `cargo check --release --workspace --tests` → **0 warnings, 0 errors**.
- `json_schema` 100% válido em `T=0.0` e `T=0.6` sem retry/pós-regex.
