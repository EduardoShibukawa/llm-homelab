# 2026-12-21 — bench_real_batch.py parser fix (TTFT/usage nulls)

## Hipótese
O baseline `2026-12-21-m2b-baseline-real-batch.json` mostrou `ttft_s: null`,
`chunks: 0`, `prompt_tokens: null` em todos os requests, mas `finish_reason: "length"`
parseado corretamente. Ou seja: o stream SSE chegava e terminava, mas o parser não
contava nenhum token.

## Causa raiz (file:line)
1. `engine/crates/server/src/lib.rs:1150-1160` — o servidor emite chunks
   `delta.reasoning_content` (thinking) ANTES de `delta.content`. O parser em
   `scripts/bench_real_batch.py:_stream_chat` só contava `delta.content`. Com
   `max_tokens=64` num modelo de raciocínio, todos os 64 tokens iam para
   `reasoning_content` → `chunks: 0`, `ttft_s: null`.
2. `engine/crates/server/src/lib.rs:936-939,1183` — o chunk de usage só é emitido
   quando o request manda `stream_options: {"include_usage": true}`. O parser não
   mandava → `prompt_tokens/completion_tokens: null`.
3. Chunks de erro (`{"error": {...}}`) eram silenciosamente ignorados pelo parser.

## Mudança
`scripts/bench_real_batch.py`:
- payload ganha `"stream_options": {"include_usage": true}`;
- parser conta `reasoning_content` E `content` como tokens gerados;
  `ttft_s` = primeiro token de qualquer tipo (prefill + primeiro decode),
  `ttft_content_s` = primeiro token de conteúdo visível;
- chunks de erro viram `error` no resultado;
- fallback `completion_tokens_est` = contagem de chunks (o servidor emite 1 token
  por chunk — verificado no wire) quando o usage chunk não chega;
- guard de swap/pressão em `_ensure_clean_queue`: recusa se
  `memory_pressure_level == 4` (critical) ou `swap_used/swap_total > 90%`
  (configurável via `--max-swap-pct`).

## Verificação (smoke, servidor compartilhado em carga)
Request único, prompt 33 tok, max_tokens 32:
`ttft_s=13.05, ttft_content_s=13.23, chunks=20 (17 reasoning + 3 content),
prompt_tokens=33, completion_tokens=22 (= est. por chunks), decode_tok_s=119`.
TTFT alto (13s) é esperada sob contenção de outros agentes no `:8011` — o baseline
controlado precisa de fila drenada.

## Decisão
Manter. Fix de tooling (não de engine): os números do baseline anterior com nulls
continuam válidos apenas para `total_s`/`wall_s`; TTFT/decode/usage precisam ser
re-medicados com o parser corrigido.
