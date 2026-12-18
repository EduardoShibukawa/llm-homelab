# ARQ9a — Serve genérico por profile (compat MTPLX)

Leia `ARQ-COMMON.md`. Recurso: **janela exclusiva** (sem GPU necessária além de smoke opcional). Depende de ARQ3 (código) integrado.

## Objetivo
Desengessar o `serve` para carregar por profile de modelo, mantendo o caminho MTPLX atual bit/behavior compatível.

## Contrato
1. **Profile**: arquivo opcional `model_profile.json` na raiz do pack/dir do modelo.
   Campos mínimos (schema_version=1): `model_id` (string), `mtp_depth_default` (int, opcional), `tokenizer_manifest` (path relativo, opcional), `pack_format` ("mtplx-pack"|"hf-import"), `backend_defaults` (opcional).
   Ausente => inferir profile MTPLX atual (model_id=`qwen4-mtplx`, mtp_depth_default do env/default atual, tokenizer_manifest atual) — **compat total**.
2. **CLI/env**: `--model <dir>` (novo) ou posicional legado; envs `LLMH_MODEL` (novo) > `QWEN4_PACK`/`LLMH_PACK` (legado, compat). `--bind`/`LLMH_BIND` mantidos.
3. **Sem mudança numérica** no caminho MTPLX existente.

## Não-objetivos
- Importador HF (vai para ARQ9b).
- Suporte a arquitetura != Qwen4-35B-A3B.
- Mudanças em `gpu/`.

## Posse
`engine/crates/server/src/**`, `docs/tasks/_worker_specs/ARQ9a-serve-model-profile.md`, relatório.

## Gates
- `make test` (workspace) PASS.
- Teste unitário novo: resolução de config (LLMH_MODEL > QWEN4_PACK > default; profile ausente => defaults MTPLX; profile presente => campos aplicados).
- Smoke (manual/registrado): `serve` sobe com pack MTPLX atual e `GET /v1/models` retorna `qwen4-mtplx`; geração curta responde. (Sem GPU obrigatória no gate automático; se GPU, registrar `pmset -g batt`).
- Sem diff de comportamento nos envs legados.

## Entrega
Relatório `docs/tasks/_worker_reports/ARQ9a.md`. Não commitar.
