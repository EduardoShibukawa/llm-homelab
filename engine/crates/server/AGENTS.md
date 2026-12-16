# AGENTS — crate `server`

Servidor HTTP (axum) do engine Qwen4: API de chat, streaming SSE, raciocínio
("thinking"), tool calls e o laço especulativo. Este arquivo é o guia curto
para quem vai mexer neste crate.

## Leia antes de mexer

| Documento | Para quê |
|---|---|
| [`engine/ARCHITECTURE.md`](../../../engine/ARCHITECTURE.md) | visão geral do runtime e da camada de servidor |
| [`docs/ADRs/006-engine-layered-runtime.md`](../../../docs/ADRs/006-engine-layered-runtime.md) | autoridade do desenho (o porquê) |
| [`docs/reference/rust-perf-conventions.md`](../../../docs/reference/rust-perf-conventions.md) | onde o tempo vai; por que o CPU no host rende < 1 % de tok/s |
| [`docs/tasks/_worker_specs/TIDX-COMMON.md`](../../../docs/tasks/_worker_specs/TIDX-COMMON.md) | metas e protocolo de servidor (`LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`) |

## Como testar

```bash
# testes de API com mock (não tocam a GPU; rodam rápido)
cargo test -p server --release --test api_mock
cargo test -p server --release --test thinking_mock
cargo test -p server --release --test toolcalls_mock

# testes que tocam a GPU / o pack real
# (sem --ignored os testes de pack são PULADOS em silêncio)
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" lockf -k /tmp/llmh-pack.lock \
  cargo test -p server --release --test api_real -- --ignored --nocapture --test-threads=1

# suíte do workspace (alvo do ratchet)
cargo test --workspace --release
```

Regras do projeto (`AGENTS.md`):

- GPU sob `lockf -k /tmp/llmh-pack.lock`, **sem outro processo de GPU**.
- Sem push/deploy. `docs/benchmarks/ratchet.json` só muda por decisão do owner.
- Não rode `cargo clean`.

## O que não pode quebrar

1. **O contrato HTTP.** As rotas, os nomes de campo e os
   `finish_reason` são consumidos por clientes e por gates. Em particular,
   `TOOL_CALLS_FINISH_REASON` (`engine/crates/server/src/toolcalls.rs`) é
   parte do contrato.
2. **Os IDs de stop.** `DEFAULT_STOP_TOKEN_IDS = [248_044, 248_046]`
   (`<|endoftext|>` e `<|im_end|>`) e `DEFAULT_MODEL_ID = "qwen4-mtplx"`,
   `DEFAULT_MAX_TOKENS = 256`
   (`engine/crates/server/src/lib.rs:37`–`:40`).
3. **O teto de contexto e a regua de arranque.** `SERVER_CONTEXT_LIMIT = 2048`
   e `KERNEL_CONTEXT_LIMIT = gpu::metal_engine::LONG_CONTEXT`
   (`engine/crates/server/src/engine_thread.rs:18`, `:41`). Um pedido de
   contexto acima de `SERVER_CONTEXT_LIMIT` só é aceito **com o indexer
   ligado** (`LLMH_QSA_INDEXER=1`); sem ele o processo recusa no arranque com
   erro claro, em vez de aceitar e falhar depois dentro do kernel
   (`engine/crates/server/src/engine_thread.rs:43`–`:48`).
4. **A QoS da thread do motor.** `raise_engine_thread_qos()` pede
   `QOS_CLASS_USER_INTERACTIVE`; sem isso o macOS escalona a thread nos
   E-cores e o host work passa de ~1,5 ms para ~12 ms por verify
   (`engine/crates/server/src/engine_thread.rs:22`–`:38`).
5. **A detokenização incremental.** O streaming depende de
   `IncrementalDetok` (`engine/crates/server/src/detok.rs`); mexer no
   particionamento de tokens quebra o streaming de chat e de thinking.
6. **A separação de canais de thinking.** `thinking.rs` distingue o texto de
   raciocínio do texto final; os testes `thinking_mock.rs` fixam esse contrato.
7. **As métricas do ratchet do servidor.** `S6d.server.startup_seconds`,
   `S6d.api.greedy_matched_tokens`, `V10.decode_bench.*` e `V15.spec.*` estão
   em `docs/benchmarks/ratchet.json` e são atualizados por decisão do owner.

## Convenções para código novo

- O crate expõe `ServerConfig` (`engine/crates/server/src/lib.rs:51`–`:55`) e
  um `AppState` privado (`:42`–`:49`); configuração nova entra por `ServerConfig`
  ou por variável de ambiente `LLMH_*`, não por constante global solta.
- A thread do motor é a fronteira: comunicação por canal, nunca acesso
  compartilhado ao engine (`engine/crates/server/src/engine_thread.rs`).
- Todo endpoint novo precisa de um teste em `tests/api_mock.rs` (sem GPU) e,
  se mudar o caminho real, de um caso em `tests/api_real.rs`.
- O `model` é o oráculo CPU e está congelado; o crate `server` não edita
  `model/src`.
