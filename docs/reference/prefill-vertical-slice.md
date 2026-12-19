# Prefill — vertical slice (extensível)

## Objetivo
Permitir trocar estratégia de prefill (chunking, kernel lane, pipeline) sem quebrar decode/spec/MTP.

## Slice
- Entrada: ids/prompt, estado do engine.
- Saída: logits + estado KV/GDN/PLE pronto para decode.
- Dono: `engine/crates/gpu/src/prefill.rs` + orquestração em `metal_engine.rs`.

## Estratégias (Strategy pattern)
- `PrefillChunkStrategy`: Fixed / Adaptive (escolhe chunk por remaining+cap).
- `GdnScanStrategy`: Off/L4/L8/L16 (já existe enum).
- Futuro: `PrefillKernelLane` (moe bf16 on/off, pipe on/off), `PrefixCacheStrategy` (none/1-slot).

## Regra
- Estratégia selecionada por config/env no startup (sem ler env no hot path).
- Cada mudança atrás de toggle + benchmark antes/depois + G-ident/G-pack.

## Aplicado
- `GdnScanStrategy` (Off/L4/L8/L16) — usado em `prefill.rs` `refresh_flags()`.
- `PrefillChunkStrategy` (Fixed) — usado em `metal_engine.rs` `next_chunk_rows()`.
- `PrefillPipeStrategy` (On/Off) — usado em `metal_engine.rs` decisão de pipeline.
Todos selecionados por config/env (OnceLock), sem leitura direta no hot path de computação.

## Extension points (próximos)
- `PrefillKernelLane` (moe bf16, dense lane) como Strategy.
- `PrefixCacheStrategy` (none/1-slot) no server/engine boundary.
- `ModelProfile` já existe no server (ARQ9a) para múltiplos modelos.
