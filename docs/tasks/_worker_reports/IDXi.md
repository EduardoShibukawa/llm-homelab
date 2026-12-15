# IDXi — Fase 1: overhead de host no decode do servidor

## Escopo e protocolo

Fase de investigação apenas. Nenhum arquivo de `engine/` foi editado; criei
somente este relatório e clientes/perfis em `/tmp/idxi-*`. A máquina estava em
AC (`pmset -g batt`: `AC Power`, bateria 100%). Recompilei o binário release
contra a árvore compartilhada atual com `cd engine && cargo build --release -p
server --bin serve` (exit 0, 7,54 s); a compilação incluiu as alterações IDXg
presentes no workspace. Os servidores foram iniciados um por vez em
`127.0.0.1:8113`, com `LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`,
`LLMH_KV_CAP=8192`, pack alinhado e `LLMH_MTP_DEPTH=0` ou `2`, sob
`lockf -k /tmp/llmh-pack.lock`; ambos foram encerrados com Ctrl-C e a porta
8113 ficou livre.

Medi decode com `bench/decode_bench/run_decode.py --port 8113 --ctx 1k --runs 3
--warmup 1`; cada chamada gerou 64 tokens, com nonce e SSE. A métrica é
`(completion_tokens-1)/(t_last_chunk-t_first_chunk)`, portanto exclui TTFT e
inclui o caminho de entrega SSE entre o primeiro e último chunk. Os logs brutos
estão em `/tmp/idxi-d0-official.json`, `/tmp/idxi-d2-official.json` e
`/tmp/idxi-d2-extra.json`. O profiling usou `sample` em uma chamada separada e
não entra nas medianas.

## Decomposição observada

| Modo | Origem | Amostras / estatística | Tempo por token | Throughput |
|---|---|---:|---:|---:|
| AR depth 0 | Replay in-process IDXh, config de produção 736 | 5 pares; mediana wall / GPU | 14,76 / 13,99 ms | 67,75 tok/s wall equivalente |
| AR depth 0 | Servidor atual, cap 8192 | N=3: 54,95 / 55,12 / 55,36 tok/s | **18,14 ms** | **55,12 tok/s** |
| AR depth 0 | diferença servidor − replay | derivada das medianas acima | **+3,38 ms** | — |
| MTP depth 2 | Replay in-process V15 (artefato de 14/12) | mediana 3 processos | 10,11 ms | 98,90 tok/s |
| MTP depth 2 | Servidor atual, cap 8192 | N=3: 70,81 / 89,76 / 74,64 tok/s | **13,40 ms** | **74,64 tok/s** |
| MTP depth 2 | diferença servidor − V15 in-process | referência histórica, não pareada | **+3,29 ms** | — |

O valor de partida de IDXf (45,5 tok/s, 21,98 ms/token) não se repetiu neste
build/configuração de produção: medi 55,12 tok/s (18,14 ms). O A/B in-process
atual é da config 736; o 45,5 tok/s de IDXf é histórico e não é uma comparação
pareada de código/config. Assim, a diferença de ~7 ms não é reproduzida como
tal; nesta árvore a lacuna AR observada é 3,38 ms/token. A comparação de MTP2
com o artefato V15 também não é perfeitamente pareada: V15 é de 14/12, usa
prompt sem nonce e tem 2,233 tokens/step, contra 2,032–2,333 nos requests SSE
atuais.

### MTP depth 2: tempos internos por etapa

Com `LLMH_SPEC_LOG=1`, `spec.rs` registra timers de `spec_step` e GPU de verify.
Usei os três logs correspondentes às três medidas oficiais, alinhados pela
linha emitida no `prefill` seguinte. A amostra mediana representativa é
`ctx=1098`, 31 passos, 2,032 tokens/step, `engine_tok_s=74,65`:

| Etapa | ms/step | ms/token emitido | Evidência / limite |
|---|---:|---:|---|
| `spec_step` total | 27,22 | 13,40 | concorda com o intervalo SSE |
| Draft (história + 2 drafts) | 2,15 | 1,06 | timer wall; `draft_gpu_s` não sai no log |
| Verify total | 24,68 | 12,15 | inclui encode, commit/wait, readback e avanço de estado |
| Verify GPU | 19,08 | 9,39 | `VerifyResult.gpu_seconds` |
| Verify host/residual | 5,60 | 2,76 | diferença verify wall − verify GPU; precisa decomposição adicional |
| Aceitação host | 0,001 | <0,001 | muito pequena |
| Commit/rollback | 0,395 | 0,194 | timer wall |
| Atualização de histórico MTP | 0,002 | 0,001 | timer wall |

Nas três execuções oficiais, verify GPU ficou em 18,09–19,08 ms/step e verify
wall em 23,03–25,19 ms/step. Draft ficou em 2,07–2,17 ms/step e commit/rollback
em 0,38–0,49 ms/step. Portanto draft + aceitação + commit juntos custam cerca
de 1,25 ms por token emitido; o verify domina. `draft_gpu_s` não é impresso pelo
`LLMH_SPEC_LOG` atual. O artefato V15 antigo mede draft GPU ~1,91 ms/step e
verify GPU ~19,17 ms/step, mas não substitui uma medida in-process atual.

## Hotspots de host e espera de GPU

Perfil AR separado: `sample 23409 12 -file /tmp/idxi-d0-decode.sample.txt`,
durante uma requisição longa. A chamada de perfil terminou em 572 tokens por
stop token, não 2048; seus 54,51 tok/s são descartados como benchmark. No stack
`qwen4-engine`, enquanto `run_job` executava, apareceram:

- 1.391 de 1.787 amostras sob `MetalEngine::forward_token →
  Recorder::commit_and_wait → MTLCommandBuffer.waitUntilCompleted`: espera
  síncrona da GPU por token é o hotspot principal observado.
- 361 amostras em `DecodePlan::prepare_inputs → PlePlanSlot::prepare →
  PleWeights::embedding → NGramSidecar::gather`: custo host recorrente de
  preparar entrada PLE/sidecar.
- 88 amostras dentro de `Sampler::sample → shaped_distribution`: trabalho host
  de sampler, menor que a espera da GPU e preparação PLE.

Os counts de `sample` identificam stacks, não são durações exclusivas nem
quantificam diretamente a latência de parede. A execução não expôs counters
Metal System Trace; o timer de verify fornece a decomposição quantitativa mais
forte para MTP2. Um primeiro perfil AR durante prefill também mostrou
`MetalEngine::prefill_impl → waitUntilCompleted`, mas não foi usado para inferir
decode. O perfil MTP2 de 512 tokens (arquivo `/tmp/idxi-d2-decode.sample.txt`)
capturou o engine já ocioso e sua taxa de 63,71 tok/s foi descartada.

Não encontrei env var de profiling geral além de `LLMH_SPEC_LOG=1` (timers MTP)
e `LLMH_V12_PROFILE_LAYERS` (profiling que adiciona commits por camada, não
representativo de decode normal). Depth 0 usa `MetalEngine` diretamente e não
emite `SpecStats`.

## Mudanças propostas para a fase 2

Ordem por ganho potencial; as estimativas são limites/inferências a validar,
não medições de ganho implementado.

1. **Decompor verify host/readback e remover cópias não necessárias.** Medir
   separadamente preparação/encode, `commit_and_wait`, cópias de
   `argmax_tokens`/`argmax_vals`/`pre_mixer_hidden` e avanço/commit de estado; no
   caminho greedy manter só os resultados necessários, sem readback de logits.
   O residual atual é 2,76 ms por token emitido; comparado ao residual do V15
   histórico (~0,34 ms/token), até ~2,4 ms/token pode ser recuperável, sujeito
   a uma comparação pareada. Touchpoints: `engine/crates/gpu/src/verify.rs`,
   `engine/crates/gpu/src/metal_engine.rs`, `engine/crates/gpu/src/spec.rs`.
   **Aguarda liberação da IDXg** para esses arquivos.
2. **Instrumentar e reduzir custo de entrada PLE/sidecar por token.** Medir
   `NGramSidecar::gather` em wall e evitar materializações/cópias repetidas se
   os dados puderem ser preparados ou reutilizados em buffers persistentes. O
   sample mostra o hotspot, mas não dá timing; estimativa inicial conservadora
   de 0,3–0,7 ms/token. Touchpoints: `engine/crates/gpu/src/plan.rs`,
   `engine/crates/gpu/src/metal_engine.rs`, `engine/crates/model/src/ple.rs`.
3. **Medir codec/detokenizador/backpressure e diminuir custo por evento SSE.**
   Instrumentar `codec.decode_token`, `IncrementalDetok::push`,
   `blocking_send`, `TokenChannel`/serialização da resposta e flush do body; só
   depois considerar agrupar trabalho host mantendo streaming. O sampler aparece
   como hotspot menor (~88 amostras em shaped_distribution), estimativa
   inicial ≤0,2 ms/token para sampler e até ~0,5 ms/token no caminho de evento,
   ainda sem tempo medido. Touchpoints:
   `engine/crates/server/src/engine_thread.rs`,
   `engine/crates/server/src/lib.rs`, `engine/crates/model/src/sampler.rs`.
4. **Preservar e expor timers internos de MTP.** Acrescentar `draft_gpu_s` e
   subetapas host de verify ao `LLMH_SPEC_LOG`; não muda matemática e deixa
   claro o residual que precisa ser recuperado para 100 tok/s. Ganho direto
   estimado zero; valor é destravar decisões seguras nos itens 1–3. Touchpoint:
   `engine/crates/gpu/src/spec.rs` e, para timers de verify,
   `engine/crates/gpu/src/verify.rs`.

## Comandos e estado

- `pmset -g batt` → `AC Power`, bateria 100%.
- `cargo build --release -p server --bin serve` em `engine/` → PASS, exit 0.
- Servidores Metal depth 0 e depth 2 → startup 0,096 s e 1,443 s nesta tomada;
  ambos encerrados após os testes; 8113 sem listener ao final.
- `run_decode.py --port 8113 --ctx 1k --runs 3 --warmup 1` depth 0 → PASS, N=3,
  mediana 55,12 tok/s, TTFT mediana 13,04 s.
- Mesmo comando depth 2 → PASS, N=3, mediana 74,64 tok/s, TTFT mediana 7,95 s.
- `sample` AR em `/tmp/idxi-d0-decode.sample.txt`; timers MTP em
  `/tmp/idxi-d2-server.log`; nenhum decode medido durante profiling usado como
  amostra oficial.
- `git diff --check` → PASS. Nenhum teste/gate de código foi alterado ou
  executado nesta fase de investigação.

Falta para a fase 2: repetir A/B server/replay com o mesmo prompt, nonce,
revisão e número de tokens; temporizar os subestágios verify/SSE; implementar
apenas após IDXg liberar os arquivos compartilhados; então executar gates e
comparar saída greedy depth 0 vs 2.
