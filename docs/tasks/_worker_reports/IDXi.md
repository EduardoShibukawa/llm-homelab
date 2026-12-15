# IDXi — Fase 1: overhead de host no decode do servidor

> Atualizado na rodada 2 após a integração IDXg (`2b96962`). A **Fase 2**
> (implementação, A/B, gates e medição final) está na seção "Fase 2" abaixo.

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

## Rodada 2 — decomposição após IDXg integrada

O relatório IDXg registra o mesmo decode 8K com MTP depth 2 ativo e verify
esparso. In-process atingiu 101,4 tok/s; pelo servidor, as duas rodadas mais
recentes ficaram em 55,70 e 59,02 tok/s, portanto 16,95–17,95 ms/token e uma
lacuna de aproximadamente 7,1–8,0 ms/token em relação ao in-process (9,86
ms/token). As medições do servidor não são uma tomada pareada à medição
in-process, então a diferença é indicativa.

| 8K, depth 2 | Parede | GPU | Host/resíduo | Base e interpretação |
|---|---:|---:|---:|---|
| Verify no servidor | 28–34 ms/step | 18–19 ms/step | 10–12 ms/step | Faixas IDXg, antes do efeito completo da QoS |
| Verify no in-process | — | — | ~1,5 ms/step | Dado IDXg; mesmo verify custa muito menos no host |
| Verify servidor após QoS interativa | — | — | 3–12 ms/step | Dado IDXg; ainda variável |
| Decode servidor 8K, rodada 2 | 16,95 ms/token (59,02 tok/s) | — | — | MTP ativo; aceite entre 0,39 e 0,65 na amostra IDXg |
| Decode in-process 8K | 9,86 ms/token (101,4 tok/s) | — | — | MTP ativo; aceite 0,77 na amostra IDXg |

A hipótese de que o `NGramSidecar::gather` sofre page faults frios no mmap de
`ngram-table.safetensors` e de que a thread de motor recebe escalonamento
inferior continua sem prova isolada. A mudança de QoS em
`engine_thread.rs` confirma que prioridade da thread explica parte da
variância (o resíduo caiu de 10–12 para 3–12 ms), mas não demonstra que os
faults do sidecar sejam a causa remanescente. A aceitação mais baixa no servidor
(0,39–0,65 contra 0,77 in-process) também reduz tokens emitidos por verify e
amplifica o custo por token; os timers existentes não separam o lado do draft,
as leituras do mmap e a preparação/cópia do verify.

### Rascunho paralelo deixado pela rodada 2 (substituído na fase 2)

A rodada 2 (Codex) deixou, sem medir, um gather do PLE paralelizado com
`thread::scope`. A fase 2 abaixo mediu esse rascunho em A/B e o reverteu, porque
o prefetch com `madvise` é muito mais barato.

## Fase 2 — implementação e medição (Claude, base `2b96962`)

### Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/model/src/ple.rs` | `NGramSidecar::prefetch`: `madvise(MADV_WILLNEED)` nas páginas de peso, scale e bias de todas as linhas **antes** do gather. `PleWeights::prefetch(ids, history)`. Chave de A/B `LLMH_PLE_PREFETCH=0`. Os bytes lidos são os mesmos. |
| `engine/crates/model/src/sampler.rs` | Caminho greedy (`temperature <= 0`) sem materializar as linhas f64 do vocabulário (248K). Penalidades aplicadas de forma esparsa, com a mesma aritmética. Resultado e erros idênticos; 2 testes novos de equivalência (`idxi_greedy_tests`, 400 casos com penalidades e empates). |
| `engine/crates/gpu/src/verify.rs` | `execute_encode_first`: codifica o plano do verify, depois pede os insumos (tokens e PLE) a um callback, grava e faz o commit. `execute_with_logits_copy` passa a delegar para ele. O command buffer é o mesmo. |
| `engine/crates/gpu/src/metal_engine.rs` | `verify_rows_impl` (tokens preguiçosos), `verify_tokens_greedy_with`, `prefetch_ple`, `current_ple_history`. Módulo `host_prof` (timers por estágio, `LLMH_HOST_PROF=1`). Rascunho paralelo revertido. |
| `engine/crates/gpu/src/spec.rs` | Draft greedy dividido em `history_and_draft_greedy_commit` e `finish_draft_greedy`. No caminho greedy sem logits, o `spec_step` comita o draft, emite o prefetch PLE de `last`, codifica o verify enquanto o draft roda e só então espera o draft. Chave de A/B `LLMH_SPEC_OVERLAP=0`. |
| `engine/crates/gpu/src/blk_ple.rs` | `prefetch_with_history`. `embedding_with_history_parallel` (rascunho) removido. |
| `engine/crates/gpu/src/plan.rs` | Rascunho `thread::scope` revertido. Com uma única camada PLE (`ple_layer_ids=[2]`), ele nem chegava a paralelizar: `chunk_size == 1`. Volta a ser idêntico a `2b96962`. |
| `engine/crates/server/src/engine_thread.rs` | Timers `srv_sample`/`srv_emit` e um resumo por request quando `LLMH_HOST_PROF=1`. |

Nenhum kernel, fusão ou plano de dispatch mudou.

### Método de medição

- **`LLMH_HOST_PROF=1`**: contadores atômicos em ns por estágio. AR: `ar_ple_prep`, `ar_encode`, `ar_commit_wait`, `ar_gpu` (timestamps do CB), `ar_logits_copy`. Verify: `vf_ple_gather`, `vf_inputs`, `vf_encode`, `vf_commit_wait`, `vf_gpu`, `vf_readback`, `vf_post`. Servidor: `srv_sample`, `srv_emit`. O servidor imprime uma linha por request. Desligado, custa uma leitura de flag.
- Os timers MTP de `LLMH_SPEC_LOG=1` (`spec_step`) já existiam.
- **Estado do page cache do sidecar**: `mincore` sobre o mmap de `ngram-table.safetensors` (script em `/tmp/idxi2/cache.py`).
- **Microbench de faults** (`/tmp/idxi2/faultbench.py`): 48 offsets aleatórios não residentes, tocados em série ou após `MADV_WILLNEED` / `F_RDADVISE`.

### Causa raiz: page faults frios no sidecar PLE

O sidecar n-gram tem 12,8 GB e só cabe em parte no page cache ao lado dos pesos do modelo. Em 48 GB de RAM, com cerca de 25 a 30 GB wired, a fração residente medida foi de 15% e depois de 1,6%. Cada token lê 16 linhas aleatórias, cada uma em três tensores (peso, scale, bias), ou seja, até 48 páginas frias por token e 144 por verify de 3 linhas. Tocadas em série, cada uma é uma leitura de SSD:

| Microbench (48 páginas frias) | Tempo |
|---|---:|
| Toque serial | 8,4–9,8 ms (~0,19 ms/página) |
| `MADV_WILLNEED` em todas e depois toque | **0,50–0,57 ms** |
| `fcntl(F_RDADVISE)` e depois toque | 14–41 ms (pior) |

Isso explica a diferença entre o in-process e o servidor apontada pela IDXg. O replay in-process roda prompts repetidos, com páginas já quentes. O servidor, com nonce e texto novo, cai em páginas frias. O custo varia com o estado do cache: 3 a 12 ms por passo.

### A/B dos subestágios (1K depth 2, mesmo binário, alternado; MTPLX no ar, conforme o coordenador)

| Variante | `vf_ple_gather` por verify | decode 1K d2 (mediana N=3) |
|---|---:|---:|
| sem prefetch (`LLMH_PLE_PREFETCH=0`) | 6–17 ms | 58,6 tok/s |
| rascunho `thread::scope` por token (`LLMH_PLE_PAR=1`, já removido) | 3,1–4,4 ms | 73,5 tok/s |
| prefetch `madvise` | **0,36–0,55 ms** | **78,8 tok/s** |

8K depth 2, mesmo binário: sem prefetch, 66,2 tok/s (`vf_ple_gather` 6,5–10,5 ms/passo, passo de 33 ms). Com prefetch, **86,4 tok/s** (0,53–0,58 ms, passo de 24,5–27 ms).

Overlap do draft com o encode do verify (`LLMH_SPEC_OVERLAP`), 1K d2, 2 pares alternados, 6 requests por braço:

| Braço | passo total (média) | verify GPU (média) | host = total − verify GPU |
|---|---:|---:|---:|
| off | 25,92 ms | 21,66 ms | 4,26 ms |
| on | 24,74 ms | 21,05 ms | **3,69 ms** (−0,57 ms/passo) |

As medianas por braço (77,8/76,3 off contra 78,8/94,2 on) são dominadas pela variação de tokens/passo (1,85–2,25) entre prompts com nonces diferentes. Por isso a comparação usa ms/passo.

O sampler greedy no AR caiu de 1,00–1,82 ms/token (`srv_sample`) para 0,35 ms/token, medido diretamente.

### Decomposição por token (servidor, 1K)

AR depth 0, por token, `LLMH_HOST_PROF`:

| Estágio | antes (`2b96962` + timers) | depois |
|---|---:|---:|
| PLE prep (gather sidecar) | 0,54–2,80 ms | 0,10–0,33 ms |
| encode do plano | 0,33–0,56 ms | 0,33 ms |
| commit+wait − GPU (latência de submissão/wake) | ~0,4–0,7 ms | ~0,4 ms |
| GPU (timestamps CB) | 13,5–15,2 ms | 14,7–15,2 ms |
| cópia de logits | 0,04 ms | 0,04 ms |
| sampler | 1,00–1,82 ms | 0,35 ms |
| emit (detok + SSE) | 0,005 ms | 0,005 ms |

MTP depth 2, por passo (2,0 tokens/passo):

| Estágio | antes | depois |
|---|---:|---:|
| draft (wall; GPU ≈ 1,9) | 2,1–2,3 ms | 2,2 ms (o encode do verify fica escondido aqui) |
| PLE gather do verify | 6–17 ms (1K) / 6,5–10,5 ms (8K) | 0,2–0,55 ms |
| encode do verify (~0,4 ms) | serial | sobreposto ao draft |
| verify commit+wait − GPU | ~0,8–1,3 ms | ~0,6–0,9 ms |
| verify GPU | 18–21 ms | 18–21 ms (inalterado) |
| commit/rollback (restore GDN na GPU) | 0,4–0,5 ms | 0,4–0,5 ms |
| aceite, histórico, readback, SSE | < 0,05 ms | < 0,05 ms |

### Por que 100/95 tok/s exigem baratear o verify na GPU

Depois das mudanças, o host puro por passo MTP (fora draft GPU, verify GPU e restore GPU) fica em cerca de 1,2 a 1,8 ms. O resto é GPU. Na tomada mais quieta (verify GPU de 18,3 ms):

- GPU por passo ≈ 1,9 (draft) + 18,3 (verify) + 0,4 (restore) = **20,6 ms**.
- Com o aceite do servidor nestes prompts (1,8–2,1 tokens/passo; média ≈ 2,0), host zero já daria 20,6 / 2,0 = 10,3 ms/token, ou seja, **≈ 97 tok/s de teto**. Com o host atual (~22 ms/passo), dá ≈ 89–91 tok/s.
- Para 100 tok/s com 2,0 tokens/passo, o passo inteiro tem de caber em 20 ms. Com o host atual (~1,5 ms) e draft e restore inalterados, o verify de 3 linhas precisaria ficar em **≤ 16,2 ms** de GPU, contra 18,3–21 hoje e cerca de 14 ms para 1 linha.
- Alternativa: subir o aceite para ≥ 2,2 tokens/passo (o V15 in-process tem 2,23; o 8K in-process da IDXg tem 2,54).
- Em 8K vale o mesmo raciocínio. Em `idxg_long_mtp` in-process, que repete o prompt do bench, o depth 2 deu 111,3 tok/s com 2,54 tokens/passo. A diferença para o servidor agora é dominada pelo aceite menor do texto com nonce, não pelo host.

Conclusão: o host deixou de ser o gargalo. Fechar 100 (1K) e 95 (8K) exige baratear o verify de 3 linhas na GPU (o alvo é ≤ 16 ms) ou melhorar o aceite do draft. Ambas as coisas estão fora desta fatia, que não mexe em kernels.

### Identidade greedy antes/depois

O servidor do `2b96962` (`git archive`, `CARGO_TARGET_DIR` separado) foi comparado com o desta fase. Mesmo prompt sem nonce, `temperature=0`, 128 tokens, dois prompts (`decode_1k.txt` e um curto em PT):

| depth | p1k | curto |
|---|---|---|
| 0 | **idêntico** | **idêntico** |
| 2 | **idêntico** | **idêntico** |

A divergência depth 0 × depth 2 em 1K é a mesma nos dois binários (pré-existente, já registrada na IDXg).

### Gates

- `cargo test --workspace` (sob lockf, GPU livre): **0 falhas**. Sem lock e com servidor no ar, o teste de custo `k_index::tests::bench_indexer_and_sparse_at_8192_blocks` falha por contenção de GPU; esse teste não é desta fatia.
- `idxb_sparse`: PASS, rel_l2 `3.633e-3`, pooling `3.987e-6`.
- `idxc_plan` (ignored): PASS, 2 testes.
- `v9_e2e`: PASS (21,5 s). Ele regrava `compare_V9.json`, como já acontecia antes.
- `idxg_long_mtp` (ignored): 4/4 PASS. O E1(b) em 8K passa: primeira divergência no token 89, margem AR 0,25 = 2 ULP (inclusivo). A multi-linha do indexer continua bit-exata. Depth 2 in-process: 111,31 tok/s, aceite 0,77.
- `v9_bench` (regrava `bench_V9.json` e `ratchet_pending/V9.json`): RSS mediana **0,279 GB** (≤ 0,284 ✓). Startup mediana **0,0811 s**, com runs de 0,055, 0,082 e 0,081, no limite de ≤ 0,081. Nada do caminho de startup foi tocado: `MetalEngine::open` não mudou e as flags são lidas sob demanda. É ruído, mas fica registrado.
- `ratchet.py check`: só as duas falhas pré-existentes (`V9.metal.peak_rss_gb`, `V9.metal.startup_s`). Nenhuma outra REGRESSION. `ratchet.json` não foi editado.

### Medição final pelo protocolo comum (máquina quieta)

**Condições.** A máquina estava **quieta**: o coordenador descarregou o LaunchAgent `local.mtplx.qwen4` (o servidor MTPLX na porta 8010) e não havia outro processo de GPU meu. Máquina em **AC** (`pmset`: `AC Power` em todas as tomadas). Cada tomada usou um servidor release próprio na porta 8113, com `LLMH_QSA_INDEXER=1`, `LLMH_KV_CAP=32768`, pack alinhado e o lock da GPU. Cliente `run_decode.py --runs 3 --warmup 1`, 64 tokens, com nonce. Houve **60 s de pausa** entre tomadas e contextos, e base e novo foram alternados. Antes de tudo rodou uma tomada 8K descartada para aquecer. Os binários são `base` = `2b96962` (`git archive`, target próprio) e `novo` = esta fase. Na coluna "residente" está o sidecar no page cache (`mincore`) no início de cada tomada. Com 12,8 GB de linhas aleatórias, o aquecimento quase não sobe esse número: o cache ficou frio (4–13%) para os dois braços, que é o caso realista do servidor.

| Contexto / depth | residente | base: 3 runs → **mediana** | novo: 3 runs → **mediana** | ganho |
|---|---:|---|---|---:|
| 1K depth 2 | 3,8% / 7,1% | 51,8 · 53,0 · 63,0 → **53,0** | 85,6 · 83,8 · 84,0 → **84,0** | +58% |
| 1K depth 0 | 8,2% / 10,2% | 49,5 · 52,3 · 55,3 → **52,3** | 69,0 · 68,4 · 67,6 → **68,4** | +31% |
| 8K depth 2 | 10,4% / 12,6% | 78,8 · 61,2 · 36,9 → **61,2** | 79,0 · 78,2 · 94,3 → **79,0** | +29% |
| 32K depth 2 | — / 13,3% | não medido | 84,9 · 71,7 · 74,3 → **74,3** | — |

Os 3 runs de cada tomada terminaram com `finish_reason=length` (`all_ok=true`). Timers MTP do novo em 1K: passo de 23,5–24,6 ms, com verify GPU de 19,4–20,2 ms e 1,9–2,0 tokens/passo. No base, o passo foi de 38–43 ms com a mesma verify GPU: a diferença é toda host (PLE frio). Em 8K, novo: 24,4–30 ms/passo (verify GPU 20,9–25,8). Base: 27,6–33,3 ms.

Faixa das tomadas anteriores, com o MTPLX ainda no ar e o page cache mais quente por runs repetidos: 1K d2 de 78,9 (base) para 88,8 (novo); 1K d0 de 56,9 para 67,9. O ganho depende de quanto do sidecar está frio. O novo fica estável (84–89 em 1K d2); o base varia de 53 a 79.

**Alvos.** 1K ≥ 100 e 8K ≥ 95 em depth 2 **não foram atingidos** (84,0 e 79,0). Como mostrado acima, o restante é GPU (verify de 3 linhas em 18–21 ms) mais o aceite do texto do servidor. Mesmo com host zero, o teto fica perto de 97 tok/s em 1K.

### Desvios e o que falta

- Esta fase não toca kernels. O próximo passo para 100/95 é baratear o verify de 3 linhas na GPU (alvo ≤ 16 ms, hoje 18–21) ou aumentar o aceite do draft.
- O host que sobra (~1,2–1,8 ms/passo) é latência de submissão e wake do `waitUntilCompleted` (~0,6–0,9 ms/verify, ~0,4 ms/token AR), mais PLE, sampler e cópias, já pequenos. Uma opção futura é encadear draft→verify por `MTLSharedEvent`, para esconder a submissão do verify. Não implementei: o ganho é ≤ 0,5 ms/passo e a complexidade é alta.
- Em AR, o sampler ainda converte 248K logits por token (0,35 ms). Ler o argmax de GPU já existente exigiria mudar a interface `LmEngine::decode`, o que fica fora do escopo.
- O startup do V9 (0,0811 s, N=3) está no limite de 0,081. O código de startup não mudou: é ruído de medição, com runs entre 0,055 e 0,082.
- As chaves de A/B `LLMH_PLE_PREFETCH=0` e `LLMH_SPEC_OVERLAP=0` ficaram como kill switches, com padrão ligado. `LLMH_HOST_PROF=1` fica como ferramenta de diagnóstico.
- Logs e JSONs brutos estão em `/tmp/idxi2/` (A/B: `d2_*`, `k8_*`, `o*_*`; final: `F_*`; identidade: `ident_*`; gates: `gates.log`).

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
