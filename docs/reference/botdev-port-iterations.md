# botdev-port — registo de iterações

Relatório incremental das iterações de otimização/paridade, com medições antes/depois.
Modelo: Qwen4-35B-A3B-MLX-32GB, M3 Max 48 GB, `--metal`, prompt `760,6511,314,9338,369`, 21 tokens gerados.

## Baseline (antes da iteração 1)

- Build: `make` limpo, `--self-test: OK`.
- Paridade: GPU gera `11751 13 561 6511 314 9338 ...` (igual ao golden MLX).
- Decode: 21 tokens em 2,34 s (≈9,0 tok/s incluindo prefill dos 5 tokens; decode puro medido antes ~62 tok/s).

## Iteração 1 — fusão hc_mix + hc_inject em `hc_combine`

- Objetivo: reduzir dispatches por bloco hiper-conexão (3 → 2 por `hc_forward`).
- Mudança: novo kernel MSL `hc_combine` que calcula `x` (média ponderada sigmoid) e `inject` (2·sigmoid) num único dispatch; substitui `enc_hc_mix` + `enc_hc_inject` no caminho GPU. API `MetalOps::enc_hc_combine`.
- Ficheiros: `metal_ops.mm`, `metal_ops.hpp`, `qwen4_engine.cpp`.
- Verificação: build limpo; `--self-test: OK`; GPU gera a mesma sequência `11751 13 561 6511 314 9338`.
- Medição: 21 tokens em 2,37 s (vs 2,34 s baseline) — diferença dentro do ruído; redução de dispatches não se reflectiu em tempo total (gargalo continua nos GEMV).

## Iteração 2 — fusão `inject_add` no RMSNorm seguinte

- Objetivo: eliminar o dispatch `inject_add` (h += y·inject) por bloco, aplicando-o
  in-place no RMSNorm do bloco seguinte (guardando o pendente em `G.y`/`G.inject`).
- Mudança: `NormParams` (MSL e C++) ganha `has_inject`; `rmsnorm_kernel` aplica
  `x += inj_y·inj_w` quando `has_inject != 0` (buffers 4/5). `enc_rmsnorm` ganha
  parâmetros opcionais `inj_y`, `inj_w`, `has_inject` (default 0) para manter a
  assinatura one-shot. `hc_gpu` ganha `apply_pending`; em modo normal omite
  `enc_inject_add` e marca pendência; em modo debug (`BOTDEV_DUMP`) mantém
  `inject_add` explícito antes dos dumps para preservar exactidão dos dumps.
- Ficheiros: `metal_ops.mm`, `metal_ops.hpp`, `qwen4_engine.cpp`.
- Verificação: build limpo; `--self-test: OK`; GPU gera `11751 13 561 6511 314 9338`
  e top-1 `11751 logit=16.8233` (igual ao golden MLX); modo debug (`BOTDEV_DUMP`)
  também gera a mesma sequência.
- Medição: 21 tokens em ~2,8 s (warm cache) — paridade numérica mantida; a redução
  de um dispatch por bloco não se reflectiu em tempo total (gargalo continua nos GEMV).

## Próximos passos (ordem de prioridade)

1. Fundir GEMV pequenos / reduzir latência por dispatch (objectivo ~113 tok/s).
2. Batching contínuo com pool de slots no servidor (B=4).
3. M5: spec decode MTP + LOOK (verify/rollback).
4. M6: benchmark original vs port vs llmh (respeitar lockf, sem servidores ligados).

## Iteração 3 — fusão especializada de GEMV (fused3 spec)

- Objetivo: reduzir dispatches por bloco fundindo três GEMV que partilham o mesmo
  input `x` (attn q/k/v e shared expert gate/up/scalar) num único dispatch, mantendo
  a especialização por bits/grupo (kernels `affine_gemv_fused3_<spec>`).
- Mudança: macro `DEFINE_AFFINE_FUSED3_SPEC` gera 8 variantes especializadas;
  `p_affine_fused3_spec[8]` criado no init; `enc_affine_fused3` escolhe o pipeline
  especializado quando os três pesos têm o mesmo `spec_index`, caso contrário usa o
  kernel genérico. `qwen4_engine.cpp` passa a usar `enc_affine_fused3` para q/k/v e
  para sh_gate/sh_up/sh_scalar.
- Ficheiros: `metal_ops.mm`, `metal_ops.hpp` (sem alteração de API), `qwen4_engine.cpp`.
- Verificação: build limpo; `--self-test: OK`; GPU gera `11751 13 561 6511 314 9338`
  e top-1 `11751 logit=16.8233`; modo debug (`BOTDEV_DUMP`) também gera a mesma sequência.
- Medição: 21 tokens em ~2,9–3,2 s (warm) — sem melhoria mensurável face à iteração 2
  (~2,9 s); a redução de dispatches (≈4 por bloco) não se reflecte em tempo total,
  o que indica que o gargalo não é o overhead de lançamento de kernels mas sim o
  trabalho dos GEMV especializados (memória/largura de banda).

## Iteração 4 — carregamento MTP (fase M5, preparação)

- Objetivo: preparar o motor para spec decode MTP + LOOK (M5), carregando os pesos
  MTP sem alterar o caminho de forward actual.
- Mudança: struct `MtpWeights` (norms, fc_embedding/fc_hidden, hyper_connection_mixer,
  uma camada full-attention+MoE com hc use_combine=false, indexer opcional) e
  carregamento em `Impl::load` quando `cfg.mtp_num_hidden_layers > 0` (76 tensores).
  `has_mtp` fica disponível para a futura implementação do forward MTP.
- Ficheiros: `qwen4_engine.cpp`.
- Verificação: build limpo; `--self-test: OK`; GPU gera `11751 13 561 6511 314 9338`
  e top-1 `11751 logit=16.8233`; modo debug também coincide; contextos 32k/256k OK.
- Nota: MTP forward e o loop verify/rollback (LOOK) ainda não implementados; a
  arquitectura preliminar (a confirmar com REA) é: h_main (hc streams, 8192) +
  embed(next token) -> pre_fc_norm_* -> fc_* -> soma -> hyper_connection_mixer ->
  camada -> mixed (d) -> lm_head (draft logit).
## Iteração 4 — MTP forward (CPU, single-token attention, plumbing)

- Implementado `Impl::mtp_forward()` em `qwen4_engine.cpp`, exposto via
  `Qwen4Engine::mtp_forward()`.
- Captura `last_h` (hc streams, 8192) e `last_token` nos caminhos CPU e GPU
  (`generate`).
- Pesos MTP (76) já carregados (`MtpWeights`/`has_mtp`); forward usa
  `pre_fc_norm_hidden`, `fc_hidden` (affine), `attn_hc`, `attn` (q/k/v/o
  affine, sem RoPE/KV cache, single-token), `mlp_hc`, `moe`, `post_fc_norm_*`,
  `final mixer`, `lm_head`.
- `use_metal` forçado a `false` durante o forward MTP (CPU), restaurado no fim.
- Flag CLI `--mtp-draft` mede draft accuracy (draft token vs token gerado real).
- Resultado: draft accuracy ~2-3/3 (≈67-75%) com plumbing single-token; gen_ids
  golden mantidos (`11751 13 561 6511 314 9338`).
- Limitações conhecidas: atenção single-token sem KV cache; sem verify/rollback
  (M5); timings pioram (~2,5 tok/s decode) porque mtp_forward corre em CPU a
  cada passo. Ainda sem integração spec decode.

## Iteração 5 — MTP KV cache (atenção real sobre o prefixo)

- Adicionado cache KV próprio do MTP (`mtp_kcache`/`mtp_vcache` em `Impl`), populado
  durante o forward principal (CPU e GPU) via `mtp_populate_cache(h, pos)`.
- `mtp_forward()` passou a fazer atenção real (q/k/v + RoPE + softmax sobre o
  cache) em vez de v->o directo; `last_pos` capturado nos dois caminhos.
- Reset limpa o cache e `last_pos`.
- Resultado: gen_ids golden mantidos; draft accuracy ~5/7 (≈71%); sem crash.
- Limitação: spec decode verify/rollback (M5) com K>1 exige forward multi-token e
  rollback de KV cache, não implementado (motor é single-token; 1 camada MTP
  permite apenas draft de 1 token). Medição de draft já feita via `--mtp-draft`.

## Iteração 7 — gating da captura MTP (evitar trabalho por token no caminho normal)

- Objectivo: o forward populava o cache MTP e lia `last_h` em CPU em todos os
  tokens, mesmo sem `--mtp-draft`.
- Mudança: flag `mtp_cache_active` em `Impl`; `mtp_populate_cache`/captura de
  `last_h` só correm quando activa. Novo método `Qwen4Engine::set_mtp_cache(bool)`;
  CLI chama-o com `mtp_draft`. `last_token`/`last_pos` mantidos sempre.
- Ficheiros: `qwen4_engine.hpp`, `qwen4_engine.cpp`, `main.cpp`.
- Verificação: build limpo; `--self-test: OK`; golden mantido; `--mtp-draft` dá
  draft accuracy 5/7.
- Medição (5 prompt + 8 gen, `--metal`, sem draft): prefill 10,8 tok/s, decode
  13,5 tok/s (vs 10,8/13,3 na iteração 6). Ganho marginal no decode.

## Iteração 6 — pre-fault + residency set no caminho `set_metal`

- Objectivo: evitar paging de pesos durante decode (o engine não chamava `prefault_shards`
  nem criava `MTLResidencySet`, ao contrário de `cmd_gpu`).
- Mudança: `MetalOps::init` passou a chamar `prefault_shards` antes de criar os
  buffers e a criar/commit/request um `MTLResidencySet` por shard (armazenado em
  `Impl::residency`). Inclui `mem/prefault.hpp`.
- Ficheiros: `metal_ops.mm`.
- Verificação: build limpo; `--self-test: OK`; GPU gera `11751 13 561 6511 314 9338`
  e top-1 `11751`; contextos OK.
- Medição (5 prompt + 8 gen, `--metal`): prefill 9,6 tok/s (vs 2,1 tok/s antes),
  decode 13,3 tok/s (vs 12,6 tok/s). Ganho grande no prefill, modesto no decode.
- Conclusão: residência de páginas não era o gargalo principal do decode; o gargalo
  continua a ser a eficiência dos kernels GEMV (bit-unpacking + layout não alinhado).
  Próximo passo: repack dos pesos em buffers alinhados + kernel GEMV alinhado
  (estilo llmh) para fechar o gap para ~113 tok/s.

## M6 — Benchmark (baseline, sem spec decode)

- ctx 4096, 5 prompt + 8 gen: prefill 6,5 tok/s, decode 13,2 tok/s.
- ctx 32768, 5 prompt + 4 gen: prefill 6,0 tok/s, decode 15,3 tok/s.
- Medido com `lockf` (um dono de GPU); sem servidores ligados.

## Iteração 8 (tentativa) — GEMV word-at-a-time (bits 4/8)

- Objectivo: remover o rastreio de bits por elemento (branches `have < BITS`) nos
  kernels especializados, lendo palavras inteiras quando `bits` divide 32 (4 e 8).
- Resultado: várias tentativas (word-at-a-time directo, extração de byte directa)
  quebraram a paridade (gen_ids != golden, NaN). Revertido para a versão original
  com rastreio sequencial de bits (`have`), que mantém paridade golden
  (`11751 13 561 6511 314 9338`, top-1 `11751`).
- Conclusão: o rastreio sequencial já é o caminho optimizado; a diferença para
  ~48 tok/s (MLX) não se fecha com micro-optimizações de unpacking. O gargalo
  estrutural é a ausência de GEMV em lote (matrix-matrix) e de um layout/pack
  alinhado ao estilo MLX (repack). Requer trabalho maior (forward multi-token +
  kernels batched), adiado.
- Estado: código inalterado face à iteração 7 (paridade e timings mantidos:
  prefill 10,8 tok/s, decode 13,5 tok/s).

## Iteração 9 — Perfil por kernels + paralelização de kernels de baixa ocupação

- Medição (env `BOTDEV_PROF=1`): por token, encode CPU ~0,4 ms e `gpu_wait`
  ~83 ms. O gargalo é execução GPU, não dispatch CPU. Ablação inicial
  (`BOTDEV_SKIP`, depois removida) mostrou que `hc_gpu` (hyper-connection)
  consumia ~56 ms de 83 ms.
- Causa: `rmsnorm_kernel` corria com **1 thread por grupo** (`dispatch1d(...,
  n/group, 64)`), ou seja 4 threads para `hc_dim=8192` com ciclos sequenciais de
  2048 elementos, chamado 81 vezes por token. Reescrito para usar 1 threadgroup
  de 128 threads por grupo com redução por `simd_sum` + `threadgroup_barrier`.
- Mesmo padrão de baixa ocupação corrigido em: `gdn_norm_qk` (32 threads),
  `gdn_out_norm` (32 threads), `attn_q_prep` (16 threads), `attn_k_prep`
  (2 threads). Passaram a 1 threadgroup de 128 threads por cabeça/grupo, com
  `tmp`/redução em `threadgroup` memory.
- Resultado (ctx 4096, 5 prompt + 6 gen, `--metal`, `lockf`):
  - prefill 10,8 -> 31,2 tok/s; decode 13,5 -> 40,5 tok/s (~3x).
  - Paridade golden mantida: `gen_ids: 11751 13 561 6511 314 9338`.
  - `--self-test: OK`. Contexto 32768 e geração de 16 tokens estáveis.
- Restante (ms/token): hc ~7, lin ~7, expert ~5,5, attn ~4, attn, lmhead ~2,
  shared ~2. O GEMV lê ~2,4 GB/token a ~77 GB/s; fechação para o MLX (~48
  tok/s, ~115 GB/s) passa por kernels GEMV em lote/alinhados (trabalho maior).

## Iteração 10 — Ablation fina + `moe_top8` paralelo + GEMV `wide` do hyper-connection

- Medição por ablação temporária (`BOTDEV_ABL`, depois removida) com
  `BOTDEV_PROF=1`, mínimos de 3 execuções (ruído ~±1 ms):
  - hc ~5,8 ms (decomposto: `down` 2,9; `up` 1,4; rmsnorm 0,4; combine 0,4),
    GEMVs lineares ~6,2, experts ~5,8, router/top8 ~2,7 (`moe_top8` sozinho ~1,9),
    gdn ~1,7, lm_head ~1,5, GEMV attn full ~1,6, shared ~1,0, attn prep ~0,4.
- `moe_top8` (antes 1 thread a varrer 256 logits com `best[16]` em memória local,
  ~47 µs/layer): reescrito para 1 simdgroup (32 lanes), cada lane com até 16
  elementos em registos, selecção iterativa com `simd_max` + `simd_min` para
  desempate por menor índice (mesma ordem do original). ~1,9 ms -> ~0,1 ms.
- GEMV `down` do hc (260 linhas x 8192, 8-bit g64): só 65 threadgroups
  (2,9 ms, ~60 GB/s). Novo kernel `affine_gemv_wide_*`: 1 threadgroup de 128
  threads por linha, cada thread processa grupos inteiros (`g = tid, tid+128, ...`),
  reduz com `simd_sum` + 4 somas em `threadgroup` memory. Usado em `enc_affine`
  quando `rows <= 512 && groups >= 64` e há spec (bits/group). 2,9 ms -> ~1,7 ms.
- Tentativa revertida: transpor o estado `gdn_step` para `[hv][dk][dv]`
  (coalesced) — sem ganho mensurável (delta ~1,7 ms antes e depois); revertida.
- Resultado (ctx 4096, 5 prompt + 6 gen, `--metal`, `lockf`):
  - decode 42,1 -> 44,9 tok/s; prefill 29,5-31,2 tok/s (ruído); gpu_wait ~28 -> ~26 ms.
  - Paridade golden mantida: `gen_ids: 11751 13 561 6511 314 9338`.
  - `--self-test: OK`; ctx 32768 com 16 tokens estável.
- Restante (ms/token): linear GEMVs ~6,2 (822 MB, ~132 GB/s), experts ~5,8
  (503 MB, ~84 GB/s), hc ~4,7, lm_head ~1,5 (224 GB/s), attn full ~1,6, gdn ~1,7,
  shared ~1,0. O total lê ~2,6 GB/token a ~100 GB/s; o MLX (~48 tok/s) está a
  ~115 GB/s, logo o que falta é sobretudo eficiência por dispatch nos GEMV
  pequenos (experts, hc) e não unpacking.

## Iteração 11 — M5: MTP corrigido + spec decode GPU (verify/rollback) + forward em lote

- MTP CPU corrigido de acordo com a referência (`capture_mtp`):
  - `hyper_connection_mixer` continua `use_combine=false`; `attn_hc`/`mlp_hc` usam
    `block_inject_weight` separado (`input_mix_weight_down` só tem `lowrank` linhas).
  - Prepare: `pre_fc_norm_hidden` por stream (4×2048), `fc_hidden` por stream,
    `pre_fc_embedding(norm(emb))` somado a cada stream (`add_bcast4`).
  - KV da atenção MTP vem do stream MTP (combined), não do hidden principal;
    query em `pos` atende `0..pos`.
- `--mtp-draft` (CPU) mantém draft accuracy 5/7 no prompt golden.
- GPU: novo caminho MTP completo (`mtp_step_gpu`) com normas/pesos MTP em buffers,
  KV cache próprio, MoE e `lm_head`; buffers extras no `GpuState`.
- Forward em lote GPU (`forward_tokens`, 1..4 tokens por passagem): kernels
  `affine_gemv_batch2_*`/`batch4_*` (pesos lidos 1× para T tokens), router bf16 em
  lote, `copy_f32` (snapshot de estado GDN/PLE), `add_bcast4`, `enc_affine` com
  offset para `fc_hidden` por stream.
- M5 verify/rollback (greedy, lossless): `--spec --mtp-depth N` (1..4). Draft MTP
  em cadeia (depth), verify em lote com logits por token, aceitação por argmax,
  snapshot/rollback de estado GDN + PLE e replay dos tokens aceites + correção.
  Paridade: `11751 13 561 6511 314 9338 369 524 ...` (16 tokens iguais ao decode
  simples). `BOTDEV_SPEC_PROF=1` mostra draft/verify/commit.
- Prefill normal passa a usar o lote (4 tokens) no CLI e no servidor.
- Medições (prompt golden, `--metal`, `lockf`):
  - decode simples: 46,1 tok/s (6 gen) / 40,3 tok/s (16 gen); prefill 5 tokens 34–40 tok/s.
  - prefill 85 tokens: 50,9 tok/s em lote vs 37,2 tok/s sequencial (~1,37×).
  - `--spec --mtp-depth 2`: 16 tokens iguais, 20,5 tok/s (mais lento que decode
    simples); `--mtp-depth 4`: 16,5 tok/s, aceitação 9/20 drafts (45%).
  - `--self-test: OK`; build sem avisos.
- Causa da lentidão do spec: verify em lote T=4 custa ~20 ms/token (só ~1,25×
  melhor que single-token), porque o GEMV em lote é limitado por ALU de
  desempacotamento e o MoE/shared experts continuam por token; o custo MTP
  (~3,3 ms/step, incluindo `lm_head` de 381 MB) e o replay no rollback somam-se.
  Próximo passo para spec: kernels de draft MTP fundidos/top-k (sem `lm_head`
  completo) e batch de experts, ou manter `--spec` desligado por omissão.

## Iteração 12 — M4: batch contínuo (pool de slots + scheduler no servidor)

- Engine GPU com estado por slot: novo `GpuStateSet` por slot do pool (KV das
  camadas de atenção completa, `conv_state`/`ssm` das camadas GDN, estado PLE e
  prev tokens PLE `ple_prev1/2`). `forward_batch_impl` generalizado: cada item
  do lote tem token, posição, conjunto de estado e scratch slot próprios;
  `forward_batch_gpu` ficou como wrapper para uma só sequência.
- API nova: `set_pool_slots(n)` (1..4, default 4), `batch_slots()`,
  `slot_context()` (min(ctx_size, 8192)), `slot_reset(slot)`,
  `slot_prefill(slot, tokens)` (lote de 4) e `slot_step(slots, tokens)` (1 token
  por slot, até 4 em lote, logits por slot). O PLE usa os prev tokens do slot,
  logo sequências diferentes não se misturam.
- Servidor (`--batch-slots N`): thread scheduler com fila de pedidos, admissão
  para slots livres, prefill em chunks de 4 intercalado com decode, um
  `slot_step` por iteração para todos os pedidos prontos, amostragem
  (greedy/temperature/top-k/top-p) no scheduler e deltas entregues por fila +
  condition variable (SSE não bloqueia o scheduler). `/health` mostra o
  `max_batch_slots` real; `--no-metal` mantém o caminho serial com mutex.
- Verificado (prompt golden, `--metal`, `lockf`, servidor parado no fim):
  - build sem avisos; `--self-test: OK`; golden mantido
    (`gen_ids: 11751 13 561 6511 314 9338`).
  - 2 pedidos concorrentes (`/v1/completions`, greedy): saídas iguais às da
    série; B=4 (4 prompts, 10 tokens): 4/4 saídas iguais à série, wall 1,25 s
    vs 2,29 s da soma sequencial (~1,8× agregado).
  - streaming SSE de chat (com deltas), `/health` e `/v1/models` OK.
- Nota: o spec decode continua mais lento que o decode simples (verify em lote
  custa ~45 ms para 2 tokens); fica desligado por omissão.

## Iteração 13 — QSA indexer no caminho GPU (contexto >2048)

- Pesos do indexador carregados nas camadas de atenção completa (main e MTP):
  `self_attn.indexer.index_qk_proj`, `q_layernorm`, `k_layernorm`; flag
  `has_indexer` por camada.
- Estado GPU por slot/sequência: ring de 4 raw keys (`idx_ring`) e chaves de
  bloco (`idx_blocks`, `[ctx/4+2][128]`), normas do indexador (`idx_qnorm`,
  `idx_knorm`); scratch nos slots (`idx_qk`, `idx_q`, `idx_scores`, `idx_mask`).
- Kernels Metal novos: `qsa_q_prep`, `qsa_k_update`, `qsa_score`, `qsa_select`,
  `attn_decode_masked`; integrados no single forward (`forward_token_gpu`), no
  `forward_batch_impl` (pool de slots) e no `mtp_step_gpu`.
- Regra de seleção: denso para `seq <= 2048` (`attn_decode`); sparse (top-k
  de blocos de 4 tokens, budget 2048 → 512 blocos) para `seq > 2048`
  (`attn_decode_masked`), com máscara por token e posições finais sempre
  incluídas.
- Thermal gate no scheduler (pausa quando `NSProcessInfo.thermalState >= 2`)
  e libertação lógica do estado em idle (reset do engine após 30 s sem pedidos).
- Verificado (prompt golden, `--metal`, `lockf`):
  - build OK; `--self-test: OK`; golden mantido
    (`gen_ids: 11751 13 561 6511 314 9338`).
  - spec decode (`--spec --mtp-depth 2`) mantém golden.
  - prefill de 2100 tokens (caminho QSA) conclui sem crash.
- Pendente: ligação do cache SSD ao servidor (hidratação de prefixo a partir
  do KV cache exige API de export/import no engine, ainda não implementada);
  CPU fallback do QSA e tuning de desempenho.

## Iteração 14 — Cache SSD ligado ao servidor + export/import de estado GPU + BOTDEV_NO_QSA

- API de export/import do estado GPU de um slot do pool: `export_slot_state` /
  `import_slot_state` (KV cache das camadas full-attention, conv/ssm das lineares,
  estado PLE e prev1/prev2), serializado em bytes num layout próprio consistente
  (KVST v1) guardado em `Entry.f_u8_a`; logits finais em `Entry.f_u8_b`.
- Servidor: `--prefix-cache-dir` abre `SsdCache`; no scheduler, lookup por prefixo
  exacto hidrata o slot (salta prefill do prefixo) e repõe logits; no fim do
  prefill grava entrada (estado + logits) se ainda não existir.
- `cached_tokens` propagado em `GenResult` e reportado em `usage.prompt_tokens_details`.
- Flag/env `BOTDEV_NO_QSA` força atenção densa mesmo acima de 2048 tokens
  (desliga a selecção esparsa do QSA) nas três caminhos (single, pool, MTP).
- Verificado (prompt golden, `--metal`, `lockf`):
  - build OK; `--self-test: OK`; golden mantido
    (`gen_ids: 11751 13 561 6511 314 9338`) com e sem `BOTDEV_NO_QSA`.
  - servidor com `--prefix-cache-dir`: 2.º pedido idêntico reporta `cached_tokens`
    igual ao tamanho do prompt e saída idêntica à 1.ª; sem erros de CRC.
- Pendente: CPU fallback do QSA (kernel Metal já cobre GPU; CPU path denso
  existente serve de referência) e tuning de desempenho para contexto >2048.

## Iteração 15 — Otimização do qsa_select (top-k serial)

- Reescrito `qsa_select` para selecção serial num único thread (sem barreiras de
  threadgroup), eliminando o overhead de 2 barreiras por selecção × 512 selecções.
- Paridade mantida: mesmo `gen_ids` em prompts longos (~3600 tokens) e golden.
- Desempenho (prompt ~1800 tokens, M3 Max): prefill 112 s → 52 s (~2,2×);
  decode 196 ms → 143 ms por 4 tokens.

## Iteração 16 — Comparação REA vs port (serve, M3 Max)

- REA (botdev-metal v0.12.0, ctx=262144, max_concurrent=4): prefill 138 → 725 tok/s
  (1k → 128k tokens); decode agregado 3–48 tok/s (com decode_gap de 500 ms).
- Port (ctx=8192, 4 slots): prefill ~43 tok/s (1k); decode agregado ~21 tok/s.
  Contexto máximo em serve: 8192 (vs 262144 do REA) — limitação arquitectural:
  alocação per-slot de KV full-ctx; tentativas de elevar o tecto para 262144
  causam OOM no GPU durante o forward.
- Golden e self-test mantidos.

Limitações conhecidas:
- Serve mode do port limitado a 8192 tokens por slot.
- Prefill do port ~3× mais lento que o REA no contexto testado (QSA indexer).
- CPU fallback do QSA não implementado (CPU usa atenção densa).

## Iteração 17 — Estabilização QSA batch path e verificação de paridade longa

- Confirmado que o caminho QSA no batch (serve) funciona para prompts longos
  (~2400 tokens) com chunk size 4; os "crashes" anteriores eram timeouts do
  servidor (prefill denso ~120 s para 2400 tokens), não SIGSEGV.
- chunk size do prefill mantido em 4 (take=4).
- Self-test: OK. Golden: `gen_ids: 11751 13 561 6511 314 9338` (inalterado).
- Contexto: 65536 com scaling de slots (ctx>32768 → 1 slot, >16384 → 2, >8192 → 4).
- BOTDEV_NO_QSA=1 força atenção densa em todos os caminhos (single, batch, MTP).

## Iteração 18 — TQ4-H32 KV cache quantization (Phase 1)

- Formato extraído de `qwen4.metallib` (`tq4_store_group32`): Walsh-Hadamard 32-pt
  ortonormal (`fwht32`) por SIMD group + quantização affine assimétrica 4-bit
  por grupo de 32 com `half2(scale, min)` -> 20 bytes/grupo (`160 B = 0xa0` por
  cabeça de 256 dims, idêntico ao `botdev-metal`).
- Implementados `attn_k_prep_tq4`, `attn_decode_tq4`, `attn_decode_masked_tq4`
  (softmax paralelo em 128 threads, `fwht32` único em Q e no output de V) e
  ligados em single, batch, MTP, `export_slot_state`/`import_slot_state` (versão 2)
  e CLI `--kv-quant tq4` / `BOTDEV_KV_QUANT=tq4`.
- `kMslSource` dividido em `kMslSource` + `kMslSourceExt` para manter 0 warnings
  (`-Woverlength-strings`).
- Verificação (M3 Max, `lockf /tmp/gpu.lock`):
  - Build limpo (`-Wall -Wextra -Wpedantic`): 0 warnings, 0 erros.
  - Self-test: `dense_cos=0.995691`, `masked_cos=0.995551`, `--self-test: OK`.
  - Golden (`760,6511,314,9338,369`): f32 `816.0 MiB` vs tq4 `127.5 MiB`
    (**6.4×** redução vs f32 / **3.2×** vs bf16); `--kv-quant tq4`,
    `BOTDEV_KV_QUANT=tq4` e `--spec --mtp-depth 2 --kv-quant tq4` geram
    `gen_ids: 11751 13 561 6511 314 9338`.
  - Prompt longo (~2400 tokens, QSA masked): 16/16 tokens idênticos entre f32 e
    tq4 (`prefill=18.1 tok/s`, `decode=4.2→4.3 tok/s`).
  - Smoke `serve --ctx-size 8192 --batch-slots 4 --kv-quant tq4`: `kv_mib=255.0`,
    `/health` OK, `/v1/chat/completions` responde `"The capital of France is **Paris**."`.

## Iteração 19 — QSA histogram top-k, atenção esparsa compacta e batch-8 (Phase 4)

- Substituído `qsa_select` (bubble sort serial 1-thread) por `qsa_select_list`
  (histograma paralelo 128 threads em 256 bins emitindo lista compacta `idx_list`).
- Optimizado `qsa_score` para 1 SIMD group/bloco (4 blocos/TG, 0 barreiras, `kb`
  pré-carregado em registos para `hd=128`).
- Adicionados `attn_decode_sparse` e `attn_decode_sparse_tq4` (iteram só sobre
  `m <= 2051` tokens seleccionados, independentemente de `ctx`).
- Removidos buffers `idx_mask` de tamanho `ctx`; `attn_scratch` reduzido para
  `n_heads * (idx_budget + 16)` (~132 KiB) em modo QSA.
- Adicionados `affine_gemv_batch8_*` + `bf16_gemv_batch8` (T até 8) e shared
  expert batched em `forward_batch_impl`; prefill chunk 4 → 8 em CLI e `serve`.
- Verificação (M3 Max, `lockf /tmp/gpu.lock`, 0 warnings):
  - Self-test: `selected=32/32 sparse_cos=0.995726`, `--self-test: OK`.
  - Golden TQ4: `11751 13 561 6511 314 9338`, `decode=46.5 tok/s`.
  - Prompt ~2400 tok (QSA):
    - TQ4: prefill `18.1 → 38.9 tok/s` (**2.15×**), decode `4.3 → 20.6 tok/s` (**4.8×**), 16/16 idêntico.
    - FP32: prefill `18.1 → 37.7 tok/s`, decode `4.2 → 18.6 tok/s`, 16/16 idêntico.

## Iteração 20 — KV dinâmico >= 262144 e pool lazy de 64 slots (Phases 2 & 3)

- `G.owned` migrado para `unordered_set` com `own_alloc`/`own_free` e
  `MetalOps::copy_buffer` (memcpy zero-copy em unified memory).
- Removidos tectos de `65536` em `pctx` e `4` em `pool_slots` (suporta até
  `max_position_embeddings` e 64 slots).
- `ensure_kv_cap`, `ensure_mtp_kv_cap` e `ensure_slot_state`: buffers KV/QSA/GDN/PLE
  alocados sob demanda (`4096` inicial, duplica até `ctx_size`); `init_kv_mib=0.0`
  no arranque mesmo com `ctx=262144` e `pool_slots=64`.
- `slot_reset` liberta KV `>16384` e `release_idle_slots` liberta tudo em idle.
- Auto-activa `tq4-h32` quando `ctx_size > 65536` sem override explícito.
- `server.cpp`: micro-batches de decode até 8, hidratação de longest-prefix no
  SSD cache e `kv_quant` no `/health`.
- Verificação: 0 warnings, `--self-test: OK`, golden em `ctx=262144` (`43.0 tok/s`),
  `serve --ctx-size 262144 --max-concurrent 64 --kv-quant tq4` responde 8/8 pedidos
  concorrentes com HTTP 200 em 0.71–3.33 s.

## Iteração 21 — `serve --dspark` (MTP especulativo) e flags CLI (Phases 5 & 6)

- Flags de paridade adicionadas: `--dspark`/`--no-dspark` (default on;
  `BOTDEV_NO_DSPARK=1`), `--dflash2 <dir>`, `--no-vision`, alias `--model --serve`.
- `slot_spec_step` slot-aware com `spec_snapshot_set`/`spec_restore_set` usando
  a camada MTP nativa (depth 2, estritamente lossless em greedy `temp=0.0`).
- `/health` agora reporta `dspark`, `vision` e `kv_quant`.
- Verificação (M3 Max, 0 warnings, `--self-test: OK`):
  - `serve --no-dspark`: `26.96 tok/s` (2373.5 ms, 64 tok).
  - `serve --dspark`: **`28.13 tok/s`** (2275.4 ms, +4.3%), saída 100% idêntica.

## Iteração 22 — Vision Qwen4-VL, 3D interleaved mRoPE e API multimodal (Phase 7)

- Parse de `vision_config` (`27L`, `hidden=1152`, `intermediate=4304`, `heads=16`,
  `patch=16`, `temporal_patch=2`, `merge=2`, `out=2048`) e IDs especiais
  (`vision_start=248053`, `vision_end=248054`, `image=248056`, `mrope_interleaved=true`).
- Novo módulo `src/vision/vision.{hpp,mm}` (Accelerate `cblas_sgemm` + ImageIO/CoreGraphics):
  carregamento lazy dos 333 tensores BF16 (`vision_tower.*` / `model.visual.*`),
  auto-detecção de layout Conv3D MLX `[O,T,H,W,C]` vs HF `[O,C,T,H,W]`,
  `smart_resize` (factor 32), interpolação bilinear de `pos_embed`, 2D axial RoPE,
  27 blocos ViT (LayerNorm + `gelu_pytorch_tanh`), merger 2×2 (`erff` GELU) e
  `release()` em idle.
- Kernels Metal actualizados com 3D interleaved mRoPE (`kv_pos` vs `(rope_t, rope_h, rope_w)`)
  e `Qwen4Engine` com `embed_override` por token + `rope_delta` nos passos de decode.
- CLI `--image <path>` e HTTP multimodal (OpenAI `image_url` + Anthropic `image` base64),
  limite de body 64 MiB, skip de prefix cache SSD para pedidos multimodais e HTTP 400
  com `--no-vision`.
- Verificação (M3 Max, 0 warnings, `--self-test: OK`):
  - `mrope 3d parity: eq_cos=1.000000 asym_cos=0.977504`, golden exact match (`42.2 tok/s`).
  - CLI `--image` red/blue (256×256, 64 tok, 363.9 ms encode): `"I see a red square centered on a blue background."` (40.0 / 35.1 tok/s).
  - CLI `--image` `HELLO 2026` (512×256, 128 tok, 776.3 ms encode): `"HELLO 2026"` (40.7 / 36.4 tok/s).
  - HTTP OpenAI `/v1/chat/completions`: HTTP 200 (2.65 s), `"I see a red square centered on a blue background."`.
  - HTTP Anthropic `/v1/messages`: HTTP 200 (3.89 s), `"HELLO 2026"`.
  - HTTP `--no-vision`: HTTP 400 (`Vision is disabled or unsupported for this model`).

## Iteração 23 — Otimizações de contexto longo, MTP, `<think>` e kernels Metal (`c841100`)

- `forward_batch_impl` / `slot_prefill` / `slot_prefill_multimodal` / `main.cpp`:
  `compute_logits=false` nos chunks intermediários de prefill (pula `final_norm`,
  `final_hc`, `lm_head` de 508M params e readback de 1 MiB).
- `mtp_step_gpu` limitado a `pos <= 4096` (evita atenção densa O(N²) + KV MTP gigante
  em contexto longo) e `compute_logits=false` nos tokens intermediários.
- Template de chat corrigido: `" thinking\n"` → `"<think>\n"` (token especial `248068`),
  alinhando `reasoning_effort: "none"|"off"` e `chat_template_kwargs.enable_thinking`.
- `metal_ops.mm`:
  - `gdn_step` (30 camadas) reescrito para 1 simdgroup/linha com `float4` coalescido
    (1 leitura + 1 escrita em vez de 2 leituras + 2 escritas com stride 512 B).
  - Fast paths branchless `b8`/`b4`/`b6` por grupo com bounds-check hoisted e
    funnel shift deslizante (`prev`/`nxt`) em `affine_lane_spec` e `affine_lane_spec_batch8`.
  - Experimento com `simd_shuffle` coalescido por palavra regrediu para `31.7 ms` e foi descartado.
- Verificação (M3 Max, 0 warnings / 0 errors, `--self-test: OK`, golden exato):
  - `gpu_wait`: `27.85 ms → 20.6 ms` (**-26%**, `129.7 GB/s` em 2.67 GB ativos/token).
  - Golden prefill: `40.0 → 71.4 tok/s` (**+78%**); decode: `40.3 → 54.8 tok/s` (**+36%**).
  - `med_1k` (1.794 tok): corrigiu saída confusa → `"MAPLE-402"` exato.
  - `qsa_4k` (7.538 tok): prefill `22.04 → 30.66` (`+39%`), decode `6.84 → 16.49 tok/s` (`2.4×`).

## Iteração 24 — Validação 3-way (`botdev-metal` v0.12.0 vs `botdev-port` vs `mtplx 3.1.0`)

- Executado sob `lockf -k /tmp/gpu.lock` na porta `18120` (M3 Max, AC, `temperature=0.0`,
  thinking desativado).
- **`botdev-metal` v0.12.0** (`Qwen4-35B-A3B-MLX-32GB`):
  - Throughput bruto: 718–843 tok/s prefill, 40–113 tok/s decode, foi até `70.510 tok` (64k) em 88,8 s.
  - Exatidão/visão: **0/5 válidas** (texto repetido/corrompido `"List!!!!..."`, eco do prompt, ``"`\n\n`..."``)
    em **todas** as 4 combinações (`tq4`/`bf16` × `dspark`/`--no-dspark`); visão HTTP 400.
- **`mtplx 3.1.0`**:
  - Não carregou `Qwen4-35B-A3B-MLX-32GB` (`ValueError: 48 parameters not in model: layers.1.ple.ple_embedding.ngram_embedding.{0..15}.*`) e fez downgrade de `kv-quant q4` → `off` em QSA.
  - No pack nativo `Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed` (35,4 GB, `contract=true`): **7/7 exatas**
    (`short`, `merge_sort`, `1.8k MAPLE-402`, `7.5k COBALT-7419`, `16k AMBER-3852`, `32k QUARTZ-5518`,
    `64k/70.521 tok ONYX-8841`), prefill `645–1.412 tok/s`, decode `135,4 tok/s` com MTP vs `41,1 tok/s`
    `--no-mtp` (**3,3×**), SSD cache `4.377/4.398` (`4,14 s → 0,595 s`), conc 4/4 (`2,86 s`) e 8/8 (`1,34 s`),
    visão OK (`red/blue` 1,37 s, `"hello 2026"` 0,80 s), RSS ocioso `11,6–12,1 GiB`.
- **`botdev-port` (`c841100`, `Qwen4-35B-A3B-MLX-32GB`)**:
  - **100% de acerto** em todos os prompts: `short` (`2, 3, ..., 37`), `merge_sort`, `1.8k MAPLE-402`
    (`45,9 tok/s`), `7.5k COBALT-7419` (`38,6 / 17,3 tok/s`), `16k AMBER-3852` (`37,6 / 17,2 tok/s`),
    `32k/35.230 tok QUARTZ-5518` (`36,1 / 17,1 tok/s`, decode constante via QSA esparso).
  - Concorrência `ctx=262144`: `conc_4` 4/4 em **`1,51 s`**, `conc_8` 8/8 em **`3,09 s`**.
  - Visão: OpenAI `red/blue` (`1,85 s`), OpenAI `HELLO 2026` (`2,72 s`), Anthropic `HELLO 2026` (`2,73 s`),
    `--no-vision` HTTP 400.
  - SSD prefix cache (`port_D`): Turn 1 cold `4.358 tok` em `108,84 s` → Turn 2 warm
    `cached_tokens=4.358/4.385` em **`1,046 s`** (`prompt_ms=800,8 ms`, **135×** speedup de TTFT;
    nota: resposta do Turn 2 truncou para `"104"`, a investigar em `import_slot_state`/`ple_prev`).
  - Memória ociosa em `8k`: `516,6 MiB` (`tq4`) / `786,9 MiB` (`f32`), boot `1,03 s`.
  - Swap estável (`856 → 792 MiB`), 0 OOMs.

## Iteração 25 — Comparação 4-way com `llmh` (Rust/Metal)

- Relatório completo: [2026-12-25-4way-llmh-mtplx-botdev.md](file:///Users/shibuka/Projetos/llm-homelab/docs/benchmarks/2026-12-25-4way-llmh-mtplx-botdev.md).
- `./engine/target/release/serve` (`qwen4-hf-q4pack`, `LLMH_QSA_INDEXER=1`, `LLMH_MTP_DEPTH=3`, `lockf -k /tmp/llmh-pack.lock`):
  - **Descoberta:** default de `LLMH_BATCH_CAP` é `2048` (`>2048` retorna `400 context_cap_exceeded`); com `LLMH_BATCH_CAP=65536`, rodou até `62.415 tok` (`ONYX-8841`).
  - **Velocidade & memória:** **1º lugar geral em sessões longas** — boot `1,53 s`, idle RSS `239,5–357,1 MiB` (**33× menor** que `mtplx 3.1.0`), `1.8k` `1,75 s` (`1.081,7 eff tok/s`), `7.5k` `7,20 s` (`1.115,8`), `16k` `15,55 s` (`1.105,2`), `32k` `34,96 s` (`1.008,2`), `60k` (`62.415 tok`) `64,81 s` (`963,2`, RSS `4,05 GiB`).
  - **MTP & `int8`:** `dspark_gen` `1,26 s` (`76,3 wall gen`) com `MTP=3` vs `2,03 s` (`47,3`) com `MTP=0`; `int8` `short` `0,81 s`, `1.8k` `1,80 s`.
  - **Prefix cache & visão:** Turn 1 `4,104 s` → Turn 2 **`0,572 s`** (`4.369/4.398` cached, `"CEDAR-9104"` exato); visão `red/blue` `3,77 s` (cold), `HELLO 2026` **`0,797 s`** (maiúsculas exatas).
  - **Concorrência:** `conc_4` 4/4 em `2,59 s`, `conc_8` 8/8 em `4,33 s` (`1,87 GiB`).
