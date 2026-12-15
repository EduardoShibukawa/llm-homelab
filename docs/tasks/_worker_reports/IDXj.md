# IDXj — custo do verify na GPU e custo por token aceito

Worker: Claude Opus 5.5 (Orca, `claude-opus-5-5`). Base: `a840583` (tag `pre-IDXj`).
Benchmark: `docs/benchmarks/2026-12-15-idxj-verify-cost.md`.

## Resultado em uma linha

**Metas não atingidas.** A melhor mediana no servidor (máquina quieta, depth 2, produção com profundidade adaptativa) foi **1K 95,6 / 8K 91,9 / 32K 88,5 tok/s**, contra o alvo de 100 / 95. No mesmo intervalo o base `a840583` fez 83,7–86,9 em 1K e 80,3–94,8 em 8K. O ganho real vem da profundidade adaptativa: o custo por token emitido no servidor caiu de ~11,5–12,1 ms (base) para ~10,5 ms. As mudanças de kernel (router paralelo, layout rows-per-SG do qmv, skip do checkpoint do slot 0) são bit-idênticas e baixam a soma isolada dos kernels do verify r=3 de 21,3 para 19,5 ms. No plano concorrente o ganho fica perto do ruído (~0,4 ms).

## Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/verify.rs` | (1) `k_verify_qmv_wide_*` com `ROWS_PER_SG` em {1, 2, 4, 8}, como template. Cada linha de saída mantém a mesma acumulação por lane e o mesmo `simd_sum`, e o resultado é bit-idêntico. O host escolhe pelo formato (`qmv_wide_rows_per_sg`): 4-bit com `out > 1024` fica em 4; 4-bit pequeno usa 1; 8-bit com `out <= 1024` usa 1; 8-bit com `in >= 4096` e `out <= 4096` usa 2. `LLMH_VERIFY_QMV_RPS={1,2,4,8,q4_8}` força um layout (A/B). (2) `k_verify_router_select` faz a dedup de experts em paralelo, uma thread por par (linha, k), em vez de um loop serial numa thread. A tabela `uniq_table` sai idêntica. (3) `k_verify_gdn_recurrence_ckpt` ganhou o parâmetro `keep_slot0`. O loop especulativo sempre comita ≥ 1 linha, então não grava o checkpoint do slot 0 (2 MiB por camada GDN). `commit(0)` depois de um verify sem slot 0 é recusado no host. (4) Diagnósticos `ablation_profile`. |
| `engine/crates/gpu/src/plan.rs` | Máscaras RW dos novos nomes de kernel. Diagnósticos `ablation_profile` (caminho crítico por grupo, com réplicas cheia e ablada alternadas) e `LLMH_PROFILE_BY_SHAPE=1` (perfil por kernel e params). |
| `engine/crates/gpu/src/metal_engine.rs` | `skip_slot0_checkpoint_once()` (one-shot; `LLMH_VERIFY_SLOT0=1` mantém o slot 0). `swap_verify_state` (A/B in-process). Wrappers `ablation_decode`/`ablation_verify`. |
| `engine/crates/gpu/src/spec.rs` | `DepthController`, a profundidade adaptativa (seção abaixo). `set_adaptive_depth`. O `spec_step` pede o skip do slot 0. |
| `engine/crates/gpu/tests/v15_spec.rs` | Conforme a decisão do coordenador (opção b): as métricas `tokens_per_step_*` e o critério (d) rodam com k=2 fixo (`set_adaptive_depth(false)`); as de tok/s e o critério (a), na configuração de produção (adaptativo ligado). P3 com k fixo também precisa passar no E1(b). A configuração é impressa na saída (`[IDXj config]`). |
| `engine/crates/gpu/tests/idxj_verify_profile.rs` (novo) | `verify_vs_decode_gpu_profile` (GPU por passo AR × verify r, perfil por kernel, ablação, U(r)), `verify_ab_interleaved` (A/B intercalado de variantes do plano no mesmo processo), `spec_depth_sweep` (tok/s, aceite por profundidade e 1ª divergência contra depth 0). |
| `engine/crates/gpu/tests/idxj_verify_identity.rs` (novo) | Hash FNV de logits, argmax e `pre_mixer_hidden` de 10 verifies r ∈ {2,3,4} com rollbacks variados, mais 1 decode após a cadeia. Compara binários (base × novo). |

Nenhuma matemática de kernel mudou. As mudanças de kernel são de layout e paralelismo, e a identidade foi provada bit a bit contra o base (seção "Identidade").

## Janela de medição

Máquina quieta, confirmada pelo coordenador ("janela quieta: pode medir"), na tomada (AC, bateria 100%), sem outro processo de GPU:
- 09:43–10:49 (−03): servidor, 1K/8K/32K;
- 10:49–11:01: gates de tempo (v9_e2e, v11b_fused, v14_verify, v15_spec);
- 11:00–11:47: A/B do v14 (base × novo), v9_bench, perfil por kernel "depois", sweep 32K e A/B de layout.

Mesmo com a máquina quieta, o decode M=1 desta janela ficou em 14,3–15,3 ms de GPU, contra ~14,0 ms nas medições quietas da manhã. Isso pesa em todos os critérios de tempo (ver "Ratchet").

## Servidor (protocolo comum, porta 8114, depth 2, N=3, mediana do cliente)

`/tmp/idxj/server.sh` faz `serve` com `LLMH_SPEC_LOG=1`, KV 32K e `LLMH_QSA_INDEXER=1`, e depois `run_decode.py --runs 3 --warmup 1`. As configurações foram alternadas: novo adaptativo, base, novo k=2 fixo, repetido duas vezes (rodadas a e b), com 30 s de pausa entre elas. O sidecar foi aquecido antes (run W_warm).

| Config | 1K a | 1K b | 8K a | 8K b | 32K |
|---|---|---|---|---|---|
| **novo, adaptativo (produção)** | 67,5 ¹ | **95,6** | 92,2 | **91,9** | **88,5** (88,5 / 95,2 / 86,1) |
| base `a840583` (k=2) | 86,9 | 83,7 | 94,8 | 80,3 | — |
| novo, `LLMH_MTP_ADAPTIVE=0` (k=2 fixo) | 78,7 | 84,3 | 84,2 | 86,7 | — |

¹ Nos 4 runs desse servidor (aquecimento + 3) o verify GPU por passo ficou em 24–26 ms. O mesmo binário, na rodada b, deu ~16 ms. Os tokens/passo e o aceite foram normais (1,82 e 0,63), então trato o valor como anomalia da máquina, não da config, mas ele fica registrado.

Média dos logs `spec:` do servidor (aquecimento incluído; ms/token = ms/passo ÷ tokens/passo):

| Run | ctx | tok/passo | aceite | draft/passo | ms/passo | verify GPU | **ms/token** |
|---|---|---|---|---|---|---|---|
| novo adapt. b | 1K | 1,763 | 0,694 | 1,10 | 18,54 | 16,11 | **10,52** |
| base b | 1K | 2,001 | 0,519 | 1,93 | 23,73 | 19,91 | 11,86 |
| novo k=2 b | 1K | 2,020 | 0,520 | 1,95 | 23,52 | 19,80 | 11,64 |
| novo adapt. b | 8K | 1,768 | 0,707 | 1,08 | 18,50 | 15,90 | **10,47** |
| base b | 8K | 1,895 | 0,454 | 1,96 | 22,95 | 19,44 | 12,11 |
| novo k=2 b | 8K | 1,993 | 0,503 | 1,97 | 22,12 | 18,62 | 11,10 |
| novo adapt. a | 8K | 1,753 | 0,692 | 1,08 | 18,58 | 16,45 | 10,60 |
| base a | 8K | 2,130 | 0,575 | 1,96 | 23,07 | 19,57 | 10,83 |
| novo adapt. | 32K | 1,704 | 0,639 | 1,10 | 18,79 | 16,33 | 11,03 |

Para chegar a 100 tok/s é preciso ≤ 10,0 ms por token emitido. O adaptativo fica em ~10,5. No prompt do servidor (com nonce), o depth 2 condicional aceita só ~0,35–0,55, então o controlador fica em k=1 em ~90% dos passos (draft/passo ≈ 1,1).

## Aceite em ≥ 2 prompts por contexto (in-process, `spec_depth_sweep`)

| ctx | Prompt | Depth 0 | k=2 fixo | Adaptativo | Aceite por depth (adapt.) | 1ª divergência × d0 |
|---|---|---|---|---|---|---|
| 1K | bench `decode_1k` | 60,8 | 90,3–91,8 (2,17 tok/passo) | 91,2–95,3 (1,80–1,85) | [27/33, 2/6] | 48 |
| 1K | bench + nonce | 60,7 | 74,7–79,0 (1,97) | 79,9–90,6 (1,66–1,85) | [23/34, 6/12] | 7 |
| 1K | código | 60,2 | 80,0–80,6 (2,03) | 79,2–92,1 (1,80–1,91) | [21/34, 8/16] | 5 |
| 8K | bench `prefill_8k` | 64,5 | 78,3–104,6 (2,42) | — (d1: 68,8–102,9, 1,85) | k=2: [23/26, 14/26] | nenhuma |
| 8K | código (IDXg) | 52,9 | 63,0–81,3 (2,03) | — (d1: 81,7–90,5, 1,70) | k=2: [20/31, 12/30] | 12 |
| 32K | bench `prefill_32k` | 63,0 | — | **101,2** (1,97) | [28/32, 3/5] | nenhuma |
| 32K | código (IDXg) | 63,2 | — | **95,1** (1,75) | [25/35, 2/5] | 48 |

As faixas são min–max de 3 repetições (1K) ou de 2 passadas (8K). Os sweeps de 1K e 8K rodaram antes da janela quieta, com o juiz IDXi na máquina, então use as faixas só para comparar dentro da mesma tabela. O sweep de 32K rodou na janela quieta (~11:20). As divergências vs depth 0 são as mesmas no base e no novo para k fixo, porque a matemática não mudou. O critério formal E1(b) é o dos gates v15 (a) e idxg_long_mtp (abaixo), que passam.

## Profundidade adaptativa (`DepthController`, `spec.rs`)

Ela fica ligada por padrão; `LLMH_MTP_ADAPTIVE=0` volta para k fixo, decisão (3) do coordenador. A saída greedy não muda, porque o verify sempre julga com o vocabulário completo e o token emitido é sempre o argmax do trunk.

**Regra de decisão.** A cada passo, com `max_k = min(depth, 3)`:
1. **Aquecimento.** Enquanto algum k ≤ max_k tiver menos de 3 observações de custo (`cost_obs[k] < 3`) ou de aceite na posição k (`accept_obs[k-1] < 3`), usa esse k, do maior para o menor.
2. **Sonda.** A cada 12 passos (`PROBE_EVERY`) usa max_k, para que o aceite das posições profundas continue sendo medido.
3. **Escolha.** Nos outros passos, `k* = argmax_k E[tokens|k] / custo[k]`, onde `E[tokens|k] = 1 + Σ_{i=1..k} Π_{j≤i} a_j`. Aqui `a_j` é a EMA (α = 0,15, inicial 0,6) do aceite condicional na posição j, e `custo[k]` é a EMA (α = 0,2) do tempo de parede do passo com k drafts.
4. **Observação.** Ao fim de cada passo, `observe(k, aceitos, julgados, segundos)`. As posições depois da primeira rejeição não contam como julgadas. O controlador zera quando muda `set_depth` ou `set_adaptive_depth`.

**Comportamento por tipo de prompt:**
- **Repetitivo ou de alto aceite.** No prompt do bench V15 (sem nonce) e no `prefill_8k`, o aceite condicional na posição 2 fica em ~0,55–0,65 e o custo marginal da 3ª linha é ~2,6 ms de 18–20. O controlador fica em k=2 em boa parte dos passos e, nas sondas, rende o mesmo que o k fixo.
- **Código ou não repetitivo, e o servidor com nonce.** O aceite na posição 2 cai para ~0,35–0,45, e com isso E/custo de k=1 supera o de k=2. O controlador fica em k=1 em ~90% dos passos e sonda k=2 a cada 12. No servidor isso tira ~3,5 ms do verify por passo (16 contra 19,5 ms) e perde ~0,25 token por passo.
- **Em todos os casos.** Medido como tok/s por prompt, o adaptativo fica igual ou acima do melhor k fixo, com exceção do anômalo da rodada a em 1K. Ele não precisa conhecer o tipo de prompt.

## Perfil por kernel do verify (1K, r=3, replay isolado, µs por verify)

| Kernel | Antes | Depois |
|---|---|---|
| `k_verify_qmv_wide_q8_m3*` (todas as variantes) | 5668,9 (n=161) | 4449,1 (r4 2460,5 n=51 + r2 1339,5 n=40 + r1 649,1 n=70) |
| `k_verify_qmv_wide_q4_m3*` | 3242,6 (n=120) | 2676,8 (r4 2302,4 n=60 + r1 374,4 n=60) |
| `k_verify_router_select` | 1038,1 | **580,7** (decode: 171) |
| `k_verify_moe_gate_up_swiglu` | 2688,7 | 2693,4 |
| `k_verify_moe_down` | 1439,7 | 1494,7 |
| `k_verify_hc_read_down_m3` | 2073,8 | 2157,7 |
| `k_verify_hc_read_up_m3` | 1516,7 | 1518,4 |
| `k_verify_gdn_recurrence_ckpt` ² | 948,4 | 947,6 |
| **soma isolada verify r=3** | **21303,2** | **19467,5** |
| soma isolada decode M=1 | 13922,1 | 14311,9 |
| plano concorrente, GPU por passo (verify3 / decode) | 18,84 / 13,99 ms (1,347) | 19,52 / 14,34 ms (1,362) |

² Neste teste o perfil chama o verify direto, sem o pedido do `spec_step`, então o slot 0 é gravado e o kernel custa o mesmo. Só no loop especulativo o slot 0 é pulado.

Fontes: antes em `/tmp/idxj-prof-1k-base.txt` (manhã); depois em `/tmp/idxj/prof-1k-after.txt` (11:11). A soma isolada cai 1,84 ms. No plano concorrente as ondas sobrepõem kernels, e a diferença entre as duas medições (antes de manhã, depois na janela quieta da tarde) fica abaixo da deriva da máquina: o decode, que não mudou, subiu 0,35 ms. No A/B intercalado no mesmo processo, feito antes da janela quieta, o verify r3 deu ~18,8 → ~18,4 ms.

A/B intercalado de layout (~11:25, in-process, r=4, 48 amostras): `LLMH_VERIFY_QMV_RPS=4` (layout do base) deu 22,61 ms de mediana; o padrão novo deu 22,76 ms. Empate dentro do ruído no plano concorrente. Mantive o padrão novo porque ele baixa o custo isolado dos kernels e é bit-idêntico, mas o efeito de parede dele não está demonstrado.

**De onde vêm os +5 ms do verify sobre o decode (depois):**
- **União de experts MoE.** U(3) = 16,5–16,7 contra 8, o que dá gate_up + down ≈ +2,0 ms. É inerente: o custo por expert é igual ao do decode.
- **qmv_wide q4 de saída grande.** Ainda limitado por ALU (r8 não ajudou), ~+0,8 ms. É a alavanca que sobra.
- **Router.** +0,4 ms (era +0,87).
- **Checkpoints GDN (pre + recurrence).** ~+0,7 ms.
- **hc_read m3.** +0,3 ms.

## Identidade (as mudanças de custo não mudam a saída)

`tests/idxj_verify_identity.rs` roda 10 verifies r ∈ {2,3,4} com o agendamento de rollbacks `[(3,3),(2,1),(4,2),(3,1),(2,2),(4,4),(3,2),(4,1),(2,1),(3,3)]` e mais 1 decode. Ele faz hash FNV de logits, argmax e `pre_mixer_hidden`. Resultado: base `/tmp/idxj-base` (= `a840583`) **f04a2a63e7bba900**, novo **f04a2a63e7bba900**, idênticos. O v14 (a) e (b) deram `bit_diffs=0` em todos os r e rollbacks, nas 4 execuções do binário novo.

## Gates

| Gate | Resultado |
|---|---|
| `cargo test --workspace --release` | PASS (exit 0) |
| `idxb_sparse` | PASS (rel_l2 3,633e-3) |
| `idxc_plan` | PASS (unfused 0, fused 2,865e-7) |
| `v9_e2e` | PASS (23,0 s, janela quieta) |
| `v9_bench` | PASS: decode 63,53 tok/s, startup 0,115 s, RSS 0,282 GB, 896 dispatches |
| `v11b_fused` | PASS: fused 63,64 / unfused 57,79 tok/s |
| `v13b_mtp` | PASS |
| `v14_verify` | (a), (b), MTP e Det PASS bit-exatos. **(d) FAIL por tempo, e o base também falha** (abaixo) |
| `v15_spec` | **PASS** (a)–(e). (e) spec 97,41 ≥ 96, AR 64,11 (1,52×). tokens/step com k=2 fixo: off 2,257 e thinking 2,161, iguais ao base. (d) off 0,6763 / thinking 0,5942, iguais ao base. P3 com k fixo também passa no E1(b). |
| `idxg_long_mtp` | PASS (8K, adaptativo: first_diff 114, margem 0, E1(b) ok, 93,17 tok/s) |
| testes unitários `spec.rs` | `depth_controller_prefers_shallow_when_deep_drafts_fail` PASS |

**v14 (d), verify(3)/decode(1) ≤ 1,35, mediana N=3 processos, A/B alternado na janela quieta:**

| Hora | Binário | Razões por processo | Mediana | (d) |
|---|---|---|---|---|
| ~10:55 | novo | 1,363 / 1,448 / 1,439 | 1,439 | FAIL |
| 11:00 | base | 1,323 / 1,361 / 1,336 | 1,336 | PASS |
| 11:05 | novo | 1,355 / 1,457 / 1,438 | 1,438 | FAIL |
| 11:31 | novo | 1,513 / 1,342 / 1,354 | 1,354 | FAIL |
| 11:37 | base | 1,390 / 1,458 / 1,395 | 1,395 | FAIL |
| 11:42 | novo | 1,377 / 1,473 / 1,415 | 1,415 | FAIL |

O base varia de 1,336 a 1,395 e o novo de 1,354 a 1,439, com faixas sobrepostas. Por processo, os dois cobrem 1,32–1,51. A média do novo (1,41) fica ~0,05 acima da do base (1,37). Com N=2 contra N=4 não dá para separar isso do ruído, e o critério também falha no base nesta janela. Uma execução quieta anterior do novo deu 1,337 (PASS). Nada nas mudanças toca o caminho do v14 além do router (mais rápido isolado) e do layout do qmv (empate no A/B in-process). Fica para o juiz decidir. Recomendo repetir o A/B do v14 com N maior, ou medir com `LLMH_VERIFY_QMV_RPS=4` para isolar o layout.

## Ratchet (`python3 docs/tasks/_runner/ratchet.py check`, artefatos da última execução do binário novo)

REGRESSIONs:
- **Tempo, base idêntico nesta janela:**
  - `V9.metal.decode_tok_s` 63,64 (best 65,72)
  - `V11b.metal.beff_gbps` 195,4 (201,8)
  - `V11b.e3.qmv_wide_q4_m3_over_m1` 0,951 (0,979)
  - `V14.verify3_over_decode1` 1,415 (1,312)
  - `V14.verify3_ms` 22,27 (19,78)
  - `V14.rollback_ms` 0,698 (0,597)
  - `V15.spec.decode_tok_s_off` 97,41 (98,90)

  O plano de decode M=1 (V9/V11b) não foi alterado: as mudanças só tocam kernels e o host do verify. A máquina da tarde estava ~2–3% mais lenta no decode do que no best.
- **Pré-existentes, autorizadas no TIDX-COMMON:**
  - `V9.metal.peak_rss_gb` 0,282 (≤ 0,284, ok pela regra)
  - `V9.metal.startup_s` 0,115 (mediana; 0,054 / 0,115 / 0,123). Passa do teto de 0,081 da regra, mas a IDXj não toca a inicialização.
- **Pré-existente:** `V12.batch_vs_decode_state_over_mlx_floor` 1,519.
- **Ressalva do V15, decisão (5) do coordenador:** `V15.spec.tokens_per_step_thinking` 2,161 contra best 2,198. Fica **igual no base `a840583`**: o valor medido com k=2 fixo é exatamente o mesmo do base. Não é efeito da IDXj e foi levado ao owner pelo coordenador.

Métricas novas em `docs/tasks/TASK-003-artifacts/ratchet_pending/IDXj.json` (valores em `bench_IDXj.json`):
- adaptativo no V15: tokens/step off 1,932 e thinking low 1,848; tok/s off 97,41 e thinking low 96,75;
- servidor: 1K, 8K e 32K com adaptativo, e 1K e 8K com k=2 fixo (informativas, eps 8);
- custo do router por verify (informativa).

`ratchet.json` não foi editado.

## Desvios

- `tests/v15_spec.rs` foi editado a pedido do coordenador (opção b). Nenhum limiar mudou: `tokens_per_step_*` e o critério (d) rodam com k=2 fixo, e o tok/s roda em produção.
- Os sweeps in-process de 1K e 8K rodaram com o juiz IDXi na máquina (antes da janela quieta). O servidor, os gates de tempo e o perfil "depois" rodaram na janela quieta.
- O v14 (d) não passa nesta janela, nem no base (acima).

## O que falta

1. **Meta de 100 / 95 no servidor.** Faltam ~0,5 ms por token em 1K e ~0,8 ms em 8K. Alavancas que restam:
   - qmv_wide q4 de saída grande limitado por ALU (~0,8 ms por verify; dequant compartilhado entre linhas ou tiles maiores em K);
   - checkpoints GDN (~0,7 ms; gravar só os slots que a profundidade escolhida usa);
   - aceite na posição 2 em texto não repetitivo (0,35–0,45). FRSpec ou cabeça MTP melhores fariam o k=2 valer a pena outra vez.
2. **v14 (d).** Repetir o A/B base × novo com N ≥ 5 para fechar se há ~0,05 de razão atribuível.
3. **Rodada a do adaptativo em 1K.** O verify ficou em 24–26 ms em todos os runs desse processo. Não reproduziu, mas vale observar no juiz.

