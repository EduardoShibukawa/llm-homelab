# IDXp — encadear o draft (decode 1K) e TTFT 8K contra o MTPLX

Worker: Claude Opus 5.5 (Orca, task_4ea5b09eef66, dispatch ctx_f5a12d013cad, `claude-opus-5-5`). Base: `7f35a59` (código = `judge-IDXo`). Sem commit, sem push, sem edição de `docs/benchmarks/ratchet.json`, `docs/reference/` ou `AGENTS.md`. Doc de benchmark: `docs/benchmarks/2026-12-17-idxp-decode-ttft.md`. Brutos e scripts: `/tmp/idxp/`.

## 1. Resumo

- **Draft encadeado (`LLMH_IDXP_DRAFT_CHAIN`, padrão ligado):**
  - O CB do draft do passo seguinte vai para a fila logo atrás do verify, antes de o host saber o aceite.
  - A GPU resolve o aceite greedy (`h`, `last`) e escolhe hidden, RoPE e parâmetros de posição dos planos de draft. Os parâmetros são ligados por buffer em vez de `setBytes`.
  - **Bit a bit igual:** hashes iguais; com o encadeamento ligado e desligado ficam idênticos os tokens, os aceites por profundidade, o estado do tronco e o cache MTP a cada passo.
  - O "fora da GPU" por passo cai de ~0,33 ms para ~0.
- **A/B pareado (blocos de 5 passos, A/A 0,995 / 1,007; janela estrangulada de 0,94–1,12 GHz):**
  - 1K adaptativo **0,987**;
  - 1K k=1 **0,981**;
  - código **0,987**;
  - 32K k=1 **0,984**;
  - 8K adaptativo 0,996, dentro do ruído do A/A.
- **Servidor alternado (~1,21 GHz, N=6), novo / base / MTPLX:**

  | | 1K | 8K | 32K | TTFT 8K | TTFT 32K |
  |---|---|---|---|---|---|
  | novo | **98,6** | 101,8 | 92,4 | 8,51 s | 33,4 s |
  | base | 93,0 | 91,6 | 93,1 | 8,80 s | 36,6 s |
  | MTPLX | 75,5 | 80,0 | 75,9 | 7,01 s | 37,9 s |

- **Alvo 1 (1K ≥ 100, mirando ≥ 103): não atingido.**
  - A mediana ficou em 98,6 numa janela mais fria que a r2 da IDXo (1,21 contra 1,26 GHz).
  - O passo agora é limitado pela GPU (draft ~1,0 ms + verify ~15,1 ms em 1K).
- **Alvo 2 (TTFT 8K ≤ MTPLX): não atingido.**
  - O prefill encadeado (`LLMH_IDXP_PREFILL_PIPE`) é bit a bit igual, mas não ganha parede: a folga entre chunks vira tempo de GPU. Ficou desligado por padrão.
  - O perfil mostra que fechar 8,5 → 7,0 s exige ~15% a menos de GPU no tronco. Só a atenção esparsa é 8,5%.

## 2. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `engine/crates/gpu/src/spec.rs` | `IDXP_KERNEL_SOURCE` (`k_idxp_resolve`, `k_idxp_copy_sel`) anexado à biblioteca da FastMtp. `IdxpChainBufs` (`sel`, tabelas RoPE/params em ping-pong, `param_live` com slots de 256 B). `FastMtp::precommit_chained_draft` e `finish_chained_draft`. Em `SpecMetalEngine`: `NextDraft`, `idxp_next_depth`, `drain_next_draft` (em prefill, reset, decode/flush, `set_depth`, `trunk_mut`) e `Drop`. Chave `set_draft_chain`/`draft_chain`/`draft_pending`. Ganchos de teste `set_depth_script` e `mtp_cache_hash`. No laço `spec_step`: escolha do draft encadeado, commit do próximo dentro da fonte de tokens do verify encadeado e validade pelo aceite real. `SpecStats.idxp_chained_steps`/`idxp_discards`, acrescentados ao fim da linha `spec:`. |
| `engine/crates/gpu/src/verify.rs` | `VerifyState::idxp_outputs` (views de `top_tokens` e `hyper`). |
| `engine/crates/gpu/src/metal_engine.rs` | `verify_output_views`. `prefill_batched_chunk` dividido em `_encode` e `_finish` (o caminho serial faz o mesmo: encode, commit, espera). `prefill_batched_pipelined`, `EncodedChunk`, flag `LLMH_IDXP_PREFILL_PIPE` (padrão desligado) e `set_prefill_pipeline`. |
| `engine/crates/backend/src/recorder.rs` (só aditivo) | `Recorder::replay_resolved_param_buffers` (parâmetros escalares por `setBuffer`). `Recorder::take_uncommitted` + `UncommittedCommandBuffer::commit`. Nenhuma assinatura existente mudou. |
| `engine/crates/gpu/tests/idxp_draft_chain.rs` (novo) | `idxp_chain_identity`, `idxp_chain_discard_paths`, `idxp_spec_paired`. |
| `engine/crates/gpu/tests/idxp_prefill_pipe.rs` (novo) | `idxp_prefill_pipe_ab` (impressão digital completa + linhas de hidden). |
| `docs/tasks/TASK-003-artifacts/bench_IDXp.json`, `ratchet_pending/IDXp.json` | métricas (informativas). |
| `docs/benchmarks/2026-12-17-idxp-decode-ttft.md` | doc de benchmark. |

Nenhum kernel `.metal` existente foi alterado. `k_index.metal` e os kernels de prefill ficaram intactos.

## 3. Diagnóstico (antes e durante)

- **O que o próximo draft precisava do aceite:** `h` (linhas de histórico), a posição dos drafts (`base_pos + h + d`) e `last`. `base_pos = cycle_mtp_offset + 1` não depende do aceite. As linhas de histórico só fazem K/V + append (sem atenção), então calcular `k_prev` linhas é exato: as excedentes caem em linhas que o draft sobrescreve ou que ficam além do comprimento.
- **Pareado:** com o encadeamento, parede ≈ draft GPU + verify GPU. 1K a 1377 MHz: A 16,25 ms (0,97 + 15,14), B 16,59 ms (0,98 + 15,28 + 0,33 fora da GPU).
- **Verify k=1 contra decode M=1:** sem alavanca bit a bit > 1% (ver doc, §2).
- **TTFT:** o perfil por estágio está no doc, §2. O TTFT é ~99% prefill do tronco; a semeadura MTP leva 85 ms. A folga parede−GPU entre chunks (25–110 ms) não é host serial recuperável: removida pelo encadeamento, reaparece como GPU mais lenta.
- **Artefato do pareado:** com blocos de 3, todas as sondas k=2 do controlador (a cada 12 passos) caíam na variante A, porque o ciclo 6 divide 12. Troquei para blocos de 5.

## 4. Gates (`/tmp/idxp/gates/status.txt`, AC, `lockf`, `--release`, `--test-threads=1`; 1148 MHz)

Todos **PASS** (25/25):
- identidade e robustez: `idxk_identity` (padrão, `LLMH_IDXO_CHAIN=0`, `LLMH_IDXP_DRAFT_CHAIN=0`, `LLMH_IDXP_PREFILL_PIPE=1`), `idxk_legacy`, `idxj` padrão/legado, `idxp_ident`, `idxp_discard`, `idxp_pipe_ab`, `idxo_event_probe`, `idxo_abort`;
- `cargo test --workspace`;
- `idxb_sparse` (rel_l2 3,633e-3);
- prefill: `idxc_plan`, `v12_prefill`, `idxm_prefill`, `idxn_prefill_ab` (bit a bit em 1K/8K);
- pack: `v9_e2e`, `v9_bench`, `v11b_fused`, `v13b_mtp`, `v14_verify` (inclusive (d)), `v15_spec` (E1(b) P3 26/256 e decode_1k 41/256, det; (e) 104,4 tok/s), `idxg_long_mtp`.

Hashes:

| Teste | Esperado | Obtido |
|---|---|---|
| `idxk_spec_identity` padrão e as três variantes de flag | `f3fdf74321a79fb7` | `f3fdf74321a79fb7` |
| `idxk_spec_identity` legado | `56e71f8c2d52a7a1` | `56e71f8c2d52a7a1` |
| `idxj_verify_identity` padrão | `f33bb1fa13d4e76b` | `f33bb1fa13d4e76b` |
| `idxj_verify_identity` legado | `f04a2a63e7bba900` | `f04a2a63e7bba900` |

**Ratchet:**
- Com os artefatos da bateria (1148 MHz), aparecem regressões de tempo além das pré-existentes: `V9.metal.decode_tok_s` 64,5 contra 65,7 e `V11b.metal.beff_gbps` 198 contra 202. Reproduzi base × novo alternados na mesma janela (B N N B, 1210 MHz, `/tmp/idxp/gates/ab/`):
  - V9 decode: base 67,4 / 66,5, novo 67,4 / 64,9;
  - V11b B_eff por processo: base 200–205 / 197–204, novo 218–220 / 166–207;
  - v14 (d), 1093 MHz, `/tmp/idxp/gates/ab14/`: base reprova nas duas (razões 1,25–1,47), novo também (1,35–1,66).
  - As faixas se sobrepõem, e nenhum desses caminhos (decode AR, V11b, verify direto) foi tocado.
- Com os artefatos do HEAD restaurados, aparece o mesmo conjunto pré-existente que o juiz IDXo listou (V9 RSS/startup, V13b draft, V14 rollback, V12 floor, V15 thinking).
- **Artefatos:** a bateria rodou abaixo de 1,2 GHz. Não regravei `bench_V*`/`compare_V*`/`ratchet_pending/V*`. As cópias geradas estão em `/tmp/idxp/gate_artifacts/{new_gates,new_abgates}/`, e os arquivos do repositório voltaram ao conteúdo do HEAD (`git show HEAD:<arquivo>`).

## 5. Medições

Ver o doc de benchmark: §4 pareado, §5 servidor com clock por servidor. Janelas:
- bateria: 1148 MHz;
- pareados: 944–1121 MHz;
- servidor: 1020–1214 MHz;
- AC em tudo.

| Métrica | Base | Novo |
|---|---|---|
| fora da GPU por passo, 1K adaptativo (pareado, 1377 MHz) | 0,33 ms | ~0 ms |
| razão pareada por passo, 1K adaptativo / k=1 / código / 32K k=1 / 8K | 1 | 0,987 / 0,981 / 0,987 / 0,984 / 0,996 |
| servidor, mediana N=6, 1K / 8K / 32K | 92,95 / 91,60 / 93,13 | 98,60 / 101,76 / 92,41 |
| servidor, ms/token só a 1214 MHz, 1K / 8K / 32K | 10,26 / 10,45 / 10,78 | 10,00–10,23 / 9,74–9,91 / 10,76–10,88 |
| MTPLX na mesma janela, 1K / 8K / 32K | 75,48 / 80,03 / 75,88 | — |
| TTFT 8K / 32K (MTPLX 7,01 / 37,94) | 8,80 / 36,56 s | 8,51 / 33,42 s |
| prefill 8K, encadeado / serial (6 rodadas ABBA) | 1 | 0,999 (desligado por padrão) |

## 6. Desvios

- **Recorder:** os dois métodos novos são aditivos (posse permitida). Não precisei tocar em `backend/src/lib.rs`: o tipo novo é usado pelo caminho `backend::recorder::UncommittedCommandBuffer`.
- **Controlador adaptativo:** quando o draft do passo n+1 é encadeado, o controlador escolhe `k` antes de observar o passo n (atraso de um passo). A saída greedy não muda; as profundidades escolhidas podem mudar em casos de empate.
- **Pareado:** blocos de 5 passos em vez da alternância passo a passo da IDXo. O benefício cai no passo seguinte ao encadeamento, e o ciclo precisa ficar fora de fase com a sonda.
- **Servidor:** só uma rodada alternada (N=6 por lado), numa janela abaixo da r2 da IDXo.
- **Bateria:** as passadas de `v9_bench`/`v11b`/`v14` do base precisaram dos prompts do bench copiados para `/tmp/idxp/basesrc` (não estão no `git archive`).

## 7. O que falta

1. **1K ≥ 100 / ≥ 103:**
   - O passo é limitado pela GPU. O que resta é trabalho de GPU: verify k=1 ≈ 1,13× decode M=1 (união de experts do MoE +1,1 ms, inerente; router +0,08 ms de saldo; checkpoint GDN); draft ~1,0 ms.
   - Também: aceitação (1,7–1,8 tokens/passo com nonce).
   - Uma janela a ~1,26 GHz deve ficar perto de 100 (ganho medido de ~1,5% sobre os 98,4 da IDXo), mas não foi confirmada aqui.
2. **TTFT 8K ≤ MTPLX:**
   - Exige ~15% a menos de GPU no prefill do tronco: moe.gate_up 20,5%, gdn.in_proj 16,7%, moe.down 10,2%, sparse_attn 8,5% (kernel escalar, ~10 ms por camada por chunk).
   - Precisa de uma fatia de kernels (atenção esparsa de prefill bit a bit com mais blocos por barreira; shared expert com gate+up+SiLU fundidos).
3. **Prefill encadeado:** testar numa janela fria (≥ 1,3 GHz), onde a GPU não está limitada por potência; hoje desligado.
4. Pendências antigas do owner: `v14_verify` (d) e ratchet V14/V9 dependem da janela.
