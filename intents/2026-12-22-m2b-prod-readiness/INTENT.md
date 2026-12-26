---
kind: intent
id: LH-I001
title: "M2b — sessões reais do pi prontas para prod"
state: done            # open | aligning | active | done | dropped
priority: 1
requested_at: 2026-12-22
source: "handoff M2b / prod readiness do owner, chat de 2026-12-22"
milestones:
  - id: M2b
    title: "pronto para prod"
    specs: [LH-I001-S01, LH-I001-S05, LH-I001-S02, LH-I001-S03, LH-I001-S04]
updated: 2026-12-26
---

# LH-I001 — M2b: sessões reais do pi prontas para prod

> Leia junto [`docs/INTENT.md`](../../docs/INTENT.md) (direção, merge, `pause`, segredos),
> [`intents/README.md`](../README.md) e o loop `llmh-perf-loop`.

## Objetivo

Fazer sessões reais do pi funcionarem com boa performance, de 3 a 8 ao mesmo tempo se as
métricas permitirem, até ficar pronto para prod. *(handoff, "Objetivo")*

O alvo são as sessões reais do pi com agentes locais de verdade, que têm contexto bem maior;
o 8x8k é só o bench inicial. *(owner, 2026-12-22)*

## Para quem

O owner, usando o pi com a LLM local (`serve` do llm-homelab) no dia a dia.

## Contexto (do handoff; números medidos pelo agente local do owner)

- **Feito e no `main`:** observabilidade no `/metrics` (P0); admissão sem fallback serial
  silencioso, 400 estruturado para prompt acima do cap, 429 sob saturação, `max_tokens`
  cortado ao que cabe (P1, R1/R1.1); split-K GQA para caps acima de 2048 e prefill
  intercalado com cache (P2, E2, E3); preempt por swap atrás de flag e erro explícito na
  falta de página do `paged_kv` (E1/C mínimo).
- **Medido:** 4x8192 caiu de 52,8 s para 28,1–39,3 s de parede (−25 a −47%), 3 repetições;
  8x2k 8/8 ok em 15,7 s; 4x2k sem regressão; 31,5k e 40,5k tokens ok em cap 65536 (smokes
  manuais); quality 5/5; sessão 8192 com 8 turnos: 7/8 ok, TTFT quente 1,4–1,9 s, decode
  89,8–100 tok/s, turno 8 vazio.
- **Onde dói:** decode por slot em batch ~40 tok/s (82 sozinho); 8x8k completa, mas com
  TTFT máximo de 86,7 s e 8,1 GB de swap (com a flag de preempt: 150,9 s e 5,7 GB).
- **Achados de 2026-12-22 (tarefa M2b, ainda não medidos no Mac):** o KV paginado hoje é só
  cópia, e o cache contíguo continua reservado em slots × cap; 8 × 16384 dá ~2,6 GB de KV,
  o que não explica 8 GB de swap; suspeitos: prefix cache (6144 MB no `serve.ts`),
  workspace de prefill e os ~20 GB de pesos. O preempt responde 429 tarde, depois do swap
  subir. O turno 8 vazio pode ser um erro no meio do stream que o bench ignora. O runner do
  Mac ficou com 72% de swap depois do último job.

### Work merged outside the Duet track (main 75d99c4, 2026-12-25/26)

A 10-iteration `llmh` perf-loop was completed and merged onto `main` ([report](../../docs/benchmarks/2026-12-25-llmh-perf-loop.md)): `LLMH_BATCH_MTP` and `LLMH_BATCH_DRAIN_SPEC` promoted default-on, multi-turn history cache, dynamic `SpecCkptTape`, AMX `rows=4..8` optimizations, `splitk_r2` up to 65k, and opt-in `LLMH_BATCH_COALESCE_MS`. Measured gains: 4-agent parallel wave `497.0 -> 318.5 s` (`-35.9%`, `-28.9%` vs `mtplx 3.1.0`), `spec_engine_batch_mtp_parity_e2e` `110.4 -> 192.5 agg tok/s`, coding-agent 8k warm TTFT `1.39-1.56 s` (`91.5-94.2%` hit), and quality `5/5`. The 5 earlier `batch8x8k` S05 sweep runs on `a71c5bf` predate these changes and must be re-baselined on current `main`.

## Targets and the real session scenario (from S01; targets confirmed by the owner, 2026-12-22)

The S01 report has the baseline of `main` on the runner, the target table (each target
next to its reference and, where the hardware sets a limit, the reason) and the `pi-real`
scenario: [`docs/benchmarks/2026-12-22-m2b-s01-baseline.md`](../../docs/benchmarks/2026-12-22-m2b-s01-baseline.md).
In short:

- **Real sessions (`pi-real`):** 3 sessions at once as the gate and 8 as the stretch, each
  growing from 8K to 64K (74K stretch) with +800 tokens per turn and a warm prefix cache.
- **Targets:** single-session decode >= 96 tok/s (0.95 x MTPLX); cold prefill >= 1,150
  tok/s at 8K and >= 900 tok/s at 44K; warm TTFT <= 1.0 s for +1K tokens; >= 40 tok/s per
  slot at 3 slots; 8x8k <= 80 s (80K prompt tokens at the reference prefill rate is about
  70 s, the hardware floor); no swap growth with 3 x 64K sessions; 0 OOM and 0 stream errors.
- **What the baseline showed:** the 8x8k wall (median 178 s) is 98% prefill at about
  450 tok/s, not KV memory (the batch pool is 3.1 GB); the empty turn 8 was a correct 400
  above the bench's cap of 16,384.

## Critérios de pronto

- [x] Sessões reais do pi com agentes locais (o cenário de sessão real definido na S01)
      estáveis: nenhum 400 indevido, sem OOM, sem swap descontrolado, TTFT e decode dentro
      da tabela de metas. *(S02, S03, S04 — estável em `9462ec6` com 0 erros, 0 OOM,
      swap −8 MB e −5.5 GB de footprint; gaps de velocidade registrados no relatório final)*
- [x] Tabela de metas o mais perto possível dos benchmarks de referência que já estão no
      repo; cada limite que o hardware impõe fica escrito com o motivo. *(S01; owner,
      2026-12-22)*
- [x] 8x8k e 44k como benches de regressão: não pioram, e o limite de sessões fica
      documentado e aplicado pelo orçamento. *(S04; ver [relatório final](../../docs/benchmarks/2026-12-26-m2b-s04-final.md))*
- [x] Gates do AGENTS.md verdes: session 8192 e 32768, quality, 20-task
      (`bench/run_llmh.py`), greenfield (`scripts/greenfield_visual.py`), `scripts/ab_ttft.py`
      e telemetria do `/metrics`. *(S04; 4/4 verdes em `5629907`)*
- [x] C estrutural: KV paginado sob demanda e preempt/retract ligado ao orçamento global de
      KV, não só à flag de swap. *(S02; `BC-1` run `51951858988` verde)*
- [x] Causa do turno 8 vazio conhecida e corrigida ou documentada. *(S01; documented in [the S01 baseline](../../docs/benchmarks/2026-12-22-m2b-s01-baseline.md))*

## Gates

| Gate | Comando ou job | Onde | Limite |
|---|---|---|---|
| Testes de lib do engine | `engine (Mac GPU)` | mac | todos passam |
| A/B de bench | `llmh bench (Mac GPU)` (entra com S01) | mac | regra de cada SPEC, 3 repetições |
| Gates do AGENTS.md | ver S04 | mac | todos verdes |
| fmt, clippy, testes sem GPU | CI do PR | cloud | verdes |

## Restrições

- Loop `llmh-perf-loop` completo (instrumentar → analisar → hipóteses nossas e das
  referências, com condição e teste → priorizar → spec → judge → executar → medir A/B 3x →
  judge → decidir), sem pular etapa; tudo novo atrás de flag `LLMH_*`; sem
  regressão nos cenários que já passam (4x2k, 8x2k, 4x8k, quality).
- GPU com um dono só (`lockf -k /tmp/llmh-pack.lock`), um `serve` por vez, no AC; nada de
  processo órfão depois do bench.
- 0 warnings, sem `#[allow]` ou skip para passar; resolver a causa.
- Artefatos e logs sem o caminho da home do Mac (trocar por `~`), sem IP, hostname ou porta
  do homelab.

## Não-objetivos

- Backend CUDA ou Colab (outro trabalho, PR #4/#8/#10).
- Mudar o modelo, o pack ou o formato dos pesos.

## Suposições

- O runner `llmh-gpu` mede de forma comparável ao uso manual, se o estado inicial (swap,
  outros processos) for registrado e igual entre A e B.
- Os números do handoff valem como baseline até a S01 medir de novo no runner.

## Perguntas abertas

| # | Pergunta | Bloqueante | Resposta |
|---|---|---|---|
| 1 | Que números contam como aceitável? | sim | Os dos relatórios de métricas do repo, o mais perto possível dos benchmarks das engines de referência, pelo processo da skill; limitação de hardware escrita com o motivo. *(owner, 2026-12-22, chat)* → tabela de metas na S01 |
| 2 | 8 sessões de 8k é meta firme? | sim | Não: o 8x8k é só o bench inicial; o alvo são sessões reais do pi com agentes locais e contexto bem maior. *(owner, 2026-12-22, chat)* → cenário de sessão real na S01 |
| 3 | DRAFT = lista de tarefas da SPEC com critério de aceite. É isso? | não | — |

## SPECs

| SPEC | Título | Estado | Depende de |
|---|---|---|---|
| [LH-I001-S01](S01-medir-antes.spec.md) | Medir antes de mexer (bench no runner, erros e picos, baseline, metas, sessão real) | done ([#14](https://github.com/EduardoShibukawa/llm-homelab/pull/14), [#19](https://github.com/EduardoShibukawa/llm-homelab/pull/19), [#20](https://github.com/EduardoShibukawa/llm-homelab/pull/20): baseline report, targets confirmed by the owner) | — |
| [LH-I001-S05](S05-concurrent-prefill.spec.md) | Prefill throughput when several sessions start at once (added from the S01 numbers) | done (`BC-1` run `51951862849`; adaptive chunk demoted to `off` after 6.4× regression on `pi-real3`) | S01 |
| [LH-I001-S02](S02-kv-sob-demanda.spec.md) | One KV budget: on-demand paged KV and a preempt that requeues | done (`BC-1` run `51951858988`; −32% to −76% `phys_footprint_mb` across all S04 scenarios) | S01 |
| [LH-I001-S03](S03-prefix-cache-no-orcamento.spec.md) | Prefix cache inside the KV budget, sharing pages instead of copying them | done (`BC-1` run `51951866501`; promoted with `LLMH_KV_ONDEMAND=1`) | S02 |
| [LH-I001-S04](S04-ab-final-e-gates.spec.md) | Real pi sessions: final A/B, the AGENTS.md gates and the decision | done ([report](../../docs/benchmarks/2026-12-26-m2b-s04-final.md)) | S02, S03, S05 |

## Decisions (LH-I001)

LLMH_KV_ONDEMAND: promoted
LLMH_TRUNK_KV_FOLLOWS_BATCH: promoted
LLMH_PREFIX_PAGES: promoted
LLMH_PREFILL_ADAPTIVE_CHUNK: off (6.4x interleaved prefill regression on pi-real3; restore/store timing polluted ms_per_token_ema)
Session limit: 4 sessions at 64K
M2b decision: gap
Report: [`docs/benchmarks/2026-12-26-m2b-s04-final.md`](../../docs/benchmarks/2026-12-26-m2b-s04-final.md)
