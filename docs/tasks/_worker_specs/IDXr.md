# Worker IDXr — prefill experimental fora do bit a bit: bf16 no MoE, scan GDN bloqueado, chunk 2048

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, `docs/tasks/_runner/DECISIONS.md` (lote de 2026-12-17, item 1, e decisões sobre a IDXv), `docs/reference/kernel-conventions.md`, `docs/reference/numeric-conventions.md`, `docs/reference/rust-perf-conventions.md` e os relatórios `docs/tasks/_worker_reports/IDXn.md`, `IDXq.md`, `IDXv.md`, `IDXv2.md`. Base: commit `7353043` (tag `judge-IDXv2`).

## Situação
- Janela fria da IDXq (~1370 MHz): TTFT 8K nosso 7,46 s (PIPE) contra MTPLX 6,15 s; 32K 30,5 s contra 34,8 s. Na diferença em 8K, o MoE responde por ~57%, o GDN por ~35% e o hc por ~8%. Os kernels bit a bit só têm ~2–4% de folga.
- PIPE ligado por padrão desde a IDXv. Pico de memória após 32K (IDXv, `footprint`, fase acumulada 1K→8K→32K): chunk 1024 17,41 GB · 2048 7,13 GB · 4096 9,74–9,80 GB.

## Alvo
TTFT 8K ≤ MTPLX na mesma janela (ou o máximo possível), sem perder 32K, com ganho combinado ≥ ~5% (decisão: arquivar se < ~5% ou se 1K/código perderem a E1(b) estrita).

## Alavancas (nesta ordem, cada uma atrás de flag própria `LLMH_IDXR_*`, padrão desligado até o A/B)
1. **Ativações bf16 no MoE do prefill** (entrada/saída intermediária dos experts em bf16 com acumulação f32).
2. **Scan GDN bloqueado** (chunked/blocked scan no prefill em vez do sequencial por token).
3. **Chunk 2048** medido contra o M=1 (referência da E1(b) em contexto longo).

## Paridade (regras do item 1)
- Teacher-forced por camada: cada alavanca não pode ficar mais longe do oráculo f64 (crate `model`) que o caminho atual; registre rel_l2/ULP por camada para atual × novo.
- E1(b) estrita em 1K e no prompt de código; `E1B_ACCEPTED_DIVERGENCE` inalterada em 8K/32K (não afrouxe; se precisar mudar, pare e `ask`).
- Com as flags desligadas, hashes intactos: `idxk_spec_identity` `f3fdf74321a79fb7`, legado `56e71f8c2d52a7a1`, `idxj_verify_identity` `f33bb1fa13d4e76b`. Com flags ligadas, hashes novos são esperados; registre-os.
- Mudança de chunk mexe em `V15.spec.tokens_per_step_thinking`: re-baseline explícito, proposto em `ratchet_pending/IDXr.json`.

## Medição
- A/B na mesma janela, servidor alternado, N ≥ 5 por braço, controle A/A ≤ 1% (se o clock oscilar, normalize por ciclos como na IDXv e grave o CSV por requisição), `pmset` e `bench/tools/gpufreq.py` gravados. TTFT 8K e 32K, decode 1K/8K (não pode regredir; use `bench/tools/ab_v14d.py` se mexer no verify). MTPLX na mesma janela para o TTFT 8K (`/tmp/mtplx-clean-v2`, só leitura; servidor dele subido manualmente, nunca junto com o nosso).
- Memória no protocolo da V16a (`footprint`), mesma fase para todos os braços.
- Proponha o padrão de cada flag no relatório; não ligue por padrão sem o A/B e a paridade passarem.

## Posse de arquivos
Você é o único worker de GPU. Seus: `prefill.rs`, kernels de prefill (MoE/GDN), `metal_engine.rs` no laço de prefill, testes novos `tests/idxr_*`. Não toque em `docs/benchmarks/ratchet.json`, `docs/reference/`, `AGENTS.md`.

## Gate próprio
Gates do TIDX-COMMON sob `lockf`, em AC; `python3 docs/tasks/_runner/ratchet.py check`; não regrave `bench_V*.json` em janela < 1,2 GHz. Relatório `docs/tasks/_worker_reports/IDXr.md`, doc `docs/benchmarks/2026-12-18-idxr-prefill.md`, métricas `ratchet_pending/IDXr.json`, brutos em `/tmp/idxr/`. Porta 8123. Sem commit, push ou deploy. Se uma alavanca for arquivada, retenha o código em `docs/tasks/TASK-003-artifacts/idxr_discarded/`.
