# Preâmbulo comum — fatias T-IDX pós-IDXf (IDXg, IDXh, IDXi)

Responda/documente em português; código e comentários técnicos em inglês são ok.

## Contexto obrigatório (leia antes de codar)
- `docs/handoff/opus-idx-context.md` — estado, achados e restrições da trilha.
- `docs/tasks/_worker_reports/IDXf.md`, `docs/tasks/_worker_reports/IDXf-ratchet.md`, `docs/tasks/_judge_reports/IDXf.md`.
- `docs/benchmarks/2026-12-14-idxf-mtp-indexer-perf.md` (protocolo, perfis de kernel, números).
- `docs/specs/SPEC-003-context-long-and-perf.md`.

## Métricas-alvo da trilha (você é dono só das que a sua fatia lista)
dispatches/token < 500 · decode 1K ≥ 100 tok/s · decode 8K ≥ 95 tok/s · MTP ativo em 8K/32K · ratchet sem regressão nova.

## Regras
1. **Workspace compartilhado**: outras fatias editam o MESMO diretório ao mesmo tempo. Edite só os arquivos da sua fatia (lista "Posse de arquivos" na spec). Precisa mudar arquivo de outra fatia? Use `ask` antes. Se o build quebrar por arquivo alheio em edição, espere 2–3 min e tente de novo (até 5×); não conserte arquivo alheio. Use edições pontuais (nunca reescreva um arquivo inteiro). **Não faça commit, reset, checkout, rebase, stash, clean**; o coordenador integra. Nunca `cargo clean`. Sem push/deploy. Logs/JSONs temporários: use `/tmp/<fatia>-*`.
2. **GPU/pack**: todo comando que toca GPU ou o pack é prefixado com `lockf -k /tmp/llmh-pack.lock`, testes Rust com `--release`, prefill serial `--test-threads=1`, máquina em AC (`pmset -g batt` mostra "AC Power"), nenhum outro processo de GPU seu rodando. Outros workers compartilham a GPU pelo mesmo lock: segure o lock só pelo tempo do comando.
   - **Guardas obrigatórias de energia**: `bench/decode_bench/run_decode.py` aborta antes de medir se `pmset -g batt` não contiver `AC Power`. Os testes de tempo (`v9_bench`, `v11b_fused`, `v14_verify`, `v15_spec`, `idxg_long_mtp`) chamam o helper comum `gpu::harness::bench_guard()` antes de abrir o pack; uma saída em bateria aborta com erro claro. `LLMH_ALLOW_BATTERY=1` é uma exceção exclusiva de depuração: permite a execução, mas o JSON de bench marca `power: "Battery Power"` e `valid: false`; esses números não são evidência de benchmark.
   - **Metadados de bench**: o JSON registra `power` e `valid`. Se o chamador definir `LLMH_BENCH_GPU_MHZ`, o helper Rust também copia o clock para `gpu_mhz`; o Rust não amostra IOReport. O cliente `run_decode.py` amostra `bench/tools/gpufreq.py` durante as requisições medidas e registra `gpu_mhz_active_mean` (média ponderada pela fração ativa), `gpu_active_frac`, `started_at`, `ended_at`, `git_rev_parse_head`, `hostname`, `pack_lock_held`, `pack_lock_held_by_process` e os PIDs detentores do lock. Se o amostrador não estiver disponível, os dois campos de clock ficam `null` e há um aviso, sem abortar o benchmark.
3. Pack: `LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned`.
4. **Medição de decode** (protocolo único, juízes usam o mesmo): servidor release
   `lockf -k /tmp/llmh-pack.lock env LLMH_BACKEND=metal LLMH_QSA_INDEXER=1 LLMH_KV_CAP=32768 LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned LLMH_BIND=127.0.0.1:<porta> ./engine/target/release/serve`
   e cliente `python3 bench/decode_bench/run_decode.py --port <porta> --ctx 1k 8k 32k --runs 3 --warmup 1 --out <json>`. Reporte mediana N=3 e os 3 valores. Use uma porta própria (IDXg 8111, IDXh 8112, IDXi 8113). Mate o servidor ao terminar.
   - **V14 critério (d)** (decisão do owner 2026-12-17, IDXv item 3): o bloqueio é a razão novo/base de `V14.verify3_over_decode1_paired` na mesma janela, medida com `python3 bench/tools/ab_v14d.py --base <commit>` (da raiz, em AC, sem outro processo de GPU seu). O script extrai o base por `git archive` em `/tmp/idxv2/ab_v14d/base_src`, sobrepõe o `tests/v14_verify.rs` atual (mesmo harness `v14_paired_probe`), compila com `CARGO_TARGET_DIR` próprio e roda, sob `lockf` durante a série inteira, ciclos palindrômicos novo, base, A/A, A/A, base, novo (um processo novo por amostra; `--cycles 4` → N=8 por braço; A/A = cópia idêntica do binário novo). Ele grava `ab_v14d.json` com a razão, o A/A, o clock (`gpufreq.py`) e o `pmset`. Passa com novo/base ≤ 1,01 e |A/A − 1| ≤ 1%. Saída 0 PASS, 1 FAIL, 2 INVALID (A/A fora, bateria). O teto 1,35 do `v14_verify` é só informativo (`criterion_d_ceiling_pass` no JSON).
5. **Paridade nunca é negociável**: não relaxe limiares, não altere testes para passar, não use `#[ignore]` para esconder falha. Gates existentes que continuam obrigatórios:
   - `cd engine && cargo test --workspace` → 0 falhas.
   - `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxb_sparse -- --nocapture` → rel_l2 ≤ 3,633e-3.
   - `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1` → unfused bit-exato, fused rel_l2 < 2e-2.
   - `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test v9_e2e -- --ignored --nocapture --test-threads=1` → PASS.
   - Testes de pack `--ignored` que cobrem o que você tocou (lição IDXh: `v11b_fused` P3 pegou o que `idxc_plan` não pegou). No mínimo: `v11b_fused`, `v13b_mtp`, `v14_verify`, `v15_spec`, `idxg_long_mtp` (sempre com `lockf`, `--release`, `--ignored`, `--test-threads=1`).
   - Especulação: saída greedy com MTP contra AR (depth 0), mesmo prompt — regra E1(b) da Emenda E9 (`docs/reviews/2026-12-13-emenda-e9-v15-spec.md`): exata, ou primeira divergência com margem AR ≤ 2 ULP bf16 (inclusive), determinística. Divergência > 2 ULP que já existe no checkpoint com a mesma config é documentada e escalada (não reprova a fatia); divergência nova reprova.
6. **Ratchet**: `python3 docs/tasks/_runner/ratchet.py check`. `V9.metal.peak_rss_gb` e `V9.metal.startup_s` já reprovam no checkpoint (pré-existente, A/B em IDXf-ratchet.md; aguarda decisão do owner). Para essas duas: não piore em relação ao checkpoint (RSS ≤ 0,284 GB; startup mediana N=3 ≤ 0,081 s). Qualquer OUTRA REGRESSION = gate falho. **Não edite `docs/benchmarks/ratchet.json`.** Métricas novas vão em `docs/tasks/TASK-003-artifacts/ratchet_pending/<FATIA>.json`.
7. Ruído: antes de concluir que algo ficou mais lento/rápido por < 3%, faça A/B alternado (modelo: `docs/tasks/_runner/ab_identical_code.sh`).
8. Se travar numa decisão que é do owner (mudar limiar, escopo, trade-off de qualidade), use `ask` do Orca e documente; não decida sozinho.
9. Entrega: relatório em `docs/tasks/_worker_reports/<FATIA>.md` com: arquivos alterados, comandos rodados com trechos de saída, números medidos (tabela antes/depois), desvios e o que falta. Atualize/crie um doc em `docs/benchmarks/` se mediu decode. Depois chame `worker_done` com um resumo de 5–10 linhas.
