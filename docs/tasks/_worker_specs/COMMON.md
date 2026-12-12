# Preâmbulo comum para workers (PI/NVIDIA) — MVP engine Qwen4

Você é um worker de implementação. Responda/documente em português; código e comentários técnicos em inglês são ok.

## Regras
1. A especificação autoritativa da sua fatia é o plano do juiz: `/Users/shibuka/Projetos/llm-homelab/docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`.
   Leia ANTES de escrever código: a seção "Convenções comuns a todas as fatias" (≈ linhas 97-107), a sua fatia (indicada na tarefa) e a tabela da seção 3 "Detalhes arquiteturais críticos" para a sua fatia.
2. Edite SOMENTE os arquivos listados como editáveis na sua fatia. Outros workers editam outros arquivos ao mesmo tempo no mesmo diretório. Se o build falhar por causa de arquivos que não são seus, espere 2-3 min e tente de novo (até 5 vezes); não "conserte" arquivos alheios.
3. O repo é **git local** (sem remoto). Use git **só para leitura** (`git log`, `git diff`, `git show <commit>:<arquivo>`, `git diff pre-<FATIA>`) para ver o código anterior e o que você mudou. NÃO faça commit, reset, checkout, stash, rebase ou clean — o coordenador/driver faz os commits (checkpoint `pre-<FATIA>` antes de você começar; commit `<FATIA> PASS` após o juiz). Não apague nada fora dos seus arquivos. Nunca `cargo clean`. Não toque `/Users/shibuka/Projetos/mtplx` (read-only).
4. Qualquer comando que toque o pack (`~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed`) ou carregue MLX é prefixado com `lockf -k /tmp/llmh-pack.lock` e testes Rust sempre com `--release`.
5. Rode os comandos do "Gate" da fatia. Só reporte sucesso se TODOS passarem; cole a saída relevante (últimas linhas) no relatório final. Se algo falhar e você não conseguir resolver, reporte a falha honestamente com a saída — não finja sucesso, não relaxe limiares, não altere testes para passar.
6. Quando acabar, escreva um relatório curto em `/Users/shibuka/Projetos/llm-homelab/docs/tasks/_worker_reports/<FATIA>.md` (arquivos criados/alterados, comandos rodados, saídas dos gates, números medidos, desvios/dúvidas) e termine a sessão. Não há Orca: o relatório é o seu `worker_done`. Se existir `docs/tasks/_judge_reports/<FATIA>.md` com VERDICT: FAIL, você é uma rodada de correção: leia-o e corrija TODOS os itens apontados antes de reportar (atualize o relatório com uma seção "Rodada de correção").
7. Cuide da qualidade: testes reais, sem stubs que fingem passar, sem `unwrap` em caminhos de erro de usuário, `cargo test --workspace` verde (sem `--ignored`) ao final.

8. Ambiente: `/tmp/mtplx-clean-v2` é a extração limpa de `mtplx@3e6782b2` (use-a no lugar de `/tmp/mtplx-clean` citado no plano). Dumps v2 em `~/.cache/llm-homelab/dumps/v2/{P1,P2,P3}` + `docs/tasks/TASK-002-artifacts/dumps/v2/CAPTURE_MANIFEST.json`.
9. Trabalhe de forma autônoma até concluir o gate; não pare para pedir confirmação.

10. Precisão do MLX (vale para S3d/S4c/S5a/S5b): ver seção "CAUSA RAIZ CONFIRMADA" em `_worker_specs/S3b.md` — no prefill (qmm) o MLX desquantiza pesos para bf16; no decode (qmv) em float. Reuse a implementação de `Bf16Emu` criada por S3b/S4b.

11. Precisão MLX: a receita autoritativa é `docs/reference/mlx-0.32.2-quantized-dispatch.md` (validada bit-a-bit). Ela prevalece sobre notas anteriores (inclusive item 10).

12. **Ratchet (Emenda E2):** antes de reportar sucesso rode `python3 docs/tasks/_runner/ratchet.py check`. Qualquer REGRESSION = gate falho (nunca piorar). Se a sua fatia cria métricas novas (ex.: tok/s, greedy, KL vs oráculo), adicione-as a `docs/benchmarks/ratchet.json` com direction/best iniciais medidos e documente.

13. **Ratchet por máquina (E2.1/E2.2):** toda métrica bloqueia só contra o best desta máquina; o global é informativo. Métricas de desempenho (nome com `tok_s|gbps|_us|startup|rss|seconds`) devem ser medidas na tomada (AC).
