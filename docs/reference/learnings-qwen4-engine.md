# Learnings — Qwen4 no engine próprio

Registro curto de aprendizados de uso real (feedback loop). Não é spec.

## Como registrar
- Data + contexto (modelo/pack, backend cpu/metal, prompt/tarefa)
- O que aconteceu (bom/ruim, número se houver)
- Ação/hipótese

## Entradas
- 2026-12-18 — Setup: `serve` (Rust) sobe em `LLMH_BIND=127.0.0.1:8011` com `/v1/models` e `/v1/chat/completions` compatível; provider `llmh` configurado no pi. Smoke OK (respondeu, mas limite de 8 tokens caiu em reasoning_content — ajustar `max_tokens`/thinking ao testar).
- 2026-12-18 — Modelo: base `Qwen4-35B-A3B` (MTPLX pack) como padrão de paridade/métrica. Swift-Qwen4-35B-A3B é candidato a perfil “executor rápido” (mesma arquitetura/MTP/template), não substituir base para tarefas complexas.
- 2026-12-18 — Estratégia: rodar Qwen4 no nosso engine primeiro, coletar feedback; só depois generalizar loader/profile para outros modelos (HF FP8/base) via importador HF→pack.
- 2026-12-18 — Pi+nosso engine: sem `LLMH_QSA_INDEXER=1` o serve sobe com contexto 2048 (DENSE_CONTEXT) e o pi falha com "prompt tokens (6418) + max_tokens (256) exceeds context limit 2048". Com `LLMH_QSA_INDEXER=1` o serve sobe (32k) e responde. Aprendizado: default de serve local deve habilitar indexer (ou documentar) para uso com agentes.
- 2026-12-18 — Pi tool-use via nosso serve: curl simples e `pi -p` texto ok; mas sessão agent pi com ferramentas falhou com "generation ended inside an incomplete tool-call block". Indica gap de compatibilidade tool-calling/streaming no server para loop de agente. Próximo: testar com tool calling desabilitado/mais simples e inspecionar formato de resposta.
- 2026-12-18 — Tool-calling truncado: pi agent com tools falhava com "generation ended inside an incomplete tool-call block" quando max_tokens era 256. Fix: server sobe mínimo para 4096 quando request tem tools. Aprendizado: default de max_tokens baixo quebra agent loop; tool-use precisa orçamento de saída maior.
- 2026-12-18 — Reinício do serve derruba worker ativo. Ao ajustar server, reiniciar só em janela sem worker ou relançar worker em seguida.
- 2026-12-18 — Worker pi truncando: mesmo com 4096 max_tokens, respostas longas com raciocínio + tool calls truncam. Mitigar: instruções curtas/"edite direto, sem explicar", aumentar limite quando tools, ou quebrar tarefa em passos menores.
- 2026-12-18 — Benchmark nosso serve (metal, QSA 32k, mtp_depth=2, pack MTPLX): 52.12 tok/s (128 completion tokens, 39 prompt, 2.456s, 1 req). MTPLX:8010 não respondeu no check (não rodando). Próximo: subir MTPLX e comparar mesmo prompt/config.
- 2026-12-18 — hf2pack: merge+rename raw ok, classificador de pesos quantizáveis adicionado. Falta: dequant FP8/BF16 + quant q4/q8 + teste com modelo HF real (Qwen4).
- 2026-12-18 — Métricas pi (agentsview): sessões qwen4-mtplx recentes ~8-24 tok/s end-to-end (inclui thinking/tools/turnos), muito abaixo do 53 tok/s puro medido por curl. Indica overhead grande no loop de agente (tool roundtrips, contexto grande). Medir separado: geração pura vs sessão agente.
- 2026-12-18 — Bench framework (run_decode.py) no llmh 8011, 1k ctx, 1 run no-warmup: decode 95.41 tok/s, TTFT 7.39s, 64 completion tokens. Rodar com --runs 3 --warmup 1 para número estável e comparar com MTPLX no mesmo script.
- 2026-12-18 — Bench tasks reais (bench/run_llmh.py, 20 tasks, 1 sample, temp 0.2) no llmh serve 8011: 20/20 pass, 41.06 tok/s, avg_out 327 tok. Script adaptado do run_llama.py para endpoint OpenAI/usage do nosso server.
- 2026-12-18 — Tentativa benchmark comparativo MTPLX: mtplx serve subiu na 8010 mas carregou `mtplx-qwen38-27b-optimized-speed` (default), não o Qwen4-35B-A3B; host sob pressão de memória (swap ~5.6GB). Comparação inválida. Para comparar: rodar mtplx com o mesmo modelo Qwen4-35B-A3B e mesmo prompt, em janela sem outro serve ocupando GPU.
- 2026-12-18 — MTPLX benchmark bloqueado: mtplx v2.13.3 venv (mlx_lm) falhou com "Model type qwen4_moe not supported" ao carregar o pack Qwen4-35B-A3B-MTPLX-Bare-Speed. Sem comparação lado a lado no mesmo host por esse caminho.
- 2026-12-18 — Teto max_tokens: default 256 quebrava reasoning xhigh (modelo gastava budget pensando e dava length). MTPLX usa remaining_context. Fix: default=max(context_limit) e engine_thread clampa ao disponível. Sem teto artificial baixo.
- 2026-12-18 — Comparativo mesmo modelo (Qwen4-35B-A3B-MTPLX-Bare-Speed, 1k, run_decode.py, 1 run no-warmup): MTPLX (repo /Users/shibuka/Projetos/MTPLX, porta 8010) decode 70.77 tok/s, TTFT 0.995s. llmh (porta 8011, QSA 32k, mtp_depth=2) decode 53.32 tok/s, TTFT 2.4-7.4s. Gap: decode ~25% menor no llmh, TTFT bem maior no llmh. Investigar prefill/TTFT e decode path.
- 2026-12-18 — Bench 1k com warmup (3 runs, run_decode.py): decode 104-112 tok/s (mediana 110.65), TTFT warm 0.96-1.03s; primeiro run TTFT 8.69s. Steady-state decode melhor que medição anterior sem warmup; TTFT warm próximo do MTPLX (0.995s) mas cold alto. Comparar com MTPLX em mesmas condições (warmup/runs).
- 2026-12-18 — Comparativo JUSTO warmup (1k, 3 runs, mesmo modelo Qwen4-35B-A3B-MTPLX-Bare-Speed): llmh median decode 110.65 tok/s TTFT warm 0.97s (cold 8.69s). MTPLX median decode 61.85 tok/s TTFT warm 0.92s. Steady-state llmh melhor no decode; TTFT warm similar; TTFT cold pior no llmh. Repetir em 8k/32k.
- 2026-12-18 — Teste PREFILL_CHUNK=2048 (8k): TTFT 8.46s mediana, decode 94.23 tok/s (pior que default). Chunk maior não ajudou aqui.
- 2026-12-18 — Tasks reais comparativo (20 tasks, 1 sample, temp 0.2): llmh 20/20, 41.06 tok/s, avg_out 327. MTPLX 18/20, 84.89 tok/s, avg_out 543 (falhou n_queens,rle). MTPLX mais rápido por token mas gerou mais tokens; llmh mais preciso nesta amostra.
- 2026-12-18 — Tasks reais temp=0 (20 tasks): llmh 20/20, 89.52 tok/s, avg_out 379. MTPLX 20/20, 93.83 tok/s, avg_out 474. Qualidade igual; MTPLX ligeiramente mais rápido no total (gera mais tokens). Diferença de tokens gerados sugere diferença de template/sampling residual.
- 2026-12-18 — TTFT 8k breakdown: prefill_ms=7384ms (prompt 8090) ~ todo TTFT. Gargalo é prefill GPU, não host/decode.
- 2026-12-18 — Chunk 4096 (8k): TTFT 7.41s, decode 96.43 tok/s. Sem ganho vs default. Prefill 8k ~7.38s domina TTFT.
- 2026-12-18 — Toggle MTP depth: depth=1 -> 102.97 tok/s 1k; depth=2 -> 110.65 tok/s. Depth 2 melhor no decode.
- 2026-12-18 — Toggle MTP depth 3: 99.04 tok/s 1k (abaixo de depth 2). Melhor = depth 2.
- 2026-12-18 — Tasks temp=0 2 samples (40 tasks): llmh 40/40, 88.41 tok/s, avg_out 379. MTPLX 40/40, 87.58 tok/s, avg_out 494. llmh ligeiramente acima em tok/s; MTPLX gera mais tokens.
- 2026-12-18 — Toggle IDXP prefill pipe OFF (8k): TTFT 7.76s, decode 100.64 tok/s (pior TTFT que default 7.55s). Pipe ON ajuda.
- 2026-12-18 — Chunk 512 (8k): TTFT 8.64s, decode 99.59 tok/s. Pior que default 1024.
- 2026-12-18 — Chunk 8192 (8k, 1 chunk): TTFT 7.42s, decode 106.94 tok/s. Sem ganho claro.
- 2026-12-18 — Toggle IDXR_MOE_BF16=0 (8k): TTFT 7.95s, decode 92.06. Pior que default ON.
- 2026-12-18 — Warmup 1024 tokens: TTFT 8k 7.40s, decode 101.46. Sem ganho vs warmup 256.
- 2026-12-18 — Toggle GDN TG=2 (8k): 1a bateria 7.06s/95.83 (bom), confirmação 7.78s/100.58 (ruído). Inconsistente.
- 2026-12-18 — Toggle GDN TG=8 (8k): TTFT 7.55s, decode 100.90. Sem ganho.
