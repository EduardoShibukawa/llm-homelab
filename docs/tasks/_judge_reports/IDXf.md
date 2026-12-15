# IDXf — Veredito do juiz (rodada de correção)

Modelo juiz: nvidia/minimaxai/minimax-m3.1-flash (execução manual do coordenador; juiz automatizado travou em git diff grande)

## Comandos rodados

- `cd engine && cargo test --workspace` → exit 0 (79 suítes ok, 280 passed, 0 failed, 68 ignored; sampler chi-square ~2 min).
- `python3 docs/tasks/_runner/ratchet.py check` → RATCHET FAIL: `V9.metal.peak_rss_gb`, `V9.metal.startup_s` (V12.batch_vs_decode_state_over_mlx_floor é informational).
- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxb_sparse -- --nocapture` → PASS, rel_l2 3,633e-3 (teto), pooling 3,987e-6.
- `lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test idxc_plan -- --ignored --nocapture --test-threads=1` → PASS, 946 dispatches, unfused bit-exato (bit_diffs=0), fused rel_l2 2,865e-7, top1 220 igual.

## Tabela de critérios

| Critério | Meta | Medido | Estado |
|---|---|---|---|
| dispatches/token | < 500 | 946 (tentativa 486 → rel_l2 6,081e-2 FAIL; 606 → 2,065e-2 FAIL) | FALHA |
| decode 1K tok/s | >= 100 | 95,94 (depth 2, indexer) | FALHA |
| decode 8K tok/s | >= 95/100 | 47,52 (fallback AR) | FALHA |
| MTP em 8K/32K | ativo | fallback AR (cache denso 2048 estoura) | FALHA |
| k_index otimizado | score BF16 + sparse 2-pass + GQA | score BF16 bit-exato; sparse 2-pass rel_l2 ~1,2e-6; GQA sem ganho | PASS |
| idxb_sparse | rel_l2 <= 3,633e-3 | 3,633e-3 | PASS |
| idxc_plan | bit-exato + fused < 2e-2 | unfused bit_diffs=0; fused 2,865e-7 | PASS |
| cargo test --workspace | 0 falhas | 79 suítes ok, 0 falhas | PASS |
| ratchet check | OK | FAIL (RSS 0,282 vs 0,265 GB; startup 0,058 vs 0,051 s) | FALHA |

## Problemas encontrados

1. **Dispatches não atingem <500** (severidade alta). As fusões profundas (486 dispatches) quebram paridade (rel_l2 6,081e-2 > 2e-2). Piso validado com paridade: 946 dispatches. Bloqueio: fusões MoE/HC são profile-guided e regredem paridade.
2. **Decode 1K abaixo de 100 tok/s** (severidade alta). 95,94 tok/s com indexer + MTP depth 2. Meta de 100 não atingida.
3. **Decode 8K muito abaixo da meta** (severidade alta). 47,52 tok/s (meta 95/100). MTP desligado em 8K/32K (fallback AR esparso). Requer portar indexer para cabeça MTP e verify esparso.
4. **MTP não funciona em contexto longo** (severidade alta). Cache denso da cabeça MTP limitado a 2048 tokens; especulação desliga graciosamente acima. Trabalho de portar indexer para MTP e verify não feito.
5. **Regressão de ratchet** (severidade média). `V9.metal.peak_rss_gb` (0,282 vs 0,265 GB) e `V9.metal.startup_s` (0,058 vs 0,051 s) regrediram. Provável causa: código adicional da rodada de correção aumentou binário/RSS. `ratchet.json` não foi alterado.

## Pontos positivos

- Gates mecânicos de paridade passam (idxb_sparse, idxc_plan bit-exato).
- Otimizações de k_index (score BF16, sparse 2-pass, topk REG_CAP 8→32) mantêm paridade e reduzem custo (~10× em sparse).
- Degradação graciosa do MTP evita crash em 8K/32K (antes estourava em prefill).
- V9 E2E passa (66,72 tok/s decode, 67,12 prefill).
- 79 suítes de teste passam.

## Conclusão

A fatia IDXf não atingiu as metas de performance stretch (<500 dispatches, >=100 tok/s em 1K/8K, MTP em contexto longo) nem manteve o ratchet limpo. O piso real foi medido e documentado. Escalação recomendada: dividir em fatias menores (fusão MoE/HC, portar indexer para MTP/verify, otimizar RSS/startup).

VERDICT: FAIL
