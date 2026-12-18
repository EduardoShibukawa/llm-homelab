# JUDGE IDXr2


## Escopo e método

- Juiz: MiniMax M3.1 Flash. Revisão somente leitura; não usei GPU, `cargo`, Ollama ou modelos locais.
- Comparei as tags com o comando exigido:
  `git -C /Users/shibuka/Projetos/llm-homelab diff judge-IDXr judge-IDXr2 -- engine docs/tasks/_worker_specs/TIDX-COMMON.md`.
- Tags examinadas: `judge-IDXr` = `9496a462f500a4f03d23ba30eb6a4b4a3ecc6942`; `judge-IDXr2` = `b103266d5346d4a94386acd2a0d9052fc6906d71`.
- Espelhei os quatro arquivos do diff em `engine/`/`TIDX-COMMON.md` entre `/tmp/tidx-judge-r2` e `judge-IDXr2`: todos coincidem byte a byte. Também confirmei que a cópia contém o `bench_V15.json` final da tag.
- Brutos examinados em `/tmp/idxr2/`; spec: `docs/tasks/_worker_specs/IDXr2.md`; relatório: `docs/tasks/_worker_reports/IDXr2.md`.

## Item 1 — flags, precedência e escopo da mudança

**PASS.**

- `LLMH_IDXR_MOE_BF16` e `LLMH_IDXR_CHUNK` usam `on_env`, agora definido como `!matches!(..., Ok("0"))`: ausência da variável e qualquer valor diferente de `0` mantêm a alavanca ligada; somente `=0` (inclusive com espaços ao redor, por `trim`) desliga.
- `LLMH_IDXR_GDN_SCAN` mantém `l8`/`l4` como variantes; `0` desliga; ausência, `l16` e demais valores usam `l16` ligado. Portanto, somente `=0` desliga a varredura GDN.
- O chunk efetivo mantém a ordem de precedência em `prefill_chunk()`: primeiro `LLMH_PREFILL_CHUNK` válido (`or_else` só o consulta se o override não existir), depois o override de `LLMH_IDXR_CHUNK`, com `IDXR_PREFILL_CHUNK = 2048` como padrão e `PREFILL_CHUNK = 1024` quando `LLMH_IDXR_CHUNK=0`.
- O diff funcional da fatia está restrito aos dois pontos pretendidos (defaults/flags e seleção do chunk) e à adaptação exata do teste de identidade. As demais diferenças no escopo são comentários/documentação; no commit completo, os outros arquivos são apenas o relatório e o artefato `bench_V15.json`. Não há mudança em `ratchet.json` nem outro runtime nesta fatia.

## Item 2 — hashes e seleção pelo chunk efetivo

**PASS.**

- O hash padrão do `idxk_spec_identity` permanece `f3fdf74321a79fb7` (`EXPECTED_IDENTITY_TOTAL`).
- O legado agora distingue o chunk efetivo: chunk 1024 => `56e71f8c2d52a7a1` (`EXPECTED_IDENTITY_TOTAL_PRE_IDXM_CHUNK1024`); chunk 2048 padrão => `78efbe36f8e3ef38` (`EXPECTED_IDENTITY_TOTAL_PRE_IDXM`). A comparação continua sendo igualdade exata, não uma tolerância nem um hash aceito em qualquer configuração.
- A escolha usa `gpu::prefill::prefill_chunk()`, portanto acompanha tanto `LLMH_IDXR_CHUNK=0` quanto `LLMH_PREFILL_CHUNK=1024`; o estado legado 1024 não foi relaxado para o hash 2048.
- Logs confirmam: padrão `f3fdf74321a79fb7`; legado padrão `78efbe36f8e3ef38`; legado com chunk 1024 `56e71f8c2d52a7a1`.

## Item 3 — bateria e logs de identidade

**PASS.**

- `/tmp/idxr2/gates/status.txt` registra **27/27 PASS** antes do bloco `off_*`, **4/4 PASS** no bloco `off_*`, zero `FAIL` e zero `SKIP_BATTERY`; todas as linhas de execução registram `Now drawing from 'AC Power'`.
- O script `/tmp/idxr2/gates.sh` usa `lockf -k /tmp/llmh-pack.lock`; o bloco final define explicitamente `LLMH_IDXR_MOE_BF16=0 LLMH_IDXR_GDN_SCAN=0 LLMH_IDXR_CHUNK=0` nos quatro testes.
- Hashes nos brutos:
  - `idxk_identity.log`: `f3fdf74321a79fb7` (PASS).
  - `idxk_legacy.log`: `78efbe36f8e3ef38` (PASS).
  - `off_idxk_identity.log`: `f3fdf74321a79fb7` (PASS).
  - `off_idxk_legacy.log`: `56e71f8c2d52a7a1` (PASS).
  - `idxj_identity.log`: `f33bb1fa13d4e76b` (PASS).
  - `idxj_legacy.log`: `b95de5c0ea1713b7` (PASS).
  - `off_idxj_identity.log`: `f33bb1fa13d4e76b` (PASS).
  - `off_idxj_legacy.log`: `f04a2a63e7bba900` (PASS).
- Logo, as três flags `=0` restauram os hashes-base legacy esperados, enquanto os hashes padrão permanecem estáveis.

## Item 4 — `bench_V15.json`

**PASS.**

- Arquito final: `docs/tasks/TASK-003-artifacts/bench_V15.json` (SHA-256 `2002d52db6fe253ffd6a0e496d5cd2fd5fcadc1a8a9eef507a445c46c6af6c0b`).
- `V15.spec.tokens_per_step_thinking` = `2.2767857142857144`, cuja representação decimal com 10 casas é **2,2767857143**, exatamente o valor central exigido.
- Janela da execução válida: `1797590090..1797590333`, clock ativo ponderado **1366,2 MHz**, acima de 1,2 GHz. Recalculei o clock diretamente de `/tmp/idxr2/v15_b/gf.csv` (666 amostras com `active_pct > 30`): **1366,2 MHz**, igual ao registrado em `/tmp/idxr2/v15_b/summary.txt`.
- `pmset.txt`: `Now drawing from 'AC Power'`; no JSON: `power = "AC Power"`, `on_ac_power = true`, `pass = true`, `valid = true`.

## Achados por severidade

- **Crítica:** nenhum.
- **Alta:** nenhum.
- **Média:** nenhum.
- **Baixa/Informacional:** o `bench_V15.json` final mantém `gpu_mhz = null` porque `LLMH_BENCH_GPU_MHZ` não foi exportado nessa execução; o clock válido está documentado e foi verificável no `gf.csv`/`summary.txt` (**1366,2 MHz**). Isso não invalida `power = "AC Power"` nem `valid = true`.
- Não há hash padrão alterado, falha de restauração por `=0`, divergência no número central ou outra mudança funcional fora do escopo que exija reprovação.

VERDICT: PASS
