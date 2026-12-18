# JUDGE IDXv

## Item 1 — V9 startup

- **CONFIRMADO.** `/tmp/idxv/items2/v9_startup_n7.log:233-240` registra os 7 processos: `0,049 / 0,088 / 0,089 / 0,085 / 0,091 / 0,084 / 0,086 s`; a mediana reportada na linha 240 é `0,086 s`.
- `git diff 08b9ffe judge-IDXv -- docs/tasks/TASK-003-artifacts/bench_V9.json` saiu vazio; o SHA-256 do artefato no tag (`c54692d…`) é igual ao de `/tmp/idxv/artifacts_head/bench_V9.json`. Portanto, o `bench_V9.json` canônico não foi regravado.

## Item 2 — bisseção de `tokens_per_step_thinking`

- **CONFIRMADO.** `/tmp/idxv/items/probe_e919e59.log:5` registra `2.1982758621`, 116 passos e hash de tokens `270b045517642d72`; `/tmp/idxv/items/probe_a2d07ad.log:5` registra `2.1610169492`, 118 passos e hash `9ab7d051a839be4c`.
- `git log --oneline --reverse e919e59..a2d07ad -- engine` mostra somente `a2d07ad`; o diff desse commit troca `PREFILL_CHUNK` de `512` para `1024`.
- `/tmp/idxv/items2/probe_HEAD.log:52` registra HEAD em `2.1610169492` com hash `9ab7d051a839be4c`; `/tmp/idxv/items2/probe_HEAD_c512.log:52` registra HEAD com chunk 512 em `2.1982758621` com o **mesmo** hash `270b045517642d72` do best.

## Item 3 — divergência 1K

- **CONFIRMADO.** `/tmp/idxv/items2/idxg_1k.log:56` registra `pos=27`, `ar_margin=1.250000e-1` e `two_ulp_bf16=2.500000e-1`; a linha 59 registra `e1b_pass=true`. A margem reportada de `0,125` corresponde à faixa de 1 ULP bf16 indicada pelo próprio bruto.

## Item 4 — `idxb_sparse` e `k_index`

- **CONFIRMADO quanto ao valor e ao limiar.** `/tmp/idxv/items/idxb_sparse.log:52` registra `rel_l2=3.633e-3`; o diff de `engine/crates/gpu/tests/idxb_sparse.rs` troca `l2 < 1e-2` por `l2 <= 4e-3`.
- Os dois asserts de custo pedidos (`score_bf16_us` e `sparse2_opt_us`) foram condicionados por `check_cost` e só executam em `bench_indexer_and_sparse_at_8192_blocks_timing`, marcado `#[ignore = "GPU timing; lockf, AC"]`. Os três asserts de paridade `l2` permanecem no teste normal.
- **Ressalva:** `k_index.rs:1284` ainda contém o assert de custo `pg_us < p1_us` no teste normal. Ele é preexistente e foi declarado no relatório (§3.4), mas contradiz a leitura ampla “todos os asserts de custo só no `#[ignore]`”. Ver Achados.

## Item 5 — V14 (d) pareado

- **CONFIRMADO.** No diff de `engine/crates/gpu/tests/v14_verify.rs`, `PAIRED_N=8`; dentro de cada processo filho a ordem alterna `decode→verify` e `verify→decode` (AB/BA, que produz ABBA entre pares), medindo as duas operações no mesmo `MetalEngine`. O gate usa a mediana das razões por processo e o teto `1,35`.
- Valores brutos e announced no relatório coincidem:
  - `/tmp/idxv/items2/v14_verify.log:104`: `1.2935`, PASS;
  - `/tmp/idxv/gates/v14_verify.log:104`: `1.3020`, PASS;
  - `/tmp/idxv/gates_pipe1/v14_verify.log:105`: `1.3755`, FAIL;
  - A/B PIPE em `/tmp/idxv/v14ab/`: `r1_p0.log:104` = `1.3612` (FAIL), `r2_p1.log:104` = `1.3150` (PASS), `r3_p0.log:104` = `1.3214` (PASS), `r4_p1.log:104` = `1.3076` (PASS). A sequência de arquivo é PIPE=0/1/0/1.

## Item 6 — memória por chunk

- **CONFIRMADO; método e fase são os mesmos nos três chunks.** Todos os seis processos usam `/tmp/idxv/client.py`, o mesmo servidor Metal, `LLMH_KV_CAP=32768`, um warmup 1K seguido de 8K e 32K, e `/usr/bin/footprint -p <pid>`; somente `LLMH_PREFILL_CHUNK` muda. Em todos, o 32K é medido no mesmo processo e na mesma fase (depois de 1K e 8K).
- `phys_footprint_peak_mb` no bruto, arquivo e linha effectively via JSONL:
  - chunk 1024: `/tmp/idxv/mem/c1024_a.jsonl` e `c1024_b.jsonl`, contexto 32K, `17408 MB` nos dois = **17,408 GB**;
  - chunk 2048: `/tmp/idxv/mem/c2048_a.jsonl` e `c2048_b.jsonl`, contexto 32K, `7133 MB` nos dois = **7,133 GB**;
  - chunk 4096: `/tmp/idxv/mem/c4096_a.jsonl` = `9740 MB` e `c4096_b.jsonl` = `9803 MB` = **9,740–9,803 GB** (o relatório arredonda para 9,74–9,80 GB).
- `/tmp/idxv/mem/rows.json` contém os mesmos 18 registros. A medida é o pico acumulado do processo até a requisição 32K, não um footprint isolado da requisição; a comparação entre chunks permanece homogênea.

## Item 7 — PIPE: recomputação

- **CONFIRMADO.** Recomputando as medianas de `/tmp/idxv/pipe_ttft_clock_per_request.csv`:
  - 8K parede: B/A = `7.5639 / 7.7337 = 0.978044` → **0,978**; A/A = `7.7485 / 7.7337 = 1.001914` → **1,002**;
  - 32K ciclos, janela `pipe32`: B/A = `40.0265 / 41.7785 = 0.958065` → **0,958**; A/A = `41.9323 / 41.7785 = 1.003681` → **1,004**. Na outra janela `pipe`, o A/A por ciclos é `1.003090` → **1,003** e B/A `0.957932` → **0,958**.
- Os TTFT brutos de 8K nos JSONL de `/tmp/idxv/pipe/{A,B,AA}_*.jsonl` reproduzem o CSV; os `.env` confirmam PIPE=0 em A/AA e PIPE=1 em B.
- **A normalização por ciclos foi aplicada igual aos dois braços:** para toda linha, `gcycles_ttft_x_mhz = ttft_s × gpu_mhz_active_mean_ttft / 1000` (erro máximo só de arredondamento: `9,04e-5`), tanto em A quanto em B, e as razões por ciclos usam a mesma coluna.

## Item 8 — hashes de identidade

- **CONFIRMADO.**
  - PIPE=0: `/tmp/idxv/gates/idxk_identity_pipe0.log:57` → `f3fdf74321a79fb7`; `/tmp/idxv/gates/idxk_legacy.log:57` → `56e71f8c2d52a7a1`; `/tmp/idxv/gates/idxj_identity.log:62` → `f33bb1fa13d4e76b`.
  - PIPE=1: `/tmp/idxv/gates_pipe1/idxk_identity_pipe1.log:58` → `f3fdf74321a79fb7`; `/tmp/idxv/gates_pipe1/idxk_legacy.log:57` → `56e71f8c2d52a7a1`; `/tmp/idxv/gates_pipe1/idxj_identity.log:63` → `f33bb1fa13d4e76b`.
- `/tmp/idxv/gates.sh:22-23` mostra explicitamente as execuções `LLMH_IDXP_PREFILL_PIPE=1` e `=0`; não houve mudança de hash.

## Escopo de código

- `git diff --stat 08b9ffe judge-IDXv -- engine` mostrou 7 arquivos: `src/k_index.rs`, `src/metal_engine.rs` e 5 arquivos sob `tests/`. Todos os hunks de `k_index.rs` estão dentro de `mod tests` (que começa na linha 996). Em `metal_engine.rs`, a única mudança de código executável é o corpo de `idxp_prefill_pipe_default()`; a mudança adjacente é apenas sua documentação.
- Os arquivos de engine modificados estão todos declarados no relatório. Não há mudança de código não declarada. A cópia `/tmp/tidx-judge-v` confere byte a byte com o tag `judge-IDXv` nos arquivos revisados.

## Achados por severidade

- **MÉDIA (não bloqueante pela regra de reprovação dada):** permanece um assert de custo dependente de clock (`pg_us < p1_us`, `k_index.rs:1284`) no teste normal. Os dois asserts nominalmente exigidos foram movidos, os asserts de paridade ficaram intactos, e a pendência é preexistente/declarada; ainda assim, não é literalmente verdade que todo assert de custo só exista no teste `#[ignore]`.
- **BAIXA:** o comentário de `v14_verify.rs` chama a razão pareada de “clock-independent”. O pareamento AB/BA no mesmo processo e os valores brutos estão corretos, mas a própria execução `1.3755` mostra que a métrica de parede ainda é sensível ao clock; “pareada” é a descrição precisa.
- **INFORMATIVO:** a memória de 32K é pico acumulado do processo após 1K→8K→32K. Método e fase são iguais para os três chunks, portanto a comparação relativa é válida; não deve ser lida como custo isolado de uma única requisição 32K.

Nenhum número central divergiu dos brutos, nenhuma mudança de código não declarada foi encontrada e nenhum hash mudou. Os três gatilhos explícitos de reprovação não ocorreram; os achados acima são não bloqueantes.

VERDICT: PASS
