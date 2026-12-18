# ARQ5 — A/B do perfil de release (worker Claude Opus 5.5)

**Resultado: não adotar.** Nem `lto = "fat"` + `codegen-units = 1` nem `lto = "thin"` + `codegen-units = 1` dão ganho além do ruído em nenhuma métrica de runtime (servidor 1K/8K/32K, TTFT, `v9_bench` startup/decode). Os dois custam mais build. `engine/Cargo.toml` **não foi alterado**.

- Base: `judge-ARQ2` (`f0507cce`), extraído por `git archive` em `/tmp/arq5/src` (`bench/` em symlink). Os braços são o mesmo código, compilado com perfis diferentes via `CARGO_PROFILE_RELEASE_LTO` / `CARGO_PROFILE_RELEASE_CODEGEN_UNITS` (equivale à seção `[profile.release]` e evita editar o `Cargo.toml` para medir) e com `CARGO_TARGET_DIR=/tmp/arq5/target-<perfil>`.
- Braços: `default` (sem LTO, 16 CGUs, como hoje), `thin` (`lto="thin"`, `codegen-units=1`), `fat` (`lto="fat"`, `codegen-units=1`) e `aa` (cópia byte a byte do binário `default`, para o controle A/A).
- `panic = "abort"` ficou fora (DECISIONS 2026-12-17, item 6).
- Energia: AC em todas as amostras (`require_ac()` do `arq0c.py` antes de cada slot do servidor; `pmset -g batt` gravado em `/tmp/arq5/v9/pmset-*.txt` para o v9). `pmset -g therm` sem aviso.
- Ocupação: um juiz de ARQ2 (`pi`, MiniMax, sem GPU) rodava em paralelo, só fazendo chamadas de rede e leitura.

## Arquivos alterados

- `docs/tasks/_worker_reports/ARQ5.md` (este relatório). Nada mais no repositório. `git status` estava limpo antes do relatório.
- Scripts e brutos em `/tmp/arq5/`: `build.sh`, `ab_profiles.py` (rodada 1), `ab_profiles2.py` (rodada 2), `agg.py`, `agg2.py`, `v9_ab.sh`, `agg_v9.py`, `build_times.csv`, `ab/`, `ab2/` (CSV por requisição com clock, CSV do `gpufreq` por slot, logs de servidor), `v9/`.

## 1. Tempo de build limpo (16 núcleos, rustc 1.100.0; N=2, `rm -rf` do target antes)

| perfil | `serve` limpo (s) | + `v9_bench --no-run` (s) | rebuild após `touch gpu/src/lib.rs` (s) | tamanho de `serve` |
|---|---|---|---|---|
| default | 14,7 / 17,7 | 9,5 / 10,3 | 4,8 / 5,5 | 8,00 MB |
| thin + cgu=1 | 21,3 / 24,1 | 14,4 / 14,6 | 12,0 / 12,6 | 6,38 MB |
| fat + cgu=1 | 35,6 / 36,5 | 19,4 / 19,5 | 26,2 / 26,7 | 5,72 MB |

O fat custa cerca de 2,2× no build limpo e cerca de 5× no rebuild incremental do crate `gpu`, que é o ciclo de trabalho do engine. Cada binário de teste de integração também paga o LTO.

## 2. Servidor 1K/8K/32K: A/B alternado

### Rodada 1 (descartada): `ab_profiles.py`, cliente `run_decode.py` padrão

A rodada teve 4 ciclos completos (a 5ª abortou numa requisição 32K que parou em EOS com 9 tokens, `all_ok=false`; não é falha do perfil). O A/A não fechou: decode `aa/default` = 1,17 (1K), 1,17 (8K), 1,41 (32K), e o clock ativo variou de 641 a 1380 MHz.

**Causa** (`bench/decode_bench/run_decode.py:314`): cada requisição recebe um nonce aleatório (`uuid4`). Isso muda o texto greedy, e com ele a aceitação do MTP e o tok/s de decode. Esse ruído (±15%) dominava qualquer efeito de perfil. Brutos e tabela em `/tmp/arq5/ab/`.

### Rodada 2 (válida): `ab_profiles2.py`, prompts pareados

- Ciclos palindrômicos `default, fat, thin, aa | aa, thin, fat, default | …`, **N=5 ciclos** (5 servidores frescos por braço, 20 no total). Por slot: um warmup 1K descartado e depois 3×1K, 2×8K e 1×32K medidos, com **nonces fixos** (`[arq5<ctx><i>]`, iguais em todos os braços e ciclos). Ficam 15/10/5 requisições por braço e contexto.
- O cliente reusa `run_decode.one_request` e `run_decode.summarize_gpu_frequency`; o ciclo de vida do servidor vem do `arq0c.py` (`start_server` com `lockf -k /tmp/llmh-pack.lock` e env do protocolo, `wait_health`, `stop_process_group`, `wait_port_closed`). Um `gpufreq.py` por slot, com clock calculado na janela de cada requisição.
- CSV por requisição com clock: `/tmp/arq5/ab2/per_request.csv`. Tabela: `/tmp/arq5/ab2/summary.md`.
- **Texto idêntico entre os 4 braços e os 5 ciclos** nos 6 prompts (hash do texto). Os três perfis dão a mesma saída greedy do servidor (≥ 64 tokens em 5 dos 6 prompts; `8k#0` termina em EOS com 38 tokens nos quatro braços).
- Clock ativo de 847 a 1087 MHz (mediana em torno de 1010). A janela fica abaixo de 1,2 GHz, então nenhum `bench_V*.json` do workspace foi regravado.

Razão = mediana dos pares (mesmo ciclo, mesmo prompt) braço/default:

| ctx | métrica | default | aa | thin | fat | **aa/def** | thin/def | fat/def |
|---|---|---|---|---|---|---|---|---|
| 1k | decode tok/s | 93,56 | 90,25 | 85,92 | 90,66 | 0,980 | 0,934 | 0,964 |
| 1k | decode tok/Gciclo | 88,43 | 87,29 | 88,80 | 87,47 | **1,002** | 1,009 | 0,996 |
| 1k | TTFT s | 1,195 | 1,229 | 1,256 | 1,219 | 1,031 | 1,033 | 1,017 |
| 1k | TTFT Gciclos | 1,249 | 1,256 | 1,237 | 1,249 | **1,003** | 0,986 | 0,995 |
| 8k | decode tok/s | 99,50 | 97,27 | 96,61 | 98,87 | 0,989 | 0,962 | 1,000 |
| 8k | decode tok/Gciclo | 99,81 | 100,49 | 97,26 | 99,61 | 1,020 | 0,991 | 1,023 |
| 8k | TTFT s | 9,058 | 9,329 | 9,132 | 9,067 | 1,025 | 1,022 | 1,007 |
| 8k | TTFT Gciclos | 9,135 | 9,130 | 9,137 | 9,143 | **1,000** | 1,000 | 1,000 |
| 32k | decode tok/s | 78,35 | 77,82 | 77,51 | 78,71 | 0,982 | 0,995 | 1,021 |
| 32k | decode tok/Gciclo | 78,40 | 80,25 | 77,98 | 80,54 | 1,020 | 0,996 | 1,035 |
| 32k | TTFT s | 36,61 | 38,48 | 36,99 | 36,62 | 1,045 | 1,012 | 1,010 |
| 32k | TTFT Gciclos | 36,57 | 36,54 | 36,57 | 36,57 | **0,999** | 1,000 | 1,000 |

Leitura:
- **Tempo de parede:** o A/A ficou de 1,1% a 4,5% fora de 1. Pela regra do adendo, a decisão vai para os ciclos.
- **TTFT em Gciclos:** é a métrica mais estável (A/A de 0,999 a 1,003). Em 8K e 32K, thin e fat dão 1,000. Em 1K, thin dá 0,986 (IQR 0,976 a 0,999), mas o fat (normalmente ≥ thin em otimização) dá 0,995 e o decode de parede do thin em 1K piorou (0,934). Tratei o 1,4% como ruído, não como ganho: o efeito não é monótono no LTO e cabe em um TTFT 1K de cerca de 1,2 s com prefill na GPU.
- **Decode em tok/Gciclo:** A/A de 1,002 (1K) e 1,020 (8K/32K). Thin e fat ficam dentro desse envelope (0,991 a 1,035), sem efeito consistente.
- O decode é dominado pela GPU (cerca de 10 ms/token); a parte de host que o LTO poderia otimizar é pequena demais para aparecer.

## 3. `v9_bench` (startup e decode), alternado

`/tmp/arq5/v9_ab.sh`: binários de teste por perfil (os mesmos targets da seção 1; `aa` é a cópia do binário `default`), 3 ciclos palindrômicos e `LLMH_V9_REPETITIONS=7`, ou seja, 21 processos frescos por braço. Cada execução fica sob `lockf -k /tmp/llmh-pack.lock` e é feita depois de conferir AC. O `bench_V9.json` e o pending foram escritos na cópia `/tmp/arq5/src`, nunca no workspace.

| métrica (mediana de 21) | default | aa | thin | fat | aa/def | thin/def | fat/def |
|---|---|---|---|---|---|---|---|
| decode tok/s | 63,227 | 62,795 | 62,453 | 63,272 | 0,994 | 0,993 | 0,999 |
| prefill tok/s (P3) | 62,325 | 62,207 | 61,515 | 62,488 | 1,005 | 0,994 | 1,002 |
| startup s | 0,077 | 0,077 | 0,077 | 0,076 | 0,987 | 1,000 | 0,987 |
| ctx_new s | 0,0216 | 0,0212 | 0,0221 | 0,0215 | 1,000 | 1,009 | 0,995 |
| open_excl_ctx s | 0,0559 | 0,0557 | 0,0540 | 0,0548 | 0,996 | 0,991 | 0,988 |
| peak RSS GB | 0,283 | 0,283 | 0,283 | 0,283 | 1,000 | 1,000 | 1,000 |

As razões são a mediana por ciclo da mediana do braço sobre a do default. O startup do fat (0,987) é igual ao A/A (0,987), com resolução de 1 ms no log. Nada passa do ruído. O startup fica dominado por `MTLDevice`/contexto e pelo mmap do pack, que não são código Rust otimizável por LTO.

O `ab-v14d`-like em processo não foi rodado. Com servidor e `v9_bench` nulos, ele não mudaria a decisão, e o caminho de verify é o mesmo código de GPU.

## Decisão

Regra da spec: adotar só com ganho além do ruído em pelo menos uma métrica e sem regressão em outra. Nenhum perfil tem ganho além do ruído, e os dois regridem o tempo de build (fat: 2,2× no limpo e cerca de 5× no incremental). **Não adotar; `engine/Cargo.toml` inalterado.**

Observação para o owner: o tamanho do binário cai (8,0 → 5,7 MB com fat), mas isso não é métrica do ratchet nem do projeto.

## Gates

O perfil escolhido é o atual (`default`), então o código e o binário de produção são os do checkpoint `judge-ARQ2`.

- **G-build / G-pack / hashes de identidade:** não reexecutados. Sem mudança em `Cargo.toml` nem em código, os resultados são os do checkpoint ARQ2 (`/tmp/arq2`; hashes `f3fdf74321a79fb7`, `f33bb1fa13d4e76b`, `78efbe36f8e3ef38`, `b95de5c0ea1713b7`).
- **G-ident (saída greedy do servidor):** verificada nos 3 perfis contra o default. Texto idêntico em 1K/8K/32K nos 5 ciclos (seção 2), com o depth padrão do servidor (`mtp_depth=2` no log). Não rodei depth 0 separadamente, porque não houve adoção.
- **G-perf:** não se aplica (sem mudança).
- **Ratchet:** `make ratchet` → `RATCHET OK`. As linhas `REGRESSION` já existentes (`V14.rollback_ms`, `V12.batch_vs_decode_state_over_mlx_floor`) vêm dos artefatos commitados e não de medições desta fatia. Nenhum `bench_V*.json` do workspace foi tocado.

## Desvios e achados

1. **Achado de método (para o coordenador):** o nonce aleatório de `run_decode.py` faz cada requisição gerar texto diferente. Com MTP, isso põe cerca de ±15% de ruído no decode por requisição e invalida A/B de poucas amostras (o A/A da rodada 1 ficou entre 1,17 e 1,41). Para A/B de servidor, nonces fixos e pareados entre braços (como em `/tmp/arq5/ab_profiles2.py`) fecham o A/A de TTFT em ciclos em ≤ 0,3%. Pode valer uma opção `--nonce-seed` em `run_decode.py` e no `make ab` (fora da minha posse; não alterei).
2. A rodada 1 abortou por `all_ok=false` (EOS com 9 tokens num 32K), outro efeito do nonce aleatório.
3. Os perfis foram aplicados por variáveis de ambiente do Cargo, não por edição do `Cargo.toml`. O efeito é o mesmo, e o arquivo ficou intacto durante toda a fatia.

## Pendências

Nenhuma da fatia. Fica como sugestão o item 1 (nonce pareado no A/B de servidor), para decisão do coordenador.
