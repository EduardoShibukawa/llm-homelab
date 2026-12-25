# bot.dev / `botdev-metal` — achados do REA (Kuna) — 2026-12-22

Análise estática com a ferramenta **REA** (`rea-agents@7.2.0`) usando o provedor aberto **Kuna 1.1000** (decompilador Rust, Apache-2.0, macOS arm64).
Alvo: `botdev-metal` v0.12.0 (`botdev-metal-v0.12.0-darwin-arm64.tar.gz`, binário 1,9 MB + 6 `.metallib`), runtime fechado do bot.dev local. `sha256` do binário: `ac3b86c41369ebd63ddc3081c3f0a50f5df02381dead81997f20eea2d5e00ab6`.
Nada foi executado. O REA encontrou **1.596 procedimentos** e **3.644 strings** no binário.

Ver também: `docs/reference/botdev-local-analysis.md` (análise pública) e `docs/benchmarks/2026-12-22-botdev-qwen4-m3max48.md` (benchmark do tier 32gb/Qwen4 no M3 Max 48 GB).

> **Limites:** o `botdev-metal` é fechado e só é ativado em Macs M5 (tier 256 GB+). No nosso M3 Max 48 GB, o bot.dev usa `mlx-serve` (código aberto).
> Antes de publicar achados, conferir os termos de uso do bot.dev e a licença do modelo.
> Achados abaixo vêm de strings e nomes de kernels; são indícios fortes, não código-fonte original.

## Como reproduzir

```bash
cd .tmp-botdev
REA_KUNA_COMMAND="$PWD/kuna-v1.1000-macos-arm64/kuna" \
  npx -y rea-agents@latest analyze botdev-metal-v0.12.0/bin/botdev-metal --json
# decompilar uma função:  rea decompile <bin> --procedure <endereço> ou rea function ...
# o próprio Kuna também roda direto:
./kuna-v1.1000-macos-arm64/kuna functions botdev-metal-v0.12.0/bin/botdev-metal --json
./kuna-v1.1000-macos-arm64/kuna strings   botdev-metal-v0.12.0/bin/botdev-metal --json
```

`botdev-local` (o CLI) é Go 1.26.8 (`github.com/botdevhq/botdev-local`), Mach-O arm64, 6,4 MB. O REA tem `inspect-go-binary` para ele.

## 1) Execução Metal (M5/NAX)

Strings e log mostram um backend direct-Metal:
- `Active Metal 3.2 execution backend`; `Metal 3 dispatch_indirect`; `newArgumentTable`, `newResidencySet`, `newCommandQueue (Metal 3 fallback)`, `BOTDEV_FORCE_METAL3`.
- **PSO cache**: `PSO compile error for %s`, `pso_cache=%s` no log de load — compila shaders uma vez e reusa (provavelmente em disco).
- **Residency sets** + **dispatch_indirect** com checagem de endereço residente.
- **Pre-fault de páginas mmap frias em user space** (`AGX guard`): loga GiB e GB/s (`Pre-faulting %.1f / %.1f GiB across %zu shards`). Evita page fault durante decode.
- `ZeroCopy=%d` no log: pesos mapeados sem cópia (`newBufferWithBytesNoCopy`).
- **KV cache**: `kv=%s`, `TQ4-H32` e kernels `*_tq4` (KV quantizado) — provável 4-bit com Hadamard (H32).

## 2) Kernels qwen4 (`qwen4.metallib` / `qwen4_m3.metallib`)

A metallib `_m3` é a variante para Apple M3 (o mesmo modelo Qwen4-35B-A3B do nosso engine). Nomes de kernels:

- **Atenção/densa esparsa (QSA/DSA)**: `q4_qsa_score_mv`, `q4_qsa_score_hist_mv`, `q4_qsa_select_topk`, `q4_qsa_emit_topk`, `q4_qsa_cut_bin`, `q4_qsa_prep_q`, `q4_qsa_prep_k`, `q4_gqa_qsa_p1`, `q4_gqa_qsa_p2`; variantes `dsa_flash_decode_p1/p2`, `dsa_indexer_score`, `dsa_indexer_top2048`, `dsa_kv_store`, e todas as variantes `_tq4` (KV 4-bit). Também `dsa_indexer_radix_top2048_batch`, `dsa_indexer_batch_top2048`, `dsa_flash_prefill_causal32_mpp`.
- **GDN (linear attention)**: `q4_gdn_conv_qk`, `q4_gdn_norm_gate`, `q4_gdn_step`, `q4_gdn_prefill_chunk`, `q4_gdn_scan_nobar`, `q4_gdn_batch_decode_bf16`, `fused_gdp_conv_delta_split4`, `fused_gdp_prefill_chunk(_2r)`.
- **MoE**: `q4_moe_router_top8(_sort)`, `q4_moe_group_sort`, `q4_moe_grouped_w1_mpp`, `q4_moe_grouped_w1_mv/mv3/mv4`, `q4_moe_grouped_w2(_mpp/_mv)`, `q4_moe_w1_swiglu`, `q4_moe_w2_sum`, `q4_moe_reduce_inject(_norm)`, variantes **BG4**: `q4_moe_bg4_gw1_mpp`, `q4_moe_bg4_gw1_mv`, `q4_moe_bg4_w1_swiglu`, `q4_moe_bg4_w2_sum`, e `moe_bg4_w1_ksc4/6`, `moe_bg4_grouped_w1_mpp`; formatos `q2/q3/mxfp4/mlxq4`.
- **LM head / argmax na GPU**: `q4_lm_head_q4_argmax`, `q4_lm_head_q6_m1_argmax`, `q4_lm_head_q8_mv*_argmax`, `q4_lm_head_bf16_mv_argmax`, `q4_batch_argmax`, `q4_argmax_reduce_mv`. O argmax sai direto da GPU (sem copiar logits inteiros).
- **mHC (hyper-connections, 4 fluxos)**: `q4_hc_down_silu_q8(_m1/_mv)`, `q4_hc_inject*`, `q4_hc_rmsnorm`, `q4_hc_up_mix_mean_q8*`.
- **PLE (n-gram lookup)**: `q4_ple_ngram_lookup`, `q4_ple_gate_norm`, `q4_ple_conv_add(_batch)` — lookup da PLE feito no GPU.
- **Embedding/RMSNorm/quant**: `q4_embed_hyper`, `wide_init_embed`, `wide_read_rmsnorm(_dual)`, `q4_quant_bf16_to_q8`, `q4_quant_lm_to_q4`, `q4_cast_f32_to_f16`.
- **GEMM/GEMV**: `gemv_q4_r4`, `gemv_q8_r2`, `gemv_q8_r4_u2`, `gemv_bf16_r2/r4_u2/r16`, `gemv_mxfp8_magic_r4_u2`, `gemv_mxfp8_shared_w2_fused_up`; `q4_gemm_mpp_16x64/32x64/64x64`, `q4_gemm_q8_8x64_sg`.
- **Speculative**: `q4_dfl_*` (DFlash2 drafter: `q4_dfl_capture_tap`, `q4_dfl_gqa_block_attn`, `q4_dfl_mlp_w1_q4_b8`, `q4_dfl_lm_top16_p1`, `q4_dfl_gemv_q4_b8`, `q4_dfl_top16_reduce`, etc.), `q4_mtp_*` (`q4_mtp_embed_rmsnorm`, `q4_mtp_add_bcast4`, `mtp_seed_concat_batch_f16`, `mtp_wide_read_raw_f32`, `mtp_vec_add_rmsnorm_f32`, `mtp_concat_norm_f32`), `q4_bg4_fwht256_batch` / `fwht1024_batch` (Fast Walsh-Hadamard Transform, provável rotação de pesos BG4).
- **Shared expert**: `q4_sh_w1_swiglu_q8_m1/mv*`, `q4_sh_w2_q8_m1/mv*`, `q4_shared_swiglu_gated`.

## 3) Speculative decoding (flags e strings)

- **LOOK** (lookup/prompt draft) e **MTP nativo**: `Native 1-Layer Qwen4 MTP + LOOK speculative solo decode ENABLED!`.
- **DFlash2**: drafter de 5 camadas (`block`, `win`, `causal`, `tap`, `sel/top`, `wq=Q4`), configurável por env (`BOTDEV_DFLASH2_TAP_MODE`, `_CAUSAL`, `_RAW_IDX`, `_MIXER_IDX`, `_WQ`, `_NO_SELECTOR`, `_NO_TRUNC`, `_VBASE`, `_VSLOPE`) e `BOTDEV_DFLASH2_DEBUG`; `--dflash2`.
- **DSpark**: 3 camadas (`Native 3-Layer DSpark speculative solo decode`), `--dspark`, `--bench-dspark`, perfis `DS DRAFT/VERIFY PROFILE`.
- **MTP 3 camadas** no DeepSeek: `DS` profiles (`mtp3`, `lmhead`, `markov`, `conf`).
- **Qwen3.5**: MTP 1 camada + LOOK; `DFlash2 + LOOK`.
- Regra: `Non-NAX BG4 without DFlash2` mantém decode solo simples; `BOTDEV_FORCE_MTP=1` força emulação. `BOTDEV_MTP_DEPTH` e `BOTDEV_MTP_VARIANT` controlam profundidade/variante.
- Em batch (`max-concurrent>1`) o log funde para batch contínuo (`[qwen4 batch] Initialized %d-slot continuous batch pool`), como no mlx-serve.

## 4) Cache de prompt, idle release e agentes

- **Cache de prefixo em disco/SSD persistente**: `--prefix-cache-slots`, `--prefix-cache-dir`, `--prefix-cache-gb`; logs `[ssd-cache] Opened persistent cache in %s (cap=%d GiB, entries=%zu)`, CRC32 por entrada, teste `ssd_suffix_hit` e `ssd_exact_hit` (`[ssd-cache test] cold ... ssd_suffix_hit ... ssd_exact_hit ...`), paridade top1/gerada.
- **Stitched resume**: `[mid-edit 4/4 STITCHED RESUME] ... prefix_hit=%d stitched_suffix=%d recomputed=%d` — em edição de prompt no meio, reusa prefixo + sufixo e recomputa só o miolo (teste `--test-mid-edit`).
- **Idle release**: `--idle-release`, `--idle-release-sec` e `release_idle_buffers()` liberam arena de prefill/buffers ociosos e realocam depois (`[idle-release] After release_idle_buffers(): freed=%.1f MiB`). Visão também tem descarregamento ocioso.
- **Vision**: torre Pixtral lazy (`Lazy-bound Pixtral vision tower`, zero-copy/copied), encode em GPU (`Pixtral vision encoded ... in %.1f ms GPU`).
- **Scheduler**: `decode_gap_ms`, `batch_ctx`, `max_batch_slots`, `--max-concurrent`, `--ctx-size`; status JSON `/health` com `active_streams`, `queued_requests`, `prefix_cache_slots`, `gpu_allocated_mb` etc.
- **Expert mode / load mode**: `--expert-mode`, `--load-mode`, `BOTDEV_BENCH_MOE_MICRO`, `BOTDEV_BF16_WOA_SK` (skipping?).

## 5) Profiling embutido (útil para nosso próprio loop)

- `[PROFILE qwen4 REAL-DRAM M=1/M=3/M=8]`: categorias `mHC`, `GDN_p/s`, `GQA_p`, `MoE+Sh`, `InjNorm`, `LM`, `SUM`; em M=3 tem `MTP_Q4LM`.
- `[PROFILE qwen4 PREFILL M=512]`: `mHC`, `GDN_proj`, `GDN_scan`, `GQA_proj`, `GQA_flash@2K`, `MoE_W1`, `MoE_W2`, `Sh+Rtr`, `RedInj`.
- `[PROFILE DFlash2 wq=Q%d]`: `ctx`, `attn(5L)`, `mlp(5L)`, `lm_s7_mv`, `lm_q4_NAX`.
- `[BENCH qwen4 prefill]`, `[BENCH qwen4 batch B=%d]`, `[BENCH ds ...]`, `--bench-4k-code`.

## 6) O que isso ensina para o nosso `llmh` (Rust+Metal, Qwen4-35B-A3B, M3 Max 48 GB)

Já temos ou está em andamento:
- QSA indexer esparso com top-k (`qsa_indexer_*`) e KV TQ4 — comparar nosso `k_qsa`, `paged_kv` e `u8 group-16` com as variantes `dsa_*_tq4`.
- Argmax na GPU (`CopyLogits::No`) — eles têm `q4_lm_head_*_argmax`/`q4_batch_argmax`; igual ao nosso R4.
- Batch contínuo e MTP adaptativo; prefix cache exato em RAM.

Ideias ainda não portadas (candidatas, na ordem de custo/benefício):
1. **Argmax/verify fundidos para draft/MTP** (`q4_dfl_lm_top16_p1`, `mtp_*`) e `top16` no lugar de logits completos.
2. **Fast Walsh-Hadamard Transform** (`q4_bg4_fwht256_batch`, `fwht1024_batch`) para rotação de pesos no decode BG4/trellis; cai bem junto com a ideia de experts ~2 bpw do doc `botdev-local-analysis.md`.
3. **Cache de prefixo em disco com CRC32 e retomada costurada** (prefixo + sufixo após edição no meio do prompt) — hoje nosso prefix cache é só RAM e `extend_hit`; `mid-edit stitched resume` é o caso real do agente.
4. **Pré-fault de páginas mmap** e **idle release** de arenas/buffers — reduz page fault no primeiro decode e devolve memória ociosa.
5. **PSO cache em disco** e **Metal 3 argument tables/residency sets/dispatch_indirect** — nosso backend já usa Metal 3? (ver `engine/crates/backend/src/metal.rs`); vale medir custo de compilação de PSO e de reivindicação de residência.
6. **PLE ngram lookup no GPU** (`q4_ple_ngram_lookup`) — hoje o nosso lookup PLE é CPU.
7. **DFlash2/DSpark como segundo drafter** — block-draft de 5 camadas independente do MTP; mais complexo, só se a taxa de aceitação do MTP atual limitar.

## 7) Decompilado com Kuna — como eles fazem (2026-12-23)

Ver também: `docs/reference/botdev-rea-port-report.md` (relatório de handoff para o port fiel em C++/Objective-C++/Metal, com mapa de funções, protocolo de benchmark e plano de port).

> **Decompilado total (2026-12-23):** `.tmp-botdev/kuna-full/` — `botdev-metal.c` (7,3 MB), `.h`, `.asm`, `README.md`; 1.371 funções na exportação, 1.366 ok, 5 falharam.

Continuação do REA no mesmo binário. Código decompilado guardado em `.tmp-botdev/kuna-decompile-*.c`.
Alvos e comandos:

```bash
K=.tmp-botdev/kuna-v1.1000-macos-arm64/kuna
B=.tmp-botdev/botdev-metal-v0.12.0/bin/botdev-metal
$K decompile $B sub_10000d698 --json   # pre-fault + residency
$K decompile $B sub_1000114d0 --json   # abre arquivo do cache SSD
$K decompile $B sub_100011860 --json   # recarrega índice do cache SSD
$K decompile $B sub_100012bd0 --json   # lê e valida uma entrada (CRC32C)
$K decompile $B sub_1000124f0 --json   # lookup de prefixo com rolling hash
$K decompile $B sub_100079eb0 --json   # pool de batch contínuo
$K decompile $B sub_10000f9ec --json   # thermal cooldown
```

### 7.1 Pre-fault de páginas mmap frias + residency set (`sub_10000d698`)

- Varre os shards de peso e amostra páginas frias (conta bytes/páginas não residentes). Só dispara se as páginas frias passarem da fração mínima (checagem do tipo `frio*20 >= total`) e do tamanho mínimo; loga GiB e GB/s.
- Faz o toque em **no máximo 2 threads**; cada thread percorre os shards em blocos de **8 MiB** (`0x800000`).
- No fim, **refaz o `MTLResidencySet`**: `removeAllAllocations`, `addAllocation` para cada buffer de peso, `commit`, `requestResidency` (quando pedido) e `addResidencySet`.
- Nosso `serve.rs` já tem warmup (prefill 1024 + 1 decode) e o pack já usa `MTLResidencySet`, mas **não** faz toque explícito de todas as páginas dos shards. O warmup só toca os experts ativos; um pre-fault explícito garante que **todos** os experts/páginas fiquem residentes antes do primeiro token (TTFT frio mais estável).

### 7.2 Cache de prefixo em SSD (`sub_1000114d0`, `sub_100011860`, `sub_100012bd0`, `sub_1000124f0`)

Formato e operação (bem diferente do nosso `DiskTierStore`):

- **Arquivos**: diretório `--prefix-cache-dir` com um arquivo `...bin` (entradas) e um índice; capacidade `--prefix-cache-gb` arredondada para páginas de 16 KiB (`(cap + 0x3fff) & ~0x3fff`).
- **Abertura** (`sub_1000114d0`): `mkdir -p`, `open(O_RDWR|O_CREAT, 0644)`, e `fcntl(fd, F_NOCACHE=0x30, 1)` — **desliga o page cache** do arquivo de cache para não poluir a memória unificada (importante num Mac de 48 GB).
- **Índice** (`sub_100011860`): header de 0x30 bytes com magic `0x41455343` ("CSEA") e versão 2; depois registros de 0x30 bytes; reconstrução em hash table (Fibonacci hashing `0x61c8864680b583eb`). Índice recarregado em O(entradas) sem fazer listdir.
- **Leitura de entrada** (`sub_100012bd0`): **um único `pread`** do bloco inteiro; valida com **CRC32C Castagnoli (`0x1edc6f41`)**; magic da entrada **`0x41455243` ("CREA")**; confere contagem de tokens; depois faz o parse de um layout fixo (0x38 de header + vetores u64/u16/u32/u8 — estado KV/GDN quantizado `TQ4-H32` ou `BF16`). Em caso de mismatch loga `CRC32 mismatch on entry`.
- **Lookup** (`sub_1000124f0`): calcula um **rolling hash de janela de 64 tokens** (seed `0x243f6a8885a308d3`, mistura estilo splitmix com constantes áureas) a cada posição do prompt, consulta a hash table do cache e **valida a correspondência real dos tokens** (não confia só no hash). É isso que permite achar janelas/prefixos/sufixos mesmo quando o prompt foi editado no meio.
- Strings de teste deles: `ssd_suffix_hit`, `ssd_exact_hit`, `[ssd-cache parity] top1 / diff / gen_match=16/16`.
- **Stitched resume** (`[mid-edit 4/4 STITCHED RESUME]`): com prompt editado no meio, reusa o prefixo em cache + o sufixo em cache e **recomputa só o miolo** (`prefix_hit`, `stitched_suffix`, `recomputed`); o teste deles reporta paridade `KL(cold||stitched)`, `top1` e `greedy_match=32/32`. O laço de stitch está dentro do `main` (93 KB) e ainda **não foi decompilado**; a rotina de lookup que o alimenta é a `sub_1000124f0`.

### 7.3 Pool de batch contínuo (`sub_100079eb0`)

- `--max-concurrent` limitado a 64 slots (default 64 no engine); `slot_ctx` default 1024 tokens; ambos ajustáveis.
- Um único buffer `q4_batch_state` com **KV de todos os slots + scores/escalas + estado GDN por camada**, dimensionado uma vez, mais três buffers de scratch de 4 KiB (`q4_batch_ctrl`, `q4_batch_val`, `q4_batch_idx`) para gather/índice por slot.
- `bzero` do buffer e inicialização dos vetores de tokens por slot; escolhe `TQ4-H32` ou `BF16` por flag; loga o GiB do pool.
- Mesma filosofia do nosso `BatchEngine` (S4): pré-alocar tudo por slot e não alocar por passo.

### 7.4 Thermal cooldown (`sub_10000f9ec`)

- Lê `NSProcessInfo.processInfo.thermalState`; se o estado passar o limite, loga `[thermal] ThermalState=%s (>%d), cooling down...` e dorme em passos de **5 s até 120 s**, retomando quando o estado baixa (`[thermal] Resumed after %ds`).
- Serve para rodadas longas em servidor; nos nossos testes o cooldown é só um `sleep` fixo de 15 s no harness do `v15_spec`.

### 7.5 Flags e defaults (string de Usage do binário)

`serve --model <dir> --host 127.0.0.1 --port 8099 --ctx-size 4096 (recomendado 65536) --max-concurrent 1..64 --kv-quant bf16|tq4 --dspark/--no-dspark --dflash2 <dir> --no-vision`, além de `--prefix-cache-slots/-dir/-gb`, `--idle-release`, `--idle-release-sec`, `--test-prefix-cache`, `--test-ssd-cache`, `--test-idle-release`, `--test-mid-edit`.

## 8) O que isso muda no `llmh` — plano priorizado

O que já temos (confirmado no código): `MTLResidencySet` e zero-copy (`backend/src/nocopy.rs`, `gpu/src/pack.rs`), warmup no `serve.rs`, `prefix_disk_tier.rs` (LRU em disco, 1 arquivo por chave, sem CRC), `prefix_cache.rs` (exact/extend_hit/radix, spill para disco), `BatchEngine` (S4), `u8 group-16` (S3), argmax na GPU (R4), top-k na GPU (S8b), MTP adaptativo (`spec/depth.rs`) e `LookupPolicy` com gate por taxa — ou seja, o **gate de saída** deles nós já temos para lookup/MTP.

Lacunas reais, por ordem de custo/benefício:

1. **Formato do cache SSD + índice** (`server/src/prefix_disk_tier.rs`, `prefix_cache.rs`). Hoje: 1 arquivo por chave, `listdir` no boot, `disk_index` varrido linearmente, sem CRC, sem `F_NOCACHE`. Portar: arquivo único com header+índice persistido, registros com CRC32C, `pread` único, `F_NOCACHE`, hash table em vez de varredura linear. Ganho: load O(1), integridade, não suja o page cache; base para rolling-hash e stitch.
2. **Rolling hash de janela de 64 tokens + busca de sufixo** no cache (mesmo arquivo). Habilita achar cache que começa depois do início do prompt (caso de edição/compactação no meio do histórico do agente). Hoje só casamos prefixo exato/radix.
3. **Stitched resume** (reusar prefixo + sufixo, recomputar só o miolo). Primeiro **decompilar o laço no `main`** (ou reproduzir o teste `--test-mid-edit` deles) para entender como o sufixo preserva a paridade — em atenção causal normal ele depende do miolo; precisamos confirmar se é caso de posições fixas/janela local ou se há recomputo parcial do sufixo. Só portar depois de um teste offline de paridade (KL/top1/greedy).
4. **Pre-fault explícito dos shards no boot** (`serve.rs` / `pack.rs`): tocar todas as páginas mmap em 2 threads, blocos de 8 MiB, antes do warmup, e remontar o residency set. Medir TTFT frio antes/depois; log de GiB/s como eles.
5. **Idle release** (`serve.rs` / engine): depois de `N` s sem pedidos, liberar arena de prefill/scratch e (se houver) buffers de visão; realocar preguiçosamente no próximo pedido. Reduz memória wired quando o Mac está ocioso; medir o custo do primeiro pedido após idle.
6. **Thermal gate** antes de trabalho longo: ler `NSProcessInfo.thermalState` e pausar em passos de 5 s até 120 s quando aquecer; registrar no log para não contaminar benchmarks.
7. **Experts q2/q3 com rotação Hadamard/FWHT** (eles têm `q4_bg4_fwht256_batch`/`fwht1024_batch` e GEMVs `q4_moe_bg4_*`; nosso S3 é `u8 group-16`). Decode é limitado por banda: cortar bits dos experts roteados é o maior ganho potencial de decode, mas exige gate de qualidade (KL/top1) e kernel de GEMV trellis/BG4.
8. **PLE n-gram lookup na GPU** (`q4_ple_ngram_lookup`): hoje o gather é CPU → cópia para workspace a cada token (`gather_ple_for_batch`/`batch_engine`); mover o lookup para MSL remove uma sincronização/cópia por token.
9. **Verify/top-16 do draft na GPU** (`q4_dfl_lm_top16_p1`): estender `blk_top`/topk (S8b) para o passo de verify do MTP e evitar logits completos.
10. **`MTLBinaryArchive` (PSO cache em disco)**: hoje compilamos PSOs no boot (warmup); serializar o arquivo binário de pipelines corta o startup.
11. **DFlash2 (5 camadas) / DSpark (3 camadas)** como drafters alternativos ao MTP: complexidade alta; só investigar se a taxa de aceitação do MTP atual limitar.

## 9) Próximos passos possíveis com REA

- Decompilar o laço de stitched resume no `main` (procurar xrefs de `0x1001d3079`/`--test-mid-edit`) para fechar a dúvida do item 3.
- Decompilar o scheduler do servidor (`sub_1000f26e8`/`sub_1000f9a40`, ~107 KB cada) para ver o loop de batch contínuo e o `decode_gap_ms`.
- Analisar `botdev-local` (Go) com `inspect-go-binary` para entender download, flags e escolha de runtime.
- Comparar `botdev-metal` (M5) com o `mlx-serve` aberto (Zig) nos pontos de cache, batching e especulação — o tier 48 GB usa mlx-serve, então o código aberto é a referência direta para o nosso hardware.
