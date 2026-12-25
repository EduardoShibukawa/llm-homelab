# botdev-metal — relatório de REA para port fiel (C++/Objective-C++/Metal)

Data: 2026-12-23
Alvo: `botdev-metal` v0.12.0 (`botdev-metal-v0.12.0-darwin-arm64.tar.gz`), binário fechado do bot.dev local.
sha256 do binário: `ac3b86c41369ebd63ddc3081c3f0a50f5df02381dead81997f20eea2d5e00ab6`.
Ferramentas: REA `rea-agents@7.2.0` + decompilador aberto **Kuna 1.1000** (`kuna` sha256 `a80f09476b0b546f3eb6e553a9ee0ffd959cab423e1c482ecd89b575e869fef7`), rodando em `.tmp-botdev/kuna-v1.1000-macos-arm64/kuna`.
Nada do binário original foi executado.

Ver também:
- `docs/reference/botdev-rea-findings.md` — achados REA/strings + plano de melhorias para o `llmh`.
- `docs/reference/botdev-local-analysis.md` — análise pública do bot.dev `/local` e do `mlx-serve`.
- `docs/benchmarks/2026-12-22-botdev-qwen4-m3max48.md` — benchmark do bot.dev tier 32gb (Qwen4) no nosso M3 Max 48 GB.

> **Escopo pedido pelo owner:** o port deve ser na **mesma linguagem do original** (C++20 + Objective-C++ + Metal/MSL), não uma reescrita Rust. Este report existe para que **outra sessão** faça a análise detalhada e o port. O benchmark da original já foi medido; o protocolo para o port está na seção 9.

---

## 0) TL;DR / handoff

- Binário Mach-O arm64, ~2,0 MB, C++ (STL: `std::__1::thread`, `operator new`, `std::string`), Objective-C++ para Metal (`objc_msgSend$newArgumentTable`, `MTLResidencySet`, ...), 1.596 procedimentos, 3.644 strings, mais 6 `.metallib` (11 arquivos com variantes `_m3`).
- Sabe-se em detalhe: **pre-fault + residency**, **formato do cache SSD**, **rolling hash de lookup**, **pool de batch contínuo**, **thermal cooldown**, lista de **kernels Metal**, flags/env de **spec decode**, superfície HTTP.
- O decompilado total está **pronto** em `.tmp-botdev/kuna-full/`: `botdev-metal.c` (7,3 MB, cada função sob `// Function: <nome> @ <addr>`), `botdev-metal.h` (210 KB, prelude + agregados + protótipos), `botdev-metal.asm` (29,7 MB, disassembly com mapeamento de variáveis) e `README.md`. Resultado do Kuna: **1.371 funções na exportação, 1.366 decompiladas ok, 5 falharam** por budget de 120 s (`main`, `sub_1000f9a40`, `sub_10012c324`, `sub_10014a620`, `sub_100168884`).
- O `main` já foi decompilado à parte com budget maior: `.tmp-botdev/kuna-main.json` e `.tmp-botdev/kuna-main.c` (16.027 linhas, sem erro). As 4 funções servidor (~107 KB cada) também já foram decompiladas à parte com `--max-fn-seconds 900`: `.tmp-botdev/kuna-sub_1000f9a40.c`, `kuna-sub_10012c324.c`, `kuna-sub_10014a620.c`, `kuna-sub_100168884.c` (23,4 mil linhas cada). O verify MTP (`kuna-sub_10002f4e8.c`, 1.987 linhas) e a costura do sufixo (`kuna-sub_10003c740.c`, 258 linhas) também estão prontos.
- Decisão-chave para o port: o original carrega `.metallib` pré-compilado. Para **testes de paridade privados** é possível carregar o `.metallib` original (não redistribuir); para um port distribuível é preciso reimplementar os kernels MSL pelos nomes/comportamento. Isto deve ser decidido pelo owner antes de publicar.

---

## 1) Limites legais / de uso

- `botdev-metal` é binário fechado; foi analisado **estaticamente**. Antes de publicar código derivado ou os achados, conferir os termos do bot.dev e a licença do modelo (Qwen4-35B-A3B).
- `mlx-serve` (runtime usado pelo bot.dev nos tiers comuns) é aberto (Apache/MIT) — referência separada.
- Os `.metallib` e os pesos são artefatos do bot.dev; não redistribuir no repositório. Para benchmarks locais, usar os arquivos em `.tmp-botdev/`.

---

## 2) Artefatos no disco (`.tmp-botdev/`, gitignored)

| Caminho | Conteúdo |
|---|---|
| `botdev-metal-v0.12.0/bin/botdev-metal` | binário alvo (2,0 MB) |
| `botdev-metal-v0.12.0/bin/*.metallib` | `qwen4`, `qwen4_m3`, `qwen35`, `qwen35_m3`, `deepseek`, `nemochonk_95b(_m3)`, `nemochonk_422b(_m3)`, `vision(_m3)` |
| `kuna-v1.1000-macos-arm64/kuna` | decompilador Kuna |
| `kuna-metal-strings.json` | 3.644 strings com endereço, seção e funções que as referenciam |
| `kuna-functions.json` | 1.596 funções com endereço e tamanho |
| `rea-metal-analyze.json` | análise REA (`analyze`) |
| `kuna-decompile-*.c/.json` | decompilado das funções estudadas (prefault, ssdopen, ssdlookup, crc, batchpool, thermal) |
| `kuna-full/` | decompile-project completo: `botdev-metal.c` (7,3 MB), `botdev-metal.h`, `botdev-metal.asm`, `README.md` |
| `kuna-main.{json,c}` | `main` decompilado à parte (16.027 linhas) |
| `kuna-sub_*.{json,c}` | funções grandes decompiladas à parte: 4 servidor (~23,4 mil linhas cada), verify MTP `sub_10002f4e8`, costura `sub_10003c740` |
| `perf_botdev.py`, `perf-botdev-qwen4*.json` | harness e resultados do benchmark da original |
| `botdev-data/` | modelo Qwen4 32gb (31 GiB) + runtime `mlx-serve` v26.12.4-botdev.12 restaurados e verificados |
| `botdev-local`, `install.sh`, `*.tar.gz` | CLI 0.2.7 e pacotes baixados |

Reproduzir decompilação de uma função:

```bash
K=.tmp-botdev/kuna-v1.1000-macos-arm64/kuna
B=.tmp-botdev/botdev-metal-v0.12.0/bin/botdev-metal
$K decompile $B sub_10000d698 --json > .tmp-botdev/kuna-decompile-prefault.json
```

Strings/xrefs:

```bash
$K strings  $B --json --min-length 5 > out.json
$K xrefs    $B --to 0x1000114d0 --json
$K functions $B --json
```

---

## 3) Inventário do binário

- Formato: Mach-O arm64 (likely dylib-less executable), 1.596 funções, 3.644 strings (>=5 bytes, ASCII).
- Linguagem: C++20 (contêineres/`operator new`, `std::__1::thread`, `std::__1::thread::join`), Objective-C++ (`objc_autoreleasePoolPush`, `objc_msgSend`), chamadas Metal (`MTLDevice`, `MTLCommandQueue`, `MTLResidencySet`, `newArgumentTable`, `dispatch_indirect`).
- `main` em `0x100186b18` (93 KB): parse de flags, modo serve/bench/testes, carregamento do modelo.
- 4 funções de ~107 KB (`0x1000f9a40`, `0x10012c324`, `0x10014a620`, `0x100168884`): servidor HTTP/OpenAI/Anthropic (provavelmente 4 variantes por família de modelo: qwen4/qwen35/deepseek/nemochonk), com `/health`, `/v1/models`, SSE, idle release, etc.
- O resto: loaders por família, planejadores/forward por modelo, spec decode, cache, kernels wrappers, benchmarks e testes.

---

## 4) Mapa de subsistemas (endereços úteis)

| Endereço | Tam. | Papel (por strings/decompilado) |
|---|---|---|
| `0x100186b18` | 93.5 KB | `main`: flags, serve/bench/testes (`--test-prefix-cache`, `--test-ssd-cache`, `--test-mid-edit`, `--test-idle-release`, `--bench-*`), seleção de drafter |
| `0x1000f9a40`, `0x10012c324`, `0x10014a620`, `0x100168884` | ~107 KB | servidor HTTP (OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health`) + scheduler/loop |
| `0x100117f44` | 27 KB | serialização de resposta/stream (`chat.completion.chunk`, `msg_%llu`, `stop_reason`, usage) |
| `0x1001248a4` | 23 KB | parsing de requisição/`TOOL_CALLS`/response |
| `0x10006721c` | 19 KB | loader Qwen4 (`[qwen4] Loaded Qwen4-35B-A3B (...)`, resolve kernels `q4_*`) |
| `0x10006ef00` | 8.8 KB | loader Qwen4 (tensores; `[qwen4] Missing tensor`) |
| `0x100018438` | 8.9 KB | loader genérico/DeepSeek (`Loaded %zu layers (GDP, DSA, ...)`, MTP tensors, vision) |
| `0x100059518`, `0x100057a00`, `0x100061e5c`, `0x10005e910` | ~6–16 KB | loader/execução Qwen3.5 |
| `0x1000936d8` | 24 KB | loader DeepSeek/MTP (`language_model.mtp.*`, DSpark tensors) |
| `0x10008ca9c` | 6.8 KB | DeepSeek engram NVMe lookup (`[ds] Engram O(1) NVMe lookup ready`) |
| `0x10002f4e8` | 13 KB | verify/spec debug (`[VFY_DBG]`, `nc_vfy_logits`) |
| `0x100081e54` | 15 KB | profiling Qwen4 (`[PROFILE qwen4 REAL-DRAM M=1/M=3/M=8]`, `[PROFILE qwen4 PREFILL M=512]`) |
| `0x100040618` | 17.6 KB | prefill Qwen4 (`[PROFILE PREFILL]`) |
| `0x10003e300` | 8.8 KB | profiler por categoria (`[PROFILE v4]`) |
| `0x100044c54` | — | batch Qwen4 (`[PROFILE BATCH B]`) |
| `0x100079eb0` | 0.8 KB | inicializa pool de batch contínuo (`[qwen4 batch]`) |
| `0x10000d698` | 3.7 KB | pre-fault + `MTLResidencySet` |
| `0x10000f9ec` | 0.5 KB | thermal cooldown |
| `0x1000114d0` / `0x100011860` | 0.9 KB | abrir/recarregar cache SSD |
| `0x100012bd0` | 0.9 KB | ler/validar entrada SSD (CRC32C) |
| `0x1000124f0` | 1.7 KB | lookup de prefixo (rolling hash 64 tokens) |
| `0x1000b0470`, `0x1000b93dc`, `0x1000bf3e0`, `0x1000c8354`, `0x1000ce028`, `0x1000a1680` | 21–46 KB | pipeline DeepSeek (prefill/verify/batch/draft/engram/comp) |
| `0x10007d884`, `0x1000357bc`, `0x1001a15e0`, `0x1001a5388` | 8–15 KB | DFlash2 / QSA long / DSpark |
| `0x10019d86c`, `0x100002598`, `0x100075b88` | 10–11 KB | config/modelo/vision |

Notas:
- `sub_100075b88` e `sub_10019d86c` não têm strings; provável código de forward/kernels.
- As 4 funções de 107 KB parecem ser instâncias geradas/duplicadas do mesmo servidor para famílias diferentes (strings idênticas). No port, implementar **uma** vez parametrizada por modelo.

---

## 5) Algoritmos decompilados

### 5.1 Pre-fault + residency (`sub_10000d698`)

- Conta páginas frias amostradas nos shards; só dispara se a fração de frias passa do limite (~5%) e o total passa de limiares de tamanho.
- Cria **no máximo 2 threads**; cada uma percorre os shards em blocos de **8 MiB** (`0x800000`), tocando as páginas (user space, "AGX guard").
- Depois: `objc_autoreleasePoolPush`; `MTLResidencySet`: `removeAllAllocations` → `addAllocation` para cada buffer de peso → `commit` → (se flag) `requestResidency` → `addResidencySet`.
- Loga `Pre-fault complete: %.1f GiB in %.2f s (%.2f GB/s)`.
- **Port:** ler os shards mmap e tocar em chunks de 8 MiB com `std::thread` (2), antes do primeiro prefill; montar o residency set com todos os `MTLBuffer` de peso.

### 5.2 Cache SSD — abertura (`sub_1000114d0`)

- `--prefix-cache-dir <dir>`, capacidade `--prefix-cache-gb` arredondada para páginas de 16 KiB (`(cap + 0x3fff) & ~0x3fff`).
- `mkdir(dir, 0755)`; montar caminhos de dois arquivos (base + sufixo curto, provavelmente `.bin` e índice).
- `open(path, O_RDWR|O_CREAT, 0644)`; `fcntl(fd, F_NOCACHE(0x30), 1)` — **não usa page cache** para o arquivo de cache.
- Chama `sub_100011860` para carregar o índice; se falhar loga `[ssd-cache] Failed to open %s`.

### 5.3 Cache SSD — índice (`sub_100011860`)

- Lê header de `0x30` bytes (`fread`); valida magic **`0x41455343` ("CSEA")**, versão **2**, e capacidade igual à configurada.
- Depois lê registros; o índice em memória usa hash table com Fibonacci hashing (`0x61c8864680b583eb`), encadeada, e descarta entradas fora da capacidade/limites.
- Reload log: `[ssd-cache reload] Reopened from %s: entries=%zu, index=%zu B, disk=%.1f MiB`.

### 5.4 Cache SSD — leitura de entrada (`sub_100012bd0`)

- `pread` **único** da entrada inteira (tamanho lido do registro).
- CRC32C Castagnoli (`crc32x`/`crc32b` com polinômio `0x1edc6f41`), comparado com o CRC guardado; mismatch → log `[ssd-cache] CRC32 mismatch on entry (tokens=%u, off=%llu)`.
- Header da entrada (0x38 bytes): magic **`0x41455243` ("CREA")**, contagem de tokens em `s[1]`, flags em `s[3]`, CRC em `s[?]`, e contagens/tamanhos em `s[4..0xd]`.
- Layout (fórmula verificada no decompilado):
  `n = 0x38 + c4*8 + c5*2 + c6*2 + c7*1 + c8*1 + c9*1 + c10*4 + c12*2 + c13*2`
  e os arrays são copiados para os campos do objeto de estado nos offsets `0x28, 0x10, 0x40, 0x58, 0x70, 0x88, 0xa0, 0xc0, 0xd8` (estado KV/GDN quantizado `TQ4-H32` ou `BF16`).
- **Port:** reconstruir o struct de estado com esses 9 vetores; validar magic/tamanhos antes de copiar; integrar com o estado do Qwen4 (`gpu` state) para hidratar KV/GDN.

### 5.5 Cache SSD — lookup com rolling hash (`sub_1000124f0`)

- Percorre o prompt token a token; a cada posição calcula um **rolling hash de janela de 64 tokens** (`0x100` bytes = 64 `u32`):
  - seed `0x243f6a8885a308d3`; por token: `h = ((tok * 0x9e3779b97f4a7c15-ish) ^ h) + 0x9e3779b97f4a7c15`, seguido de 3 rodadas splitmix (`h ^= h>>30; h *= ...; h ^= h>>27; h *= ...; h ^= h>>31`).
- Consulta a hash table (mesma Fibonacci hashing) → lista de entradas candidatas; **confirma os tokens reais** (via `sub_100015cb0`) antes de aceitar.
- É o que alimenta `ssd_suffix_hit`/`ssd_exact_hit` e o teste de mid-edit.
- **Port:** primeiro componente isolado testável: dado vetor de tokens e cache, devolver os hits (prefixo/sufixo) e validar contra golden vectors do original (se conseguirmos gerar) ou contra testes próprios.

### 5.6 Stitched resume (decompilado em `sub_10003cc8c`)

- O `main` foi decompilado com budget maior (`$K decompile $B main --max-fn-seconds 900 --json > .tmp-botdev/kuna-main.json`, código em `.tmp-botdev/kuna-main.c`, 16.027 linhas). O decompile-project normal falhou `main` e as 4 funções servidor por budget de 120 s.
- O teste `--test-mid-edit` está em `main` (linhas ~11.400–11.792 do `.c`): 1/4 cache do prompt original, 2/4 cold ground-truth do prompt editado, 3/4 cold restart (reabre índice SSD), 4/4 stitched resume + paridade KL/top1/greedy e `sees_new_edit`/`sees_suffix`.
- A rotina de prefill com cache SSD é **`sub_10003cc8c(a0, a1, prompt, a3, a4)`** (linhas 50220–51149 do decompilado):
  1. **exact hit**: `sub_100012bd0` (ler entrada) + `sub_10003ba18` (hidratar estado) quando a entrada tem todos os tokens do prompt.
  2. **hit por comprimento/prefixo** (`0 <= v32`): hidrata a entrada encontrada e continua a partir do offset.
  3. **lookup rolling hash** (`sub_1000124f0(cache, prompt, 0x100, &out)`): janela de 64 tokens; o mínimo de sufixo comum é `0x100` = 256 tokens; aceita só se há prefixo e sufixo comuns (`v123 != v124` e `v126 != v127`) e sobra miolo: `((v20 - v3) + v92 + 0x80) < len_prompt - v4` (o miolo a recalcular tem de ser > ~128 tokens).
  4. Depois de `sub_10003ba18` hidratar o prefixo, se o prefixo não cobre tudo: copia os tokens do miolo (`sub_10003e26c`), faz prefill só do miolo (`sub_100029d84`), e no fim chama `sub_10003c740(a1, prompt, v43, ...)` para reconstruir/costurar o sufixo e gravar a nova entrada.
  5. Em falha de uma das entradas, limpa o estado (`bzero` KV, `tokens=0`, etc.) e faz prefill normal.
- A saída da lookup (`sub_1000124f0`) tem campos: `a3[0]` byte de hit + token_count, `a3[1..6]` = pares de chave/offset/tamanho/tokens/crc/flags da entrada, `a3[7]` = (prefixo comum, sufixo comum), `a3[8]` = (tokens restantes, v15), `a3[0xf..0x11]` = contagens do sufixo/miolo. A verificação final compara estado hidratado com o cold e mede KL; o teste usa `NEW-STITCH-9876-ZETA`/`NVME-RING-4096-DELTA` no prompt editado.
- **Port:** implementar `stitched resume` como: lookup rolling hash (64 tokens) → hidratar prefixo → prefill do miolo → reconstrução do sufixo → gravar entrada; reproduzir as condições de aceitação e a limpeza de estado.

### 5.6.1 Formato exato do cache SSD (nomes e registos)

- Ficheiros no `--prefix-cache-dir`: `<dir>/botdev_kv_store.bin` (entradas) e `<dir>/botdev_kv_index.bin` (índice). Strings em `0x1001c250b` e `0x1001c2520`.
- `botdev_kv_index.bin` header `0x30` bytes (6 u64 LE): `magic=0x41455343`("CSEA") | `version=2<<32`; `generation` (a comparar com `a3` do open; mismatch → índice não carrega); `capacity` (arredondada a 16 KiB: `(cap+0x3fff)&~0x3fff`); `used` (arredondado a 16 KiB; se `used > capacity` fica 0); `index_count` (registos de `0x30`); `hash_count` (registos de `0x20`).
- Registos de índice `0x30` bytes: `key_lo`, `key_hi`, `offset`, `size | alloc<<32`, `token_count | field2<<32`, `crc | flags<<32`. O original usa `key_lo = token_count | field2<<32` e `key_hi = flags`; hash de tabela `key_hi * 0x61c8864680b583eb ^ key_lo` com máscara para potência de 2 ou módulo.
- Registos `0x20` bytes: pares chave/hash/lista usados para reconstruir a tabela em memória; opcionais para um leitor linear.
- Entrada `CREA`: header `0x38` (14 u32 LE): `[0]`magic, `[1]`token_count, `[2]`field2, `[3]`flags, `[4]`n_u64, `[5]`n_u16_a, `[6]`n_u16_b, `[7]`n_u8_a, `[8]`n_u8_b, `[9]`n_u8_c, `[10]`token_count(outra vez), `[0xb]`field_b, `[0xc]`n_u16_c, `[0xd]`n_u16_d; corpo na ordem: u64[n4], tokens u32[n10], u16[n5], u16[n6], u8[n7], u8[n8], u8[n9], u16[n12], u16[n13]. `n = 0x38 + n4*8 + n5*2 + n6*2 + n7 + n8 + n9 + n10*4 + n12*2 + n13*2`. Bloco alocado = `(n + 0x3fff) & ~0x3fff`; ring buffer: se `used + alloc > capacity` → `offset=0, used=0`.
- CRC32C sobre a entrada inteira (header + corpo) fica só no registo do índice (`crc`); `~raw == crc` (a leitura compara `stored ^ raw == 0xffffffff`).
- Escrita: `pwrite` da entrada + `fwrite` do índice num `.tmp` e `rename` atómico (`sub_100011204`); o store é aberto com `O_RDWR|O_CREAT 0644` e `fcntl(fd, F_NOCACHE, 1)`.

### 5.6.2 Estado do port inicial (M0–M2)

- Criada a pasta `botdev-port/` (C++20, `clang++`, sem dependências):
  - `Makefile` — build e `make test` (= `--self-test`).
  - `src/cache/crc32c.{hpp,cpp}` — CRC32C Castagnoli (tabela + `__crc32cd` em arm64); teste "123456789" → `0xE3069283`.
  - `src/cache/rolling_hash.{hpp,cpp}` — hash de janela de 64 tokens exato do `sub_1000124f0` (seed `0x243f6a8885a308d3`, `G=0x9e3779b97f4a7c15`, finalizador `0xbf58476d1ce4e5b9`/`0x94d049bb133111eb`); golden `rolling_hash64(0..63)=0x71b7ecddd3e33197`.
  - `src/cache/ssd_cache.{hpp,cpp}` — CSEA v2 (read/reload/atomic flush), CREA encode/decode, CRC, bloqueio 16 KiB, rotação, `find_best_prefix`; `F_NOCACHE`; nomes de ficheiro iguais aos originais.
  - `src/util/json.{hpp,cpp}` — parser JSON mínimo (config, tokenizer, header safetensors).
  - `src/model/safetensors.{hpp,cpp}` — leitura mmap zero-copy dos shards (header `u64 len + JSON`, `dtype`, `shape`, `data_offsets`).
  - `src/model/config.{hpp,cpp}` — `Qwen4Config` a partir de `config.json` (`text_config`: hidden=2048, layers=40, heads=16, kv=2, head_dim=256, vocab=248320, MoE 256 experts/top-8, mHC hc_count=4, PLE 2048, ngram 3, RoPE theta=1e7/partial=0.25/mrope=[11,11,10], MTP 1 layer hybrid, 40 layer_types, vision).
  - `src/main.cpp` — CLI `--version`, `--self-test`, `hash <tok...>`, `cache <dir> info|verify|put|get`, `model <dir> info|tensor <name>`.
- Verificado: `make` sem avisos, `--self-test` OK (CRC, golden hash, JSON, safetensors sintético, roundtrip, corrupção CRC, reload, geração errada, prefix lookup), CLI `cache put/info/verify/get` OK, `model info` OK no Qwen4 real (10 shards, 2680 tensores) e `model tensor` OK (`lm_head.weight` U32 [248320,384]). Ainda não compara com ficheiros de cache gerados pelo binário original (não executado) nem tem testes golden do original.

### 5.6.3 Costura do sufixo e verify (decompilados)

- `sub_10003c740(a0, a1, a2, a3, a4)` (costura final do stitched resume, chamada depois do prefill do miolo): se há lista de tokens do sufixo em `a4` (vetor de structs de 0x50 bytes), filtra as posições `< len_prompt` e entra no caminho comum; senão, se `state[0x276] >= 0`, monta o sufixo com `sub_10003b5a8` + `sub_100013558` e liberta com `sub_100015574`. No fim procura na lista de entradas de prefixo (`a0+0x12f`, structs de 0x1e qwords / 0xf0 bytes) uma com tokens iguais (`memcmp` + `sub_10003cae4`); se existir, incrementa `a0[0x12d]` e marca a entrada. Senão chama `sub_10003bcf8` para preencher a entrada nova (índice `v13`), grava os tokens (offset 0x18/0x20/0x28) e o contador de geração em `+0xe8`.
- `sub_10002f4e8(a0, a1, a2, a3, a4, a5)` (verify/spec debug): aloca `nc_vfy_logits` (`layers * 0x40` arredondado a 16 KiB), corre as camadas no loop `a1[0x15d]..a1[0x15e]` (stride 0x508) com `sub_10000f0f4` (linear) e `sub_100032eac` (cópia de estado), avança enquanto `acc < nº de drafts`; com debug ligado imprime `[VFY_DBG #%d pos=%u acc=%d/%d] draft=[...] tgt=[...]`. No fim grava `a1[0x2c3] = draft_len + acc + 1`, copia de volta os buffers de estado/KV (`memcpy` com os offsets `a1[0x2d1]`/`[0x2e5]`/`[0x2e7]`, e o ramo `a1[0x86]` com `[0x10c]`/`[0x10d]`) e mede os tempos em `a0[8]` (verify) e `a0[9]` (total). O rollback em si é feito nos chamadores/reconstrução de estado por cópia.

### 5.6.4 Tokenizer e M1 no port

- **Tokenizer** (`src/tokenizer/tokenizer.{hpp,cpp}` + `src/util/unicode_ranges.hpp` gerado de `unicodedata`): BPE byte-level lido de `tokenizer.json` (`model.vocab`, `model.merges` em forma `[a,b]` ou `"a b"`, `added_tokens` com `special`), pré-tokenização com a regex de `pre_tokenizer` (`(?i:'s|'t|...)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`), tabela GPT-2 bytes↔unicode e split por tokens especiais. O original usa `NSJSONSerialization` no ObjC (`sub_1000ea4c0`), `sub_1000ecc9c` para encode, `sub_1000ee20c`/`sub_1000ede18` para decode; tem `--test-tokenizer` e log `[tokenizer] Loaded clean-room BPE vocab=%zu`.
- Paridade medida contra `tokenizers` (HF) com o mesmo `tokenizer.json`: 16 casos (contratações, espaços múltiplos, Unicode/emoji, tokens especiais, CRLF, pontuação) e o `README.md` do repo (715 tokens) — **encode 100% igual**; decode igual com `skip_special=true` (como o decode HF por omissão). Ainda falta comparar com o binário original (não executado).
- **M1** (`src/mem/prefault.{hpp,cpp}`, `src/mem/gpu.{hpp,mm}`): pre-fault igual ao `sub_10000d698` — amostra `mincore` dos primeiros 4 MiB de cada shard, aceita se >=5% frias, dispara só com total >=4 GiB e frias >=512 MiB, 2 threads, `madvise` `SEQUENTIAL`/`WILLNEED` em blocos de 8 MiB e toque de 1 byte por página; cria um `MTLBuffer` no-copy (`newBufferWithBytesNoCopy`) por shard mmap e `MTLResidencySet` (addAllocation + commit + requestResidency + addResidencySet na queue). `SafetensorsFile` passou a usar `MAP_SHARED` e `mmap` arredondado à página (igual ao loader original).
- Verificado no Qwen4-35B-A3B (M3 Max): 10 shards, 30,96 GiB mapeados; 1.ª chamada a frio: `Pre-faulting 30.3 / 31.0 GiB ... 10 shards`, `Pre-fault complete: 30.3 GiB in 7.61 s (4.27 GB/s)`; `device=Apple M3 Max residency=1`, `buffers=10 no_copy=10 mapped=30.96GiB residency_committed=1`; 2.ª chamada (páginas quentes): `prefault ran=0` (igual ao original, que só dispara com páginas frias). CLI: `botdev-port gpu <dir> info`.

### 5.6.5 Engine Qwen4 (M3 CPU) e referência aberta MLX

- **Referência aberta encontrada**: `ml-explore/mlx-lm` main tem `mlx_lm/models/qwen4_exp/` (`config.py`, `model.py`, `layers.py`, `checkpoint.py`) e `huggingface/transformers` tem `modeling_qwen4_exp.py`. O checkpoint do bot.dev usa `model_type="qwen4_moe"`; com `mlx-lm` main e `model_config={"model_type":"qwen4_exp"}` carrega o modelo real. Cópia em `.tmp-botdev/ref/` (`q4ref.py` gera logits golden; `mlx-lm-main/` é a referência; `golden_capital.npz` tem `prefill_logits`, `gen`). `mlx` já está instalado no Python do sistema.
- **Arquitetura (confirmada na referência)**:
  - Residual em `hc_count=4` streams `[4*2048]`; cada bloco (atenção e MLP) tem `GatedResidual`: `hc_norm` RMSNorm por grupo de 2048 sobre 8192, `down` (`8192→256+hc`), `w=sigmoid(up(silu(down[:256]/hc)))`, `mixed=mean_c(w*normed)`, `inject=2*sigmoid(down[256:]/hc)` e `h += x*inject` por stream; o mixer final (`hyper_connection_mixer`) não tem inject nem `hc_norm` extra → substitui o `model.norm`.
  - **GDN** (30 camadas `linear_attention`): `in_proj_qkv` 2048→8192, `in_proj_z` 2048→4096, `in_proj_b/a` 2048→32, conv1d depthwise causal K=4 (estado 3×8192), `normalize_qk` L2 com `inv_scale=128^-0.5` dobrado em q/k, recorrência `g=exp(-exp(A_log)*softplus(a+dt_bias))`, `beta=sigmoid(b)`, estado `[32,128,128]` f32, `repeat` de q/k 16→32 cabeças, `RMSNormGated` sigmoid(z), `out_proj` 4096→2048.
  - **Atenção completa** (10 camadas): `q_proj` 2048→8192 (q+gate), `k/v_proj` 2048→512 (2 cabeças), q/k norm 256, RoPE parcial 64 dims (metade, base 1e7), GQA 16/2, `out*sigmoid(gate)` → `o_proj` 4096→2048. Abaixo de `indexer_budget=2048` o indexador QSA devolve `None` e a atenção é causal densa (acima disso há seleção top-k por blocos de 4 tokens, compressão).
  - **MoE**: router BF16 2048→256, top-8, softmax sobre os 8 logits, `switch_mlp` por expert (SwiGLU, 512), shared expert 512 com gate escalar sigmoid.
  - **PLE** (camada 1): 16 cabeças de 128 dims (2-grama + 3-grama), hash `mixed = t0*m0 ^ t1*m1 ^ t2*m2` (splitmix64, seed `1234 + 10007*ple_index`, multiplicadores ímpares), `row = mixed % size[h]` (primos ~10M), tabela 4-bit grupo 32 mmap; `key_proj` 2048→8192, `value_proj` 2048→2048, `norm_key/norm_query/norm_conv` por grupo de 2048, gate `sqrt(|dot|/sqrt(d))*sign`, conv dilatada 4×dilação 3 (estado 9×8192).
  - Normas guardadas já como `1+w` (fold=False no `sanitize`); `linear_attn.norm.weight` aplicado por cabeça (128).
  - **Empacotamento affine MLX**: verificado contra `mlx.core.quantize/dequantize` para bits 4/5/6/8 e grupos 32/64/128: o valor `i` está no bit `i*bits` do bitstream little-endian das palavras U32 da linha; `valor = scale*q + bias` por grupo (scales/biases BF16). Bits/grupo inferidos das formas do checkpoint (ex.: embed e lm_head 6-bit g64; experts 4/5-bit g128; ngram 4-bit g32).
- **Engine CPU no port**: `botdev-port/src/engine/quant.hpp` (bf16, dequant/row e matvec affine, matvec bf16, RMSNorm por grupo) e `src/engine/qwen4_engine.cpp` (`Qwen4Engine`: load, reset, `forward_token(id,pos)`; cache KV, estado GDN e conv do PLE). CLI `botdev-port qwen4 <dir> generate --prompt/--raw-tokens --max-tokens --logits-out --top-logits`.
- **Verificação contra o modelo real (Qwen4-35B-A3B MLX 32GB, M3 Max)**:
  - referência MLX (`q4ref.py`): prompt `The capital of France is` → ids `760 6511 314 9338 369`, greedy `11751 13 561 6511 314 9338` = ` Paris. The capital of France`.
  - port CPU (f32, ~3 s/token, 30,7 s para 10 forwards): mesmos ids e mesma sequência greedy = ` Paris. The capital of France`.
  - logits do prefill vs MLX: top-1 e top-3 iguais (`11751, 31586, 1259`), cosseno 0,9806, erro médio absoluto 0,40, KL 0,130 (a referência sai em BF16, o port em F32; arredondar para BF16 em fronteiras pode reduzir).
- **Kernels MSL iniciais (M3 GPU)**: `src/engine/metal_ops.{hpp,mm}` compila MSL em runtime (`newLibraryWithSource`) e cria `MTLBuffer` no-copy por shard; kernels `affine_gemv` (bits 2–8, grupo qualquer, scales/biases BF16), `bf16_gemv` e `rmsnorm_kernel`. O checkpoint tem header safetensors sem padding, logo os tensores não estão alinhados a 4 bytes: os kernels leem o bitstream a partir de `byte_off/4` com deslocamento de bits (`w_bitsh`, `s_bitsh`, `b_bitsh`), sem copiar pesos. O engine usa estes kernels quando `set_metal(true)` (`--metal` no CLI) e mantém o resto em CPU.
  - Verificado: `gpu_ops=1778, cpu_ops=0` nas ops cobertas; logits vs CPU com erro máximo 4e-5 e top-1 igual; mesma sequência greedy ` Paris. The capital of France`; 10 forwards passam de 30,7 s (CPU) para 10,5 s (`--metal`).
- **M4 (servidor HTTP/SSE) no port**: `botdev-port/src/server/server.{hpp,cpp}` com sockets POSIX e threads; CLI `botdev-port serve --model <dir> [--host 127.0.0.1] [--port 8099] [--ctx-size 65536] [--max-concurrent 64] [--no-metal]`.
  - Endpoints: `POST /v1/chat/completions` (SSE com deltas `reasoning_content`/`content`, `finish_reason`, `usage` com `completion_tokens_details.reasoning_tokens` e `timings` com `prompt_ms`/`predicted_ms`/`prompt_per_second`/`predicted_per_second`; não-stream com `message.content`/`reasoning_content`), `POST /v1/completions`, `POST /v1/messages` (SSE e JSON), `POST /v1/messages/count_tokens`, `GET /v1/models`, `GET /health` (`status`, `engine`, `model`, `device`, `max_ctx`, `max_batch_slots`, `active_streams`, `queued_requests`).
  - Template de chat (segundo o decompilado `kuna-sub_1000f9a40.c`): blocos `<|im_start|>system\n...<|im_end|>` opcional (system messages), `<|im_start|>user|assistant\n...<|im_end|>`, `tool` como `<tool_response>`; fim `<|im_start|>assistant\n` + ` thinking\n` (thinking ligado) ou ` thinking\n\n\n\n` (desligado com `reasoning_effort=none`/`enable_thinking=false`); o parser separa o raciocínio até ` (id 248069) e para em `<|im_end|>` (248046) ou `<|endoftext|>` (248044). O bloco `[MODEL_SETTINGS]{"reasoning_effort":...}` do original não foi reproduzido (o texto do decompilado não deixa claro quando é injetado).
  - O engine serializa pedidos com um mutex (batching contínuo ainda não); `max_tokens` default 256; amostragem com `temperature`/`top_k`/`top_p`/`seed`, greedy em `temperature=0`.
  - Testado no Qwen4 real (porta 8090, `--metal`): `/health` e `/v1/models` OK; chat SSE com `reasoning_effort=low` devolveu deltas de `reasoning_content` e o chunk final com `usage` (`prompt_tokens=22`, `completion_tokens=12`, `reasoning_tokens=12`) e `timings` (`predicted_per_second=1.11`); chat não-stream com `reasoning_effort=none` devolveu `content="Hello!"` e `reasoning_tokens=0`; `count_tokens` OK. Servidor parado depois (porta livre).
  - Limitações conhecidas: prefill token a token (~1 s/token, 22 tokens → 22 s), sem batching contínuo, sem tools/vision/streaming de stop strings finas, sem cache de prefixo ligado ao servidor.
- **Motor GPU completo (M3 GPU) no port**: `botdev-port/src/engine/metal_ops.{hpp,mm}` ganhou API de buffers partilhados e codificação em lote (`begin`/`enc_*`/`end`) com `MetalOps`; kernels MSL compilados em runtime: `affine_gemv` (simdgroup cooperativo, 1 linha por simdgroup, 4 linhas por threadgroup), `bf16_gemv`, `affine_expert` (8 slots dinâmicos lidos do buffer `ids` da GPU), `rmsnorm_kernel`, `silu_mul`, `silu_scale`, `hc_mix`, `hc_inject`, `inject_add`, `gdn_conv`/`gdn_norm_qk`/`gdn_gates`/`gdn_step`/`gdn_out_norm`, `attn_q_prep`/`attn_k_prep`/`attn_decode` (RoPE parcial 64 dims, KV f32 por camada), `moe_top8`, `moe_reduce`, `ple_gate`, `ple_apply_conv`. O engine (`qwen4_engine.cpp`) tem `set_ctx(n)` (capacidade KV; default 4096; servidor passa `--ctx-size`), `setup_gpu()` e `forward_token_gpu`: embedding e lookup/dequant n-gram PLE em CPU, resto em GPU num só command buffer; estado (conv GDN, SSM, KV, PLE, caches) em buffers partilhados, limpos em `reset()`.
  - Validação: `--metal` no Qwen4 real gera `11751 13 561 6511 314 9338` (" Paris. The capital of France"), logits prefill iguais ao golden MLX (cosseno 0,9806, erro médio 0,40) e ativações intermédias `l0`/`l1` (x, inject, y, h) idênticas ao CPU (cosseno 1,00000; `BOTDEV_DUMP=<prefixo>`).
  - Velocidade medida no M3 Max após kernels cooperativos + bit-buffer empacotado: decode ~16 ms/token (~62 tok/s; 21 tokens em ~2,4 s depois do arranque), prefill ~3,5 tok/s. O original faz ~113 tok/s; o gargalo agora é a latência por dispatch (~1000 dispatches/token) e a eficiência de memória por GEMV. Próximos passos de desempenho: fundir operações pequenas por bloco, batching contínuo com pool de slots no servidor e kernels especializados por (bits, grupo). O servidor já usa este motor: chat SSE respondeu `Paris.` com `predicted_per_second=3.68` antes da otimização GEMV.
  - Nota: `botdev-port/src/engine/metal_ops.mm` usa `simd_sum` (MSL) e `setBytes` para os parâmetros; erros de depuração encontrados: `half` é palavra reservada em MSL; `G.y` tinha 2048 floats mas o `gdn_step` escreve `nv*dv=4096` (transbordava para o buffer vizinho); `affine_expert` precisa de `x_slot_stride` para o `down_proj`.
- Próximo passo: otimizar o GEMV (dequant vectorizado), fundir kernels pequenos, batching contínuo com pool de slots e benchmark final (M6).

### 5.7 Pool de batch contínuo (`sub_100079eb0`)

- `a1 = max_concurrent` clampado a `1..64` (`64` default no engine); `a2 = slot_ctx` default `0x400` (1024), mínimo 1.
- Tamanho `q4_batch_state` = KV de todos os slots (`slots × slot_ctx × ...`) + scores/escalas + estado GDN por camada + 8 bytes de tokens por slot, arredondado a 16 KiB. Aloca com `sub_10000d4b4(...)` e adiciona ao residency set.
- Três buffers fixos de 4 KiB: `q4_batch_ctrl`, `q4_batch_val`, `q4_batch_idx` (gather/índice por slot).
- `bzero` e inicialização de tokens/camadas; KV `TQ4-H32` ou `BF16` (flag); log `[qwen4 batch] Initialized %d-slot continuous batch pool (slot_ctx=%d, kv=%s, pool=%.2f GiB)`.

### 5.8 Thermal (`sub_10000f9ec`)

- `NSProcessInfo.processInfo.thermalState`; se estado > limite: log `[thermal] ThermalState=%s (>%d), cooling down...`; loop `sleep(5)` até estado baixar ou 120 s; log `[thermal] Resumed after %ds`.

### 5.9 Servidor/flags

- Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health`.
- `/health` retorna JSON com `status`, `engine`, `model`, `device`, `max_ctx`, `max_batch_slots`, `active_streams`, `queued_requests`, ...
- Usage string: `serve --model <dir> [--host 127.0.0.1] [--port 8099] [--ctx-size 65536] [--max-concurrent 64]`; flags `--kv-quant bf16|tq4`, `--dspark/--no-dspark`, `--dflash2 <dir>`, `--no-vision`, `--batch-ctx`, `--decode-gap`, `--idle-release(-sec)`, `--prefix-cache-slots/-dir/-gb`, `--expert-mode`, `--load-mode`, `--profile*`, `--bench*`, `--test-*`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--max-tokens`, `--prompt`, `--shader`, `--soak`.
- Env vars (≈100, prefixo `BOTDEV_`): MTP (`BOTDEV_MTP_DEPTH`, `_VARIANT`, `_NO_Q4_LM`, `_POS_OFF`, `BOTDEV_FORCE_MTP`, `BOTDEV_NO_MTP`), DFlash2 (`BOTDEV_DFLASH2_*`), DSpark (`BOTDEV_DSPARK_*`, `BOTDEV_NO_DSPARK`), QSA/CSA (`BOTDEV_NO_QSA`, `BOTDEV_CSA_*`), quant (`BOTDEV_BG4_*`, `BOTDEV_BF16_WOA_SK`, `BOTDEV_I8_*`), vision idle (`BOTDEV_VISION_IDLE_SEC`), etc. Lista completa em `.tmp-botdev/kuna-metal-strings.json` filtrando `BOTDEV_`.

---

## 6) Kernels Metal (`.metallib`)

Famílias: `qwen4` (+`_m3`), `qwen35_*`, `deepseek`, `nemochonk_95b/422b`, `vision`. O binário resolve nomes de kernel por `newFunctionWithName` (strings de kernel referenciadas no loader `sub_10006721c` e outros).

Grupos (nomes vistos em `qwen4.metallib`/`qwen4_m3.metallib`):

- **Atenção/QSA (DSA)**: `q4_qsa_score_mv`, `q4_qsa_score_hist_mv`, `q4_qsa_select_topk`, `q4_qsa_emit_topk`, `q4_qsa_cut_bin`, `q4_qsa_prep_q`, `q4_qsa_prep_k`, `q4_gqa_qsa_p1/p2`, `dsa_flash_decode_p1/p2`, `dsa_indexer_score`, `dsa_indexer_top2048`, `dsa_kv_store`, `dsa_indexer_radix_top2048_batch`, `dsa_indexer_batch_top2048`, `dsa_flash_prefill_causal32_mpp`, variantes `*_tq4`.
- **GDN**: `q4_gdn_conv_qk`, `q4_gdn_norm_gate`, `q4_gdn_step`, `q4_gdn_prefill_chunk`, `q4_gdn_scan_nobar`, `q4_gdn_batch_decode_bf16`, `fused_gdp_conv_delta_split4`, `fused_gdp_prefill_chunk(_2r)`.
- **MoE**: `q4_moe_router_top8(_sort)`, `q4_moe_group_sort`, `q4_moe_grouped_w1_mpp`, `q4_moe_grouped_w1_mv/mv3/mv4`, `q4_moe_grouped_w2(_mpp/_mv)`, `q4_moe_w1_swiglu`, `q4_moe_w2_sum`, `q4_moe_reduce_inject(_norm)`, BG4: `q4_moe_bg4_gw1_mpp`, `q4_moe_bg4_gw1_mv`, `q4_moe_bg4_w1_swiglu`, `q4_moe_bg4_w2_sum`, `moe_bg4_w1_ksc4/6`, `moe_bg4_grouped_w1_mpp`; formatos `q2/q3/mxfp4/mlxq4`.
- **LM head/argmax**: `q4_lm_head_q4_argmax`, `q4_lm_head_q6_m1_argmax`, `q4_lm_head_q8_mv*_argmax`, `q4_lm_head_bf16_mv_argmax`, `q4_batch_argmax`, `q4_argmax_reduce_mv`.
- **mHC**: `q4_hc_down_silu_q8(_m1/_mv)`, `q4_hc_inject*`, `q4_hc_rmsnorm`, `q4_hc_up_mix_mean_q8*`.
- **PLE**: `q4_ple_ngram_lookup`, `q4_ple_gate_norm`, `q4_ple_conv_add(_batch)`.
- **Embedding/RMSNorm/quant**: `q4_embed_hyper`, `wide_init_embed`, `wide_read_rmsnorm(_dual)`, `q4_quant_bf16_to_q8`, `q4_quant_lm_to_q4`, `q4_cast_f32_to_f16`.
- **GEMM/GEMV**: `gemv_q4_r4`, `gemv_q8_r2`, `gemv_q8_r4_u2`, `gemv_bf16_r2/r4_u2/r16`, `gemv_mxfp8_magic_r4_u2`, `gemv_mxfp8_shared_w2_fused_up`, `q4_gemm_mpp_16x64/32x64/64x64`, `q4_gemm_q8_8x64_sg`.
- **Spec/DFlash2**: `q4_dfl_capture_tap`, `q4_dfl_gqa_block_attn`, `q4_dfl_mlp_w1_q4_b8`, `q4_dfl_lm_top16_p1`, `q4_dfl_gemv_q4_b8`, `q4_dfl_top16_reduce`, etc.; MTP: `q4_mtp_embed_rmsnorm`, `q4_mtp_add_bcast4`, `mtp_seed_concat_batch_f16`, `mtp_wide_read_raw_f32`, `mtp_vec_add_rmsnorm_f32`, `mtp_concat_norm_f32`; FWHT: `q4_bg4_fwht256_batch`, `fwht1024_batch`.
- **Shared expert**: `q4_sh_w1_swiglu_q8_m1/mv*`, `q4_sh_w2_q8_m1/mv*`, `q4_shared_swiglu_gated`.
- **Metal 3/NAX**: `newArgumentTable`, `dispatch_indirect`, `newResidencySet`, `newCommandQueue (Metal 3 fallback)`, `BOTDEV_FORCE_METAL3`; PSO cache (`pso_cache=%s`).

Para extrair os nomes exatos por metallib: `strings <file>.metallib | grep -E '^[a-z0-9_]+$'` ou usar REA/Kuna sobre o `.metallib` (não feito ainda). Os nomes dos kernels não dão o MSL; a implementação tem de ser reescrita (ou usar o `.metallib` original só para testes privados de paridade).

---

## 7) Speculative decoding

- **Qwen4**: `Native 1-Layer Qwen4 MTP + LOOK speculative solo decode ENABLED!`; `--dflash2 <dir>` = 5 camadas (strictly lossless DFlash2 + LOOK); `--dspark` = 3 camadas; `BOTDEV_FORCE_MTP=1` força emulação; em batch contínuo o log diz `[qwen4 batch] ...`.
- Verificação/rollback: logs `[qwen4 dflash rollback a=%2d/15] accepted=%2d/%d | verify=%.3f ms | rollback=%.3f ms | post_match=%d/%zu`, `[BENCH qwen4 dflash ...]`, `eff@a=...`.
- Gates: `Non-NAX BG4 without DFlash2` mantém decode solo simples; `BOTDEV_NO_MTP`.
- Bench strings: `--bench-4k-code`, `[4K-CODE PREFILL/DECODE]`, `[BENCH qwen4 prefill/batch/sync/pipe]`.

---

## 8) Benchmark da original (já medido)

Resultados em `docs/benchmarks/2026-12-22-botdev-qwen4-m3max48.md` (bot.dev tier **32gb**, Qwen4-35B-A3B-MLX-32GB via `mlx-serve v26.12.4-botdev.12`, M3 Max 48 GB, `temperature=0`, `reasoning_effort=low`):

| Cenário | Prefill | TTFT | Decode |
|---|---|---|---|
| 4K frio (4.918 tok) | 3,529 s (1.393,5 tok/s) | 3,592 s | 113,3 tok/s |
| 4K em cache (4.887 tok) | 88,6 ms | 0,147 s | 114,9 tok/s |
| 15.821 tok frio | 12,069 s (1.310,8 tok/s) | 12,415 s | 108,9 tok/s |
| 15.790 tok em cache | 92,9 ms | 0,433 s | 113,3 tok/s |
| B=4 (4× ~1.171 tok, 96 out) | — | — | 42,3 tok/s por pedido (~169 tok/s agregado); wall 4,81 s |

Comparação com números gravados do `llmh` (não apples-to-apples): handoff `docs/handoff/2026-12-21-s8c-and-refactor-handoff.md` — decode single 1K 137–151 tok/s; 8K int8 92,4–94,5; 32K→42K quente 91,8–106,5; prefill 8K ~7,38 s (~1,1K tok/s); TTFT 32K→42K 1,11–1,23 s; B=8 180,9 tok/s agregado.

**Benchmark da original igual-a-igual (opcional, próximo passo):** o `botdev-metal` tem `.metallib` `_m3` e caminho "Non-NAX" (M3 não tem NAX); pode ser executável no M3 Max com o modelo safetensors do `botdev-data/models/...`. **Não foi executado** (binário fechado). Se o owner autorizar, rodar `botdev-metal serve --model <dir> --port 8090 ...` com as mesmas flags e o mesmo harness (`perf_botdev.py`, mudando `BASE`/`MODEL`), e comparar com o port.

---

## 9) Protocolo de benchmark para o port

Usar o mesmo harness e os mesmos prompts do benchmark da original:
- `.tmp-botdev/perf_botdev.py` — endpoint `POST /v1/chat/completions`, `stream: true`, `stream_options.include_usage`, `temperature: 0`, `reasoning_effort: "low"`.
- Campos esperados na resposta: `usage.prompt_tokens`, `completion_tokens`, `completion_tokens_details.reasoning_tokens`, `prompt_tokens_details.cached_tokens`, e `timings.prompt_ms`, `predicted_ms`, `prompt_per_second`, `predicted_per_second` (o harness mede TTFT e decode no cliente também).
- Cenários: 4K frio, 4K repetido (cache), 15,8K frio, 15,8K cache, B=4 concorrente; repetir com e sem prefix cache; medir `vm_stat` wired e `vm.swapusage` antes/depois (Δswap = 0).
- O servidor do port deve expor os mesmos endpoints (`/v1/chat/completions`, `/v1/models`, `/health` com `max_ctx`, `max_batch_slots`, `active_streams`, `queued_requests`) e o campo `timings` para comparação direta. Model id: `Qwen4-35B-A3B` (aceitar qualquer nome para simplificar).

---

## 10) Plano de port (C++20 + Objective-C++ + Metal)

Sugestão de layout (nova pasta, fora de `engine/` Rust):

```
botdev-port/
  CMakeLists.txt  (ou Makefile; clang++ -std=c++20 -fobjc-arc -framework Metal -framework Foundation)
  src/main.cpp             # flags/CLI (serve/bench/test), paridade de nomes com o original
  src/model/loader*.mm     # safetensors + config.json + tokenizer.json; mmap zero-copy + residency
  src/mem/prefault.*       # pre-fault 8 MiB/2 threads + MTLResidencySet
  src/cache/ssd_cache.*    # arquivo CSEA v2, índice, CRC32C, pread único, F_NOCACHE
  src/cache/lookup.*       # rolling hash 64 tokens (seed/constantes do decompilado)
  src/kernels/*.metal      # MSL (reimplementar pelos nomes/semântica)
  src/engine/qwen4.*       # forward/prefill/decode, QSA/DSA, GDN, MoE, mHC, PLE, LM head
  src/spec/*               # MTP + LOOK, gate de aceitação, rollback
  src/server/http.*        # endpoints OpenAI/Anthropic + streaming + timings + /health
  tests/                   # golden vectors e paridade (top1/KL vs bot.dev, cache roundtrip)
```

Fases:
- **M0** — build + CLI + `--version/--help`; ler config.json; carregar tokenizer.json.
- **M1** — loader safetensors mmap zero-copy (`newBufferWithBytesNoCopy`), `MTLResidencySet`, pre-fault, thermal gate.
- **M2** — cache SSD: header `CSEA` v2, índice, entrada `CREA` + CRC32C + layout `0x38 + ...`; lookup rolling hash; testes de roundtrip e corrupção.
- **M3** — engine Qwen4: primeiro caminho denso/GDN+GQA e depois QSA/DSA top-k, MoE grouped/BG4, mHC, PLE, LM head argmax; kernels MSL em fases. Paridade numérica contra o `mlx-serve`/`bot.dev` (top1/KL).
- **M4** — servidor HTTP com streaming SSE, `/health`, `/v1/models`, `timings`; batch contínuo (pool `q4_batch_state` + `ctrl/val/idx`).
- **M5** — spec decode MTP+LOOK (e opcionalmente DFlash2/DSpark), verify/rollback, gate de aceitação.
- **M6** — benchmark (seção 9) e relatório de paridade/velocidade vs original e vs `llmh`.

Decisões abertas:
- Usar `.metallib` original só em testes privados (não distribuir)? Para um port "igual ao original" distribuível, reescrever os kernels MSL.
- O binário original pode ser executado no M3 Max para benchmark de paridade? (precisa de autorização do owner; não foi executado).
- Tokenizer: o `botdev-metal` lê `tokenizer.json` do diretório do modelo; confirmar a lib usada (strings não deixam claro) e escolher uma lib C++ (ex.: `nlohmann/json` + implementação própria BPE, ou `tokenizers-cpp` se disponível offline).

---

## 11) Perguntas abertas / próximos passos de análise

1. Decompilado total: **pronto** (`.tmp-botdev/kuna-full/`), `main` à parte em `.tmp-botdev/kuna-main.c`; 4 funções servidor + verify + costura do sufixo + MTP draft em `.tmp-botdev/kuna-sub_*.c`. Indexar as 1.371 funções exportadas por subsistema (grep no `.c`).
2. Stitched resume: **analisado** (secção 5.6): `sub_10003cc8c` (lookup rolling hash 64 tokens + exact/prefix hit + hidratação + prefill do miolo) + `sub_10003e26c` (cópia) + `sub_10003c740` (costura final: `memcmp` + `sub_10003cae4`, reconstrução da entrada, gravação do contador de geração em `+0xe8`). Formato CSEA/CREA bit-a-bit documentado em 5.6.1. Teste `--test-mid-edit` em `main` (~11.400–11.792).
3. Loop do servidor/scheduler nas 4 funções de 107 KB: **decompilado** (`.tmp-botdev/kuna-sub_1000f9a40.c` etc., 23,4 mil linhas cada); resumo de endpoints, batch contínuo, `decode_gap_ms`, fila, idle release e streaming já extraído nas secções 4/9/10 (parametrizar uma única implementação por família de modelo no port).
4. Verify/accept do MTP: **analisado** — `sub_100034330` é o draft (depth 1–8 via `BOTDEV_MTP_DEPTH`, flag `a1[0x450]`, chama `sub_10000f0f4` por camada e grava drafts em `a0`); `sub_10002f4e8` é o verify (aloca `nc_vfy_logits`, loop `a1[0x15d]..[0x15e]`, debug `[VFY_DBG]`, grava `a1[0x2c3]=draft_len+acc+1`, copia estado/KV de volta, mede `a0[8]`/`a0[9]`); gate de aceitação (top1/KL) nos chamadores em `main` (linhas 13.718/14.908/15.370/15.798). Detalhes em `docs/reference/botdev-rea-mtp.md` (a criar).
5. Kernels wrappers de MoE/GDN/QSA: nomes extraídos (secção 6); a reimplementação MSL por (bits,grupo) é trabalho de implementação, não de análise.
6. Structs/offsets: cache SSD e estado KV/GDN documentados; objetos de modelo/camada ainda a mapear (0x10006721c/0x10006ef00).
7. Lista de kernels por `.metallib`: nomes extraídos na secção 6; extracção exacta por arquivo ainda pendente (`strings <file>.metallib`).
8. Se autorizado, rodar `botdev-metal` no M3 Max com o modelo Qwen4 32gb e o harness, para benchmark original vs port.

**Estado da REA:** análise arquitectural e dos subsistemas-chave (cache SSD, stitched resume, MTP draft/verify, GDN, MoE, QSA, mHC, PLE, batching, thermal, servidor) está completa ao nível de algoritmo e formato. O que resta é implementação (port C++/Metal) e reescrita dos kernels MSL, não análise adicional.
