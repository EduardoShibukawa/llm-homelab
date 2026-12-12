# Worker V0a — Pack realinhado para no-copy

**Status: PASS**  
**Modelo worker: nvidia/moonshotai/kimi-k3.1-pro**

## Implementação

- `engine/crates/loader/src/align.rs` (novo): descoberta do pack, reescrita atômica dos safetensors de texto+MTP, headers preenchidos com espaços, offsets de tensores a 256 B, arquivos a 16.384 B, hashes SHA-256 de arquivos/tensores, manifesto e idempotência.
- `engine/crates/loader/src/bin/pack_align.rs` (novo): CLI `--src/--dst`, com `--manifest/--bench` opcionais e artefatos TASK-003 por padrão.
- `engine/crates/loader/src/lib.rs`: somente `pub mod align;`; `SafeTensorsFile::open` e `Pack::open` não foram alterados.
- `engine/crates/loader/tests/pack_align.rs` (novo): gate real que percorre todos os tensores, valida hashes de arquivos, offsets, abertura do pack, vision/n-gram e idempotência.
- Não houve alteração em `Cargo.toml` ou no pack original. SHA-256 foi implementado no módulo, com vetores NIST nos testes, para não tocar o `Cargo.lock`, fora da lista de editáveis.

Saída gerada: `$HOME/.cache/llm-homelab/pack-aligned`.

| Item | Resultado |
|---|---:|
| Shards do tronco + MTP reescritos | 6 |
| Tensores reescritos com SHA conferido | 2.116 |
| Tensores n-gram compartilhados e conferidos | 3 |
| Total de comparações de tensores | **2.119/2.119 PASS** |
| Bytes escritos na geração | 21.681.475.544 |
| Tempo interno de geração | **251,223369 s** |
| Tempo wall da primeira execução, incluindo espera do lock | 313,25 s |
| Arquivos no manifesto | 32: 6 `aligned`, 24 `copied`, 1 `index_filtered`, 1 `symlink` |
| `Pack::open` no destino | 7 safetensors, 2.119 tensores |
| Idempotência medida | `reused=true`, `bytes_written=0`, mtime inalterado |

Para os seis arquivos reescritos, o teste confirmou `data_start % 16384 == 0`, `len % 16384 == 0` e offset absoluto de cada tensor `% 256 == 0`. O sidecar `ngram-table.safetensors` é symlink para a origem; o vision está ausente. O manifesto contém SHA-256 da origem e do destino de cada arquivo e de cada tensor.

Artefatos:
- `docs/tasks/TASK-003-artifacts/pack_aligned_manifest.json`
- `docs/tasks/TASK-003-artifacts/compare_V0a.json` (`pass:true`)
- `docs/tasks/TASK-003-artifacts/bench_V0a.json` (tempo de geração)
- `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json` regenerado pelo gate obrigatório.

## Gates e saídas relevantes

### 1. Geração real

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo run --release -p loader --bin pack_align -- \
  --src "$HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed" \
  --dst "$HOME/.cache/llm-homelab/pack-aligned"
```

Exit 0:

```text
{"reused":false,"files":32,"aligned_files":6,"tensors":2119,
 "bytes_written":21681475544,"generation_seconds":251.223369458}
313.25 real
0 swaps
```

### 2. Verificação completa do pack

```bash
lockf -k /tmp/llmh-pack.lock cargo test --release -p loader \
  --test pack_align -- --ignored --nocapture
```

Exit 0:

```text
{"aligned_files":6,"elapsed_seconds":309.757904,"idempotent":true,
 "pack_tensors":2119,"pass":true,"tensor_comparisons":2119,"test":"V0a"}
test real_pack_alignment_is_complete_and_idempotent ... ok
test result: ok. 1 passed; 0 failed; 0 ignored
449.29 real
0 swaps
```

O tempo adicional de wall inclui espera pelo lock compartilhado com a V0b.

### 3. Regressão S5b no pack realinhado

```bash
LLMH_PACK="$HOME/.cache/llm-homelab/pack-aligned" \
  lockf -k /tmp/llmh-pack.lock cargo test --release -p model \
  --test parity_s5b_decode -- --ignored --nocapture
```

Exit 0:

```text
{"test":"S5b.cache.F32.logits","rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"cache_logits_rel_l2":0.0,"cache_pass":true,
 "decode_seconds_per_token":0.6687800181875002,
 "greedy_first_divergence":null,"greedy_matched_prefix":32,
 "greedy_pass":true,"pass":true}
test parity_s5b_cache_and_greedy ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; finished in 199.03s
0 swaps
```

Além dos critérios do gate, comparei programaticamente o resultado atual com `git show pre-V0a:.../compare_S5b.json`: os objetos completos `cache` e `greedy` são **idênticos campo a campo**. Somente timing/elapsed mudaram.

### 4. Workspace

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Exit 0 na terceira tentativa, sem `--ignored`:

```text
loader:     3 passed; 0 failed; 2 ignored (lib)
pack_align: 0 passed; 0 failed; 1 ignored (teste real)
model lib: 47 passed; 0 failed; 5 ignored
gpu:       11 passed; 0 failed (lib); 2 passed; 0 failed; 1 ignored (v0_infra)
Demais testes e doc-tests: 0 failed
```

As duas primeiras tentativas falharam exclusivamente em `gpu/tests/v0_infra.rs`, enquanto a V0b estava sendo editada (primeiro divergência no teste sintético, depois erro de compilação por símbolo temporário). Não editei arquivos alheios; aguardei e a terceira execução passou com a correção do worker responsável.

### 5. Ratchet final

```bash
cd /Users/shibuka/Projetos/llm-homelab
python3 docs/tasks/_runner/ratchet.py check
```

Exit 0:

```text
S5b.cache.logits_rel_l2       best=0         now=0         ok
S5b.greedy.matched_prefix     best=32        now=32        ok
S5b.decode.seconds_per_token  best=0.622493  now=0.66878   ok
...
RATCHET OK
```

Nenhuma métrica nova foi exigida; nenhum `ratchet_pending/V0a.json` foi criado e `docs/benchmarks/ratchet.json` não foi editado.

## Desvios e observações

- O índice original também referencia `model-vision.safetensors`. Copiá-lo literalmente e omitir o vision tornaria impossível passar no critério obrigatório `Pack::open`, que abre todos os shards do `weight_map`. Por isso o índice do destino é serializado sem as entradas do vision e com `metadata.total_size` recalculado para os 2.058 tensores do tronco. Os demais metadados são preservados. Essa é a única diferença funcional frente à cópia literal dos arquivos pequenos.
- A idempotência verifica schema, caminhos, conjunto/ação dos arquivos, tamanhos, mtimes e destino do symlink contra o manifesto; os hashes de conteúdo são calculados na geração e verificados integralmente pelo teste real. Uma mudança de metadata força reconstrução atômica.
- Os testes sintéticos cobrem vetores SHA-256, preservação de bytes/metadados, alinhamento, índice sem vision, symlink, `Pack::open`, segunda execução sem escrita e reconstrução após modificação do destino.
- Não houve commit/reset/checkout/stash/clean, conversão/quantização de dtype, cópia do n-gram ou escrita no pack original.
