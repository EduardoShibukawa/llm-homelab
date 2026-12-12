# Juiz V0a — Pack realinhado para no-copy (CPU, disco)

Modelo juiz: nvidia/stepfun-ai/step-5-preview
Data: 2026-12-12 · Escopo: fatia **V0a** do plano `docs/reviews/2026-12-12-plano-v1-fatias.md` (§2 convenções, seção "### V0a", linha da §4). Sessão somente leitura: o único arquivo escrito por mim é este relatório. Sem commit/reset/checkout; nada tocado em `/Users/shibuka/Projetos/mtplx`; sem `cargo clean`.
Máquina: M3 Max, na tomada (AC), ociosa. Todo comando que toca o pack levou `lockf -k /tmp/llmh-pack.lock` e `--release`. Nenhuma GPU/modelo local foi carregado (a fatia é CPU+disco); `ollama ps` vazio.

Fontes lidas: plano, `docs/reviews/2026-12-12-juiz-plano-v1.md` (P1-P4; nada altera o aceite da V0a — P4 só corrige contagens, e a contagem usada pelo worker, 2.119 = 2.116 + 3 do n-gram, é a correta), emendas E1/E2 (não criam exigência nova para a V0a: E1 é piso P3/S5a, E2 é ratchet; `grep V0a docs/reviews/*emenda*.md` → nenhuma ocorrência), spec do worker, relatório do worker e o código.

---

## 1. Arquivos da fatia (atribuição por `git diff pre-V0a`)

`git diff pre-V0a` toca 72 arquivos, mas só 4 são da V0a — exatamente a lista editável do plano:

| Arquivo | Situação |
|---|---|
| `engine/crates/loader/src/align.rs` | novo (1053 linhas) |
| `engine/crates/loader/src/bin/pack_align.rs` | novo (77 linhas) |
| `engine/crates/loader/src/lib.rs` | **+2 linhas**: apenas `pub mod align;` (linha 8) |
| `engine/crates/loader/tests/pack_align.rs` | novo (340 linhas) |

`loader/Cargo.toml` **não** foi alterado (`git diff --name-only pre-V0a -- engine/crates/loader/` lista só os 4 acima; `sha2` não é dependência do `loader` em `engine/Cargo.lock:471-479`). As demais mudanças do diff pertencem a fatias em paralelo: `engine/crates/gpu/**`, `backend/**`, `engine/Cargo.toml`, `Cargo.lock` (V0b) e `engine/crates/model/**`, `compare_S3b/S5a/S5b.json`, `_judge_reports/V13a.md` (V13a). Também há modificações **não commitadas** no working tree (`gpu/src/pack.rs`, `gpu/src/harness.rs`, `gpu/tests/v0_infra.rs`, `model/src/lib.rs`, `model/src/oracle64/`) — de V0b/V13a em andamento. `docs/tasks/_runner/status.txt` é do coordenador. Nenhum arquivo fora da lista editável da V0a foi alterado por ela.

## 2. Comandos de gate rodados por mim (saídas reais)

### 2.1 `cargo test --workspace` (sem `--ignored`) — exit 0

```text
loader lib:               3 passed; 0 failed; 2 ignored
loader bin pack_align:    0 passed; 0 failed
loader tests/pack_align:  0 passed; 0 failed; 1 ignored  (teste real, exige --ignored)
model lib:               50 passed; 0 failed; 5 ignored
gpu lib:                 12 passed; 0 failed; 0 ignored
gpu tests/v0_infra:       2 passed; 0 failed; 1 ignored
backend lib:              6 passed; 0 failed; 0 ignored
... todos os demais crates/testes/doc-tests: 0 failed          → EXIT 0
```
Os 3 testes unitários do `loader` rodam sem `--ignored`: `align::tests::sha256_matches_standard_vectors`, `tests::opens_and_reads_u32_and_i64` e `align::tests::synthetic_pack_is_aligned_complete_and_idempotent` (pack sintético completo: alinhamento, symlink, índice sem vision, `Pack::open`, idempotência e reconstrução após modificação do destino). Os 2 `ignored` do loader (`smoke_load_real_pack`, `validate_manifest_vs_pack_real`) são pré-existentes à V0a.

### 2.2 Geração/idempotência real

```bash
cd engine && lockf -k /tmp/llmh-pack.lock cargo run --release -p loader --bin pack_align -- \
  --src $HOME/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed \
  --dst $HOME/.cache/llm-homelab/pack-aligned
```
```text
{"source":".../Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed","destination":".../pack-aligned",
 "manifest":".../pack_aligned_manifest.json","reused":true,"files":32,"aligned_files":6,
 "tensors":2119,"bytes_written":0,"generation_seconds":0.002596792}        → EXIT 0
```
Idempotência confirmada por mim: `reused=true`, `bytes_written=0` e os mtimes dos 6 arquivos reescritos continuam 2026-12-12 05:52–05:55 (nada foi regravado). O registro da primeira geração (`bytes_written=21681475544`, `generation_seconds=251.223369458`) está preservado em git (`git show HEAD:docs/tasks/TASK-003-artifacts/bench_V0a.json`, commit 96e3a7a) e no relatório do worker; esta reexecução de gate reescreveu o `bench_V0a.json` do working tree com o relatório `reused=true` (ver problema P4).

### 2.3 Verificação completa do pack

```bash
cd engine && lockf -k /tmp/llmh-pack.lock cargo test --release -p loader --test pack_align -- --ignored --nocapture
```
```text
{"aligned_files":6,"elapsed_seconds":315.765118833,"idempotent":true,
 "output":".../compare_V0a.json","pack_tensors":2119,"pass":true,
 "tensor_comparisons":2119,"test":"V0a"}
test real_pack_alignment_is_complete_and_idempotent ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; finished in 315.82s       → EXIT 0
```
`compare_V0a.json` regerado por esta execução: `pass=true`, `failures=[]`, 2.119 comparações de tensor (2.116 realocados + 3 do n-gram), `offset_mod_256 == 0` em 2.116/2.116, `manifest_pass` e `metadata_pass` verdadeiros em todos, `data_start % 16384 == 0` e `len % 16384 == 0` nos 6 arquivos, `pack_open {files: 7, tensors: 2119, vision_omitted: true, ngram_symlink: true}`.

### 2.4 Regressão S5b no pack realinhado

```bash
cd engine && LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned lockf -k /tmp/llmh-pack.lock \
  cargo test --release -p model --test parity_s5b_decode -- --ignored --nocapture
```
```text
{"test":"S5b.cache.F32.logits","tensor":"prefill(n)_vs_prefill(n-1)+decode",
 "rel_l2":0.0,"max_abs":0.0,"cos":1.0,"pass":true}
{"cache_logits_rel_l2":0.0,"cache_pass":true,"decode_seconds_per_token":0.6274020170625001,
 "greedy_first_divergence":null,"greedy_matched_prefix":32,"greedy_pass":true,
 "mlx_floor_first_divergence":null,"pass":true,"test":"S5b"}
test parity_s5b_cache_and_greedy ... ok        → EXIT 0
```
Além disso comparei programaticamente o `compare_S5b.json` regerado com `git show pre-V0a:...`: os objetos completos são **idênticos campo a campo** (`a == b` verdadeiro, 0 caminhos divergentes) exceto `elapsed_seconds`/`timing.decode_seconds_per_step`. `greedy.matched_prefix = 32`, `greedy.first_divergence = null`.

### 2.5 `python3 docs/tasks/_runner/ratchet.py check`

```text
S5b.cache.logits_rel_l2       best=0         now=0         ok
S5b.greedy.matched_prefix     best=32        now=32        ok
S5b.decode.seconds_per_token  best=0.622493  now=0.627402  ok
... RATCHET OK                                   → EXIT 0 (nenhuma REGRESSION)
```

## 3. Verificação independente (não confiei no SHA-256 do worker)

Além dos Gates, refiz as medições com `hashlib`/`struct` do Python (implementação de SHA-256 diferente da do worker) e com o `safetensors` canônico 0.8.0 do venv do MTPLX:

| Medida (por mim) | Resultado |
|---|---|
| Tensores comparados byte a byte origem × destino | **2.116/2.116 idênticos** (+3 do n-gram via symlink) |
| Offset absoluto `% 256` | **0 em 2.116/2.116** |
| `8+len(header) % 16384` e `len(arquivo) % 16384` (6 arquivos reescritos) | **0 em 6/6** |
| Bytes do header de padding | apenas espaços (`b' '`); JSON começa em `{` e termina em `}` — `json.loads` (Python) e `serde_json` (Rust) parseiam |
| `__metadata__`, dtype e shape por tensor | preservados em 2.116/2.116 |
| SHA-256 de cada um dos 32 arquivos do manifesto vs manifesto | **32/32 batem** (com `hashlib`, não com o SHA-256 artesanal) → a implementação própria de SHA-256 do worker está correta |
| SHA-256 de cada tensor do manifesto vs `hashlib` | 2.119/2.119 batem |
| Bytes finais do origem além do último tensor (nada foi descartado) | 0 em 6/6 arquivos |
| Soma dos tamanhos dos arquivos do destino | 21.681.475.544 B = `bytes_written` da geração |
| `ngram-table.safetensors` | symlink → origem, canonicaliza igual; 12,8 GB **não** duplicados (`du -sh` do destino = 20 GiB, não ~34) |
| Vision | ausente do destino e fora do `weight_map` do índice destino (2.058 entradas); `model-vision.safetensors` da origem intacto |
| Índice destino | `total_size` recalculado = 21.084.110.360 (só tronco), `total_parameters` preservado |
| Semântica de `Pack::open` no destino (reimplementada em Python: index + `mtp` + `ngram` fora do index) | 7 arquivos, **2.119 tensores**, sem vision |
| Pack origem | nenhum arquivo alterado (todos com mtime 2026-12-04, anterior à execução da V0a) |
| `du`/resíduos | nenhum `*.tmp`, `__pycache__` ou arquivo oculto no destino |

## 4. Critérios de aceite — tabela

| # | Critério do plano | Veredito | Evidência medida por mim |
|---|---|---|---|
| A1 | sha256 dos bytes de **cada** tensor idêntico à origem (teste percorre todos) | **OK** | 2.119/2.119 (`compare_V0a.json` do meu run) e 2.116/2.116 + 3 do symlink na minha reimplementação com `hashlib`; sha dos tensores do manifesto batem com `hashlib` |
| A2 | Todo offset absoluto `% 256 == 0` | **OK** | 2.116/2.116 com `offset_mod_256 == 0`; conferido também no meu script independente |
| A3 | Todo arquivo `len % 16384 == 0` (arquivos reescritos) | **OK** | 6/6 `data_start % 16384 == 0` e `len % 16384 == 0` (ver observação O1 sobre "todo arquivo") |
| A4 | `Pack::open` (`loader/src/lib.rs:141`) abre o diretório novo | **OK** | 7 safetensors, 2.119 tensores, vision omitido, n-gram via symlink |
| A5 | S5b bit-idêntico ao original: `cache.logits.rel_l2 == 0`, greedy 32/32 | **OK** | `rel_l2=0.0, max_abs=0.0, cos=1.0`; `greedy_first_divergence=null`, `greedy_matched_prefix=32`; JSON do S5b idêntico campo a campo ao `pre-V0a` |
| A6 | Manifesto `pack_aligned_manifest.json` com sha de cada arquivo e de cada tensor | **OK** | 32 arquivos (6 aligned, 24 copied, 1 index_filtered, 1 symlink) e 2.119 tensores, todos com sha verificado por `hashlib` |
| A7 | Idempotente: se o manifesto bater, não reescreve | **OK** | `reused=true`, `bytes_written=0`, mtimes inalterados; o teste real também prova (duas chamadas de `align_pack`) |
| N1 | Não alterar o pack original | **OK** | mtimes de todos os arquivos da origem em 2026-12-04; meu script só abriu a origem em leitura |
| N2 | Não quantizar/converter dtypes | **OK** | dtype e shape idênticos em 2.116/2.116 |
| N3 | Não incluir vision | **OK** | arquivo ausente e sem entrada no índice |
| N4 | Não copiar o n-gram (12,8 GB) | **OK** | symlink; destino com 20 GiB em disco |
| N5 | Não mudar `SafeTensorsFile::open`/`Pack::open` | **OK** | diff do `lib.rs` = apenas `pub mod align;` |
| G1 | Gate do plano (4 comandos) | **OK** | seções 2.1–2.4, todos exit 0 |
| G2 | `cargo test --workspace` verde | **OK** | exit 0 (atribuído: nada da V0a quebrou; V0b/V13a em paralelo não falharam no meu run) |
| G3 | `ratchet.py check` sem REGRESSION | **OK** | `RATCHET OK`, exit 0 |
| R1 | Ratchet: nenhuma métrica nova; registrar tempo de geração no relatório | **OK** | 251,223369 s e 21.681.475.544 B registrados no relatório do worker e em `bench_V0a.json` (git). Não existe `ratchet_pending/V0a.json` — correto, o plano não pede métrica nova para esta fatia |

## 5. Busca de trapaças — nada encontrado

- **Teste que não testa nada:** o teste real percorre os 2.116 tensores dos 6 arquivos e compara bytes (não só metadados), mais o conjunto de nomes via `Pack::open`, symlink, índice filtrado, idempotência por dupla chamada de `align_pack` e reconstrução após modificar o destino. O pack sintético (não `ignored`) cobre o mesmo caminho sem o pack real.
- **Limiar relaxado / stub:** não há limiar relaxado (as comparações são de igualdade exata de SHA-256 e de congruência módulo 256/16384). Não há stub nem `unwrap`/`panic!` no código de produção de `align.rs`.
- **`#[ignore]` indevido:** o teste real é `#[ignore = "requires the real source/aligned packs, release mode and the pack lock"]` — exigência do próprio gate (`-- --ignored`); os 3 unitários rodam sem `--ignored`; os 2 `ignored` do loader são pré-existentes.
- **Valor hard-coded / cópia de referência como saída:** as únicas constantes são `EXPECTED_ALIGNED_FILES = 6`, `EXPECTED_TEXT_TENSORS = 2_119` (contagem estrutural do plano) e os vetores NIST de SHA-256 nos unitários (`e3b0c442…`, `ba7816bf…`, `248d6a61…` — vetores publicados, não hashes do pack). Nenhum hash de tensor está embutido no código; o destino é gerado a partir da origem e o teste compara com a origem.
- **f32 materializado > 64 MB / +1 em norms:** não aplicável (fatia de CPU/disco; nenhum tensor é materializado em f32 — `align.rs` copia bytes via mmap).
- **SHA-256 artesanal:** implementação própria em `align.rs:741-880` (para não tocar o `Cargo.lock`, que é do coordenador). Verifiquei que ela produz os mesmos dígitos que `hashlib` em 32 arquivos e 2.119 tensores, além dos vetores NIST nos unitários → correta.
- **Confiança do worker:** todos os números do relatório do worker que eu podia medir, medi, e batem (2.119 tensores, 6 arquivos, 32 no manifesto, 251,22 s, 21.681.475.544 B, `reused/bytes_written=0`, S5b `rel_l2=0` e 32/32, `compare_S5b.json` idêntico campo a campo). O worker também declarou com honestidade as duas falhas iniciais do `cargo test --workspace` causadas pela V0b em paralelo e que não editou arquivos alheios — condiz com o estado atual.

## 6. Problemas encontrados

| ID | Sev. | Local | Descrição | Correção exigida |
|---|---|---|---|---|
| **P1** | média (documentação) | `engine/crates/loader/src/align.rs:484` (`align_up(cursor, TENSOR_ALIGNMENT)` → gaps de até 255 B entre tensores) | O pack realinhado **não** é legível pelo loader canônico `safetensors` 0.8.0: `SafetensorError: Error while deserializing header: invalid offset for tensor ...`. Reproduzi com um caso mínimo: contíguo carrega, qualquer gap (inclusive 256 B) é rejeitado — o validador canônico exige dados contíguos. O padding do header com espaços, esse, é aceito (o header é JSON válido para `serde_json` e `json.loads`; o erro é de offset, não de header). A causa é inerente ao requisito do próprio plano ("cada tensor em offset múltiplo de 256 B"), não um erro do worker | Nenhuma mudança de código: o aceite do plano não exige leitura por biblioteca de terceiros e o pack é consumido só pelo nosso `loader` + mmap Metal. **Recomendação:** registrar em `docs/ADRs/` ou no relatório/manifesto que `pack-aligned` é legível apenas pelo parser do `loader` (e pelo Metal no-copy), e que ferramentas de terceiros (HF hub, CLI do safetensors) precisam remapear para offsets contíguos. O relatório do worker declara "válido pela spec safetensors" sem ter testado um parser de terceiros — a redação deve ser ajustada para "header com padding de espaços válido; dados não contíguos, fora do validador canônico" |
| **P2** | baixa | `align.rs:295-344` (`manifest_is_current`) | Idempotência decide por `(len, mtime)` de origem e destino; corrupção in-place com mesmo tamanho/mtime não seria detectada na reutilização (os hashes são calculados na geração e verificados integralmente pelo teste real) | Nenhuma — comportamento documentado pelo worker e suficiente para o aceite. Opcional: verificar o sha dos 6 arquivos também no caminho de reutilização (~1 min para 21 GB) |
| **P3** | baixa (escopo) | `align.rs:346-386` (`filtered_index`); `loader/tests/pack_align.rs:270-277` | O índice do destino não é cópia literal: perde as entradas do vision e tem `metadata.total_size` recalculado (21.084.110.360). Ou seja, umarquivo "pequeno" foi reescrito em vez de copiado — desvio do texto do plano, necessário para `Pack::open` funcionar sem o vision | Nenhuma: justificado e verificado; nada no engine lê `total_size` (`grep total_size` só encontra o próprio `align.rs`); `total_parameters` preservado. Recomendação: anotar o desvio no ADR/manifesto |
| **P4** | informativo (processo) | `engine/crates/loader/src/bin/pack_align.rs:55-76` (`write_bench` sempre reescreve) | O gate reescrito pelo juiz (comando obrigatório) sobrescreveu `bench_V0a.json` com `reused=true/generation_seconds≈0`, perdendo no working tree o registro da primeira geração — preservado em git (commit 96e3a7a) e no relatório do worker | Recomendação ao coordenador: commitar/restaurar a versão da geração, ou fazer `write_bench` só gravar quando `reused=false` |
| **P5** | informativo (escopo) | `engine/crates/model/tests/parity_s5b_decode.rs:38` (caminho fixo do artefato) | Rodar o gate obrigatório reescreveu `docs/tasks/TASK-002-artifacts/dumps/v2/compare_S5b.json` — arquivo fora da lista editável da V0a. A mudança efetiva é só de `elapsed_seconds`/`timing` (verifiquei: 0 caminhos divergentes fora dos campos de tempo), e o gate manda rodar esse teste | Nenhuma: é efeito do próprio gate do plano. Recomendação: prever no plano/§2 que o gate do S5b regrava o artefato do TASK-002, ou permitir override do caminho de saída por ambiente |

**Observação O1 (interpretação):** "todo arquivo `len % 16384 == 0`" foi lido como **os arquivos reescritos** (6/6 verificados). A leitura literal ("todo arquivo do destino") é impossível de conciliar com a própria seção, que manda o n-gram entrar por **symlink** (e, de fato, `ngram-table.safetensors` tem `8+len(header) = 376`, múltiplo de 8 mas não de 16384 — "já alinhado em 8 e lido só pela CPU", como diz o plano) e os arquivos pequenos serem **copiados** (24/24 idênticos byte a byte, sem padding)

**Observação O2:** `Pack::open` só precisa do conjunto de nomes; a remoção do vision do índice é o que permite o critério A4 com o vision omitido — a solução do worker é a mínima possível e está testada.

## 7. Veredito

Todos os comandos de gate rodados por mim passaram (§2), todos os critérios de aceite numéricos foram medidos por mim e atingidos (§4), o `ratchet.py check` não tem REGRESSION, nenhum arquivo fora da lista editável foi alterado pela fatia, e a caça a trapaças não encontrou nada (§5). Os problemas residuais são de documentação/processo (P1, P4, P5) ou de política de idempotência já declarada (P2, P3) — nenhum viola o aceite do plano. P1 merece registro escrito antes da V0b depender do pack.

VERDICT: PASS
