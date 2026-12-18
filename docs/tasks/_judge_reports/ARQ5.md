# Julgamento ARQ5 — judge MiniMax

VERDICT: PENDENTE

Auditoria somente leitura, com recomputação leve em Python; não usei GPU nem Cargo.

## 1. Nenhuma mudança de código — PASS

- `git -C /Users/shibuka/Projetos/llm-homelab diff --stat judge-ARQ2 judge-ARQ5 -- engine` produziu saída vazia.
- `git diff --exit-code judge-ARQ2 judge-ARQ5 -- engine/Cargo.toml` retornou 0.
- Portanto, `engine/Cargo.toml` e todo o restante de `engine/` estão inalterados entre as duas referências. A conclusão do relatório de manter o perfil corrente é coerente com a árvore versionada.

## 2. Recomputação das razões centrais a partir de `/tmp/arq5` — PASS

### Servidor, rodada válida (`ab2/per_request.csv`)

O CSV contém 120 linhas, cinco ciclos e 30 requisições por braço. Recomputei as medianas dos pares de mesmo ciclo/contexto/requisição contra `default`, sem depender apenas das tabelas do relatório.

- **TTFT em Gciclos:** `thin/default` = 0,9861 (1K), 0,9999 (8K), 1,0002 (32K); `fat/default` = 0,9952, 0,9999, 0,9999. Logo, a faixa thin/fat é **0,986–1,000**. O A/A é **1,0025, 0,9998, 0,9992**, isto é, **0,999–1,003**, como exigido.
- **Decode por Gciclo:** A/A = 1,0023 (1K), 1,0195 (8K), 1,0204 (32K); thin = 1,0093, 0,9911, 0,9958; fat = 0,9960, 1,0226, 1,0351. Não há direção consistente entre thin/fat nem ganho reproduzível além do ruído. O ponto central de fat em 32K fica apenas 1,5 ponto percentual acima do A/A central daquele contexto, mas dentro da dispersão empírica observada do A/A (razões individuais 0,991–1,203; IQR 1,005–1,133). Assim, “dentro do envelope A/A” é sustentável apenas no sentido do spread observado, não do A/A central isolado.
- O clock ativo mínimo/máximo registrado foi 847–1087 MHz, abaixo de 1,2 GHz, coerente com o protocolo.

### `v9_bench`

- Os 12 logs brutos contêm **21 processos por braço** para `default`, `aa`, `thin` e `fat`.
- Reexecutando `/tmp/arq5/agg_v9.py` sobre os logs, obtive startup `fat/default` = **0,9872** e `aa/default` = **0,9870**, ou seja, **0,987 vs 0,987** na resolução reportada. Decode e demais métricas também permanecem em torno de 1, sem ganho além do ruído.

### Build

- `clean_serve`: média default = 16,2 s, thin = 22,7 s, fat = 36,05 s; **fat/default = 2,225x** (~2,2x).
- `touch_gpu_serve`: média default = 5,15 s, thin = 12,3 s, fat = 26,45 s; **fat/default = 5,136x** (~5x).
- O build de `v9_bench` também piorou com fat (19,45 s contra 9,9 s, ~1,96x).

Os números centrais do relatório foram reproduzidos.

## 3. Mesmo código, `CARGO_TARGET_DIR` separados e perfis realmente distintos — PASS

- `/tmp/arq5/src/.arq0c_ref` = `f0507cce3e6e81402152740f499eac8d8ae82694`, igual a `judge-ARQ2`. Comparei os 239 arquivos versionados de `engine/` no archive com os blobs Git de `judge-ARQ2`: **zero divergências**. Todos os braços compilam esse mesmo source tree.
- `/tmp/arq5/build.sh` usa `CARGO_TARGET_DIR=/tmp/arq5/target-$p`; `default` deixa as variáveis de perfil ausentes, `thin` exporta `CARGO_PROFILE_RELEASE_LTO=thin` e `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1`, e `fat` exporta `LTO=fat` e `CODEGEN_UNITS=1`.
- Os artefatos realmente diferem:
  - `serve-default` e `serve-aa`: 8.004.768 bytes, SHA-256 `abd4d450a68b01f2287d48b7793ff8ae55eaea69d55d6bc1bb5cb731540991b1` (A/A byte a byte);
  - `serve-thin`: 6.384.880 bytes, SHA-256 `4e7c9b8658f41356dc4278b0bafbf56b40879e56727e05df20e33beb52726e90`;
  - `serve-fat`: 5.722.016 bytes, SHA-256 `de37f128887b084dadbc5bd3f8e2c18fa008bd31f73c5235501271830ea1cf1a`.
  Os binários de `v9_bench` também têm hashes distintos entre default/thin/fat, e `v9-aa` é cópia byte a byte do default.
- Ressaalva de evidência: os logs Cargo não foramrodados com `-vv`, portanto não imprimem explicitamente as flags rustc; as flags estão no script bruto, e a diferença dos binários/hashes confirma que elas produziram artefatos distintos.

## 4. Texto greedy idêntico nos três perfis — PASS COM RESSALVA

- Em `ab2/per_request.csv`, cada chave `(ctx, req)` tem **um único `text_sha`** entre `default`, `thin` e `fat` (e também `aa`), nos cinco ciclos: 1K#0–2, 8K#0–1 e 32K#0.
- `completion_tokens` e `finish_reason` também coincidem entre braços para cada par.
- **Ressalva:** `ab_profiles2.py` calcula o SHA de `r["text_head"]`, e `run_decode.one_request` corta esse campo em 160 caracteres. Assim, os brutos provam identidade do **prefixo de 160 caracteres**, do número de tokens e do motivo de término, não o hash integral das 64 completion tokens. A redação “texto idêntico” do relatório é mais forte que a evidência literal. Isso não cria sinal de adoção nem de regressão e não invalida a conclusão “não adotar”.

## 5. Achado do nonce, rodada 1 versus rodada 2 — PASS

- Recomputei a rodada 1 (`ab/per_request.csv`): o A/A de decode em parede, por contexto, teve medianas **1,173 (1K), 1,175 (8K), 1,410 (32K)** — isto é, **1,17–1,41**, como reportado.
- Os JSON brutos da rodada 1 registram respostas textualmente distintas: unique `text_head` = 15/15 em 1K, 14/15 em 8K e 15/15 em 32K; o número de tokens do prompt também variou (1033–1036, 8088–8090 e 32260–32263).
- O `git_rev_parse_head` gravado nesses JSON é `eff12da413a73d720a64633adeafdac55716adf0`; nesse commit, `bench/decode_bench/run_decode.py:314` usa literalmente `uuid.uuid4().hex[:8]` para o nonce. Isso confirma a causa proposta.
- Na rodada 2, `ab_profiles2.py` usa prompts pareados com prefixos fixos `[arq5<ctx><i>]`; os hashes por chave passam a ser únicos e iguais entre braços/ciclos. O achado é reproduzido pelos brutos.

## Achados por severidade

### Alta

- Nenhum.

### Média

- Nenhum que afete a decisão.

### Baixa

1. **Contagem de ciclos da rodada 1 imprecisa no relatório:** os brutos têm três ciclos completos (c0–c2) e um quarto ciclo parcial (c3), que aborta em fat/32K; não “quatro ciclos completos” como diz o relatório. As medianas A/A centrais citadas foram calculadas nos três ciclos completos e continuam corretas.
2. **G-ident com evidência parcial:** o hash preservado cobre os primeiros 160 caracteres da saída, não o completion integral. Não muda a rejeição de adoção.
3. **Logs de build não registram flags rustc:** faltou `-vv`; a configuração está no script e os hashes/tamanhos binários demonstram perfis distintos.
4. **Precisão do startup v9:** 0,987 vs 0,987 usa as linhas de log arredondadas a 1 ms. Usando o `V9_RUN` de alta precisão nos mesmos logs, obtive aproximadamente A/A = 0,9862 e fat = 0,9887. A diferença é imaterial e não muda a conclusão.

### Informativo

- O ponto central de fat em 32K para decode/Gciclo é +3,5%, mas a direção de thin/fat alterna entre contextos e a dispersão empírica do A/A é ampla; não há ganho reproduzível além do ruído.
- O custo de build é inequívoco: fat ≈2,2x no build limpo e ≈5x no rebuild incremental do crate `gpu`.

## Conclusão

Os números centrais foram reproduzidos a partir dos brutos; `engine/Cargo.toml` está inalterado; thin e fat não demonstram ganho de runtime além do ruído; e ambos pioram o build. As ressalvas são de evidência/precisão e não sustentam adoção. A conclusão **“não adotar”** está correta.

VERDICT: PASS
