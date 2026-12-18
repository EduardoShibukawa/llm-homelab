# JUDGE-ARQ2


## Escopo e método

- Base: `daeec5c0c2f555999696844a802f46803bc6129c`.
- Fatia: `judge-ARQ2` (tag/commit `f0507cce3e6e81402152740f499eac8d8ae82694`).
- Auditoria feita somente por leitura, `git` e Python; **não usei GPU** e não precisei rerodar `cargo test`.
- Script reproduzível: `/tmp/arq-judge-2/audit_arq2.py`; saída: `/tmp/arq-judge-2/audit-results.txt`.

## 1. Multiconjunto das linhas não vazias — PASS

O script:

1. extrai `verify.rs` e `spec.rs` de `daeec5c` diretamente por `git show`;
2. expande os seis literais MSL da base e compara seus bytes com os `.metal` novos;
3. lê **todos** os `.rs` e `.metal` sob `engine/crates/gpu/src/verify/` e `engine/crates/gpu/src/spec/` em `judge-ARQ2`;
4. compara o multiconjunto exato das linhas não vazias, removendo apenas as categorias autorizadas: `mod`/`pub use`/`use`, `//!`, visibilidade restrita (`pub(super)`, `pub(crate)`, `pub(in crate::spec)`), transição `include_str!`, e cabeçalhos/chaves de `mod tests`;
5. mantém a transferência de um `impl` entre arquivos visível como diferenças estruturais listadas adiante, sem permitir alteração do conteúdo implementado.

Resultado, após as exclusões autorizadas:

| fatia | linhas antigas | linhas novas | removidas | adicionadas não exentas |
|---|---:|---:|---:|---|
| verify | 3698 | 3701 | **nenhuma** | `impl VerifyState {` ×1; `}` ×1 |
| spec | 4026 | 4035 | **nenhuma** | `impl FastMtp {` ×2; `}` ×2; `#[cfg(doc)]` ×2 |

As linhas `impl ... {` e `}` são apenas wrappers estruturais necessários para continuar os mesmos `impl` em arquivos filhos. Os dois `#[cfg(doc)]` ficam em `spec/mod.rs` e servem apenas aos links intra-doc; não alteram lógica nem o build normal. **Nenhuma linha de lógica Rust ou MSL foi adicionada, removida ou alterada.**

Diferenças permitidas observadas: visibilidade nova `pub(super)` ×47 em verify, `pub(super)` ×25 e `pub(in crate::spec)` ×7 em spec; `pub(crate)` ×0; um módulo `tests` adicional em verify e três em spec; imports/módulos/reexports/docs e as três substituições de literal MSL por `include_str!`. As declarações públicas antigas foram preservadas; a única mudança textual nas declarações públicas de fonte MSL foi `r#"... "#` → `include_str!(...)`.

Script adicional de conferência das linhas públicas: exceto essas três transições de fonte MSL, nenhuma declaração pública antiga ficou ausente; as únicas adições públicas são de visibilidade restrita, necessária aos módulos irmãos.

## 2. MSL byte a byte — PASS

Comparação feita sobre os bytes embutidos na base e os `.metal` do commit:

| fonte | bytes | SHA-256 (prefixo) | igual |
|---|---:|---|---|
| `WIDE_QMV_KERNEL_SOURCE` | 11388 | `8271019eeb5c3514` | sim |
| `KERNEL_SOURCE` | 65836 | `ea47536cdd2d47e6` | sim |
| `IDXO_KERNEL_SOURCE` | 445 | `18f429c18aba747e` | sim |
| `IDXP_KERNEL_SOURCE` | 1402 | `adbed02200f9419f` | sim |
| `IDXM_SEED_KERNEL_SOURCE` | 1901 | `1516431082890353` | sim |
| `FRSPEC_KERNEL_SOURCE` | 6594 | `7c0ca5ec08b101bd` | sim |

Concatenação, na ordem `WIDE_QMV`, `KERNEL`, `IDXO`, `IDXP`, `IDXM_SEED`, `FRSPEC`:

- base: 87566 bytes, SHA-256 `9dd4b01ee29cb60fa868c7fa931dcda1b7e68e526a1447e624b99b6545664d99`;
- novo: 87566 bytes, mesmo SHA-256;
- igualdade byte a byte: **sim**; o hash coincide exatamente com `/tmp/arq2/msl-hash.txt` e com o relatório.

## 3. Chamadores fora de `verify/` e `spec/` — PASS

Executei exatamente:

```text
git diff --stat daeec5c judge-ARQ2 -- engine ':!engine/crates/gpu/src/verify*' ':!engine/crates/gpu/src/spec*'
```

A saída foi vazia (`repr == ''`). Nenhum chamador fora de `verify/`/`spec/` foi editado no engine.

## 4. Testes e hashes — PASS

Parse independente de `/tmp/arq2/base-test.log` e `/tmp/arq2/new-test.log`:

| log | resultados de binário | passed | failed | ignored | saída |
|---|---:|---:|---:|---:|---|
| base | 96 | **288** | **0** | **113** | `exit=0` |
| novo | 96 | **288** | **0** | **113** | `exit=0` |

`base-test.names` e `new-test.names` têm 401 nomes em cada. A contagem pedida é idêntica à base.

Identidade em `/tmp/arq2/ident.log`:

| modo/teste | hash exigido | evidência do bruto |
|---|---|---|
| IDXj padrão | `f33bb1fa13d4e76b` | `IDXj ident ... total=f33bb1fa13d4e76b`; 1 passed |
| IDXj legado | `b95de5c0ea1713b7` | `IDXj ident ... total=b95de5c0ea1713b7`; 1 passed |
| IDXk padrão | `f3fdf74321a79fb7` | modo default: 2 passed; o teste faz `ensure!(total == EXPECTED_IDENTITY_TOTAL)`, constante `0xf3fd_f743_21a7_9fb7` |
| IDXk legado | `78efbe36f8e3ef38` | modo legado: 2 passed; o teste faz `ensure!(total == EXPECTED_IDENTITY_TOTAL_PRE_IDXM)`, constante `0x78ef_be36_f8e3_ef38` |

Transparência: o log de IDXk não imprime o digest hexadecimal; ele prova os dois hashes por PASS contra as constantes do teste não editado.

## 5. Performance — PASS com ressalva de ruído do A/B de servidor

### `ab-v14d`

`/tmp/arq2/ab_v14d/ab_v14d.json` e `ab_v14d.log` confirmam:

- `new/base = 0.9938805646529647` → **0,9939**;
- `A/A = 1.0034248591601584` → **1,0034**;
- N = 8 por braço, mesma janela, `valid=true`, `pass=true`, **PASS**;
- relógio ativo médio da janela: 1173,8 MHz.

### V15 pareado

`/tmp/arq2/v15pair.sh` confirma a ordem `base / new / new / base`; `/tmp/arq2/v15pair.log` mostra os quatro braços com `V15 gate: PASS`:

- base: 106,36 tok/s;
- new: 105,80 tok/s;
- new: 103,67 tok/s;
- base: 103,47 tok/s.

Média new/base = **0,9983**. Os dois braços base e os dois braços new passam o V15.

### A/B de servidor

Os quatro resumos foram recalculados por Python a partir das medianas por braço:

| rodada | A/A 1K | A/A 8K | A/B 1K | A/B 8K | relógio mediano |
|---|---:|---:|---:|---:|---:|
| `aa` | 0,9713 | 1,0274 | — | — | ~970 MHz |
| `aa2` | 1,0491 | 1,0157 | — | — | ~1224 MHz |
| `ab` | — | — | 0,8674 | 1,1219 | ~955/~880 MHz |
| `ab2` | — | — | 1,0291 | 1,0340 | ~1079/~1069 MHz |

Como o A/A de servidor excede 1% em ambos os contextos e nas duas rodadas, o A/B de servidor é **formalmente inconclusivo**, não PASS nem regressão. Houve ainda uma amostra 1K com erro de stream UTF-8 em `aa` e uma em `ab2`, reforçando a instabilidade do harness.

Para esta mudança mecânica, aceito o A/B de servidor como **complementar inconclusivo, não bloqueante**, porque: (a) o MSL e toda a lógica são byte/linha a linha iguais; (b) identidade e contagem de testes são preservadas; (c) o `ab-v14d`, que tem A/A válido e N suficiente, é PASS; e (d) o V15 pareado passa nos quatro braços e dá 0,998. A afirmação correta é “A/B de servidor inconclusivo por ruído”, nunca “A/B de servidor PASS”. Repetição com A/A ≤1% pode ser feita oportunamente, mas não constitui motivo para reprovar esta fatia.

## Achados por severidade

- **ALTO: nenhum.** Nenhuma lógica alterada; nenhum chamador editado; MSL diferente não ocorreu.
- **MÉDIO: nenhum.**
- **BAIXO: nenhum.**
- **INFO/estrutural:** `impl VerifyState {` ×1 + `}` ×1; `impl FastMtp {` ×2 + `}` ×2; `#[cfg(doc)]` ×2. São apenas continuações estruturais de `impl` e atributos doc-only, listados porque não constam das exclusões automáticas do item 1. Não há efeito de lógica.

A fatia satisfaz os três critérios de reprovação explícitos. O A/B de servidor permanece corretamente classificado como inconclusivo, mas o conjunto de provas determinísticos e o perf gate válido tornam isso aceitável para um movimento puramente mecânico.

VERDICT: PASS
