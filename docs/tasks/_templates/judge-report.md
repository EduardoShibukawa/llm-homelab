# Juiz — <FATIA> (<título curto da fatia>)

Modelo juiz: <modelo e provider>.

<!-- Se o veredito foi integrado por mais de um modelo, diga quais e o que
     cada um executou (modelo + escopo), como na fatia IDXij. -->

## Escopo e atribuição

- **Diff julgado:** `git diff <base> → <alvo>` (tag/commit), com o caminho
  restrito ao escopo da fatia.
- **Base do A/B:** `<commit-base>` (tag `<tag>`), árvore `<caminho>`, build `<caminho>`.
- **Árvore juzada:** `<commit-alvo>` (tag `<tag>`), árvore `<caminho>`, build `<caminho>`.
- **O que eu executei:** <!-- gates rodados, amostras de código conferidas, o que
     NÃO foi repetido e por quê. -->
- **O que eu não alterei:** nenhum código, limiar ou artefato de benchmark foi
  implementado ou alterado pelo juiz.

## Critérios por fatia

| Critério | Resultado | Evidência |
|---|---|---|
| `<!-- critério -->` | **PASS** / **FAIL** | <!-- número, trecho, arquivo:linha --> |

## Gates rodados (com trechos das saídas)

<!-- Só os que você rodou. Cole as linhas que provam o número afirmado. -->

### 1. `<!-- gate -->`

```
$ <comando>
<trecho>
```

## Reprodução dos números do relatório

<!-- Se o workerreport do worker traz números, refaça pelo menos os críticos e
     compare. Se não refez, diga por quê. -->

## Trapaças procuradas — nada encontrado

<!-- Liste o que você procurou e não achou. É o que dá peso ao veredito:
     limiar relaxado, paridade contra si mesmo, gate ignorado indevidamente,
     número colado de outro binário, métrica do ratchet com `kind_class`
     trocado, artefato de benchmark regravado. -->

## Problemas (severidade)

| Severidade | Problema | Evidência | Atribuição |
|---|---|---|---|
| <!-- Alta / Média / Baixa / Informativa --> | <!-- ... --> | `<!-- arquivo:linha` ou log -->` | <!-- atribuível à fatia / pré-existente / ambiental --> |

<!-- Distinga explicitamente: (a) problema que invalida a fatia, (b) problema
     pré-existente ou ambiental, (c) meta não-gate, (d) informativo. -->

## Veredito

<!-- Resuma o raciocínio: o que está verde, o que não está e por que isso não
     (ou sim) invalida a fatia. -->

VERDICT: PASS
