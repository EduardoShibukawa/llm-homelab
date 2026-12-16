# <FATIA> — <título curto da fatia>

Worker: <modelo e provider> (Orca, `<id-do-agente>`). Base: `<commit-base>`.
<!-- Se a fatia mediu, cite o benchmark: `docs/benchmarks/<data>-<fatia>-<algo>.md`. -->

## Resultado em uma linha

<!-- Uma frase (no máximo três). O veredito da fatia em linguagem direta:
     passou? o número? o que ficou de fora? -->

## Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `<!-- caminho -->` | <!-- o que mudou, em uma ou duas frases --> |

<!-- Se nada foi alterado (fatia de documentação/medição), troque o cabeçalho por
     "Arquivos criados" ou "Arquivos tocados" e liste igualmente. -->

<!-- Se a mudança não é óbvia, acrescente o parágrafo "Por que é correto:", como
     nas fatias IDXk. -->

## Evidência

<!-- Comandos com trechos de saída. Não cole logs inteiros: cole as linhas que
     provam o número que você está afirmando. -->

```
$ <comando>
<trecho>
```

## Gates

| Gate | Resultado |
|---|---|
| `<!-- gate -->` | <!-- PASS / FAIL / N/A + o número --> |

<!-- Se um gate falhou, diga se falhou no base também (A/B) e se é atribuível
     à fatia. -->

## Ratchet

<!-- Resultado de `python3 docs/tasks/_runner/ratchet.py check`, e se houve
     métrica nova. Não editou `ratchet.json`? Diga. -->

## Desvios

<!-- O que ficou fora, o que não foi atingido, o que foi medido e descartado.
     Se nada, escreva "Nenhum". -->

## Pendências

<!-- O que o coordenador ou o owner precisa decidir. Bugs encontrados (que você
     NÃO corrigiu) vão aqui, com `arquivo:linha` e a evidência. -->
