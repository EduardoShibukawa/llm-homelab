---
id: ADR-005
title: "ADR 005: Decodificação especulativa MTP com verify e rollback"
type: adr
status: accepted
layer: "2. Architectural Decision Records (ADRs)"
updated: 2026-12-14
---

# ADR 005: Decodificação especulativa MTP com verify e rollback

## Status

Aceito para o gate V1 da decode (`V-M3`/`V-M4`). A cabeça de draft contínua é opcional e não faz parte desta decisão.

## Contexto

O tronco Qwen4 possui uma cabeça MTP com 58 tensores. O contrato do pack é:

- quantização q4 com group size 32;
- `mtp_position_mode = cache`;
- `mtp_depth_max = 3`;
- `post_norm` no hidden final.

Um draft especulativo só é seguro quando o tronco verifica todas as posições em largura `r` e quando um rollback restaura exatamente os estados recorrentes. O modelo tem GDN, PLE, QSA e cache KV; mutar qualquer um deles antes da decisão de aceitação contaminaria os tokens seguintes.

A implementação também precisa preservar o sampler e o processador de thinking do servidor, inclusive penalidades e orçamento por posição.

## Decisão

### 1. Fiação do draft

A cabeça MTP é executada na GPU e compartilha o contexto Metal, o pack no-copy e os buffers de ativação com o tronco. O depth é configurável por `LLMH_MTP_DEPTH`:

- `0`: desliga o draft;
- `1..=3`: número de drafts por passo;
- default: `2`;
- máximo: `3`, conforme `mtp_depth_max`.

O hidden pré-mixer é propagado recursivamente entre os drafts. A cabeça MTP usa o mesmo `lm_head` q8 do tronco; não há uma segunda cópia de 508 MB.

### 2. FRSpec canônico

O draft determinístico usa a lista FRSpec canônica do MTPLX, com 65.536 IDs (`qwen38_code_ranked_64k.npy`), embutida como bitset com checksum. O target continua usando o vocabulário completo (248.320 tokens).

Essa divisão não altera a distribuição do target:

- modo greedy: o argmax do target decide a aceitação;
- modo estocástico: o draft tem uma distribuição `q` no suporte FRSpec e o residual define a massa fora do suporte;
- o verificador recebe o vocabulário completo quando a política precisa dos logits completos.

A implementação falha fechada se a lista embutida for truncada ou se um identificador FRSpec externo for desconhecido.

### 3. Verify de largura `r` e rollback

Cada passo speculativo:

1. produz `k` drafts;
2. verifica `r = k + 1` posições do tronco em paralelo;
3. decide a aceitação por posição;
4. faz commit apenas do prefixo aceito;
5. atualiza o histórico MTP.

O verify mantém checkpoints por linha para:

- estado e conv da GDN;
- histórico e conv da PLE;
- cache KV da QSA;
- hidden pré-mixer e histórico da MTP.

O rollback restaura o checkpoint exato quando o número aceito é menor que `r`. Os testes V14 mediram zero bits diferentes em logits e nos estados de 40 camadas para rollback e commit.

### 4. Regra de aceitação

#### Greedy

Um draft é aceito enquanto `argmax(target) == draft`. Na primeira divergência, o token alvo substitui o draft e a sequência continua no estado já verificado.

A regra E1(b) permite considerar empates próximos entre logits AR e GPU para o teste de paridade, mas nunca para aceitar um token no produto: o servidor compara os tokens escolhidos.

#### Amostragem

A aceitação estocástica segue o protocolo probability-ratio + residual do MTPLX:

- calcula a razão entre a probabilidade do target e a do draft;
- amostra a aceitação;
- quando rejeita, amostra do residual;
- aplica penalidades ao histórico aceito antes da próxima posição.

O gate V15 verifica a marginal por χ² em 10.000 amostras e exige `p ≥ 0,01`, além de um rollout estocástico real no pack.

### 5. Thinking e servidor

O thinking continua sendo processado por posição. O `ThinkingLogitProcessor` pode antecipar o fechamento do orçamento antes de uma posição aceita, e o sampler estocástico continua usando o histórico aceito.

O servidor usa o caminho speculativo quando o engine implementa `SpecLmEngine`; a API OpenAI-compatible, SSE, usage e tool-calls não mudam. O comportamento com spec ligado/desligado deve ter o mesmo orçamento de thinking e as mesmas penalidades.

### 6. Contexto e operação

O verify de largura `r` e o rollback só podem operar dentro do estado atual de QSA KV/GDN. O engine V1 mantém o cap do servidor de 2.048 tokens; contexto além desse limite depende da trilha T-IDX.

O MTP é habilitado somente no backend Metal. O backend CPU continua usando decodificação autorregressiva.

## Consequências

### Positivas

- O throughput de decode melhora de aproximadamente 66,6 tok/s em AR para aproximadamente 99 tok/s com depth 2.
- A taxa de aceitação é aproximadamente 0,62 no modo `off` e aproximadamente 0,60 em thinking `low`, ambas acima de 95% do MTPLX medido no mesmo gate.
- A paridade greedy, a marginal estocástica e o orçamento de thinking têm testes independentes no pack real.
- Checkpoints e rollback evitam contaminação do estado após um draft rejeitado.

### Negativas e riscos

- Depth 3 não melhora o throughput no sweep medido: a aceitação diminui e o custo do verify domina.
- O caminho especulativo é mais complexo que AR e exige snapshots exatos do estado.
- Uma mudança futura no contrato MTP (group size, `post_norm`, position mode) invalida a fiação da cabeça e os gates de paridade.
- O cap de 2.048 tokens continua sendo o limite de contexto desta entrega V1.

## Alternativas consideradas

- **Aceitar drafts por distância aproximada de logits**: rejeitado; pode alterar a distribuição de saída e não substitui a verificação pelo target.
- **Ignorar o processador de thinking nas posições verificadas**: rejeitado; quebra o orçamento e a equivalência token a token.
- **Desligar penalidades no caminho speculativo**: rejeitado; altera a distribuição aceita.
- **Usar um lm_head de draft separado e barato**: adiado para V16b; só é útil se V15 permanecer abaixo da meta de throughput.
- **Depth 3 como padrão**: rejeitado; o throughput medido foi menor que com depth 2.

## Referências

- `docs/reviews/2026-12-12-plano-v1-fatias.md` — V13a, V13b, V14 e V15.
- `docs/tasks/_worker_reports/V13a.md` — oráculo CPU e captura MTPLX.
- `docs/tasks/_worker_reports/V13b.md` — cabeça MTP na GPU.
- `docs/tasks/_worker_reports/V14.md` — verify e rollback.
- `docs/tasks/_worker_reports/V15.md` — laço especulativo, sampler e integração com o servidor.
- `docs/benchmarks/2026-12-xx-gate-v1.md` — gate oficial V1.
