# IDXk — custo de host por passo especulativo (2026-12-15)

Máquina: M3 Max, 48 GiB, na tomada (pmset gravado antes de cada rodada). Base `641e117` (`judge-IDXij`). Relatório completo: `docs/tasks/_worker_reports/IDXk.md`.

## Mudança

Rollback GDN diferido (C1). O CB que restaura o estado GDN após uma rejeição é comitado sem espera; a fila única do Metal garante que ele termina antes do próximo CB do tronco, e todo acesso de host ao estado do tronco passa por `settle_restore()`. A saída greedy é bit-idêntica: hash `56e71f8c2d52a7a1` no base, no novo e no novo com `LLMH_IDXK_SYNC_ROLLBACK=1`.

## Números

- Commit por passo no servidor: 0,21–0,40 ms → 0,014–0,026 ms.
- Tempo fora da GPU por passo, no processo: base 0,93–1,66 ms, novo 0,75–1,19 ms; o novo fica 0,18–0,50 ms menor nos 6 pares.
- Servidor, porta 8115, mediana N=3, A/B alternado:

| | 1K | 8K | 32K |
|---|---|---|---|
| base a / b | 94,61 / 79,85 | 92,26 / 88,56 | 90,60 / 92,47 |
| novo a / b | 81,19 / 89,92 | 91,35 / 79,70 | 89,58 / 87,45 |

O verify GPU por passo oscilou de 15,5 a 21 ms entre rodadas do mesmo binário, e isso domina o tok/s. A diferença base × novo fica dentro do ruído.

## Sondas (GPU, sem pack)

- Um CB comitado esperando uma flag escrita pelo host nunca a vê (299/300 timeouts): não há gate CPU→GPU dentro de um CB.
- Overhead por CB (commit → fim, menos o tempo de GPU): 213–324 µs com trabalho em sequência; 721 µs após 2 ms de GPU ociosa.
- Esperar um CB vazio: bloqueio 16–17 µs, spin em `status()` 19 µs, ou seja, sem ganho.
- FRSpec com vocabulário inteiro: draft GPU 2,3–2,8 ms contra 1,2–1,3 ms com 64K, com o mesmo aceite.

## Próxima alavanca

Fundir o draft no CB do verify, o que economiza um CB e a pausa ociosa entre eles (~0,2–0,25 ms por passo). Exige que as linhas de histórico e o gather do PLE das linhas do draft sejam feitos na GPU.
