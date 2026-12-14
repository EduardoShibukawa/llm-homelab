Complemento do escopo (owner pediu): julgue também a **ideia do worker** de sobrepor CPU e GPU no loop de chunks do prefill.

O que a ideia diz: hoje a gravação de todos os comandos de um chunk acontece antes de o chunk ser submetido; o worker propôs gravar o próximo chunk enquanto a GPU roda o atual (duplo command buffer), para o host não ficar ocioso.

O que o relatório da V17 afirma: o limite superior é ~3% (≈36 ms de 1185 ms), porque no chunk de 1024 a GPU fica ocupada 96,7% do tempo (`wall − gpu` = 35 a 37 ms; `encode` = 8,7 ms). Trecho "Sobrepor CPU e GPU (ideia do worker): testado e limitado por medição" em `docs/tasks/_worker_reports/V17.md`.

Você precisa:
1. Reproduzir o trace você mesmo: `LLMH_V17_TRACE=1` e o comando `v12_bench_1k_single` (N≥3). Confira `encode`, `wall` e `gpu` por chunk, e recalcule `wall − gpu`.
2. Dizer se a conta de 3% fecha ou se há ganho escondido (por exemplo: primeiro chunk de um processo, custo de setup do `Recorder`/arenas, ~27 ms que o relatório atribui a montagem de buffer e que ele diz não sumir com dois command buffers). Se você achar que parte desses 27 ms é sobreponível, diga quanto e por quê.
3. Julgar se vale implementar: compare o ganho máximo com o custo/risco (mexer na gravação por camada, um único command buffer por chunk hoje), e diga o que você exigiria como gate se a fatia existisse (paridade bit-exata, determinismo, Δswap).
4. Não implemente nada. Isso é uma avaliação da ideia, não uma entrega: registre no veredito como uma decisão técnica recomendada (implementar / não implementar), com números.

Isso não muda o veredito da V17: o VERDICT continua julgando o diff `pre-V17` e os gates. A avaliação da ideia entra como seção separada.
