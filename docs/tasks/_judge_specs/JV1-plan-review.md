# Juiz JV1 — revisão do plano de fatias da V1 (sessão nova; somente leitura exceto o arquivo de saída)

Leia `docs/reviews/2026-12-12-plano-v1-fatias.md` (plano a julgar) e verifique contra as fontes que ele cita: `docs/ADRs/003-rota-gpu-mvp.md`, `docs/benchmarks/ratchet.json`, `docs/benchmarks/2026-12-10-decode-referencia.md`, `docs/reference/mlx-0.32.2-quantized-dispatch.md`, emendas `docs/reviews/*emenda*.md`, o spike Metal em `spike/`, o código `engine/crates/**`, a referência MTPLX read-only `/tmp/mtplx-clean-v2/mtplx` e o manifest `docs/tasks/TASK-002-artifacts/manifest/manifest.json`. Git local: só leitura.

Avalie e verifique com evidência (rode comandos de leitura/medição baratos; NÃO carregue o modelo na GPU; nada pesado sem `lockf -k /tmp/llmh-pack.lock`):
1. Os achados da §0 (offsets ímpares no pack → V0a; custo de dispatch ~21 µs; MTP lê o lm_head) estão corretos? Reproduza ao menos o dos offsets (header JSON dos safetensors).
2. O orçamento da §1 (bytes/token, teto AR, aceitação MTP necessária) é coerente com os números citados?
3. As fatias são pequenas (2–4 h), com arquivos editáveis disjuntos entre fatias paralelas, gates exatos e executáveis, critérios numéricos de paridade vs oráculo CPU e métrica de ratchet? Aponte fatias grandes demais/ambíguas e conflitos de arquivo.
4. Dependências e ordem fazem sentido? O caminho crítico leva a V-M1 cedo?
5. Riscos (memória no-copy, precisão, determinismo, indexer >2048) estão tratados?

Escreva `docs/reviews/2026-12-12-juiz-plano-v1.md` com: 'Modelo juiz: <modelo>', evidências, problemas (severidade + correção exigida no plano), e na ÚLTIMA linha `VERDICT: PASS` (GO, possivelmente com correções menores listadas) ou `VERDICT: FAIL` (precisa revisão antes de executar). Não edite nenhum outro arquivo.

IMPORTANTE: escreva o arquivo de saída CEDO (esqueleto com as 5 seções e "VERDICT: PENDENTE") e atualize-o a cada seção verificada, para não perder trabalho se a sessão cair. Limite-se a ~60 min: priorize os itens 1, 3 e 4; para o resto, amostragem.
