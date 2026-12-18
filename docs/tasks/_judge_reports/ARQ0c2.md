# Revisão ARQ0c2 (coordenador, família Claude; worker MiniMax)

VERDICT: PASS (código); demonstração A/A inconclusiva

- `run_decode.py --nonce-seed` gera `[<seed><ctx><i>]` determinístico, sem a opção continua `uuid4` (conferido com teste pontual). `nonce_seed` gravado no JSON e `nonce` por requisição.
- `arq0c.py ab` passa o mesmo seed (default `arq0c`) a todos os slots; `bench-server` aceita opcional; `Makefile`/`justfile` expõem `NONCE_SEED` (`make -n ab` confere). Resumo do A/B passa a incluir TTFT.
- py_compile OK. Cada slot sobe servidor novo, então repetir o prompt entre slots não esbarra em cache de prefixo.
- Demonstração A/A (HEAD vs HEAD, N=3, 1K/8K): o texto saiu idêntico entre todos os slots (o pareamento funciona), mas a razão por medianas ficou 1,113/0,997 no decode e 1,147/1,079 no TTFT. A série rodou com a GPU estrangulada (430–537 MHz) e com o primeiro slot frio, então o A/A não prova que o ruído de parede fecha em 1%; o ruído de texto/MTP foi eliminado, o de clock não. A ARQ5 mostrou que TTFT normalizado por Gciclos com nonce pareado fecha em ≤0,3%.
- Pendência (não bloqueante): repetir o A/A em janela ≥1,2 GHz, ou normalizar o A/B por ciclos de GPU como na ARQ5.
