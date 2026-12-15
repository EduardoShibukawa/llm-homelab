# Worker IDXl — variância do tempo de GPU (verify 15,5–21 ms no mesmo binário)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, depois `docs/tasks/_worker_reports/IDXk.md` (seções de decomposição e "custo fixo por CB") e `docs/tasks/_worker_reports/IDXj.md` (janela quieta mais lenta à tarde). Base: tag `judge-IDXk`.

## Problema
O mesmo binário, com a máquina quieta e em AC (`powermode 2`, High Power), alterna entre fases rápidas e lentas:
- verify GPU de 15,5 a 21 ms (até 25–30 ms em algumas rodadas);
- decode M=1 de 14,0 a 21 ms;
- servidor 1K de 79,9 a 94,6 tok/s de uma rodada para a outra.

Se a fase rápida for o estado normal e alcançável de forma estável, ela sozinha fecha 1K ≥ 100 e 8K ≥ 95 (no `v15_spec`, k=1 já deu 100,0 tok/s). Essa variância também torna inconclusivo todo A/B abaixo de ~10%.

## Alvo
1. **Achar a causa** (ou causas) das fases lentas, com evidência, não com hipótese.
2. **Se for controlável pelo engine**, propor e medir a mitigação. O critério de sucesso é a fase rápida estável: dispersão de verify GPU por passo menor que 5% entre rodadas, e servidor 1K/8K melhorando na mediana.
3. **Se não for controlável** (SO, firmware, térmica), documentar e propor um protocolo de medição que neutralize o efeito. Exemplos: aquecimento, intervalo entre rodadas, condição de entrada registrada no JSON.

## Hipóteses a testar (não prescritivas; meça cada uma)
- **DVFS da GPU / rampa de clock.** A IDXk viu a GPU voltar mais lenta depois de ~2 ms ociosa. A fase lenta pode ser um estado de clock baixo que persiste. Meça a frequência e a potência da GPU junto com o tempo por passo (ex.: `sudo powermetrics --samplers gpu_power -i 200` se houver acesso; senão, as estatísticas de GPU do `ioreg`/IOReport ou `MTLCounterSet` de timestamp). Teste se manter a GPU ocupada entre passos (ex.: pré-submeter o próximo trabalho) estabiliza o tempo.
- **Pressão de memória / page cache.** Sidecar PLE de 12,8 GB mais pesos mais KV. Correlacione as fases lentas com `vm_stat` (pageins, compressões, swapouts) e `memory_pressure`. O juiz IDXij viu SIGKILL em 32K, o que sugere pressão real. Verifique se as fases lentas coincidem com pageins do sidecar ou do pack.
- **Térmica.** Correlacione com a temperatura e o throttling (`pmset -g therm`, powermetrics `thermal`). As fases lentas aparecem depois de longas sequências de GPU?
- **Outros processos** usando GPU ou memória (Ollama residente, `WindowServer`, indexação do Spotlight em `target/`). Registre o `top`/`ps` de GPU durante as fases.
- **Alocação e residência de buffers Metal** (`MTLResidencySet`, purgeable state, heaps). Buffers despaginados pelo SO entre requests?
- **Ordem e tempo dentro do processo.** As fases lentas aparecem no início do processo, depois de N requests ou depois de prefill longo?

## Método
- Instrumente sem mudar a matemática: série temporal por passo (verify GPU, draft GPU, decode GPU, timestamps), mais as amostras de sistema no mesmo relógio. Salve em CSV ou JSON e faça gráficos simples (PNG ou tabela) no relatório.
- Rodadas longas (≥ 20 min) no servidor e in-process, com e sem as mitigações candidatas, alternadas.
- Qualquer mudança de código: bit-idêntica (`idxj_verify_identity`, `idxk_spec_identity`) e com os gates do comum.

## Posse de arquivos
Você é o único worker de GPU. Seus:
- instrumentação em `metal_engine.rs`, `spec.rs`, `verify.rs`, `plan.rs`, `backend/src/recorder.rs`, `server/**`;
- scripts em `/tmp/idxl/` e `bench/`;
- testes novos `tests/idxl_*`.

Outra fatia (ARQ1b, só documentação) pode estar escrevendo em `docs/reference/` e nos `AGENTS.md` dos crates; não toque nesses arquivos.

## Entrega
- Relatório `docs/tasks/_worker_reports/IDXl.md` com:
  - causa(s) e a evidência;
  - mitigação e números antes/depois (servidor 1K/8K/32K, N=3, A/B alternado);
  - protocolo de medição recomendado.
- Doc em `docs/benchmarks/2026-12-1x-idxl-gpu-variance.md`.
- Se precisar de `sudo` (powermetrics) ou de mudar configuração do sistema, peça ao coordenador via `ask`. Não mude configuração do sistema sozinho.
- `worker_done` com resumo de 5–10 linhas.

## Autorização do owner (2026-12-15)
O owner autorizou `sudo` **somente para `powermetrics`**, pedindo a senha por diálogo gráfico (nada de senha guardada): use sempre `docs/tasks/_runner/pm-sudo.sh <args do powermetrics>`, ex. `docs/tasks/_runner/pm-sudo.sh --samplers gpu_power,thermal,cpu_power -i 200 -o /tmp/idxl/pm-<rodada>.txt`. O script chama `sudo -A` com um askpass que abre um diálogo do macOS para o owner digitar a senha. Antes de disparar, avise o coordenador via `ask` ("vou pedir a senha do powermetrics agora") para o owner saber que o diálogo é legítimo; agrupe as amostragens para pedir o mínimo de vezes (uma execução longa de powermetrics por rodada). Se o diálogo for cancelado, siga sem powermetrics. Qualquer outro uso de sudo ou mudança de configuração do sistema continua exigindo `ask`.
