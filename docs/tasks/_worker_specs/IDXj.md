# Worker IDXj — custo do verify na GPU / custo por token aceito (1K ≥ 100, 8K ≥ 95)

Leia primeiro `docs/tasks/_worker_specs/TIDX-COMMON.md`, depois `docs/tasks/_worker_reports/IDXi.md` (Fase 2) e `docs/tasks/_worker_reports/IDXg.md`.

## Ponto de partida (servidor, máquina quieta, depth 2, base = commit judge-IDXi)
- 1K 84,0 tok/s · 8K 79,0 · 32K 74,3. O host está resolvido (~1,5 ms/passo).
- O verify de 3 linhas custa 18–21 ms de GPU por passo, contra ~14 ms de um decode M=1. A IDXi estima o teto atual em ~97 tok/s em 1K; para chegar a 100/95 é preciso verify ≤ ~16 ms **ou** ≥ ~2,2 tokens aceitos por passo.

## Alvo
Servidor (protocolo comum, porta 8114) com 1K ≥ 100 tok/s e 8K ≥ 95 tok/s em depth 2. Métrica de trabalho: ms de GPU por token emitido.

## Fatos úteis (não prescritivos)
- Decode é limitado por banda de memória: 3 linhas sobre os mesmos pesos densos deveriam custar perto de 1 linha. Descubra pelo perfil por kernel (verify contra decode) de onde vêm os +5–7 ms: qmv_wide em M=3, união de experts MoE (3 linhas × top-8 podem ler até 24 experts), atenção/indexer rows=3, lm_head em 3 linhas, barreiras/ondas a mais.
- Alavancas de aceitação também valem se a saída não mudar: FRSpec no draft (autorizado pela E9 (e)(i); o verify continua com vocabulário completo), qualidade da cabeça MTP, escolha de depth por contexto. Meça a taxa de aceite em prompts não repetitivos também (código, ~0,52 hoje em 8K), não só no prompt do bench.
- Referência MTPLX read-only em `/tmp/mtplx-clean-v2` (como ele faz o verify e o FRSpec). O serviço MTPLX do owner está descarregado; não o recarregue.

## Posse de arquivos
Você é o único worker editando. Seus: `verify.rs`, `spec.rs`, `mtp.rs`, `k_qmv_wide.rs`, `k_gather.rs`, `blk_moe.rs`, `k_attn.rs`, `k_index.rs`, `plan.rs`, `k_fused.rs`, `metal_engine.rs`, kernels correspondentes, testes novos `tests/idxj_*`. Matemática nova em kernel exige paridade provada pelos gates (v14_verify, v15_spec, v11b_fused, idxc_plan, idxg_long_mtp, E1(b)).

## Gate próprio (além do comum)
- Perfil por kernel do verify antes e depois, em ms/passo.
- Decode no servidor em 1K/8K/32K depth 2, com a máquina quieta, e taxa de aceite em pelo menos 2 prompts por contexto (o do bench e um de código).
- Saída greedy: E1(b) contra depth 0. Se mexer só em custo, sem mudar a matemática, a saída deve ser idêntica ao base.
