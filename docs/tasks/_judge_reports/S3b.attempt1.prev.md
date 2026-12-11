# Juiz S3b — Bloco MoE (re-julgamento)

**Modelo juiz: opencode/deepseek-v4.1-flash-free**

Fontes lidas: `docs/tasks/_judge_specs/COMMON.md`; plano `docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md` (convenções ≈97-107, seção `### S3b` em 235-253, linha S3b da tabela da seção 3 em 574); `docs/tasks/_worker_specs/{S3b.md,COMMON.md}`; relatório `docs/tasks/_worker_reports/S3b.md`; código `engine/crates/model/src/moe_block.rs` e `engine/crates/model/tests/parity_s3b_moe.rs`; fundação reusada (`engine/crates/model/src/{qlinear.rs,precision.rs}`); dumps `~/.cache/llm-homelab/dumps/v2/P2` + `docs/tasks/TASK-002-artifacts/dumps/v2/{CAPTURE_MANIFEST.json,compare_S3b.json}`; referência `/Users/shibuka/Projetos/mtplx/.venv/lib/python3.13/site-packages/mlx_lm/models/qwen3_next.py:325-355` e `/tmp/mtplx-clean-v2/mtplx/models/qwen4_exp.py:1382-1478`.

Estado encontrado: o código e o relatório do worker são os mesmos da rodada anterior (mtimes 05:45 / 05:32 / 05:52), e a rodada de correção disparada depois (`docs/tasks/_logs/S3b-worker-060223.log`) foi interrompida (`exit=143`) antes de editar qualquer coisa. O julgamento anterior (`S3b.attempt2.prev.md`) permanece válido; este relatório o reproduz de forma independente.

## 1. Comandos de gate rodados por mim

### 1.1 Gate da fatia — **FALHOU**

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine
lockf -k /tmp/llmh-pack.lock cargo test --release -p model --test parity_s3b_moe -- --ignored --nocapture
# EXIT=101
```

Trechos da saída (modo asserted, `bf16_emu`):

```text
{"layer":0,"pass":"prefill","precision":"bf16_emu","tensor":"moe_router_probs","rel_l2":0.0062216,"pass":true}
{"layer":0,"pass":"prefill","precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0071506,"max_abs":0.0078125,"cos":0.9999746,"pass":true}
{"layer":3,"pass":"prefill","precision":"bf16_emu","tensor":"moe_router_probs","rel_l2":0.0061230,"pass":true}
{"layer":3,"pass":"prefill","precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0106917,"max_abs":0.00390625,"cos":0.9999431,"pass":false}
{"test":"...","layer":3,"pass":"prefill","tensor":"moe_out_own_unambiguous_rows","rows":16,"rel_l2":0.010811,"pass":false}
{"layer":39,"pass":"prefill","precision":"bf16_emu","tensor":"moe_out_forced","rel_l2":0.0077050,"pass":true}
{"test":"parity_s3b_moe","compare_json":".../compare_S3b.json","pass":false}

thread 'moe_parity_p2_layers_0_3_39' panicked at crates/model/tests/parity_s3b_moe.rs:539:5:
S3b MoE parity failed:
layer 3 prefill (bf16_emu): moe_out (forçado) rel_l2=0.010692 > 0.01
layer 3 prefill (bf16_emu): moe_out próprio nas 16 linhas não ambíguas rel_l2=0.010811 > 0.01
test result: FAILED. 0 passed; 1 failed; 0 ignored; 2 filtered out; finished in 1.71s
```

Efeito colateral esperado: a execução regravou `compare_S3b.json` com `"pass": false` e exatamente as duas `failures` acima (mesmos valores do worker).

### 1.2 `cd engine && cargo test --workspace` (sem `--ignored`) — **verde**

```text
EXIT=0
model (lib): 38 passed; 0 failed; 5 ignored
parity_s3b_moe: 2 passed; 0 failed; 1 ignored   (o #[ignore] é só o teste que toca o pack)
moe_block (unit): 7 passed; 0 failed
harness-io: 11 passed; tokenizer: 16 passed; server: 1 passed; demais alvos ok; doc-tests ok
```

## 2. Critérios de aceite (números medidos por mim, `bf16_emu`)

| # | Critério (plano S3b) | Limite | Medido | Status |
|---|---|---|---|---|
| 1 | `router_probs` — camadas 0 / 3 / 39 (prefill) | `rel_l2 ≤ 1e-2` | 6.2216e-3 / 6.1230e-3 / 6.8208e-3 | **ok** |
| 1b | `router_probs` no decode (0/3/39) — extra | `≤ 1e-2` | 0.0 bit-exato nos três | **ok** |
| 2 | Conjunto top-8 igual ao `topk_idx` em ≥ 99% das linhas | ≥ 99% | 17/23 (73.9%), 16/23 (69.6%), 15/23 (65.2%); decode 1/1 | **critério literal não atingido**; a escape clause do plano é satisfeita: todas as divergências têm gap `prob8−prob9 = 0.0 < 1e-3` e estão listadas em `compare_S3b.json` |
| 3 | `moe_out` com roteamento **forçado** pelos `topk_idx` da ref | `≤ 1e-2` | camada 0: 7.1506e-3 ✅ · **camada 3: 1.0692e-2 ❌** · camada 39: 7.7050e-3 ✅ | **FALHA (camada 3 prefill)** |
| 3b | Decode (`P2+decode`) — extra ao plano | `≤ 1e-2` | 4.0033e-3 / 8.9434e-3 / 7.6293e-3 | **ok** |
| 4 | `moe_out` com roteamento próprio, linhas não ambíguas | `≤ 1e-2` | L0 7.280e-3 (17 linhas) ✅ · **L3 1.0811e-2 (16 linhas) ❌** · L39 7.129e-3 (15 linhas) ✅; decode 4.003e-3/8.943e-3/7.629e-3 ✅ | **FALHA (camada 3 prefill)** |

Evidência auxiliar (não é o critério): com índices **e** pesos da referência (`moe_out_forced_ref_weights`), que isola dequant+GLU+down+shared do nosso roteador, os valores são 6.6413e-3 / 9.8251e-3 / 7.3990e-3 — passam, mas a camada 3 (9.825e-3) já está a 98% do limiar. O nosso `topk_probs` sobre os índices da ref difere 5.156e-3 na camada 3 prefill, e essa parcela empurra o total para 1.0692e-2.

O modo `f32` puro (registrado no JSON, não asserted) também falha na camada 3: `forced` 1.0946e-2 no prefill e 1.2689e-2 no decode; `own_unambiguous` 1.0992e-2 no prefill. Ou seja, não é um artefato de escolha de `Precision` nem de limiar.

## 3. Fidelidade à referência MTPLX (linha S3b da tabela da seção 3)

| Ponto da referência | Referência | `moe_block.rs` | Status |
|---|---|---|---|
| `qwen3_next.py:334-336` | `softmax(gate(x), axis=-1, precise=True)` sobre os 256 experts **antes** do top-k | `router_probs`/`softmax_row` sobre 256 (`:66-78`, `:231-244`) | ok |
| `qwen3_next.py:338-343` | `argpartition(kth=-k)[..., -k:]`; `scores/Σscores` com `norm_topk_prob=True` | `select_topk` desc/empate→menor índice (`:83-98`); `normalize_weights_with` (`:107-138`) | ok (ordem própria difere do argpartition; a soma ponderada não depende da ordem) |
| `qwen3_next.py:345` + `switch_layers.py` | `y = (switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)` | `combine` agrupa por expert e acumula `w·y_e` (`:349-399`) | ok na fórmula; ordem de redução difere (ver P3) |
| `qwen3_next.py:347-348` + `attention_math.py:39-45` | `sigmoid(shared_expert_gate(x)) · shared_expert(x)` | `:405-429` | ok |
| `qwen4_exp.py:1382-1475` | roteia igual; `return ...astype(x.dtype)` (bf16) | emulação bf16 nas fronteiras (`round_scalar`/`rp`/`silu_at`) | ok (empírica; P3) |
| Quantização | experts 4-bit g64 (`[256,512,256]`/`[256,2048,64]`); router e shared 8-bit g64 | `QLinear` infere bits do shape e `open` valida 8/4 + g64 (`:171-200`) | ok |

## 4. Checklist anti-trapaça

| Item | Status | Evidência |
|---|---|---|
| Gate rodado pelo juiz, sob `lockf` e `--release` | **executado e falhou** | §1.1, EXIT=101 |
| Limiares exatos do plano | ok | `parity_s3b_moe.rs:28-30`: `1e-2`, `1e-2`, `1e-3`; `5e-2` só num tensor informativo (`moe_topk_probs`) |
| Teste que não testa nada / stub / valor hard-coded | ok | o gate abre o `Pack`, lê os dumps, roda o forward real e calcula `rel_l2`/`cos`; `pass` vem da comparação (`:457-462`, `:502-506`) |
| `#[ignore]` indevido | ok | 1 `#[ignore]` (`:276`), só no teste que toca o pack; 7 unitários + 2 testes sem pack rodam no workspace |
| Cópia da referência como saída | ok | `moe_out` é saída do Rust; `topk_*` da ref só entram como forçamento/verificação |
| f32 materializado > 64 MB / experts inteiros | ok | maior transitório `[members≤23, 2048]` f32 ≈ 188 KB (`:349-399`); `QLinear` dequantiza linha a linha |
| `RealEmbedLmHead::load` / `+1` em norm | ok | grep negativo em `moe_block.rs` e no teste |
| Dumps regravados para "bater" | ok | 30/30 arquivos MoE de P2 (camadas 0/3/39, prefill+decode) conferem sha256 com `CAPTURE_MANIFEST.json` (mismatched=0); mtime 02:56, anterior ao código (05:32/05:45) |
| Arquivos de outras fatias alterados | ok | só `moe_block.rs` (05:45) e `parity_s3b_moe.rs` (05:32) no escopo; `moe.rs` segue em 22:21; `compare_S3b.json` é o artefato previsto |

## 5. Problemas encontrados

| # | Sev. | Onde | Descrição / correção exigida |
|---|---|---|---|
| **P1** | **Alta (bloqueante)** | aceite S3b; `engine/crates/model/tests/parity_s3b_moe.rs:457-462` (forçado) e `:502-506` (próprio) | **O gate da fatia falha**: camada 3 / P2 prefill, `moe_out` forçado `rel_l2 = 1.0692e-2 > 1e-2` (6,9% acima) e próprio nas 16 linhas não ambíguas `1.0811e-2 > 1e-2`. O teste está correto e não relaxou nada; o aceite escrito não foi atingido. **Correção exigida (sem mexer no limiar):** reduzir o erro do bloco. A evidência deste julgamento mostra que a fórmula/dequant conferem (com índices e pesos da ref, 9.825e-3) e que o excedente vem de (a) piso de arredondamento da cadeia escalar (~9,2e-3, já medido pela rodada anterior) somado a (b) a diferença de 5,16e-3 do nosso `topk_probs`. Caminhos: alinhar a aritmética dos matmuls quantizados ao `gather_qmm` do MLX (arquivo `qlinear.rs` é da S0/S8; exige coordenação e nova medição) e/ou emenda explícita do limiar pelo dono do plano, com esta evidência. Nem o worker nem o juiz podem relaxar o limiar. |
| **P2** | Média | `parity_s3b_moe.rs:322-375` | O critério "top-8 igual em ≥ 99% das linhas" não é atingido literalmente (65,2–73,9%). O teste implementa a escape clause (toda divergência com gap `prob8−prob9 < 1e-3`; aqui todas = 0.0, listadas no JSON), leitura defensável do plano, mas a primeira frase do critério fica sem atendimento. **Exigido:** confirmação/waiver do dono do plano para "escape clause prevalece" e registro da taxa medida. |
| P3 | Baixa (qualidade) | `moe_block.rs:37-64` (`silu_at`), `:318-431` | A emulação bf16 das fronteiras é empiricamente ajustada (arredondar `sigmoid` a bf16 antes do produto) e não derivada do grafo de ops do MLX; a redução dos 8 experts acumula em f32 e arredonda no fim, enquanto a ref faz `sum` em bf16. Não é trapaça e não muda o veredito, mas merece justificativa documentada e reavaliação após o alinhamento do `QLinear`. |
| P4 | Informativo | `engine/crates/model/src/{real_forward.rs,qsa.rs}` | Warnings de build (`unused_parens`) em arquivos de outras fatias; não alterados. |
| P5 | Informativo | `compare_S3b.json` | `moe_out` próprio no tensor completo chega a 8,8% (f32) / valores altos por causa das linhas empatadas (gap 0.0); o plano declara isso informativo quando há empate. |

O relatório do worker é honesto: declara o gate vermelho, não relaxa limiares, isola a causa e pede decisão ao juiz. A rodada de correção seguinte foi abortada sem produzir mudança.

## 6. Conclusão

O código é fiel à fórmula da referência (softmax preciso sobre 256, top-8 com renormalização, GLU, shared com gate sigmoidal, shapes/bits/grupos corretos), não materializa experts, não usa `+1`, não toca arquivos alheios, e os dumps conferem com o manifest. Porém **o gate da fatia falha** (EXIT=101) e **dois critérios de aceite não são atingidos** na camada 3 / P2 prefill: `moe_out` forçado `1.0692e-2` e próprio nas linhas não ambíguas `1.0811e-2`, ambos acima de `1e-2`. O critério literal de top-8 ≥ 99% também não é alcançado (escape clause satisfeita). Pela regra do juiz ("FAIL se qualquer gate falhar ou qualquer aceite não for atingido"), o veredito é FAIL. A correção exige alinhamento do matmul quantizado ao kernel do MLX (fora do escopo editável desta fatia; coordenar com S0/S8) e nova medição, ou emenda explícita do limiar pelo dono do plano — a evidência de teacher-forcing total que passa (9.825e-3) não substitui o critério escrito.

VERDICT: FAIL
