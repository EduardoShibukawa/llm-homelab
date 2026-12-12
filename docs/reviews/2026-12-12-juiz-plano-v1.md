# Juiz JV1 — revisão do plano de fatias da V1

Modelo juiz: nvidia/stepfun-ai/step-5-preview

Data: 2026-12-12 · Escopo: julgamento do plano `docs/reviews/2026-12-12-plano-v1-fatias.md` (sessão somente leitura; apenas este arquivo foi escrito). Máquina: M3 Max, na tomada, ociosa. Nada de GPU/pack foi tocado sem lock; todas as medições foram leitura de arquivo/JSON.

---

## 1. Achados da §0 — todos corretos, com 3 ressalvas cosméticas

**N1 (offsets ímpares → V0a): CONFIRMADO.** Li os 8+len(header) dos 7 safetensors com `struct`/`json`:

| arquivo | data_start (8+hdr) | paridade | tensores em offset absoluto ímpar |
|---|---|---|---|
| model-00001 | 53.593 (ímpar) | %256=89 | 394/394 |
| model-00002 | 57.833 (ímpar) | %256=233 | 420/420 |
| model-00003 | 61.684 | %4=0, %256=244 | 0/447 (alin 4 ✓) |
| model-00004 | 57.923 (ímpar) | %256=67 | 420/420 |
| model-00005 | 52.144 | %16=0, %256=176 | 0/377 (alin 16 ✓) |
| mtp.safetensors | 6.825 (ímpar) | %256=169 | 58/58 |

A conclusão do plano está certa e é forte: nos 4 arquivos com header ímpar, **todos** os tensores ficam em offset ímpar absoluto (nenhum `device const uint*`/`setBufferOffset` válido sobre eles), e 00003/00005 só chegam a 4/16 bytes — nada próximo dos 256 B que a V0a exige. Pack realinhado é necessário; o gate "offset %256 == 0 com sha por tensor idêntico" é a proteção certa. **Ressalva (cosmética):** "os offsets relativos à área de dados são todos ≥ 8 B" é falso para o primeiro tensor de cada arquivo (rel = 0); os *absolutos* é que são todos ≥ 6.825. Corrigir a redação.

**N2: CONFIRMADO.** `sysctl`: `hw.pagesize = 16384`, `hw.memsize = 51.539.607.552 B`; `df`: 394 GiB livres.

**N3 (spike): CONFIRMADO.** `spike/phase_minus_1/results/rust_metal_chained_v2.json`: `encode_cpu_us = 1.718,49 µs` para `kernels_per_eval = 80` → **21,5 µs/dispatch**; wall p50 4.792 **ms** vs GPU p50 2.405 ms; `gbps_gpu_p50 = 314,486` = `pct_of_roofline_gpu_p50 = 88,78%` de 354,24 (`roofline.json`). ~1.000 dispatches/token × 21,5 µs ≈ 21,5 ms → teto < 50 tok/s: a conclusão "risco nº 1" procede. Inspecionei `bench_chained_v2.rs:295-306`: o spike **cria um `computeCommandEncoder` novo por dispatch** (e `endEncoding` no mesmo passo) — a V0b ataca exatamente essa causa, o que dá credibilidade à meta de ≤ 5 µs. **Ressalva (cosmética):** a tabela escreve "4.792 µs contra 2.405 µs" — são ms.

**N4 (MTP): CONFIRMADO.** `mtp.safetensors` tem 58 tensores; `mtplx_runtime.json → mtp_contract`: `mtp_quant_group_size = 32` (g32 ✓), `mtp_position_mode = cache`, `mtp_depth_max = 3`, `post_norm`. Conferi o contrato de tamanho: expert único ≈ gate+up (512×512×4 bits ×2) + down (512×2048×4 bits) + escalas ≈ **1,69 MB** (bate com o plano); lm_head q8 = 508,6 MB medidos (plano: 540 MB); 508,6/620 ≈ 82-87% do draft ✓. `qwen4_exp.py:6916/6946/7025/7166` e `capture_mtp` referências existem.

**N5 (cap 2.048): CONFIRMADO.** `decode_bench.py` tem `--max-tokens` default 256 + prompt `decode_1k.txt` (~1K); `qsa.rs:38-39` ("dense … up to the cache's 2048-token cap"), `kvcache.rs:4` (`DEFAULT_MAX_CONTEXT = 2048`), `qwen4_exp.py:4585-4590` (dense ≡ sparse quando `last_nb ≤ block_topk`). Trilha T-IDX justificada.

**N6 (laço do servidor): CONFIRMADO.** `engine_thread.rs::generate`: `prefill → sample → decode(token)` um token por passo; `thinking.rs::ThinkingEngine::decode` aplica `budget.apply` a cada passo. A extensão `spec_step` e o processador por posição (V15) são necessidades reais.

## 2. Orçamento da §1 — coerente, conferido contra o pack

Meci os bytes por tensor no pack real (headers): HC 0,686 GB (plano 0,68 ✓), GDN in/out 0,696 (plano 0,65 ✓), QSA q/k/v/o (10 camadas) 0,304 (plano 0,29 ✓), MoE roteados 8/256 = 0,578 (plano 0,54 — subestimado 7%), shared expert 0,134, lm_head 0,509 (plano 0,54 — superestimado 6%), PLE 0,042 ✓. Soma = 2,95 GB ✓; + estado GDN f32 0,126 (plano 0,12 ✓) + KV → **W_AR = 3,07 GB/token ✓**. Teto da tabela: 354/3,07 = 115; 314/3,07 = 102; 280/3,07 = 91; 250/3,07 = 81; 220/3,07 = 72; 200/3,07 = 65 — **toda a coluna confere**; ≥ 96 tok/s AR exigiria ≥ 295 GB/s sustentados ✓ (o plano passa a tratar AR como marco V-M2, não gate — decisão correta).

§1.3: 256/110 passos = **2,33** e 256/123 = **2,08** tokens/passo conferem com os contadores 146/220 e 133/245 de `decode-referencia.md`; 101,1/2,33 = 43,4 passos/s → 23,0 ms/passo → 5,17/0,023 = 224 ≈ 226 GB/s efetivos do MTPLX ✓. O modelo de custo (verify r = k+1 linhas + k drafts; expert 1,69 MB × 40 camadas = 67,6 MB/expert-todas) fecha internamente: V(3)=3,93 + 2 drafts = 5,17; V(4)=4,33 + 3 drafts = 6,19; as três tabelas de banda necessária (213/222/232, 238/248/258, 201/209/218, 226/235/244) e o sentido inverso (2,58/2,08/1,87) — **aritmética toda correta**. Metas de aceitação (≥ 2,2 off / ≥ 1,95 thinking) = 0,95 × 2,33/2,08 ✓, e os limiares de aceitação da V15 (≥ 0,63 off = 0,95×146/220; ≥ 0,51 thinking = 0,95×133/245) ✓. Prefill: ~6 GFLOP/token × 50% de 14 TFLOPS ≈ 1.200 tok/s, coerente com `mtplx_reference.prefill_1k_tok_s = 1200` ✓.

**Ressalva (cosmética):** o α back-calculado não fecha: α + α² = 1,33 ⇒ α = 0,756 (plano: 0,69); 1,08 ⇒ 0,65 (plano: 0,61). α não é usado em nenhum critério — corrigir ou remover a coluna.

## 3. Fatias: pequenas, disjuntas, gates executáveis, paridade numérica — 3 correções exigidas

Verifiquei o contrato de todas as 24 fatias V (+V16b opcional +T-IDX) contra as fontes: **tamanho adequado** (uma fatia = 1 kernel/bloco + 1 teste de paridade; nenhuma excede 4 h honestamente); **gates exatos e executáveis** (template com `cargo test --release -p gpu --test <TESTE> -- --ignored`, prefixo `lockf -k /tmp/llmh-pack.lock` em tudo que toca GPU/pack, `ratchet.py check` no fim); **critérios numéricos de paridade vs oráculo CPU** presentes em toda fatia (T0 mismatch=0, T1 ≤1 ULP/mismatch_frac/rel_l2, T2 estado f32, blocos teacher-forced ≤ 2e-3, E2E com pisos da E1: KL ≤ 1e-3 P1, 40/40 ≤ 1e-2 P2, 0,212894/0,8926 P3, greedy E1(b) — confirmei todos na Emenda E1); **métrica de ratchet por fatia** com `ratchet_pending/V<x>.json` e merge só pelo coordenador (confirmei `ratchet.py merge` e o `driver_v1.sh` fazendo check→update→commit só após PASS do juiz; E2 ratifica "nunca piorar").

**Arquivos disjuntos:** os 5 lotes paralelos são disjuntos entre si, e o `driver_v1.sh` (que li integralmente) respeita essa ordem e os `deps` (A: V0a∥V0b∥V13a; B: V1∥V3∥V4a; C: V2a∥V5a∥V7∥V8a; D: V2b∥V4b∥V5b∥V6; E: V9; F: (V10→V11a→V11b) ∥ (V8b→V12) ∥ V13b; G: V14→V15→V16a). `model/src` só é editado pela V13a (aditiva: `Qsa::new_with_prefix`, `open_with_prefix`, `load_with_prefix`, `load_mtp` — os pontos fixos em `qsa.rs:53`/`hc.rs:161` existem) ✓; os gates S antigos re-rodados na V13a protegem o oráculo ✓.

**Problemas (severidade → correção exigida no plano):**

- **P1 — média/processo.** Módulos Rust **novos** precisam de linha `pub mod` em `gpu/src/lib.rs`, que "é escrito só pela V0b": V8a tem a linha explicitamente reservada (`k_qmv_wide`), mas **V12 (`prefill.rs`) e V11b (`k_fused.rs`) não têm**. Sem isso a fatia trava em conflito de arquivo. **Correção:** V0b reserva também `pub mod prefill;`, `pub mod k_fused;` (e stub `prefill.rs`/`k_fused.rs`), como fez para os outros 17.
- **P2 — média.** O gate da V0b exige **encode ≤ 5 µs/dispatch** desde o primeiro dia, contra 21,5 µs medidos no spike. A causa raiz é identificável (encoder por dispatch — confirmei no código do spike), mas um salto 4× numa fatia de infra pode falhar as 3 tentativas do driver → `BLOCKED` e a V1 inteira para (o plano já tem "se ≥ 10 µs, investigar", mas o gate continua binário em 5). **Correção:** manter 5 µs como alvo do marco V-M0 e tornar o gate "**≤ 5 µs, ou ≤ 10 µs com causa investigada no relatório + `V0.dispatch_encode_us` registrado no ratchet**" — a V11a já fecha a conta (≤ 2 ms/token, ICB previsto).
- **P3 — baixa.** `driver_v1.sh`: deps de V14 são `V8a V5b V7` (plano: +V6 +V11b) e de V13b são `V13a V1 V4a` (plano: V13a + V9). Na prática o `wait` do lote F garante V11b/V9 antes de G, então a ordem real fecha — mas o documento deve mandar no driver. **Correção:** alinhar as linhas de deps a V14/V13b.
- **P4 — baixa/cosmética.** Contagens: "~1.700 tensores" (V0b) → real **2.116** (tronco 2.058 + mtp 58; manifest: 2.452 com vision+ngram); "São 22 fatias" → são **24** (V0a…V16a) + V16b opcional; N3 "4.792 µs" → ms; N1 "relativos ≥ 8 B" → absolutos; §1.3 α. **Correção:** revisar os 5 números; nenhum muda decisão.

**Conflitos de arquivo remanescentes:** nenhum bloqueante. `metal_engine.rs` é compartilhado V9/V11a/V12 — mitigado por `prefill.rs` e pela regra R13 (V12 só no método `prefill`). `recorder.rs` (backend) é tocado por V0b e V11a em fases distintas ✓.

## 4. Dependências, ordem e caminho crítico — corretos

Toda aresta do caminho crítico declarado (V0a→V0b→V1→V2a→V2b→V9→V10→V11a→V11b→V14→V15→V16a) existe nos `deps` das fatias; V9 é o join natural de {V2b, V4b, V5b, V6, V7} e portanto **V-M1 chega após ~9 fatias**, com os trilhos {V3,V4a}, {V5a}, {V6}, {V7} correndo em paralelo — cedo e sem falsa dependência. V13a no dia 1 (CPU/MLX) é a marcação certa para não atrasar V15. Nota menor: V14 só precisa de V11b "para medir o custo real" (critério (d)); mantê-lo após V11b é conservador e defensável (medir verify(3) contra o decode já fundido), mas se V14 atrasar, ele poderia rodar paralelo a V11b com o critério (d) remarcado depois. **V-M3 não fica bloqueado por V12** (prefill fora do gate de decode) ✓. Lotes paralelos têm no máximo 4 fatias, todas com arquivos disjuntos e lockf serializando a GPU — consistente com a fila única (nada roda 2 modelos locais; workers são de nuvem, `K=nvidia/moonshotai/kimi-k3.1-pro`, e o juiz é de outra família ✓).

## 5. Riscos — todos endereçados com mitigação concreta

**R3 (no-copy):** V0a realinha a 256 B + arquivo a 16 KiB; V0b checa `maxBufferLength` (≥ 4,3 GB ✓ confirmei o maior shard: 4.294.867.779 B < 2^32 típico de macOS) e usa `MTLResidencySet`; medição frio×quente prevista. **R6 (determinismo):** proibição de atomics em redução + teste de duas execuções bit-idênticas em toda fatia + determinismo como critério do E2E da V9. **R5 (precisão/caos MoE):** tiers T0/T1/T2, paridade teacher-forced com roteamento forçado, piso E1 no E2E (o "8% de quase-empate" confere com a E1). **R12 (indexer > 2048):** T-IDX explícita, `bail!` no cap mantido, DoD declara "V1-decode" com `/health` e ADR — e o gate agêntico da ASR-001 (65.536) fica explicitamente fora sem a T-IDX ✓. R1 (encode) tem V0b+V11a+V11b; R2 (page cache duplicado) tem `LLMH_PACK` realinhado em todos os testes + Δswap=0; R4 (RSS × no-copy) vira emenda de métrica antes da V16a, não gate — decisão honesta; R10 (térmico) protocolo frio um braço por vez (−9%/−21% confirmei em `decode-referencia.md`); R11 (startup < 20 s, ASR-001 L37-40 ✓) com `.metallib`/`MTLBinaryArchive`.

## Veredicto

O plano reproduz corretamente todas as evidências que cita (offsets ímpares, 21 µs/dispatch, contrato MTP, cap 2.048), o orçamento de banda fecha contra o pack real, as fatias são pequenas com arquivos disjuntos, gates executáveis e paridade numérica vs oráculo CPU, a ordem/dependências levar a V-M1 cedo e os riscos têm dono e mitigação. Os problemas encontrados são de redação, contagem e dois gates de processo (P1, P2, P3) — nenhum invalida a execução, mas **P1 e P2 devem ser corrigidos no plano antes do start** (reserva de `pub mod` em V0b; escape valve do gate de encode da V0b). P3 e P4 podem ser absorvidos no primeiro commit do coordenador.

VERDICT: PASS