# Handoff — `llm-homelab` (2026-12-21, pós-S0..S8b)

**HEAD:** `7c6edc2` (`main`, sem push/deploy)
**Servidor vivo:** `serve` default em `http://127.0.0.1:8011` (`task-2393`, `LLMH_BACKEND=metal`, `LLMH_QSA_INDEXER=1`, `LLMH_PREFILL_PATH=batched`, `LLMH_PREFIX_CACHE=exact`, `MTP_DEPTH=3`, `MTP_ADAPTIVE=1`, `LOOKUP_DRAFT=1`, `BF16` KV).
**Config do `pi`:** limpa em `~/.pi/agent/models.json` e `settings.json` (backups `*.bak-20261221`) — único provedor local **`llmh/qwen4-mtplx`** (default), mantendo remotos (`numes`, `coarena`, `centai`) e `nvidia` built-in intacto (`auth.json`).
**Hardware / energia:** Apple M3 Max 48 GB, AC Power, `swap delta 0.0 MB`.

---

## 1. Trabalho ativo em andamento (NÃO perder!)

- **Worker S8c (`dispatchId: ctx_5246d38d49d3`, `agent: pi`, `model: llmh/qwen4-mtplx`)**:
  - Rodando **100% local** no nosso `:8011` (custo de API `$0`).
  - Tarefa: wiring de `verify_tokens_topk` (`metal_engine.rs`, `spec/engine.rs`, `sampler.rs`) usando `blk_top::topk_rows` (adicionado em **S8b** `7c6edc2`), com fallback limpo para `CopyLogits::Yes` quando `top_k == 0`, `top_k > 64`, penalidades ativas ou `logprobs` habilitado.
  - Spec: `docs/specs/2026-12-21-gpu-topk-sampling-spec.md`.
  - Primeiro comando na nova sessão:
    ```bash
    orca orchestration check --run run_c1a2f53fc76f --terminal term_a74b1feb-7ab6-4ed6-a16f-775cc3ae5b5f
    orca orchestration worker-list --environment local --json
    git status -s && git diff --stat
    ```

- **Aba irmã `OC`**: `term_25f74f7c-11eb-4d98-874f-56b666037c44` (idle, alinhada).

---

## 2. Tudo que foi otimizado, medido e commitado nesta sessão

| Commit | Fatia | Ganho verificado (AC Power, `lockf`) |
|---|---|---|
| `91f6d21` | **Fatia A** (`k_attn_sparse_2pass_1_i8`) | GQA=8 threadgroup staging + busca binária + loop contíguo + escala fatorada + `precise::exp` `lane<8`: `8K` `int8` decode **`68.5 → 86.5 tok/s`**, TTFT `8.417s → 5.261s` |
| `80e354c` | `#[cfg(test)]` em `LookupPolicy::debug_snapshot` | Zerou último warning de `dead_code` no crate `gpu` |
| `0fdcce0` | Plano/spec S0–S7 | `docs/specs/2026-12-21-coding-agent-optimization-plan.md` |
| `6f0b8ad` | **S0a** (`cached_tokens` telemetry) | Server emite `usage.prompt_tokens_details.cached_tokens` (`91.9–97.7%` hit real visível no `agentsview`) |
| `eee3ba9` / `f4e1461` / `13c0d85` | **S0b** (`scripts/bench_coding_agent.py`) | Bench real do perfil `pi` (`8K→17K` / `32K→44K`, `--mixed`, `quality` piso `2048` → **`5/5 PASS`**) |
| `caa205c` | **S1** (`GDN out_proj` fusion) | **NO-GO** provado no design (física de 512 TGs / `64×–512×` recompute; `M=1` anterior regrediu `+0.635 ms/tok`) |
| `6de3bc3` | **S2** (`k_norm_rope_partial`) | **T0 bit-exact (`ulp=0`, 6/6)**, `-20` dispatches/step; `32K→44K` quente: TTFT `-12%..-21%`, decode `+20%..+36%` |
| `305e9d2` | **R1 + R3** (`metal_engine.rs`) | R1: `restore_prefix_snapshot` zero-copy p/ prefixo residente + `zip` lockstep. R3: `sync_qsa_cache_lengths_after_decode` `O(1)` (antes re-quantizava prefixo inteiro na CPU a cada token `int8`!) → `8K int8` **`92.4 tok/s`** |
| `e187814` | **R2** (`PrefillLayerWeights` lazy) | Cache de pesos por camada + `config::v12_debug_layers()` fora do loop de chunks → `32K→42K` quente **`1.11–1.23s` (`-22%` TTFT), `98.0–106.5 tok/s` (`+23%` decode) vs S0b** |
| `1245663` / `762b110` | **S3-cpu / S3-gpu** (`u8 group-16` assimétrico) | Mesmo `1.25 B/elem`; MSE em shifted `[2..5]` **`~825×` menor**; `8K u8` **`94.5 tok/s` (pico `96.9`, `+38.0%` vs `68.5`!)**, `32K→42K` quente `91.8–97.9 tok/s` |
| `797160e` | **R4** (`decode_greedy`) | Argmax direto da GPU (`CopyLogits::No`), pula cópia de `~1 MB/token` no AR/fallback |
| `fe2c0d8` / `3b71564` / `d75293c` | **S4a / S4b / S4-blit** (`BatchEngine`) | EMA por slot + budget 16 linhas + reuse de buffers + `MTLBlitCommandEncoder::copyFromBuffer` (`StorageModePrivate` lazy). `batch_engine_smoke` **5/5 PASS** (`174.9 vs 161.2`, `+8.5%`). HTTP `2.6K` Rust: **`B=4 +14.6%`** (`59.0 vs 51.5`), **`B=8 +10.8%`** (`74.0 vs 66.8`) |
| `ad3f7b2` | **S7** docs | `docs/architecture/llm-homelab-engine-guide.md` (`225` l.) + `CONTRIBUTING.md` (`102` l.) |
| `449bb81` / `7c6edc2` | **S8 spec / S8b** | `k_topk_block` + `k_topk_reduce` (`K<=64`, `160 B/linha` vs `993 KB/linha`, **`6,200×` menos tráfego GPU→CPU**), `gpu --lib 154/154 PASS` |
| `c863db7` | `scripts/greenfield_visual.py` | Loop Pomodoro self-contained + Chrome headless + **visão local**: `T=0.0` `102.9 → 120.2 tok/s`, score `1/10 → 9/10` (`pass: True`); `T=0.2` `80.8 tok/s`, score `3/10 → 9/10` (`pass: True`) |

---

## 3. Aprendizados-chave (NÃO repetir erros!)

1. **Perfil real no `agentsview` (`pi`, 8 sessões / 144 turnos)**: `~8K` frio no T1 → `16K–74K` quente, `Δin≈500–811` tok/turno (`95–98%` prefix hit), `out` mediano `220–270` tok (rajadas até `1,260`). Decode em `16K–74K` domina o tempo de parede.
2. **Sampling (`bench/run_llmh.py`, 20 tarefas de código)**:
   - `T=0.0` (greedy): `18/20` · **`101.50 tok/s`** (`+8.2%` vs `MTPLX` `93.83`) · `wall≈98s`
   - `T=0.2, p=0.95, k=20`: **`19/20`** · `74.12 tok/s` (`-27.0%`) · `wall=159.2s`
   - `T=0.6, p=0.95, k=20`: `18/20` · `69.39 tok/s` (`-31.6%`) · `wall=161.0s`
   - `T=0.6, p=0.95, k=20, presence_penalty=0.5`: `19/20` · **`41.36 tok/s` (`-59.3%`, `2.9×` wall!)** — **NÃO usar `presence_penalty` até ir para GPU!**
3. **S3 `u8 group-16` assimétrico**: `scale` e `min` são **por token, por grupo**, então **NÃO** pode descartar `min_k(t,g)` — ele entra como `k_min * q_sum` (pré-computado 1× por lane). `max_abs=0.00171` na GPU bateu `0.00172` no oráculo Python.
4. **S1 GDN `norm+gate+out_proj`**: `out_proj` tem 512 TGs → fundir força recompute ou staging impossível. A fusão viável futura é `recurrence → norm+gate` (`1×` compute, `0×` recompute).
5. **Visão local (`vision.rs`)**: funciona muito bem (deu score `1/10` em tela branca e `9/10` com críticas reais de contraste/anel!), mas leva **`~51–65s`** por imagem `1280×800` porque ainda roda em CPU `f32`.
6. **OpenCode free quota**: `opencode/deepseek-v4.1-flash-free` bateu limite free; usar **`opencode-go/deepseek-v4-pro`** ou **local `pi` + `llmh/qwen4-mtplx`** (`$0` API!).
7. **Effort no `llmh/qwen4-mtplx`**: `medium`/`low` é o ponto ideal para slices bem especificados (`xhigh` é `~3.8×` mais lento sem ganho em tarefas claras).

---

## 4. Próximos passos (em ordem)

1. **Fechar S8c** (worker `ctx_5246d38d49d3` em andamento): revisar diff, rodar `cargo check --release --workspace --tests` + `cargo test --release -p model --lib sampler` e commitar.
2. **Validar S8b+S8c na GPU** (AC Power, `lockf`):
   - Parar `serve :8011`, rodar `synthetic_topk_matches_the_cpu_full_sort` (`--ignored --test-threads=1`).
   - Rebuild `serve` release, religar em `:8011`.
   - **S8d**: rodar A/B de `T=0.2` e `T=0.6` (`top_p=0.95, top_k=20`) em `bench/run_llmh.py` (meta: `T=0.2 >= 88 tok/s`, `T=0.6 >= 82 tok/s`) + atualizar `docs/specs/2026-12-21-gpu-topk-sampling-spec.md` e `docs/architecture/llm-homelab-engine-guide.md`.
3. **Opcional (alto impacto futuro)**:
   - Portar `vision.rs` (CPU `f32`, `51s/img`) para Metal (`<2s/img`).
   - `quality_gate.py` teacher-forced `kl_mean` no novo `u8 group-16` (`LLMH_KV_DTYPE=int8`, meta `<= 0.005`).
   - `scripts/bench_coding_agent.py` + `greenfield_visual.py` como regressão periódica.
4. **Aba separada de refatoração/limpeza**: revisar caminhos legados (ex.: server single vs batch), consolidar índice `AGENTS.md` + skills locais do repo (`llmh-bench`, `llmh-kernel-parity`, `llmh-pr-verify`), PR checklist com GitHub artifacts.

---

## 5. Restrições fixas (anti-drift)

- **Não fazer `git push`/deploy.**
- **Não tocar** `docs/benchmarks/ratchet.json` nem `docs/tasks/TASK-003-artifacts/compare_V12.json` (dirty pré-existente).
- **1 processo GPU por vez** sob `lockf -k /tmp/llmh-pack.lock`, em **AC Power**.
- Quando um worker local `pi/llmh` estiver ativo, **não** rodar benchmarks GPU em paralelo.

---

## 6. Como trabalhamos (fluxo & governança)

- **Sessão principal (cara) = arquiteto / revisor / validador final**: planeja specs com `file:line`, evita drift, revisa diffs e roda os gates finais — **não** gasta contexto implementando tudo manualmente.
- **Execução delegada**:
  - Preferencial: **workers locais no `pi` + `llmh/qwen4-mtplx`** (`$0` API, 1 por vez, CPU-only, `medium`/`low` effort para slices claros) — já dogfoodando o engine e validando no `agentsview`.
  - Paralelo / design read-only / auditoria: **`opencode-go/deepseek-v4-pro`** em arquivos disjuntos (OpenCode free bateu limite).
- **Coordenação com a aba `OC`** (`term_25f74f7c-11eb-4d98-874f-56b666037c44`): sempre alinhar antes de parar/reiniciar `:8011` ou pegar o `lockf`.
- **Critério de validação**: nunca promover flag/otimização sem A/B controlado no workload real (`bench_coding_agent.py` / `run_llmh.py` / `greenfield_visual.py`); sempre entender o *porquê* de cada parâmetro (não testar cegamente) e documentar inclusive o que foi rejeitado.
- **Para a aba de refatoração (após S8)**: manter `AGENTS.md` enxuto como índice, criar skills locais (`llmh-bench`, `llmh-kernel-parity`, `llmh-pr-verify`), `CONTRIBUTING.md` (já criado) com PR checklist e anexar JSONs de benchmark via GitHub artifacts.
