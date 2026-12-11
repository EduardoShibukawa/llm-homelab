# Juiz S6a — Sampler completo (Rust, puro)

Modelo juiz: opencode-go/deepseek-v4-pro

## 1. Escopo verificado

Fatia S6a do plano (`docs/reviews/2026-12-10-juiz-j1-plano-fatias-mvp.md`, linhas 425-448): sampler puro com controles na ordem do MTPLX, defaults da SPEC-001, RNG semeado (SplitMix64), vetores sintéticos, χ² e erros tipados para NaN/Inf. Sem acesso ao pack, sem lock de pack necessário.

Fontes lidas:
- Plano: seção S6a e "Convenções comuns" + tabela da seção 3 (linha 580).
- Specs: `docs/tasks/_worker_specs/S6a.md` e `COMMON.md`.
- Relatório do worker: `docs/tasks/_worker_reports/S6a.md`.
- Código: `engine/crates/model/src/sampler.rs`, `engine/crates/model/tests/sampler.rs`, `engine/crates/model/src/generate.rs`.
- Referência MTPLX (read-only): `/tmp/mtplx-clean-v2/mtplx/sampling.py` (58-68, 220-293, 301-363) e `generation.py` (7942-8004, 8131-8189).

## 2. Comandos rodados (Gate)

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --workspace
```

Resultado (todos sem `--ignored`): **verde**. Resumo por alvo:
```
loader:      11 passed
harness-io:   1 passed
model lib:   24 passed; 5 ignored
s0_foundation:5 passed; 1 ignored
sampler:     16 passed
server:       2 passed
(doc-tests todos 0 passed; nenhum failure)
```

```bash
cd /Users/shibuka/Projetos/llm-homelab/engine && cargo test --release -p model --test sampler
```

Resultado (16 testes):
```
test defaults_match_spec_001 ... ok
test invalid_inputs_and_configs_return_typed_errors ... ok
test non_finite_logits_return_typed_errors ... ok
test min_p_is_relative_to_the_shaped_maximum ... ok
test legacy_sample_signature_remains_available ... ok
test repetition_penalty_uses_prompt_and_completion_once_per_token ... ok
test splitmix64_matches_reference_vectors ... ok
test top_p_includes_the_token_crossing_the_nucleus ... ok
test presence_and_frequency_penalties_use_completion_counts ... ok
test stateful_history_and_caller_owned_rng_are_equivalent ... ok
test top_k_then_top_p_uses_top_k_ranked_mass ... ok
test penalties_precede_temperature_and_greedy_argmax ... ok
test top_k_filters_and_breaks_ties_by_lower_index ... ok
test top_k_one_is_argmax_for_every_draw ... ok
test same_seed_reproduces_one_hundred_draws ... ok
test unfiltered_sampling_matches_softmax_chi_square ... ok

test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 6.82s
```

Métrica χ² (com `--nocapture`), medida por mim:
```
chi_square=4.708636, df=7, critical_p_0_01=18.475, draws=100000, observed=[1448, 3106, 4631, 6313, 10550, 14058, 25506, 34388]
```
`4.708636 < 18.475` → **p > 0.01**. A distribuição observada é monotônica crescente com os logits (não degenerada).

Verificação independente do SplitMix64 (Python, fora do repo): seed 0 produz
`0xe220a8397b1dcdaf`, `0x6e789e6aa1b965f4`, `0x6c45d188009454f` — idênticos aos vetores do teste (o terceiro aparece no teste como `0x06c45d188009454f`, mesmo valor com nibble alto zero).

## 3. Critérios de Aceite (um a um)

| Critério | Status | Evidência |
|---|---|---|
| Vetores sintéticos com resultado esperado à mão para cada controle | OK | `repetition_penalty_...`, `presence_and_frequency_...`, `top_k_filters_and_breaks_ties_...`, `top_p_includes_...`, `min_p_is_relative_...`, `top_k_then_top_p_...`, `penalties_precede_temperature_and_greedy_argmax` comparam contra `reference_softmax` independente ou frações exatas (4/7, 3/7, 4/9…). |
| Mesma seed → mesma sequência (100 draws) | OK | `same_seed_reproduces_one_hundred_draws` compara 2 samplers com a mesma seed em 100 draws e ainda afirma `!=` ao primeiro draw (amostra real). |
| `top_k=1` ≡ argmax | OK | `top_k_one_is_argmax_for_every_draw` (100 draws, inclui empate 3.0/3.0 → índice menor). |
| `top_p=1, top_k=0, min_p=0, temp=1` reproduz o softmax (χ² 10⁵, vocab 8, p>0.01) | OK | `unfiltered_sampling_matches_softmax_chi_square`: χ²=4.708636 < 18.475. |
| NaN/Inf → erro tipado | OK | `non_finite_logits_return_typed_errors` cobre NaN, +Inf, −Inf → `SamplerError::NonFiniteLogit{index,value}`. |
| Defaults SPEC-001 (temp 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, repetition 1.0, seed null) | OK | `defaults_match_spec_001`; `SamplerConfig::default()` com `seed: None`. |

## 4. Fidelidade à referência MTPLX

| Ponto | Referência | Implementação | Status |
|---|---|---|---|
| Ordem dos controles | `generation.py:8182-8187` (bias → repetition → presence/freq → temp → top-k/top-p → min_p) | `adjust_logits` (repetition, presence/freq) → temp → top-k → top-p → min_p em `shaped_distribution` | OK (bias fora do escopo S6a) |
| Repetition | `generation.py:7985` `mx.where(selected > 0, selected / penalty, selected * penalty)`; prompt+completion, por presença | `sampler.rs:346-352` (`>0` divide, `<0` multiplica, `==0` inalterado); `repetition_seen` = prompt∪completion | OK |
| Presence/frequency | `sampling.py:336` `out -= frequency*counts + presence*(counts>0)`, só completion | `sampler.rs:353-356` `adjusted -= presence + frequency*count`, só completion | OK |
| Temperature ≤ 0 → argmax | `sampling.py:222-225`; `generation.py:8146-8167` (argmax após penalidades) | `shaped_distribution` one-hot em `argmax_f64(&adjusted)`; `try_sample_with_history` retorna argmax direto | OK |
| Top-k determinístico (empate → menor índice) | `sampling.py:235-252` `deterministic_top_k_order` | `ranked.sort_by(prob desc, then idx asc)` + take(top_k) | OK |
| Top-p (núcleo sobre subset do top-k; token que cruza é incluído) | `sampling.py:255-293` `apply_top_p_top_k` | top-p itera só os `keep` do top-k, acumula `cumulative >= top_p` antes de descartar (cruza incluso) | OK |
| min_p relativo ao máximo moldado e renormalizado | `sampling.py:58-68` `min_p_filter` | `sampler.rs:231-240` threshold = min_p·max, drop `<`, renormaliza | OK |
| RNG | SplitMix64 (documentado) | `SplitMix64::next_f64` usa 53 bits altos · 2⁻⁵³ | OK |

Equivalência top-k/top-p confirmada: como top-k restringe o ranking antes do cálculo cumulativo do top-p, o resultado é idêntico ao da referência em todos os casos (o prefixo cumulativo dos top-k tokens é o mesmo nas duas ordens).

## 5. Problemas encontrados

Nenhum problema que viole aceite ou configure trapaça.

Observações menores (não bloqueiam — recomendações):
- **Info** — `sampler.rs:288-294` `sample()` (adaptador legado para `generate.rs`) retorna token 0 em erro e usa seed 0 para `seed=None`. É uma concessão documentada, pois a assinatura `-> usize` não propaga falha; `generate.rs` continua compilando e seu teste `generates_until_eos` passa. Não é violação.
- **Info** — `sampler.rs:376-385` `argmax_f64` indexa `values[0]` sem checagem de vazio, mas só é chamado após o guard `EmptyLogits` em `shaped_distribution`/`try_sample_with_history`. Sem efeito prático.
- **Info** — O χ² calcula a distribuição esperada via a própria `shaped_distribution` (autorreferente para o softmax), mas o softmax é verificado de forma independente contra `reference_softmax` nos testes de penalidade. Sem impacto no aceite.

Verificações de trapaça (todas negativas):
- Sem `#[ignore]` no teste da fatia (0 ignored); `--release` reproduz o gate.
- Sem stubs que fingem passar; os 16 testes afirmam comportamentos reais.
- Limiar χ² correto (18.475 = χ² crítico df=7, p=0.01) e não relaxado.
- Vetores SplitMix64 confirmados independentemente (não inventados).
- Arquivos editados apenas os da lista: `sampler.rs` (00:58) e `tests/sampler.rs` (01:00); `lib.rs`/`Cargo.toml`/stubs têm mtime 00:01 (trabalho do S0, anterior). Não há f32 materializado >64 MB nem +1 em norms (sampler puro).

## 6. Conclusão

Gate verde em `--release` e no `--workspace`; todos os aceites numéricos atingidos com evidência medida por mim; fidelidade à referência MTPLX confirmada ponto a ponto; nenhuma trapaça.

VERDICT: PASS
