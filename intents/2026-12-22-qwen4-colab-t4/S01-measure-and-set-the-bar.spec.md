---
kind: spec
id: LH-I002-S01
intent: LH-I002
milestone: M1
title: "Measure the free T4 and its ceiling, set the bar with Strata and llama.cpp, decide fit and architecture"
state: judging         # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: duet
priority: 2
depends_on: []         # PR #10 (workflow `cuda (Colab T4)` and run.sh) merged 2026-12-22
needs_mac: true        # Colab jobs are dispatched by the Mac runner; the Mac GPU is not used
draft: S01-measure-and-set-the-bar.draft.md
source: null
approval:
  by: owner
  at: 2026-12-22T16:30:17Z
  spec_hash: d031b88a835a7dc1ed0dc5371ad75618f6f425693fddf7d61577db06fe2bb8be
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQWPMjGLgtxmPqheANUXydb
  quote: "Sim, vale para as duas"   # reply to "Esse \"ok para tudo\" vale também para as outras duas: ... e \"aprovo a S01\" do qwen4 (#18)?" (cmsg_01UxSukBWj4nVfUtqr2oC2zEWSssVags2K3LiNK1gcf3yb), which followed the owner's "Ok para tudo" (cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP)
judge:
  verdict: adjust
  family: openai
  model: local Codex CLI (Mac session; model not reported)
  rubric: "RUBRIC v3 §C"
  spec_hash: d031b88a835a7dc1ed0dc5371ad75618f6f425693fddf7d61577db06fe2bb8be
  at: 2026-12-25T01:20:00Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/26
owner_only: true   # changes a workflow; dispatched through the owner's Mac runner
pr: https://github.com/EduardoShibukawa/llm-homelab/pull/26
updated: 2026-12-25
---

# LH-I002-S01 — Measure the free T4 and set the bar

## Why

Every later choice in LH-I002 depends on numbers nobody has published for the free Colab
tier: host RAM, disk, PCIe and download speed decide whether Qwen4 fits by low-bit experts,
by a GPU expert cache, or by both. And "beat the references" needs a reference measured on
the same box, not the High-RAM number from a README. The owner's order: Strata's metrics
first, then optimize until the T4's ceiling, so this SPEC measures both the references and
the ceiling. It covers the INTENT's "machine specs and ceiling", "bar measured, not copied"
and "architecture decided on purpose", and prepares S02–S05. It changes no engine code.

## Scope

In:

1. **Colab jobs on the runner.** The `cuda (Colab T4)` workflow (PR #10) gains a `job`
   input: `tests` (today's behavior, default), `probe`, `ref-strata` and `ref-llamacpp`.
   Each job prints one line
   `LLMH_COLAB_RESULT {json}` to the log and as a job annotation, so a cloud session can read
   it through the API, as the other runner jobs do. Timeout per job; the runtime stops on
   every exit path; output goes through the existing scrub (no e-mail, no home path).
2. **Machine specs** (`scripts/colab/probe.py`, runs inside the runtime), the spec sheet of
   the free box that the owner asked for: GPU name, driver, CUDA version, compute
   capability, VRAM total and free; host RAM total and available; free disk where we can
   write; vCPU count and model; device-to-device bandwidth (GB/s); FP16 tensor-core GEMM
   throughput (TFLOPS, 4096³, median of 5); host-to-device and device-to-host bandwidth,
   pinned and pageable (256 MB, median of 5); disk sequential read (MB/s) and 4 KiB random
   read (IOPS) on a 2 GB file. Two sessions, at different times of day.
3. **Weight source as on the Mac** (owner's answer to INTENT question 1): the official
   checkpoint converted by `hf2pack`. The probe also lists the checkpoint's files and sizes
   through the Hugging Face API, times the download of one ≥ 1 GB shard, and times `hf2pack`
   on that shard with the Colab CPU (all deleted afterwards). The results doc extrapolates the
   per-session time and the disk needed when shards are converted one at a time; if either
   does not fit a session, it goes back to the owner with the numbers.
4. **Reference R1: Strata** (owner's first target; `scripts/colab/ref_strata.py`): Strata at
   a pinned release, built in the session for CUDA `sm_75` (its README lists the RTX 20
   series), running its Qwen4 Compact pack (11.49 GB, made for 12 GiB cards) with its
   documented settings for that card size. 3 repetitions in one session: prefill of the 512
   and 4096-token fixed prompts, 256 greedy decode tokens on the code-edit and prose prompts
   with and without its MTP draft if it exposes the switch, perplexity if it has a tool for
   it, and VRAM and host RAM peaks. If it does not start on the free box (host RAM, disk,
   architecture), the job records the error and Strata's stated requirement, and the owner
   hears it before R2 becomes the only bar.
5. **Reference R2: llama.cpp** (`scripts/colab/ref_llamacpp.py`): llama.cpp at a pinned release,
   built in the session for `sm_75`, running Qwen4-35B-A3B from the public Unsloth GGUFs with
   the engram on disk (mmap, lazy) and the documented T4 flags (FlashAttention, q8_0 KV,
   GPU expert cache sized to the free VRAM). Two candidates: **UD-IQ2_M** (main weights fit
   in VRAM) and **UD-IQ3_XXS** (the quant of the published T4 run, with the expert cache).
   Per candidate, 3 repetitions in one session:
   - prefill: `llama-bench` pp512 and pp4096;
   - decode: `llama-bench` tg128 without MTP, and 256 greedy tokens with the MTP draft
     (draft 2) on two fixed prompts (code edit, prose) with its timing output;
   - perplexity: `llama-perplexity` on the first 16 chunks of 512 tokens of the WikiText-2
     raw test split (fetched in the session, sha256 recorded);
   - peaks: VRAM (sampled `nvidia-smi`) and host RAM (`/proc/meminfo`).
   **R2** is the candidate with the highest MTP decode that runs without OOM; its perplexity
   is the quality bar of the INTENT. Both rows are reported.
   The fixed prompts go into `scripts/colab/prompts/` with their sha256, so S05+ uses the
   same text.
6. **Budget, ceiling and fit plan.** `scripts/byte_budget.py` gains expert and trunk bit
   widths, FLOPs per token and a VRAM fit report, run on the official `config.json`. The
   results doc gives the **T4 ceiling** (decode: bytes per token ÷ measured device bandwidth;
   prefill: FLOPs per token ÷ measured FP16 tensor-core throughput), and per option the VRAM
   and host RAM it needs, the bytes read per decode token and its decode ceiling:
   - **F1** all weights in VRAM, experts at 2–3 bits, trunk at 4/8 bits;
   - **F2** GPU expert cache, the rest in pinned host RAM, loaded over PCIe with
     one-layer-ahead prefetch;
   - **F3** mixed precision: hot experts at higher bits in VRAM, low-bit copies for misses;
   - the engram on disk for all three, with the probe's disk numbers.
   Plus the per-session weight time from item 3. It ends with a recommendation for S02 and
   the rule behind it.
7. **Architecture review** → `docs/ADRs/007-cuda-engine-boundary.md`, status `proposed`.
   It evaluates where a second, very different backend plugs in (discrete memory, offload,
   low-bit experts) and compares:
   - **A.** shared blocks, plans and strategies over a device port (the CUDA spec's C1:
     refactor the 37 `gpu` files that touch `objc2`, validated on the Mac);
   - **B.** a separate CUDA engine behind the existing engine port
     (`model::engine_api::LmEngine`), sharing loader, config, oracle, tokenizer and
     `harness_io`, and extracting shared pure logic (speculative acceptance, depth control,
     sampling, PLE gather) only when the CUDA engine needs it;
   - **C.** B now, A later where the two engines turn out to repeat the same orchestration.
   For each pattern it proposes, the ADR says the problem it solves and the second user that
   justifies it: Ports and Adapters at the engine boundary; Strategy for expert residency
   (F1/F2/F3) and for the weight source; a recorded plan replayed as a CUDA Graph, mirroring
   `DecodePlan`. It gives a recommendation; the owner decides when reviewing the PR.
8. **Iteration log.** `LOG.md` of this INTENT gets one entry per measurement: intent, run,
   result, why, decision.
9. **CUDA spec pointer** (owner said yes to INTENT question 6): §1 and §6 of the CUDA spec
   point to LH-I002 for the full model on the T4.

Out: any engine change (S02+); our own perplexity and top-1 harness (S05); quality anchor
on the Mac (S05).

## Done when

- [ ] **AC-1** The workflow offers `probe`, `ref-strata` and `ref-llamacpp` with their own timeouts, `run.sh` accepts them, and `colab_job.py` maps each to its module and writes a failed result for an unknown job (tests `test_dispatches_to_the_job_module`, `test_unknown_or_missing_job_writes_a_failed_result`).
- [ ] **AC-2** Machine specs (G1): two `probe` runs whose results are `ok` with an empty `missing` list, and the probe's parts are tested (tests `test_gpu_specs_parses_nvidia_smi`, `test_host_specs_reads_proc_files`, `test_disk_speed_small_file_is_cleaned_up`, `test_pick_shard_takes_smallest_over_1gb`, `test_weight_source_times_download_and_hf2pack`, `test_main_reports_missing_and_errors`).
- [ ] **AC-3** The fixed prompts match their manifest's sha256 (test `test_manifest_matches_the_prompt_files`).
- [ ] **AC-4** R1 (G2): the Strata measure run's result is `ok` with at least 3 repetitions in every list of repetitions, or it is not `ok` and carries `error` and `stated_requirement`; either way the run has a `LOG.md` entry (tests `test_inspect_mode_returns_the_qwen4_setup_code_without_building`, `test_inspect_mode_dumps_the_engine_argument_code`, `test_inspect_mode_dumps_the_tier_conversion_code`, `test_inspect_mode_dumps_the_whole_main_install`, `test_build_picks_only_real_qwen4_targets`, `test_discover_mode_downloads_nothing`, `test_build_failure_keeps_the_output_tail`, `test_prepare_extracts_an_archive_pack`, `test_measure_mode_times_generate_runs`).
- [ ] **AC-5** R2 (G2): the llama.cpp run's result names `r2`, and every candidate that ran has at least 3 bench samples per test, at least 3 MTP repetitions per prompt, a perplexity and both peaks (tests `test_parsers`, `test_cpu_moe_layers_and_oom`, `test_mtp_decode_talks_to_a_loopback_server`, `test_main_dry_run_picks_r2_and_records_failures`).
- [ ] **AC-6** Budget and fit (G3): `byte_budget.py` on the official `config.json` with the probe's numbers prints the fit block (tests `test_parameter_breakdown_matches_the_published_size`, `test_ceilings_follow_the_measured_numbers`, `test_fit_options`, `test_cli_json_has_the_fit_block_only_when_asked`).
- [ ] **AC-7** The results doc `docs/benchmarks/2026-12-23-colab-t4-baseline.md` has the sections machine specs, weight source, parameters and the T4 ceiling, R2, R1, fit options and the S02 recommendation, and each run it cites links to an Actions run.
- [ ] **AC-8** ADR 007 is `proposed` and names options A, B and C, the patterns and the contention map with M2b.
- [ ] **AC-9** `LOG.md` has an entry linking every `cuda (Colab T4)` run labelled `lh-i002-s01-*`.
- [ ] **AC-10** §1 and §6 of the CUDA spec point to LH-I002.
- [ ] **AC-11** G4: no `lh-i002-s01-*` Colab job log holds a private or tailnet IPv4 address, a home path or an e-mail address.
- [ ] **BC-1** The real runs: two `probe` runs whose `probe.gpu.name` names a Tesla T4, one `ref-llamacpp` run and one `ref-strata` measure run, each with a `LLMH_COLAB_RESULT` line.

## Verifier

```sh
set -euo pipefail
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; export TMPDIR="$T"
R=repos/EduardoShibukawa/llm-homelab
# AC-1, AC-2, AC-3, AC-4, AC-5, AC-6 (G1, G3): every named test ran and passed, none was skipped, and the whole run
# passed (a runner, since the tests print result lines between the verbose markers)
python3 - <<'PY'
import io, unittest
names = """test_dispatches_to_the_job_module test_unknown_or_missing_job_writes_a_failed_result
test_gpu_specs_parses_nvidia_smi test_host_specs_reads_proc_files test_disk_speed_small_file_is_cleaned_up
test_pick_shard_takes_smallest_over_1gb test_weight_source_times_download_and_hf2pack test_main_reports_missing_and_errors
test_manifest_matches_the_prompt_files
test_inspect_mode_returns_the_qwen4_setup_code_without_building test_inspect_mode_dumps_the_engine_argument_code
test_inspect_mode_dumps_the_tier_conversion_code test_inspect_mode_dumps_the_whole_main_install
test_build_picks_only_real_qwen4_targets test_discover_mode_downloads_nothing test_build_failure_keeps_the_output_tail
test_prepare_extracts_an_archive_pack test_measure_mode_times_generate_runs
test_parsers test_cpu_moe_layers_and_oom test_mtp_decode_talks_to_a_loopback_server test_main_dry_run_picks_r2_and_records_failures
test_parameter_breakdown_matches_the_published_size test_ceilings_follow_the_measured_numbers test_fit_options
test_cli_json_has_the_fit_block_only_when_asked""".split()
suite = unittest.defaultTestLoader.loadTestsFromNames(["scripts.colab.test_colab_jobs", "scripts.test_byte_budget"])
def flat(s):
    for t in s:
        yield from (flat(t) if isinstance(t, unittest.TestSuite) else [t])
ran = {t.id().rsplit(".", 1)[1] for t in flat(suite)}
result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
bad = {t.id().rsplit(".", 1)[1] for t, _ in result.failures + result.errors + result.skipped}
missing = [n for n in names if n not in ran or n in bad]
assert result.wasSuccessful() and not result.skipped and not missing, (missing, len(result.skipped))
PY
# AC-1: workflow choices and timeouts, run.sh case
for j in probe ref-strata ref-llamacpp; do grep -qE "^\s+- $j$" .github/workflows/cuda-colab.yml; done
python3 - <<'PY'
import json, re
wf = open(".github/workflows/cuda-colab.yml").read()
m = re.search(r"timeout-minutes: \$\{\{ fromJSON\('(\{.*?\})'\)", wf)
t = json.loads(m.group(1))
assert all(t[j] > 0 for j in ("probe", "ref-strata", "ref-llamacpp")), "AC-1 timeouts"
PY
grep -qE "probe\|ref-strata\|ref-llamacpp" scripts/colab/run.sh
# AC-6: the CLI on the official config with the probe's VRAM
python3 scripts/byte_budget.py --config scripts/testdata/qwen4-35b-a3b.config.json --vram-gb 15 --json | python3 -c "import json,sys; assert 'fit' in json.load(sys.stdin), 'AC-6'"
# AC-2, AC-4, AC-5, BC-1: the real runs (PROBE1, PROBE2, STRATA and LLAMA are run ids in LOG.md)
for run in "$PROBE1" "$PROBE2" "$STRATA" "$LLAMA"; do
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  gh api "$R/actions/jobs/$job/logs" | grep -m1 "LLMH_COLAB_RESULT {" | sed 's/.*LLMH_COLAB_RESULT //' > "$T/$run.json"
done
gh api "$R/actions/runs/$STRATA" --jq .display_title | grep -q "ref-strata"
gh api "$R/actions/runs/$LLAMA" --jq .display_title | grep -q "ref-llamacpp"
STRATA="$STRATA" python3 - "$T/$PROBE1.json" "$T/$PROBE2.json" "$T/$STRATA.json" "$T/$LLAMA.json" <<'PY'
import json, os, sys
p1, p2, st, ll = (json.load(open(p)) for p in sys.argv[1:5])
for p in (p1, p2):
    assert p["ok"] and p["missing"] == [] and "T4" in p["probe"]["gpu"]["name"], "AC-2 / BC-1 probe"
def rep_lists(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("reps", "samples_ts") and isinstance(v, list):
                yield v
            else:
                yield from rep_lists(v)
    elif isinstance(x, list):
        for v in x:
            yield from rep_lists(v)
if st.get("ok"):
    assert st.get("mode") == "measure" and all(len(v) >= 3 for v in rep_lists(st)), "AC-4 reps"
else:
    assert st.get("error") and st.get("stated_requirement"), "AC-4 failure record"
assert f"actions/runs/{os.environ['STRATA']}" in open("intents/2026-12-22-qwen4-colab-t4/LOG.md").read(), "AC-4 LOG"
assert ll.get("r2"), "AC-5 r2"
for c in ll["candidates"]:
    if not c.get("ok"):
        continue
    assert all(len(b["samples_ts"]) >= 3 for b in c["bench"].values()), "AC-5 bench"
    assert all(len(v["reps"]) >= 3 for v in c["mtp_decode"].values() if isinstance(v, dict)), "AC-5 MTP"
    assert c["perplexity"]["ppl"] and c["peak_vram_mib"] and c["peak_host_ram_mib"], "AC-5 ppl and peaks"
PY
# AC-7: the results doc's sections and run links
doc=docs/benchmarks/2026-12-23-colab-t4-baseline.md
for h in "## 1. Machine specs" "## 2. Weight source" "## 3. Parameters and the T4 ceiling" "### R2: llama.cpp" "### R1: Strata" "## 5. Fit options" "## 6. Recommendation for S02"; do
  grep -qF "$h" "$doc"
done
! grep -oE "\]\([^)]*actions[^)]*\)" "$doc" | grep -vE "\]\(https://github.com/EduardoShibukawa/llm-homelab/actions/runs/[0-9]+\)"
# AC-8: ADR 007
adr=docs/ADRs/007-cuda-engine-boundary.md
grep -qiE "^(\*\*)?status(\*\*)?:? *proposed" "$adr"
for w in "**A. " "**B. " "**C. " "## Contention map"; do grep -qF "$w" "$adr"; done
# AC-9 and AC-11 (G4): every lh-i002-s01 Colab run is in LOG.md, and its log is clean
# (a private or tailnet IPv4 address, not 127.0.0.1 and not a dotted version number like 0.1.74.1)
PRIVATE_IP='(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01])|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)'
for run in $(gh api "$R/actions/workflows/cuda-colab.yml/runs?per_page=100" --jq '.workflow_runs[]|select(.display_title|test("lh-i002-s01"))|.id'); do
  grep -q "actions/runs/$run" intents/2026-12-22-qwen4-colab-t4/LOG.md || { echo "AC-9: run $run not in LOG.md"; exit 1; }
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  ! gh api "$R/actions/jobs/$job/logs" | grep -nE "$PRIVATE_IP|/Users/|/home/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"
done
# AC-10: the CUDA spec's pointers
spec=docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md
test "$(grep -c "LH-I002" "$spec")" -ge 2
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| G1 | `cuda (Colab T4)` with `job=probe`, 2 sessions | Colab via Mac runner | AC-2 |
| G2 | `cuda (Colab T4)` with `job=ref-strata` and `job=ref-llamacpp`, 3 reps each | Colab via Mac runner | AC-4 and AC-5; per engine and candidate the decode spread (max − min) / median is at most 5%, or a fourth repetition ran and the spread is in `LOG.md` |
| G3 | the Verifier's `byte_budget.py` part | cloud | AC-6 |
| G4 | `engine-linux`, `secret-scan`, and the Verifier's AC-11 part | cloud | green, and AC-11 |

## Decision (A/B)

No A/B here. R1 and R2 become the bar for every speed SPEC of LH-I002 (S07, S08), and the
T4 ceiling the end point. The iteration rule for those SPECs, from the owner: one hypothesis per iteration behind an
`LLMH_*` flag; A (previous best) and B alternated 3 times in the same Colab session, because
different sessions can land on different hosts; median per side; promote only with a gain
and no regression past the SPEC's limit; intent, result and why in `LOG.md` and in the PR.
The architecture option (A, B or C in ADR 007) is the owner's choice at the review of this PR
(question 3); until then the ADR stays `proposed`.

## Dependencies and order

Front matter: depends_on: none; needs_mac: true; priority: 2.

- **PR #10** (the `cuda (Colab T4)` workflow and `run.sh`): merged 2026-12-22, before this SPEC started.
- **LH-I002-S09** (LocalMaxxer, approved, PR #58 merged): depends on this SPEC and touches the same files (`colab_job.py`, `run.sh`, `cuda-colab.yml`, `test_colab_jobs.py`, the baseline doc, `LOG.md`); its branch starts from `main` after this PR merges. Its quality check needs R2's greedy text, which `ref_llamacpp.py` records from run 3 on.
- **M2b (LH-I001)**: shares the Mac runner's single job slot, and its jobs go first (priority 1); the only open M2b PR, #64, edits a SPEC document in another INTENT and shares no file. Every dispatch here checks the runner queue first.
- **S02 to S08** of LH-I002 start after this SPEC: S02 from the fit table and the recommendation, S05 and S07 from R1 and R2.
- Order inside S01: the DRAFT's tasks 1 to 11, one Colab job at a time.

## Size and risk

- Risk class: **medium** (builds and runs third-party engines, inside the Colab runtime only).
- Slices of at most about 300 diff lines each (DRAFT), tests included.

Touch files:

- `.github/workflows/cuda-colab.yml`
- `.github/workflows/bench-scripts.yml`
- `scripts/colab/run.sh`
- `scripts/colab/README.md`
- `scripts/colab/common.py`
- `scripts/colab/colab_job.py`
- `scripts/colab/probe.py`
- `scripts/colab/ref_strata.py`
- `scripts/colab/ref_llamacpp.py`
- `scripts/colab/test_colab_jobs.py`
- `scripts/colab/prompts/`
- `scripts/byte_budget.py`
- `scripts/test_byte_budget.py`
- `scripts/testdata/qwen4-35b-a3b.config.json`
- `docs/benchmarks/2026-12-23-colab-t4-baseline.md`
- `docs/ADRs/007-cuda-engine-boundary.md`
- `docs/README.md`
- `docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md`
- `intents/2026-12-22-qwen4-colab-t4/LOG.md`

## Risks and rollback

| Risk | Limit |
|---|---|
| The free tier gives no T4 at that moment | the job fails fast on `nvidia-smi`; retry later; no retry loop |
| Usage limits | at most 4 Colab sessions a day; a quota error stops for the day (INTENT question 7) |
| A candidate does not fit (RAM or disk) | that is a result: recorded, the other candidate kept |
| A long silent step trips the Colab CLI's silence limit | the job prints a heartbeat every 15 s and `run.sh` passes `--timeout 600` |
| A reference job runs too long | per-job timeouts: `probe` 60 min, `ref-strata` 210 min, `ref-llamacpp` 240 min |
| Strata is a one-person project with packs of its own format | pinned release `v0.2.40`; llama.cpp stays R2, so the bar never rests on one engine; when Strata cannot run on the free box, the failure record goes to the owner |
| A Colab log holds an IP, a home path or an e-mail (AC-11 fails) | revoke any secret first, delete that run's logs (`gh api -X DELETE repos/EduardoShibukawa/llm-homelab/actions/runs/<id>/logs`), fix the scrub in `run.sh`, rerun |

Rollback: the workflow change is one input with `tests` as default; the scripts are new files; revert the PR.

## Questions for the owner

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| 1 | INTENT question 6: this INTENT replaces the CUDA spec's "does not fit the free T4" and the ≥ 24 GB plan for C5/C6. OK? | (a) yes; (b) no | (a) | (a), yes (owner, 2026-12-22), with "Ok para tudo" for every open question of this INTENT | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" | Scope 9, AC-10 |
| 2 | OK to build Strata and llama.cpp and download Strata's Compact pack (11.5 GB) and the public Unsloth GGUFs (about 27–29 GB each) inside Colab for the references? | (a) yes; (b) no | (a) | (a), yes (owner, 2026-12-22) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" | Scope 4 and 5 |
| 3 | ADR 007: when do you pick A, B or C? | (a) at the review of this PR, with the ADR `proposed` until then; (b) now, before the measurements | (a): the measurements decide how much offload matters; my starting view is C | (a), at the PR review (owner, 2026-12-22, approving S01 as written) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQWPMjGLgtxmPqheANUXydb, "Sim, vale para as duas" | Scope 7, Decision (A/B), AC-8 |
