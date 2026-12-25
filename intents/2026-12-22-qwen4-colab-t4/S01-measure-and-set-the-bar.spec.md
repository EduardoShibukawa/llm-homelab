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
  spec_hash: 8ae36ddf7428dfbb1f4171f505e19b7a118811d38a8d83321c074ee9ce4a383b
  at: 2026-12-25T04:55:00Z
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

1. **Colab jobs on the runner** (AC-1, BC-1). The `cuda (Colab T4)` workflow (PR #10) gains a `job`
   input: `tests` (today's behavior, default), `probe`, `ref-strata` and `ref-llamacpp`.
   Each job prints one line
   `LLMH_COLAB_RESULT {json}` to the log and as a job annotation, so a cloud session can read
   it through the API, as the other runner jobs do. Timeout per job; the runtime stops on
   every exit path; output goes through the existing scrub (no e-mail, no home path).
2. **Machine specs** (AC-2) (`scripts/colab/probe.py`, runs inside the runtime), the spec sheet of
   the free box that the owner asked for: GPU name, driver, CUDA version, compute
   capability, VRAM total and free; host RAM total and available; free disk where we can
   write; vCPU count and model; device-to-device bandwidth (GB/s); FP16 tensor-core GEMM
   throughput (TFLOPS, 4096³, median of 5); host-to-device and device-to-host bandwidth,
   pinned and pageable (256 MB, median of 5); disk sequential read (MB/s) and 4 KiB random
   read (IOPS) on a 2 GB file. Two sessions, at different times of day.
3. **Weight source as on the Mac** (AC-2) (owner's answer to INTENT question 1): the official
   checkpoint converted by `hf2pack`. The probe also lists the checkpoint's files and sizes
   through the Hugging Face API, times the download of one ≥ 1 GB shard, and times `hf2pack`
   on that shard with the Colab CPU (all deleted afterwards). The results doc extrapolates the
   per-session time and the disk needed when shards are converted one at a time; if either
   does not fit a session, it goes back to the owner with the numbers.
4. **Reference R1: Strata** (AC-4) (owner's first target; `scripts/colab/ref_strata.py`): Strata at
   a pinned release, built in the session for CUDA `sm_75` (its README lists the RTX 20
   series), running its Qwen4 Compact pack (11.49 GB, made for 12 GiB cards) with its
   documented settings for that card size. 3 repetitions in one session: prefill of the 512
   and 4096-token fixed prompts, 256 greedy decode tokens on the code-edit and prose prompts
   with and without its MTP draft if it exposes the switch, perplexity if it has a tool for
   it, and VRAM and host RAM peaks. If it does not start on the free box (host RAM, disk,
   architecture), the job records the error and Strata's stated requirement, and the owner
   hears it before R2 becomes the only bar.
5. **Reference R2: llama.cpp** (AC-3, AC-5) (`scripts/colab/ref_llamacpp.py`): llama.cpp at a pinned release,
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
6. **Budget, ceiling and fit plan** (AC-6, AC-7). `scripts/byte_budget.py` gains expert and trunk bit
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
7. **Architecture review** (AC-8; the INTENT's "architecture decided on purpose" and question 3 below) → `docs/ADRs/007-cuda-engine-boundary.md`, status `proposed`.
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
   Its contention map is here because the owner put LH-I002 in parallel with M2b (INTENT
   question 5, row 5 below): the map names each place where a CUDA SPEC and an M2b SPEC touch
   the same files, so S02 to S08 can be ordered against M2b.
8. **Iteration log** (AC-9; the owner's rule that every iteration reports its run, result and why). `LOG.md` of this INTENT gets one entry per measurement: intent, run,
   result, why, decision.
9. **CUDA spec pointer** (AC-10): INTENT question 6, which the owner answered yes (row 1
   below), reads "S01 updates that spec to point here"; so §1 and §6 of the CUDA spec point
   to LH-I002 for the full model on the T4, and nobody follows its old "does not fit" plan.

Out: any engine change (S02+); our own perplexity and top-1 harness (S05); quality anchor
on the Mac (S05).

## Done when

- [ ] **AC-1** The workflow offers `probe`, `ref-strata` and `ref-llamacpp` with their own timeouts, `run.sh` accepts them, `colab_job.py` maps each to its module and writes a failed result for an unknown job, `scripts/colab/README.md` lists the three jobs, and `bench scripts` runs both test files (tests `test_dispatches_to_the_job_module`, `test_unknown_or_missing_job_writes_a_failed_result`).
- [ ] **AC-2** Machine specs (G1): two `probe` runs whose results are `ok` with an empty `missing` list, and the probe's parts are tested (tests `test_gpu_specs_parses_nvidia_smi`, `test_host_specs_reads_proc_files`, `test_disk_speed_small_file_is_cleaned_up`, `test_pick_shard_takes_smallest_over_1gb`, `test_weight_source_times_download_and_hf2pack`, `test_main_reports_missing_and_errors`).
- [ ] **AC-3** The fixed prompts match their manifest's sha256 (test `test_manifest_matches_the_prompt_files`).
- [ ] **AC-4** R1 (G2): the Strata measure run's result is `ok` and its `measure` holds a `reps` list of at least 3 positive numbers for prefill at 512 and 4096 tokens and for decode on the code-edit and prose prompts; an `mtp` block with the same two decode lists, or a non-empty `mtp_reason` when Strata exposes no MTP switch; a positive `ppl`, or a non-empty `ppl_reason` when it has no perplexity tool; and positive `peak_vram_mib` and `peak_host_ram_mib`. Or the result is not `ok` and carries a non-empty `error` and `stated_requirement`. Either way the run has a `LOG.md` entry (tests `test_inspect_mode_returns_the_qwen4_setup_code_without_building`, `test_inspect_mode_dumps_the_engine_argument_code`, `test_inspect_mode_dumps_the_tier_conversion_code`, `test_inspect_mode_dumps_the_whole_main_install`, `test_build_picks_only_real_qwen4_targets`, `test_discover_mode_downloads_nothing`, `test_build_failure_keeps_the_output_tail`, `test_prepare_extracts_an_archive_pack`, `test_measure_mode_times_generate_runs`).
- [ ] **AC-5** R2 (G2): the llama.cpp run's result names `r2`, which is the `quant` of a candidate with `ok: true`; every candidate with `ok: true` has at least 3 positive bench samples for each of `pp512`, `pp4096` and `tg128`, at least 3 positive MTP repetitions for each of the two prompts, a positive perplexity and positive VRAM and host RAM peaks; every other candidate carries a non-empty `error` (tests `test_parsers`, `test_cpu_moe_layers_and_oom`, `test_mtp_decode_talks_to_a_loopback_server`, `test_main_dry_run_picks_r2_and_records_failures`).
- [ ] **AC-6** Budget and fit (G3): `byte_budget.py` on the official `config.json` (`scripts/testdata/`) with the probe's VRAM prints a fit block with options F1, F2 and F3 (tests `test_parameter_breakdown_matches_the_published_size`, `test_ceilings_follow_the_measured_numbers`, `test_fit_options`, `test_cli_json_has_the_fit_block_only_when_asked`).
- [ ] **AC-7** The results doc `docs/benchmarks/2026-12-23-colab-t4-baseline.md` has the sections machine specs, weight source, parameters and the T4 ceiling, R2, R1, fit options and the S02 recommendation, and every Actions link in it points to a run of this repository.
- [ ] **AC-8** ADR 007 has status `proposed`, the three options A, B and C, a patterns section and the contention map with M2b, and `docs/README.md` indexes it.
- [ ] **AC-9** `LOG.md` has an entry linking every `cuda (Colab T4)` run labelled `lh-i002-s01-*`.
- [ ] **AC-10** Sections 1 and 6 of the CUDA spec each point to LH-I002.
- [ ] **AC-11** G4: no readable `lh-i002-s01-*` Colab job log holds a private or tailnet IPv4 address, a home path or an e-mail address; a job log that cannot be read belongs to a run `LOG.md` records as "log deleted" or to a cancelled run; and for every run `LOG.md` records as "log deleted", each of its job logs answers HTTP 404.
- [ ] **BC-1** The real runs: two `probe` runs whose `probe.gpu.name` names a Tesla T4, one `ref-llamacpp` run and one `ref-strata` measure run, each with a `LLMH_COLAB_RESULT` line and the same JSON as a job annotation (`##[notice]`).

## Verifier

```sh
set -euo pipefail
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; export TMPDIR="$T"
R=repos/EduardoShibukawa/llm-homelab
LOG=intents/2026-12-22-qwen4-colab-t4/LOG.md

# AC-1, AC-2, AC-3, AC-4, AC-5, AC-6 (G1, G3): per module, every named test ran and passed and
# none was skipped; a missing name fails (a runner, since the tests print between verbose markers)
python3 - <<'PY'
import io, unittest
want = {
    "scripts.colab.test_colab_jobs": """test_dispatches_to_the_job_module test_unknown_or_missing_job_writes_a_failed_result
        test_gpu_specs_parses_nvidia_smi test_host_specs_reads_proc_files test_disk_speed_small_file_is_cleaned_up
        test_pick_shard_takes_smallest_over_1gb test_weight_source_times_download_and_hf2pack test_main_reports_missing_and_errors
        test_manifest_matches_the_prompt_files
        test_inspect_mode_returns_the_qwen4_setup_code_without_building test_inspect_mode_dumps_the_engine_argument_code
        test_inspect_mode_dumps_the_tier_conversion_code test_inspect_mode_dumps_the_whole_main_install
        test_build_picks_only_real_qwen4_targets test_discover_mode_downloads_nothing test_build_failure_keeps_the_output_tail
        test_prepare_extracts_an_archive_pack test_measure_mode_times_generate_runs
        test_parsers test_cpu_moe_layers_and_oom test_mtp_decode_talks_to_a_loopback_server
        test_main_dry_run_picks_r2_and_records_failures""".split(),
    "scripts.test_byte_budget": """test_parameter_breakdown_matches_the_published_size test_ceilings_follow_the_measured_numbers
        test_fit_options test_cli_json_has_the_fit_block_only_when_asked""".split(),
}
def flat(s):
    for t in s:
        yield from (flat(t) if isinstance(t, unittest.TestSuite) else [t])
skipped = []
for module, names in want.items():
    suite = unittest.defaultTestLoader.loadTestsFromName(module)
    if any(isinstance(t, unittest.loader._FailedTest) for t in flat(suite)):
        raise SystemExit(f"unittest: {module} did not import")
    ran = {t.id().rsplit(".", 1)[1] for t in flat(suite)}
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    bad = {t.id().rsplit(".", 1)[1] for t, _ in result.failures + result.errors + result.skipped}
    missing = [n for n in names if n not in ran]
    assert result.testsRun > 0 and not missing, (module, "missing", missing)
    skipped += [t.id() for t, _ in result.skipped]
    assert result.wasSuccessful() and not (bad & set(names)), (module, sorted(bad))
assert not skipped, ("skipped tests in the suite", skipped)
PY

# AC-1: workflow choices and timeouts, run.sh case, README, CI runs both test files
for j in probe ref-strata ref-llamacpp; do
  grep -qE "^\s+- $j$" .github/workflows/cuda-colab.yml
  grep -qF "| \`$j\` |" scripts/colab/README.md
done
python3 - <<'PY'
import json, re
wf = open(".github/workflows/cuda-colab.yml").read()
m = re.search(r"timeout-minutes: \$\{\{ fromJSON\('(\{.*?\})'\)", wf)
t = json.loads(m.group(1))
assert all(isinstance(t[j], int) and t[j] > 0 for j in ("probe", "ref-strata", "ref-llamacpp")), "AC-1 timeouts"
PY
grep -qE "probe\|ref-strata\|ref-llamacpp" scripts/colab/run.sh
grep -qF "scripts/test_byte_budget.py" .github/workflows/bench-scripts.yml
grep -qF "discover -v -s scripts/colab -p 'test_*.py'" .github/workflows/bench-scripts.yml

# AC-6: the CLI on the official config with the probe's VRAM
python3 scripts/byte_budget.py --config scripts/testdata/qwen4-35b-a3b.config.json --vram-gb 15 --json > "$T/budget.json"
python3 - "$T/budget.json" <<'PY'
import json, sys
fit = json.load(open(sys.argv[1]))["fit"]
names = json.dumps(fit)
assert all(f in names for f in ("F1", "F2", "F3")), "AC-6 fit options"
PY

# AC-2, AC-4, AC-5, BC-1: the real runs. Unless set by hand, the ids come from the runs this SPEC
# made (labels lh-i002-s01-probe*, lh-i002-s01-strata<n> for measure runs, lh-i002-s01-llamacpp*),
# newest first, among those LOG.md links: the two newest probe runs whose logs can be read, the
# newest Strata measure run and the newest llama.cpp run that succeeded
pick() {  # pick <title regex> <how many> [success]: newest runs with a readable log, linked in LOG.md
  gh api "$R/actions/workflows/cuda-colab.yml/runs?per_page=100" --jq ".workflow_runs[]|select(.display_title|test(\"$1\"))|select(\"${3:-any}\" == \"any\" or .conclusion == \"success\")|.id" |
    while read -r id; do
      grep -q "actions/runs/$id)" "$LOG" || continue
      job=$(gh api "$R/actions/runs/$id/jobs" --jq '.jobs[0].id')
      gh api "$R/actions/jobs/$job/logs" > /dev/null 2>&1 && echo "$id"
    done | head -n "$2" || true  # head stops the loop early; that is not a failure
}
probes=$(pick "probe .lh-i002-s01-probe" 2)
PROBE1=${PROBE1:-$(echo "$probes" | sed -n 1p)}; PROBE2=${PROBE2:-$(echo "$probes" | sed -n 2p)}
STRATA=${STRATA:-$(pick "ref-strata .lh-i002-s01-strata[0-9]+.$" 1)}
LLAMA=${LLAMA:-$(pick "ref-llamacpp .lh-i002-s01-llamacpp" 1 success)}
for v in PROBE1 PROBE2 STRATA LLAMA; do test -n "${!v}" || { echo "BC-1: no $v run found"; exit 1; }; done
test "$PROBE1" != "$PROBE2" || { echo "AC-2: the two probe runs are the same run"; exit 1; }
for run in "$PROBE1" "$PROBE2" "$STRATA" "$LLAMA"; do
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  gh api "$R/actions/jobs/$job/logs" > "$T/$run.log"
  grep -m1 "LLMH_COLAB_RESULT {" "$T/$run.log" | sed 's/.*LLMH_COLAB_RESULT //' > "$T/$run.json" || true
  python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$T/$run.json" 2>/dev/null || { echo "BC-1: run $run has no readable result line"; exit 1; }
  grep -m1 "LLMH_COLAB_RESULT {" "$T/$run.log" | sed 's/.*LLMH_COLAB_RESULT //' > "$T/$run.line"
  grep -m1 "##\[notice\]{" "$T/$run.log" | sed 's/.*##\[notice\]//' > "$T/$run.notice"
done
gh api "$R/actions/runs/$PROBE1" --jq .display_title | grep -q " probe "
gh api "$R/actions/runs/$PROBE2" --jq .display_title | grep -q " probe "
gh api "$R/actions/runs/$STRATA" --jq .display_title | grep -q "ref-strata"
gh api "$R/actions/runs/$LLAMA" --jq .display_title | grep -q "ref-llamacpp"
PROBE1="$PROBE1" PROBE2="$PROBE2" STRATA="$STRATA" LLAMA="$LLAMA" T="$T" LOG="$LOG" python3 - <<'PY'
import json, os
T, env = os.environ["T"], os.environ
res = {k: json.load(open(f"{T}/{env[k]}.json")) for k in ("PROBE1", "PROBE2", "STRATA", "LLAMA")}
for k, r in res.items():  # BC-1: the annotation carries the same result (cut at 4,096 characters)
    notice = open(f"{T}/{env[k]}.notice").read().strip()
    line = open(f"{T}/{env[k]}.line").read().strip()
    assert len(notice) >= 200 and line.startswith(notice[:200]), f"BC-1 annotation {k}"
def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
for k in ("PROBE1", "PROBE2"):  # AC-2, BC-1
    p = res[k]
    assert p["ok"] is True and p["missing"] == [] and "T4" in p["probe"]["gpu"]["name"], f"AC-2 {k}"
st = res["STRATA"]  # AC-4
assert st.get("mode") == "measure", "BC-1 Strata measure run"
def reps_ok(c):
    return isinstance(c, list) and len(c) >= 3 and all(num(v) for v in c)
if st.get("ok") is True:
    m = st["measure"]
    prompts = ("code_edit_512", "prose_512")
    cells = [m["prefill"][n]["reps"] for n in ("512", "4096")] + [m["decode"][p]["reps"] for p in prompts]
    assert all(reps_ok(c) for c in cells), "AC-4 prefill and decode reps"
    if m.get("mtp") is not None:
        assert all(reps_ok(m["mtp"][p]["reps"]) for p in prompts), "AC-4 MTP reps"
    else:
        assert isinstance(m.get("mtp_reason"), str) and m["mtp_reason"], "AC-4 MTP reason"
    assert num(m.get("ppl")) or (isinstance(m.get("ppl_reason"), str) and m["ppl_reason"]), "AC-4 perplexity"
    assert num(m.get("peak_vram_mib")) and num(m.get("peak_host_ram_mib")), "AC-4 peaks"
else:
    assert isinstance(st.get("error"), str) and st["error"] and isinstance(st.get("stated_requirement"), str) and st["stated_requirement"], "AC-4 failure record"
assert f"actions/runs/{env['STRATA']}" in open(env["LOG"]).read(), "AC-4 LOG entry"
ll = res["LLAMA"]  # AC-5
oks = [c for c in ll["candidates"] if c.get("ok") is True]
assert oks and ll["r2"] in [c["quant"] for c in oks], "AC-5 r2"
for c in ll["candidates"]:
    if c.get("ok") is not True:
        assert isinstance(c.get("error"), str) and c["error"], "AC-5 failed candidate"
        continue
    assert all(len(c["bench"][t]["samples_ts"]) >= 3 and all(num(v) for v in c["bench"][t]["samples_ts"]) for t in ("pp512", "pp4096", "tg128")), "AC-5 bench"
    assert all(len(c["mtp_decode"][p]["reps"]) >= 3 and all(num(r["decode_tok_s"]) for r in c["mtp_decode"][p]["reps"]) for p in ("code_edit_512", "prose_512")), "AC-5 MTP"
    assert num(c["perplexity"]["ppl"]) and num(c["peak_vram_mib"]) and num(c["peak_host_ram_mib"]), "AC-5 ppl and peaks"
PY

# AC-7: the results doc's sections, and every Actions link points to a run of this repository
doc=docs/benchmarks/2026-12-23-colab-t4-baseline.md
for h in "## 1. Machine specs" "## 2. Weight source" "## 3. Parameters and the T4 ceiling" "### R2: llama.cpp" "### R1: Strata" "## 5. Fit options" "## 6. Recommendation for S02"; do
  grep -qF "$h" "$doc" || { echo "AC-7: missing $h"; exit 1; }
done
grep -qE "\]\(https://github.com/EduardoShibukawa/llm-homelab/actions/runs/[0-9]+\)" "$doc"
! grep -oE "\]\([^)]*/actions/[^)]*\)" "$doc" | grep -vE "^\]\(https://github.com/EduardoShibukawa/llm-homelab/actions/runs/[0-9]+\)$"

# AC-8: ADR 007 and its index entry
adr=docs/ADRs/007-cuda-engine-boundary.md
grep -qE "^status: proposed$" "$adr"
for w in "**A. " "**B. " "**C. " "## Patterns" "## Contention map"; do grep -qF "$w" "$adr" || { echo "AC-8: missing $w"; exit 1; }; done
grep -qF "(ADRs/007-cuda-engine-boundary.md)" docs/README.md

# AC-9: every lh-i002-s01 Colab run has a LOG.md entry
runs=$(gh api "$R/actions/workflows/cuda-colab.yml/runs?per_page=100" --jq '.workflow_runs[]|select(.display_title|test("lh-i002-s01"))|.id')
test -n "$runs"
for run in $runs; do grep -q "actions/runs/$run)" "$LOG" || { echo "AC-9: run $run not in LOG.md"; exit 1; }; done

# AC-10: sections 1 and 6 of the CUDA spec point to LH-I002
python3 - <<'PY'
import re
text = open("docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md").read()
parts = re.split(r"(?m)^## ", text)
for n in ("1.", "6."):
    sec = next(p for p in parts if p.startswith(n))
    assert "LH-I002" in sec, f"AC-10 section {n}"
PY

# AC-11 (G4): readable logs are clean (a private or tailnet IPv4 address, not 127.0.0.1 and not a
# dotted version number like 0.1.74.1; a home path; an e-mail), and deleted logs stay deleted
PRIVATE_IP='(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01])|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))\.[0-9]{1,3}\.[0-9]{1,3}([^0-9.]|$)'
deleted=$(grep -A6 "log deleted" "$LOG" | grep -oE "actions/runs/[0-9]+" | grep -oE "[0-9]+$" | sort -u)
for run in $deleted; do
  for job in $(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[].id'); do
    if gh api "$R/actions/jobs/$job/logs" > /dev/null 2> "$T/err"; then echo "AC-11: job $job's log is back"; exit 1; fi
    grep -q "HTTP 404" "$T/err" || { echo "AC-11: job $job's log did not answer 404"; cat "$T/err"; exit 1; }
  done
done
for run in $runs; do
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  if gh api "$R/actions/jobs/$job/logs" > "$T/scan.log" 2>/dev/null; then
    ! grep -nE "$PRIVATE_IP|/Users/|/home/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}" "$T/scan.log"
  else  # no log: deleted on purpose (above) or a run cancelled before it wrote one
    echo "$deleted" | grep -qx "$run" || test "$(gh api "$R/actions/runs/$run" --jq .conclusion)" = cancelled
  fi
done
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| G1 | `cuda (Colab T4)` with `job=probe`, 2 sessions | Colab via Mac runner | AC-2 |
| G2 | `cuda (Colab T4)` with `job=ref-strata` and `job=ref-llamacpp`, 3 reps each | Colab via Mac runner | AC-4 and AC-5; per engine and candidate the decode spread (max − min) / median is at most 5%, or a fourth repetition ran and the spread is in `LOG.md`. If the spread stays above 5% after the fourth, the median of the 4 stands as the bar, the results doc marks that cell with its spread, and the PR's Result tells the owner; S01 runs no fifth repetition, since the speed SPECs compare A and B inside one session |
| G3 | the Verifier's `byte_budget.py` part | cloud | AC-6 |
| G4 | `engine-linux`, `secret-scan`, and the Verifier's AC-11 part | cloud | green, and AC-11 |

## Decision (A/B)

No A/B here. R1 and R2 become the bar for the speed SPECs of LH-I002 (S07, S08) and the T4
ceiling their end point (AC-7); the iteration rule for those SPECs is the INTENT's. The
architecture option (A, B or C in ADR 007) is the owner's choice at the review of this PR
(question 3); until then the ADR stays `proposed` (AC-8).

## Dependencies and order

Front matter: depends_on: none; needs_mac: true; priority: 2.

- **PR #10** (the `cuda (Colab T4)` workflow and `run.sh`): merged 2026-12-22, before this SPEC started.
- **LH-I002-S09** (LocalMaxxer, the third reference R3; approved, PR #58 merged): this SPEC blocks it. S09's front matter depends on S01, both touch `colab_job.py`, `run.sh`, `cuda-colab.yml`, `test_colab_jobs.py`, the baseline doc and `LOG.md`, and S09's quality check compares against R2's greedy text, which `ref_llamacpp.py` records from run 3 on. So S09's branch starts from `main` only after this PR merges, and the two never edit those files at once. R3 is S09's scope, not this SPEC's: S01 measures R1 and R2 only.
- **M2b (LH-I001)**: shares the Mac runner's single job slot, and its jobs go first (priority 1); the only open M2b PR, #64, edits a SPEC document in another INTENT and shares no file. Every dispatch here checks the runner queue first.
- **S02 to S08** of LH-I002 start after this SPEC: S02 from the fit table and the recommendation, S05 and S07 from R1 and R2.
- Order inside S01: the DRAFT's tasks 1 to 11, one Colab job at a time.

## Size and risk

- Risk class: **medium** (builds and runs third-party engines, inside the Colab runtime only).
- Slices of at most about 300 diff lines each (DRAFT), tests included.

Each touch file names the AC that proves it.

Touch files:

- `.github/workflows/cuda-colab.yml` (AC-1)
- `.github/workflows/bench-scripts.yml` (AC-1: CI runs both test files)
- `scripts/colab/run.sh` (AC-1, AC-11: the result line, the annotation and the scrub)
- `scripts/colab/README.md` (AC-1)
- `scripts/colab/common.py` (`result_line` AC-1 and BC-1; `missing_fields` AC-2; `run`, `Heartbeat`, `rust_env` and `install_rust` AC-4 and AC-5, proven by the real runs that use them)
- `scripts/colab/colab_job.py` (AC-1)
- `scripts/colab/probe.py` (AC-2)
- `scripts/colab/ref_strata.py` (AC-4)
- `scripts/colab/ref_llamacpp.py` (AC-5)
- `scripts/colab/test_colab_jobs.py` (AC-1 to AC-5)
- `scripts/colab/prompts/` (AC-3)
- `scripts/byte_budget.py` (AC-6)
- `scripts/test_byte_budget.py` (AC-6)
- `scripts/testdata/qwen4-35b-a3b.config.json` (AC-6)
- `docs/benchmarks/2026-12-23-colab-t4-baseline.md` (AC-7)
- `docs/ADRs/007-cuda-engine-boundary.md` (AC-8)
- `docs/README.md` (AC-8)
- `docs/specs/2026-12-22-cuda-backend-colab-validation-spec.md` (AC-10)
- `intents/2026-12-22-qwen4-colab-t4/LOG.md` (AC-9, AC-11)

## Risks and rollback

| Risk | Limit |
|---|---|
| The free tier gives no T4 at that moment | the job fails fast on `nvidia-smi`; at most 2 retries a day, an hour apart, each counting against the 4 sessions; after 2 days with no T4 the SPEC goes `blocked` and the owner hears it with the runs' links |
| Usage limits | at most 4 Colab sessions a day; a quota error stops for the day (INTENT question 7) |
| A candidate does not fit (RAM or disk) | that is a result: recorded, the other candidate kept |
| A long silent step trips the Colab CLI's silence limit | the job prints a heartbeat every 15 s and `run.sh` passes `--timeout 600` |
| A reference job runs too long | per-job timeouts: `probe` 60 min, `ref-strata` 210 min, `ref-llamacpp` 240 min |
| Strata is a one-person project with packs of its own format | pinned release `v0.2.40`; llama.cpp stays R2, so the bar never rests on one engine; when Strata cannot run on the free box, the failure record goes to the owner |
| A Colab log holds a private IP, a home path or an e-mail (AC-11 fails) | revoke any secret first; delete that run's logs (`gh api -X DELETE repos/EduardoShibukawa/llm-homelab/actions/runs/<id>/logs`), record it in `LOG.md` with "log deleted", and AC-11 then checks that the logs answer 404; fix the scrub in `run.sh`; rerun what the deleted run proved. A copy someone already downloaded cannot be recalled, so the response to a credential is revocation, not deletion; the runner's own result files hold only the runtime's JSON, which the same scan covers through the log line |

Rollback: the workflow change is one input with `tests` as default; the scripts are new files; revert the PR.

## Questions for the owner

The INTENT's questions 2 (quality bar) and 3 (speed bar) are answered in the INTENT's table and bind S05 and S07, not this SPEC; the INTENT's other questions that bind this SPEC are rows 1, 4, 5 and 6 below.

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| 1 | INTENT question 6: this INTENT replaces the CUDA spec's "does not fit the free T4" and the ≥ 24 GB plan for C5/C6. OK? | (a) yes; (b) no | (a) | (a), yes (owner, 2026-12-22), with "Ok para tudo" for every open question of this INTENT | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" | Scope 9, AC-10 |
| 2 | OK to build Strata and llama.cpp and download Strata's Compact pack (11.5 GB) and the public Unsloth GGUFs (about 27–29 GB each) inside Colab for the references? | (a) yes; (b) no | (a) | (a), yes (owner, 2026-12-22) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" | Scope 4 and 5 |
| 3 | ADR 007: when do you pick A, B or C? | (a) at the review of this PR, with the ADR `proposed` until then; (b) now, before the measurements | (a): the measurements decide how much offload matters; my starting view is C | (a), at the PR review (owner, 2026-12-22, approving S01 as written) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQWPMjGLgtxmPqheANUXydb, "Sim, vale para as duas" | Scope 7, Decision (A/B), AC-8 |
| 4 | INTENT question 1: where do the weights come from in each Colab session? | (a) the official checkpoint converted with `hf2pack` in the session; (b) a pack kept in a Hugging Face repo; (c) Google Drive | (a) | (a), as on the Mac (owner, 2026-12-22) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E, "Igual fizemos no mac ueh" | Scope 3, AC-2 |
| 5 | INTENT question 5: priority 2, in parallel with M2b? | (a) yes; (b) after M2b | (a) | (a), parallel (owner, 2026-12-22) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEADMGVUTKrNhXJvfHZj5y5E, "Paralelo ok." | Dependencies and order |
| 6 | INTENT questions 4 and 7: text only, batch 1, up to 32K; one session per iteration, at most 4 a day, stop on a quota error? | (a) yes; (b) other limits | (a) | (a), yes (owner, 2026-12-22) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQ92mcGpnDp6PbEkCxHS3ZP, "Ok para tudo" | Risks and rollback |
