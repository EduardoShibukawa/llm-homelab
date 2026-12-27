---
kind: spec
id: LH-I002-S09
intent: LH-I002
milestone: M1
title: "Measure LocalMaxxer on the free T4 as a third reference (R3)"
state: approved        # draft | questions | judging | aligned | approved | running | blocked | done | dropped
exec: antigravity
priority: 2
depends_on: [LH-I002-S01]
needs_mac: true        # the Colab job is dispatched by the Mac runner; the Mac GPU is not used
draft: S09-localmaxxer-reference.draft.md
source: null
approval:
  by: owner
  at: 2026-12-25T00:56:03Z
  spec_hash: 6e7245a178ad72494aa5c10aabdc3190b960a4fcced446c3c34a164c502284b8
  evidence: chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEEwyq3sA8FvhHgJCRja7dSK
  quote: "Sim"   # reply to "Aprova as três? ... A S09 inclui um job novo no Colab." (cmsg_01UxSukBWj4nVfUtqr2oC2zEBzLJgYiYCJLAe4H6i1p5Xp), which listed "S09 LocalMaxxer: 17/20, sem limite definido se o código de terceiro se comportar mal no Colab" (cmsg_01UxSukBWj4nVfUtqr2oC2zEAHqEPnVaJVL2DcPWHAX4R8)
  rule: null
judge:
  verdict: ready_with_caveats
  family: openai
  model: local Codex CLI (Mac session; model not reported)
  rubric: "RUBRIC v3 §C"
  spec_hash: 6e7245a178ad72494aa5c10aabdc3190b960a4fcced446c3c34a164c502284b8
  at: 2026-12-25T00:50:00Z
  findings: https://github.com/EduardoShibukawa/llm-homelab/pull/58
owner_only: true   # adds a job to a workflow; dispatched through the owner's Mac runner
pr: 58
updated: 2026-12-26
---

# LH-I002-S09 — Measure LocalMaxxer on the free T4 as a third reference (R3)

## Why

The owner sent [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) as one more
reference and asked for a SPEC to measure it on the free T4, after Strata (chat, 2026-12-24).
It is a Rust + Vulkan engine for Qwen4-35B-A3B whose README reports 70 tok/s decode and
240 tok/s prefill on an RTX 3050 8 GB (224 GB/s), self-reported, without prompt length,
context or settings ([research doc §3.5](../../docs/benchmarks/2026-12-22-qwen4-t4-references-and-research.md)).
The free T4 measured 238 GB/s ([baseline](../../docs/benchmarks/2026-12-23-colab-t4-baseline.md)).
If the README's number holds there, LocalMaxxer decodes well above R2 (llama.cpp, 38.9 and
42.8 tok/s with MTP) and the bar of the INTENT's "bar measured, not copied" moves up. This
SPEC measures it on the same box, with the same prompts, as R1 and R2. It changes no engine code.

## Scope

In (each item names the AC that proves it):

1. **Colab job `ref-localmaxxer`** (AC-1). A new value of the `job` input of `cuda (Colab T4)`
   with a 240-minute job timeout, accepted by `run.sh`, run by `scripts/colab/ref_localmaxxer.py`
   through `colab_job.py`. Every exit path prints one `LLMH_COLAB_RESULT {json}` line whose
   `status` is `ok` or `failed`; a failed result names its `stage` (`vulkan`, `headless`,
   `build`, `disk`, `download`, `timeout`, `oom`, `exception`) with `error`, `log_tail` and,
   where the project states one, `requirement`.
2. **Third-party code runs only in the Colab runtime** (AC-2). LocalMaxxer is cloned at a
   pinned full commit SHA (`PIN` in `ref_localmaxxer.py`, recorded as `pin` in the result) and
   built inside the runtime, which is discarded at the end of the job. `ref_localmaxxer.main`
   refuses to run outside the runtime (no `/content/llmh_job.json`). Its commands write only
   under `/content` and `/tmp`, pass no environment variable named like a token, key, secret or
   password, and bind any server to 127.0.0.1. `ref_localmaxxer.py --plan <mode>` prints, as
   JSON and without running anything, every command the mode would run (`argv`, `cwd`, the
   paths it writes, the names of the environment variables it passes, the address any server
   binds), so a command can check the rule; it runs nothing, so it also works outside the runtime. The PR adds no secret reference to `run.sh` or
   the workflow; the Mac runner only drives the Colab CLI, as for R1 and R2.
3. **Vulkan in the runtime** (AC-3, AC-5). Both modes run `vulkaninfo --summary` and record
   `vulkan` (the device name, or null). The inspect mode installs nothing. The measure mode,
   with no device, installs the Vulkan loader and the NVIDIA ICD in the runtime (question 5)
   and checks again; with still no device it fails at stage `vulkan`.
4. **Headless engine, found by an inspect run** (AC-5). `mode = inspect` clones at the pin
   without building and returns `build_cmds`, `entry_points` (the engine's CLI, bench command or
   loopback API, read from its README and sources), `headless` (true, or false with the
   reason) and `ppl_tool` (the engine's perplexity command, or null). The measure run uses only those commands. No headless path fails at stage `headless`.
5. **Measurement, as R1 and R2** (AC-3). The Compact 2-bit build (23.4 GB; question 2); the
   fixed prompts of `scripts/colab/prompts/` cut to exactly 512 and 4096 tokens with the official
   tokenizer (`prompt_tokens` in the result); prefill at 512 and 4096; 256 greedy decode tokens on
   the code-edit and prose prompts, with and without its DFlash2 drafter ("Turbo"), or the
   drafter side null with `drafter_reason` when the engine has no switch; 4 repetitions after one
   discarded warm-up; VRAM and host RAM peaks. Quality (question 3): when `ppl_tool` is not null,
   perplexity on R2's WikiText-2 slice (`quality.kind = ppl`); when it is null, greedy token
   agreement with R2 (`quality.kind = agreement`): the share of the 256 tokens, compared position
   by position with the official tokenizer, that equal R2's greedy output on the same prompts.
   The result carries `ppl_tool` so the two can be checked against each other.
6. **Results** (AC-4, AC-6). The baseline doc gains an `### R3: LocalMaxxer` table next to R1
   and R2 (11 columns: run, build, prefill 512 and 4096, decode code edit and prose with and
   without the drafter, quality, VRAM, RAM), and `LOG.md` one entry per `ref-localmaxxer` run;
   the measure run's entry states each decode spread above 5%.
7. **Privacy of the logs** (AC-7). Every `ref-localmaxxer` job log is read for IP addresses,
   home paths and e-mail addresses, on top of `secret-scan`.

Out: any engine change; the Mac (LocalMaxxer has no Apple Silicon build); LocalMaxxer's
image, video, voice and agent features; the Standard 4-bit build (question 2).

## Done when

- [ ] **AC-1** The workflow offers `ref-localmaxxer` with a 240-minute timeout, `run.sh` accepts it, and `colab_job.py` maps it; the result line comes out on each exit path of Scope 1 (tests `test_localmaxxer_job_map`, `test_localmaxxer_result_line_on_every_exit_path`).
- [ ] **AC-2** The rule on third-party code holds: the pin is a full SHA that the clone checks out, `main` refuses outside the runtime, and the `--plan` output of both modes shows every write under `/content` or `/tmp`, no secret-like variable name and every server on 127.0.0.1 (tests `test_localmaxxer_pin_is_a_full_sha`, `test_localmaxxer_refuses_outside_the_runtime`, `test_localmaxxer_commands_stay_in_the_runtime`), and the PR's diff of `run.sh` and the workflow adds no secret reference.
- [ ] **AC-3** The measure run's result has `status: ok`, 4 repetitions in every prefill and decode cell (a drafter side may be null with `drafter_reason`), `prompt_tokens` 512 and 4096, `quality.kind` `ppl` when `ppl_tool` is set and `agreement` when it is null, with a number, VRAM and RAM peaks and `vulkan` (tests `test_localmaxxer_vulkan_install_then_fail`, `test_localmaxxer_prompts_cut_to_exact_tokens`, `test_localmaxxer_measure_dry_run_records_four_reps`, `test_localmaxxer_agreement_with_r2`; checked on the real log). A `failed` result does not pass.
- [ ] **AC-4** The baseline doc's `### R3: LocalMaxxer` table has exactly the header `| Run | Build | pp512 | pp4096 | Decode code edit | Decode prose | Decode code edit + drafter | Decode prose + drafter | Quality | VRAM | RAM |` and at least one row with all 11 cells filled (`—` with a note for a null drafter side), and `LOG.md` has at least as many `LH-I002-S09` entries as there are `ref-localmaxxer` runs.
- [ ] **AC-5** The inspect run's result has `status: ok`, `mode: inspect`, nothing built, and `build_cmds`, `entry_points`, `headless`, `ppl_tool` and `vulkan` (test `test_localmaxxer_inspect_does_not_build`; checked on the real log). A `failed` result does not pass.
- [ ] **AC-6** G2: each decode cell of the measure result (code edit and prose, with and without the drafter) has a spread (max − min) / median of at most 5%, or the measure run's `LOG.md` entry has a line `spread <prompt>.<side>: <value>%` for each cell above 5%.
- [ ] **AC-7** G3: no `ref-localmaxxer` job log holds an IP address other than 127.0.0.1, a home path or an e-mail address.
- [ ] **BC-1** The real runs: a `cuda (Colab T4) ref-localmaxxer` run for inspect and one for measure, each with a `LLMH_COLAB_RESULT` line whose `gpu` names a Tesla T4 and whose `pin` equals `PIN` in `ref_localmaxxer.py`.

## Verifier

```sh
set -euo pipefail
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; export TMPDIR="$T"
R=repos/EduardoShibukawa/llm-homelab
# AC-1 to AC-3, AC-5 (G1): each named test ran and passed; the run ends in a bare OK, so a
# failing, erroring or skipped test anywhere in the file fails, and a missing name fails
python3 -m unittest -v scripts/colab/test_colab_jobs.py > "$T/ut.log" 2>&1
test "$(tail -n 1 "$T/ut.log")" = "OK"
! grep -qi "skip" "$T/ut.log"
for t in test_localmaxxer_job_map test_localmaxxer_result_line_on_every_exit_path \
         test_localmaxxer_pin_is_a_full_sha test_localmaxxer_refuses_outside_the_runtime \
         test_localmaxxer_commands_stay_in_the_runtime test_localmaxxer_vulkan_install_then_fail \
         test_localmaxxer_prompts_cut_to_exact_tokens test_localmaxxer_measure_dry_run_records_four_reps \
         test_localmaxxer_agreement_with_r2 test_localmaxxer_inspect_does_not_build; do
  grep -qE "^$t \(.*\) \.\.\. ok$" "$T/ut.log" || { echo "missing or failing: $t"; exit 1; }
done
# AC-1: workflow choice and timeout, run.sh case
grep -qE "^\s+- ref-localmaxxer$" .github/workflows/cuda-colab.yml
python3 - <<'PY'
import json, re
wf = open(".github/workflows/cuda-colab.yml").read()
m = re.search(r"timeout-minutes: \$\{\{ fromJSON\('(\{.*?\})'\)", wf)
assert m and json.loads(m.group(1))["ref-localmaxxer"] == 240, "AC-1 timeout"
PY
grep -qE "ref-llamacpp\|ref-localmaxxer\)" scripts/colab/run.sh
# AC-2: the plan of both modes keeps to the runtime rule
for m in inspect measure; do python3 scripts/colab/ref_localmaxxer.py --plan "$m" > "$T/plan-$m.json"; done
python3 - "$T/plan-inspect.json" "$T/plan-measure.json" <<'PY'
import json, re, sys
secret = re.compile(r"TOKEN|SECRET|KEY|PASSW|CREDENTIAL|AUTH", re.I)
for path in sys.argv[1:]:
    cmds = json.load(open(path))["commands"]
    assert cmds, path
    for c in cmds:
        assert all(w.startswith(("/content/", "/tmp/")) for w in c["writes"]), ("write", c["argv"])
        assert not any(secret.search(k) for k in c["env"]), ("env", c["argv"])
        assert c.get("bind") in (None, "127.0.0.1"), ("bind", c["argv"])
PY
# AC-2: no secret reference added on the runner side
! git diff origin/main -- scripts/colab/run.sh .github/workflows/cuda-colab.yml | grep -E "^\+.*(secrets\.|TOKEN|PASSWORD|API_KEY)"
# AC-3, AC-5, AC-6, BC-1: the real runs (INSPECT and MEASURE are the run ids in LOG.md)
pin=$(sed -nE 's/^PIN = "([0-9a-f]{40})"$/\1/p' scripts/colab/ref_localmaxxer.py); test -n "$pin"
for run in "$INSPECT" "$MEASURE"; do
  gh api "$R/actions/runs/$run" --jq .display_title | grep -q "ref-localmaxxer"
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  gh api "$R/actions/jobs/$job/logs" | grep -m1 "LLMH_COLAB_RESULT {" | sed 's/.*LLMH_COLAB_RESULT //' > "$T/$run.json"
done
PIN="$pin" MEASURE="$MEASURE" python3 - "$T/$INSPECT.json" "$T/$MEASURE.json" <<'PY'
import json, os, statistics, sys
ins, mea = (json.load(open(p)) for p in sys.argv[1:3])
for r in (ins, mea):
    assert "T4" in r["gpu"] and r["pin"] == os.environ["PIN"], "BC-1"
# AC-5
assert ins["status"] == "ok" and ins["mode"] == "inspect" and not ins.get("built"), "AC-5 status"
assert isinstance(ins["build_cmds"], list) and isinstance(ins["entry_points"], list), "AC-5 lists"
assert all(k in ins for k in ("headless", "ppl_tool", "vulkan")), "AC-5 fields"
# AC-3
assert mea["status"] == "ok" and mea["mode"] == "measure", "AC-3 status"
cells = {"prefill.512": mea["prefill"]["512"], "prefill.4096": mea["prefill"]["4096"]}
for p in ("code_edit", "prose"):
    d = mea["decode"][p]
    cells[f"{p}.plain"] = d["plain"]
    if d["drafter"] is None:
        assert d["drafter_reason"], "drafter_reason"
    else:
        cells[f"{p}.drafter"] = d["drafter"]
assert all(len(v) == 4 for v in cells.values()), "4 reps"
assert mea["prompt_tokens"] == [512, 4096], "prompt tokens"
want = "ppl" if mea["ppl_tool"] else "agreement"
assert mea["quality"]["kind"] == want and isinstance(mea["quality"]["value"], (int, float)), "quality (question 3)"
assert mea["peaks"]["vram_mib"] and mea["peaks"]["ram_mib"] and "vulkan" in mea, "AC-3 fields"
# AC-6 (G2)
log = open("intents/2026-12-22-qwen4-colab-t4/LOG.md").read().split("\n## ")
entry = next(e for e in log if f"actions/runs/{os.environ['MEASURE']}" in e)
for name, v in cells.items():
    if name.startswith("prefill."):
        continue
    if (max(v) - min(v)) / statistics.median(v) > 0.05:
        assert f"spread {name}: " in entry, f"AC-6 spread {name}"
PY
# AC-7 (G3): no IP other than 127.0.0.1, home path or e-mail in any ref-localmaxxer job log
for run in $(gh api "$R/actions/workflows/cuda-colab.yml/runs?per_page=100" --jq '.workflow_runs[]|select(.display_title|test("ref-localmaxxer"))|.id'); do
  job=$(gh api "$R/actions/runs/$run/jobs" --jq '.jobs[0].id')
  ! gh api "$R/actions/jobs/$job/logs" | grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/Users/|/home/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}' | grep -v '127\.0\.0\.1'
done
# AC-4: the R3 table with its 11 named columns, and one LOG entry per run
python3 - <<'PY'
doc = open("docs/benchmarks/2026-12-23-colab-t4-baseline.md").read()
sec = doc.split("### R3: LocalMaxxer", 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
head = "| Run | Build | pp512 | pp4096 | Decode code edit | Decode prose | Decode code edit + drafter | Decode prose + drafter | Quality | VRAM | RAM |"
assert head in sec.splitlines(), "AC-4 header"
rows = [l.strip().strip("|").split("|") for l in sec.splitlines() if l.startswith("| [")]
assert rows and all(len(r) == 11 and all(c.strip() for c in r) for r in rows), "AC-4 rows"
PY
runs=$(gh api "$R/actions/workflows/cuda-colab.yml/runs?per_page=100" --jq '[.workflow_runs[]|select(.display_title|test("ref-localmaxxer"))]|length')
test "$(grep -c '^## .* — LH-I002-S09 — ' intents/2026-12-22-qwen4-colab-t4/LOG.md)" -ge "$runs"
```

## Gates

| Gate | Command or job | Where | Passes when |
|---|---|---|---|
| G1 | the Verifier's unit-test part in `bench scripts` | cloud | AC-1 to AC-3 and AC-5 tests pass, none skipped or missing |
| G2 | `cuda (Colab T4)` with `job=ref-localmaxxer`, measure mode, 4 reps | Colab via Mac runner | AC-6 |
| G3 | `secret-scan`, and the Verifier's AC-7 part on every `ref-localmaxxer` job log | cloud | `secret-scan` green and AC-7 |

## Decision (A/B)

No A/B. R3 joins R1 and R2 as a bar. If R3 is faster than R2 at equal or better quality, it
becomes the speed bar for S07 and S08 (owner's answer to question 4).

## Dependencies and order

Front matter: depends_on: LH-I002-S01; needs_mac: true; priority: 2.

- **LH-I002-S01, PR #26 (open):** owns the reference jobs, the prompts, the baseline doc and
  `LOG.md`, and touches the same files as this SPEC (`colab_job.py`, `run.sh`,
  `cuda-colab.yml`, `test_colab_jobs.py`, the baseline doc, `LOG.md`). S09's branch starts from
  `main` after #26 merges, so the two never edit those files at once. S01's llama.cpp run 3 also
  records R2's greedy decode text, which the agreement check of Scope 5 compares against.
- **LH-I001-S05, PR #51 (open):** a SPEC document in another INTENT; no shared file.
- **M2b (LH-I001):** shares the Mac runner's single job slot; its jobs go first (priority 1).
  S09 uses the Mac GPU for nothing.
- Order inside S09: slice A, inspect run, slice B, measure run, slice C (results).

## Size and risk

- Risk class: **medium** (runs third-party code, inside the Colab runtime only).
- 3 slices, each at most about 280 diff lines (limit 300, tests included), each with a result
  of its own: slice A's inspect run says whether LocalMaxxer runs headless on the free T4,
  slice B's measure run gives the R3 numbers, slice C puts them in the baseline doc.

Touch files:

- `scripts/colab/ref_localmaxxer.py`
- `scripts/colab/test_colab_jobs.py`
- `scripts/colab/colab_job.py`
- `scripts/colab/run.sh`
- `.github/workflows/cuda-colab.yml`
- `docs/benchmarks/2026-12-23-colab-t4-baseline.md`
- `intents/2026-12-22-qwen4-colab-t4/LOG.md`

## Risks and rollback

| Risk | Limit |
|---|---|
| Third-party code does something unexpected | runs only in the discarded runtime at a pinned SHA, with no secret, token or account; `main` refuses outside the runtime (AC-2) |
| A long step trips `run.sh`'s 600 s silence limit (download of 23.4 GB, build) | `common.run` prints a heartbeat every 15 s while a step runs, so a live step is never silent; the download takes about 3–5 min at the measured 88–155 MB/s |
| A step hangs or runs too long | per-step limits inside the job (build 90 min, download 30 min, each bench command 20 min) fail at stage `timeout` with the log tail; the whole job stops at 240 min |
| Disk | the job checks for at least 60 GB free before the download (252.9 GB measured) and fails at stage `disk` otherwise |
| No Vulkan device, no headless engine, out of memory | fails at its stage with the log tail and the project's stated requirement; no other route |
| Colab quota | 2 sessions of the 4 a day (inspect, measure); a quota error stops for the day (INTENT question 7) |
| The README's numbers do not reproduce | that is a result; the bar is what we measure |
| The inspect or measure run ends `failed` (no Vulkan device, no headless engine, out of memory, disk) | no AC passes on it; the failure record (stage, error, log tail, the project's stated requirement) goes to `LOG.md`, the SPEC goes to `blocked`, and the owner decides: another pin, another build, or drop R3 |
| G3 finds a secret, IP, host, e-mail or home path in a log | revoke any secret first, delete that run's logs (`gh api -X DELETE repos/EduardoShibukawa/llm-homelab/actions/runs/<id>/logs`), fix the job, rerun; the SPEC stays `running` until a clean run |

Rollback: revert the PR; the workflow keeps `tests` as the default job and the other jobs are untouched.

## Questions for the owner

| # | Question | Options | Recommendation | Answer | Evidence | Incorporated in |
|---|---|---|---|---|---|---|
| 1 | Is running LocalMaxxer's code (a third-party project, 14 commits) inside the free Colab runtime OK, under the rule in Scope 2 (runtime only, pinned, no secrets, nothing on the Mac or CI)? | (a) yes, as written; (b) only a release binary with its hash, never a build from source; (c) no | (a): the runtime is discarded and holds nothing of yours; a source build lets us pin a commit we can read | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 2 |
| 2 | Which LocalMaxxer build to measure? | (a) Compact 2-bit (23.4 GB) only; (b) Compact and Standard 4-bit (32.9 GB) | (a): it is the one sized for small GPUs, like R2's UD-IQ2_M; one session | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 5 |
| 3 | Quality when LocalMaxxer has no perplexity tool: greedy token agreement with R2 on the fixed prompts, or no quality number? | (a) token agreement with R2; (b) record "no quality number" | (a): a speed bar without a quality check could be a lossier model | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 5 |
| 4 | If R3 is faster than R2 at equal or better quality, does it become the speed bar for S07 and S08? | (a) yes, the fastest at equal or better quality; (b) keep R1/R2 as the bar, R3 for information | (a): "beat the references" means the best one we can reproduce | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Decision (A/B) |
| 5 | May the job install the Vulkan loader and NVIDIA ICD inside the runtime when the free T4 lacks them? | (a) yes, runtime only; (b) no, record the failure | (a): it is part of running the engine, and the runtime is discarded | (a), the recommendation (owner, 2026-12-24) | chat:cmsg_01UxSukBWj4nVfUtqr2oC2zEQipu9Ru5dUrnYEk5at3XSr, "Sim" | Scope 3 |
