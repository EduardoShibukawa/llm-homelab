# LH-I002 iteration log

One entry per measured step, newest last. Numbers link to the run that produced them;
benchmark JSON stays out of git.

```markdown
## <date> — <SPEC> — <short name>
- Intent: the hypothesis, and the paper, engine or profile it comes from.
- Change: what differs between A and B (flag `LLMH_*`, commit).
- Run: workflow run link; session fingerprint (GPU, driver).
- Result: A and B medians of 3, delta, quality gate.
- Why: what the counters or the profile say about the result.
- Decision: promote | keep behind the flag | discard; what comes next.
```

## 2026-12-22 — LH-I002-S01 — probe, session 1 of 2
- Intent: measure the free T4 box before any fit or speed choice (SPEC scope items 2 and 3).
- Change: none (measurement only), `scripts/colab/probe.py` at `ac04809`.
- Run: [cuda (Colab T4) probe (lh-i002-s01-probe1)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51125323933), started 17:38Z; Tesla T4, cc 7.5, driver 580.82.07, CUDA 13.0.
- Result: VRAM 15,360 MiB (14,913 free); host RAM 12,975 MiB (11,904 available); 2 vCPUs (Xeon 2.00 GHz); 252.9 GB free disk. Device copy 237.7 GB/s; H2D 12.3 GB/s pinned, 6.3 pageable; D2H 13.1 pinned, 4.2 pageable; FP16 GEMM 4096³ 47.9 TFLOPS. Disk (O_DIRECT, 2 GB file): 4,019 MB/s sequential, 55,823 IOPS at 4 KiB QD1. Official checkpoint `Qwen/Qwen4-35B-A3B`: 33 safetensors shards, 113.6 GB (BF16). One 1.78 GB shard downloaded at 88.0 MB/s; `hf2pack` build 173 s, conversion 8.9 s (199.5 MB/s) to 0.80 GB.
- Why: the 113.6 GB BF16 download dominates the weight time: about 22 min of download plus 10 min of conversion per session at these rates, if shards are converted one at a time (disk is not the limit). Host RAM leaves ~11.6 GB for pinned expert copies (F2).
- Decision: all fields non-null (G1 half met). Probe 2 at another time of day; the per-session weight time and the F1/F2/F3 table go to the results doc (task 8).

## 2026-12-23 — LH-I002-S01 — probe, session 2 of 2
- Intent: second session at another time of day (G1); fetch the official `config.json` for the fit report.
- Change: none (measurement only), `probe.py` at `0b3f818`.
- Run: [cuda (Colab T4) probe (lh-i002-s01-probe2)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51271283821), started 06:59Z; Tesla T4, cc 7.5, driver 580.82.07, CUDA 13.0.
- Result: same box as session 1 (VRAM 15,360 MiB, 14,913 free; RAM 12,975 MiB, 11,906 available; 2 vCPUs; 252.9 GB disk). Device copy 238.8 GB/s; H2D 12.3 pinned, 6.6 pageable; D2H 13.1 pinned, 4.0 pageable; FP16 GEMM 46.9 TFLOPS; disk 4,608 MB/s sequential, 56,907 IOPS. Shard download 154.9 MB/s (session 1: 88.0); `hf2pack` 221.5 MB/s (199.5).
- Why: the GPU, PCIe and disk numbers repeat within 2% between sessions; download speed moves 1.8x, so the per-session weight time has a range, not a point.
- Decision: G1 met (all fields non-null in both sessions). Fit report (task 7) runs on the official config from this session.

## 2026-12-23 — LH-I002-S01 — R2 llama.cpp, run 1
- Intent: measure llama.cpp, the engine to beat on the free T4, with the two GGUF candidates of the SPEC.
- Change: none (reference), `ref_llamacpp.py` at `38feac9`; llama.cpp `v1.2.0` built for `sm_75` in the session (build 4,675 s on 2 vCPUs).
- Run: [cuda (Colab T4) ref-llamacpp (lh-i002-s01-llamacpp1)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51273076537), 1 h 51 min in one session.
- Result (median of 3; MTP = 256 greedy tokens, draft 2):

  | Candidate | `--n-cpu-moe` | pp512 | pp4096 | tg128 | MTP code-edit | MTP prose | PPL (16×512) | VRAM peak | RAM peak |
  |---|---|---|---|---|---|---|---|---|---|
  | UD-IQ2_M | 8 | 108.0 | 130.5 | 13.7 | 13.9 | 15.0 | 7.515 ± 0.300 | 12,721 MiB | 2,713 MiB |
  | UD-IQ3_XXS | 13 | 76.0 | 122.0 | 8.0 | 9.0 | 8.2 | 7.522 ± 0.304 | 12,873 MiB | 2,693 MiB |

  MTP acceptance: 67% (code edit) and 75% (prose) for IQ2_M; WikiText-2 zip sha256 `ef7edb56…5a11`.
- Why: decode is CPU-bound by the MoE layers left on the host (2 vCPUs), so fewer CPU layers wins: IQ2_M keeps 32 of 40 layers on the GPU and is 1.7x faster than IQ3_XXS at the same perplexity. Three issues make this run not yet the bar: 2.3–2.5 GB of VRAM stayed unused (the fit budget was 12.5 GB); the first repetition is slower while the CPU experts enter the page cache (spread 12–14% on tg128 and MTP code edit, above G2's 5%); the 512-token decode prompts were not cut to 512 tokens (1,038 and 1,370 tokens).
- Decision: R2 candidate is UD-IQ2_M. Run 2 pins `v1.2.0`, fills the VRAM (budget from the free VRAM, out-of-memory steps of 2 layers), adds one discarded warm-up request per prompt, cuts the decode prompts to 512 tokens with the server's tokenizer, and also tries the GPU expert cache (`--cpu-moe --moe-cache-mib`) the published T4 run used.

## 2026-12-23 — LH-I002-S01 — R1 Strata, discover
- Intent: learn how to start Strata without guessing flags; its docs show only a server and an interactive launcher.
- Change: none (reference), `ref_strata.py` at `822d446` in discover mode (no weights downloaded).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata-discover)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51321831556); Strata `v0.2.40` built for `sm_75` in 2,279 s.
- Result: the build works on the free T4. The engine's help shows a one-shot command, `strata generate --pack DIR --tokens-file PATH --ple-gguf PATH --max-new N --greedy`, with direct (unbuffered) reads of the PLE table by default and `--kv fp16|int8|q4_0`.
- Why: a one-shot command means no server inside the runtime, and timing whole runs with differences cancels the model load.
- Decision: the measure run uses `generate`, cuts the fixed prompts to exact token counts with the official tokenizer, and smoke-tests how `--pack` takes the `.strata` file and whether `--mtp` starts before timing.

## 2026-12-23 — LH-I002-S01 — R1 Strata, measure attempt 1
- Intent: measure the Compact pack through `strata generate`.
- Change: none (reference), `ref_strata.py` at `2a470d9`.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata1)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51329724696); build 2,244 s, then a stop on HTTP 404.
- Result: no numbers. The 404 was the tokenizer: `tokenizer.json` is not at the root of the checkpoint repo. The full `generate --help` is now known: `--pack DIR` takes a pack directory and `--mtp DIR` a draft directory; the Hugging Face repo ships single `.strata` files.
- Why: the job fetched the tokenizer after the weights and assumed a root `tokenizer.json`; and nothing yet says whether a `.strata` file is an archive to extract or a file the engine opens.
- Decision: attempt 2 (next day's Colab budget) loads the tokenizer through transformers before any download, records the `.strata` file's format and the lines of Strata's own tools that handle it, extracts it if it is an archive, passes `--mtp DIR`, and keeps every partial finding in the result if a step fails.

## 2026-12-24 — LH-I002-S01 — R2 llama.cpp, run 2
- Intent: the fair bar: fill the VRAM, drop the cold repetition, cut the decode prompts to 512 tokens, and try the GPU expert cache of the published T4 run.
- Change: `ref_llamacpp.py` at `7157e53` logic (run from `3f591c5`); llama.cpp `v1.2.0`, UD-IQ2_M only.
- Run: [cuda (Colab T4) ref-llamacpp (lh-i002-s01-llamacpp2)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51641247795), 1 h 37 min (build 4,715 s).
- Result: `--n-cpu-moe 2` (VRAM budget 14.64 GB), peak VRAM 14,893 MiB, host RAM 2,733 MiB. pp512 132.0, pp4096 143.5, tg128 28.4 tok/s (median of 3). MTP decode, 512-token prompts: 36.9 (code edit), 37.9 (prose). With the GPU expert cache (`--cpu-moe --moe-cache-mib 13128`): 38.9 (code edit), 42.8 (prose). PPL 7.515 ± 0.300 (same as run 1). MTP acceptance 81% (code edit), 74% (prose).
- Why: 6 fewer MoE layers on the CPU doubled decode (13.7 to 28.4 tok/s): on 2 vCPUs every CPU layer costs. The expert cache matches the published High-RAM number (~42 tok/s) on the free box, because the cache holds the hot experts and the host only serves misses. Spreads stay above 5% on decode (13% tg128, 19–22% MTP code edit): single fast or slow repetitions, not a trend; the free runtime shares its host.
- Decision: R2 = llama.cpp `v1.2.0`, UD-IQ2_M with the GPU expert cache: **38.9 / 42.8 tok/s MTP decode, 28.4 tok/s without MTP, 132 / 144 tok/s prefill, PPL 7.515**. G2 asks for a fourth repetition when the spread passes 5%: run 3 repeats the same setup with 4 repetitions, after the Strata run (one Colab job at a time).

## 2026-12-24 — LH-I002-S01 — R1 Strata, measure attempt 2
- Intent: measure the Compact pack with the tokenizer fix of attempt 1.
- Change: `ref_strata.py` at `3f591c5` (run from `fb90a91`).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata2)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51656147453); build 2,190 s.
- Result: no numbers. The tokenizer loaded through the fallback (`transformers` refuses the checkpoint without running its remote code, which the job does not allow). 105 s into the 11.5 GB pack download, the Colab CLI stopped: "no message from the kernel for 30s", its default silence limit, so the job's result never came back.
- Why: the job prints a heartbeat every 15 s, so the kernel itself went quiet for 30 s while the download saturated the 2 vCPUs and the disk; the CLI's limit, not the job, ended the run.
- Decision: `run.sh` passes `--timeout 600` to `colab exec` for measurement jobs (`LLMH_COLAB_SILENCE_S`), and attempt 3 runs the same job.

## 2026-12-24 — LH-I002-S01 — R1 Strata, measure attempt 3
- Intent: measure the Compact pack with the 600 s silence limit.
- Change: `run.sh` at `9911f44`.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata3)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51662153923); build 2,213 s, downloads 295 s.
- Result: no numbers, but the downloads now finish. The `.strata` file is not an archive (magic `STRATA\0`, a single-file format). Every run stopped on `unknown argument: generate`: the help's `strata generate` line names the program, not a subcommand. Strata's own setup says Qwen4's `.strata` v1.2 packs run on a model-shape engine program (the line was cut before the program's name).
- Why: the job called `strata generate ...` and built only the `strata` target.
- Decision: attempt 4 drops the `generate` word, builds every CMake target whose name mentions qwen4 and tries that engine first, records the setup lines that name Qwen4 with an engine or its arguments, and gets 210 minutes.

## 2026-12-24 — LH-I002-S01 — R1 Strata, measure attempt 4
- Intent: run the pack without the `generate` word, on a Qwen4 engine target if the build has one.
- Change: `ref_strata.py` at `fb934f9`.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata4)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51668460356); stopped after the main build.
- Result: no numbers. The build has no Qwen4 engine target; the job read `qwen4` out of an object-file path in CMake's target list and asked to build it.
- Why: a loose target filter (our bug). The day's four Colab sessions are used.
- Decision: the target filter keeps only real target names; attempt 5 starts with an `inspect` run that clones Strata without building (a couple of minutes) and prints the setup functions that build a Qwen4 engine command, so the measure run uses Strata's own arguments instead of guesses.

## 2026-12-24 — LH-I002 — reference added: LocalMaxxer
- Intent: the owner sent LocalMaxxer as one more reference.
- Change: research doc §3.5 (no code run, README read).
- Result: Rust + Vulkan engine for Qwen4-35B-A3B; self-reported 70 tok/s decode and 240 tok/s prefill on an RTX 3050 8 GB (224 GB/s); hot-expert GPU cache, cold experts on the CPU, DFlash2 drafter.
- Why: if its number holds, it beats R2 on similar bandwidth, so it is a candidate bar; its levers match F2/F3.
- Decision: recorded as a reference; measuring it on the T4 is outside S01's scope and waits for the owner.

## 2026-12-25 — LH-I002-S01 — R1 Strata, inspect 1
- Intent: read from Strata's own code how it starts a Qwen4 `.strata` pack, before spending another build.
- Change: `ref_strata.py` inspect mode (clone `v0.2.40`, no build).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata-inspect)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51698735275), 7 s in the runtime.
- Result: the dumped setup functions are the server's (chat template, KQP switches, memory flags), not the engine's command; they point to `strata_control/qwen4_family.py` (`engine_args`, `ENGINE_FILE_FLAGS`) and to a program named `strata-q4-lite`.
- Why: inspect 1 searched function heads for "qwen4" plus an argument word; the command table lives in another module.
- Decision: inspect 2 dumps the argument blocks of `qwen4_family.py`, the CMake executables and the launch docs.

## 2026-12-25 — LH-I002-S01 — R1 Strata, inspect 2
- Intent: the engine program and flags Strata writes for a Qwen4 `.strata` tier.
- Change: `ref_strata.py` at `8a1aba8` (`engine_arg_code`).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata-inspect2)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51699043126).
- Result: since 0.2.32 (owner of Strata: "one engine") every `.strata` tier on CUDA runs on the main `strata` program, not `strata-q4-lite`, as `strata --pack <pack> --native <gguf> --native-dense-gguf <gguf> --ple-gguf <ple> --expert-profile <profile> --ple-io direct --expert-cache auto --kv-grow --prefill 4096 [--mtp <rt> --spec K] [--max-context N]` (`main_engine_args`). The pack, the dense GGUF and the expert profile are made from the tier at install (`main_paths`: `<models>/main/compact/{pack, Compact.gguf, profile}`).
- Why: attempts 1–4 passed the raw `.strata` file as `--pack`, which the engine does not read; the conversion step was missing.
- Decision: inspect 3 dumps the conversion code.

## 2026-12-25 — LH-I002-S01 — R1 Strata, inspect 3
- Intent: how setup converts a `.strata` tier for the main engine.
- Change: `ref_strata.py` at `8a1aba8` + `convert_code`.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata-inspect3)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51699296602).
- Result: `install_qwen4_main` prepares the tier with conversion tools named by `qwen4_main_tool(...)` (draft layer: `mtp_rt`); the expert profile comes from a calibrated table in the repo, else the tier's `expert_hot_order`, else a uniform one (`write_main_profile`). Setup fetches the engine from Strata's signed feed. The dump stopped at the 60 KB cap before the tool table and setup's options.
- Why: one more read is cheaper than a 40-minute build with a guessed command.
- Decision: inspect 4 dumps `install_qwen4_main` whole, the tool table and setup's options; the measure run (attempt 5) then reproduces that install. Next Colab day, since the fourth session of 2026-12-25 goes to llama.cpp run 3.

## 2026-12-25 — LH-I002-S01 — R2 llama.cpp, run 3
- Intent: G2's fourth repetition (runs 1 and 2 had decode spreads above 5%), and R2's greedy output text for LH-I002-S09.
- Change: `ref_llamacpp.py` with `REPS = 4` and the greedy text kept (`8a1aba8`).
- Run: [cuda (Colab T4) ref-llamacpp (lh-i002-s01-llamacpp3)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51699419869), 1 h 38 min (build 4,735 s, download 236 s).
- Result: UD-IQ2_M, 2 MoE layers on the CPU: pp512 116.9, pp4096 140.7, tg128 28.4 tok/s; MTP decode 40.0 (code edit), 38.1 (prose); with the GPU expert cache 40.8, 42.1. PPL 7.515 ± 0.300. Peak VRAM 14,893 MiB, host RAM 2,706 MiB. Spreads: pp512 4%, pp4096 7%, tg128 15%, MTP 17–31%.
- Why: decode medians are within 3% of run 2; the spread comes from repetitions that alternate between two levels with identical draft acceptance (157 of 195), which points at the shared free host, not at the setup.
- Decision: R2 stands as named in run 2 (UD-IQ2_M with the GPU expert cache, about 41–42 tok/s MTP decode); G2 is met by its recorded-spread branch, with 4 repetitions per cell.

## 2026-12-24 — LH-I002-S01 — R1 Strata, stale re-run (cancelled)
- Intent: none of this task's; a re-run of attempt 2 was started at 20:46Z on code older than attempt 3's fixes.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata2)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51664257184), cancelled at 21:14Z.
- Result: no numbers.
- Why: it would have repeated attempt 2's known failure (the 30 s silence limit) and held the Mac runner's single slot.
- Decision: cancelled; attempt 3 ran the fixed code.

## 2026-12-25 — LH-I002-S01 — probe 1's log deleted
- Intent: the AC-11 log scan found the Mac runner's home path in 7 lines of the runner's own git setup in [probe 1's run](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/51125323933) (2026-12-22, before `main` masked `$HOME`).
- Change: that run's logs deleted through the API on the owner's word ("Apaga", 2026-12-25); the run, its annotation and its numbers in this log and the results doc stay.
- Result: the job log and the run's log archive now answer 404; no other S01 run's log holds a private IP, home path or e-mail.
- Decision: probe 1 runs again on the next Colab day (the four sessions of 2026-12-25 are used), so AC-2 has two probe runs with readable results.

## 2026-12-27 — LH-I002-S01 — probe 3 (re-run of probe 1)
- Intent: replace probe 1's deleted log (`51125323933`) so AC-2 and BC-1 have two distinct Tesla T4 probe runs with readable, clean logs.
- Change: none (measurement only), `probe.py` at `07c5e14` (after merging `main` into `spec/lh-i002-s01`).
- Run: [cuda (Colab T4) probe (lh-i002-s01-probe3)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52050489910), 4 min 12 s (`duration_s: 225.3`).
- Result: `ok: true`, `missing: []`. Tesla T4 (CC 7.5, CUDA 13.0, driver 580.82.07), VRAM 15,360 MiB (14,913 free), host RAM 12,975 MiB (11,919 available), free disk 252.9 GB, 2 vCPUs (Xeon 2.00 GHz). D2D 237.97 GB/s, FP16 GEMM 47.26 TFLOPS, pinned H2D 12.29 / D2H 13.08 GB/s, pageable H2D 6.23 / D2H 5.03 GB/s, disk seq read 3,868.4 MB/s, rand4k QD1 60,041 IOPS. Download 76.8 MB/s; `hf2pack` built in 157.5 s and converted `model-00033-of-00033.safetensors` (1.78 GB -> 0.80 GB) in 11.2 s (158.8 MB/s). AC-11 scan: clean (0 matches across 819 lines).
- Why: satisfies AC-2 and BC-1 with two readable T4 probe runs (`probe2` `51271283821` and `probe3` `52050489910`).
- Decision: proceed to Strata `inspect 4` (`lh-i002-s01-strata-inspect4`).

## 2026-12-27 — LH-I002-S01 — R1 Strata, inspect 4
- Intent: dump the whole `install_qwen4_main`, `MAIN_TOOLS`, and setup flags so the measure run can reproduce Strata's main-route install directly.
- Change: none (`ref_strata.py` at `b0e79a7`, `MODE = "inspect"`).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata-inspect4)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52051023720), 34 s (`duration_s: 7.7`).
- Result: `ok: true`; AC-11 scan clean (0 matches across 921 lines). `install_qwen4_main` (terminal/setup.py:14463) downloads the `.strata` tier + PLE (+ optional MTP), resolves tokenizer via `qwen4_tokenizer_raw(...)`, converts via `qwen4_main_prepare(mp, strata, ple_path, tok, mtp_strata, None, build=model, free_bytes=free_bytes)` (with `MAIN_TOOLS = {**METAL_TOOLS, "mtp_rt": "tools/qwen4_mtp_strata_rt.py"}`), and builds the exact `strata` command args with `qwen4_family.main_engine_args(mp, ple_path, ctx=ctx, kv=kv, vision=False, loop=None, build=model, backend="cuda")`.
- Why: calling Strata's own `qwen4_main_prepare` + `main_engine_args` (or replicating its exact steps) eliminates all guesswork from attempts 1–4.
- Decision: implement `MODE = "measure"` using `qwen4_main_prepare` and `main_engine_args` for Colab Session 3 (Strata measure run).

## 2026-12-27 — LH-I002-S01 — R1 Strata, measure attempt 5
- Intent: measure the Compact tier on the main `strata` engine, converted the way Strata's own install does (inspect 4).
- Change: `ref_strata.py` at `c72c729`, with `MODE = "measure"` and the main-route conversion (`qwen4_strata_to_gguf.py`, `iq_pack.py`, `qwen4_strata_pack_fix.py`, `qwen4_mtp_strata_rt.py`, the expert profile).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata5)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52055514736), 41 min (build 2,202 s, download 248 s).
- Result: no numbers. The job looked for the conversion tools only in `tools/` at the clone's root, did not find them, and fell back to passing the raw `.strata` file as `--pack`. Strata then said what that file is: the canonical Q2_0 pack, whose CPU expert kernel needs AVX-512, which the free T4's CPU does not have; a pack that runs without AVX-512 carries `native_experts.txt` (the converted pack does). The runtime also printed a warning that it could not read an `HF_TOKEN` Colab secret: the Hugging Face library looks for one by itself; the job passes none, and the downloads are public.
- Why: the fallback hid the missing tools; Strata's setup resolves them against its own folder (`terminal/`), not the clone's root.
- Decision: the job now finds each tool under `terminal/tools/`, then `tools/`, then anywhere in the clone; checks them right after the clone, before the 37-minute compile; and stops with the missing tool's name instead of falling back. Attempt 6 runs the converted tier.

## 2026-12-29 — LH-I002-S01 — R1 Strata, measure attempt 6
- Intent: measure the Compact tier converted on the main route, now that the job finds the conversion tools.
- Change: `ref_strata.py` at `6d663a9` (tools found under `terminal/tools/`, checked right after the clone).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata6)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52453845753), 43 min (build 2,280 s, download 238 s).
- Result: no numbers. The tool check passed, the build and the three downloads finished, and the run stopped at the first step of the conversion with `HTTPError: HTTP Error 404: Not Found` and no file name. That step builds the tokenizer folder and asked the checkpoint repo for four files by name at its root; the 404 is most likely one the repo does not keep there.
- Why: the file names were fixed in the code instead of read from the repo's file list, and the error did not say which file failed.
- Decision: the job now reads the checkpoint repo's file list, takes each tokenizer file from where the repo keeps it, skips the two optional ones when absent, names the file in any download error, and checks the list before the compile. Attempt 7 runs on the next free Colab session.

## 2026-12-29 — LH-I002-S01 — R1 Strata, measure attempt 7
- Intent: measure the Compact tier after the tokenizer fix.
- Change: `ref_strata.py` at `d546503` (tokenizer files from the repo's file list, checked before the compile).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata7)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52459716759), 44 min (download 201 s, conversion 308 s).
- Result: no numbers, but the whole conversion now runs: the dense GGUF, the engine pack, the Q4S expert table and the MTP draft runtime. The first `strata` start refused the pack: `native_experts.txt is v6; this engine reads up to v5`.
- Why: Strata's source (read at `v0.2.40`) compiles the Q4S expert route, which reads table v6, only into the `q4_lite` model shape (`engine/cmake/strata_geometry.cmake`), and its setup runs Qwen4 on that shape's engine. The job compiled the default shape, `flash_next`.
- Decision: the build passes `-DSTRATA_GEOMETRY=q4_lite`. Attempt 8 runs the same steps on that engine.

## 2026-12-29 — LH-I002-S01 — R1 Strata, measure attempt 8
- Intent: run the converted tier on the `q4_lite` engine.
- Change: `ref_strata.py` at `f71133b` (`-DSTRATA_GEOMETRY=q4_lite`).
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata8)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52467102329), 48 min (build 2,319 s, download 248 s, conversion 294 s).
- Result: no numbers. The engine now accepts the converted pack (no version error), reads the PCIe link (12.2 GB/s host to device), picks its AVX-2 CPU expert kernels, and then stops before loading: the pack "is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK". The command had `--native` and `--prefill 4096` but no `--spec`.
- Why: Strata's own start always passes `--spec 2` on this route, and `--mtp <rt> --spec K` when the MTP runtime is there (`qwen4_family.main_engine_args`, `MAIN_SPEC_ARGS`); the job left `--spec` to the MTP side only.
- Decision: the base arguments carry `--spec 2`, as Strata's own start does, and an MTP candidate's own `--spec K` replaces it. The "without MTP" numbers are therefore Strata's start without a draft runtime. Attempt 9 uses the fourth and last Colab session of 2026-12-29.

## 2026-12-29 — LH-I002-S01 — R1 Strata, measure attempt 9 (first run to the end)
- Intent: measure the Compact tier on the `q4_lite` engine with `--spec 2`.
- Change: `ref_strata.py` at `0155b36`.
- Run: [cuda (Colab T4) ref-strata (lh-i002-s01-strata9)](https://github.com/EduardoShibukawa/llm-homelab/actions/runs/52474191542), 89 min (build ~39 min, download 248 s, conversion 377 s), `ok: true`.
- Result: Strata runs Qwen4 on the free T4. Engine arguments as Strata's own start builds them, MTP as `--mtp rt --spec 2`. Peaks: VRAM 12,315 MiB, host RAM 11,284 MiB (of 12,975 MiB). Strata's own summary of the last code-edit run: without MTP, prefill 511 tokens at 145.8 tok/s and decode 257 tokens at 33.77 tok/s; with MTP, prefill 128.9 tok/s and decode 45.25 tok/s. Perplexity: none, Strata `v0.2.40` has no perplexity tool. The job's own repetitions are not usable: it timed whole runs and subtracted a short run, and the start-up (page-locking the experts took 2.7 s in one run and 11 s in another) swamped the difference, giving decode reps from 7.5 to 369 tok/s and some empty ones.
- Why: the SPEC asks for Strata's timing output (§4); the wall-clock method was a stand-in from before the engine printed its summary.
- Decision: each repetition now takes prefill and decode from Strata's own summary lines (wall clock only when a line is missing, marked per rep), needs three runs per repetition instead of six, and adds the fourth repetition G2 asks for when a decode cell spreads more than 5%. Attempt 10 runs on the next Colab day (the four sessions of 2026-12-29 are used); its numbers, not these single samples, go to the results doc.

## 2026-12-28 — LH-I002-S01 — R1 Strata, L4 measure
- Intent: take the bar off the free T4 (whose host moved between repetitions) and onto one rented L4, where all three engines run on the same GPU and reuse one build cache.
- Change: new `scripts/colab/gcp_bench.py` and `gcp_run.py` create a `g2-standard-8` (NVIDIA L4, 24 GB) from the machine image `llmh-bench-base` and attach the 120 GB disk `llmh-bench-cache` at `/mnt/llmh-cache`; cache key `v0.2.40|cuda89|q4_lite|p1`, `ARCH = 89` with the same `kernels.cu` 890 -> 900 guard. `ref_strata.py` at `d0a1d0d` (main route: `qwen4_main_prepare` + `main_engine_args`).
- Run: local `uv run scripts/colab/gcp_bench.py run ref-strata` (`strata_l4_result.json`); NVIDIA L4, cc 8.9, 22,563 MiB, Spot. `duration_s` 717.8 (build cached, conversion 190 s, download 0 s).
- Result: `--pack pack --native Compact.gguf --native-dense-gguf Compact.gguf --expert-profile profile --ple-io direct --expert-cache auto --kv-grow --prefill 4096 --kv int8 --spec 2`. Prefill 512 **1,568.7** tok/s (spread 19%), prefill 4096 **518.6**; decode **64.8** (code edit) / **75.6** (prose); MTP `--mtp rt --spec 2`: **86.6** / **95.1** (spread 4%). Peak VRAM **19,600 MiB**, host RAM 11,159 MiB. No perplexity: v0.2.40 has no PPL tool.
- Why: Strata's own requirement is a 6 GB card and no host RAM figure, so it keeps the whole tier on the GPU (19.6 GB of 22.5) and needs no CPU experts. Prefill falls 3x from 512 to 4,096 tokens per request; MTP lifts decode 1.34x on code edit and 1.26x on prose.
- Decision: R1 = Strata `v0.2.40` main route with `--kv int8 --spec 2`. Prefill 512 has a 19% spread, so quote 4,096 for a stable number.

## 2026-12-28 — LH-I002-S01 — R2 llama.cpp, L4 runs 1 to 3
- Intent: the same bar on the L4, with the GGUF shards and WikiText-2 kept on the cache disk between runs.
- Change: `ref_llamacpp.py` reads the shards before `llama-bench` (`warm_shards`, commit `b492a02`) so the cold disk read is not inside the timed prefill; cache key `v1.2.0|cuda89|llamacpp|p1`. UD-IQ2_M, `--cpu-moe --moe-cache-mib 21150`, VRAM budget 22.66 GB.
- Run: local runs (`llamacpp_l4_result.json`, `_rerun`, `_rerun2`). Run 1 1,379 s (build 1,137 s, download 118 s); rerun 2 274 s, rerun 3 247 s, both cache hits.
- Result: run 1 pp512 2,454.4, pp4096 2,451.7, tg128 70.2, MTP 101.5 / 92.6. Rerun 2 pp512 **288.4** — the first prefill timed the cold shard read. Rerun 3 with `warm_shards`: pp512 **2,371.8** (spread 2.5%), pp4096 **2,393.0**, tg128 **68.7**, MTP **101.1** / **92.0**, with the GPU expert cache **85.3** / **77.8**. PPL **7.5011 ± 0.2999**. Peak VRAM 14,970 MiB, host RAM 2,852 MiB. `n_cpu_moe` 0.
- Why: on 8 vCPUs and 22.5 GB of VRAM, no MoE layer needs the host and the expert cache costs throughput instead of saving it (85.3 against 101.1), unlike the 2-vCPU T4. MTP decode beats plain decode by 1.5x.
- Decision: R2 = llama.cpp `v1.2.0`, UD-IQ2_M `--cpu-moe --moe-cache-mib 21150`: **2,372 / 2,393 tok/s prefill, 68.7 tok/s decode, 101.1 / 92.0 with MTP, PPL 7.5011**. Rerun 3 replaces runs 1 and 2.

## 2026-12-29 — LH-I002-S01 — R3 ik_llama.cpp, L4 runs 1 to 3
- Intent: the third engine, on the same box and the same shards, to see if its FP8 kernels and MTP path beat llama.cpp at equal quality.
- Change: new `scripts/colab/ref_ikllamacpp.py` reuses `ref_llamacpp.measure_candidate` and the llama.cpp GGUF shards and WikiText-2 (`MODELS = WORK/llamacpp`). Build pins the commit (`LLMH_GCP_IK_REF`), patches `mm-f8.cuh` / `mmv-f8.cuh` from sm_89 to sm_89+ (FP8 needs cc 9.0), key `2a8ec1ae2525|cuda89|ikllamacpp|p1`. Server `-fa on -ctk q8_0 -ctv q8_0 -c 8192 --spec-type mtp:n_max=2 -np 1` on port 8090; bench drops the first repetition.
- Run: local runs (`ikllamacpp_l4_result.json`, `_rerun`, `_rerun2`). Run 1 4,189 s (build 3,480 s after two failed builds), reruns 828 s and 706 s, both cache hits.
- Result (rerun 3, 4 repetitions, first dropped): pp512 **2,549.7** (sd 55.5, spread 4.9%; kept samples 2,594.4 / 2,563.8 / 2,571.7 / 2,468.7, dropped first sample 803.5 — the cold shard read), pp4096 **2,535.2**, tg128 **74.7**, MTP **93.5** / **86.6**, with the GPU expert cache **81.6** / **77.0**. PPL **7.4715 ± 0.2980**. Peak VRAM 15,008 MiB, host RAM **26,593 MiB**.

  | Engine (L4, UD-IQ2_M, 4–5 reps) | pp512 | pp4096 | tg128 | MTP code edit | MTP prose | PPL | VRAM peak |
  |---|---|---|---|---|---|---|---|
  | R1 Strata `v0.2.40` | 1,568.7 ¹ | 518.6 | 64.8 | 86.6 | 95.1 | n/a | 19,600 MiB |
  | R2 llama.cpp `v1.2.0` | 2,371.8 | 2,393.0 | 68.7 | **101.1** | **92.0** | 7.5011 | 14,970 MiB |
  | R3 ik_llama.cpp `2a8ec1ae` | **2,549.7** | **2,535.2** | **74.7** | 93.5 | 86.6 | **7.4715** | 15,008 MiB |

  ¹ Strata's 512-token prefill has a 19% spread; quote its 4,096 number.
- Why: ik is 7.5% higher on prefill, 8.8% on plain decode and 0.4% lower perplexity, and it uses 4.5 GB less VRAM than Strata; llama.cpp still wins MTP decode by 8.1% (code edit) and 6.2% (prose). ik peaks at 26.6 GB of host RAM against 2.9 GB for llama.cpp, and its first build is 58 minutes against 19. The first two ik runs also timed the cold shard read (pp512 averages 2,138 and 2,285), so `bench` now drops the first repetition.
- Decision: R3 = ik_llama.cpp `2a8ec1ae2525` with `--cpu-moe --moe-cache-mib 21150`. The bar for S01 keeps R2 for MTP decode and takes R3 for prefill, decode without MTP and perplexity. Next: `-rtr` (run-time repack) of ik on the same box, if the owner allows another Spot run.

## 2026-12-29 — LH-I002-S01 — R3 ik_llama.cpp, L4 run 4 (`-rtr`)
- Intent: check whether run-time repack (`-rtr`) lifts the ik_llama.cpp bar on the same L4 with the same cache.
- Change: `ref_ikllamacpp.py` adds `-rtr` to the bench, server and perplexity commands when the job flag `ik_rtr` is set (`LLMH_GCP_IK_RTR=1`), and records `rtr` in the result; commit `387ef85`.
- Run: local `LLMH_GCP_SPOT=1 LLMH_GCP_MAX_RUN=1h LLMH_GCP_IK_REF=2a8ec1ae2525 LLMH_GCP_IK_RTR=1 uv run scripts/colab/gcp_bench.py run ref-ikllamacpp --out intents/2026-12-22-qwen4-colab-t4/ikllamacpp_l4_rtr.json`; 701 s, build and shard downloads cache hits.
- Result: the only captured load log (`llama-perplexity`, full-GPU placement) says `Repacked 0 tensors (0 skipped file-aliased)`: UD-IQ2_M has no tensor for the interleaved repack here. pp512 **2,555.1** (sd 30.6, spread 2.8%; first dropped 791.0), pp4096 **2,544.3** (sd 6.9, spread 0.7%), tg128 **74.8** (spread 0.5%), MTP **94.6** / **87.7**, with the GPU expert cache **85.5** / **78.7**, PPL **7.4715 ± 0.2980**, peak VRAM 15,016 MiB, host RAM 26,605 MiB. Against rerun 3 without `-rtr`: +0.2% pp512, +0.4% pp4096, +0.2% tg128, +1.1% / +1.2% MTP, +4.7% / +2.2% expert-cache MTP, same PPL and memory. The server logs of the two MTP sides are not in the result, so a repack in the `--cpu-moe` placement is not ruled out.
- Why: with nothing repacked in the full-GPU path the bench numbers stay in the spread of rerun 3; the +4.7% / +2.2% expert-cache MTP is one run only and not enough to attribute to `-rtr`.
- Decision: keep `-rtr` off; it gives no material gain for UD-IQ2_M on the L4. The bar stays as in the runs 1–3 entry.
