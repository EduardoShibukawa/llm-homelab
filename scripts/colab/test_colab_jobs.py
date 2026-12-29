"""Unit tests of the Colab measurement jobs, with the GPU, network and cargo faked.

Run: python3 -m unittest discover -s scripts/colab -p 'test_*.py'
"""

import io
import json
import os
import statistics
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_job  # noqa: E402
import common  # noqa: E402
import probe  # noqa: E402
import ref_ikllamacpp  # noqa: E402
import ref_llamacpp  # noqa: E402
import ref_strata  # noqa: E402

SMI_CSV = "Tesla T4, 550.54.15, 7.5, 15360, 15095\n"
SMI_HEADER = "| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4 |\n"


def fake_smi(cmd, **_):
    return 0, (SMI_CSV if any(a.startswith("--query-gpu") for a in cmd) else SMI_HEADER)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_opener(files):
    tree = [{"type": "file", "path": name, "size": size} for name, size in files]

    def opener(url):
        if "/api/models/" in url:
            return FakeResponse(json.dumps(tree).encode())
        if url.endswith("/config.json"):
            return FakeResponse(json.dumps({"hidden_size": 2048, "rope_scaling": None}).encode())
        name = url.rsplit("/resolve/main/", 1)[1]
        size = dict(files).get(name, 64)
        return FakeResponse(b"\0" * min(size, 4096))

    return opener


class ProbeTest(unittest.TestCase):
    def test_gpu_specs_parses_nvidia_smi(self):
        gpu = probe.gpu_specs(sh=fake_smi)
        self.assertEqual(gpu["name"], "Tesla T4")
        self.assertEqual(gpu["compute_cap"], "7.5")
        self.assertEqual(gpu["cuda_version"], "12.4")
        self.assertEqual((gpu["vram_total_mib"], gpu["vram_free_mib"]), (15360, 15095))

    def test_host_specs_reads_proc_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo, cpuinfo = os.path.join(tmp, "meminfo"), os.path.join(tmp, "cpuinfo")
            with open(meminfo, "w") as handle:
                handle.write("MemTotal:       13290460 kB\nMemAvailable:   12001234 kB\n")
            with open(cpuinfo, "w") as handle:
                handle.write("processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.20GHz\n")
            host = probe.host_specs(meminfo, cpuinfo, tmp)
        self.assertEqual(host["ram_total_mib"], 13290460 // 1024)
        self.assertEqual(host["cpu_model"], "Intel(R) Xeon(R) CPU @ 2.20GHz")
        self.assertIsInstance(host["disk_free_gb"], float)

    def test_disk_speed_small_file_is_cleaned_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "disk.bin")
            disk = probe.disk_speed(path, size_gb=16 / 1024, random_seconds=0.05)
            self.assertFalse(os.path.exists(path))
        self.assertGreater(disk["seq_read_mbs"], 0)
        self.assertGreater(disk["rand4k_iops_qd1"], 0)
        self.assertIn(disk["direct_io"], (True, False))

    def test_pick_shard_takes_smallest_over_1gb(self):
        files = [("a.safetensors", 900_000_000), ("b.safetensors", 4_000_000_000),
                 ("c.safetensors", 1_200_000_000), ("config.json", 10)]
        self.assertEqual(probe.pick_shard(files), ("c.safetensors", 1_200_000_000))
        self.assertIsNone(probe.pick_shard([("config.json", 10)]))

    def test_weight_source_times_download_and_hf2pack(self):
        files = [("config.json", 100), ("model-00001-of-00002.safetensors", 1_500_000_000),
                 ("model-00002-of-00002.safetensors", 3_000_000_000)]
        calls = []

        def sh(cmd, **_):
            calls.append(cmd)
            if "--out" in cmd:
                out = cmd[cmd.index("--out") + 1]
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, "model.safetensors"), "wb") as handle:
                    handle.write(b"\0" * 1000)
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp:
            scratch = os.path.join(tmp, "scratch")
            out = probe.weight_source("org/model", scratch=scratch, sh=sh, opener=fake_opener(files),
                                      install=lambda env: None, engine=tmp)
            self.assertFalse(os.path.exists(scratch))
        self.assertEqual(out["safetensors_files"], 2)
        self.assertEqual(out["safetensors_bytes"], 4_500_000_000)
        self.assertEqual(out["shard"]["name"], "model-00001-of-00002.safetensors")
        self.assertEqual(out["hf2pack"]["out_bytes"], 1000)
        self.assertTrue(any("hf2pack" in " ".join(c) and "--quant" in c for c in calls))
        self.assertEqual(out.pop("config")["hidden_size"], 2048)
        self.assertEqual(common.missing_fields(out), [])

    def test_main_reports_missing_and_errors(self):
        originals = probe.gpu_specs, probe.host_specs, probe.gpu_throughput, probe.disk_speed, probe.weight_source
        try:
            probe.gpu_specs = lambda: {"name": "Tesla T4", "cuda_version": None}
            probe.host_specs = lambda: {"vcpus": 2}
            probe.gpu_throughput = lambda torch: {"d2d_gbs": 240.0}
            probe.disk_speed = lambda path: {"seq_read_mbs": 100.0}

            def boom(repo):
                raise RuntimeError("gated repo")

            probe.weight_source = boom
            result = probe.main({"job": "probe"}, torch_module=object())
        finally:
            probe.gpu_specs, probe.host_specs, probe.gpu_throughput, probe.disk_speed, probe.weight_source = originals
        self.assertFalse(result["ok"])
        self.assertIn("gpu.cuda_version", result["missing"])
        self.assertIn("weights", result["missing"])
        self.assertIn("gated repo", result["errors"]["weights"])
        json.dumps(result)  # the result must be JSON


class PromptsTest(unittest.TestCase):
    def test_manifest_matches_the_prompt_files(self):
        import hashlib

        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
        with open(os.path.join(folder, "manifest.json")) as handle:
            manifest = json.load(handle)
        self.assertEqual(set(manifest["prompts"]), {"code_edit_512", "code_edit_4096", "prose_512", "prose_4096"})
        for name, entry in manifest["prompts"].items():
            with open(os.path.join(folder, entry["file"]), "rb") as handle:
                data = handle.read()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"], name)
            self.assertEqual(len(data.decode()), entry["chars"], name)
            # at least ~3.5 characters per wanted token, so the text never runs short
            self.assertGreaterEqual(entry["chars"], 3.5 * entry["min_tokens"], name)


BENCH_JSON = """build info line
[
  {"n_prompt": 512, "n_gen": 0, "avg_ts": 301.5, "stddev_ts": 2.1, "samples_ts": [300.0, 301.0, 303.5]},
  {"n_prompt": 4096, "n_gen": 0, "avg_ts": 250.0, "stddev_ts": 1.0, "samples_ts": [249.0, 250.0, 251.0]},
  {"n_prompt": 0, "n_gen": 128, "avg_ts": 30.0, "stddev_ts": 0.5, "samples_ts": [29.5, 30.0, 30.5]}
]
"""


class RefLlamaCppTest(unittest.TestCase):
    def test_parsers(self):
        bench = ref_llamacpp.parse_bench(BENCH_JSON)
        self.assertEqual(set(bench), {"pp512", "pp4096", "tg128"})
        self.assertAlmostEqual(bench["tg128"]["spread"], 1.0 / 30.0, places=3)
        ppl = ref_llamacpp.parse_ppl("chunk ...\nFinal estimate: PPL = 7.1234 +/- 0.15678\n")
        self.assertEqual(ppl, {"ppl": 7.1234, "stderr": 0.15678})
        self.assertIsNone(ref_llamacpp.parse_ppl("crashed"))

    def test_cpu_moe_layers_and_oom(self):
        self.assertEqual(ref_llamacpp.cpu_moe_layers(12e9, 13.9), 0)
        # run 1's UD-IQ2_M main weights with the probe's free VRAM: 2 layers on the CPU
        self.assertEqual(ref_llamacpp.cpu_moe_layers(26_612_994_336 - 11_500_000_000, 15.64 - 1.0), 2)
        self.assertLessEqual(ref_llamacpp.cpu_moe_layers(400e9, 13.9), 40)
        self.assertTrue(ref_llamacpp.is_oom(RuntimeError("CUDA error: out of memory")))
        self.assertFalse(ref_llamacpp.is_oom(RuntimeError("file not found")))

    def test_mtp_decode_talks_to_a_loopback_server(self):
        started, stopped, posted = [], [], []

        class FakeProc:
            def __init__(self, cmd, **_):
                started.append(cmd)

            def terminate(self):
                stopped.append(True)

            def wait(self, timeout=None):
                return 0

        def post(url, payload):
            if url.endswith("/tokenize"):
                return {"tokens": list(range(600))}
            if url.endswith("/detokenize"):
                return {"content": f"{len(payload['tokens'])} tokens"}
            posted.append((url, payload))
            return {"content": f"out {len(posted)}",
                    "timings": {"predicted_per_second": 40.0 + len(posted), "prompt_n": 512,
                                "prompt_per_second": 300.0, "draft_n": 100, "draft_n_accepted": 70}}

        with tempfile.TemporaryDirectory() as tmp:
            old = ref_llamacpp.WORK
            ref_llamacpp.WORK = tmp
            try:
                out = ref_llamacpp.mtp_decode("m.gguf", 4, {"code_edit_512": "x", "prose_512": "y"},
                                              popen=FakeProc, get=lambda url: {"status": "ok"}, post=post)
            finally:
                ref_llamacpp.WORK = old
        cmd = started[0]
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertIn("draft-mtp", cmd)
        self.assertEqual(stopped, [True])
        reps = ref_llamacpp.REPS
        self.assertEqual(len(posted), 2 * (reps + 1))  # 2 prompts x (1 warm-up + REPS timed)
        self.assertTrue(all(p["temperature"] == 0 and p["n_predict"] == 256 for _, p in posted))
        self.assertTrue(all(p["prompt"] == "512 tokens" for _, p in posted))
        self.assertEqual(len(out["code_edit_512"]["reps"]), reps)
        # the warm-up reply (41 tok/s) is dropped; the timed ones are 42 .. 41 + REPS
        self.assertEqual(out["code_edit_512"]["decode_median"], statistics.median(range(42, 42 + reps)))
        # the first timed reply is kept as R2's greedy output for LH-I002-S09's agreement check
        self.assertEqual(out["code_edit_512"]["greedy_text"], "out 2")
        self.assertEqual(out["code_edit_512"]["prompt_text"], "512 tokens")

    def test_main_dry_run_picks_r2_and_records_failures(self):
        calls = {"bench": 0}

        def files(quant):
            return [(f"{quant}/a-00001-of-00002.gguf", 14_000_000_000), (f"{quant}/a-00002-of-00002.gguf", 11_500_000_000)]

        def bench(model, n_cpu_moe):
            calls["bench"] += 1
            if "IQ3" in model and n_cpu_moe < 10:
                raise RuntimeError("CUDA error: out of memory")
            return {"tg128": {"avg_ts": 30.0}}

        def mtp(model, n_cpu_moe, prompts, placement=None):
            if placement and "IQ2" in model:
                raise RuntimeError("unknown argument: --moe-cache-mib")
            speed = 45.0 if "IQ2" in model else 50.0
            return {name: {"decode_median": speed + (5 if placement else 0)} for name in prompts}

        deps = {"files": files, "download": lambda repo, name, dest: open(dest, "wb").close(), "bench": bench,
                "mtp": mtp, "ppl": lambda model, n, path: {"ppl": 7.0, "stderr": 0.1}, "smi": False,
                "free_vram_gb": lambda: 13.5,
                "wikitext": lambda: ("wiki.test.raw", "0" * 64)}
        with tempfile.TemporaryDirectory() as tmp:
            old = ref_llamacpp.WORK
            ref_llamacpp.WORK = tmp
            try:
                result = ref_llamacpp.main({"job": "ref-llamacpp", "llamacpp_tag": "b0000",
                                            "candidates": ["UD-IQ2_M", "UD-IQ3_XXS"]}, deps=deps)
            finally:
                ref_llamacpp.WORK = old
            self.assertEqual(os.listdir(tmp), [])  # GGUFs deleted after each candidate
        self.assertTrue(result["ok"])
        self.assertEqual(result["r2"], "UD-IQ3_XXS")
        iq2, iq3 = result["candidates"]
        self.assertGreaterEqual(iq3["n_cpu_moe"], 10)  # raised after the out-of-memory failures
        self.assertIn("moe-cache-mib", iq2["mtp_decode_cache"]["error"])  # the cache side failing is recorded
        self.assertEqual(iq3["mtp_decode_cache"]["code_edit_512"]["decode_median"], 55.0)
        self.assertEqual(result["build"]["tag"], "b0000")
        json.dumps(result)


class RefIkLlamaCppTest(unittest.TestCase):
    def test_parsers_read_the_ik_output(self):
        text = "Final estimate: PPL over 16 chunks for n_ctx=512 = 7.5011 +/- 0.29989\n"
        self.assertEqual(ref_ikllamacpp.parse_ppl(text), {"ppl": 7.5011, "stderr": 0.29989})
        self.assertEqual(ref_ikllamacpp.parse_ppl("Final estimate: PPL = 7.5 +/- 0.1\n"),
                         {"ppl": 7.5, "stderr": 0.1})
        self.assertIsNone(ref_ikllamacpp.parse_ppl("crashed"))

    def test_fp8_guards_move_to_900_only_for_ada(self):
        header = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n" \
                 "    return ggml_cuda_highest_compiled_arch(cc) >= CC_ADA_LOVELACE;\n#endif\n"
        with tempfile.TemporaryDirectory() as tmp:
            for name in ref_ikllamacpp.FP8_FILES:
                os.makedirs(os.path.join(tmp, os.path.dirname(name)), exist_ok=True)
                with open(os.path.join(tmp, name), "w") as handle:
                    handle.write(header)
            self.assertEqual(len(ref_ikllamacpp.patch_fp8(89, src=tmp)), 2)
            with open(os.path.join(tmp, ref_ikllamacpp.FP8_FILES[0])) as handle:
                patched = handle.read()
            self.assertIn("__CUDA_ARCH__ >= 900", patched)
            self.assertIn("highest_compiled_arch(cc) >= 900", patched)
            self.assertNotIn("CC_ADA_LOVELACE", patched)
            self.assertEqual(ref_ikllamacpp.patch_fp8(75, src=tmp), [])  # no Ada, no patch

    def test_a_commit_is_fetched_and_a_branch_is_cloned(self):
        calls = []

        def sh(cmd, **_):
            calls.append(cmd)
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp:
            ref_ikllamacpp.checkout(sh, "2a8ec1ae2525", tmp)
            self.assertIn("fetch", calls[1])
            self.assertIn("-C", calls[2])  # the checkout of FETCH_HEAD
        calls.clear()
        with tempfile.TemporaryDirectory() as tmp:
            ref_ikllamacpp.checkout(sh, "main", tmp)
            self.assertEqual(calls[0][:3], ["git", "clone", "-q"])

    def test_build_pins_the_commit_and_keeps_the_bench_flags(self):
        calls = []

        def sh(cmd, **_):
            calls.append(cmd)
            if cmd[:2] == ["git", "-C"]:
                return 0, "ba48d932f3d0f52d773b8d955d2d2319a6e7aef7\n"
            if cmd[0] == "cmake" and "--build" in cmd:
                return 0, ""
            return 0, ""

        with tempfile.TemporaryDirectory() as tmp:
            out = ref_ikllamacpp.build("main", sh=sh, src=tmp, arch="89")
        self.assertEqual(out["commit"], "ba48d932f3d0")
        self.assertEqual(out["cuda_arch"], "89")
        self.assertEqual(out["fp8_patched"], [])  # no source tree: nothing to patch here
        flags = [a for c in calls for a in c]
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", flags)
        self.assertTrue(any("ikawrakow/ik_llama.cpp" in " ".join(c) for c in calls))
        build = [c for c in calls if "--build" in c][-1]
        self.assertEqual(build[build.index("--target") + 1:],
                         ["llama-bench", "llama-server", "llama-perplexity"])

    def test_server_uses_the_ik_spec_type_and_no_removed_flags(self):
        cmd = ref_ikllamacpp.server_cmd("m.gguf", ["-ngl", "99", "--n-cpu-moe", "2"])
        self.assertIn(f"mtp:n_max={ref_ikllamacpp.DRAFT_MAX}", cmd)
        self.assertNotIn("draft-mtp", cmd)
        self.assertNotIn("--spec-draft-n-max", cmd)
        self.assertNotIn("--lazy-mode", cmd)
        self.assertNotIn("--no-webui", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--port") + 1], str(ref_ikllamacpp.PORT))

    def test_rtr_flag_is_optional_in_every_command(self):
        plain = ref_ikllamacpp.server_cmd("m.gguf", ["-ngl", "99"])
        rtr = ref_ikllamacpp.server_cmd("m.gguf", ["-ngl", "99"], rtr=True)
        self.assertNotIn("-rtr", plain)
        self.assertIn("-rtr", rtr)
        seen = []

        def sh(cmd, **_):
            seen.append(cmd)
            return 0, BENCH_JSON if cmd[0].endswith("llama-bench") else "Final estimate: PPL over 16 chunks = 7.5 +/- 0.1"

        ref_ikllamacpp.bench("m.gguf", 2, sh=sh, rtr=True)
        ref_ikllamacpp.perplexity("m.gguf", 2, "wiki.test.raw", sh=sh, rtr=True)
        self.assertIn("-rtr", seen[0])
        self.assertIn("-rtr", seen[1])
        seen.clear()
        ref_ikllamacpp.bench("m.gguf", 2, sh=sh)
        self.assertNotIn("-rtr", seen[0])

    def test_bench_command_matches_the_llama_cpp_run(self):
        seen = []

        def sh(cmd, **_):
            seen.append(cmd)
            return 0, BENCH_JSON

        out = ref_ikllamacpp.bench("m.gguf", 2, sh=sh)
        self.assertEqual(set(out), {"pp512", "pp4096", "tg128"})
        # one repetition more than llama.cpp, and the first sample leaves the average
        self.assertEqual(out["tg128"]["samples_ts"], [30.0, 30.5])
        self.assertEqual(out["tg128"]["samples_ts_all"], [29.5, 30.0, 30.5])
        self.assertEqual(out["tg128"]["avg_ts"], 30.25)
        self.assertEqual(out["pp512"]["avg_ts"], 302.25)
        cmd = seen[0]
        for flag in ("-fa", "-ctk", "-ctv", "--n-cpu-moe", "-ot", "-ngl", "-r", "-o"):
            self.assertIn(flag, cmd, flag)
        self.assertEqual(cmd[cmd.index("-r") + 1], str(ref_llamacpp.REPS + 1))
        self.assertEqual(cmd[cmd.index("-p") + 1], "512,4096")

    def test_main_reuses_the_llamacpp_flow_and_records_the_build(self):
        deps = {"files": lambda q: [(f"{q}/a-00001-of-00001.gguf", 1000)],
                "download": lambda repo, name, dest: open(dest, "wb").close(),
                "bench": lambda model, n: {"tg128": {"avg_ts": 30.0}},
                "mtp": lambda model, n, prompts, placement=None: {
                    name: {"decode_median": 50.0} for name in prompts},
                "ppl": lambda model, n, path: {"ppl": 7.5, "stderr": 0.1},
                "smi": False, "free_vram_gb": lambda: 13.5,
                "wikitext": lambda: ("wiki.test.raw", "0" * 64)}
        with tempfile.TemporaryDirectory() as tmp:
            old = ref_ikllamacpp.WORK
            ref_ikllamacpp.WORK = tmp
            try:
                result = ref_ikllamacpp.main({"job": "ref-ikllamacpp"}, deps=deps)
            finally:
                ref_ikllamacpp.WORK = old
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["engine"], "ik_llama.cpp")
        self.assertEqual(result["r3"], "UD-IQ2_M")
        self.assertEqual(result["build"], {"ref": "main"})
        json.dumps(result)


class RefStrataTest(unittest.TestCase):
    def setUp(self):
        # main() writes under /content in the runtime; tests stay in a temporary folder
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = ref_strata.WORK, ref_strata.MODEL_DIR, ref_strata.MODE
        ref_strata.WORK, ref_strata.MODEL_DIR = self.tmp.name, os.path.join(self.tmp.name, "model")
        ref_strata.MODE = "measure"

    def tearDown(self):
        ref_strata.WORK, ref_strata.MODEL_DIR, ref_strata.MODE = self.saved
        self.tmp.cleanup()

    def test_inspect_mode_returns_the_qwen4_setup_code_without_building(self):
        src = os.path.join(self.tmp.name, "Strata")
        os.makedirs(os.path.join(src, "terminal"))
        with open(os.path.join(src, "terminal", "setup.py"), "w") as handle:
            handle.write("def other():\n    return 1\n\n"
                         "def qwen4_engine_args(tier):\n    # Qwen4 .strata tiers\n"
                         "    return ['--pack', tier.path, '--shape', 'qwen4']\n")
        ref_strata.MODE = "inspect"
        old_src = ref_strata.SRC
        ref_strata.SRC = src
        try:
            deps = {"clone": lambda tag: None, "build": None, "smi": False}
            result = ref_strata.main({}, deps=deps)
        finally:
            ref_strata.SRC = old_src
        self.assertTrue(result["ok"])
        self.assertNotIn("build", result)
        code = "".join(result["qwen4_setup_code"])
        self.assertIn("--shape", code)
        self.assertNotIn("def other", code)

    def test_inspect_mode_dumps_the_engine_argument_code(self):
        src = os.path.join(self.tmp.name, "Strata")
        os.makedirs(os.path.join(src, "terminal", "strata_control"))
        os.makedirs(os.path.join(src, "engine"))
        os.makedirs(os.path.join(src, "docs"))
        with open(os.path.join(src, "terminal", "strata_control", "qwen4_family.py"), "w") as handle:
            handle.write("ENGINE_FILE_FLAGS = {\n    'model': '--model',\n}\n\n"
                         "def colour():\n    return 1\n\n"
                         "def engine_args(build):\n    return ['--model', build]\n")
        with open(os.path.join(src, "engine", "CMakeLists.txt"), "w") as handle:
            handle.write("add_executable(strata-q4-lite main.cpp)\n")
        with open(os.path.join(src, "docs", "TERMINAL_LAUNCH.md"), "w") as handle:
            handle.write("Run strata-q4-lite --model x.strata\nnothing here\n")
        code = "".join(ref_strata.engine_arg_code(src))
        self.assertIn("ENGINE_FILE_FLAGS", code)
        self.assertIn("def engine_args", code)
        self.assertNotIn("def colour", code)
        self.assertIn("add_executable(strata-q4-lite", code)
        self.assertIn("TERMINAL_LAUNCH.md:1", code)
        self.assertNotIn("nothing here", code)

    def test_inspect_mode_dumps_the_tier_conversion_code(self):
        src = os.path.join(self.tmp.name, "Strata")
        os.makedirs(os.path.join(src, "terminal"))
        os.makedirs(os.path.join(src, "tools"))
        with open(os.path.join(src, "tools", "qwen4_main_convert.py"), "w") as handle:
            handle.write("def convert_tier(pack, out):\n    return out\n\ndef unrelated():\n    return 0\n")
        with open(os.path.join(src, "terminal", "setup.py"), "w") as handle:
            handle.write("# qwen4\np.add_argument('--model', help='build')\np.add_argument('--colour')\n")
        code = "".join(ref_strata.convert_code(src))
        self.assertIn("def convert_tier", code)
        self.assertNotIn("def unrelated", code)
        self.assertIn("add_argument('--model'", code)
        self.assertNotIn("--colour", code)

    def test_inspect_mode_dumps_the_whole_main_install(self):
        src = os.path.join(self.tmp.name, "Strata")
        os.makedirs(os.path.join(src, "terminal"))
        body = "".join(f"    step_{i} = {i}\n" for i in range(120))
        with open(os.path.join(src, "terminal", "setup.py"), "w") as handle:
            handle.write("def install_qwen4_main(a):\n" + body + "\n"
                         "def qwen4_main_tool(name, why):\n    return name\n\n"
                         "def other():\n    return 0\n\n"
                         "p.add_argument('--model')\n")
        code = "".join(ref_strata.install_code(src))
        self.assertIn("step_119", code)  # the whole function, past 50 lines
        self.assertIn("def qwen4_main_tool", code)
        self.assertNotIn("def other", code)
        self.assertIn("add_argument('--model')", code)

    def test_build_picks_only_real_qwen4_targets(self):
        calls = []

        def sh(cmd, **_):
            calls.append(cmd)
            if cmd[-1] == "help":
                return 0, "The following are some of the valid targets:\n... all\n... strata\n... strata_qwen4\n... tests/qwen4/test_x.o\n"
            return 0, ""

        out = ref_strata.build("v0.2.40", sh=sh, src=tempfile.mkdtemp())
        self.assertEqual(out["qwen4_targets"], ["strata_qwen4"])
        built = [c[c.index("--target") + 1] for c in calls if "--target" in c and c[-1] != "help"]
        self.assertEqual(built, ["strata", "strata_qwen4"])

    def test_discover_mode_downloads_nothing(self):
        downloads = []
        deps = {"build": lambda tag: {"tag": tag}, "discover": lambda: {"help": "usage: strata ..."},
                "download": lambda *a: downloads.append(a), "smi": False}
        old = ref_strata.MODE
        ref_strata.MODE = "discover"
        try:
            result = ref_strata.main({"strata_tag": "v0.2.36"}, deps=deps)
        finally:
            ref_strata.MODE = old
        self.assertTrue(result["ok"])
        self.assertEqual(result["mode"], "discover")
        self.assertEqual(result["build"]["tag"], "v0.2.36")
        self.assertEqual(downloads, [])

    def test_build_failure_keeps_the_output_tail(self):
        def sh(cmd, **_):
            return (1, "CMake Error: CUDA architecture 75 not supported\n") if cmd[0] == "cmake" else (0, "")

        deps = {"build": lambda tag: ref_strata.build(tag, sh=sh, src=tempfile.mkdtemp()), "smi": False}
        result = ref_strata.main({}, deps=deps)
        self.assertFalse(result["ok"])
        self.assertIn("architecture 75", result["error"])

    def test_prepare_extracts_an_archive_pack(self):
        path = os.path.join(self.tmp.name, "Pack.strata")
        with tarfile.open(path, "w") as archive:
            data = b"{}"
            info = tarfile.TarInfo("full/manifest.json")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        fmt = ref_strata.pack_format(path)
        self.assertTrue(fmt["tar"])
        folder = ref_strata.prepare(path, fmt)
        self.assertEqual(os.path.basename(folder), "full")  # the single top folder is the pack
        self.assertTrue(os.path.exists(os.path.join(folder, "manifest.json")))
        self.assertFalse(os.path.exists(path))

    def test_measure_mode_times_generate_runs(self):
        runs = []
        clock = [0.0]

        def sh(cmd, check=True):
            if "--help" in cmd:
                return 0, "strata generate --pack DIR --tokens LIST\n  --ignore-eos  keep going\n  --mtp  draft\n"
            pack = cmd[cmd.index("--pack") + 1]
            if not pack.endswith(".strata"):
                return 1, "error: no manifest in the pack directory"
            with open(cmd[cmd.index("--tokens-file") + 1]) as handle:
                n_prompt = len(handle.read().split(","))
            n_new = int(cmd[cmd.index("--max-new") + 1])
            mtp = "--mtp" in cmd
            # 20 s load, 2 ms per prompt token, 50 ms per new token (25 with MTP)
            clock[0] += 20 + 0.002 * n_prompt + (0.025 if mtp else 0.05) * n_new
            runs.append(cmd)
            # Strata's own summary, as attempt 9 printed it; start-up noise stays in the wall clock only
            clock[0] += 9.0 * (len(runs) % 3)
            lines = [f"prefill {n_prompt:>8} tokens in 1000.0 ms  ->  500.00 tok/s  (time to first token 1 ms)"]
            if n_new > 1:
                lines.append(f"decode {n_new:>9} tokens in 1000.0 ms  ->  {40.0 if mtp else 20.0:.2f} tok/s")
            return 0, "\n".join(lines) + "\n"

        real_perf = ref_strata.time.perf_counter
        ref_strata.time.perf_counter = lambda: clock[0]
        try:
            deps = {"build": lambda tag: {"tag": tag}, "download": lambda repo, name, dest: open(dest, "wb").close(),
                    "sh": sh, "encoder": lambda model_dir: (lambda text: list(range(len(text)))),
                    "smi": False, "binary": "/x/strata", "mentions": lambda: ["terminal/x.py:1: unpack .strata"],
                    "raw_pack": True}
            result = ref_strata.main({}, deps=deps)
        finally:
            ref_strata.time.perf_counter = real_perf
        self.assertTrue(result["ok"], result.get("error"))
        m = result["measure"]
        # not an archive: the file goes into its own folder; the folder fails, the file works
        self.assertEqual(m["pack_args"], ["--pack", "Qwen4-35B-A3B-Compact.strata"])
        self.assertFalse(m["pack_format"]["tar"])
        self.assertEqual(m["mtp_args"][:2], ["--mtp", "Qwen4-35B-A3B-MTP"])
        self.assertEqual(m["repo_mentions"], ["terminal/x.py:1: unpack .strata"])
        self.assertIn("--ignore-eos", runs[-1])
        self.assertNotIn("generate", runs[-1])  # attempt 3: "unknown argument: generate"
        self.assertAlmostEqual(m["without_mtp"]["decode_prose_512"]["median"], 20.0, places=1)
        self.assertAlmostEqual(m["with_mtp"]["decode_prose_512"]["median"], 40.0, places=1)
        self.assertAlmostEqual(m["without_mtp"]["prefill_4096"]["median"], 500.0, places=1)
        self.assertIn("decode       257 tokens in 1000.0 ms  ->  40.00 tok/s", m["with_mtp"]["engine_timing_lines"])
        self.assertEqual(m["without_mtp"]["decode_prose_512"]["source"], ["engine"] * 3)
        self.assertEqual(len(m["without_mtp"]["decode_prose_512"]["reps"]), 3)  # no spread: no fourth rep
        self.assertAlmostEqual(m["without_mtp"]["prefill_512"]["median"], 500.0, places=1)
        self.assertEqual(m["prefill"]["512"]["reps"], m["without_mtp"]["prefill_512"]["reps"])
        self.assertEqual(m["decode"]["prose_512"]["reps"], m["without_mtp"]["decode_prose_512"]["reps"])
        self.assertEqual(m["mtp"]["prose_512"]["reps"], m["with_mtp"]["decode_prose_512"]["reps"])
        self.assertTrue(m["ppl_reason"])
        self.assertEqual(result["build"]["tag"], ref_strata.DEFAULT_TAG)
        self.assertFalse(os.path.exists(ref_strata.MODEL_DIR))  # weights deleted
        json.dumps(result)

    def test_engine_rates_and_the_fourth_repetition(self):
        self.assertEqual(ref_strata.engine_rates(
            "strata generate: prefill 511 tokens in 1 chunks, 3475.8 ms (147.0 tok/s)\n"
            "   decode                   257 tokens in 7611.1 ms  ->  33.77 tok/s\n"
            "   prefill                  511 tokens in 3504.0 ms  ->  145.83 tok/s  (time to first token 3876.8 ms)\n"),
            {"decode": (257, 33.77), "prefill": (511, 145.83)})
        speeds = iter([30.0, 33.0, 36.0, 34.0] * 2)

        class Gen:
            def run(self, tokens, max_new, extra=()):
                line = "prefill 9 tokens in 1.0 ms  ->  100.0 tok/s\n"
                if max_new > 1:
                    line += f"decode 257 tokens in 1.0 ms  ->  {next(speeds)} tok/s\n"
                return 1.0, line

        prompts = {k: [0] for k in ("base", "code_edit_512", "code_edit_4096", "prose_512")}
        side = ref_strata.measure_side(Gen(), prompts)
        self.assertEqual(len(side["decode_code_edit_512"]["reps"]), 4)  # spread above 5%: one more, no fifth

    def test_prepare_main_tier_runs_conversion_tools(self):
        calls, profiles = [], []

        def sh(cmd, check=True):
            calls.append(cmd)
            return 0, ""

        def write_profile(src, profile_path, compact_strata):
            profiles.append((src, profile_path, compact_strata))
            with open(profile_path, "wb") as handle:
                handle.write(b"STRP")

        def ensure_hf(src, model_dir, fetch):
            hf = os.path.join(model_dir, "hf")
            os.makedirs(hf, exist_ok=True)
            return hf

        src = os.path.join(self.tmp.name, "Strata")
        tools = os.path.join(src, "terminal", "tools")
        os.makedirs(tools)
        for name in ref_strata.MAIN_TOOL_FILES:
            open(os.path.join(tools, name), "w").close()
        out = ref_strata.prepare_main_tier(
            src, self.tmp.name,
            "/m/Compact.strata", "/m/PLE.gguf", "/m/MTP.strata",
            sh=sh, write_profile=write_profile, ensure_hf=ensure_hf,
        )
        joined = [" ".join(c) for c in calls]
        self.assertTrue(any("Q4S_ROT=0" in c and "qwen4_strata_to_gguf.py" in c for c in joined))
        self.assertTrue(any("iq_pack.py" in c and "--compat-bf16" in c for c in joined))
        self.assertTrue(any("qwen4_strata_pack_fix.py" in c and "--q4s" in c for c in joined))
        self.assertTrue(any("qwen4_mtp_strata_rt.py" in c for c in joined))
        self.assertEqual(len(profiles), 1)
        self.assertIn("--native", out["pack_args"])
        self.assertIn("--expert-cache", out["pack_args"])
        self.assertIsNotNone(out["mtp_rt"])
        self.assertEqual(out["pack_args"][out["pack_args"].index("--spec") + 1], "2")
        gen = ref_strata.Generator("/x/strata", out["pack_args"], "/m/PLE.gguf", "", work=self.tmp.name)
        with_mtp = gen.cmd([1, 2], 1, ["--mtp", "rt", "--spec", "4"])
        self.assertEqual(with_mtp.count("--spec"), 1)
        self.assertEqual(with_mtp[with_mtp.index("--spec") + 1], "4")
        self.assertEqual(gen.cmd([1, 2], 1).count("--spec"), 1)
        self.assertTrue(any(os.path.join("terminal", "tools", "iq_pack.py") in c for c in joined))

    def test_build_compiles_the_q4_lite_shape(self):
        calls = []

        def sh(cmd, check=True):
            calls.append(cmd)
            return 0, ""

        try:
            ref_strata.build("v0", sh=sh, src=os.path.join(self.tmp.name, "S"))
        except Exception:  # noqa: BLE001 - only the cmake line matters here
            pass
        cmake = next(c for c in calls if c[0] == "cmake" and "-S" in c)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", cmake)

    def test_tokenizer_files_are_found_where_the_repo_keeps_them(self):
        # attempt 6: a root-level file that the repo does not have answered 404
        tree = ["config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                "generation_config.json", "a/b/tokenizer.json"]
        found = ref_strata.tokenizer_paths(tree)
        self.assertEqual(found["tokenizer.json"], "tokenizer/tokenizer.json")
        self.assertEqual(found["generation_config.json"], "generation_config.json")
        self.assertNotIn("chat_template.jinja", found)
        with self.assertRaises(RuntimeError) as caught:
            ref_strata.tokenizer_paths(["tokenizer.json"])
        self.assertIn("tokenizer_config.json", str(caught.exception))
        fetched = []
        ref_strata._ensure_hf_dir(self.tmp.name, self.tmp.name,
                                  fetch=lambda repo, name, dest: fetched.append(name) or open(dest, "w").close(),
                                  tree=tree)
        self.assertEqual(sorted(fetched), ["generation_config.json", "tokenizer/tokenizer.json",
                                           "tokenizer/tokenizer_config.json"])

    def test_measure_stops_when_the_conversion_tools_are_missing(self):
        # attempt 5: with the tools not found, the job fell back to the raw AVX-512 pack
        src = os.path.join(self.tmp.name, "Strata")
        os.makedirs(os.path.join(src, "terminal", "tools"))
        open(os.path.join(src, "terminal", "tools", "iq_pack.py"), "w").close()
        with self.assertRaises(RuntimeError) as caught:
            ref_strata.main_tools(src)
        self.assertIn("qwen4_strata_to_gguf.py", str(caught.exception))
        self.assertNotIn("iq_pack.py", str(caught.exception))


class ColabJobTest(unittest.TestCase):
    def _archive(self, tmp, modules):
        src = os.path.join(tmp, "src.tgz")
        with tarfile.open(src, "w:gz") as archive:
            for name, text in modules.items():
                data = text.encode()
                info = tarfile.TarInfo(f"scripts/colab/{name}")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return src

    def _run(self, job, modules):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._archive(tmp, modules)
            job_path, result_path = os.path.join(tmp, "job.json"), os.path.join(tmp, "result.json")
            with open(job_path, "w") as handle:
                json.dump(job, handle)
            result = colab_job.main(src, job_path, os.path.join(tmp, "work"), result_path)
            with open(result_path) as handle:
                self.assertEqual(json.load(handle), result)
            return result

    def test_dispatches_to_the_job_module(self):
        sys.modules.pop("ref_strata", None)
        result = self._run({"job": "ref-strata", "sha": "abc"},
                           {"ref_strata.py": "def main(job):\n    return {'ok': True, 'engine': 'strata'}\n"})
        sys.modules.pop("ref_strata", None)
        self.assertTrue(result["ok"])
        self.assertEqual((result["job"], result["sha"], result["engine"]), ("ref-strata", "abc", "strata"))

    def test_unknown_or_missing_job_writes_a_failed_result(self):
        result = self._run({"job": "nope"}, {})
        self.assertFalse(result["ok"])
        self.assertIn("unknown job", result["error"])
        colab_job.JOBS["ghost"] = "ghost_module_not_in_the_archive"
        try:
            result = self._run({"job": "ghost"}, {})
        finally:
            del colab_job.JOBS["ghost"]
        self.assertIn("not implemented", result["error"])


class GcpRunnerCacheTest(unittest.TestCase):
    """The GCP runner reuses the llama.cpp build, the GGUF shards and the WikiText raw."""

    def setUp(self):
        import gcp_run
        self.gcp = gcp_run
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "llama.cpp")
        os.makedirs(os.path.join(self.src, "build", "bin"))
        for name in ("llama-bench", "llama-server", "llama-perplexity"):
            open(os.path.join(self.src, "build", "bin", name), "w").close()
        old_src, old_models = self.gcp.LLAMA_SRC, self.gcp.MODELS
        self.gcp.LLAMA_SRC = self.src
        self.gcp.MODELS = os.path.join(self.tmp.name, "llamacpp")
        self.addCleanup(setattr, self.gcp, "LLAMA_SRC", old_src)
        self.addCleanup(setattr, self.gcp, "MODELS", old_models)

    def test_build_is_reused_when_the_marker_matches(self):
        key = self.gcp.llamacpp_key("v1.2.0")
        with open(os.path.join(self.src, ".llmh_build_key"), "w") as handle:
            handle.write(key)

        def boom(*_a, **_k):
            raise AssertionError("build must not run")

        original = ref_llamacpp.build
        ref_llamacpp.build = boom
        try:
            result = self.gcp.build_llamacpp_cached("v1.2.0", src=self.src)
        finally:
            ref_llamacpp.build = original
        self.assertTrue(result["cached"])
        self.assertEqual(result["build_s"], 0.0)

    def test_build_runs_and_writes_the_marker_on_a_new_key(self):
        calls = []

        def fake_build(tag, sh=None, src=None, arch="75"):
            calls.append((tag, src, arch))
            return {"tag": tag, "build_s": 1.5, "cuda_arch": str(arch)}

        original = ref_llamacpp.build
        ref_llamacpp.build = fake_build
        try:
            result = self.gcp.build_llamacpp_cached("v1.2.0", src=self.src)
        finally:
            ref_llamacpp.build = original
        self.assertFalse(result["cached"])
        self.assertEqual(calls[0][2], str(self.gcp.ARCH))
        with open(os.path.join(self.src, ".llmh_build_key")) as handle:
            self.assertEqual(handle.read().strip(), self.gcp.llamacpp_key("v1.2.0"))

    def test_wikitext_is_reused_after_the_first_extract(self):
        folder = os.path.join(self.tmp.name, "wikitext", "wikitext-2-raw")
        os.makedirs(folder)
        with open(os.path.join(folder, "wiki.test.raw"), "w") as handle:
            handle.write("text")
        with open(os.path.join(self.tmp.name, "wikitext", "raw.sha256"), "w") as handle:
            handle.write("abc123")

        def boom(*_a, **_k):
            raise AssertionError("wikitext must not be extracted again")

        original = self.gcp.WIKITEXT_DIR
        self.gcp.WIKITEXT_DIR = os.path.join(self.tmp.name, "wikitext")
        old = ref_llamacpp.wikitext
        ref_llamacpp.wikitext = boom
        try:
            path, sha = self.gcp.wikitext_cached()
        finally:
            ref_llamacpp.wikitext = old
            self.gcp.WIKITEXT_DIR = original
        self.assertTrue(path.endswith("wiki.test.raw"))
        self.assertEqual(sha, "abc123")

    def test_run_llamacpp_keeps_the_build_record_and_cached_download(self):
        seen = {}

        def fake_build(tag, sh=None, src=None, arch="75"):
            return {"tag": tag, "build_s": 0.0, "cuda_arch": str(arch), "cached": True}

        def fake_main(job, deps=None, prompts_dir=None):
            seen["deps"] = deps
            return {"engine": "llama.cpp", "build": {"tag": job.get("llamacpp_tag")}, "ok": True}

        old_build, old_main = ref_llamacpp.build, ref_llamacpp.main
        old_work, old_src = ref_llamacpp.WORK, ref_llamacpp.SRC
        ref_llamacpp.build, ref_llamacpp.main = fake_build, fake_main
        try:
            result = self.gcp.run_llamacpp({"job": "ref-llamacpp", "llamacpp_tag": "v1.2.0"})
        finally:
            ref_llamacpp.build, ref_llamacpp.main = old_build, old_main
            ref_llamacpp.WORK, ref_llamacpp.SRC = old_work, old_src
        self.assertEqual(result["build"]["tag"], "v1.2.0")
        self.assertFalse(result["build"]["cached"])  # a fresh build, not a cache hit
        self.assertEqual(seen["deps"]["download"], self.gcp.download_cached)
        self.assertEqual(seen["deps"]["wikitext"], self.gcp.wikitext_cached)

    def test_ik_cache_key_carries_the_commit_and_the_build_is_reused(self):
        sha = "ba48d932f3d0f52d773b8d955d2d2319a6e7aef7"
        def no_ls(*_a, **_k):
            raise AssertionError("a pinned commit needs no ls-remote")

        pinned = self.gcp.ikllamacpp_key("2a8ec1ae2525", ls_remote=no_ls)
        self.assertTrue(pinned.startswith("2a8ec1ae2525|"))
        key = self.gcp.ikllamacpp_key("main", ls_remote=lambda cmd, check=False: (0, sha + "\trefs/heads/main\n"))
        self.assertTrue(key.startswith("ba48d932f3d0|"))
        self.assertIn("cuda%d|ikllamacpp" % self.gcp.ARCH, key)

        os.makedirs(os.path.join(self.src, "build", "bin"), exist_ok=True)
        for name in ("llama-bench", "llama-server", "llama-perplexity"):
            open(os.path.join(self.src, "build", "bin", name), "w").close()
        with open(os.path.join(self.src, ".llmh_build_key"), "w") as handle:
            handle.write(key)
        with open(os.path.join(self.src, ".llmh_build.json"), "w") as handle:
            json.dump({"ref": "main", "commit": "ba48d932f3d0", "build_s": 3501.8, "cuda_arch": "89"}, handle)

        def boom(*_a, **_k):
            raise AssertionError("build must not run")

        old_ik = ref_ikllamacpp.build
        ref_ikllamacpp.build = boom
        try:
            result = self.gcp.build_ikllamacpp_cached(
                "main", src=self.src,
                ls_remote=lambda cmd, check=False: (0, sha + "\trefs/heads/main\n"))
        finally:
            ref_ikllamacpp.build = old_ik
        self.assertTrue(result["cached"])
        self.assertEqual(result["build_s"], 0.0)
        self.assertEqual(result["commit"], "ba48d932f3d0")  # a cache hit keeps the build record

    def test_run_ikllamacpp_shares_the_shards_and_the_wikitext_cache(self):
        seen = {}

        def fake_main(job, deps=None, prompts_dir=None):
            seen["deps"] = deps
            seen["work"] = ref_ikllamacpp.WORK
            return {"engine": "ik_llama.cpp", "ok": True, "build": {"ref": job.get("ik_ref")}}

        old_main, old_build = ref_ikllamacpp.main, self.gcp.build_ikllamacpp_cached
        old_work, old_src = ref_ikllamacpp.WORK, ref_ikllamacpp.SRC
        ref_ikllamacpp.main = fake_main
        self.gcp.build_ikllamacpp_cached = lambda ref="main": {"ref": ref, "build_s": 0.0, "cached": True}
        try:
            result = self.gcp.run_ikllamacpp({"job": "ref-ikllamacpp"})
        finally:
            ref_ikllamacpp.main, self.gcp.build_ikllamacpp_cached = old_main, old_build
            ref_ikllamacpp.WORK, ref_ikllamacpp.SRC = old_work, old_src
        self.assertTrue(result["ok"])
        self.assertEqual(seen["work"], self.gcp.MODELS)  # the GGUF shards of the llama.cpp run
        self.assertEqual(seen["deps"]["download"], self.gcp.download_cached)
        self.assertEqual(seen["deps"]["wikitext"], self.gcp.wikitext_cached)


if __name__ == "__main__":
    unittest.main()
