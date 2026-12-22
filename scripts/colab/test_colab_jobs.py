"""Unit tests of the Colab measurement jobs, with the GPU, network and cargo faked.

Run: python3 -m unittest discover -s scripts/colab -p 'test_*.py'
"""

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_job  # noqa: E402
import common  # noqa: E402
import probe  # noqa: E402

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
        sys.modules.pop("ref_llamacpp", None)
        result = self._run({"job": "ref-llamacpp"}, {})
        self.assertIn("not implemented", result["error"])


if __name__ == "__main__":
    unittest.main()
