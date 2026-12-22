"""Entry point of a measurement job inside the Colab runtime.

`scripts/colab/run.sh` uploads two files and runs this script with `colab exec`:

  /content/llmh_src.tgz   `git archive` of engine/ and scripts/ at the tested ref
  /content/llmh_job.json  {"job": "probe" | "ref-strata" | "ref-llamacpp", "sha": ..., "ref": ...}

It unpacks the archive, runs the job's `main(job)` and writes the job's result to
/content/llmh_result.json, plus one `LLMH_COLAB_RESULT {json}` line on stdout. The
result is written on every exit path, with `ok: false` and `error` on a failure.
The `tests` job (CUDA crate tests) keeps its own entry, validate_cuda.py.
"""

import importlib
import json
import os
import sys
import tarfile
import time

CONTENT = "/content"
SRC_TGZ = os.path.join(CONTENT, "llmh_src.tgz")
JOB_JSON = os.path.join(CONTENT, "llmh_job.json")
WORKDIR = os.path.join(CONTENT, "llmh")
RESULT = os.path.join(CONTENT, "llmh_result.json")

# job name -> module under scripts/colab
JOBS = {"probe": "probe", "ref-strata": "ref_strata", "ref-llamacpp": "ref_llamacpp"}


def unpack(src, dest):
    import shutil

    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    with tarfile.open(src) as archive:
        try:
            archive.extractall(dest, filter="data")
        except TypeError:  # Python without the `filter` parameter
            archive.extractall(dest)


def run_job(job, workdir):
    name = job.get("job")
    if name not in JOBS:
        raise ValueError(f"unknown job {name!r}; expected one of {sorted(JOBS)}")
    sys.path.insert(0, os.path.join(workdir, "scripts", "colab"))
    try:
        module = importlib.import_module(JOBS[name])
    except ModuleNotFoundError as error:
        raise RuntimeError(f"job {name!r} is not implemented at this ref ({error})") from error
    return module.main(job)


def main(src=SRC_TGZ, job_path=JOB_JSON, workdir=WORKDIR, result_path=RESULT):
    started = time.time()
    job = {}
    result = {"ok": False}
    try:
        with open(job_path) as handle:
            job = json.load(handle)
        result.update({"job": job.get("job"), "sha": job.get("sha"), "ref": job.get("ref")})
        unpack(src, workdir)
        result.update(run_job(job, workdir))
    except Exception as error:  # the result is written even when the job fails
        result["ok"] = False
        result["error"] = f"{type(error).__name__}: {error}"
    result["duration_s"] = round(time.time() - started, 1)
    with open(result_path, "w") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print("LLMH_COLAB_RESULT " + json.dumps(result, separators=(",", ":"), sort_keys=True), flush=True)
    return result


if __name__ == "__main__":
    main()
