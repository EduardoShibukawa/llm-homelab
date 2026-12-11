"""S5a diagnostic capture: reference MoE routing for ALL 40 layers on P2.

Reuses the S2 capture machinery (monkeypatches) from
docs/tasks/TASK-002-artifacts/capture_blocks_v2.py, but expands
`full_layers` to every decoder layer and writes to /tmp/s5a-ref-all
(NOT to the official dumps).
"""

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

CAPTURE = Path("/Users/shibuka/Projetos/llm-homelab/docs/tasks/TASK-002-artifacts")
CLEAN_DIR = Path("/tmp/mtplx-clean-v2")
PACK = Path(os.path.expanduser("~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Bare-Speed"))
OUT = Path("/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/0c176275-fbc1-4d93-aa08-958655c009e5/scratchpad/ref-p1")

sys.argv = [sys.argv[0]]
sys.path.insert(0, str(CAPTURE))
sys.path.insert(0, str(CLEAN_DIR))

import capture_blocks_v2 as cap  # noqa: E402
import mlx.core as mx  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids = np.load(os.path.expanduser("~/.cache/llm-homelab/dumps/v2/P1/ids.npy")).tolist()
    print(f"P2 ids: {len(ids)} tokens", flush=True)

    from mtplx.runtime import load

    runtime = load(str(PACK), mtp=False)
    model = runtime.model
    text_model = model.language_model.model
    cap.install_patches(text_model)

    cap.capture_ctx.begin("P1x")
    cache = model.make_cache()
    started = time.monotonic()
    logits = cap.manual_forward(
        model,
        ids,
        cache,
        pass_name="prefill",
        full_layers=set(range(40)),
        all_layer_io=True,
        selected_outputs=set(),
    )
    mx.eval(logits)
    print(f"forward seconds={time.monotonic() - started:.1f}", flush=True)
    for key, value in cap.capture_ctx.captures.items():
        np.save(OUT / f"{key}.npy", np.asarray(value))
    print(f"saved {len(cap.capture_ctx.captures)} tensors to {OUT}", flush=True)
    print("PROBE_REF_ALL_LAYERS_OK")


if __name__ == "__main__":
    main()