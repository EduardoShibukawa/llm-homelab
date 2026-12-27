#!/usr/bin/env python3
"""Generate deterministic decode/prefill prompts.

The prompts are synthetic but varied enough to avoid degenerate repetition in
greedy decoding. Token counts are approximate (about four characters per
English token); the exact tokenizer count is recorded by decode_bench.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SENTENCES = [
    "A local inference engine moves weights from unified memory to the GPU and returns tokens as a stream.",
    "Decode throughput is bounded by memory bandwidth, while prefill throughput is bounded by compute and kernel launch overhead.",
    "Sparse attention keeps a compact index of blocks and gathers only the blocks selected for the current query.",
    "A recurrent state cache lets a linear attention layer continue a conversation without replaying the whole prefix.",
    "Speculative decoding proposes several tokens and verifies them against the target distribution before accepting a prefix.",
    "Quantized matrix multiplication packs four-bit weights and scales them per group before the dot product.",
    "A prefix cache reuses the key and value blocks of a shared system prompt across independent requests.",
    "The scheduler admits requests under a memory guard and chunks long prefills so that decode keeps making progress.",
    "Tool calls are ordinary tokens until the parser recognizes a complete JSON object and hands it to the runtime.",
    "A deterministic sampler with a fixed seed makes two runs comparable even when the model is not bit exact.",
    "Thermal pressure limits sustained throughput, so each measurement records the machine state alongside the result.",
    "A mixture of experts routes each token to a small set of experts and multiplies only the selected rows.",
    "The chat encoder turns messages, tools, and reasoning levels into the exact token sequence expected by the model.",
    "Every performance claim needs a protocol: fixed prompt, fixed output length, fresh server, and client-side timing.",
]

# The Qwen tokenizer produces about 5.3 characters per token on this text;
# the exact count is recorded by decode_bench.py.
CHARS_PER_TOKEN = 5.3

TARGETS = {
    "decode_1k.txt": 1024,
    "prefill_8k.txt": 8192,
    "prefill_32k.txt": 32768,
}


def build(target_tokens: int) -> str:
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    parts: list[str] = []
    size = 0
    i = 0
    while size < target_chars:
        sentence = SENTENCES[i % len(SENTENCES)]
        parts.append(sentence)
        size += len(sentence) + 1
        i += 1
    text = "\n".join(parts)
    return text[:target_chars].rsplit(" ", 1)[0] + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, tokens in TARGETS.items():
        path = out / name
        path.write_text(build(tokens), encoding="utf-8")
        print(f"{path} ~{tokens} tokens, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
