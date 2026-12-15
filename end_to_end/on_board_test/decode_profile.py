"""Measure one full Qwen3 Decode step repeatedly at each fixed context length."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from runtime.backend import Native, Pynq
from runtime.linear import NativeGemv, PynqGemv, W8
from runtime.model import Config, Qwen, Weights
from runtime.profile import Profile


def timings(samples):
    return {"samples": len(samples), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)), "samples_ms": samples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("native", "kv260"), required=True)
    p.add_argument("--model-dir", type=Path, default=Path("models/qwen3-0.6b"))
    p.add_argument("--w8-dir", type=Path, default=Path("models/qwen3-w8"))
    p.add_argument("--library", type=Path, default=Path("build/qwen3_fpga.dll"))
    p.add_argument("--overlay-dir", type=Path, default=Path("build/board_integrated"))
    p.add_argument("--contexts", type=int, nargs="+", default=[64, 256, 512])
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--kv-mode", choices=("bf16", "int8", "bf16k-int8v"), default="bf16k-int8v")
    p.add_argument("--json-out", type=Path)
    a = p.parse_args()
    if not all(2 <= n <= 512 for n in a.contexts) or a.warmup < 0 or a.repeats < 1:
        p.error("contexts must be in [2, 512], warmup >= 0 and repeats >= 1")

    if a.backend == "native":
        attention, gemv = Native(a.library), NativeGemv(a.library)
    else:
        path = a.overlay_dir
        attention = Pynq(path / "qacc.bit", path / "xqwen3_gqa2_hw.h", "qwen3_gqa2_0")
        gemv = PynqGemv(attention, path / "xqwen3_w8_gemv_hw.h", "qwen3_w8_gemv_0")
    config = Config.from_dir(a.model_dir)
    weights = Weights(a.model_dir / "model.safetensors", 768)
    model = Qwen(config, weights, a.kv_mode, max(a.contexts), attention, W8(a.w8_dir, gemv))
    tokens = np.random.default_rng(42).integers(0, min(10_000, config.vocab_size), max(a.contexts))

    results = []
    for context in a.contexts:
        attention.profile = gemv.profile = None
        model.reset()
        model.prefill(tokens[:context - 1])
        samples = []
        profile = Profile()
        reference = None
        for i in range(a.warmup + a.repeats):
            # Decode only appends one KV row. Reuse the fixed prefix and overwrite that row.
            model.position = context - 1
            for cache in model.caches:
                cache.length = context - 1
            if i == a.warmup:
                attention.profile = gemv.profile = profile
            start = perf_counter_ns()
            logits = model.decode(int(tokens[context - 1]))
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if not np.isfinite(logits).all():
                raise ValueError("Decode returned nonfinite logits")
            if reference is None:
                reference = logits
            else:
                np.testing.assert_array_equal(logits, reference)
            if i >= a.warmup:
                samples.append(elapsed_ms)
        results.append({"context_tokens": context, "argmax": int(logits.argmax()),
                        "decode": timings(samples), "stages": profile.report()})

    result = {"backend": a.backend, "kv_mode": a.kv_mode, "weight_mode": "w8",
              "warmup": a.warmup, "token_seed": 42,
              "environment": {"system": platform.system(), "machine": platform.machine(),
                              "python": platform.python_version(), "numpy": np.__version__,
                              "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS")},
              "contexts": results}
    report = json.dumps(result, indent=2)
    if a.json_out:
        a.json_out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
