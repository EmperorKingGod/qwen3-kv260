"""Compare per-call staging with DDR-resident weights on one real W8 matrix."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from runtime.backend import Pynq
from runtime.linear import PynqGemv, W8
from runtime.profile import Profile
from .decode_profile import timings


def compare(gemv, w, scales, warmup, repeats):
    blocks = [(w[i:i + 256], scales[i:i + 256]) for i in range(0, w.shape[0], 256)]
    start = perf_counter_ns()
    resident = [gemv.stage_weights(*block) for block in blocks]
    setup_ms = (perf_counter_ns() - start) / 1e6
    x = np.random.default_rng(42).standard_normal(w.shape[1], dtype=np.float32) * np.float32(0.25)
    reference = (w.astype(np.float64) @ x.astype(np.float64)) * scales

    samples = {"staged": [], "resident": []}
    profiles = {name: Profile() for name in samples}
    for i in range(warmup + repeats):
        outputs = {}
        order = ("staged", "resident") if i % 2 == 0 else ("resident", "staged")
        for mode in order:
            gemv.profile = profiles[mode] if i >= warmup else None
            start = perf_counter_ns()
            if mode == "resident":
                out = np.concatenate([gemv.run_resident(x, block) for block in resident])
            else:
                out = np.concatenate([gemv(x, *block) for block in blocks])
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            outputs[mode] = out
            if i >= warmup:
                samples[mode].append(elapsed_ms)
        np.testing.assert_array_equal(outputs["resident"], outputs["staged"])
        np.testing.assert_allclose(outputs["staged"], reference, atol=3e-4, rtol=1e-5)
    gemv.profile = None

    payload = w.nbytes + scales.nbytes
    return {"matrix_shape": list(w.shape), "gemv_calls_per_matrix": len(blocks),
            "warmup": warmup, "weight_payload_bytes_per_matrix": {"staged": payload, "resident": 0},
            "resident_setup": {"ms": setup_ms, "weight_payload_bytes": payload},
            "outputs_identical": True, "cpu_reference_max_abs": float(np.max(np.abs(outputs["staged"] - reference))),
            "variants": {mode: {**timings(values), "stages": profiles[mode].report()}
                         for mode, values in samples.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlay-dir", type=Path, default=Path("build/board_integrated"))
    p.add_argument("--w8-dir", type=Path, default=Path("models/qwen3-w8"))
    p.add_argument("--matrix", default="model.layers.0.self_attn.q_proj.weight")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--json-out", type=Path)
    a = p.parse_args()
    if a.warmup < 0 or a.repeats < 1:
        p.error("warmup must be >= 0 and repeats >= 1")
    weights = W8(a.w8_dir)
    if a.matrix not in weights.table["matrices"]:
        p.error(f"matrix not found in W8 manifest: {a.matrix}")
    w, scales = weights.matrix(a.matrix)
    path = a.overlay_dir
    attention = Pynq(path / "qacc.bit", path / "xqwen3_gqa2_hw.h", "qwen3_gqa2_0")
    gemv = PynqGemv(attention, path / "xqwen3_w8_gemv_hw.h", "qwen3_w8_gemv_0")
    result = {"backend": "kv260", "matrix": a.matrix, **compare(gemv, w, scales, a.warmup, a.repeats)}
    report = json.dumps(result, indent=2)
    if a.json_out:
        a.json_out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
