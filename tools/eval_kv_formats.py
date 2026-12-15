"""Run software-only storage-format ablations on Qwen3 GQA captures."""
import argparse
import csv
from pathlib import Path

import numpy as np

# Per historical position, for one shared K/V head at D=128.
FORMATS = {
    "BF16_KV": (0, 0),
    "INT8_KV": (128, 128),
    "BF16K_INT8V": (0, 128),
    "INT8K_BF16V": (128, 0),
    "INT8K32_INT8V": (32, 128),
    "INT8K_INT8V32": (128, 32),
    "INT8K32_INT8V32": (32, 32),
}


def reconstruct(x, group_size):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not group_size:
        bits = x.view(np.uint32)
        rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        return rounded.view(np.float32)
    groups = x.reshape(x.shape[0], -1, group_size)
    scale = np.max(np.abs(groups), axis=-1, keepdims=True) / np.float32(127)
    scale[scale == 0] = 1
    scaled = groups / scale
    quantized = np.copysign(np.floor(np.abs(scaled).astype(np.float64) + 0.5), scaled)
    return (np.clip(quantized, -127, 127).astype(np.float32) * scale).reshape(x.shape)


def attention(q, k, v):
    scores = q.astype(np.float64) @ k.astype(np.float64).T / np.sqrt(q.shape[-1])
    weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v.astype(np.float64)


def evaluate(file):
    with np.load(file, allow_pickle=False) as source:
        q, keys, values = (source[n] for n in ("query", "key", "value"))
    num_kv, length, dim = keys.shape
    if q.shape != (2 * num_kv, 128) or dim != 128 or values.shape != keys.shape:
        raise ValueError("Expected D=128, 2 Q heads for each KV head")
    for i in range(num_kv):
        actual_q = q[2*i:2*i+2]
        ref = attention(actual_q, keys[i], values[i])
        for name, (gk, gv) in FORMATS.items():
            out = attention(actual_q, reconstruct(keys[i], gk), reconstruct(values[i], gv))
            # Scales are FP32. Hardware packing, metadata and bus padding excluded.
            nbytes = sum(2 * dim if not g else dim + 4 * (dim // g) for g in (gk, gv))
            err = out - ref
            ref_norm = np.linalg.norm(ref)
            yield [file.name, length, i, name, nbytes, np.max(np.abs(err)),
                   np.sqrt(np.mean(err * err)), np.linalg.norm(err) / ref_norm if ref_norm else ""]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("captures", type=Path, nargs="+")
    args = p.parse_args()
    rows = [row for f in args.captures for row in evaluate(f)]
    with args.output.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["fixture", "context", "kv_head", "format", "logical_bytes_per_position",
                         "max_abs", "rmse", "relative_l2"])
        writer.writerows(rows)
    for name in FORMATS:
        sub = [r for r in rows if r[3] == name]
        print(f"{name}: {sub[0][4]} B/token, worst max_abs={max(r[5] for r in sub):.6g}, "
              f"mean RMSE={np.mean([r[6] for r in sub]):.6g}")


if __name__ == "__main__":
    main()
