"""Build layer-0 Qwen3-0.6B GQA fixtures from official BF16 weights.

Synthetic token IDs; FP32 projections/norm/RoPE. Only small HTTP ranges are
fetched (no full checkpoint, tokenizer or execution of downloaded code).
"""
import argparse
import json
import re
import struct
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}"
MAX_RANGE = 8 * 1024 * 1024


def read_range(offset, size):
    if not 0 < size <= MAX_RANGE:
        raise ValueError("Unexpectedly large tensor slice")
    end = offset + size - 1
    req = Request(f"{BASE}/model.safetensors?download=true&slice={offset}",
                  headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=45) as response:
        if (response.status != 206 or not re.fullmatch(
                rf"bytes {offset}-{end}/\d+", response.headers.get("Content-Range", ""))):
            raise ValueError(f"Server did not honor range {offset}-{end}; no full download attempted")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f"Short or malformed range at {offset}")
    return data


def fetch_inputs():
    with urlopen(f"{BASE}/config.json", timeout=30) as response:
        cfg = json.load(response)
    if (cfg["model_type"], cfg["hidden_size"], cfg["head_dim"],
            cfg["num_attention_heads"], cfg["num_key_value_heads"]) != ("qwen3", 1024, 128, 16, 8):
        raise ValueError("Unexpected model structure")
    header_size, = struct.unpack("<Q", read_range(0, 8))
    header = json.loads(read_range(8, header_size))
    payload = 8 + header_size

    def fetch(name, rows=None):
        info = header[name]
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        if info["dtype"] != "BF16" or end - start != 2 * int(np.prod(shape)):
            raise ValueError(f"Unexpected dtype/shape for {name}")
        if rows is not None:
            if len(shape) != 2 or not 0 < rows <= shape[0]:
                raise ValueError(f"Unexpected row limit for {name}")
            shape = (rows, shape[1])
        bits = np.frombuffer(read_range(payload + start, 2 * int(np.prod(shape))), dtype="<u2")
        return (bits.astype(np.uint32) << 16).view(np.float32).reshape(shape)

    prefix = "model.layers.0."
    weights = {"embed": fetch("model.embed_tokens.weight", rows=512),
               "rms": fetch(prefix + "input_layernorm.weight")}
    for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
        weights[name] = fetch(prefix + f"self_attn.{name}.weight")
    return cfg, weights


def rms_norm(x, w, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + np.concatenate((-x[..., half:], x[..., :half]), axis=-1) * sin


def compute_qkv(cfg, w, token_ids):
    hd = cfg["head_dim"]
    eps = np.float32(cfg["rms_norm_eps"])
    length = token_ids.size
    x = rms_norm(w["embed"][token_ids], w["rms"], eps)
    q, k, v = ((x @ w[f"{name}_proj"].T).reshape(length, -1, hd) for name in "qkv")
    q = rms_norm(q, w["q_norm"], eps)
    k = rms_norm(k, w["k_norm"], eps)
    inv_freq = np.float32(cfg["rope_theta"]) ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)
    angles = np.arange(length, dtype=np.float32)[:, None] * inv_freq
    theta = np.concatenate((angles, angles), axis=-1)[:, None, :]
    cos, sin = np.cos(theta), np.sin(theta)
    return rotate(q, cos, sin), rotate(k, cos, sin), v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path, help="new directory for generated data")
    p.add_argument("--lengths", type=int, nargs="+", default=[17, 64, 512])
    args = p.parse_args()
    lengths = sorted(set(args.lengths))
    if not 1 <= lengths[0] <= lengths[-1] <= 512:
        p.error("Lengths must be in [1, 512]")
    if args.output_dir.exists():
        p.error("Choose a fresh output directory")
    cfg, weights = fetch_inputs()
    ids = np.random.default_rng(20261204).integers(0, 512, size=lengths[-1])
    q, k, v = compute_qkv(cfg, weights, ids)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for length in lengths:
        out = args.output_dir / f"layer0_l{length}.npz"
        np.savez(out, query=q[length-1], key=k[:length].transpose(1, 0, 2),
                 value=v[:length].transpose(1, 0, 2))
        print(f"{out.name}: Q {q[length-1].shape}, KV {k[:length].transpose(1, 0, 2).shape}")
    (args.output_dir / "provenance.json").write_text(json.dumps({
        "model": MODEL, "revision": REV, "layer": 0, "dtype": "FP32 from BF16 weights",
        "token_source": "seeded synthetic IDs (not natural text)",
        "token_ids": ids.tolist(), "current_token_included": True,
        "position_start": 0, "lengths": lengths}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
