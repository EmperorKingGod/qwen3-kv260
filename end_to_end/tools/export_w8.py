"""Export all Qwen3 projection and LM-head matrices as output-row symmetric INT8."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from runtime.model import Config, Weights, int8_encode


def export(model, dest):
    cfg = Config.from_dir(model)
    reader = Weights(model / "model.safetensors", 0)
    h, f, d = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    nq, nk = cfg.num_attention_heads, cfg.num_key_value_heads
    definitions = {"self_attn.q_proj.weight": (nq*d, h), "self_attn.k_proj.weight": (nk*d, h),
                   "self_attn.v_proj.weight": (nk*d, h), "self_attn.o_proj.weight": (h, nq*d),
                   "mlp.gate_proj.weight": (f, h), "mlp.up_proj.weight": (f, h),
                   "mlp.down_proj.weight": (h, f)}
    matrices = {}
    for i in range(cfg.num_hidden_layers):
        for k, v in definitions.items():
            name = f"model.layers.{i}.{k}"
            matrices[name] = (name, v)
    head = "lm_head.weight"
    matrices[head] = (head if head in reader else "model.embed_tokens.weight", (cfg.vocab_size, h))
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for j, (name, (source, shape)) in enumerate(matrices.items()):
        wraw, dtype = reader._mapped(source, shape)
        code, scale = f"{j:03d}_w.npy", f"{j:03d}_s.npy"
        w = np.lib.format.open_memmap(dest / code, "w+", dtype=np.int8, shape=shape)
        s = np.lib.format.open_memmap(dest / scale, "w+", dtype=np.float32, shape=(shape[0],))
        for a in range(0, shape[0], 256):
            b = min(a+256, shape[0])
            w[a:b], s[a:b] = int8_encode(reader._fp(wraw[a:b], dtype))
        w.flush(); s.flush()
        manifest[name] = {"weights": code, "scale": scale, "shape": shape}
    out = {"format": "qwen3-w8-row-v1", "matrices": manifest, "embedding_lookup": "original checkpoint"}
    (dest / "manifest.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print(f"Exported {len(manifest)} projection matrices including the LM head to {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    export(a.model, a.destination)
