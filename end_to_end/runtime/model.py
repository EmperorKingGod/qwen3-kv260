from __future__ import annotations

from collections import OrderedDict
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODES = {"fp32": -1, "bf16": 0, "int8": 1, "bf16k-int8v": 2}
MAX_CONTEXT = 512


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    eos_ids: tuple[int, ...] = (151645,)
    max_position_embeddings: int = 40960

    @classmethod
    def from_dir(cls, directory):
        raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if (raw.get("model_type") != "qwen3" or raw.get("attention_bias")
                or raw.get("rope_scaling") or raw.get("use_sliding_window")
                or raw.get("hidden_act") != "silu"):
            raise ValueError("Only standard, full-attention Qwen3 checkpoints are supported")
        fields = {n: raw[n] for n in cls.__dataclass_fields__ if n != "eos_ids"}
        path = directory / "generation_config.json"
        generation = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        eos = generation.get("eos_token_id", raw.get("eos_token_id"))
        return cls(**fields, eos_ids=tuple(eos if isinstance(eos, list) else [eos]))


class Weights:
    """Read BF16/F32/F16 SafeTensors without executing checkpoint code."""

    def __init__(self, path, cache_mib=2560):
        if sys.byteorder != "little":
            raise ValueError("Little-endian platform required")
        with path.open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            if not 1 < n < 16 * 1024 * 1024:
                raise ValueError("Invalid SafeTensors header size")
            self.header = json.loads(f.read(n))
        self.payload = 8 + n
        self.raw = np.memmap(path, mode="r", dtype=np.uint8)
        if cache_mib < 0:
            raise ValueError("Weight cache budget cannot be negative")
        self.limit = cache_mib * 2**20
        self.used = 0
        self.cache = OrderedDict()

    def __contains__(self, name):
        return name in self.header

    def _mapped(self, name, shape):
        item = self.header[name]
        if tuple(item["shape"]) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {item['shape']}")
        a, b = item["data_offsets"]
        try:
            dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[item["dtype"]]
        except KeyError:
            raise ValueError(f"{name}: unsupported tensor dtype {item['dtype']}") from None
        dt = np.dtype(dtype)
        if not (0 <= a < b <= self.raw.size - self.payload and b-a == math.prod(shape)*dt.itemsize):
            raise ValueError(f"{name}: invalid tensor range")
        return self.raw[self.payload+a:self.payload+b].view(dt).reshape(shape), item["dtype"]

    @staticmethod
    def _fp(data, dtype):
        return (data.astype(np.uint32) << 16).view(np.float32) \
            if dtype == "BF16" else data.astype(np.float32, copy=False)

    def get(self, name, shape):
        if name in self.cache:
            self.cache.move_to_end(name)
            item = self.cache[name]
            if item.shape != shape:
                raise ValueError(f"{name}: invalid reuse shape")
            return item
        raw, dt = self._mapped(name, shape)
        item = self._fp(raw, dt)
        if item.nbytes <= self.limit:
            while self.cache and self.used + item.nbytes > self.limit:
                self.used -= self.cache.popitem(last=False)[1].nbytes
            self.cache[name] = item
            self.used += item.nbytes
        return item

    def embeddings(self, name, shape, ids):
        if math.prod(shape)*4 <= self.limit // 2:
            return self.get(name, shape)[ids]
        raw, dt = self._mapped(name, shape)
        return self._fp(raw[ids], dt)

    def logits(self, name, shape, vector):
        if math.prod(shape)*4 <= self.limit // 2:
            return self.get(name, shape) @ vector
        raw, dt = self._mapped(name, shape)
        out = np.empty(shape[0], dtype=np.float32)
        for start in range(0, shape[0], 4096):
            end = min(start+4096, shape[0])
            out[start:end] = self._fp(raw[start:end], dt) @ vector
        return out


def bf16_encode(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_decode(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def int8_encode(x):
    raw = np.max(np.abs(x), axis=-1)
    s = raw / np.float32(127.)
    s = np.where(s != 0, s, np.where(raw != 0, raw, 1)).astype(np.float32)
    x = (x / s[..., None]).astype(np.float64)
    code = np.copysign(np.floor(np.abs(x) + 0.5), x)
    return np.clip(code, -127, 127).astype(np.int8), s


class LayerCache:
    def __init__(self, heads, length, dim, mode):
        self.mode = mode
        self.length = 0
        self.k8, self.v8 = (mode == 1, mode in (1, 2))
        shape = (heads, length, dim)
        self.k = np.empty(shape, dtype=np.float32 if mode == -1 else np.int8 if self.k8 else np.uint16)
        self.v = np.empty(shape, dtype=np.float32 if mode == -1 else np.int8 if self.v8 else np.uint16)
        self.ks = np.empty(shape[:2], dtype=np.float32) if self.k8 else None
        self.vs = np.empty(shape[:2], dtype=np.float32) if self.v8 else None

    def append(self, k, v):
        n = k.shape[1]
        start, stop = self.length, self.length + n
        if stop > self.k.shape[1] or k.shape != v.shape or k.shape[0] != self.k.shape[0]:
            raise ValueError("Invalid KV append or cache capacity exceeded")
        for src, dst, scales in ((k, self.k, self.ks), (v, self.v, self.vs)):
            if scales is None:
                dst[:, start:stop] = src if self.mode == -1 else bf16_encode(src)
            else:
                dst[:, start:stop], scales[:, start:stop] = int8_encode(src)
        self.length = stop

    def dense(self):
        n = self.length
        outputs = []
        for data, scales in ((self.k, self.ks), (self.v, self.vs)):
            data = data[:, :n]
            outputs.append(data if self.mode == -1 else
                           data.astype(np.float32) * scales[:, :n, None]
                           if scales is not None else bf16_decode(data))
        return outputs

    def packed(self, group):
        if self.mode < 0:
            raise ValueError("FPGA ABI does not support FP32 cache")
        n = self.length
        k, v = (np.ascontiguousarray(x[group, :n]).view(np.uint64).reshape(-1)
                for x in (self.k, self.v))
        if self.mode == 0:
            scales = np.zeros(1, dtype=np.uint64)
        elif self.mode == 1:
            low = self.ks[group, :n].view(np.uint32).astype(np.uint64)
            high = self.vs[group, :n].view(np.uint32).astype(np.uint64)
            scales = low | (high << 32)
        else:
            packed32 = np.zeros(n + n % 2, dtype=np.uint32)
            packed32[:n] = self.vs[group, :n].view(np.uint32)
            scales = packed32.view(np.uint64)
        return k, v, scales


def rms(x, w, eps):
    return x * np.reciprocal(np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + np.float32(eps))) * w


def attention(q, k, v, past, groups):
    # q [Hq,T,D]; k/v [Hkv,L,D]. Query masks use absolute positions.
    if q.shape[0] != groups * k.shape[0] or past + q.shape[1] != k.shape[1]:
        raise ValueError("Invalid GQA shapes or causal positions")
    index = np.arange(q.shape[0]) // groups
    scores = (q @ k[index].transpose(0, 2, 1)) * np.float32(q.shape[-1]**-0.5)
    if q.shape[1] > 1:
        mask = np.arange(k.shape[1])[None, :] > (past + np.arange(q.shape[1]))[:, None]
        scores = np.where(mask[None], -np.inf, scores)
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return scores @ v[index]


class Qwen:
    def __init__(self, config, weights, mode="bf16k-int8v", capacity=512, backend=None, linear=None, offload_prefill=False):
        self.c, self.w, self.backend, self.linear = config, weights, backend, linear
        if config.num_attention_heads % config.num_key_value_heads or config.head_dim % 8:
            raise ValueError("Invalid GQA configuration")
        self.groups = config.num_attention_heads // config.num_key_value_heads
        self.offload_prefill = offload_prefill
        if offload_prefill and backend is None:
            raise ValueError('Offloaded prefill requires a hardware-compatible backend')
        self.mode = MODES[mode]
        self.capacity = capacity
        if not 1 <= capacity <= min(MAX_CONTEXT, config.max_position_embeddings):
            raise ValueError(f"context capacity must be in [1, {MAX_CONTEXT}]")
        if backend and (self.mode < 0 or self.groups != 2 or self.c.head_dim != 128):
            raise ValueError("Hardware-compatible backends require D=128 and two Q heads per KV head")
        inv = np.float32(config.rope_theta) ** (-np.arange(0, config.head_dim, 2, dtype=np.float32)
                                                / config.head_dim)
        angle = np.arange(capacity, dtype=np.float32)[:, None] * inv[None, :]
        angle = np.concatenate((angle, angle), axis=-1)
        self.cos, self.sin = np.cos(angle), np.sin(angle)
        self.reset()

    def reset(self):
        self.position = 0
        self.caches = [LayerCache(self.c.num_key_value_heads, self.capacity, self.c.head_dim, self.mode)
                       for _ in range(self.c.num_hidden_layers)]

    def rope(self, x, start):
        stop = start + x.shape[0]
        a, b = np.split(x, 2, axis=-1)
        return x*self.cos[start:stop, None] + np.concatenate((-b, a), axis=-1)*self.sin[start:stop, None]

    def prefill(self, tokens):
        if self.position:
            raise ValueError("prefill requires reset; use decode for a continuation")
        return self._forward(tokens, False)

    def decode(self, token):
        if not self.position:
            raise ValueError("decode requires a completed prefill")
        return self._forward([token], True)

    def _forward(self, tokens, dispatch):
        c, w = self.c, self.w
        h, f, d = c.hidden_size, c.intermediate_size, c.head_dim
        heads, kv = c.num_attention_heads, c.num_key_value_heads
        ids = np.asarray(tokens)
        start = self.position
        if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "ui" or np.any(ids < 0) or np.any(ids >= c.vocab_size):
            raise ValueError("Invalid batch-one token IDs")
        if start + ids.size > self.capacity:
            raise ValueError("Prompt/decode would exceed cache capacity")
        table = "model.embed_tokens.weight"
        shape = (c.vocab_size, h)
        x = w.embeddings(table, shape, ids)
        def multiply(name, shape, vector):
            if self.linear:
                return self.linear.linear(name, shape, vector, decode=dispatch or self.offload_prefill)
            return vector @ w.get(name, shape).T

        for layer, cache in enumerate(self.caches):
            p = f"model.layers.{layer}."
            get = lambda suffix, shape: w.get(p + suffix, shape)
            y = rms(x, get("input_layernorm.weight", (h,)), c.rms_norm_eps)
            q = multiply(p+"self_attn.q_proj.weight", (heads*d, h), y).reshape(-1, heads, d)
            k = multiply(p+"self_attn.k_proj.weight", (kv*d, h), y).reshape(-1, kv, d)
            v = multiply(p+"self_attn.v_proj.weight", (kv*d, h), y).reshape(-1, kv, d)
            q = self.rope(rms(q, get("self_attn.q_norm.weight", (d,)), c.rms_norm_eps), start).transpose(1, 0, 2)
            k = self.rope(rms(k, get("self_attn.k_norm.weight", (d,)), c.rms_norm_eps), start).transpose(1, 0, 2)
            v = v.transpose(1, 0, 2)
            if self.offload_prefill and not dispatch:
                # Functional hardware prefill: replay the causal triangle as single-query
                # transactions. This is deliberately not a dedicated prefill GEMM design.
                outputs = []
                for t in range(q.shape[1]):
                    cache.append(k[:,t:t+1], v[:,t:t+1])
                    outputs.append(self.backend.attend(q[:,t:t+1], cache))
                o = np.concatenate(outputs, axis=1)
            else:
                cache.append(k, v)
                if dispatch and self.backend:
                    o = self.backend.attend(q, cache)
                elif not dispatch:
                    # Default prefill stays floating point, encodings feed subsequent decode.
                    o = attention(q, k, v, start, self.groups)
                else:
                    o = attention(q, *cache.dense(), start, self.groups)
            x = x + multiply(
                p+"self_attn.o_proj.weight", (h, heads*d),
                o.transpose(1, 0, 2).reshape(-1, heads*d))
            y = rms(x, get("post_attention_layernorm.weight", (h,)), c.rms_norm_eps)
            gate = multiply(p+"mlp.gate_proj.weight", (f, h), y)
            up = multiply(p+"mlp.up_proj.weight", (f, h), y)
            silu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
            x = x + multiply(p+"mlp.down_proj.weight", (h, f), silu * up)
        self.position = start + ids.size
        out = rms(x[-1], w.get("model.norm.weight", (h,)), c.rms_norm_eps)
        if self.linear:
            return self.linear.linear("lm_head.weight", shape, out, decode=dispatch or self.offload_prefill)
        return w.logits("lm_head.weight" if "lm_head.weight" in w else table, shape, out)

    def generate_ids(self, ids, maximum):
        if not isinstance(maximum, int) or maximum < 1:
            raise ValueError("max_new_tokens must be positive")
        ids = list(ids)
        if len(ids) + maximum - 1 > self.capacity:
            raise ValueError("Prompt/decode would exceed cache capacity")
        self.reset()
        logits = self.prefill(ids)
        for step in range(maximum):
            i = int(np.argmax(logits))
            if i in self.c.eos_ids:
                break
            yield i
            if step + 1 < maximum:
                logits = self.decode(i)
