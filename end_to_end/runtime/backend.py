from __future__ import annotations
import ctypes as ct
import re
import time
from pathlib import Path
import numpy as np
from .profile import measure

F = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
U = np.ctypeslib.ndpointer(dtype=np.uint64, flags=("C_CONTIGUOUS", "ALIGNED"))


class Groups:
    profile = None

    def attend(self, query, cache):
        if query.shape != (2 * cache.k.shape[0], 1, 128):
            raise ValueError("Expected exactly two 128-wide Q heads per KV group, one token")
        out = np.empty(query.shape, dtype=np.float32, order='C')
        for group in range(cache.k.shape[0]):
            with measure(self.profile, "gqa.pack"):
                q = np.ascontiguousarray(query[2*group:2*group+2])
                k, v, s = cache.packed(group)
            self.run(q, k, v, s, cache.length, cache.mode, out[2*group:2*group+2])
        return out


class Native(Groups):
    """C++ execution of the HLS source, not a hardware timing model."""
    def __init__(self, path, profile=None):
        lib = ct.CDLL(str(Path(path).resolve()))
        self.lib = lib
        self.profile = profile
        self.kernel = lib.qwen3_gqa2
        self.kernel.argtypes = [F, U, U, U, ct.c_int, ct.c_int, F]
        self.kernel.restype = None

    def run(self, q, k, v, scale, length, mode, out):
        with measure(self.profile, "gqa.native_call"):
            self.kernel(q, k, v, scale, length, mode, out)


def regs(path):
    raw = Path(path).read_text(encoding="utf-8")
    values = {}
    for key, value in re.findall(r"(?:\b|_)ADDR_(\w+?)_DATA\s+(0x[0-9a-fA-F]+)\b", raw):
        key = key.lower()
        if key in values and values[key] != int(value, 16):
            raise ValueError(f"Conflicting addresses for {key}")
        values[key] = int(value, 16)
    needed = {"q", "k", "v", "s", "context_length", "mode"}
    if not needed <= values.keys() or not ({"out", "out_r"} & values.keys()):
        raise ValueError("Register header does not describe qwen3_gqa2")
    values["output"] = values.get("out", values.get("out_r"))
    return values


class Pynq(Groups):
    """Board transport; requires the separately built KV260 .bit/.hwh."""
    def __init__(self, overlay, reg_header, instance, timeout=2.0, profile=None):
        from pynq import Overlay, allocate
        bit = Path(overlay).resolve()
        if not bit.is_file() or not bit.with_suffix(".hwh").is_file():
            raise ValueError("Overlay requires both .bit and matching .hwh metadata")
        self.reg = regs(reg_header)
        self.overlay = Overlay(str(bit))
        self.ip = getattr(self.overlay, instance)
        self.timeout = timeout
        self.profile = profile
        self.q = allocate(shape=(256,), dtype=np.float32)
        self.out = allocate(shape=(256,), dtype=np.float32)
        self.k = allocate(shape=(16384,), dtype=np.uint64)
        self.v = allocate(shape=(16384,), dtype=np.uint64)
        self.s = allocate(shape=(512,), dtype=np.uint64)
        for name, buf in (("q", self.q), ("k", self.k), ("v", self.v),
                          ("s", self.s), ("output", self.out)):
            address = int(buf.device_address)
            self.ip.write(self.reg[name], address & 0xffffffff)
            self.ip.write(self.reg[name] + 4, address >> 32)

    def run(self, q, k, v, s, length, mode, out):
        if not 1 <= length <= 512 or mode not in (0, 1, 2):
            raise ValueError("Invalid hardware transaction")
        inputs = ((self.q, q), (self.k, k), (self.v, v), (self.s, s))
        with measure(self.profile, "gqa.copy_inputs"):
            for memory, source in inputs:
                memory[:source.size] = source.reshape(-1)
        with measure(self.profile, "gqa.sync_inputs"):
            for memory, _ in inputs:
                memory.sync_to_device()
        with measure(self.profile, "gqa.program"):
            self.ip.write(self.reg["context_length"], length)
            self.ip.write(self.reg["mode"], mode)
            self.ip.read(0)  # clear previous AP_DONE if set
        with measure(self.profile, "gqa.start_and_wait"):
            self.ip.write(0, 1)
            stop = time.monotonic() + self.timeout
            while not (self.ip.read(0) & 2):
                if time.monotonic() >= stop:
                    raise RuntimeError("qwen3_gqa2 AP_DONE timed out; do not reuse buffers until reset")
        with measure(self.profile, "gqa.read_output"):
            self.out.sync_from_device()
            np.copyto(out.reshape(-1), self.out)
