from __future__ import annotations

import ctypes as ct
import json
import time
from pathlib import Path
import numpy as np
from .profile import measure

F = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
I8 = np.ctypeslib.ndpointer(dtype=np.int8, flags=("C_CONTIGUOUS", "ALIGNED"))


class NativeGemv:
    def __init__(self, library, profile=None):
        self.library = ct.CDLL(str(Path(library).resolve()))
        self.profile = profile
        self.run = self.library.qwen3_w8_gemv
        self.run.argtypes = [F, I8, F, ct.c_int, ct.c_int, F]
        self.run.restype = None

    def __call__(self, x, w, scale):
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(len(scale), dtype=np.float32)
        with measure(self.profile, "gemv.native_call"):
            self.run(x, w, scale, len(scale), len(x), out)
        return out


class PynqGemv:
    def __init__(self, attention, register_header, instance, timeout=2.0, profile=None):
        # Both IPs must share the same preloaded overlay; never download a second bitstream here.
        import re
        from pynq import allocate
        raw = Path(register_header).read_text(encoding="utf-8")
        self.regs = {k.lower(): int(v, 16) for k, v in
                     re.findall(r"(?:\b|_)ADDR_(\w+?)_DATA\s+(0x[0-9a-fA-F]+)\b", raw)}
        self.ip = getattr(attention.overlay, instance)
        self.timeout = timeout
        self.profile = profile
        self.allocate = allocate
        self.x = allocate(shape=(4096,), dtype=np.float32)
        self.w = allocate(shape=(256*4096,), dtype=np.int8)
        self.scale = allocate(shape=(256,), dtype=np.float32)
        self.y = allocate(shape=(256,), dtype=np.float32)
        name_y = "y" if "y" in self.regs else "y_r"
        self._address("x", self.x)
        self._address(name_y, self.y)
        self.weight_addresses = None
        self.active_weights = None
        self.timed_out = False
        self._select_weights(self.w, self.scale)

    def _address(self, name, buf):
        addr = int(buf.device_address)
        self.ip.write(self.regs[name], addr & 0xffffffff)
        self.ip.write(self.regs[name] + 4, addr >> 32)

    def _select_weights(self, w, scale):
        addresses = (int(w.device_address), int(scale.device_address))
        if addresses != self.weight_addresses:
            self._address("w", w)
            self._address("scales", scale)
            self.weight_addresses = addresses
        self.active_weights = (w, scale)

    @staticmethod
    def _shape(w, scale):
        n, d = w.shape
        if not 1 <= n <= 256 or not 8 <= d <= 4096 or d % 8 or scale.shape != (n,):
            raise ValueError("Unsupported GEMV transaction")
        return n, d

    def stage_weights(self, w, scale):
        self._shape(w, scale)
        weight_buffer = self.allocate(shape=w.shape, dtype=np.int8)
        scale_buffer = self.allocate(shape=scale.shape, dtype=np.float32)
        weight_buffer[:] = w
        scale_buffer[:] = scale
        weight_buffer.sync_to_device()
        scale_buffer.sync_to_device()
        return weight_buffer, scale_buffer

    def __call__(self, x, w, scale):
        return self._invoke(x, w, scale, resident=False)

    def run_resident(self, x, weights):
        w, scale = weights
        return self._invoke(x, w, scale, resident=True)

    def _invoke(self, x, w, scale, resident):
        if self.timed_out:
            raise RuntimeError("Reset the GEMV IP and recreate its driver after timeout")
        n, d = self._shape(w, scale)
        if x.shape != (d,):
            raise ValueError("Unsupported GEMV activation shape")
        with measure(self.profile, "gemv.copy_activation"):
            self.x[:d] = x
        if not resident:
            with measure(self.profile, "gemv.copy_weights"):
                self.w[:n*d] = w.reshape(-1)
                self.scale[:n] = scale
            with measure(self.profile, "gemv.sync_weights"):
                self.w.sync_to_device()
                self.scale.sync_to_device()
        with measure(self.profile, "gemv.sync_activation"):
            self.x.sync_to_device()
        with measure(self.profile, "gemv.program"):
            buffers = (w, scale) if resident else (self.w, self.scale)
            self._select_weights(*buffers)
            self.ip.write(self.regs["rows"], n)
            self.ip.write(self.regs["cols"], d)
            self.ip.read(0)
        with measure(self.profile, "gemv.start_and_wait"):
            self.ip.write(0, 1)
            stop = time.monotonic() + self.timeout
            while not self.ip.read(0) & 2:
                if time.monotonic() >= stop:
                    self.timed_out = True
                    raise RuntimeError("qwen3_w8_gemv AP_DONE timed out; reset before continuing")
        with measure(self.profile, "gemv.read_output"):
            self.y.sync_from_device()
            return np.array(self.y[:n])


class W8:
    def __init__(self, directory, dispatch=None):
        self.directory = Path(directory)
        self.table = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.table.get("format") != "qwen3-w8-row-v1":
            raise ValueError("Not a Qwen3 W8 image")
        self.opened = {}
        self.dispatch = dispatch

    def matrix(self, name):
        shape = tuple(self.table["matrices"][name]["shape"])
        return self._get(name, shape)

    def _get(self, name, shape):
        if name not in self.opened:
            entry = self.table["matrices"][name]
            if tuple(entry["shape"]) != shape:
                raise ValueError("W8 matrix shape mismatch")
            indexes = [entry["weights"], entry["scale"]]
            if any(Path(n).name != n for n in indexes):
                raise ValueError("Image paths must be plain filenames")
            w = np.load(self.directory / indexes[0], mmap_mode="r", allow_pickle=False)
            s = np.load(self.directory / indexes[1], mmap_mode="r", allow_pickle=False)
            if w.shape != shape or s.shape != (shape[0],) or w.dtype != np.int8 or s.dtype != np.float32:
                raise ValueError("W8 data mismatch")
            self.opened[name] = w, s
        return self.opened[name]

    def linear(self, name, shape, vector, decode=False):
        w, s = self._get(name, shape)
        out = np.empty(vector.shape[:-1]+(shape[0],), dtype=np.float32)
        for i in range(0, shape[0], 256):
            q = w[i:i+256]
            scale = s[i:i+256]
            if decode and self.dispatch:
                if vector.ndim == 1:
                    out[i:i+len(q)] = self.dispatch(vector, q, scale)
                else:
                    for t, x in enumerate(vector):
                        out[t, i:i+len(q)] = self.dispatch(x, q, scale)
            else:
                out[..., i:i+len(q)] = (vector @ q.astype(np.float32).T) * scale
        return out
