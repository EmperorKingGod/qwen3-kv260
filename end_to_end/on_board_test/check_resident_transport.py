"""Check the resident-weight driver on a host using device buffers and MMIO backed by the C++ DLL."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from runtime.linear import NativeGemv, PynqGemv, W8
from .weight_resident_ab import compare


class Buffer:
    def __init__(self, shape, dtype, address):
        self.host = np.zeros(shape, dtype=dtype)
        self.device = np.empty_like(self.host)
        self.shape = self.host.shape
        self.device_address = address
        self.uploads = 0

    def __getitem__(self, index):
        return self.host[index]

    def __setitem__(self, index, value):
        self.host[index] = value

    def sync_to_device(self):
        np.copyto(self.device, self.host)
        self.uploads += 1

    def sync_from_device(self):
        np.copyto(self.host, self.device)


class GemvDevice:
    def __init__(self, kernel):
        self.kernel = kernel
        self.buffers = {}
        self.registers = {}
        self.calls = 0
        self.done = 0

    def allocate(self, shape, dtype):
        address = 0x100000000 + (len(self.buffers) + 1) * 0x200000
        buffer = Buffer(shape, dtype, address)
        self.buffers[address] = buffer
        return buffer

    def read(self, register):
        if register != 0:
            raise ValueError("Unexpected read from GEMV IP")
        done, self.done = self.done, 0
        return done

    def write(self, register, value):
        self.registers[register] = value
        if register != 0 or value != 1:
            return

        def buffer(name):
            address = self.layout[name]
            pointer = self.registers[address] | self.registers[address + 4] << 32
            return self.buffers[pointer].device.reshape(-1)

        n = self.registers[self.layout["rows"]]
        d = self.registers[self.layout["cols"]]
        name_y = "y" if "y" in self.layout else "y_r"
        result = self.kernel(buffer("x")[:d], buffer("w")[:n*d].reshape(n, d), buffer("scales")[:n])
        buffer(name_y)[:n] = result
        self.calls += 1
        self.done = 2


def check(kernel, header, w, scales):
    device = GemvDevice(kernel)
    board = SimpleNamespace(overlay=SimpleNamespace(gemv=device))
    with patch.dict("sys.modules", {"pynq": SimpleNamespace(allocate=device.allocate)}):
        gemv = PynqGemv(board, header, "gemv")
    device.layout = gemv.regs
    warmup, repeats = 1, 3
    result = compare(gemv, w, scales, warmup, repeats)
    calls_per_variant = result["gemv_calls_per_matrix"] * (warmup + repeats)
    assert device.calls == gemv.x.uploads == 2 * calls_per_variant
    assert gemv.w.uploads == gemv.scale.uploads == calls_per_variant
    staged = list(device.buffers.values())[4:]
    assert len(staged) == 2 * result["gemv_calls_per_matrix"] and all(buf.uploads == 1 for buf in staged)
    return {"matrix_shape": result["matrix_shape"], "gemv_calls": device.calls,
            "outputs_identical": result["outputs_identical"], "cpu_reference_max_abs": result["cpu_reference_max_abs"],
            "weight_payload_bytes_per_matrix": result["weight_payload_bytes_per_matrix"],
            "resident_setup_bytes": result["resident_setup"]["weight_payload_bytes"],
            "measured_stage_calls": {name: {stage: entry["calls"] for stage, entry in v["stages"].items()}
                                     for name, v in result["variants"].items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=Path("build/qwen3_fpga.dll"))
    p.add_argument("--w8-dir", type=Path, default=Path("models/qwen3-w8"))
    p.add_argument("--header", type=Path, default=Path("build/board_integrated/xqwen3_w8_gemv_hw.h"))
    p.add_argument("--json-out", type=Path)
    a = p.parse_args()
    kernel = NativeGemv(a.library)
    rng = np.random.default_rng(42)
    tail_w = rng.integers(-127, 128, (257, 128), dtype=np.int8)
    tail_scale = np.full(257, 0.01, dtype=np.float32)
    weights = W8(a.w8_dir).matrix("model.layers.0.self_attn.q_proj.weight")
    result = {"backend": "native_emulated_transport",
              "q_proj": check(kernel, a.header, *weights),
              "partial_block": check(kernel, a.header, tail_w, tail_scale)}
    report = json.dumps(result, indent=2)
    if a.json_out:
        a.json_out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
