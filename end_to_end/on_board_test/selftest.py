"""Run board-vs-CPU attention/GEMV comparison; requires an actual KV260 overlay."""
import argparse
import json
from pathlib import Path
import numpy as np

from runtime.backend import Pynq
from runtime.linear import PynqGemv
from runtime.model import LayerCache, attention


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bit", type=Path)
    p.add_argument("register_header", type=Path)
    p.add_argument("--gemv-header", type=Path)
    p.add_argument("--gqa-instance", default="qwen3_gqa2_0")
    p.add_argument("--gemv-instance", default="qwen3_w8_gemv_0")
    a = p.parse_args()
    board = Pynq(a.bit, a.register_header, a.gqa_instance)
    rng = np.random.default_rng(42)
    max_gqa = max_gemv = 0.0
    ng = nm = 0
    for n in (1,17,64,512):
        k,v = (rng.standard_normal((1,n,128), dtype=np.float32) for _ in range(2))
        q = rng.standard_normal((2,1,128),dtype=np.float32)
        for mode in range(3):
            cache = LayerCache(1,512,128,mode)
            cache.append(k,v)
            ref = attention(q,*cache.dense(),n-1,2)
            got = board.attend(q,cache)
            if not np.all(np.isfinite(got)):
                raise AssertionError("GQA returned nonfinite output")
            max_gqa = max(max_gqa, float(np.max(np.abs(ref-got))))
            ng += 1
    if a.gemv_header:
        gemv = PynqGemv(board,a.gemv_header,a.gemv_instance)
        for cols in (128,1024,2048,3072):
            for rows in (1,19,256):
                w = rng.integers(-127,128,(rows,cols),dtype=np.int8)
                x = rng.standard_normal(cols,dtype=np.float32)
                s = rng.uniform(.003,.02,rows).astype(np.float32)
                ref = (w.astype(np.float64)@x.astype(np.float64))*s
                got = gemv(x,w,s)
                if not np.all(np.isfinite(got)):
                    raise AssertionError("GEMV returned nonfinite output")
                max_gemv = max(max_gemv,float(np.max(np.abs(ref-got))))
                nm += 1
    print(json.dumps({"gqa_cases":ng,"gqa_max_abs":max_gqa,"gemv_cases":nm,"gemv_max_abs":max_gemv}))
    if max_gqa > 1e-4 or max_gemv > 3e-4:
        raise SystemExit("FAIL: hardware output outside numerical tolerance")
    print("PASS: board kernel self-test")


if __name__ == "__main__":
    main()
