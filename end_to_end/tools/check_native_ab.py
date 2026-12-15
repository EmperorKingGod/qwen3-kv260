"""Compare full model logits with two native GQA builds, using fixed tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from chatbot import prompt_ids
from runtime.backend import Native
from runtime.linear import NativeGemv, W8
from runtime.model import Config, Qwen, Weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "w8", "baseline", "candidate", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--max-relative-l2", type=float,
                   help="allow bounded decode differences with identical top token")
    args = p.parse_args()
    config = Config.from_dir(args.model)
    weights = Weights(args.model / "model.safetensors", 1800)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    base, opt = Native(args.baseline.resolve()), Native(args.candidate.resolve())
    base_w, opt_w = [W8(args.w8, NativeGemv(lib.resolve()))
                     for lib in (args.baseline, args.candidate)]
    cases = []
    for prompt in ("What is 2 + 3? Answer with just the number.",
                   "\u7528\u4e00\u53e5\u8bdd\u89e3\u91ca\u77e9\u9635\u4e58\u6cd5\u3002"):
        ids = prompt_ids(tokenizer, prompt)
        for mode in ("bf16", "int8", "bf16k-int8v"):
            a = Qwen(config, weights, mode=mode, backend=base, linear=base_w)
            b = Qwen(config, weights, mode=mode, backend=opt, linear=opt_w)
            x, y = a.prefill(ids), b.prefill(ids)
            teacher, profile = [], []
            for step in range(4):
                equal = x.tobytes() == y.tobytes()
                error = x.astype(np.float64) - y
                rel = float(np.linalg.norm(error) / max(float(np.linalg.norm(x)), 1.e-12))
                top_match = int(x.argmax()) == int(y.argmax())
                allow_approx = (step > 0 and args.max_relative_l2 is not None
                                and rel <= args.max_relative_l2 and top_match)
                if not np.isfinite(x).all() or not np.isfinite(y).all() or not (equal or allow_approx):
                    raise AssertionError((prompt, mode, step, rel, top_match))
                profile.append({"max_abs": float(np.max(np.abs(error))),
                                "relative_l2": rel, "argmax_match": top_match,
                                "bitwise_equal": equal})
                if step < 3:
                    token = int(x.argmax())
                    teacher.append(token)
                    x, y = a.decode(token), b.decode(token)
            cases.append({"prompt": prompt, "mode": mode, "teacher_ids": teacher,
                          "prefill_bitwise_equal": True, "decode_bitwise_equal": sum(row["bitwise_equal"] for row in profile[1:]), "decode": profile[1:]})
            print(f"PASS: {mode}, 3 complete-model decode steps", flush=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
