from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
from runtime.backend import Native, Pynq
from runtime.linear import NativeGemv, PynqGemv, W8
from runtime.model import Config, MODES, Qwen, Weights


def prompt_ids(tokenizer, text, raw=False):
    if raw:
        return tokenizer.encode(text, add_special_tokens=False).ids
    if any(mark in text for mark in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("Chat input contains a reserved role marker; use --raw for literal tokenization")
    prompt = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def run(model, tokenizer, text, n, raw, benchmark):
    ids = prompt_ids(tokenizer, text, raw)
    t0 = time.perf_counter()
    emitted = []
    last = ""
    step_times = []
    first = None
    before = t0
    for tok in model.generate_ids(ids, n):
        after = time.perf_counter()
        step_times.append(after-before)
        before = after
        if first is None:
            first = after-t0
        emitted.append(tok)
        rendered = tokenizer.decode(emitted, skip_special_tokens=True)
        # A byte-fallback token may initially end in a partial UTF-8 sequence.
        printable = rendered.rstrip("\ufffd")
        if printable.startswith(last):
            print(printable[len(last):], end="", flush=True)
            last = printable
    text_out = tokenizer.decode(emitted, skip_special_tokens=True)
    if text_out.startswith(last):
        print(text_out[len(last):])
    else:
        print("\n[完整输出]", text_out)
    if benchmark:
        print(json.dumps({"prompt_tokens": len(ids), "generated_tokens": len(emitted),
                          "generated_ids": emitted, "ttft_seconds": first,
                          "decode_wall_seconds": None if len(step_times) < 2 else sum(step_times[1:]),
                          "seconds_total": time.perf_counter()-t0, "backend": benchmark},
                         ensure_ascii=False))
    return emitted


def main():
    p = argparse.ArgumentParser(description="Qwen3 batch-one end-to-end demo (CPU/native/KV260)")
    p.add_argument("--model-dir", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--interactive", action="store_true")
    p.add_argument("--raw", action="store_true", help="do not add the Qwen3 chat template")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--weight-cache-mib", type=int, default=768)
    p.add_argument("--kv-mode", choices=MODES.keys(), default="bf16k-int8v")
    p.add_argument("--backend", choices=("cpu", "native", "kv260"), default="cpu")
    p.add_argument("--library", type=Path)
    p.add_argument("--bitstream", type=Path)
    p.add_argument("--register-header", type=Path)
    p.add_argument("--ip-instance", default="qwen3_gqa2_0")
    p.add_argument("--w8-dir", type=Path)
    p.add_argument("--offload-prefill", action="store_true",
                   help="functional causal replay on the selected C++/PL cores, not a fast GEMM")
    p.add_argument("--gemv-register-header", type=Path)
    p.add_argument("--gemv-instance", default="qwen3_w8_gemv_0")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    if args.backend == "native" and not args.library:
        p.error("--backend native requires --library")
    if args.backend == "kv260" and not (args.bitstream and args.register_header):
        p.error("--backend kv260 requires --bitstream and --register-header")
    if args.offload_prefill and args.backend == "cpu":
        p.error("--offload-prefill needs native or kv260")
    if args.backend != "cpu" and args.kv_mode == "fp32":
        p.error("FP32 cache is available only on the CPU backend")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    cfg = Config.from_dir(args.model_dir)
    w = Weights(args.model_dir / "model.safetensors", args.weight_cache_mib)
    backend = Native(args.library) if args.backend == "native" else (
        Pynq(args.bitstream, args.register_header, args.ip_instance) if args.backend == "kv260" else None)
    if args.gemv_register_header and not (args.backend == "kv260" and args.w8_dir):
        p.error("--gemv-register-header requires --backend kv260 and --w8-dir")
    dispatch = None
    if args.w8_dir and args.backend == "native":
        dispatch = NativeGemv(args.library)
    if args.gemv_register_header:
        dispatch = PynqGemv(backend, args.gemv_register_header, args.gemv_instance)
    linear = W8(args.w8_dir, dispatch) if args.w8_dir else None
    model = Qwen(cfg, w, args.kv_mode, args.context, backend, linear, args.offload_prefill)
    tag = args.backend if args.benchmark else None
    if args.prompt is not None:
        run(model, tok, args.prompt, args.max_new, args.raw, tag)
    else:
        print("每条提问独立推理，输入 /exit 退出。")
        while True:
            try:
                user = input("你：")
            except (KeyboardInterrupt, EOFError):
                print()
                break
            if user.strip() == "/exit":
                break
            if user.strip():
                try:
                    print("Qwen：", end="", flush=True)
                    run(model, tok, user, args.max_new, args.raw, tag)
                except ValueError as error:
                    print(error)


if __name__ == "__main__":
    main()
