from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from chatbot import prompt_ids
from runtime.backend import Native
from runtime.linear import W8, NativeGemv
from runtime.model import Config, Qwen, Weights


def main():
    p = argparse.ArgumentParser(description="Official Transformers FP32 vs NumPy and C++ inference")
    p.add_argument("model", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--w8", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--record-hf", choices=("fp32","bf16"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompts = ["What is 2 + 3? Answer with just the number.", "用一句话解释矩阵乘法。"]
    if args.record_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(4)
        official = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.float32 if args.record_hf == "fp32" else torch.bfloat16,
            low_cpu_mem_usage=True, attn_implementation="eager").eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        recorded = {"dtype": np.array(args.record_hf)}
        with torch.inference_mode():
            for i, text in enumerate(prompts):
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)
                assert ids == prompt_ids(tok, text), "chat template differs from official tokenizer"
                follow, logits_per_step = [], []
                for _ in range(4):
                    x = torch.tensor([ids + follow])
                    logits = official(x, use_cache=False).logits[0,-1].float().numpy().copy()
                    follow.append(int(logits.argmax()))
                    logits_per_step.append(logits)
                recorded[f"ids{i}"] = np.array(follow)
                recorded[f"logits{i}"] = np.stack(logits_per_step)
        np.savez(args.reference, **recorded)
        print("PASS: saved independent Transformers golden logits")
        return

    cfg = Config.from_dir(args.model)
    w = Weights(args.model / "model.safetensors", 1800)
    native = Native(args.library)
    results = []
    reference = np.load(args.reference, allow_pickle=False)
    fmt = reference['dtype'].item()
    for i,text in enumerate(prompts):
        ids = prompt_ids(tok, text)
        teacher = reference[f"ids{i}"].tolist()
        hf_logits = reference[f"logits{i}"]
        modes = [
            (f"hf_{fmt}_vs_numpy_fp32", Qwen(cfg,w,mode="fp32"), None, 0.005 if fmt=="fp32" else 0.6),
            ("numpy_bf16_vs_cpp_bf16", Qwen(cfg,w,mode="bf16"), Qwen(cfg,w,mode="bf16",backend=native), 0.05),
            ("numpy_int8_vs_cpp_int8", Qwen(cfg,w,mode="int8"), Qwen(cfg,w,mode="int8",backend=native), 0.05),
            ("numpy_asym_vs_cpp_asym", Qwen(cfg,w), Qwen(cfg,w,backend=native), 0.05),
        ]
        if args.w8:
            modes.append(("numpy_w8_asym_vs_cpp_w8_asym", Qwen(cfg,w,linear=W8(args.w8)),
                          Qwen(cfg,w,backend=native,linear=W8(args.w8,NativeGemv(args.library))), 0.08))
        for name,a,b,tol in modes:
            maxima, rel, top = [], [], []
            for step in range(4):
                if step==0:
                    out_a = a.prefill(ids)
                    out_b = b.prefill(ids) if b else None
                else:
                    out_a = a.decode(teacher[step-1])
                    out_b = b.decode(teacher[step-1]) if b else None
                if b is None:
                    out_b = hf_logits[step]
                err = float(np.max(np.abs(out_a-out_b)))
                relative = float(np.linalg.norm(out_a-out_b) / max(float(np.linalg.norm(out_b)), 1e-12))
                maxima.append(err)
                rel.append(relative)
                top.append(int(out_a.argmax()) == int(out_b.argmax()))
                if (not np.isfinite(relative) or (b is None and (err > tol or not top[-1]))
                        or (b is not None and relative > 0.05)):
                    raise AssertionError((name, text, step, err, relative, out_a.argmax(), out_b.argmax()))
            results.append({"case":name, "prompt":text, "prompt_tokens":len(ids),
                            "teacher_ids":teacher, "max_abs_by_step":maxima, "relative_l2_by_step":rel, "argmax_matches":top})
            print(name, f"max_abs={max(maxima):.6g} relative_l2={max(rel):.6g}", f"{sum(top)}/4 greedy IDs match", flush=True)
    args.out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"PASS: {len(results)*4} complete-model logits comparisons")


if __name__ == "__main__":
    main()
