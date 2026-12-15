"""Export one Q head or one two-head GQA group from a head-major Q/K/V NPZ capture."""

import argparse
from pathlib import Path

import numpy as np


def export(source, output, query_head=None, kv_head=None):
    if (query_head is None) == (kv_head is None):
        raise ValueError("Select exactly one query head or one KV group")
    if source.resolve() == output.resolve():
        raise ValueError("The fixture output must be separate from the NPZ input")
    with np.load(source, allow_pickle=False) as arrays:
        query = arrays["query"]
        keys = arrays["key"]
        values = arrays["value"]

    if query.ndim != 2 or keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("Expected query [query_heads, dim] and key/value [kv_heads, tokens, dim]")
    query_heads, dimension = query.shape
    kv_heads, length, cache_dimension = keys.shape
    if dimension not in (32, 128, 256) or dimension != cache_dimension:
        raise ValueError("Q/K/V must share a supported head dimension (32, 128 or 256)")
    if not 1 <= length <= 512 or kv_heads == 0 or query_heads % kv_heads != 0:
        raise ValueError("Expected 1–512 tokens and an integral number of Q heads per KV head")
    group_size = query_heads // kv_heads
    if query_head is not None:
        if not 0 <= query_head < query_heads:
            raise ValueError(f"Query head must be in [0, {query_heads - 1}]")
        kv_head = query_head // group_size
        selected_query = query[query_head]
    else:
        if dimension != 128 or group_size != 2:
            raise ValueError("Group fixtures require 128 channels and exactly two Q heads per KV head")
        if not 0 <= kv_head < kv_heads:
            raise ValueError(f"KV head must be in [0, {kv_heads - 1}]")
        selected_query = query[2 * kv_head:2 * kv_head + 2]
    selected = (selected_query, keys[kv_head], values[kv_head])
    if any(array.dtype.kind != "f" for array in selected):
        raise ValueError("Q/K/V data must use NumPy floating-point arrays")
    with np.errstate(over="ignore"):
        selected = tuple(array.astype(np.float32, copy=False) for array in selected)
    if any(not np.isfinite(array).all() for array in selected):
        raise ValueError("Selected Q/K/V must be finite in FP32")

    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"{dimension} {length}\n")
        for array in selected:
            np.savetxt(stream, array.reshape(-1, dimension), fmt="%.9g")
    return kv_head


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query-head", type=int)
    group.add_argument("--kv-head", type=int, help="export both Q heads in this 2:1 group")
    args = parser.parse_args()
    try:
        mapped_head = export(args.source, args.output, args.query_head, args.kv_head)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if args.kv_head is None:
        print(f"Query head {args.query_head} -> KV head {mapped_head}")
    else:
        print(f"Query heads {2 * mapped_head}, {2 * mapped_head + 1} -> KV head {mapped_head}")
