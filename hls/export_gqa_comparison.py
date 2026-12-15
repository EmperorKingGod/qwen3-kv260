"""Compare 2 single-head calls with 1 GQA-pair call using matching XSim vectors."""
import argparse
import csv
import re
from pathlib import Path

from export_latency import read_scalar_vectors

SINGLE = "decode_attention_packed"
PAIR = "decode_attention_packed_gqa2"


def load(solution, top):
    sim = solution / "sim"
    report = sim / "report"
    summary = (report / f"{top}_cosim.rpt").read_text(encoding="utf-8", errors="replace")
    if not re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|", summary, re.IGNORECASE):
        raise ValueError(f"{top}: Verilog co-simulation is not marked Pass")
    base = sim / "tv" / "cdatafile" / f"c.{top}.autotvin_"
    modes = read_scalar_vectors(Path(f"{base}mode.dat"))
    lengths = read_scalar_vectors(Path(f"{base}context_length.dat"))
    latency = (report / "verilog" / "result.transaction.rpt").read_text(encoding="ascii")
    cycles = {int(n): int(c) for n, c in re.findall(
        r"^transaction[ \t]+(\d+):[ \t]*(\d+)(?:[ \t]|$)", latency, re.MULTILINE)}
    if not cycles or not (cycles.keys() == modes.keys() == lengths.keys()):
        raise ValueError(f"{top}: transaction IDs do not match")
    if sorted(cycles) != list(range(len(cycles))):
        raise ValueError(f"{top}: unexpected transaction numbering")
    return [(lengths[i], modes[i], cycles[i]) for i in sorted(cycles)]


def load_axi(path, count):
    if path is None:
        return [None] * count
    cols = ["key_data_bytes", "value_data_bytes", "scale_data_bytes"]
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = [(int(row["transaction_id"]), sum(int(row[c]) for c in cols))
                for row in csv.DictReader(fp)]
    if [n for n, _ in rows] != list(range(count)):
        raise ValueError(f"{path}: monitor transaction IDs do not match")
    return [val for _, val in rows]


def compare(single, pair, single_bytes, pair_bytes):
    if not pair or len(single) != 2 * len(pair):
        raise ValueError("Expected two single-head transactions for each GQA-pair transaction")
    for i, (ctx, mode, pair_cycles) in enumerate(pair):
        a, b = single[2*i:2*i+2]
        if a[:2] != (ctx, mode) or b[:2] != (ctx, mode):
            raise ValueError(f"Different A/B settings at case {i}")
        if ctx <= 0 or mode not in (0, 1):
            raise ValueError("Expected only valid benchmark transactions")
        modeled_bytes = ctx * (512 if mode == 0 else 264)
        base_bytes = None if single_bytes[2*i] is None else sum(single_bytes[2*i:2*i+2])
        base_cycles = a[2] + b[2]
        yield [ctx, "BF16" if mode == 0 else "INT8", base_cycles, pair_cycles,
               f"{(base_cycles - pair_cycles) / base_cycles:.6f}",
               2 * modeled_bytes, modeled_bytes, base_bytes, pair_bytes[i]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("single_solution", type=Path)
    p.add_argument("pair_solution", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--single-axi", type=Path)
    p.add_argument("--pair-axi", type=Path)
    p.add_argument("--asym-solution", type=Path)
    p.add_argument("--asym-axi", type=Path)
    p.add_argument("--asym-output", type=Path)
    args = p.parse_args()
    if (args.single_axi is None) != (args.pair_axi is None):
        p.error("Supply both AXI logs or neither")
    if (args.asym_solution is None) != (args.asym_output is None):
        p.error("Supply both --asym-solution and --asym-output, or neither")
    if args.asym_axi is not None and args.asym_solution is None:
        p.error("--asym-axi requires --asym-solution")
    single = load(args.single_solution, SINGLE)
    pair = load(args.pair_solution, PAIR)
    rows = list(compare(single, pair, load_axi(args.single_axi, len(single)),
                        load_axi(args.pair_axi, len(pair))))
    with args.output.open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["context", "cache_format", "two_single_cycles_sum", "gqa_pair_cycles",
                    "cycle_reduction_fraction", "two_single_logical_kv_bytes",
                    "gqa_pair_logical_kv_bytes", "two_single_axi_requested_bytes",
                    "gqa_pair_axi_requested_bytes"])
        w.writerows(rows)

    if args.asym_solution is not None:
        asym = load(args.asym_solution, PAIR)
        counts = load_axi(args.asym_axi, len(asym))
        expected = [(n, m) for n in sorted({r[0] for r in pair}) for m in (0, 1, 2)]
        if [r[:2] for r in asym] != expected:
            raise ValueError("Asymmetric sweep did not run each expected context and mode")
        formats = ["BF16", "INT8", "BF16K_INT8V"]
        with args.asym_output.open("w", encoding="utf-8", newline="") as out:
            w = csv.writer(out)
            w.writerow(["context", "cache_format", "gqa_pair_cycles", "logical_kv_bytes",
                        "packed_kv_bytes", "axi_requested_bytes"])
            for (n, mode, cycles), measured in zip(asym, counts):
                valid = n * [512, 264, 388][mode]
                padding = 4 if mode == 2 and n % 2 else 0
                w.writerow([n, formats[mode], cycles, valid, valid + padding, measured])


if __name__ == "__main__":
    main()
