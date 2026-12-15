"""Compare two indexed GQA RTL cycle tables with identical case coverage."""
import argparse
import csv
from pathlib import Path

from collect_gqa_rtl_cycles import FORMAT, LENGTHS


def read(path):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["context_tokens"]), row["format"])
            cycles = int(row["rtl_latency_cycles"])
            if key in result or cycles <= 0:
                raise ValueError(f"Duplicate case or non-positive latency in {path}: {key}")
            result[key] = cycles
    expected = {(n, fmt) for n in LENGTHS for fmt in FORMAT}
    if set(result) != expected:
        raise ValueError(f"Expected full sweep of {len(expected)} cases in {path}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    baseline, candidate = read(args.baseline), read(args.candidate)
    rows = []
    for n in LENGTHS:
        for fmt in FORMAT:
            a, b = baseline[n, fmt], candidate[n, fmt]
            rows.append((n, fmt, a, b, b-a, round(100*(b-a)/a, 5)))
    with args.output.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("context_tokens", "format", "baseline_cycles", "candidate_cycles",
                    "delta_cycles", "delta_pct"))
        w.writerows(rows)
    for row in rows:
        if row[0] in (64, 512):
            print(*row)


if __name__ == "__main__":
    main()
