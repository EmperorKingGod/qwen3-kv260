"""Run the verified native GQA testbench for every group in each captured NPZ."""
import argparse
import csv
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from export_head_fixture import export


def evaluate(executable, captures):
    with tempfile.TemporaryDirectory() as temp:
        fixture = Path(temp) / "gqa.txt"
        for capture in captures:
            with np.load(capture, allow_pickle=False) as arrays:
                groups = arrays["key"].shape[0]
                length = arrays["key"].shape[1]
            for kv_head in range(groups):
                export(capture, fixture, kv_head=kv_head)
                result = subprocess.run(
                    [str(executable.resolve()), "--fixture", str(fixture)],
                    text=True, capture_output=True, check=False)
                if result.returncode != 0 or "PASS: decode attention tests" not in result.stdout:
                    raise ValueError(f"{capture.name} group {kv_head}: {result.stderr or result.stdout}")
                lines = [line for line in result.stdout.splitlines()
                         if line and not line.startswith("PASS:")]
                rows = list(csv.DictReader(io.StringIO("\n".join(lines))))
                if ([row.get("format") for row in rows] not in
                        (["BF16", "INT8"], ["BF16", "INT8", "BF16K_INT8V"])
                        or any(int(row["txn_count"]) != 1 or int(row["context"]) != length
                               for row in rows)):
                    raise ValueError(f"{capture.name} group {kv_head}: not a valid paired run")
                for row in rows:
                    yield {"fixture": capture.name, "kv_head": kv_head, **row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("captures", type=Path, nargs="+")
    args = p.parse_args()
    rows = list(evaluate(args.executable, args.captures))
    with args.output.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS: {len(rows)} group/format cases across {len(args.captures)} fixtures")


if __name__ == "__main__":
    main()
