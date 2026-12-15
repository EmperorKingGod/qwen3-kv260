"""Join XSim transaction latencies with independently indexed HLS inputs."""
import argparse
import csv
from pathlib import Path
import re

FORMAT = ("BF16_K_BF16_V", "INT8_K_INT8_V", "BF16_K_INT8_V")
LENGTHS = (1, 3, 4, 5, 17, 64, 512)
SMOKE_LENGTHS = (17, 64)


def values(path, transaction_ids):
    matches = re.findall(r"\[\[transaction\]\]\s+(\d+)\s+0x([0-9a-fA-F]+)\s+\[\[/transaction\]\]", path.read_text())
    out = {int(i): int(v, 16) for i, v in matches}
    if len(matches) != len(transaction_ids) or set(out) != set(transaction_ids):
        raise ValueError(f"Expected {len(transaction_ids)} unique indexed transactions in {path}")
    return out


def collect(sim, output, contexts=LENGTHS):
    report = (sim / "report" / "qwen3_gqa2_cosim.rpt").read_text()
    if not re.search(r"(?im)^\s*\|\s*Verilog\s*\|\s*Pass\s*\|", report):
        raise ValueError("The Verilog co-simulation report is not PASS")
    expected = [(n, m) for n in contexts for m in range(len(FORMAT))]
    transaction_ids = range(len(expected))
    inputs = sim / "tv" / "cdatafile"
    lengths = values(inputs / "c.qwen3_gqa2.autotvin_context_length.dat", transaction_ids)
    modes = values(inputs / "c.qwen3_gqa2.autotvin_mode.dat", transaction_ids)
    evidence = sim / "verilog" / "qwen3_gqa2.performance.result.transaction.xml"
    matches = re.findall(r"(?m)^\s*transaction\s+(\d+):\s*(\d+)\s+(?:\d+|x)\s*$", evidence.read_text())
    cycles = dict((int(i), int(lat)) for i, lat in matches)
    if len(matches) != len(transaction_ids) or set(cycles) != set(transaction_ids):
        raise ValueError(f"Expected {len(transaction_ids)} unique latency entries")
    if [(lengths[i], modes[i]) for i in transaction_ids] != expected or min(cycles.values()) <= 0:
        raise ValueError("Unexpected GQA validation cases or latency")
    with output.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("transaction", "context_tokens", "format", "rtl_latency_cycles"))
        w.writerows((i, lengths[i], FORMAT[modes[i]], cycles[i]) for i in transaction_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="validate the 17- and 64-token sweep")
    args = parser.parse_args()
    collect(args.sim, args.output, SMOKE_LENGTHS if args.smoke else LENGTHS)
