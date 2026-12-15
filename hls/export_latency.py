"""Join Vitis HLS RTL latency records to their C testbench input vectors."""

import argparse
import csv
import re
from pathlib import Path


def read_scalar_vectors(path):
    transactions = re.findall(
        r"^\[\[transaction\]\][ \t]+(\d+)\s+0x([\da-fA-F]+)\s+"
        r"\[\[/transaction\]\]",
        path.read_text(encoding="ascii"),
        re.MULTILINE,
    )
    values = {}
    for index, value in transactions:
        integer = int(value, 16)
        values[int(index)] = integer if integer < 2**31 else integer - 2**32
    return values


def export(solution, comparison, destination, top, axi):
    sim = solution / "sim"
    report = sim / "report" / f"{top}_cosim.rpt"
    if not re.search(r"\|\s*Verilog\s*\|\s*Pass\s*\|",
                     report.read_text(encoding="utf-8", errors="replace"), re.IGNORECASE):
        raise ValueError(f"No passing Verilog co-simulation result in {report}")

    vectors = sim / "tv" / "cdatafile"
    modes = read_scalar_vectors(vectors / f"c.{top}.autotvin_mode.dat")
    contexts = read_scalar_vectors(vectors / f"c.{top}.autotvin_context_length.dat")
    latency_file = sim / "report" / "verilog" / "result.transaction.rpt"
    cycles = {
        int(index): int(latency)
        for index, latency in re.findall(
            r"^transaction[ \t]+(\d+):[ \t]*(\d+)(?:[ \t]|$)",
            latency_file.read_text(encoding="ascii"),
            re.MULTILINE,
        )
    }
    if not cycles or not (cycles.keys() == modes.keys() == contexts.keys()):
        raise ValueError("RTL latency and testbench input transaction IDs do not match")

    with comparison.open(encoding="utf-8-sig", newline="") as stream:
        expected = [(int(row["context"]), row["cache_format"]) for row in csv.DictReader(stream)]
    if not expected or len(expected) > len(cycles):
        raise ValueError("Comparison CSV is empty or incompatible with the co-simulation")

    # The exact-value and boundary calls precede the format comparison sweep.
    indices = sorted(cycles)[-len(expected):]
    formats = {0: "BF16", 1: "INT8"}
    observed = [(contexts[index], formats.get(modes[index])) for index in indices]
    if observed != expected:
        raise ValueError("The final RTL transactions do not match the comparison CSV order")

    axi_columns = []
    axi_rows = {}
    if axi is not None:
        with axi.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or reader.fieldnames[0] != "transaction_id":
                raise ValueError(f"Missing AXI transaction ID column in {axi}")
            axi_columns = reader.fieldnames[1:]
            for row in reader:
                index = int(row["transaction_id"])
                if index in axi_rows:
                    raise ValueError(f"Duplicate AXI transaction ID {index}")
                axi_rows[index] = [int(row[name]) for name in axi_columns]
        if axi_rows.keys() != cycles.keys():
            raise ValueError("AXI monitor and RTL report transaction IDs do not match")

    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["context", "cache_format", "transaction_id", "rtl_cycles", *axi_columns])
        for index, (context, mode) in zip(indices, observed):
            writer.writerow([context, mode, index, cycles[index], *axi_rows.get(index, [])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path, help="directory containing the sim folder")
    parser.add_argument("comparison", type=Path, help="numerical comparison CSV")
    parser.add_argument("destination", type=Path, help="output latency CSV")
    parser.add_argument("--top", default="decode_attention", help="HLS top function name")
    parser.add_argument("--axi", type=Path, help="optional kv_axi_reads.csv from the passive monitor")
    args = parser.parse_args()
    export(args.solution, args.comparison, args.destination, args.top, args.axi)
