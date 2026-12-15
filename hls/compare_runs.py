"""Compare matched simulated attention calls and their AXI read-address handshakes."""

import argparse
import csv
from pathlib import Path


def load_run(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Empty run: {path}")
        counters = {
            unit: [name for name in reader.fieldnames if name.endswith("_" + unit)]
            for unit in ("requests", "beats", "bytes")
        }
        if any(len(names) != 3 for names in counters.values()):
            raise ValueError(f"Expected K, V, and scale AXI counters in {path}")
        measurements = {}
        for row in reader:
            case = (int(row["context"]), row["cache_format"])
            if case in measurements:
                raise ValueError(f"Duplicate experimental case {case} in {path}")
            cycles = int(row["rtl_cycles"])
            if cycles <= 0:
                raise ValueError(f"Invalid RTL latency for {case} in {path}")
            measurements[case] = (
                cycles,
                *(sum(int(row[name]) for name in counters[unit]) for unit in counters),
            )
        return measurements


def compare(baseline, packed, destination):
    reference, optimized = load_run(baseline), load_run(packed)
    if not reference or reference.keys() != optimized.keys():
        raise ValueError("Runs must cover the same nonempty set of contexts and formats")
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "context", "cache_format", "baseline_cycles", "packed_cycles", "speedup",
            "baseline_ar_requests", "packed_ar_requests", "baseline_requested_beats",
            "packed_requested_beats", "baseline_requested_bytes", "packed_requested_bytes",
        ])
        for context, mode in sorted(reference):
            bc, br, bb, by = reference[context, mode]
            pc, pr, pb, py = optimized[context, mode]
            writer.writerow([context, mode, bc, pc, f"{bc / pc:.6f}", br, pr, bb, pb, by, py])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.packed, args.destination)
