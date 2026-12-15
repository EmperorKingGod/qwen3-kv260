"""Add passive AXI read counters to a generated Vitis HLS Verilog testbench."""

import argparse
import re
from pathlib import Path


def instrument(testbench, bundles):
    source = testbench.read_text(encoding="utf-8")
    if "kv_axi_observer" in source:
        raise ValueError(f"{testbench} already contains the AXI observer")
    end = re.search(r"^\s*endmodule\b", source, re.MULTILINE)
    if end is None:
        raise ValueError(f"Cannot locate the generated testbench module in {testbench}")

    declarations = ["integer kv_axi_observer;", "integer kv_transaction = 0;"]
    header = ["transaction_id"]
    counts = []
    report_args = ["kv_transaction"]
    resets = []
    for bundle in bundles:
        for signal in ("ARVALID", "ARREADY", "ARLEN", "ARSIZE"):
            pin = f"{bundle}_{signal}"
            if not re.search(rf"\b{re.escape(pin)}\b", source):
                raise ValueError(f"Missing testbench signal {pin}")
        for metric in ("requests", "beats", "bytes"):
            counter = f"kv_{bundle}_{metric}"
            declarations.append(f"integer {counter} = 0;")
            header.append(f"{bundle}_{metric}")
            report_args.append(counter)
            resets.append(f"        {counter} = 0;")
        counts.extend([
            f"    if ({bundle}_ARVALID && {bundle}_ARREADY) begin",
            f"        kv_{bundle}_requests = kv_{bundle}_requests + 1;",
            f"        kv_{bundle}_beats = kv_{bundle}_beats + (32'd1 + {bundle}_ARLEN);",
            f"        kv_{bundle}_bytes = kv_{bundle}_bytes + ((32'd1 + {bundle}_ARLEN) << {bundle}_ARSIZE);",
            "    end",
        ])

    if not all(name in source for name in ("AESL_clock", "AESL_done")):
        raise ValueError("Missing Vitis HLS testbench clock or completion signal")
    csv_header = ",".join(header)
    csv_format = ",".join(["%0d"] * len(header))
    lines = declarations + [
        "initial begin",
        '    kv_axi_observer = $fopen("kv_axi_reads.csv", "w");',
        '    if (!kv_axi_observer) $fatal(1, "Cannot open AXI read CSV");',
        f'    $fdisplay(kv_axi_observer, "{csv_header}");',
        "end",
        "always @(posedge AESL_clock) begin",
        *counts,
        "    if (AESL_done === 1'b1) begin",
        f'        $fdisplay(kv_axi_observer, "{csv_format}", {", ".join(report_args)});',
        "        $fflush(kv_axi_observer);",
        "        kv_transaction = kv_transaction + 1;",
        *resets,
        "    end",
        "end",
        "final $fclose(kv_axi_observer);",
    ]
    output = testbench.with_suffix(".monitored.tmp")
    output.write_text(source[:end.start()] + "\n\n" + "\n".join(lines) + "\n" +
                      source[end.start():], encoding="utf-8")
    output.replace(testbench)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("testbench", type=Path)
    parser.add_argument("bundles", nargs="+")
    args = parser.parse_args()
    instrument(args.testbench, args.bundles)
