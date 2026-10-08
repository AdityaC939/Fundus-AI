"""Per-component FPGA cost: multiplier and accumulator of each format synthesized
on their own (no test harness), with two synthesis mappings, so the format
comparison doesn't hinge on one tool setting.

    python fpga/component_report.py      -> results/resources_components.csv

Numbers are yosys `synth_gowin -nodsp` cell counts for the GW1NZ-1 (Tang Nano 1K).
They compare formats *relative to each other on this FPGA*; they are not ASIC
gate counts and say nothing absolute about AI accelerators.
"""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "components"
RTL = ["rtl/mul_int8.v", "rtl/mul_posit8.v", "rtl/posit8_decode.v", "rtl/mul_fp8.v",
       "rtl/fp8_decode.v", "rtl/acc_int8.v", "rtl/acc_serial.v", "rtl/mul_fmt.v"]

COMPONENTS = [
    # (format, part, top module, defines, chparams)
    ("int8", "multiplier", "mul_fmt", "-DFMT_INT8", ""),
    ("posit8", "multiplier", "mul_fmt", "-DFMT_POSIT8", ""),
    ("fp8_e4m3", "multiplier", "mul_fmt", "-DFMT_E4M3", ""),
    ("fp8_e5m2", "multiplier", "mul_fmt", "-DFMT_E5M2", ""),
    ("int8", "accumulator (32-bit parallel)", "acc_int8", "", ""),
    ("posit8", "accumulator (128-bit quire, bit-serial)", "acc_serial", "", "chparam -set W 128 -set OFFSET 48 acc_serial;"),
    ("fp8_e4m3", "accumulator (48-bit Kulisch, bit-serial)", "acc_serial", "", "chparam -set W 48 -set OFFSET 18 acc_serial;"),
    ("fp8_e5m2", "accumulator (80-bit Kulisch, bit-serial)", "acc_serial", "", "chparam -set W 80 -set OFFSET 32 acc_serial;"),
]
MAPPINGS = {"default": "", "booth": "booth;"}


def synth(top, defines, chparam, pre) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    stat = OUT / "stat.json"
    files = RTL if top == "mul_fmt" else [f for f in RTL if not f.endswith("mul_fmt.v")]
    script = (f"read_verilog {defines} {' '.join(files)}; {chparam} hierarchy -top {top}; {pre} "
              f"synth_gowin -nodsp -top {top}; tee -q -o {stat.relative_to(ROOT).as_posix()} stat -json")
    subprocess.run(["yowasp-yosys", "-q", "-p", script], cwd=ROOT, check=True, capture_output=True)
    cells = json.loads(stat.read_text())["design"]["num_cells_by_type"]
    return {
        "LUT": sum(v for k, v in cells.items() if k.startswith("LUT")),
        "ALU": cells.get("ALU", 0),
        "MUX2": sum(v for k, v in cells.items() if k.startswith("MUX2")),
        "FF": sum(v for k, v in cells.items() if k.startswith("DFF")),
    }


def main():
    rows = []
    for fmt, part, top, defines, chparam in COMPONENTS:
        for mname, pre in MAPPINGS.items():
            r = {"format": fmt, "component": part, "mapping": mname, **synth(top, defines, chparam, pre)}
            print(r)
            rows.append(r)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "resources_components.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
