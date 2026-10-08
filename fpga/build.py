"""Build Tang Nano 1K bitstreams with the open-source flow (all pip-installable):

    pip install yowasp-yosys yowasp-nextpnr-himbaechel-gowin apycula

    python fpga/build.py                       # all formats
    python fpga/build.py --fmt posit8          # one format
    python fpga/build.py --fmt posit8 --fault  # negative-control bitstream (should show RED)

Steps per format: gen_selftest.py (hex + params) -> yosys synth_gowin -nodsp
(the GW1NZ-1 has no hardware multipliers, so every multiplier is built from LUTs) ->
nextpnr-himbaechel (place & route, 27 MHz timing check) -> gowin_pack (.fs).
Writes build/<fmt>/selftest_<fmt>.fs and results/resources.csv.

Flash (bitstream goes to SRAM, lost at power-off, which is what we want):
    openFPGALoader -b tangnano1k build/posit8/selftest_posit8.fs
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFINE = {"int8": "FMT_INT8", "posit8": "FMT_POSIT8", "fp8_e4m3": "FMT_E4M3", "fp8_e5m2": "FMT_E5M2"}
DEVICE, FAMILY = "GW1NZ-LV1QN48C6/I5", "GW1NZ-1"
LUTS, FFS = 1152, 864


def run(cmd, log: Path):
    r = subprocess.run(cmd, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        sys.exit(f"command failed, see {log}:\n  {' '.join(map(str, cmd))}\n" + (r.stdout + r.stderr)[-3000:])
    return r.stdout + r.stderr


def yosys_cells(stat_json: Path, top: str) -> dict:
    stat = json.loads(stat_json.read_text())
    return stat["modules"][f"\\{top}"]["num_cells_by_type"] if f"\\{top}" in stat["modules"] else stat["design"]["num_cells_by_type"]


def build(fmt: str, fault: bool, layers) -> dict:
    tag = fmt + ("_fault" if fault else "")
    gen_dir = ROOT / "build" / fmt
    out = ROOT / "build" / tag
    out.mkdir(parents=True, exist_ok=True)
    gen = [sys.executable, str(ROOT / "python/scripts/gen_selftest.py"), "--fmt", fmt]
    if layers:
        gen += ["--layers", str(layers)]
    subprocess.run(gen, check=True)

    rtl = " ".join(p.as_posix() for p in sorted((ROOT / "rtl").glob("*.v")))
    defines = f"-D{DEFINE[fmt]}" + (" -DINJECT_FAULT" if fault else "")
    script = (f"read_verilog {defines} -I{gen_dir.as_posix()} {rtl}; "
              f"synth_gowin -nodsp -top selftest_top -json {(out / 'synth.json').as_posix()}; "
              f"tee -o {(out / 'stat.json').as_posix()} stat -json")
    run(["yowasp-yosys", "-p", script], out / "yosys.log")
    cells = yosys_cells(out / "stat.json", "selftest_top")

    pnr_log = run(["yowasp-nextpnr-himbaechel-gowin", "--json", out / "synth.json",
                   "--write", out / "pnr.json", "--device", DEVICE,
                   "--vopt", f"family={FAMILY}", "--vopt", f"cst={ROOT / 'fpga' / 'tangnano1k.cst'}",
                   "--freq", "27", "--seed", "1"], out / "nextpnr.log")
    fs = out / f"selftest_{tag}.fs"
    run(["gowin_pack", "-d", FAMILY, "-o", fs, out / "pnr.json"], out / "pack.log")

    util = {}
    for name, used, avail in re.findall(r"^\s*Info:\s+(\w+):\s+(\d+)/\s*(\d+)", pnr_log, re.M):
        util[name] = (int(used), int(avail))
    fmax = [float(x) for x in re.findall(r"Max frequency for clock\s+'[^']+':\s+([\d.]+) MHz", pnr_log)]
    row = {
        "format": tag,
        "LUT4": sum(v for k, v in cells.items() if k.startswith("LUT")),
        "ALU (carry-chain bits)": cells.get("ALU", 0),
        "flip-flops": sum(v for k, v in cells.items() if k.startswith("DFF")),
        "BSRAM blocks": sum(v for k, v in cells.items() if k.startswith(("SP", "SDP", "DP", "pROM"))),
        "MUX2 (wide-mux helpers)": sum(v for k, v in cells.items() if k.startswith("MUX2")),
        "nextpnr LUT4 used": util.get("LUT4", ("?",))[0],
        "nextpnr DFF used": util.get("DFF", ("?",))[0],
        "Fmax MHz": fmax[-1] if fmax else "",
        "bitstream": fs.relative_to(ROOT).as_posix(),
    }
    print(json.dumps(row, indent=2))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=list(DEFINE), action="append")
    ap.add_argument("--fault", action="store_true", help="build the INJECT_FAULT negative control")
    ap.add_argument("--layers", type=Path, help="npz with real layer data (default: synthetic)")
    args = ap.parse_args()
    rows = [build(f, args.fault, args.layers) for f in (args.fmt or list(DEFINE))]
    if not args.fault:
        res = ROOT / "results"
        res.mkdir(exist_ok=True)
        with open(res / "resources.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {res / 'resources.csv'}  (device: {LUTS} LUT4, {FFS} FF)")


if __name__ == "__main__":
    main()
