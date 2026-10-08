"""Simulate the FPGA design with Icarus Verilog for one or more formats.

    python python/scripts/run_sim.py                      # all formats, synthetic layer data
    python python/scripts/run_sim.py --fmt posit8 --layers results/layer_data/posit8.npz

For each format it runs four checks and prints PASS/FAIL for each:
  1. exhaustive multiplier vs golden (all 65,536 products + CRC)
  2. full top-level self-test, expecting GREEN
  3. negative control: INJECT_FAULT build, expecting RED
  4. negative control: corrupted expected value, expecting RED
Exit code is non-zero if anything failed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RTL = sorted(str(p) for p in (ROOT / "rtl").glob("*.v"))
SIM = ROOT / "sim"
GEN = [sys.executable, str(ROOT / "python" / "scripts" / "gen_selftest.py")]
DEFINE = {"int8": "FMT_INT8", "posit8": "FMT_POSIT8", "fp8_e4m3": "FMT_E4M3", "fp8_e5m2": "FMT_E5M2"}


def sim(build: Path, fmt: str, tb: str, defines=(), top=None) -> str:
    exe = build / f"{tb}.vvp"
    cmd = ["iverilog", "-g2005", "-Wall", "-Wno-timescale", "-o", str(exe), f"-I{build}",
           f"-D{DEFINE[fmt]}", *[f"-D{d}" for d in defines], "-s", top or tb, str(SIM / f"{tb}.v"), *RTL]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return subprocess.run(["vvp", "-n", str(exe)], cwd=build, check=True,
                          capture_output=True, text=True).stdout


def verdict(out: str) -> bool:
    lines = [l for l in out.splitlines() if l.startswith(("PASS", "FAIL"))]
    return bool(lines) and lines[-1].startswith("PASS")


def run_format(fmt: str, layers) -> bool:
    extra = ["--layers", str(layers)] if layers else []
    build = ROOT / "build" / fmt
    subprocess.run(GEN + ["--fmt", fmt, *extra], check=True)
    results = {}
    out = sim(build, fmt, "tb_mul_exhaustive")
    print(out.strip())
    results["exhaustive multiplier"] = verdict(out)
    out = sim(build, fmt, "tb_selftest", ["SIM_FAST", "EXPECT_PASS"])
    print(out.strip())
    results["top-level self-test (green)"] = verdict(out)
    out = sim(build, fmt, "tb_selftest", ["SIM_FAST", "INJECT_FAULT"])
    print(out.strip())
    results["fault injection detected (red)"] = verdict(out)
    bad = ROOT / "build" / f"{fmt}_corrupt"
    subprocess.run(GEN + ["--fmt", fmt, "--corrupt", *extra], check=True)
    out = sim(bad, fmt, "tb_selftest", ["SIM_FAST"])
    print(out.strip())
    results["corrupted expected value detected (red)"] = verdict(out)
    print(f"--- {fmt} ---")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return all(results.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=list(DEFINE), action="append")
    ap.add_argument("--layers", type=Path)
    args = ap.parse_args()
    ok = all([run_format(f, args.layers) for f in (args.fmt or list(DEFINE))])
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
