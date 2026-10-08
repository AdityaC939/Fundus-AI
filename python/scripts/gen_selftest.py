"""Generate the self-test files for one number format.

    python python/scripts/gen_selftest.py --fmt posit8                 # synthetic layer data
    python python/scripts/gen_selftest.py --fmt posit8 --layers results/layer_data/posit8.npz
    python python/scripts/gen_selftest.py --fmt posit8 --corrupt       # negative control

Writes build/<fmt>[_corrupt]/{golden_words.hex, layer_rom.hex, selftest_params.vh}.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402

from fundus import hexgen  # noqa: E402
from fundus.golden import HW_FORMATS  # noqa: E402


def load_layer_records(path: Path):
    """npz written by extract_layers.py: arrays a_<i>, b_<i> of uint8 codes per dot product."""
    z = np.load(path)
    n = len([k for k in z.files if k.startswith("a_")])
    return [list(zip(z[f"a_{i}"].tolist(), z[f"b_{i}"].tolist())) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True, choices=HW_FORMATS)
    ap.add_argument("--layers", type=Path, help="npz from extract_layers.py (default: synthetic data)")
    ap.add_argument("--corrupt", action="store_true", help="write one wrong expected value")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    records = load_layer_records(args.layers) if args.layers else hexgen.synthetic_records(args.fmt)
    kept = hexgen.records_that_fit(args.fmt, records)
    if len(kept) < len(records):
        print(f"note: ROM holds {len(kept)} of {len(records)} dot products")
    out = args.out or ROOT / "build" / (args.fmt + ("_corrupt" if args.corrupt else ""))
    info = hexgen.write_selftest(out, args.fmt, kept, args.corrupt)
    print(f"{args.fmt}: golden CRC {info['crc']:08x}, {info['records']} dot products, "
          f"{info['rom_words']} ROM words -> {out}")


if __name__ == "__main__":
    main()
