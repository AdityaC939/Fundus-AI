"""Shared command-line options and setup for the scripts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import Preprocess, load_tensor_set
from .model import DEFAULT_ARCH, build_model

ROOT = Path(__file__).resolve().parents[2]

# Published held-out test result (CREST deck slide 21 / confusion-matrix figure).
# Rows = true class, columns = predicted, order Normal, DR, Cataract, Glaucoma.
REFERENCE_CM = [[150, 1, 3, 7],
                [1, 164, 0, 0],
                [4, 0, 151, 1],
                [7, 1, 4, 139]]
REFERENCE_ACC = 604 / 633   # 95.42%


def add_common_args(ap: argparse.ArgumentParser):
    ap.add_argument("--weights", type=Path, help="checkpoint file (default: first .pt/.pth/.safetensors/.bin in weights/)")
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--ema", action="store_true", help="prefer EMA weights if the checkpoint has them")
    ap.add_argument("--test-dir", type=Path, default=ROOT / "data" / "test")
    ap.add_argument("--calib-dir", type=Path, default=ROOT / "data" / "calib")
    ap.add_argument("--clahe-clip", type=float, default=2.0)
    ap.add_argument("--clahe-grid", type=int, default=8)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline test only: random weights + random images (results are meaningless)")


def find_weights(arg: Path | None) -> Path:
    if arg:
        return arg
    for ext in ("*.safetensors", "*.pt", "*.pth", "*.bin", "*.ckpt"):
        found = sorted((ROOT / "weights").rglob(ext))
        found = [f for f in found if ".cache" not in f.parts]
        if found:
            return found[0]
    raise SystemExit("no weights found under weights/. Run python/scripts/download_weights.py first.")


def preprocess_from(args) -> Preprocess:
    return Preprocess(clahe_clip=args.clahe_clip, clahe_grid=args.clahe_grid, use_clahe=not args.no_clahe)


def setup(args, need_calib: bool = False):
    """Returns model (FP32, eval), test (X, y, paths), calib X or None."""
    torch.manual_seed(0)
    if args.smoke:
        print("SMOKE TEST: random weights and random images. Numbers below mean nothing.")
        model = build_model(None, args.arch)
        g = torch.Generator().manual_seed(0)
        X = torch.randn(48, 3, 224, 224, generator=g)
        y = torch.arange(48) % 4
        return model, (X, y, [f"rand{i}" for i in range(48)]), (torch.randn(16, 3, 224, 224, generator=g) if need_calib else None)
    model = build_model(find_weights(args.weights), args.arch, args.ema)
    pre = preprocess_from(args)
    test = load_tensor_set(args.test_dir, pre, ROOT / "build" / "cache")
    calib = None
    if need_calib:
        if not args.calib_dir.exists():
            raise SystemExit(f"{args.calib_dir} missing: run python/scripts/make_calibration_set.py "
                             "(calibration images must not come from the test set)")
        calib = load_tensor_set(args.calib_dir, pre, ROOT / "build" / "cache")[0]
    return model, test, calib


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
