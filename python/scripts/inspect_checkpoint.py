"""Print what is inside a checkpoint and whether it loads into FundusNet.

    python python/scripts/inspect_checkpoint.py weights/hf_weights/<file>
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from fundus.model import DEFAULT_ARCH, _read_state_dict, build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    args = ap.parse_args()
    if args.checkpoint.suffix == ".onnx":
        sys.exit("ONNX file: look for a .pt/.pth/.safetensors in the repo first. If ONNX is all there is, "
                 "convert with onnx2torch (pip install onnx2torch) and note it in the write-up.")
    sd = _read_state_dict(args.checkpoint, prefer_ema=False)
    n_params = sum(v.numel() for k, v in sd.items() if "running" not in k and "num_batches" not in k)
    print(f"{len(sd)} tensors, {n_params / 1e6:.2f} M parameters")
    for k, v in list(sd.items())[:8] + [("...", None)] + list(sd.items())[-10:]:
        print(f"  {k}" + (f"  {tuple(v.shape)}  {v.dtype}" if v is not None else ""))
    heads = [k for k, v in sd.items() if v.dim() == 2]
    print("2-D (linear) tensors:", [(k, tuple(sd[k].shape)) for k in heads])
    build_model(args.checkpoint, args.arch)
    print("OK: loads into FundusNet. Next: python python/scripts/baseline.py")


if __name__ == "__main__":
    main()
