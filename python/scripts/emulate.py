"""Step 2 (headline result): run the test set through every number format.

    python python/scripts/emulate.py                 # pre-registered primary grid
    python python/scripts/emulate.py --ablations     # + weights-only / acts-only / first-last-fp32
    python python/scripts/emulate.py --only int8,posit8

Writes, per config, results/probs/<name>.npy (softmax per test image) and
results/emulation.csv (one row per config: accuracy, macro F1, per-disease
sensitivity/specificity, paired deltas vs FP32 with bootstrap CIs and McNemar p).
Then run analyze.py for the plots.
"""
import argparse
import copy
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fundus import metrics  # noqa: E402
from fundus.common import add_common_args, save_json, setup  # noqa: E402
from fundus.model import check_folding, fold_batchnorm  # noqa: E402
from fundus.quantsim import ablation_configs, calibrate, default_configs, predict, quantize_model  # noqa: E402


def flatten(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, tuple):
            out[k + "_lo"], out[k + "_hi"] = v
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--only", help="comma-separated config names")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    tag = "_smoke" if args.smoke else ""
    model, (X, y, paths), Xcal = setup(args, need_calib=True)
    y_np = y.numpy()
    folded = copy.deepcopy(model)
    n_folds = fold_batchnorm(folded)
    check_folding(model, folded, X[:4], strict=not args.smoke)
    print(f"BN folded into {n_folds} layers")
    calib = calibrate(folded, Xcal)
    save_json(calib, ROOT / "results" / f"calibration_stats{tag}.json")

    cfgs = default_configs()
    if args.ablations:
        cfgs += ablation_configs(cfgs)
    if args.only:
        keep = set(args.only.split(",")) | {"fp32"}
        cfgs = [c for c in cfgs if c.name in keep]

    probs_dir = ROOT / "results" / f"probs{tag}"
    probs_dir.mkdir(parents=True, exist_ok=True)
    np.save(probs_dir / "labels.npy", y_np)
    (probs_dir / "paths.txt").write_text("\n".join(paths))

    rows, ref = [], None
    for cfg in cfgs:
        t0 = time.time()
        torch.manual_seed(0)
        qm = quantize_model(folded, cfg, calib)
        p = predict(qm, X, device=args.device).numpy()
        np.save(probs_dir / f"{cfg.name.replace('/', '__')}.npy", p)
        if cfg.fmt == "fp32":
            ref = p
        row = {"config": cfg.name, "format": cfg.fmt, "bits": cfg.bits, "scaling": cfg.scaling,
               "weights_q": cfg.weights, "acts_q": cfg.acts, "first_last_fp32": cfg.keep_first_last_fp32}
        row.update(metrics.summarize(y_np, p))
        row.update(flatten(metrics.compare(y_np, ref, p, n_boot=args.n_boot)))
        rows.append(row)
        print(f"{cfg.name:28s} acc {row['accuracy']:.4f}  agree {row['agreement_with_fp32']:.4f}  "
              f"sens DR {row['sens_Diabetic_Retinopathy']:.3f} Glau {row['sens_Glaucoma']:.3f}  "
              f"({time.time() - t0:.0f}s)")

    with open(ROOT / "results" / f"emulation{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/emulation{tag}.csv")


if __name__ == "__main__":
    main()
