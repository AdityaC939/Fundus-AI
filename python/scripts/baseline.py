"""Step 1b: prove the downloaded model is the fine-tuned FundusAI model by reproducing
the published held-out result (95.42%, confusion matrix on 633 test images).

    python python/scripts/baseline.py [--weights FILE] [--arch NAME] [--ema]

Also checks that BatchNorm folding (used by every quantized run) leaves the
predictions unchanged. Writes results/baseline.json.
"""
import argparse
import copy
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402

from fundus import metrics  # noqa: E402
from fundus.common import REFERENCE_ACC, REFERENCE_CM, add_common_args, save_json, setup  # noqa: E402
from fundus.model import CLASSES, check_folding, fold_batchnorm  # noqa: E402
from fundus.quantsim import predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    args = ap.parse_args()
    model, (X, y, paths), _ = setup(args)
    y = y.numpy()

    counts = np.bincount(y, minlength=4)
    ref_counts = np.array(REFERENCE_CM).sum(1)
    print(f"test images per class {dict(zip(CLASSES, counts.tolist()))}")
    if not args.smoke and not np.array_equal(counts, ref_counts):
        print(f"WARNING: the published test set has {dict(zip(CLASSES, ref_counts.tolist()))}. "
              "A different split cannot reproduce the published numbers exactly.")

    probs = predict(model, X, device=args.device).numpy()
    s = metrics.summarize(y, probs)
    cm = metrics.confusion(y, probs.argmax(1))
    print("\nconfusion matrix (rows true, cols predicted):")
    print(cm)
    print("published:")
    print(np.array(REFERENCE_CM))
    print(f"accuracy {s['accuracy']:.4f}  (published {REFERENCE_ACC:.4f})  macro F1 {s['macro_f1']:.4f}")

    exact = np.array_equal(cm, np.array(REFERENCE_CM))
    close = abs(s["accuracy"] - REFERENCE_ACC) * len(y) <= 3
    if exact:
        verdict = "REPRODUCED EXACTLY"
    elif close:
        verdict = "REPRODUCED within 3 images (check preprocessing details before going on)"
    else:
        verdict = "NOT REPRODUCED"
        best = max(itertools.permutations(range(4)), key=lambda p: np.trace(cm[:, list(p)]))
        if best != (0, 1, 2, 3):
            print(f"hint: accuracy would be {np.trace(cm[:, list(best)]) / len(y):.3f} if the model's output "
                  f"order were {[CLASSES[i] for i in np.argsort(best)]}. Check the class order in the Space code.")
        print("other usual causes: CLAHE parameters, --arch (tf_efficientnetv2_s vs efficientnetv2_s), "
              "--ema, resize/normalisation order, or a different test split.")
    print(f"\nVERDICT: {verdict}")

    folded = copy.deepcopy(model)
    n = fold_batchnorm(folded)
    d = check_folding(model.to("cpu"), folded, X[:8], strict=not args.smoke)
    fprobs = predict(folded, X, device=args.device).numpy()
    same = float((fprobs.argmax(1) == probs.argmax(1)).mean())
    print(f"BN folding: {n} layers folded, max logit change {d:.2e}, identical predictions {same:.4f}")

    save_json({"verdict": verdict, "summary": s, "confusion": cm.tolist(), "published_confusion": REFERENCE_CM,
               "bn_folds": n, "bn_fold_max_logit_change": d, "bn_fold_same_pred": same,
               "weights": str(args.weights), "arch": args.arch, "clahe": [args.clahe_clip, args.clahe_grid],
               "smoke": args.smoke},
              ROOT / "results" / ("baseline_smoke.json" if args.smoke else "baseline.json"))


if __name__ == "__main__":
    main()
