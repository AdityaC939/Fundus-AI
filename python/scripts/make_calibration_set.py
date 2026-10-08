"""Build the calibration set (activation ranges for int / scaled formats) from the
full Kaggle dataset, guaranteeing that no test image (or near-duplicate of one)
gets in. The test set is never used for any tuning.

    python python/scripts/make_calibration_set.py --dataset-root PATH/TO/kaggle/dataset

The Kaggle dataset (gunavenkatdoddi/preprocessed-eye-diseases-fundus-images) has
one folder per class. Copies N images per class into data/calib/<class>/ and
writes results/calib_manifest.csv. Also reports how many test images have a
near-duplicate elsewhere in the dataset (a data-leakage check worth reporting).
"""
import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from fundus.data import class_of_folder, dhash, file_sha1, list_images  # noqa: E402
from fundus.model import CLASSES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, default=ROOT / "data" / "test")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "calib")
    ap.add_argument("--per-class", type=int, default=32)
    ap.add_argument("--near-dup-bits", type=int, default=10, help="dHash Hamming distance counted as a near-duplicate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    test = list_images(args.test_dir)
    test_sha = {file_sha1(p) for p, _ in test}
    test_dh = [dhash(p) for p, _ in test]
    print(f"{len(test)} test images hashed")

    pool = {c: [] for c in range(4)}
    n_exact = n_near = 0
    near_test = set()
    for d in sorted(p for p in args.dataset_root.iterdir() if p.is_dir()):
        try:
            c = class_of_folder(d.name)
        except ValueError:
            print(f"skipping folder {d.name}")
            continue
        for f in sorted(d.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            if file_sha1(f) in test_sha:
                n_exact += 1
                continue
            h = dhash(f)
            hits = [i for i, t in enumerate(test_dh) if bin(h ^ t).count("1") <= args.near_dup_bits]
            if hits:
                n_near += 1
                near_test.update(hits)
                continue
            pool[c].append(f)

    print(f"excluded {n_exact} exact copies of test images and {n_near} near-duplicates")
    print(f"{len(near_test)} of {len(test)} test images have a near-duplicate outside the test folder "
          "(report this: if those were in training, the published accuracy is optimistic)")

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c, files in pool.items():
        pick = rng.sample(files, min(args.per_class, len(files)))
        dst = args.out / CLASSES[c]
        dst.mkdir(exist_ok=True)
        for f in pick:
            shutil.copy2(f, dst / f.name)
            rows.append({"class": CLASSES[c], "source": str(f), "sha1": file_sha1(f)})
        print(f"  {CLASSES[c]}: {len(pick)} calibration images (pool {len(files)})")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "calib_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["class", "source", "sha1"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
