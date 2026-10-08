"""Metrics and statistics for the precision study.

With ~150 test images per class, one image is ~0.7 percentage points of
sensitivity and a 95% CI on a sensitivity near 0.92 is roughly +-4 points.
So every comparison against FP32 is PAIRED (same images) and comes with:
  * a stratified paired bootstrap CI for the difference, and
  * an exact McNemar test (images that flip correct <-> wrong),
plus continuous measures that are far more sensitive than accuracy:
prediction agreement with FP32 and the mean drop in true-class probability.
"""
from __future__ import annotations

import math

import numpy as np

from .model import CLASSES

HIGH_COST = [(1, 0), (3, 0)]   # (true, predicted): DR -> Normal, Glaucoma -> Normal


def confusion(y, pred, k=4):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y, pred), 1)
    return cm


def summarize(y, probs) -> dict:
    pred = probs.argmax(1)
    cm = confusion(y, pred)
    out = {"accuracy": float((pred == y).mean())}
    f1s = []
    for c, name in enumerate(CLASSES):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * sens / max(prec + sens, 1e-12)
        f1s.append(f1)
        out[f"sens_{name}"] = float(sens)
        out[f"spec_{name}"] = float(spec)
        out[f"f1_{name}"] = float(f1)
        out[f"ptrue_{name}"] = float(probs[y == c, c].mean())
    out["macro_f1"] = float(np.mean(f1s))
    out["miss_DR_as_Normal"] = int(cm[1, 0])
    out["miss_Glaucoma_as_Normal"] = int(cm[3, 0])
    return out


def mcnemar_exact(ref_ok, q_ok) -> float:
    """Two-sided exact McNemar p-value on paired correctness."""
    b = int(np.sum(ref_ok & ~q_ok))   # FP32 right, quantized wrong
    c = int(np.sum(~ref_ok & q_ok))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def compare(y, ref_probs, q_probs, n_boot=10000, seed=0) -> dict:
    """Paired comparison of a quantized run against FP32 on the same images."""
    rng = np.random.default_rng(seed)
    ref_pred, q_pred = ref_probs.argmax(1), q_probs.argmax(1)
    ref_ok, q_ok = ref_pred == y, q_pred == y
    out = {
        "agreement_with_fp32": float((ref_pred == q_pred).mean()),
        "kl_fp32_to_q": float(np.mean(np.sum(ref_probs * (np.log(ref_probs + 1e-12) - np.log(q_probs + 1e-12)), 1))),
        "p_mcnemar_overall": mcnemar_exact(ref_ok, q_ok),
    }
    # stratified paired bootstrap: resample images within each true class
    idx_by_class = [np.nonzero(y == c)[0] for c in range(len(CLASSES))]
    d_sens = np.zeros((n_boot, len(CLASSES)))
    d_ptrue = np.zeros((n_boot, len(CLASSES)))
    d_acc = np.zeros(n_boot)
    for b in range(n_boot):
        tot_ref = tot_q = 0
        for c, idx in enumerate(idx_by_class):
            s = rng.choice(idx, size=len(idx), replace=True)
            r, q = ref_ok[s].sum(), q_ok[s].sum()
            d_sens[b, c] = (q - r) / len(idx)
            d_ptrue[b, c] = q_probs[s, c].mean() - ref_probs[s, c].mean()
            tot_ref += r
            tot_q += q
        d_acc[b] = (tot_q - tot_ref) / len(y)

    def ci(a):
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    out["d_accuracy"] = float(q_ok.mean() - ref_ok.mean())
    out["d_accuracy_ci"] = ci(d_acc)
    pv = {}
    for c, name in enumerate(CLASSES):
        m = y == c
        out[f"d_sens_{name}"] = float(q_ok[m].mean() - ref_ok[m].mean())
        out[f"d_sens_{name}_ci"] = ci(d_sens[:, c])
        out[f"d_ptrue_{name}"] = float(q_probs[m, c].mean() - ref_probs[m, c].mean())
        out[f"d_ptrue_{name}_ci"] = ci(d_ptrue[:, c])
        pv[name] = mcnemar_exact(ref_ok[m], q_ok[m])
        out[f"p_mcnemar_{name}"] = pv[name]
    for name, p in holm(pv).items():
        out[f"p_holm_{name}"] = p
    # The research question: does the loss differ between glaucoma and DR?
    g, d = CLASSES.index("Glaucoma"), CLASSES.index("Diabetic_Retinopathy")
    out["glaucoma_minus_dr_d_sens"] = out["d_sens_Glaucoma"] - out["d_sens_Diabetic_Retinopathy"]
    out["glaucoma_minus_dr_d_sens_ci"] = ci(d_sens[:, g] - d_sens[:, d])
    out["glaucoma_minus_dr_d_ptrue"] = out["d_ptrue_Glaucoma"] - out["d_ptrue_Diabetic_Retinopathy"]
    out["glaucoma_minus_dr_d_ptrue_ci"] = ci(d_ptrue[:, g] - d_ptrue[:, d])
    return out
