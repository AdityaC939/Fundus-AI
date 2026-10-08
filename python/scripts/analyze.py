"""Step 7: plots and a plain-text summary from results/emulation.csv and the
FPGA resource reports.

    python python/scripts/analyze.py [--smoke]

Figures (results/figures/):
  sensitivity_change_by_disease.png  change in sensitivity vs FP32, every config,
                                     one panel per disease, 95% paired-bootstrap CI
  glaucoma_minus_dr.png              the research question directly: does glaucoma lose
                                     more (or less) sensitivity than DR? CI per config
  agreement_with_fp32.png            fraction of test images whose prediction is unchanged
  fpga_multiplier_cost.png           LUTs per multiplier on the GW1NZ-1, two synthesis mappings
No config is "picked as best" on the test set: every config is shown.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fundus.model import CLASSES  # noqa: E402

# reference palette (validated: adjacent CVD dE >= 9.2, normal-vision >= 27.6 on #fcfcfb)
FAMILY_COLOR = {"int": "#2a78d6", "posit": "#eb6834", "fp": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NICE = {"Normal": "Normal", "Diabetic_Retinopathy": "Diabetic retinopathy", "Cataract": "Cataract", "Glaucoma": "Glaucoma"}


def family(fmt: str) -> str:
    return "int" if fmt.startswith("int") else "posit" if fmt.startswith("posit") else "fp"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def read_rows(path: Path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def forest(ax, rows, key, title):
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        c = FAMILY_COLOR[family(r["format"])]
        lo, hi = r[key + "_ci_lo"] * 100, r[key + "_ci_hi"] * 100
        ax.plot([lo, hi], [y, y], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(r[key] * 100, y, "o", color=c, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["config"] for r in rows], fontsize=7, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    style(ax)


def legend(fig):
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, label=f) for f, c in FAMILY_COLOR.items()]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, ncol=3, labelcolor=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = "_smoke" if args.smoke else ""
    figs = ROOT / "results" / f"figures{tag}"
    figs.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_rows(ROOT / "results" / f"emulation{tag}.csv") if r["config"] != "fp32"]
    primary = [r for r in rows if "/" not in r["config"]]
    primary.sort(key=lambda r: (-r["bits"], ["int", "posit", "fp"].index(family(r["format"])), r["config"]))

    import numpy as np
    n_test = len(np.load(ROOT / "results" / f"probs{tag}" / "labels.npy"))
    # shared x-axis: the panels must be comparable, that is the research question
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.28 * len(primary) + 1.6), sharey=True, sharex=True,
                             facecolor=SURFACE)
    for ax, c in zip(axes, CLASSES):
        forest(ax, primary, f"d_sens_{c}", NICE[c])
        ax.set_xlabel("change in sensitivity vs FP32 (percentage points)", fontsize=8, color=INK2)
    fig.suptitle(f"Sensitivity lost per disease, every format (95% paired bootstrap CI, same {n_test} test images)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(figs / "sensitivity_change_by_disease.png", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(10, 0.28 * len(primary) + 1.6), sharey=True, sharex=True,
                             facecolor=SURFACE)
    forest(axes[0], primary, "glaucoma_minus_dr_d_sens", "Δ sensitivity: glaucoma minus DR")
    forest(axes[1], primary, "glaucoma_minus_dr_d_ptrue", "Δ true-class probability: glaucoma minus DR")
    for ax in axes:
        ax.set_xlabel("percentage points  (< 0: glaucoma hurt more)", fontsize=8, color=INK2)
    fig.suptitle("Does reduced precision hurt glaucoma more than diabetic retinopathy?",
                 fontsize=10, color=INK, x=0.01, ha="left")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figs / "glaucoma_minus_dr.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 0.28 * len(primary) + 1.2), facecolor=SURFACE)
    ys = list(range(len(primary)))[::-1]
    for y, r in zip(ys, primary):
        ax.barh(y, r["agreement_with_fp32"] * 100, color=FAMILY_COLOR[family(r["format"])], height=0.7)
        ax.text(r["agreement_with_fp32"] * 100 + 0.5, y, f"{r['agreement_with_fp32'] * 100:.1f}",
                va="center", fontsize=7, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["config"] for r in primary], fontsize=7, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel("test images with the same prediction as FP32 (%)", fontsize=8, color=INK2)
    style(ax)
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(figs / "agreement_with_fp32.png", dpi=200)

    comp = ROOT / "results" / "resources_components.csv"
    if comp.exists():
        crow = [r for r in read_rows(comp) if r["component"] == "multiplier"]
        fmts = list(dict.fromkeys(r["format"] for r in crow))
        fig, ax = plt.subplots(figsize=(6, 2.6), facecolor=SURFACE)
        for i, f in enumerate(fmts):
            for j, (mapping, alpha) in enumerate((("default", 1.0), ("booth", 0.45))):
                r = next(r for r in crow if r["format"] == f and r["mapping"] == mapping)
                y = len(fmts) - 1 - i + (0.18 if j == 0 else -0.18)
                ax.barh(y, r["LUT"], height=0.34, color=FAMILY_COLOR[family(f)], alpha=alpha)
                ax.text(r["LUT"] + 4, y, f"{int(r['LUT'])} ({mapping})", va="center", fontsize=7, color=INK2)
        ax.set_yticks(range(len(fmts))[::-1])
        ax.set_yticklabels(fmts, fontsize=8, color=INK)
        ax.set_xlabel("LUT4 per multiplier on the GW1NZ-1 (relative comparison only)", fontsize=8, color=INK2)
        ax.set_xlim(0, max(r["LUT"] for r in crow) * 1.35)
        style(ax)
        fig.tight_layout()
        fig.savefig(figs / "fpga_multiplier_cost.png", dpi=200)

    with open(ROOT / "results" / f"summary{tag}.txt", "w") as fh:
        for r in primary:
            line = (f"{r['config']:18s} acc {r['accuracy'] * 100:5.1f}%  agree {r['agreement_with_fp32'] * 100:5.1f}%  "
                    + "  ".join(f"{c[:4]} {r[f'd_sens_{c}'] * 100:+5.1f} [{r[f'd_sens_{c}_ci_lo'] * 100:+.1f},{r[f'd_sens_{c}_ci_hi'] * 100:+.1f}]"
                                for c in CLASSES))
            fh.write(line + "\n")
    print((ROOT / "results" / f"summary{tag}.txt").read_text())
    print(f"figures in {figs}")


if __name__ == "__main__":
    main()
