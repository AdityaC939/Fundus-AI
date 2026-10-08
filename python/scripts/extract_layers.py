"""Step 6: pull real dot products out of FundusAI for the FPGA layer self-test.

    python python/scripts/extract_layers.py [--seed 0] [--per-layer 2]

For each hardware format (int8, posit8, fp8_e4m3, fp8_e5m2) this:
  1. picks layers from early / middle / late in the network (incl. a depthwise
     conv and the final classifier layer),
  2. runs a CALIBRATION image (never a test image) through the BN-folded model,
  3. takes the real input patch and weight row for a few random output positions,
  4. quantizes them exactly as emulate.py does and stores the 8-bit codes,
  5. checks the claim emulate.py rests on: the FP32-emulated layer output equals
     the exact (quire / Kulisch / int32) dot product to within FP32 rounding.

Writes results/layer_data/<fmt>.npz (feed to gen_selftest.py / fpga/build.py
with --layers) and results/layer_data/emulation_vs_exact.json.
"""
import argparse
import copy
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from fundus import golden, hexgen  # noqa: E402
from fundus.common import add_common_args, save_json, setup  # noqa: E402
from fundus.formats import IntFormat, get_format  # noqa: E402
from fundus.model import fold_batchnorm  # noqa: E402
from fundus.quantsim import QuantConfig, act_scale, calibrate, quant_layers  # noqa: E402

HW_CONFIGS = {
    "int8": QuantConfig("int8", "int8", "channel"),
    "posit8": QuantConfig("posit8-pow2", "posit8", "pow2"),
    "fp8_e4m3": QuantConfig("fp8_e4m3-amax", "fp8_e4m3", "amax"),
    "fp8_e5m2": QuantConfig("fp8_e5m2-amax", "fp8_e5m2", "amax"),
}


def pick_layers(model):
    """One layer of each kind, early to late: stem conv, an early fused 3x3 conv,
    a middle 1x1 projection, a depthwise 3x3, a squeeze-excite 1x1, the last 1x1
    conv (conv_head) and the final classifier layer."""
    layers = quant_layers(model)
    names = [n for n, _ in layers]
    by_name = dict(layers)

    def first(pred, pool):
        return next((n for n in pool if pred(n, by_name[n])), None)

    convs = [n for n in names if isinstance(by_name[n], nn.Conv2d)]
    mid = convs[len(convs) // 3:]
    chosen = [
        convs[0],
        first(lambda n, m: n.endswith("conv_exp") and m.kernel_size == (3, 3), convs),
        first(lambda n, m: n.endswith("conv_pwl"), mid),
        first(lambda n, m: m.groups > 1 and m.groups == m.in_channels, mid),
        first(lambda n, m: ".se." in n and n.endswith("conv_reduce"), mid),
        first(lambda n, m: n.endswith("conv_head"), convs),
        [n for n in names if isinstance(by_name[n], nn.Linear)][-1],
    ]
    out = []
    for n in chosen:
        if n is not None and n not in out:
            out.append(n)
    return [(n, by_name[n]) for n in out]


def padded_input(m: nn.Conv2d, x):
    if type(m).__name__ == "Conv2dSame":
        from timm.layers.padding import pad_same
        return pad_same(x, m.kernel_size, m.stride, m.dilation)
    ph, pw = m.padding if isinstance(m.padding, tuple) else (0, 0)
    return F.pad(x, (pw, pw, ph, ph))


def codes_and_scales(x, w, cfg, st):
    """Quantize activation vector x and weight vector w; return (a_codes, b_codes, sx, sw)."""
    fmt = get_format(cfg.fmt)
    sx = act_scale(cfg, st)
    if isinstance(fmt, IntFormat):
        sw = max(float(np.abs(w).max()), 1e-12) / fmt.qmax
        a = np.clip(np.round(x / sx), -fmt.qmax, fmt.qmax).astype(np.int64) & 0xFF
        b = np.clip(np.round(w / sw), -fmt.qmax, fmt.qmax).astype(np.int64) & 0xFF
        return a, b, sx, sw
    if cfg.scaling == "pow2":
        sw = 2.0 ** round(np.log2(np.sqrt(np.mean(w ** 2))))
    elif cfg.scaling == "amax":
        sw = float(np.abs(w).max()) / fmt.max
    else:
        sw = 1.0
    return fmt.encode_np(x / sx) & 0xFF, fmt.encode_np(w / sw) & 0xFF, sx, sw


def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--per-layer", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    model, _, Xcal = setup(args, need_calib=True)
    folded = copy.deepcopy(model)
    fold_batchnorm(folded)
    calib = calibrate(folded, Xcal)
    layers = pick_layers(folded)
    rng = np.random.default_rng(args.seed)

    captured = {}
    hooks = [m.register_forward_pre_hook(lambda mod, inp, n=n: captured.__setitem__(n, inp[0].detach()))
             for n, m in layers]
    with torch.no_grad():
        folded(Xcal[:1])
    for h in hooks:
        h.remove()

    out_dir = ROOT / "results" / ("layer_data_smoke" if args.smoke else "layer_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for fmt_name, cfg in HW_CONFIGS.items():
        fmt = get_format(cfg.fmt)
        arrays, meta, worst = {}, [], 0.0
        rec = 0
        # Round-robin over layers (sample 0 of every layer, then sample 1, ...), so if
        # the 4096-word ROM runs out it is extra samples that get dropped, not late layers.
        for _, (name, m) in [(s, l) for s in range(args.per_layer) for l in layers]:
            x = captured[name][0]                                         # one image
            W = m.weight.detach()
            oc = int(rng.integers(W.shape[0]))
            if isinstance(m, nn.Linear):
                xv, wv, where = x.reshape(-1).numpy(), W[oc].numpy(), f"out {oc}"
            else:
                xp = padded_input(m, x[None])
                cols = F.unfold(xp, m.kernel_size, dilation=m.dilation, stride=m.stride)[0]
                g = oc // (W.shape[0] // m.groups)
                cin = W.shape[1]
                kk = m.kernel_size[0] * m.kernel_size[1]
                pos = int(rng.integers(cols.shape[1]))
                xv = cols[g * cin * kk:(g + 1) * cin * kk, pos].numpy()
                wv = W[oc].reshape(-1).numpy()
                where = f"out ch {oc}, position {pos}"
            a, b, sx, sw = codes_and_scales(xv.astype(np.float64), wv.astype(np.float64), cfg, calib[name])
            # emulation path: dequantized values, FP32 sum (what emulate.py computes)
            if isinstance(fmt, IntFormat):
                xq = (((a + 128) % 256) - 128) * sx
                wq = (((b + 128) % 256) - 128) * sw
            else:
                xq = np.array([float(golden.decode(fmt_name, int(c))) for c in a]) * sx
                wq = np.array([float(golden.decode(fmt_name, int(c))) for c in b]) * sw
            emul = float(torch.dot(torch.tensor(xq, dtype=torch.float32), torch.tensor(wq, dtype=torch.float32)))
            exact = sum((golden.decode(fmt_name, int(p)) * golden.decode(fmt_name, int(q))
                         for p, q in zip(a, b)), Fraction(0)) * Fraction(sx) * Fraction(sw)
            scale_ref = float(np.abs(xq).dot(np.abs(wq))) or 1.0
            rel = abs(emul - float(exact)) / scale_ref
            worst = max(worst, rel)
            arrays[f"a_{rec}"], arrays[f"b_{rec}"] = a.astype(np.uint8), b.astype(np.uint8)
            meta.append({"record": rec, "layer": name, "where": where, "K": len(a),
                         "act_scale": sx, "weight_scale": sw, "emulation_rel_error": rel})
            rec += 1
        np.savez(out_dir / f"{fmt_name}.npz", **arrays)
        fits = len(hexgen.records_that_fit(fmt_name, [list(zip(arrays[f"a_{i}"], arrays[f"b_{i}"])) for i in range(rec)]))
        for mrec in meta:
            mrec["in_rom"] = mrec["record"] < fits
        report[fmt_name] = {"config": cfg.name, "records": meta, "max_rel_error_emulation_vs_exact": worst}
        print(f"{fmt_name:9s} {rec} dot products from {len(layers)} layers ({fits} fit one ROM image; "
              f"use --seed for further batches); "
              f"emulation vs exact: max relative error {worst:.2e} (of sum |x||w|)")
    save_json(report, out_dir / "emulation_vs_exact.json")
    print(f"layers used: {[n for n, _ in layers]}")


if __name__ == "__main__":
    main()
