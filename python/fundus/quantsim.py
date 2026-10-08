"""Software emulation of low-precision inference ("fake quantization").

What is emulated, exactly:
  * BatchNorm is folded into the preceding conv / following linear layer first,
    as a real deployment would do.
  * Every Conv2d and Linear layer gets its WEIGHTS and its INPUT ACTIVATIONS
    rounded to the format (bit-exact rounding from fundus.formats).
  * The products and their sum are then computed in FP32. The FPGA computes the
    same sum exactly (quire / Kulisch / int32); the FP32 sum differs from it only
    by FP32 rounding (relative ~1e-7), which extract_layers.py measures on real
    layers so the claim is checked, not assumed.
  * Nonlinearities (SiLU, sigmoid in squeeze-excite), pooling, residual adds and
    the softmax stay in FP32. Layer outputs are not separately rounded; they are
    rounded when they become the next layer's input.

Scaling ("how real values are mapped into the format"):
  int:    weights per output channel  w_scale = amax / qmax
          activations per tensor      a_scale = calibrated amax / qmax
  posit:  'native' no scaling (uses the format's own tapered range)
          'pow2'   per-tensor power-of-two scale putting the RMS near 1, where
                   posits are most accurate (a shift: free in hardware)
  fp:     'native' no scaling, values beyond +-max saturate
          'amax'   per-tensor scale mapping amax to the format max (standard FP8 practice)
Activation statistics come from calibration images that are NOT in the test set.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from .formats import IntFormat, get_format


@dataclass(frozen=True)
class QuantConfig:
    name: str              # label used in tables / plots
    fmt: str               # 'fp32', 'int8', 'posit8', 'fp8_e4m3', ...
    scaling: str = "auto"  # int: 'channel'; posit: 'native' | 'pow2'; fp: 'native' | 'amax'
    weights: bool = True
    acts: bool = True
    keep_first_last_fp32: bool = False

    @property
    def bits(self) -> int:
        if self.fmt == "fp32":
            return 32
        f = get_format(self.fmt)
        return f.bits


def default_configs() -> list[QuantConfig]:
    """Pre-registered primary grid: every format x scaling, weights + activations."""
    cfgs = [QuantConfig("fp32", "fp32")]
    for b in (8, 6, 4):
        cfgs.append(QuantConfig(f"int{b}", f"int{b}", "channel"))
        cfgs.append(QuantConfig(f"posit{b}", f"posit{b}", "native"))
        cfgs.append(QuantConfig(f"posit{b}-pow2", f"posit{b}", "pow2"))
    for fp in ("fp8_e4m3", "fp8_e5m2", "fp6_e3m2", "fp6_e2m3", "fp4_e2m1"):
        cfgs.append(QuantConfig(fp, fp, "native"))
        cfgs.append(QuantConfig(f"{fp}-amax", fp, "amax"))
    return cfgs


def ablation_configs(base: list[QuantConfig]) -> list[QuantConfig]:
    """Secondary analyses: where does the loss come from (weights vs activations,
    first/last layer)? Run for every non-fp32 primary config."""
    out = []
    for c in base:
        if c.fmt == "fp32":
            continue
        out.append(QuantConfig(c.name + "/W-only", c.fmt, c.scaling, True, False))
        out.append(QuantConfig(c.name + "/A-only", c.fmt, c.scaling, False, True))
        out.append(QuantConfig(c.name + "/first-last-fp32", c.fmt, c.scaling, True, True, True))
    return out


def quant_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


@torch.no_grad()
def calibrate(model: nn.Module, X: torch.Tensor, batch: int = 32) -> dict:
    """Per-layer input statistics (amax, rms) on calibration images, FP32 model."""
    stats, hooks = {}, []
    for name, m in quant_layers(model):
        def hook(mod, inp, name=name):
            x = inp[0].detach().float()
            s = stats.setdefault(name, {"amax": 0.0, "sumsq": 0.0, "n": 0})
            s["amax"] = max(s["amax"], x.abs().max().item())
            s["sumsq"] += x.pow(2).sum().item()
            s["n"] += x.numel()
        hooks.append(m.register_forward_pre_hook(hook))
    for i in range(0, len(X), batch):
        model(X[i:i + batch])
    for h in hooks:
        h.remove()
    return {k: {"amax": v["amax"], "rms": math.sqrt(v["sumsq"] / max(v["n"], 1))} for k, v in stats.items()}


def _pow2_scale(rms: float) -> float:
    """Scale s such that x / s has RMS within [2^-0.5, 2^0.5): s = 2^round(log2 rms)."""
    return 2.0 ** round(math.log2(rms)) if rms > 0 else 1.0


class _ActQuant:
    def __init__(self, fmt, scale):
        self.fmt, self.scale = fmt, scale

    def __call__(self, mod, inp):
        x = inp[0]
        if self.scale == 1.0:
            q = self.fmt.quantize_torch(x)
        else:
            q = self.fmt.quantize_torch(x / self.scale) * self.scale
        return (q,) + tuple(inp[1:])


def weight_quant(w: torch.Tensor, cfg: QuantConfig) -> torch.Tensor:
    fmt = get_format(cfg.fmt)
    if isinstance(fmt, IntFormat):
        amax = w.abs().reshape(w.shape[0], -1).amax(dim=1).clamp(min=1e-12)
        s = (amax / fmt.qmax).view(-1, *([1] * (w.dim() - 1)))
        return fmt.quantize_torch(w / s) * s
    if cfg.scaling == "native":
        return fmt.quantize_torch(w)
    if cfg.scaling == "pow2":
        s = _pow2_scale(w.pow(2).mean().sqrt().item())
    elif cfg.scaling == "amax":
        s = w.abs().max().item() / fmt.max
    else:
        raise ValueError(cfg.scaling)
    return fmt.quantize_torch(w / s) * s


def act_scale(cfg: QuantConfig, st: dict) -> float:
    fmt = get_format(cfg.fmt)
    if isinstance(fmt, IntFormat):
        return max(st["amax"], 1e-12) / fmt.qmax
    if cfg.scaling == "native":
        return 1.0
    if cfg.scaling == "pow2":
        return _pow2_scale(st["rms"])
    if cfg.scaling == "amax":
        return max(st["amax"], 1e-12) / fmt.max
    raise ValueError(cfg.scaling)


def quantize_model(folded: nn.Module, cfg: QuantConfig, calib: dict) -> nn.Module:
    """Returns a quantized copy of a BN-folded FP32 model."""
    model = copy.deepcopy(folded).eval()
    if cfg.fmt == "fp32":
        return model
    layers = quant_layers(model)
    skip = {layers[0][0], layers[-1][0]} if cfg.keep_first_last_fp32 else set()
    fmt = get_format(cfg.fmt)
    with torch.no_grad():
        for name, m in layers:
            if name in skip:
                continue
            if cfg.weights:
                m.weight.copy_(weight_quant(m.weight, cfg))
            if cfg.acts:
                m.register_forward_pre_hook(_ActQuant(fmt, act_scale(cfg, calib[name])))
    return model


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch: int = 32, device: str = "cpu") -> torch.Tensor:
    model = model.to(device)
    out = [torch.softmax(model(X[i:i + batch].to(device)).float(), 1).cpu() for i in range(0, len(X), batch)]
    return torch.cat(out)
