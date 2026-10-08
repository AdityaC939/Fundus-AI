"""FundusAI model: EfficientNetV2-S backbone + the custom head from the CREST deck.

    GAP(1280) -> BatchNorm -> Dropout 0.4 -> Linear 1280->512 -> SiLU
              -> BatchNorm -> Dropout 0.3 -> Linear 512->4

The fine-tuned weights live on Hugging Face (ACH2026/fundus-ai-weights), not in
GitHub. The exact module names in the checkpoint are not known in advance, so
`load_checkpoint` tries, in order:
  1. a strict load after stripping common wrappers/prefixes,
  2. a strict load after mapping the checkpoint's keys onto this model by
     position, which is only accepted if every tensor shape matches.
Whatever happens is printed. The real proof that the model is right is
reproducing the published test accuracy (scripts/baseline.py).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

CLASSES = ["Normal", "Diabetic_Retinopathy", "Cataract", "Glaucoma"]  # order used in the deck's plots
DEFAULT_ARCH = "tf_efficientnetv2_s"


class FundusNet(nn.Module):
    def __init__(self, arch: str = DEFAULT_ARCH, num_classes: int = 4):
        super().__init__()
        import timm
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)  # -> pooled 1280-d
        n = self.backbone.num_features
        self.head = nn.Sequential(
            nn.BatchNorm1d(n), nn.Dropout(0.4), nn.Linear(n, 512), nn.SiLU(),
            nn.BatchNorm1d(512), nn.Dropout(0.3), nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def _read_state_dict(path: Path, prefer_ema: bool) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(path))
    else:
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, nn.Module):
        sd = sd.state_dict()
    if isinstance(sd, dict):
        keys = ["model_ema", "ema", "state_dict_ema"] if prefer_ema else []
        keys += ["model_state_dict", "state_dict", "model", "net", "weights"]
        for k in keys:
            if k in sd and isinstance(sd[k], dict):
                print(f"[load] using checkpoint['{k}']")
                sd = sd[k]
                break
            if k in sd and isinstance(sd[k], nn.Module):
                sd = sd[k].state_dict()
                break
    sd = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    for prefix in ("module.", "_orig_mod.", "model.", "net."):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
            print(f"[load] stripped prefix '{prefix}'")
    return sd


def load_checkpoint(model: nn.Module, path: Path, prefer_ema: bool = False) -> str:
    sd = _read_state_dict(Path(path), prefer_ema)
    target = model.state_dict()
    try:
        model.load_state_dict(sd, strict=True)
        return "strict"
    except RuntimeError as e:
        first_error = str(e).splitlines()[0]
    src = [(k, v) for k, v in sd.items() if not k.endswith("num_batches_tracked")]
    dst = [k for k in target if not k.endswith("num_batches_tracked")]
    if len(src) == len(dst) and all(v.shape == target[k].shape for (_, v), k in zip(src, dst)):
        mapped = {k: v for (_, v), k in zip(src, dst)}
        model.load_state_dict(mapped, strict=False)
        print(f"[load] keys did not match by name ({first_error}); mapped {len(dst)} tensors by "
              f"position, all shapes agree. Example: '{src[0][0]}' -> '{dst[0]}', '{src[-1][0]}' -> '{dst[-1]}'")
        return "by-position"
    shapes = "\n".join(f"  {k}: {tuple(v.shape)}" for k, v in list(sd.items())[:15])
    raise RuntimeError(
        f"Could not load {path}: {first_error}\ncheckpoint has {len(src)} tensors, model expects "
        f"{len(dst)}. First checkpoint tensors:\n{shapes}\n"
        "Run python/scripts/inspect_checkpoint.py and adjust FundusNet (or --arch) to match.")


def build_model(weights: Path | None, arch: str = DEFAULT_ARCH, prefer_ema: bool = False) -> nn.Module:
    model = FundusNet(arch)
    if weights is not None:
        how = load_checkpoint(model, weights, prefer_ema)
        print(f"[load] {weights} loaded ({how}) into {arch}")
    return model.eval()


# ----------------------------------------------------------------------------
# BatchNorm folding (what any real low-precision deployment does before
# quantizing weights). Verified numerically by `check_folding`.
# ----------------------------------------------------------------------------

def _bn_affine(bn):
    s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    t = bn.bias.detach() - bn.running_mean * s
    return s, t


def _make_identity(bn):
    with torch.no_grad():
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0 - bn.eps)   # so that sqrt(var + eps) == 1 exactly
        bn.weight.fill_(1.0)
        bn.bias.zero_()


@torch.no_grad()
def fold_batchnorm(model: nn.Module) -> int:
    """Fold Conv2d->BatchNorm2d (incl. timm's BatchNormAct2d, whose activation is kept)
    and BatchNorm1d->[Dropout]->Linear. Returns the number of folds."""
    n = 0
    for parent in model.modules():
        children = list(parent.named_children())
        for i, (_, mod) in enumerate(children):
            # conv followed directly by its batch norm
            if isinstance(mod, nn.Conv2d) and i + 1 < len(children):
                bn = children[i + 1][1]
                if isinstance(bn, nn.BatchNorm2d) and bn.track_running_stats:
                    s, t = _bn_affine(bn)
                    mod.weight.mul_(s.view(-1, 1, 1, 1))
                    if mod.bias is None:
                        mod.bias = nn.Parameter(t.clone())
                    else:
                        mod.bias.mul_(s).add_(t)
                    _make_identity(bn)
                    n += 1
            # batch norm (1d) feeding a linear layer, possibly through dropout
            if isinstance(mod, nn.BatchNorm1d):
                j = i + 1
                while j < len(children) and isinstance(children[j][1], (nn.Dropout, nn.Identity)):
                    j += 1
                if j < len(children) and isinstance(children[j][1], nn.Linear):
                    lin = children[j][1]
                    s, t = _bn_affine(mod)
                    lin.bias.add_(lin.weight @ t)
                    lin.weight.mul_(s.view(1, -1))
                    _make_identity(mod)
                    n += 1
    return n


@torch.no_grad()
def check_folding(original: nn.Module, folded: nn.Module, x: torch.Tensor, strict: bool = True) -> float:
    """Max logit change relative to the logit range. Folding is exact algebra, so
    only FP32 rounding should remain (~1e-6 for a trained network)."""
    a, b = original(x), folded(x)
    d = ((a - b).abs().max() / a.abs().max().clamp(min=1e-6)).item()
    if d > 1e-3 and strict:
        raise AssertionError(f"BN folding changed the logits by {d:.2e} (relative)")
    return d
