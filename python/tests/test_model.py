"""BatchNorm folding and quantization plumbing (no trained weights needed)."""
import copy

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
import torch.nn as nn  # noqa: E402

from fundus.model import FundusNet, fold_batchnorm  # noqa: E402
from fundus.quantsim import QuantConfig, calibrate, quantize_model  # noqa: E402


def _randomize_bn(model):
    g = torch.Generator().manual_seed(1)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            n = m.num_features
            m.running_mean.copy_(torch.rand(n, generator=g) - 0.5)
            m.running_var.copy_(torch.rand(n, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(n, generator=g) + 0.5)
            m.bias.data.copy_(torch.rand(n, generator=g) * 0.4 - 0.2)


@torch.no_grad()
def test_fold_timm_blocks_exact():
    # The first stages of EfficientNetV2-S contain every block type (ConvBnAct,
    # EdgeResidual, InvertedResidual with depthwise + SE); check folding on them
    # with non-trivial BN statistics.
    torch.manual_seed(0)
    m = FundusNet().eval()
    _randomize_bn(m)
    f = copy.deepcopy(m)
    assert fold_batchnorm(f) > 50
    # Compare block by block on identical inputs, so FP32 rounding cannot compound
    # through a (badly conditioned) random network.
    x = torch.randn(2, 3, 96, 96)
    a = m.backbone.bn1(m.backbone.conv_stem(x))
    b = f.backbone.bn1(f.backbone.conv_stem(x))
    assert ((a - b).abs().max() / a.abs().max()) < 1e-5
    for sa, sb in zip(m.backbone.blocks, f.backbone.blocks):
        for ba, bb in zip(sa, sb):
            a = a / a.abs().max()                 # keep activations O(1)
            ra, rb = ba(a), bb(a)
            assert ((ra - rb).abs().max() / ra.abs().max()) < 1e-4, type(ba).__name__
            a = ra
    ra, rb = m.backbone.bn2(m.backbone.conv_head(a)), f.backbone.bn2(f.backbone.conv_head(a))
    assert ((ra - rb).abs().max() / ra.abs().max()) < 1e-4


@torch.no_grad()
def test_fold_head_exact():
    torch.manual_seed(0)
    m = FundusNet().eval()
    _randomize_bn(m)
    f = copy.deepcopy(m)
    fold_batchnorm(f)
    z = torch.randn(8, 1280)
    assert torch.allclose(m.head(z), f.head(z), rtol=1e-4, atol=1e-4)


@torch.no_grad()
def test_quantized_weights_are_on_the_grid():
    from fundus.formats import get_format
    torch.manual_seed(0)
    m = FundusNet().eval()
    fold_batchnorm(m)
    calib = calibrate(m, torch.randn(2, 3, 64, 64))
    for cfg in [QuantConfig("posit8", "posit8", "native"), QuantConfig("fp8_e4m3", "fp8_e4m3", "native")]:
        q = quantize_model(m, cfg, calib)
        w = q.backbone.conv_stem.weight.flatten().double().numpy()
        fmt = get_format(cfg.fmt)
        assert (fmt.quantize_np(w) == w).all()
    q = quantize_model(m, QuantConfig("int4", "int4", "channel"), calib)
    w = q.head[2].weight
    s = w.abs().amax(1, keepdim=True) / 7
    assert torch.allclose(w / s, torch.round(w / s), atol=1e-4)
