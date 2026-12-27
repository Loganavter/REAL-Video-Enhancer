"""PReLU algebraic rewrite used by the TensorRT-RTX engine build path.

The rewrite is exact for every per-channel slope; these tests run on CPU torch and
need no TensorRT runtime.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from backend.rve_backend.pytorch.prelu_rewrite import (  # noqa: E402
    PReLUAsReluMin,
    prelu_rewrite_context,
)


class _Tiny(torch.nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, channels, 3, padding=1)
        self.act1 = torch.nn.PReLU(channels)
        self.conv2 = torch.nn.Conv2d(channels, channels, 3, padding=1)
        self.act2 = torch.nn.PReLU(1)
        self.conv3 = torch.nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x):
        return self.conv3(self.act2(self.conv2(self.act1(self.conv1(x)))))


def test_rewrite_is_numerically_identical_and_restores_the_model():
    torch.manual_seed(0)
    model = _Tiny().eval()
    model.act1.weight.data.uniform_(-0.5, 0.5)
    x = torch.randn(2, 3, 16, 16)
    with torch.inference_mode():
        before = model(x)
    original_acts = (model.act1, model.act2)

    with prelu_rewrite_context(model, enabled=True) as count:
        assert count == 2
        assert isinstance(model.act1, PReLUAsReluMin)
        assert isinstance(model.act2, PReLUAsReluMin)
        with torch.inference_mode():
            after = model(x)
    assert torch.equal(before, after)
    assert (model.act1, model.act2) == original_acts


def test_disabled_rewrite_or_non_module_is_a_noop():
    model = _Tiny()
    act = model.act1
    with prelu_rewrite_context(model, enabled=False) as count:
        assert count == 0
        assert model.act1 is act
    with prelu_rewrite_context(object(), enabled=True) as count:
        assert count == 0
