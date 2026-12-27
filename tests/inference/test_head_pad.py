"""The head padding: same function, wider first convolution.

Measured on the compact 2x model (ledger E19): the head is the only 3-channel convolution, and at C=3
TensorRT does not put it into its myelin pattern compiler at all - 57.51 ms per frame with a separate
PReLU pass. Padded to 8 channels the head block becomes one fused kernel, 54.15 ms (-5.8%), picture
unchanged (0.000% of pixels above 8 levels, 78.69 dB).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
pytest.importorskip("torch")  # torch lives in the app's interpreter, not the system one
import torch

# The repo root and `backend/` are on `sys.path` through `tests/conftest.py`; a test that needs
# `src.*` or `backend.rve_backend.*` does not build its own path any more.

from backend.rve_backend.pytorch.upscale_model_wrapper import PadInputConv, pad_head_channels  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.conv_first = torch.nn.Conv2d(channels, 8, 3, padding=1)
        self.act = torch.nn.PReLU(8)
        self.conv_last = torch.nn.Conv2d(8, 3, 3, padding=1)

    def forward(self, x):
        return self.conv_last(self.act(self.conv_first(x)))


def test_the_padded_model_computes_the_same_function(monkeypatch):
    monkeypatch.delenv("RVE_NO_HEAD_PAD", raising=False)
    torch.manual_seed(0)
    model = Tiny(3).eval()
    x = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        before = model(x).clone()
    padded, extra = pad_head_channels(model)
    assert extra == 5
    head = padded.conv_first
    assert isinstance(head, PadInputConv)
    assert head.in_channels == 3, "the model still sees a 3-channel input"
    assert head.conv.in_channels == 8 and head.conv.weight.shape[1] == 8
    # the five added input channels are zero and their weights are zero
    assert float(head.conv.weight[:, 3:].abs().sum()) == 0.0
    with torch.inference_mode():
        after = padded(x)
    assert torch.allclose(before, after, atol=1e-6), "padding must not change the function"


def test_a_model_that_is_already_aligned_is_left_alone(monkeypatch):
    monkeypatch.delenv("RVE_NO_HEAD_PAD", raising=False)
    model = Tiny(8).eval()
    same, extra = pad_head_channels(model)
    assert extra == 0 and same is model


def test_the_padding_is_on_by_default_and_can_be_switched_off(monkeypatch):
    monkeypatch.delenv("RVE_NO_HEAD_PAD", raising=False)
    assert pad_head_channels(Tiny(3).eval())[1] == 5, "on unless disabled"
    monkeypatch.setenv("RVE_NO_HEAD_PAD", "1")
    assert pad_head_channels(Tiny(3).eval())[1] == 0, "off when asked"


def test_a_grouped_or_non_three_channel_head_is_not_touched(monkeypatch):
    monkeypatch.delenv("RVE_NO_HEAD_PAD", raising=False)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, groups=1, padding=1))
    assert pad_head_channels(model.model if hasattr(model, "model") else model)[1] == 5
    grouped = torch.nn.Sequential(torch.nn.Conv2d(4, 8, 3, groups=2, padding=1))
    assert pad_head_channels(grouped)[1] == 0, "grouped convolutions change meaning under padding"


def test_a_head_that_is_one_branch_of_a_fused_module_is_left_alone():
    """SPAN's head is a Conv3XC: `torch.cat` of its 3x3 and 1x1 weights along the channel axis.

    Widening only the 3x3 branch makes the concatenation 8 against 3 and the forward dies, so the
    padding has to verify itself - the check cannot be written by inspection, and ten of the 78 models
    in the user's collection are this shape or add a copy of their input to their output.
    """
    class FusedHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sk = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.sk1 = torch.nn.Conv2d(3, 8, 1)
            self.last = torch.nn.Conv2d(8, 3, 3, padding=1)

        def forward(self, x):
            # what Conv3XC does: pad the 1x1 weight up to 3x3 and add it to the 3x3 one, so a single
            # convolution carries both. Widening only `sk` makes that sum 8 against 3.
            weight = self.sk.weight + torch.nn.functional.pad(self.sk1.weight, (1, 1, 1, 1))
            out = torch.nn.functional.conv2d(x, weight, padding=1)
            return self.last(out)

    model = FusedHead().eval()
    same, extra = pad_head_channels(model)
    assert extra == 0, "the probe must refuse a head it cannot widen safely"
    assert isinstance(same.sk, torch.nn.Conv2d) and same.sk.in_channels == 3
    with torch.inference_mode():
        assert same(torch.rand(1, 3, 16, 16)).shape[1] == 3


def test_a_head_inside_a_reparameterised_fusion_parent_is_left_alone():
    """RTMoSR's RepConv fuses parallel 3-channel branches on eval(); widening only `conv2` breaks it."""
    class RepConvLike(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv2 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.fused = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.last = torch.nn.Conv2d(8, 3, 3, padding=1)
            self.training_mode = True

        def fuse(self):
            self.fused.weight = torch.nn.Parameter(self.conv2.weight.clone())
            self.fused.bias = torch.nn.Parameter(self.conv2.bias.clone())

        def train(self, mode: bool = True):
            super().train(mode)
            if not mode:
                self.fuse()
            return self

        def forward(self, x):
            return self.last(self.conv2(x))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_feat = RepConvLike()

        def forward(self, x):
            return self.to_feat(x)

    model = Model().eval()
    same, extra = pad_head_channels(model)
    assert extra == 0
    assert isinstance(same.to_feat.conv2, torch.nn.Conv2d)
    assert same.to_feat.conv2.in_channels == 3
    # the production wrapper calls eval() again after loading; this must not blow up now
    same.eval()
    with torch.inference_mode():
        assert same(torch.rand(1, 3, 16, 16)).shape[1] == 3
