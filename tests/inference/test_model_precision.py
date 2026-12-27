"""Respect spandrel's precision support: models declaring supports_half=False run in float32.

NAFNet's spandrel descriptor sets supports_half=False because its fp16 LayerNorm reductions
overflow/round unstably; measured at 128x128 opt-1 tiling-none, NAFNet fp16 standard-vs-RTX
parity was 0.33% pixels above 8 levels (and both differed from PyTorch fp16), while fp32
standard-vs-RTX was 0.000% (max 0.4 levels). The wrapper therefore falls back to float32 with
an explicit log and casts frame I/O at its boundary; the engine build follows get_precision().
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
import torch

from backend.rve_backend.pytorch import upscale_model_wrapper as wrapper_mod


def _bare_wrapper(model):
    w = object.__new__(wrapper_mod.UpscaleModelWrapper)
    w._UpscaleModelWrapper__device = torch.device("cpu")
    w._UpscaleModelWrapper__precision = torch.float16
    w._UpscaleModelWrapper__supports_half = False
    w._UpscaleModelWrapper__model = model
    return w


def test_supports_half_false_switches_to_float32_with_a_log():
    w = _bare_wrapper(torch.nn.Conv2d(3, 4, 1))
    lines = []
    original = wrapper_mod.log
    wrapper_mod.log = lambda message, *a, **k: lines.append(str(message))
    try:
        w.set_precision(torch.float16)
    finally:
        wrapper_mod.log = original
    assert w.get_precision() is torch.float32
    assert next(w._UpscaleModelWrapper__model.parameters()).dtype is torch.float32
    assert any("supports_half=False" in line and "float32" in line for line in lines), lines


def test_supports_half_true_keeps_the_requested_float16():
    w = _bare_wrapper(torch.nn.Conv2d(3, 4, 1))
    w._UpscaleModelWrapper__supports_half = True
    w.set_precision(torch.float16)
    assert w.get_precision() is torch.float16
    assert next(w._UpscaleModelWrapper__model.parameters()).dtype is torch.float16


def test_call_casts_input_to_model_precision_and_output_back():
    w = _bare_wrapper(torch.nn.Conv2d(3, 4, 1))
    w._UpscaleModelWrapper__precision = torch.float32
    seen = []

    def helper(tensor):
        seen.append(tensor.dtype)
        return tensor * 2.0

    w.inference_helper = helper
    x = torch.rand(1, 3, 4, 4, dtype=torch.float16)
    out = w(x)
    assert seen == [torch.float32]
    assert out.dtype is torch.float16
