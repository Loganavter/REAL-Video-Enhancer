"""RTX-only algebraic PReLU rewrite.

TensorRT-RTX 1.7.1.116 and 1.8.2.18 do not fuse a per-channel ``nn.PReLU``
into the preceding convolution; standard TensorRT 11.4 does (NVIDIA/TensorRT-RTX
issue #52).  Writing the same function as

    prelu(x) = relu(x) + slope * min(x, 0)

lets the RTX builder fuse the pair: on RealESRGAN Compact 36k at 854x480 fp16,
opt-5, tiling-full the engine drops from 42 to 25 layers, the output is
bit-identical, and the measured time on the RTX 4060 Ti falls from 18.08 to
10.32 ms (TRT-RTX 1.7.1.116) and from 16.05 to 7.94 ms (1.8.2.18).

The rewrite is deliberately RTX-only: standard TensorRT already fuses
``nn.PReLU``, and the same algebraic form made its graph worse (61 layers
instead of 23 and not bit-identical).  ``RVE_NO_PRELU_REWRITE=1`` restores the
old graph for A/B runs; the engine identity records the tag from
``trt_engine_cache.prelu_rewrite_tag`` so old cached RTX engines are not reused.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F


class PReLUAsReluMin(torch.nn.Module):
    """``prelu(x) = relu(x) + slope * min(x, 0)`` for every slope value."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.view(1, -1, *([1] * (x.dim() - 2)))
        return F.relu(x) + w * torch.clamp(x, max=0)


@contextmanager
def prelu_rewrite_context(model, enabled: bool = True):
    """Temporarily replace every ``nn.PReLU`` module in ``model``; yield the count.

    The modules are restored on exit (including on error), so the wrapper's own
    model stays intact for a fallback path while TensorRT exports the rewritten
    graph.  A non-Module stand-in (tests) yields 0 unchanged.
    """
    if not enabled or not isinstance(model, torch.nn.Module):
        yield 0
        return
    original = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.PReLU):
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, attr, PReLUAsReluMin(module.weight))
        original.append((parent, attr, module))
    try:
        yield len(original)
    finally:
        for parent, attr, module in original:
            setattr(parent, attr, module)
