"""SCUNet's local TensorRT patch: the window attention must stay einops-free and numerically identical.

`backend/src/pytorch/spandrel/architectures/SCUNet/__arch/SCUNet.py` is **not** upstream: the 2.4.2
baseline commit (`c27b5966`, "local TRT patches over v2-main") rewrote every `einops.rearrange` in
`WMSA` as `view`/`permute`/`reshape` and replaced the negative mask indices `attn_mask[-1, ...]` with
`attn_mask[h - 1, ...]`. The reason is in the code comment: TensorRT's dynamo decomposition of the
`fill_` op that a negative index produces fails with "upper bound and lower bound inconsistent with
step sign", so the engine cannot be built.

Two facts have to hold, and neither was tested before this file:

1. **The TRT-relevant property** — no `einops` import and no negative subscript in `generate_mask`.
   A revert to the upstream text (a future upstream merge is exactly that) silently breaks the
   engine build, and nothing else in the suite imports SCUNet at all. This half needs no torch, so it
   runs in the everyday gate as well as under the bundled interpreter.
2. **Numeric identity** — the plumbing rewrite must compute what `rearrange` computed, bit for bit.
   Checked against a reference written with the upstream expressions over the module's own parameters,
   for both window types, square and non-square inputs, and two window sizes. This half needs torch
   (the bundled interpreter), so it skips under the system python.

Measured when this file was written (the supervisor's ad-hoc run, same reference): 12/12 WMSA configs
bit-identical (`torch.equal`), mask tensors identical, and the whole 17.9 M-parameter denoiser
bit-identical (max|d| = 0.000e+00) at 64x64, 64x96 and 128x128 batch 2.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_MODULE = _ROOT / "backend/src/pytorch/spandrel/architectures/SCUNet/__arch/SCUNet.py"


# --- 1. the property the patch exists for (no torch needed) --------------------------------------


def test_the_window_attention_carries_no_einops_and_no_negative_mask_index():
    """The TRT failure came from `attn_mask[-1, ...]`; a revert must fail here, not at engine build."""
    source = _MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module.split(".")[0])
    assert "einops" not in imports, (
        "SCUNet imports einops again: TensorRT cannot lower the rearrange ops this module was patched to avoid"
    )

    generate_mask = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "generate_mask"
        ),
        None,
    )
    assert generate_mask is not None, "WMSA.generate_mask is gone - the mask contract moved, update this guard"

    negative_subscripts = [
        ast.unparse(node)
        for node in ast.walk(generate_mask)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Tuple)
        and any(_is_negative(part) for part in node.slice.elts)
    ]
    assert negative_subscripts == [], (
        f"generate_mask indexes with a negative constant again ({negative_subscripts}): the TensorRT `fill_` "
        "decomposition fails on those"
    )


def _is_negative(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    )


# --- 2. numeric identity with the upstream expressions (needs torch + einops) ----------------------


@pytest.fixture()
def window_attention():
    """The real `WMSA` plus the reference helpers, or a skip under the system interpreter."""
    pytest.importorskip("torch")  # torch lives in the app's interpreter, not the system one
    pytest.importorskip("einops")  # the reference below is written with the upstream expressions
    import sys

    backend = str(_ROOT / "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from src.pytorch.spandrel.architectures.SCUNet.__arch.SCUNet import WMSA  # noqa: E402

    return WMSA


def _reference_mask(torch, rearrange, h: int, w: int, p: int, shift: int):
    """The upstream mask, verbatim: negative indices and the einops merge."""
    mask = torch.zeros(h, w, p, p, p, p, dtype=torch.bool)
    s = p - shift
    mask[-1, :, :s, :, s:, :] = True
    mask[-1, :, s:, :, :s, :] = True
    mask[:, -1, :, :s, :, s:] = True
    mask[:, -1, :, s:, :, :s] = True
    return rearrange(mask, "w1 w2 p1 p2 p3 p4 -> 1 1 (w1 w2) (p1 p2) (p3 p4)")


def _reference_forward(torch, rearrange, module, x):
    """`WMSA.forward` written the upstream way, over this module's own parameters."""
    p = module.window_size
    if module.type != "W":
        x = torch.roll(x, shifts=(-(p // 2), -(p // 2)), dims=(1, 2))

    x = rearrange(x, "b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c", p1=p, p2=p)
    h_windows, w_windows = x.size(1), x.size(2)
    x = rearrange(x, "b w1 w2 p1 p2 c -> b (w1 w2) (p1 p2) c")

    qkv = module.embedding_layer(x)
    q, k, v = rearrange(
        qkv, "b nw np (threeh c) -> threeh b nw np c", c=module.head_dim
    ).chunk(3, dim=0)

    sim = torch.einsum("hbwpc,hbwqc->hbwpq", q, k) * module.scale
    sim = sim + rearrange(module.relative_embedding(), "h p q -> h 1 1 p q")
    if module.type != "W":
        sim = sim.masked_fill_(_reference_mask(torch, rearrange, h_windows, w_windows, p, p // 2), float("-inf"))

    probs = torch.softmax(sim, dim=-1)
    output = torch.einsum("hbwij,hbwjc->hbwic", probs, v)
    output = rearrange(output, "h b w p c -> b w p (h c)")
    output = module.linear(output)
    output = rearrange(output, "b (w1 w2) (p1 p2) c -> b (w1 p1) (w2 p2) c", w1=h_windows, p1=p)
    if module.type != "W":
        output = torch.roll(output, shifts=(p // 2, p // 2), dims=(1, 2))
    return output


@pytest.mark.parametrize("window_type", ["W", "SW"])
@pytest.mark.parametrize("window_size", [8, 4])
@pytest.mark.parametrize("height,width", [(16, 16), (16, 24)])
def test_the_plumbing_computes_what_rearrange_computed(window_attention, window_type, window_size, height, width):
    import torch
    from einops import rearrange

    WMSA = window_attention
    torch.manual_seed(0)
    module = WMSA(64, 64, 16, window_size, window_type).eval()
    x = torch.randn(2, height, width, 64)

    with torch.inference_mode():
        got = module(x)
        expected = _reference_forward(torch, rearrange, module, x)
        if window_type == "SW":
            got_mask = module.generate_mask(height // window_size, width // window_size, window_size, window_size // 2)
            expected_mask = _reference_mask(
                torch, rearrange, height // window_size, width // window_size, window_size, window_size // 2
            )

    assert got.shape == expected.shape
    assert torch.equal(got, expected), f"max|d| = {float((got - expected).abs().max()):.3e}"
    if window_type == "SW":
        assert torch.equal(got_mask, expected_mask)


def test_the_shifted_mask_marks_exactly_the_wrapped_corners(window_attention):
    """A semantic pin, independent of the plumbing: the shifted mask is neither empty nor all-true."""
    import torch

    WMSA = window_attention
    p, h, w = 8, 2, 2
    torch.manual_seed(0)
    module = WMSA(64, 64, 16, p, "SW").eval()
    with torch.inference_mode():
        mask = module.generate_mask(h, w, p, p // 2)

    assert mask.dtype == torch.bool and mask.shape == (1, 1, h * w, p * p, p * p)
    marked = int(mask.sum())
    assert 0 < marked < mask.numel(), f"mask marks {marked} of {mask.numel()} pairs - it is degenerate"
    # The corner pairs are excluded whichever side the softmax reads, so the mask is symmetric.
    assert torch.equal(mask, mask.transpose(-1, -2))
