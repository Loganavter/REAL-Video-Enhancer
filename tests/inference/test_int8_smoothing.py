"""Opt-in activation smoothing: the algebra is exact, the default path is untouched.

The torch cases need the app's interpreter (torch and Triton live there, not in the system one); the
static cases read the source and run everywhere. Nothing here measures accuracy or speed - the code
difference shown in `test_nonunit_scales_change_the_built_launches` is a structural fact, and the
picture is the supervisor's A/B on the held-out frames.

The transform is `y = (X diag(s)^-1) (diag(s) W)`. In fp32 it is an IDENTITY, not an approximation:
each input channel is divided by s[c] in the codes and multiplied by s[c] in the layer's weights before
the latter are quantised. The fold is free at inference because only the folded weights are shipped.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

BODY = Path(__file__).resolve().parents[2] / "backend" / "rve_backend" / "pytorch" / "compact" / "int8_body.py"
SOURCE = BODY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


# --- static: the knob and the branch that consumes it, no torch needed -------------------------------


def _env_gets(tree: ast.Module) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "get" and isinstance(n.func.value, ast.Attribute)
            and n.func.value.attr == "environ"]


def _env_call(name: str) -> ast.Call:
    hits = [c for c in _env_gets(TREE)
            if c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == name]
    assert len(hits) == 1, f"{name} must be read exactly once in the body, got {len(hits)}"
    return hits[0]


def test_the_knob_name_is_in_the_source_with_a_zero_default():
    call = _env_call("RVE_INT8_SMOOTH")
    assert len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and call.args[1].value == "0", (
        "smoothing is a different-arithmetic opt-in: RVE_INT8_SMOOTH defaults to \"0\"")
    alpha = _env_call("RVE_INT8_SMOOTH_ALPHA")
    assert len(alpha.args) >= 2 and isinstance(alpha.args[1], ast.Constant) and alpha.args[1].value == "0.5"


def test_the_knob_feeds_a_branch_that_folds_the_weights():
    fns = {n.name: n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef)}
    assert {"_init_smooth", "_fold_head_grid", "_fold_smooth_weight", "_fold_smooth_os"} <= set(fns), (
        "the opt-in helpers disappeared from the body")
    env = _env_call("RVE_INT8_SMOOTH")
    assert env in set(ast.walk(fns["_init_smooth"])), "RVE_INT8_SMOOTH no longer sets the decision"
    text = ast.unparse(fns["_fold_head_grid"])
    assert "if not body.smooth" in text, "the branch that consumes the knob is gone"
    assert "smooth_scales(" in text, "the branch does not compute the per-channel scales"
    assert "_smooth_s" in text, "the branch does not install the scales used by the hop loop"
    # the three hop-loop call sites: weights get diag(s), the codes' grids get diag(s)^-1
    for call in ("; _init_smooth(self)", "; _fold_head_grid(self, s_act)",
                 "weight = _fold_smooth_weight(self, weight)", "; os_next = _fold_smooth_os(self, os_next)"):
        assert call in SOURCE, f"the build no longer calls {call.strip()}"


# --- torch: the identity, the no-op, and the default --------------------------------------------------


@pytest.fixture(scope="module")
def torch_mod():
    return pytest.importorskip("torch")


@pytest.fixture(scope="module")
def impl(torch_mod):
    pytest.importorskip("triton")
    from backend.rve_backend.pytorch.compact import int8_body
    return int8_body


def _body(impl, torch, monkeypatch):
    """A small synthetic Compact body: the build is pure torch, the kernels are never launched."""
    monkeypatch.setenv("RVE_INT8_CALIB_CROPS", "0")
    monkeypatch.setenv("RVE_INT8_CALIB_CACHE", "0")
    nn = torch.nn
    layers = [nn.Conv2d(3, 16, 3, padding=1), nn.PReLU(16)]
    for _ in range(2):
        layers += [nn.Conv2d(16, 16, 3, padding=1), nn.PReLU(16)]
    layers.append(nn.Conv2d(16, 12, 3, padding=1))
    model = nn.Module()
    model.body = nn.ModuleList(layers)
    model.upsampler = nn.PixelShuffle(2)
    model.upscale = 2
    frame = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(11))
    return impl.Int8Body(model), frame


def _snapshot(body):
    return (body._s_t1.clone(),
            [{key: value.clone() for key, value in launch.items()} for launch in body._launches])


def test_transform_is_an_identity_in_fp32(torch_mod):
    g = torch_mod.Generator().manual_seed(7)
    x = torch_mod.randn(9, 8, generator=g)
    w = torch_mod.randn(8, 8, generator=g)
    s = torch_mod.rand(8, generator=g) * 2.0 + 0.5
    # y = (X diag(s)^-1) (diag(s) W): x's columns are the reduction axis, so s divides x's columns and
    # multiplies W's ROWS - `w * s` would multiply W's columns and the identity would not hold (it read
    # 100% mismatch, 7.8 absolute, when this line was written as `w * s`).
    lhs = x @ w
    rhs = (x / s) @ (w * s[:, None])
    torch_mod.testing.assert_close(rhs, lhs, rtol=0.0, atol=1e-5)


def test_default_knob_leaves_the_smoothing_branch_untaken(impl, torch_mod, monkeypatch):
    monkeypatch.delenv("RVE_INT8_SMOOTH", raising=False)
    monkeypatch.delenv("RVE_INT8_SMOOTH_ALPHA", raising=False)
    body, _ = _body(impl, torch_mod, monkeypatch)
    assert body.smooth is False
    assert body.smooth_alpha == 0.5
    assert body._smooth_s is None
    monkeypatch.setenv("RVE_INT8_SMOOTH", "0")
    body, _ = _body(impl, torch_mod, monkeypatch)
    assert body.smooth is False, "an explicit \"0\" must mean the shipped path"


def test_unit_scales_leave_the_codes_byte_identical(impl, torch_mod, monkeypatch):
    """Even when the folds are forced, s == 1 is exact: every code and weight is bit-for-bit unchanged."""
    monkeypatch.delenv("RVE_INT8_SMOOTH", raising=False)
    body, frame = _body(impl, torch_mod, monkeypatch)
    body.calibrate([frame])
    body._build()
    plain = _snapshot(body)
    monkeypatch.setattr(impl, "smooth_scales",
                        lambda a, w, alpha=0.5, floor=1e-8: torch_mod.ones(a.numel(), dtype=torch_mod.float32))
    monkeypatch.setattr(impl, "is_smooth_noop", lambda s: False)   # exercise the fold, not the skip
    body.smooth = True
    body._launches = None
    body._build()
    got = _snapshot(body)
    assert body._smooth_s is not None
    assert torch_mod.equal(got[0], plain[0]), "the head's code grid changed with s == 1"
    for before, after in zip(plain[1], got[1]):
        assert set(before) == set(after)
        for key in before:
            assert torch_mod.equal(after[key], before[key]), f"{key} changed with s == 1"


def test_nonunit_scales_change_the_built_launches(impl, torch_mod, monkeypatch):
    """The smoothed path is a DIFFERENT code population; the picture difference is a measurement.

    With a non-unit s the head's grid (the divisors that produce its codes) changes, and the hop weights
    are re-quantised from the folded tensor. Comparing codes for one synthetic layer below documents a
    measured difference; it does not assert that smoothing is more accurate.
    """
    monkeypatch.delenv("RVE_INT8_SMOOTH", raising=False)
    body, frame = _body(impl, torch_mod, monkeypatch)
    body.calibrate([frame])
    body._build()
    plain_t1, plain = _snapshot(body)
    body.smooth = True
    body._launches = None
    body._build()
    got_t1, got = _snapshot(body)
    s = body._smooth_s
    assert s is not None and not impl.is_smooth_noop(s), "the synthetic model must yield a non-unit scale"
    assert not torch_mod.equal(got_t1, plain_t1)
    assert any(not torch_mod.equal(a[key], b[key]) for a, b in zip(got, plain) for key in a)

    # codes of one layer: floor(x / grid + 0.5), the head quantise's recipe, on a tensor that spans the
    # grid so the difference is visible without depending on the clip's statistics.
    grid = plain_t1[:s.numel()]
    x = torch_mod.linspace(-1.0, 1.0, s.numel()) * grid
    codes_plain = torch_mod.floor(x / grid + 0.5)
    codes_smooth = torch_mod.floor(x / (grid * s) + 0.5)
    changed = int((codes_plain != codes_smooth).sum().item())
    assert changed > 0, "the smoothed grid produced the same codes as the shipped one"
