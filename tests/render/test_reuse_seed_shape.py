"""The reuse corrector is seeded with an IMAGE pair, and refuses the int8 tail's payload ONCE.

Measured on the default Fast render (int8 body, 8-bit SDR, yuv420p): ``RVE_TAIL_YUV`` is ON, so the
"model output" holds one flat 1-D uint8 buffer - the packed pipe payload - and the render loop seeded
that as the HR picture. ``align()``/``correct()`` then indexed ``shape[-2]`` on a 1-D tensor: one
``tuple index out of range`` per reused frame, swallowed by ``_reuse_frame``, which emitted the cached
picture verbatim for the rest of the render while the reuse counter kept climbing. The rgb48/fp16
sibling (a real ``(1, 3, 2160, 2880)`` image tensor) ran 424 reuses with zero failure lines.

What this file pins is the contract that broke:

* a non-image pair (the payload, a 3-D tensor, a zero-size plane) is REFUSED as one event with one
  log line - ``seed()`` returns False and drops the base, rather than storing a pair that will raise
  per frame;
* ``align()``/``correct()`` validate the pair before they index ``shape[-2]``, so a refused shape
  never reaches the indexing that produced the exception;
* a reuse after the refusal emits the reference frame unchanged, and neither
  ``reuse alignment failed`` nor ``reuse correction failed`` is printed;
* a 4-D image pair still seeds - the rgb48/fp16 path is not what was refused.

The algebra itself is pinned by ``test_temporal_correction.py`` (it needs torch), including the
packed yuv420p / yuv420p10le payload pairs the corrector now accepts and corrects in their own
planes (2026-12-20). This file runs where torch is absent - the refusal path reads shapes only -
and where it is present the 4-D test also runs the real correction, so both interpreters check the
same contract; its 1-D stand-in has no dtype, so it still exercises the non-image refusal.

Offscreen, no GPU, no render: the corrector is driven directly and the ``Render`` methods on
``object.__new__`` with recording stand-ins. ``torch``/``cv2`` are stubbed exactly as
``test_reuse_shipped_truth.py`` does and the stubs are removed afterwards, so a later test that
genuinely needs the real libraries skips instead of inheriting a fake.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEMPORAL_CORRECTION = ROOT / "backend" / "rve_backend" / "utils" / "TemporalCorrection.py"
RENDER_VIDEO = ROOT / "backend" / "rve_backend" / "render_video.py"

#: The measured payload of a 2880x2160 yuv420p 8-bit frame (12 441 600 bytes) - the shape the render
#: actually seeded as the HR picture on the int8 path (2026-12-09).
PAYLOAD_SHAPE = (12441600,)


class _Shape:
    """The only part of a tensor the shape contract reads, so a refusal is testable without torch."""

    def __init__(self, *shape) -> None:
        self.shape = tuple(shape)

    def __repr__(self) -> str:  # a refusal names the shape it saw; keep that readable in failures
        return f"<shape {self.shape}>"


def _identity_decorator(*_args, **_kwargs):
    return lambda function: function


try:
    import torch as _real_torch
except ImportError:
    _real_torch = None

_stubbed: list[str] = []
if _real_torch is None:
    # `TemporalCorrection` imports `torch` and `torch.nn.functional` at module scope and decorates
    # `align`/`correct` with `torch.inference_mode()`; the refusal path touches none of the ops.
    _torch = types.ModuleType("torch")
    _torch.inference_mode = _identity_decorator
    _torch.Tensor = _Shape
    _torch.nn = types.ModuleType("torch.nn")
    _torch.nn.functional = types.ModuleType("torch.nn.functional")
    sys.modules["torch"] = _torch
    sys.modules["torch.nn"] = _torch.nn
    sys.modules["torch.nn.functional"] = _torch.nn.functional
    _stubbed.append("torch")
try:
    import cv2  # noqa: F401
except ImportError:
    sys.modules["cv2"] = types.ModuleType("cv2")
    _stubbed.append("cv2")

from backend.rve_backend.utils.TemporalCorrection import ReferenceFrameCorrector  # noqa: E402

RV = pytest.importorskip("backend.rve_backend.render_video")

for _name in _stubbed:
    sys.modules.pop(_name, None)
sys.modules.pop("backend.rve_backend.render_video", None)


def _tensor(*shape):
    """A real torch tensor where torch exists, a shape stand-in where it does not."""
    if _real_torch is not None:
        return _real_torch.full(shape, 0.5)
    return _Shape(*shape)


def _lines(captured_err: str, needle: str) -> list[str]:
    return [line for line in captured_err.splitlines() if needle in line]


def _refusal_lines(captured_err: str) -> list[str]:
    return _lines(captured_err, "pair refused")


# --- the refusal is one event, not one exception per frame ------------------------------------------

def test_a_1d_payload_is_refused_and_leaves_no_base(capsys):
    corrector = ReferenceFrameCorrector()
    lr = _tensor(1, 3, 1080, 1920)

    assert corrector.seed(_Shape(*PAYLOAD_SHAPE), lr) is False

    assert corrector._hr is None and corrector._lr is None, "a refused pair must not be stored"
    # `refused` counts corrections, not seeds: the refusal is reported by the line, and the next
    # `correct()` finds no base (which is its own refusal, once per call).
    assert corrector.refused == 0
    assert len(_refusal_lines(capsys.readouterr().err)) == 1


def test_a_whole_render_of_reuses_prints_one_line(capsys):
    """424 reuses is the sibling run's count: the refusal is one line, the failure lines are zero."""
    corrector = ReferenceFrameCorrector()
    payload, lr = _Shape(*PAYLOAD_SHAPE), _tensor(1, 3, 1080, 1920)

    assert corrector.seed(payload, lr) is False
    for _ in range(424):
        assert corrector.seed(payload, lr) is False
        assert corrector.align(1.0, 0.0) is False
        assert corrector.correct(lr) is None

    err = capsys.readouterr().err
    assert len(_refusal_lines(err)) == 1, err
    assert _lines(err, "reuse alignment failed") == []
    assert _lines(err, "reuse correction failed") == []


@pytest.mark.parametrize("bad_hr", [
    (12441600,),            # the packed yuv420p pipe payload: 1-D uint8
    (1, 3, 2160),           # a 3-D tensor (a single frame with no batch axis)
    (3, 2160, 2880, 1),     # channels-LAST: spatial axes are not shape[-2]/[-1]
    (2, 3, 2160, 2880),     # a batch of 2 against an LR of 1
    (1, 3, 2161, 2880),     # not a whole multiple of the LR on the vertical axis
], ids=["1d-payload", "3d", "channels-last", "batch-mismatch", "not-a-multiple"])
def test_a_pair_that_is_not_an_image_pair_is_refused(bad_hr, capsys):
    corrector = ReferenceFrameCorrector()
    assert corrector.seed(_Shape(*bad_hr), _Shape(1, 3, 1080, 1920)) is False
    assert corrector._hr is None and corrector._lr is None
    assert len(_refusal_lines(capsys.readouterr().err)) == 1


def test_an_empty_lr_plane_is_refused(capsys):
    corrector = ReferenceFrameCorrector()
    assert corrector.seed(_Shape(1, 3, 0, 0), _Shape(1, 3, 0, 0)) is False
    assert "empty spatial axis" in capsys.readouterr().err


def test_a_pair_seeded_by_hand_is_still_checked_before_indexing(capsys):
    """Defence in depth: state written around `seed()` cannot make `align`/`correct` index a 1-D shape."""
    corrector = ReferenceFrameCorrector()
    corrector._hr = _Shape(*PAYLOAD_SHAPE)
    corrector._lr = _Shape(1, 3, 1080, 1920)

    assert corrector.align(2.0, 0.0) is False
    assert corrector.correct(corrector._lr) is None

    err = capsys.readouterr().err
    assert len(_refusal_lines(err)) == 1
    assert _lines(err, "reuse alignment failed") == []
    assert _lines(err, "reuse correction failed") == []


# --- the rgb48/fp16 sibling: a 4-D image pair still seeds ---------------------------------------------

def test_a_4d_image_pair_is_not_refused(capsys):
    corrector = ReferenceFrameCorrector()
    hr, lr = _tensor(1, 3, 32, 32), _tensor(1, 3, 16, 16)

    assert corrector.seed(hr, lr) is True
    assert corrector._hr is hr and corrector._lr is lr
    assert _refusal_lines(capsys.readouterr().err) == []

    if _real_torch is not None:
        # Where torch is present this is the sibling's own arm: an unchanged frame is not modified.
        out = corrector.correct(lr.clone())
        assert out is not None
        assert tuple(out.shape) == tuple(hr.shape)
        assert _real_torch.allclose(out, hr, atol=1e-6)
        assert corrector.applied == 1


# --- the render half: the loop seeds through `seed`, and a refused pair stays verbatim -----------------

def _render_after_refusal(cached):
    """The state the render loop leaves behind once `seed` has refused the payload and dropped it."""
    render = object.__new__(RV.Render)
    render.temporalCorrection = None
    render.temporalReuse = SimpleNamespace(last_shift_step=(2.0, 1.0))
    render.temporalReuseWarp = True
    render._lastRenderedFrame = cached
    return render


def test_a_reuse_after_the_refusal_emits_the_reference_unchanged(capsys):
    """The default int8+8-bit path after the drop: 424 reuses, the cached picture, not one failure line."""
    cached = object()
    render = _render_after_refusal(cached)
    lr = _tensor(1, 3, 16, 16)

    for _ in range(424):
        assert render._reuse_frame(lr) is cached

    err = capsys.readouterr().err
    assert _lines(err, "reuse alignment failed") == []
    assert _lines(err, "reuse correction failed") == []


def test_a_reuse_with_a_refused_base_kept_in_place_also_emits_the_reference(capsys):
    """Defence in depth: even a corrector left in place with a refused base cannot print a failure line."""
    render = object.__new__(RV.Render)
    corrector = ReferenceFrameCorrector()
    render.temporalCorrection = corrector
    render.temporalReuse = SimpleNamespace(last_shift_step=(2.0, 1.0))
    render.temporalReuseWarp = True
    cached = object()
    render._lastRenderedFrame = cached
    lr = _tensor(1, 3, 16, 16)
    assert corrector.seed(_Shape(*PAYLOAD_SHAPE), lr) is False

    for _ in range(8):
        assert render._reuse_frame(lr) is cached

    err = capsys.readouterr().err
    assert len(_refusal_lines(err)) == 1, err
    assert _lines(err, "reuse alignment failed") == []
    assert _lines(err, "reuse correction failed") == []
    assert corrector.applied == 0


def test_the_loop_drops_the_corrector_when_the_seed_is_refused():
    """The wiring the two tests above assume: a falsy `seed` return assigns `temporalCorrection = None`.

    Pinned on the source because the render loop needs a window, a file and a model to execute; the
    corrector's answer (False, one line) is executed above, and this closes the seam between them.
    """
    loop = _function(RENDER_VIDEO.read_text(encoding="utf-8"), "_render_loop")
    seed_calls = [node for node in ast.walk(loop)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == "seed"]
    assert len(seed_calls) == 1, "the loop must seed through exactly one call"

    refused = [node for node in ast.walk(loop)
               if isinstance(node, ast.If)
               and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
               and isinstance(node.test.operand, ast.Call)
               and isinstance(node.test.operand.func, ast.Attribute)
               and node.test.operand.func.attr == "seed"]
    assert len(refused) == 1, "the loop must drop the corrector on a refused seed"
    dropped = [node for node in ast.walk(refused[0])
               if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Attribute) and target.attr == "temporalCorrection"
                       for target in node.targets)
               and isinstance(node.value, ast.Constant) and node.value.value is None]
    assert dropped, "a refused seed must leave `temporalCorrection = None`, not a dead corrector"

    sources = [node for node in ast.walk(loop)
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
               and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
               and node.args[1].value == "_tensor"]
    assert sources, "the seed's HR tensor must come from the frame's `_tensor` (the image, never the payload)"


# --- the source pins: validation precedes indexing, and the failure lines live in `except` -------------

def _function(source: str, name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    found = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(found) == 1, f"{name} must exist exactly once"
    return found[0]


def _call_lines(function: ast.FunctionDef, name: str) -> list[int]:
    return [node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == name]


def _shape_index_lines(function: ast.FunctionDef) -> list[int]:
    """`... .shape[-2]` / `.shape[-1]` - the indexing a 1-D tensor cannot survive."""
    return [node.lineno for node in ast.walk(function)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute) and node.value.attr == "shape"]


def test_align_and_correct_validate_the_pair_before_indexing_a_shape():
    source = TEMPORAL_CORRECTION.read_text(encoding="utf-8")
    for name in ("align", "correct"):
        function = _function(source, name)
        guards = _call_lines(function, "_image_pair_problem")
        indexes = _shape_index_lines(function)
        assert guards, f"{name} must validate the pair before touching shape[-2]"
        assert indexes, f"{name} is expected to index the spatial axes; the pin is the ordering"
        assert min(guards) < min(indexes), f"{name} indexes a shape before it validates the pair"


def test_seed_never_raises_and_stores_nothing_before_it_validates():
    function = _function(TEMPORAL_CORRECTION.read_text(encoding="utf-8"), "seed")
    assert not [node for node in ast.walk(function) if isinstance(node, ast.Raise)], \
        "a refusal is a return value, not an exception per frame"
    stores = [node.lineno for node in ast.walk(function)
              if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Attribute) and target.attr in ("_hr", "_lr")
                      for target in node.targets)]
    assert stores, "seed must store the pair it accepted"
    assert min(_call_lines(function, "_image_pair_problem")) < min(stores)


def test_the_two_failure_lines_cannot_be_printed_outside_an_except_handler():
    """`reuse alignment failed` / `reuse correction failed` are exception reports, never shape verdicts."""
    source = RENDER_VIDEO.read_text(encoding="utf-8")
    function = _function(source, "_reuse_frame")
    inside_handler: set[int] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.ExceptHandler):
            inside_handler.update(child.lineno for child in ast.walk(node)
                                  if getattr(child, "lineno", None) is not None)
    reported = [node for node in ast.walk(function)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
                and ("reuse alignment failed" in node.value or "reuse correction failed" in node.value)]
    assert reported, "the two exception reports must still be there - they are what a real failure says"
    for node in reported:
        assert node.lineno in inside_handler, (
            f"line {node.lineno} prints a failure report outside an except handler: a refused pair would "
            f"reach it once per frame")
