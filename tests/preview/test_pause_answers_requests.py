"""A paused picture is still answerable: the render loop serves the pane's two requests before it tests the pause.

Measured 2026-12-10, the owner's paused 4K export: a strip press wrote its request, the renderer never took it, and
the press closed with `seek abandoned ... reason=watch-timeout` while the pane stayed on the pre-pause frame; the
announced 2880x2160 box waited for a frame boundary that a paused render never reaches, so the full-resolution picture
only appeared after the render was prodded back to life. Both calls answer a slot the pane owns - a seek decodes ONE
frame outside the export's stream, a box announcement re-fits the stager - so neither belongs under `not paused`.

The loop itself cannot run here (a render needs a GPU, a reader and a writer), so its ORDER is pinned structurally:
the two calls come before the pause test, un-nested. The publish gate is pinned on `_publish_display` directly - a
forced picture answers the pane's own request, and a HELD pane clears `wanted` by design, which is exactly the state
the owner scrubs in.
"""

from __future__ import annotations

import ast
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
# BOTH the app and the backend own a `src` directory (namespace packages); the app's `ProcessTab` needs ITS
# `src.constants`, so the app root goes first for this module - the same order `test_seek_ceiling.py` uses.
_ORIGINAL_SYS_PATH = list(sys.path)
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))
sys.modules.pop("src.constants", None)

try:  # pragma: no cover - the branch taken depends on the interpreter
    import cpuinfo  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _cpuinfo = types.ModuleType("cpuinfo")
    _cpuinfo.get_cpu_info = lambda *args, **kwargs: {}
    sys.modules["cpuinfo"] = _cpuinfo
try:  # pragma: no cover
    import pypresence  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _presence = types.ModuleType("pypresence")
    _presence.Presence = object
    sys.modules["pypresence"] = _presence

pytest.importorskip("PySide6")

from src.ui.ProcessTab import ProcessTab  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

_RENDER_VIDEO = _ROOT / "backend" / "src" / "render_video.py"


# --- the render loop's order ------------------------------------------------------------------------

def _loop_body() -> list:
    """The render loop's `while True:` body, as AST nodes."""
    tree = ast.parse(_RENDER_VIDEO.read_text(encoding="utf-8"))
    loop = next(node for node in ast.walk(tree)
                if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True
                and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                        and child.func.attr == "_take_seek_request" for child in ast.walk(node)))
    return list(loop.body)


def _mentions(node, attribute: str) -> bool:
    return any(isinstance(child, ast.Attribute) and child.attr == attribute for child in ast.walk(node))


def _call_lines(body: list, attribute: str) -> list[int]:
    """Every `self.<attribute>(...)` call's line, wherever it sits in the loop."""
    hits = []
    for node in body:
        for child in ast.walk(node):
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr == attribute):
                hits.append(child.lineno)
    return sorted(hits)


def _pause_lines(body: list) -> list[int]:
    hits = []
    for node in body:
        for child in ast.walk(node):
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "get_is_paused"):
                hits.append(child.lineno)
    return sorted(hits)


def test_the_loop_serves_a_seek_and_a_box_BEFORE_it_tests_the_pause():
    """Both calls come out of `if not paused`: a paused render must still answer the pane.

    Breaks it: `_apply_announced_box()` / `_take_seek_request()` moved back under the pause test - a paused export
    then ignores every press (the picture stays on the pre-pause frame) and keeps the old composition box.
    """
    body = _loop_body()
    pause = _pause_lines(body)
    assert pause, "the loop must still ask whether the render is paused"

    for attribute in ("_apply_announced_box", "_take_seek_request"):
        calls = _call_lines(body, attribute)
        assert calls, f"the loop no longer calls {attribute}()"
        assert max(calls) < min(pause), (
            f"{attribute}() runs AFTER the pause test (line {max(calls)} >= {min(pause)}): a paused render would "
            f"ignore the pane's request again")

    # Un-nested: each call is a statement of the while body, not a branch of its own. A call inside `if not paused`
    # would still satisfy the line order above only by accident, so the shape is stated too.
    top_level = {node.lineno for node in body if isinstance(node, ast.Expr)
                 and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                 and node.value.func.attr == "_apply_announced_box"}
    assert top_level, "_apply_announced_box() is nested inside a branch of the loop, not a statement of it"


def test_the_loop_does_not_sleep_a_second_while_answering_a_paused_pane():
    """The paused branch wakes often enough for a 1.5 s watch: a 1 s sleep could miss a press by a whole tick."""
    body = _loop_body()
    sleeps = [node for node in ast.walk(ast.Module(body=body, type_ignores=[]))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sleep"]
    assert sleeps, "the paused branch must still sleep instead of spinning"
    for call in sleeps:
        seconds = getattr(call.args[0], "value", None)
        assert seconds is not None and float(seconds) <= 0.1, (
            f"the paused loop sleeps {seconds}s: a press cannot be answered inside its watch deadline")


def test_a_forced_picture_is_published_even_when_the_pane_is_not_following():
    """`wanted` is "the pane follows the stream", not "the pane can hear an answer".

    A held pane clears it by design (`may_want`), and a held pane is exactly where a scrub happens: the request is the
    proof that somebody listens, so the forced publication must not be gated on the byte. Breaks it: the gate returns
    False, the request's generation is spent, and the pane closes the press with `watch-timeout` (measured 2026-12-10).
    """
    source = _RENDER_VIDEO.read_text(encoding="utf-8")
    tree = ast.parse(source)
    publish = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "_publish_display")
    gates = [node for node in ast.walk(publish)
             if isinstance(node, ast.If) and _mentions(node.test, "wanted")]
    assert gates, "`_publish_display` must still gate the STREAMING publish on `wanted`"
    for node in gates:
        assert isinstance(node.test, ast.BoolOp), (
            "the streaming gate must read `not force and not channel.wanted()`, so a forced answer goes out")
        assert any(isinstance(child, ast.Name) and child.id == "force" for child in ast.walk(node.test)), (
            "`force` is missing from the gate: a seek answer is dropped on a held pane")


# --- the page's half: a held pane asks for its own moment when the box moves ------------------------

class _Pane:
    """The pane API the box and the ask read: a shown moment and a size."""

    def __init__(self, moment: float = 4.0) -> None:
        self.moment = moment

    def shown_time(self) -> float:
        return self.moment

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return 800

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return 600

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return 1.0

    def zoom_is_fit(self) -> bool:
        return False


def _feed_tab(*, paused: bool, moment: float = 4.0) -> tuple[ProcessTab, list]:
    """An EXPORT page whose pane is painted by the display feed (no tail, no file decoder, no queue item)."""
    pane = _Pane(moment=moment)
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = False
    tab.__dict__["_queue"] = SimpleNamespace(
        _queue_pane_output=None,
        _queue_pane_input="",
        _queue_pane_path="",
        _queue_pane_position=0.0,
        owns=lambda: False,
        jobs=lambda: [],
        reopen_at_current=lambda: None,
    )
    tab._display = SimpleNamespace(attached=True)
    tab._live_tail = None
    tab._preview_decoder = None
    tab.renderProcess = SimpleNamespace(poll=lambda: None)   # alive: the feed may paint and may be asked
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", videoWidth=1440, videoHeight=1080,
                                               modelScale=2, outputPath="/out/clip_2880x2160.mkv",
                                               overrideUpscaleScale=0)
    tab.__dict__["_preview_paused"] = bool(paused)
    tab._pane_panning = False
    tab._clip_duration = lambda owner=None: 10.0
    tab._preview_zoom = 1.0
    tab._preview_zoom_fit = True
    tab._pane_box_fit_applied = True
    asks: list = []
    # The bridge FIRST: `_display`/`_display_seek_pending`/`_live_tail` are its fields, so writing them before it
    # exists would put them on a bridge this test then throws away.
    tab._display_bridge = SimpleNamespace(announce_box=lambda box: asks.append(("box", tuple(box))),
                                          ask=lambda fraction, hold=True: asks.append(("ask", fraction, hold)) or True)
    tab._display = SimpleNamespace(attached=True)
    tab._live_tail = None
    tab._preview_decoder = None
    tab._display_seek_pending = False
    return tab, asks


def _owner_kind(tab: ProcessTab) -> str:
    from src.ui.preview.inputs import inputs_of
    from src.ui.preview.owner import owner_of

    return owner_of(inputs_of(tab)).kind.value


def test_a_held_pane_re_asks_its_moment_so_the_new_box_arrives_as_a_picture():
    """A FIT -> ZOOM transition on a PAUSED pane: announce the box AND ask for the moment on screen.

    A held pane gets no streaming frames, so the box alone would wait for a publication that never comes - the owner
    saw the full-resolution picture only after prodding the render (measured 2026-12-10). The ask is the same
    one-frame loan a strip press writes, so the answer arrives at the new box.
    """
    tab, asks = _feed_tab(paused=True, moment=4.0)
    assert _owner_kind(tab) == "display_feed", "the fixture must be the feed's pane for this to mean anything"

    tab._on_preview_zoom_changed(1.25)

    assert ("box", (2880, 2160)) in asks, asks
    asks_after = [item for item in asks if item[0] == "ask"]
    assert asks_after == [("ask", 0.4, True)], (
        f"a held pane must ask for the moment on screen (4.0 s of 10.0 s), got {asks_after}")


def test_a_playing_pane_is_not_asked_for_a_frame_it_is_already_receiving():
    """The other side: a following pane gets the new box from the stream itself, one ask per zoom is pure cost."""
    tab, asks = _feed_tab(paused=False)

    tab._on_preview_zoom_changed(1.25)

    assert ("box", (2880, 2160)) in asks, asks
    assert [item for item in asks if item[0] == "ask"] == [], "a playing pane was asked for a still it already gets"


def test_a_paused_render_with_no_timeline_is_not_asked_at_all():
    """Nothing can turn a share into seconds without a clip length: no ask, and no exception either."""
    tab, asks = _feed_tab(paused=True)
    tab._clip_duration = lambda owner=None: 0.0

    tab._on_preview_zoom_changed(1.25)

    assert ("box", (2880, 2160)) in asks, asks
    assert [item for item in asks if item[0] == "ask"] == [], "a clip of zero length was asked for a frame"
