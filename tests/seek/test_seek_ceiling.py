"""The strip's reach: who decides it, now that the pane no longer has a strip.

Measured live (2026-11-24, a 495-frame export whose produced edge stood at 7.5 %): a strip drag from 55 % to 30 %
moved nothing. The playhead kept advancing and the backend logged no `seek: requested` line, because
`VideoPreviewSurface.mousePressEvent` refused a press past `_produced_fraction()` - correct for a tail (nothing exists
past the edge) and wrong for the display feed, which renders any frame of the timeline on demand through
`ProcessTab._on_preview_seek`'s third route.

**The pane's half of that is deleted** (audit 2026-11-27 §6.6): the painted strip, `seekBlocked`, the fraction-valued
`seekRequested` and the widget-side `set_seek_ceiling` are gone, so the widget no longer decides a reach at all.

**The page's compatibility push is deleted too** (board row `rve-ceiling-port-retarget-2026-11-27`): the page used to
derive a fraction and call `pane.set_seek_ceiling(1.0 | None)` from `_apply_seek_ceiling`. That method had no receiver
on the shipped surface and a second copy of the reach was the defect (CODE_PATTERNS §11). What SURVIVES, and what is
pinned here, is the one SECONDS authority:

* `ProcessTab._preview_seek_ceiling` answers the whole clip whenever the user may seek any frame
  (a usable display block, a finished file, a queue item) and the produced edge in seconds for a growing tail;
* the value that reaches the BAR is that fact, published through `PreviewState.seek_ceiling`
  (`ProcessTab._push_preview_state`); `PreviewState.seekable_ceiling()` falls back to `produced` when it is `None`,
  which is why the deleted `None` ("keep the produced edge") and today's produced seconds are the same reach.

The `ProcessTab` tests build the object with `object.__new__` (the house style of `test_display_wiring.py`): the wiring
is a handful of plain methods, and constructing the window would only make the test slower. `DisplayReader` is faked
so no shared-memory block is allocated.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# BOTH the app and the backend live in a `src` directory (they are namespace packages). The suite's conftest puts the
# backend first, which makes `src.constants` the backend's module - the app's `ProcessTab` needs ITS `src.constants`
# (it owns `has_network` and the pid-scoped names), so the app root goes first for this module. Backend modules do not
# exist under the app root, so they still resolve.
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)

# The app's optional runtime imports: stub them ONLY when the interpreter does not have them, so this module never
# shadows a real install for the rest of the suite.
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

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402

# Leave the suite's path order as it was: these modules are imported (and bound) now, while backend `src.utils`
# resolves from the backend root as before.
sys.path[:] = _ORIGINAL_SYS_PATH

PANE_SIZE = (800, 600)

#: 5 s of clip, 12 % produced: the tail's honest reach is 0.6 s, the whole timeline is 5.0 s.
CLIP_SECONDS = 5.0
PRODUCED_FRACTION = 0.12
PRODUCED_SECONDS = CLIP_SECONDS * PRODUCED_FRACTION


# --- the page's rule -------------------------------------------------------------------------------

class _Signal:
    """A Qt signal's `connect` as `_wire_preview_strip` uses it."""

    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)


class _Pane:
    """The pane API `_prepare_display_state` reads.

    The SHIPPED surface answers no seek port at all (its strip, and with it the widget-side reach, is deleted - audit
    2026-11-27 §6.6), so this double deliberately has no `set_seek_ceiling`: the page's reach is pinned on
    `_preview_seek_ceiling`, never on a push into the widget.
    """

    def __init__(self) -> None:
        self.seekRequested = _Signal()
        self.originalRequested = _Signal()

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return PANE_SIZE[0]

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return PANE_SIZE[1]

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return 1.0


class _FakeReader:
    """`DisplayReader` without a block: attached, with the signal and release the page uses."""

    def __init__(self, name, box=(0, 0), seek_name=None) -> None:
        self.name = name
        self.box = box
        self.seek_name = seek_name
        self.attached = True
        self.display_frame = _Signal()
        self.released = False

    def release(self) -> None:
        self.released = True


def _tab(*, pane: _Pane, preview: bool) -> ProcessTab:
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.isPreview = bool(preview)
    tab._display = None
    tab._preview_strip_wired_for = None
    # `owner_of` reads these raw inputs; the produced edge comes from the render counters, as on a live tab.
    tab._queue_pane_owns = False
    tab._queue_pane_decoder = None
    tab._queue_pane_duration = 0.0
    tab._live_tail = None
    tab._preview_decoder = None
    tab._preview_paused = True
    tab._display_seek_pending = False
    tab.renderProcess = None
    tab.currentFrame = PRODUCED_FRACTION * 100.0
    tab.max_value = 100.0
    return tab


def _reach(tab: ProcessTab, duration: float = CLIP_SECONDS) -> float:
    """The one authority's answer for the tab's current owner, in seconds."""
    from src.preview.inputs import inputs_of
    from src.preview.owner import owner_of

    return tab._preview_seek_ceiling(owner_of(inputs_of(tab)), duration)



def test_a_usable_block_lifts_the_ceiling_for_both_job_kinds(monkeypatch):
    """(c) The page says what can serve a frame: with a usable block both panes reach the whole timeline.

    A preview's *painter* is still its tail (the user's `may_paint` stays False until a strip press asks the block
    for one frame), but the block answers a press past the produced band with that requested frame, so the reach is the
    whole clip (see `test_preview_frame_on_demand.py`).
    """
    from src.preview.inputs import inputs_of
    from src.preview.owner import owner_of

    module = sys.modules[ProcessTab.__module__]
    monkeypatch.setattr(module, "DisplayReader", _FakeReader)

    export_pane = _Pane()
    export_tab = _tab(pane=export_pane, preview=False)
    export_tab._prepare_display_state()
    assert owner_of(inputs_of(export_tab)).may_paint is True, "the export's feed owns its pane"
    assert owner_of(inputs_of(export_tab)).may_seek_any is True, (
        "the fact the published reach reads: the feed renders any frame on demand")
    assert _reach(export_tab) == pytest.approx(CLIP_SECONDS), (
        "an export whose block is usable seeks the whole timeline: the feed renders any frame on demand")

    preview_pane = _Pane()
    preview_tab = _tab(pane=preview_pane, preview=True)
    preview_tab._prepare_display_state()
    assert preview_tab._display is not None, "the block is allocated for a preview too (the command carries it)"
    assert owner_of(inputs_of(preview_tab)).may_paint is False, "the tail is still the preview's painter"
    assert owner_of(inputs_of(preview_tab)).may_seek_any is True, "the block answers one frame on demand"
    assert _reach(preview_tab) == pytest.approx(CLIP_SECONDS), (
        "a press past the produced band is answered by the block with that one frame, so the strip may ask")


def test_a_preview_without_a_usable_block_keeps_the_produced_edge(monkeypatch):
    """The other side: no block means the tail is all there is, and the produced edge stays the honest reach (in
    seconds - `PreviewState.seekable_ceiling()` is where a `None` reading falls back to exactly this number)."""
    from src.preview.inputs import inputs_of
    from src.preview.owner import owner_of

    module = sys.modules[ProcessTab.__module__]

    class _Unattached(_FakeReader):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.attached = False

    monkeypatch.setattr(module, "DisplayReader", _Unattached)
    pane = _Pane()
    tab = _tab(pane=pane, preview=True)
    tab._prepare_display_state()

    assert tab._display is None
    assert _reach(tab) == pytest.approx(PRODUCED_SECONDS), (
        "12 % of a 5 s clip produced: 0.6 s is the furthest a press may reach")
    assert owner_of(inputs_of(tab)).may_seek_any is False, "nothing can serve a press past the produced edge"


def test_closing_the_block_restores_the_produced_edge(monkeypatch):
    """(c) The feed's reach must not outlive the feed: the closing pass puts the produced edge back."""
    from src.preview.inputs import inputs_of
    from src.preview.owner import owner_of

    module = sys.modules[ProcessTab.__module__]
    monkeypatch.setattr(module, "DisplayReader", _FakeReader)

    pane = _Pane()
    tab = _tab(pane=pane, preview=False)
    tab._prepare_display_state()
    assert _reach(tab) == pytest.approx(CLIP_SECONDS)
    reader = tab._display

    tab._close_display_state()
    assert reader.released is True
    assert tab._display is None
    assert _reach(tab) == pytest.approx(PRODUCED_SECONDS), "the reach went back with the block"
    assert owner_of(inputs_of(tab)).may_seek_any is False, "the reach went with the block"


def test_an_export_without_a_usable_block_keeps_the_tail_as_its_reach(monkeypatch):
    """The fallback export (no block) is painted by a tail, so it must keep the produced edge - not inherit a ceiling."""
    from src.preview.inputs import inputs_of
    from src.preview.owner import owner_of

    module = sys.modules[ProcessTab.__module__]

    class _Unattached(_FakeReader):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.attached = False

    monkeypatch.setattr(module, "DisplayReader", _Unattached)
    pane = _Pane()
    tab = _tab(pane=pane, preview=False)
    tab._prepare_display_state()

    assert tab._display is None
    assert _reach(tab) == pytest.approx(PRODUCED_SECONDS), "no block, no whole-clip reach: the produced edge stands"
    assert owner_of(inputs_of(tab)).may_seek_any is False, "nothing can serve a press past the produced edge"


def test_a_queue_item_reaches_its_whole_file():
    """The deleted branch this retarget must not lose: a queue item is a finished file, so all of it is reachable.

    `_apply_seek_ceiling` used to answer 1.0 for `QUEUE_FILE` (and `None` for an empty field). The seconds authority
    answers the SAME reach through `PreviewState.seekable_ceiling()`: the item's own length.
    """
    tab = _tab(pane=_Pane(), preview=True)
    tab._queue_pane_owns = True
    tab._queue_pane_decoder = SimpleNamespace(duration=42.0)
    tab._queue_pane_duration = 42.0

    assert _reach(tab, 42.0) == pytest.approx(42.0), "every frame of a finished queue item is reachable"
    assert _reach(tab, 0.0) == pytest.approx(0.0), "an empty field has no axis, so there is nothing to seek to"


# --- the composed box follows the view: a zoom asks for the FILE's pixels -------------------------


class _ResizablePane:
    """A pane double with the size, the device ratio and the fit flag `_pane_display_box` reads."""

    def __init__(self, width: int = 1570, height: int = 1286, dpr: float = 1.0, fitted: bool = True) -> None:
        self._width, self._height, self._dpr = int(width), int(height), float(dpr)
        self.fitted = bool(fitted)

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return self._width

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return self._height

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return self._dpr

    def zoom_is_fit(self) -> bool:
        return bool(self.fitted)


def _box_tab(pane: "_ResizablePane", *, output=None, model_scale: int = 2, reopened: list | None = None):
    """A page whose queue item is `/in/clip.mov` (1440x1080) and may or may not have a result.

    The queue's fields are PROPERTIES onto `self._queue`, so the controller itself is the double: an instance attribute
    would be shadowed by the descriptor and the page would read an empty output (which is exactly what made the first
    version of the transition test announce the source's size).
    """
    tab = object.__new__(ProcessTab)
    job = SimpleNamespace(inputFile="/in/clip.mov", videoWidth=1440, videoHeight=1080, modelScale=model_scale)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=pane))
    tab.__dict__["_queue"] = SimpleNamespace(
        _queue_pane_output=output,
        _queue_pane_input="/in/clip.mov",
        _queue_pane_path="/in/clip.mov",
        _queue_pane_position=0.0,
        owns=lambda: True,
        jobs=lambda: [job],
        reopen_at_current=(lambda: reopened.append(True)) if reopened is not None else (lambda: None),
    )
    tab.currentRenderOptions = job
    tab._queue_item_is_the_job = lambda: False
    return tab


def test_the_composed_box_follows_the_view():
    """A fitted view is composed at the pane's device box; a ZOOM asks for the file's own pixels.

    Measured 2026-12-10 from the draw line: `pic=1570x1178 zoom=7.077` for a 2880x2160 result in a 1570x1286 pane -
    the quad magnified a texture that had already been fitted, so 1:1 equalled Fit and 7x was a blur of the same
    1570 px. "We must not lie" is the rule: a zoom is an inspection of the FILE's pixels.
    """
    pane = _ResizablePane()
    tab = _box_tab(pane, output="/out/clip.mkv")          # the item HAS a result: 1440x1080 x2
    assert tab._pane_display_box() == (1570, 1286)
    pane.fitted = False
    assert tab._pane_display_box() == (2880, 2160)


def test_a_source_preview_asks_for_the_sources_own_pixels():
    """An item with no output shows its SOURCE: a zoom asks for 1440x1080, not for the model's 2x."""
    pane = _ResizablePane(fitted=False)
    tab = _box_tab(pane, output=None)
    assert tab._pane_display_box() == (1440, 1080)


def test_a_results_full_resolution_box_is_the_size_in_the_outputs_own_name():
    """Measured 2026-12-10: a 2880x2160 output under a model that claims scale 4 asked for a 5760x4320 box.

    `modelScale` is a claim about the MODEL, not about the result: the app writes the real result size into the
    output's own name (`output_path.derived`: `…_24.0fps_2880x2160_(19).mkv`), and that is the number the person
    reads in the output field. The full-resolution box (a 1:1 press) must use it; only a SOURCE preview multiplies
    the source's own pixels. Before `ea529e7c` the box was `videoWidth × modelScale`, i.e. twice the result here.
    """
    pane = _ResizablePane(fitted=False)
    tab = _box_tab(pane, output="/out/clip_24.0fps_2880x2160_(19).mkv", model_scale=4)
    tab.currentRenderOptions.outputPath = "/out/clip_24.0fps_2880x2160_(19).mkv"

    assert tab._pane_picture_size() == (2880, 2160), (
        "the result's box is the size in its own name, not videoWidth × modelScale (1440 × 4 = 5760)")
    assert tab._pane_display_box() == (2880, 2160), (
        "a 1:1 press composes at the result's real size, not at a scaled lie")


def test_a_zoomed_finished_seek_still_matches_the_native_picture_size(monkeypatch):
    """A zoomed seek on a finished file must paint the same pixel size as the decoder frame that follows it.

    Measured 2026-12-26: after a 2880x2160 render finished, a seek with the picture zoomed painted the one-shot
    still at the poster cap (960x720) for one frame (`draw ... pic=960x720 zoom=1.037`); the pane's zoom is an
    absolute source-pixel scale, so that frame read as a huge zoom-out until the native decoder frame arrived.
    During the render the tail route was used and the bug did not appear. The still's `video_size` and cap must
    follow the finished output's real size at zoom, while Fit keeps the small poster decode.
    """
    import PySide6.QtCore as QtCore

    from src.preview.transport import fast_seek

    path = "/out/clip_24.0fps_2880x2160_(19).mkv"
    pane = _ResizablePane(fitted=False)
    tab = _box_tab(pane, output=path, model_scale=2)
    tab.currentRenderOptions.outputPath = path
    tab._result_generation = 7
    tab._decoder_answers_after_a_missed_still = lambda *args, **kwargs: None
    calls: list[tuple] = []

    def fake_decode(path_, moment, box, **kwargs):
        calls.append((path_, float(moment), tuple(box), dict(kwargs)))
        return None

    monkeypatch.setattr(fast_seek, "decode_once", fake_decode)

    class _RunNowPool:
        def start(self, task):
            task.run()

    class _FakeThreadPool:
        @staticmethod
        def globalInstance():
            return _RunNowPool()

    class _FakeTimer:
        @staticmethod
        def singleShot(*args):
            args[-1]()

    monkeypatch.setattr(QtCore, "QThreadPool", _FakeThreadPool)
    monkeypatch.setattr(QtCore, "QTimer", _FakeTimer)

    assert tab._seek_fast_frame(path, 263.974, "file") is True
    assert len(calls) == 1
    _, _, box, kwargs = calls[0]
    assert box == (2880, 2160), "a zoomed seek still must compose at the pane's zoomed box"
    assert kwargs["video_size"] == (2880, 2160), (
        "the still must use the output's real 2880x2160 size, not the input's 1440x1080")
    assert kwargs["cap"] >= 2880, "the poster cap would shrink the zoomed still back to 960px"
    assert fast_seek.frame_size(kwargs["video_size"], box, cap=kwargs["cap"]) == (2880, 2160), (
        "the decoded still must match the native decoder frame's pixels or the first frame jumps on zoom")


def test_a_fit_to_zoom_transition_reannounces_the_box_and_reopens_the_decoder():
    """The feed must compose at the new box, and the item's decoder - capped when it opened - must reopen at it."""
    pane = _ResizablePane(fitted=True)
    announced: list = []
    reopened: list = []
    tab = _box_tab(pane, output="/out/clip.mkv", reopened=reopened)
    tab._display_bridge = SimpleNamespace(announce_box=lambda box: announced.append(tuple(box)))
    tab._preview_controller = None
    tab._preview_zoom = 1.0
    tab._preview_zoom_fit = True
    tab._pane_box_fit_applied = True
    # The QUEUE ITEM'S DECODER is the pane's painter - the only case a reopen belongs to (see the freeze below).
    tab._queue_decoder_paints = lambda: True

    pane.fitted = False
    tab._on_preview_zoom_changed(1.25)
    assert announced == [(2880, 2160)], announced
    assert reopened == [True], "the decoder was not reopened at the new cap"

    tab._on_preview_zoom_changed(1.35)
    assert announced == [(2880, 2160)], "a second zoom tick re-announced the same box"

    pane.fitted = True
    tab._on_preview_zoom_changed(1.0)
    assert announced[-1] == (1570, 1286), "coming back to Fit did not restore the pane's box"


def test_a_zoom_over_a_RENDER_fed_pane_reannounces_the_box_and_leaves_the_decoder_alone():
    """When the RENDER is the painter, a zoom only announces the box: reopening the item's decoder would take the pane
    over and freeze it on that decoder's still.

    Measured 2026-12-10: after a 1:1 press the pane stood on 4.505 s with the render at 8.716 s and stopped drawing -
    the decoder the reopen started owned the picture, and the feed's frames went nowhere.
    """
    pane = _ResizablePane(fitted=True)
    announced: list = []
    reopened: list = []
    tab = _box_tab(pane, output="/out/clip.mkv", reopened=reopened)
    tab._display_bridge = SimpleNamespace(announce_box=lambda box: announced.append(tuple(box)))
    tab._preview_controller = None
    tab._preview_zoom = 1.0
    tab._preview_zoom_fit = True
    tab._pane_box_fit_applied = True
    tab._queue_decoder_paints = lambda: False          # the renderer feeds the pane (the item IS the job)

    pane.fitted = False
    tab._on_preview_zoom_changed(1.25)

    assert announced == [(2880, 2160)], announced
    assert reopened == [], "the pane's own decoder was restarted over a render-fed pane"
