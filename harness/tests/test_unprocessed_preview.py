"""An upscaled frame that does not exist yet: a white track and "not processed yet" (2026-12-04).

Two messages from one owner session: *"у ещё не апскейленного видео в queue при выборе его для проигрывания, полоса
на превьювере должна быть белой и на любой позиции должно писаться что мол 'видео ещё не обработано'"* and *"Точно
такая же надпись на любой позиции где ещё нет апскейла должна быть и во время инференса (и очевидно должна сменить
апскейльнутым видео когда инференс дойдет до туда)"*.

Three states of ONE axis, and this file pins all three on the real widgets:

* **no output file** - the groove is the theme's neutral separator (white), the plate says "not processed yet" at
  every position, and the transport has no produced timeline to play;
* **a run in progress** - the groove is neutral where nothing is written yet, the blue band ends at the renderer's
  edge, and the plate follows that edge as it ADVANCES (the same `PreviewState.produced` number the band is painted
  from - no second clock);
* **a finished output** - the whole groove is the accent blue and the plate is gone.

The state is built directly (it is the preview's one source of truth), so no render, decoder or GPU is needed; the
pixels on a live pane are the supervisor's `LIVE-PROOF WANTED`. The page's half - a queue item with no output reports
ZERO produced seconds instead of the input's full length - is pinned with the real `_produced_for_band`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

#: The app checkout root: `ProcessTab` pulls the app's `src` package, and the suite's conftest puts the backend's
#: `src` first (the same preamble as `test_run_card_lifecycle.py`).
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)
sys.modules.pop("src.constants", None)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module

from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QWidget  # noqa: E402

from src.ui.ProcessTab import ProcessTab  # noqa: E402
from src.ui.preview.controls import UNPROCESSED_NOTE, PreviewControls  # noqa: E402
from src.ui.preview.state import (  # noqa: E402
    PreviewBackendKind,
    PreviewPhase,
    PreviewState,
)
from src.ui.preview.timeline import (  # noqa: E402
    PreviewTimeline,
    output_missing,
    output_unfinished,
    position_unprocessed,
)

CLIP = 20.0
FPS = 24.0


@pytest.fixture(autouse=True)
def _toolkit_palette():
    """The app registers the palettes at start-up; a bare ThemeManager has none (the app is not booted here)."""
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT
    from sli_ui_toolkit.theme import ThemeManager

    theme = ThemeManager.get_instance()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    yield theme
    theme._light_palette, theme._dark_palette = previous


def _token(name: str) -> str:
    from sli_ui_toolkit.theme import ThemeManager

    return ThemeManager.get_instance().get_color(name).name()


def _state(**fields) -> PreviewState:
    base = dict(phase=PreviewPhase.READY, backend=PreviewBackendKind.QUEUE_FILE, duration=CLIP,
                produced=0.0, playhead=0.0, played=0.0, fps=FPS)
    base.update(fields)
    return PreviewState(**base)


def _paint(timeline: PreviewTimeline, state: PreviewState) -> list[dict]:
    """Adopt `state` and run the REAL track painter on a paint device; answer what it drew, role by role."""
    timeline.set_state(state)
    image = QImage(200, 8, QImage.Format.Format_RGB32)
    image.fill(0)
    painter = QPainter(image)
    try:
        timeline._paint_track(painter, QRectF(0, 0, 200, 8))
    finally:
        painter.end()
    return timeline.scrub_report()["paint"]["rects"]


def _by_role(rects: list[dict], role: str) -> dict | None:
    for rect in rects:
        if rect["role"] == role:
            return rect
    return None


@pytest.fixture()
def pane(qapp):
    widget = QWidget()
    widget.resize(621, 721)
    widget.show()
    for _ in range(8):
        qapp.processEvents()
    return widget


@pytest.fixture()
def controls(pane, qapp):
    widget = PreviewControls(pane, pane=pane)
    for _ in range(8):
        qapp.processEvents()
    return widget


def _note(controls: PreviewControls):
    return controls.unprocessed_note


# --- 1. no output file: white track, the plate at every position, no timeline to play -----------------


def test_a_queue_item_with_no_output_paints_the_track_white(qapp):
    """The groove is the theme's neutral separator - not the accent blue, which means "produced"."""
    timeline = PreviewTimeline()
    rects = _paint(timeline, _state(produced=0.0, playhead=0.0))

    track = _by_role(rects, "track")
    assert track is not None, f"the groove must be painted first: {rects}"
    assert track["colour"] == _token("separator.color"), (
        f"the unprocessed track must be the neutral separator, got {track['colour']}")
    assert track["colour"] != _token("slider.track.filled"), "the accent blue would claim the clip is produced"
    assert _by_role(rects, "produced") is None, "nothing is produced, so no blue band and no render head exist"


def test_the_plate_states_not_processed_at_every_position_without_an_output(qapp, controls):
    """At 0, in the middle and at the very end: the same sentence, because no frame of the output exists."""
    assert "not processed" in UNPROCESSED_NOTE.casefold()
    for playhead in (0.0, CLIP / 2.0, CLIP - 0.05):
        controls.set_state(_state(produced=0.0, playhead=playhead))
        assert _note(controls).isVisible(), f"the plate must be up at {playhead:.2f}s"
        assert "not processed" in controls.unprocessed_text.text().casefold()
        assert position_unprocessed(_state(produced=0.0, playhead=playhead)) is True


def test_a_queue_item_without_an_output_has_no_timeline_to_play(qapp, controls):
    """The transport cannot start a timeline of produced frames that do not exist; the bar cannot seek either."""
    controls.set_state(_state(produced=0.0, playhead=CLIP / 2.0))
    assert controls.button("play").isEnabled() is False, "play must not start an unproduced item"
    # The frame-step pair is gone (2026-12-09); the one transport control is the play button.
    assert controls.button("play").isEnabled() is False
    assert controls.timeline.isEnabled() is False, "the scrubber has nothing to seek on"
    assert output_missing(_state()) is True


# --- 1b. the dark screen and the caption are ONE state (measured 2026-12-08) ------------------------


def test_the_dark_screen_and_the_caption_appear_and_leave_together(qapp, controls, pane):
    """Both or neither, in BOTH directions.

    Red before the fix: the caption was toggled from `position_unprocessed(state)` here while the dark screen was a
    separate `pane.set_frame(None)` on the page, so an unprocessed queue item showed its INPUT under the sentence, and
    a cleared pane could stand with no sentence at all.
    """
    controls.set_state(_state(produced=0.0, playhead=CLIP / 2.0))
    assert _note(controls).isVisible() is True
    assert controls.dark_screen.isVisible() is True
    assert controls.dark_screen.geometry().size() == pane.size(), (
        "the dark screen must cover the pane, or the picture shows under the sentence")
    assert controls.dark_screen.geometry().contains(pane.rect()), (
        f"the screen {controls.dark_screen.geometry()} does not cover the pane {pane.rect()}")

    controls.set_state(_state(produced=CLIP, playhead=CLIP / 2.0))
    assert _note(controls).isVisible() is False
    assert controls.dark_screen.isVisible() is False

    controls.set_state(_state(produced=0.0, playhead=CLIP / 2.0))
    assert _note(controls).isVisible() is True and controls.dark_screen.isVisible() is True, (
        "the second entry into an unprocessed moment must bring BOTH painters back")


def test_one_painter_cannot_be_left_alone_by_the_other(qapp, controls):
    """A widget whose visibility was changed elsewhere is re-asserted by the ONE state pass."""
    controls.set_state(_state(produced=0.0, playhead=1.0))
    _note(controls).setVisible(False)          # the caption alone, screen still up
    controls.set_state(_state(produced=0.0, playhead=1.0))
    assert _note(controls).isVisible() is True and controls.dark_screen.isVisible() is True

    controls.dark_screen.setVisible(False)     # the screen alone, caption still up
    controls.set_state(_state(produced=0.0, playhead=1.0))
    assert _note(controls).isVisible() is True and controls.dark_screen.isVisible() is True


def test_an_empty_pane_with_an_unfinished_output_shows_the_pair(qapp, controls):
    """The other direction of the same defect: a dark pane whose caption used to be absent.

    A stopped/never-painted render has a produced band but no picture (`state.picture` is False), so the moment itself
    is not "past the band" - the old predicate hid the caption while the pane was already the dark matte. The one
    `not_ready` state names it: an unfinished output with nothing on the pane is not ready, so BOTH painters come up.
    """
    from src.ui.preview.timeline import not_ready

    stopped = _state(produced=CLIP / 2.0, playhead=0.0, picture=False)
    assert position_unprocessed(stopped) is False, "the moment is inside the produced band"
    assert not_ready(stopped) is True, "but the pane holds nothing while half the clip exists"
    controls.set_state(stopped)
    assert _note(controls).isVisible() is True and controls.dark_screen.isVisible() is True

    finished = _state(produced=CLIP, playhead=0.0, picture=False)
    assert not_ready(finished) is False, "a finished file with no frame yet is a plain empty pane"
    controls.set_state(finished)
    assert _note(controls).isVisible() is False and controls.dark_screen.isVisible() is False



# --- 2. a run in progress: the boundary advances ------------------------------------------------


def test_the_white_part_stops_at_the_renderers_edge(qapp):
    """Half produced: the blue band ends at 50 %, the rest of the groove is still the neutral white."""
    timeline = PreviewTimeline()
    rects = _paint(timeline, _state(produced=CLIP / 2.0, playhead=CLIP / 4.0))

    track = _by_role(rects, "track")
    produced = _by_role(rects, "produced")
    assert track is not None and track["colour"] == _token("separator.color")
    assert produced is not None and produced["colour"] == _token("slider.track.filled")
    assert produced["fraction"] == pytest.approx(0.5, abs=0.01), (
        f"the blue band must end at the produced edge, got {produced}")


def test_the_plate_follows_the_produced_boundary_as_it_advances(qapp, controls):
    """One number decides both the band and the sentence: `PreviewState.produced`.

    At 6 s produced the middle is not written yet; when the run reaches 12 s the SAME position is painted, and the
    sentence moves past the new edge. Nothing here has a second clock.
    """
    controls.set_state(_state(produced=6.0, playhead=2.0, picture=True))
    assert not _note(controls).isVisible(), "a position already written shows its frame, not the sentence"

    controls.set_state(_state(produced=6.0, playhead=10.0, picture=False))
    assert _note(controls).isVisible(), "a position past the edge states that it is not processed yet"

    controls.set_state(_state(produced=12.0, playhead=10.0, picture=True))
    assert not _note(controls).isVisible(), (
        "the boundary advanced with the run: 10 s is now produced and the sentence must leave")

    controls.set_state(_state(produced=12.0, playhead=15.0, picture=False))
    assert _note(controls).isVisible(), "and the new edge is what the sentence follows"


def test_a_running_item_keeps_its_transport(qapp, controls):
    """Only "nothing produced at all" blocks the transport; a growing band is a timeline to play."""
    controls.set_state(_state(produced=6.0, playhead=2.0, picture=True))
    assert output_missing(_state(produced=6.0)) is False
    assert controls.button("play").isEnabled() is True
    assert controls.timeline.isEnabled() is True


# --- 3. a finished output: the accent track comes back ---------------------------------------------


def test_a_finished_output_paints_the_whole_track_blue_and_hides_the_plate(qapp, controls):
    """produced == duration: the blue covers the groove and no position claims to be unprocessed."""
    timeline = PreviewTimeline()
    rects = _paint(timeline, _state(produced=CLIP, playhead=CLIP / 2.0, phase=PreviewPhase.READY))
    produced = _by_role(rects, "produced")
    assert produced is not None and produced["fraction"] == pytest.approx(1.0, abs=0.01)
    assert produced["colour"] == _token("slider.track.filled")
    assert output_unfinished(_state(produced=CLIP)) is False

    for playhead in (0.0, CLIP / 2.0, CLIP):
        state = _state(produced=CLIP, playhead=playhead)
        assert position_unprocessed(state) is False
        controls.set_state(state)
        assert not _note(controls).isVisible()
        assert controls.button("play").isEnabled() is True


# --- 4. the page's half: a queue item with no output reports zero produced seconds -----------------


def _queue_tab(*, output=None):
    tab = object.__new__(ProcessTab)
    tab._queue = SimpleNamespace(owns=lambda: True)
    tab._queue_pane_path = "/in/clip.mkv"
    tab._queue_pane_input = "/in/clip.mkv"
    tab._queue_pane_output = output
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mkv", videoFps=FPS)
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab.currentFrame = 0
    tab.max_value = 0
    return tab


def test_a_queue_item_without_an_output_is_not_fully_produced(qapp):
    """The queue's matching rule is honest, but its item is not "the whole clip exists" until its job writes it.

    Breaks it: the pre-fix `produced_seconds(QUEUE_FILE)` answer, which returned the input's whole length and painted
    the groove blue for an item the upscaler had not touched (the owner's report).
    """
    missing = _queue_tab(output=None)
    assert missing._produced_for_band(PreviewBackendKind.QUEUE_FILE, CLIP, fraction=0.5, rendering=False) == 0.0

    produced = _queue_tab(output="/out/clip.mkv")
    assert produced._produced_for_band(PreviewBackendKind.QUEUE_FILE, CLIP,
                                       fraction=0.5, rendering=False) == CLIP


def test_a_queue_item_without_an_output_reaches_nothing_on_its_timeline(qapp):
    """No produced frame is a press ceiling of zero: the transport may not ask for a moment that does not exist."""
    missing = _queue_tab(output=None)
    owner = SimpleNamespace(kind=PreviewBackendKind.QUEUE_FILE, may_seek_any=True)
    assert missing._preview_seek_ceiling(owner, CLIP) == 0.0

    produced = _queue_tab(output="/out/clip.mkv")
    assert produced._preview_seek_ceiling(owner, CLIP) == CLIP
