"""A moment of the OUTPUT does not exist: a white track and, while a render runs, "not processed yet".

Four states of ONE axis, and this file pins all four on the real widgets:

* **a queued item, nothing rendering** - the pane plays the item's own SOURCE (measured 2026-12-10): the groove stays
  the theme's neutral separator (nothing of it is upscaled), but there is no plate, the play button works and a press
  reaches the whole clip;
* **a queued item while a run writes** - the groove is neutral, the plate says "not processed yet" at every position
  that has no produced frame, and the transport waits for the renderer's edge;
* **a run in progress** - the blue band ends at the renderer's edge, and the plate follows that edge as it ADVANCES
  (the same `PreviewState.produced` number the band is painted from - no second clock);
* **a finished output** - the whole groove is the accent blue and the plate is gone.

The rule that separates the first two is the RENDER's state, not the row's (`ProcessTab._queue_source_preview`): an
idle queue has nothing to wait for, so every queued file is watchable; a pass in flight keeps the old reading for
every item, because the pane and the renderer's counters must not disagree about the same clip.

The state is built directly (it is the preview's one source of truth), so no render, decoder or GPU is needed; the
pixels on a live pane are the supervisor's `LIVE-PROOF WANTED`. The page's half - a queue item with no output reports
ZERO produced seconds instead of the input's full length, and the reach follows the render's state - is pinned with
the real `_produced_for_band`/`_preview_seek_ceiling`.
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

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.preview.widgets.controls import UNPROCESSED_NOTE, PreviewControls  # noqa: E402
from src.preview.state import (  # noqa: E402
    PreviewBackendKind,
    PreviewPhase,
    PreviewState,
)
from src.preview.widgets.timeline import (  # noqa: E402
    PreviewTimeline,
    not_ready,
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
    from src.preview.widgets.timeline import not_ready

    stopped = _state(produced=CLIP / 2.0, playhead=0.0, picture=False)
    assert position_unprocessed(stopped) is False, "the moment is inside the produced band"
    assert not_ready(stopped) is True, "but the pane holds nothing while half the clip exists"
    controls.set_state(stopped)
    assert _note(controls).isVisible() is True and controls.dark_screen.isVisible() is True

    finished = _state(produced=CLIP, playhead=0.0, picture=False)
    assert not_ready(finished) is False, "a finished file with no frame yet is a plain empty pane"
    controls.set_state(finished)
    assert _note(controls).isVisible() is False and controls.dark_screen.isVisible() is False



def test_a_failed_job_shows_the_plate_even_though_it_is_a_source_preview():
    """A crashed pass is not a file to watch: the source-preview exemption must not swallow the plate.

    Measured 2026-12-12 on the user's log: `render failed: ... SIGTERM` -> `job=Failed` -> the page announced
    `SourcePreview` (no output file, the render idle) -> `not_ready` answered False -> the pane kept its last frame
    while the queue decoder took 12 s (`pump n=2 ... ms=11919`) to open the input at that moment. The caption
    already carries the failed sentence; the rule must not hide it.
    """
    crashed = _state(source_preview=True, failed=True, produced=0.0, playhead=6.1, picture=True)
    assert not_ready(crashed) is True, "a failed job's pane is not a source preview"

    watching = _state(source_preview=True, failed=False, produced=0.0, playhead=6.1, picture=True)
    assert not_ready(watching) is False, "a healthy queue item's own file is watchable at any moment"


def test_a_failed_pass_is_not_a_source_preview():
    """The page's own failure record cancels the source-preview exemption, so the plate holds after a crash.

    Measured 2026-12-12 on the user's log: a SIGTERM at 4.5 s produced `render failed: ... SIGTERM`, and the page
    still announced `source_preview` (the item's output was missing and the render was idle), so the plate that had
    just come up went down again and the queue decoder opened the input over the dead moment.
    """
    from types import SimpleNamespace

    tab = SimpleNamespace(_render_state="idle", _render_failures=["killed by SIGTERM (outside the app)"],
                          _queue_output_missing=lambda: True,
                          currentRenderOptions=SimpleNamespace(inputFile="/tmp/clip.mov"),
                          _queue_pane_input="/tmp/clip.mov")
    assert ProcessTab._queue_source_preview(tab) is False, "a crashed pass is not 'watch the file'"
    tab._queue_pane_input = "/tmp/other.mov"
    assert ProcessTab._queue_source_preview(tab) is True, "another item's failure is not this pane's"
    tab._queue_pane_input = "/tmp/clip.mov"
    # A requeued row overrides the record: the person said "process it again", so the old failure is history.
    row = SimpleNamespace(inputFile="/tmp/clip.mov", state=SimpleNamespace(status="pending"))
    tab.parent = SimpleNamespace(renderQueue=SimpleNamespace(getQueue=lambda: [row]))
    assert ProcessTab._queue_source_preview(tab) is True, "a pending row is not the failed pass any more"
    tab._render_failures = []
    assert ProcessTab._queue_source_preview(tab) is True, "a clean stop keeps the source preview"


def test_a_cancelled_row_is_a_source_preview_before_the_finish_handler_runs(qapp):
    """The dark flicker on Cancel (measured 2026-12-19): the worker marks the row `cancelled` BEFORE the GUI finish
    handler flips `_render_state` to idle. In that gap the page called the pane "not processed yet"
    (`preview unprocessed -> shown (not_ready=1, picture=1, produced=0.0, playhead=40.123...)`) over the stopped
    pass's INPUT, and hid it again one tick later. A cancelled row under a run that is no longer alive is the same
    source preview as an idle one, so the plate never comes up."""
    from src.preview.engine import pane_verdict, plate_stands

    row = SimpleNamespace(inputFile="/tmp/clip.mov", state=SimpleNamespace(status="cancelled"))
    tab = SimpleNamespace(_render_state="running", _render_failures=[],
                          _queue_output_missing=lambda: True, _queue_owns_pane=lambda: True,
                          currentRenderOptions=SimpleNamespace(inputFile="/tmp/clip.mov"),
                          _queue_pane_input="/tmp/clip.mov",
                          parent=SimpleNamespace(renderQueue=SimpleNamespace(getQueue=lambda: [row])))
    tab._queue_row_status = lambda: ProcessTab._queue_row_status(tab)

    answer = ProcessTab._queue_source_preview(tab)
    assert answer is True, "a cancelled row is not a render in flight: its input is watchable"
    verdict = pane_verdict(source_preview=answer, failed=False, has_picture=True, duration=CLIP,
                           band_s=0.0, askable_s=CLIP, moment_s=6.0, fps=FPS, source="queue_file")
    assert plate_stands(verdict) is False, "the dark screen must not cover the stopped pass's own picture"

    row.state.status = "rendering"
    assert ProcessTab._queue_source_preview(tab) is False, "a running row remains a render in flight"
    verdict = pane_verdict(source_preview=False, failed=False, has_picture=True, duration=CLIP,
                           band_s=0.0, askable_s=0.0, moment_s=6.0, fps=FPS, source="queue_file")
    assert plate_stands(verdict) is True, "and its unproduced moment still shows the honest plate"

    row.state.status = "cancelled"
    tab._render_state = "idle"
    assert ProcessTab._queue_source_preview(tab) is True, "the idle answer after finish is unchanged"


def test_the_window_holds_the_queue_the_plate_reads():
    """`_queue_pane_failed` and the video line read `parent.renderQueue` - the page has no `renderQueue` field.

    Measured 2026-12-12 on the user's log: `row=-` for a whole session and `failed=0` after a killed pass, because
    both readers caught the `AttributeError` and answered "no row". That is also why "Put back to work" moved the
    row while the previewer showed nothing change.
    """
    from types import SimpleNamespace

    row = SimpleNamespace(inputFile="/tmp/clip.mov", state=SimpleNamespace(status="failed"))
    queue = SimpleNamespace(getQueue=lambda: [row])
    tab = SimpleNamespace(parent=SimpleNamespace(renderQueue=queue), currentRenderOptions=None,
                          _queue_pane_input="/tmp/clip.mov", _queue_owns_pane=lambda: True)
    assert ProcessTab._queue_row_status(tab) == "failed"
    assert ProcessTab._queue_pane_failed(tab) is True

    row.state.status = "pending"
    assert ProcessTab._queue_row_status(tab) == "pending"
    assert ProcessTab._queue_pane_failed(tab) is False, "put back to work: the pane must not keep saying failed"


def test_the_tick_reads_the_queue_row_without_resolving_every_row(tmp_path, monkeypatch):
    """The pane's row-status reads must not resolve the whole queue on every call.

    Measured 2026-12-13 on a live window (13 stack samples, every one of them inside `os.path.realpath`):
    the 100 ms tick read the pane's queue row through up to four linear scans, each resolving ~100 inputs on
    NTFS-FUSE - the tick overran its own interval and the window froze while the render finished behind it.
    With the store's index a read resolves the ONE path it was asked about. The count is the contract: after
    the index warms, 100 reads over a 100-row queue resolve at most 100 paths, not 10 000.
    """
    import os

    from src.ui.render.RenderQueue import RenderQueue

    queue = RenderQueue()
    rows = []
    for index in range(100):
        target = tmp_path / f"clip{index:03d}.mov"
        target.touch()
        rows.append(SimpleNamespace(inputFile=str(target), outputPath=f"/out/{index}.mkv",
                                   videoFrameCount=120, videoFps=24, state=None))
    queue.add_many(rows)
    rows[-1].state.status = "failed"
    last = rows[-1].inputFile
    tab = SimpleNamespace(parent=SimpleNamespace(renderQueue=queue),
                          currentRenderOptions=SimpleNamespace(inputFile=last),
                          _queue_pane_input=last, _queue_owns_pane=lambda: True)

    realpath = os.path.realpath
    calls: list[str] = []

    def counting(path, *args, **kwargs):
        calls.append(str(path))
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", counting)
    assert ProcessTab._queue_row_status(tab) == "failed"          # warm-up builds the index
    calls.clear()
    for _ in range(50):
        assert ProcessTab._queue_row_status(tab) == "failed"
        assert ProcessTab._queue_pane_failed(tab) is True
    assert len(calls) <= 100, f"100 reads over 100 rows resolved {len(calls)} paths (the scan resolved 100 per read)"


def test_the_engines_answer_wins_over_the_snapshot_rule(qapp, controls):
    """The plate reads the ENGINE's verdict when the state carries one (wave W4c1's pattern for `phase`).

    A pure rule over `PreviewState` cannot know what the engine knows (a failed row, a loan, a source the engine
    refused), so the push carries the engine's answer and the painter acts on it - the snapshot's own derivation is
    only the fallback for a state that reported none.
    """
    snapshot_says_ready = _state(produced=CLIP, playhead=0.0, picture=True)
    assert not_ready(snapshot_says_ready) is False
    stated = _state(produced=CLIP, playhead=0.0, picture=True, not_ready=True)
    controls.set_state(stated)
    assert _note(controls).isVisible() is True, "the engine's verdict must paint the plate"
    controls.set_state(snapshot_says_ready)
    assert _note(controls).isVisible() is False, "no answer reported = the snapshot rule"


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


def _queue_tab(*, output=None, render_state="idle"):
    tab = object.__new__(ProcessTab)
    tab._queue = SimpleNamespace(owns=lambda: True)
    tab._queue_pane_path = "/in/clip.mkv"
    tab._queue_pane_input = "/in/clip.mkv"
    tab._queue_pane_output = output
    tab._render_state = render_state
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mkv", videoFps=FPS)
    tab.renderProcess = SimpleNamespace(poll=lambda: None)
    tab.currentFrame = 0
    tab.max_value = 0
    return tab


def test_a_queue_item_without_an_output_is_not_fully_produced(qapp):
    """The band stays empty in BOTH cases: an input nobody upscaled is not "the whole clip exists".

    Breaks it: the pre-fix `produced_seconds(QUEUE_FILE)` answer, which returned the input's whole length and painted
    the groove blue for an item the upscaler had not touched (measured 2026-12-04). Playing the source (measured
    2026-12-10) changes the PLATE and the REACH, never the colour.
    """
    for render_state in ("idle", "running"):
        missing = _queue_tab(output=None, render_state=render_state)
        assert missing._produced_for_band(PreviewBackendKind.QUEUE_FILE, CLIP, fraction=0.5,
                                          rendering=False) == 0.0, render_state

    produced = _queue_tab(output="/out/clip.mkv")
    assert produced._produced_for_band(PreviewBackendKind.QUEUE_FILE, CLIP,
                                       fraction=0.5, rendering=False) == CLIP


def test_an_idle_queue_item_reaches_its_whole_clip_while_a_render_reaches_nothing(qapp):
    """The reach follows the RULE, not the row: idle, the source file is playable anywhere; running, no frame exists.

    Measured 2026-12-10: with no inference there is nothing to wait for, so a press may ask for any moment of the item's
    own file. While a pass runs the old rule holds - a timeline of produced frames that do not exist yet is not a
    timeline, so the ceiling is zero.
    """
    owner = SimpleNamespace(kind=PreviewBackendKind.QUEUE_FILE, may_seek_any=True)
    idle = _queue_tab(output=None, render_state="idle")
    assert idle._queue_source_preview() is True
    assert idle._preview_seek_ceiling(owner, CLIP) == CLIP

    running = _queue_tab(output=None, render_state="running")
    assert running._queue_source_preview() is False
    assert running._preview_seek_ceiling(owner, CLIP) == 0.0

    paused = _queue_tab(output=None, render_state="paused")
    assert paused._queue_source_preview() is False, "a paused run is a job in flight, not an idle queue"

    produced = _queue_tab(output="/out/clip.mkv", render_state="running")
    assert produced._queue_source_preview() is False, "an output on the pane is a result, not a source preview"
    assert produced._preview_seek_ceiling(owner, CLIP) == CLIP


def test_a_source_preview_paints_no_plate_and_keeps_its_transport(qapp, controls, pane):
    """Idle queue item: the picture is playable, so no plate, no dark screen, and the play button stays usable.

    Measured 2026-12-10: the plate used to stand over a file that exists in full, and the transport was disabled, so a
    queued video could not be watched at all until its upscale had run.
    """
    preview = _state(source_preview=True)
    assert not_ready(preview) is False
    assert output_missing(preview) is False
    controls.set_state(preview)

    assert not _note(controls).isVisible()
    assert not controls.dark_screen.isVisible()
    assert controls.button("play").isEnabled() is True
    assert controls.timeline.isEnabled() is True

    # ... and the same numbers WITHOUT the flag are the plate: the flag is what carries the rule.
    rendering = _state(source_preview=False)
    assert not_ready(rendering) is True
    controls.set_state(rendering)
    assert _note(controls).isVisible()
    assert controls.button("play").isEnabled() is False

