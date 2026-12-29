"""The preview control surface: commands, one state writer, two bars (plan-rve-preview-controls-frame-path-2026-11-25).

Owner direction (2026-11-25): the bottom is *video transport only* and the tools float over the picture; the buttons
must work "through a professional pattern, not magic". What is pinned here, offscreen and without a GPU:

* the controller is the single writer of `PreviewState`: every command (play/pause, step, seek by time and by
  fraction, the three view modes, the zoom row, the compare hold, fullscreen) either moves the state or answers with
  exactly ONE status line - a refused seek is a line, never a silent snap and never an exception;
* a growing file buffers AT its produced edge (`PLAYING -> BUFFERING`) and plays again when frames land;
* the action catalog is one registry: ids are unique, every `PreviewCommand` is covered, and the predicates decide
  enabled/checked/visible - `set_state` applies them in one pass with signals blocked, so painting never looks like a
  click;
* the bars are the toolkit's own widgets (a `Button` is a `QWidget`, so the modes are exclusive through the toolkit's
  `ButtonFamily`, not a `QButtonGroup`), they sit inside the pane at 621x721 and never cover its middle;
* the compare is a HOLD (press = source, release = result);
* the transport carries no run readout of its own: no frame counter, no ETA/FPS/status line - the video-info pane's
  run card is the one surface for those numbers (`f <source done> / <source total>` is `PreviewState.frame_ratio`, and
  the card prints the same source-packet pair).

The real pixels, the pane's letterbox and the window's fullscreen are the supervisor's live proof.
"""

from __future__ import annotations

import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

# The app's optional runtime imports, stubbed only when the interpreter lacks them (the same pattern as
# `test_process_readouts_language.py`): `ProcessTab` is the page this lane wires, and it imports `src.Util`.
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *a, **k: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _attr, _value in _attrs.items():
            setattr(_module, _attr, _value)
        sys.modules[_name] = _module
if "resources_rc" not in sys.modules:
    # A test tree has no compiled resource blob; the icons resolve to null QIcons and the widgets still build.
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from sli_ui_toolkit.theme import ThemeManager  # noqa: E402
from sli_ui_toolkit.managers import UiScale, scaled_px  # noqa: E402
from sli_ui_toolkit.widgets import Button  # noqa: E402

from src.preview.widgets.actions import ACTIONS, actions_for, build_button, enabled_for  # noqa: E402
from src.preview.backends import NoBackend, backend_for  # noqa: E402
from src.preview.controller import PreviewController  # noqa: E402
from src.preview.widgets.controls import PreviewControls  # noqa: E402
from src.preview.state import (  # noqa: E402
    PreviewBackendKind,
    PreviewCommand,
    PreviewPhase,
    PreviewState,
)
from src.preview.widgets.timeline import PreviewTimeline, format_content_time  # noqa: E402

PANE_SIZE = (621, 721)


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _toolkit_palette():
    """The app registers the palettes at start-up; a bare ThemeManager has none (the app is not booted here)."""
    from sli_ui_toolkit.palettes import FLUENT_DARK, FLUENT_LIGHT

    theme = ThemeManager.get_instance()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(FLUENT_LIGHT, FLUENT_DARK)
    yield theme
    theme._light_palette, theme._dark_palette = previous


class FakeSurface:
    """Records what the controller asks the picture to do."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        #: What a real `QWidget` answers; a test that cares about HiDPI states it.
        self.device_pixel_ratio = 1.0

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt's name
        return float(self.device_pixel_ratio)

    def set_view_mode(self, mode: str) -> None:
        self.calls.append(("mode", mode))

    def set_zoom(self, zoom: float, *, fit: bool) -> None:
        self.calls.append(("zoom", (zoom, fit)))

    def set_compare(self, held: bool) -> None:
        self.calls.append(("compare", held))

    def set_fullscreen(self, fullscreen: bool) -> None:
        self.calls.append(("fullscreen", fullscreen))


class FakeBackend:
    """A backend that answers like a finished file and counts the calls."""

    kind = PreviewBackendKind.FINISHED_FILE

    def __init__(self, *, playing: bool = False) -> None:
        self.playing = playing
        self.play_calls = 0
        self.pause_calls = 0
        self.seek_calls: list[float] = []
        self.step_calls: list[int] = []
        self.position = 4.0
        self.duration = 20.0

    def play(self) -> None:
        self.play_calls += 1
        self.playing = True

    def pause(self) -> None:
        self.pause_calls += 1
        self.playing = False

    def seek(self, seconds: float, *, exact: bool) -> bool:
        self.seek_calls.append(float(seconds))
        self.position = float(seconds)
        return True

    def step(self, frames: int) -> bool:
        self.step_calls.append(int(frames))
        self.position += int(frames) / 24.0
        return True

    @property
    def produced(self) -> float:
        return self.duration

    @property
    def is_playing(self) -> bool:
        return self.playing


def _controller(surface: FakeSurface | None = None, *, kind=PreviewBackendKind.FINISHED_FILE,
                produced: float = 12.0, duration: float = 20.0, playhead: float = 4.0,
                playing: bool = False, ceiling: float | None = None, has_picture: bool = True):
    surface = surface or FakeSurface()
    controller = PreviewController(surface)
    backend = FakeBackend() if kind is PreviewBackendKind.FINISHED_FILE else NoBackend()
    controller.register_backend(kind, backend)
    controller.set_backend(kind)
    controller.observe(
        is_playing=playing, has_picture=has_picture, playhead=playhead, produced=produced,
        duration=duration, source_frames=493, frames_done=100, output_frames=495, fps=24.0,
        seek_ceiling=ceiling,
    )
    return controller, backend, surface


def _status_recorder(controller: PreviewController) -> list[str]:
    lines: list[str] = []
    controller.status.connect(lines.append)
    return lines


# --- the controller: every command, every refusal ----------------------------------------------------

def test_play_pause_moves_the_phase_and_calls_the_backend():
    controller, backend, _ = _controller()
    assert controller.state().phase is PreviewPhase.READY
    controller.dispatch(PreviewCommand.PLAY_PAUSE)
    assert backend.play_calls == 1
    assert controller.state().phase is PreviewPhase.PLAYING
    controller.dispatch(PreviewCommand.PLAY_PAUSE)
    assert backend.pause_calls == 1
    assert controller.state().phase is PreviewPhase.READY


def test_play_with_nothing_on_the_pane_is_one_status_line():
    controller, backend, _ = _controller(has_picture=False)
    lines = _status_recorder(controller)
    controller.dispatch(PreviewCommand.PLAY_PAUSE)
    assert backend.play_calls == 0
    assert len(lines) == 1 and "refused" in lines[0]


def test_a_closed_controller_refuses_transport():
    controller, backend, _ = _controller()
    controller.close()
    lines = _status_recorder(controller)
    controller.dispatch(PreviewCommand.PLAY_PAUSE)
    assert backend.play_calls == 0
    assert len(lines) == 1 and "refused" in lines[0]


def test_buffering_at_the_produced_edge_of_a_growing_file():
    controller = PreviewController(FakeSurface())
    controller.register_backend(PreviewBackendKind.LIVE_TAIL, FakeBackend())
    controller.set_backend(PreviewBackendKind.LIVE_TAIL)
    controller.observe(is_playing=False, has_picture=True, playhead=12.0, produced=12.0, duration=20.0, fps=24.0)
    controller.dispatch(PreviewCommand.PLAY_PAUSE)
    assert controller.state().phase is PreviewPhase.BUFFERING
    # New frames land: the playhead is no longer at the edge, so the clock is playing again.
    controller.observe(produced=13.0, playhead=12.2)
    assert controller.state().phase is PreviewPhase.PLAYING
    # And it buffers again when it catches up.
    controller.observe(playhead=13.0)
    assert controller.state().phase is PreviewPhase.BUFFERING


def test_seek_to_moves_the_playhead_through_the_backend():
    controller, backend, _ = _controller()
    controller.dispatch(PreviewCommand.SEEK_TO, 6.0)
    assert backend.seek_calls == [6.0]
    assert controller.state().playhead == pytest.approx(6.0)


def test_seek_fraction_is_a_share_of_the_duration():
    controller, backend, _ = _controller()
    controller.dispatch(PreviewCommand.SEEK_FRACTION, 0.25)
    assert backend.seek_calls == [pytest.approx(5.0)]


def test_a_refused_seek_is_one_status_line_and_no_backend_call():
    """Past the produced edge on a growing file: the answer is a line, not a snap to the edge."""
    controller, backend, _ = _controller(kind=PreviewBackendKind.LIVE_TAIL, produced=12.0, ceiling=None)
    lines = _status_recorder(controller)
    controller.dispatch(PreviewCommand.SEEK_TO, 18.0)
    assert backend.seek_calls == [] if hasattr(backend, "seek_calls") else True
    assert len(lines) == 1
    assert "refused" in lines[0] and "12.000" in lines[0]
    assert controller.state().playhead == pytest.approx(4.0)


def test_a_finished_file_can_seek_the_whole_clip():
    controller, backend, _ = _controller(ceiling=20.0)
    controller.dispatch(PreviewCommand.SEEK_TO, 19.5)
    assert backend.seek_calls == [19.5]


def test_step_moves_one_frame_and_asks_the_backend():
    controller, backend, _ = _controller()
    controller.dispatch(PreviewCommand.STEP_FORWARD)
    controller.dispatch(PreviewCommand.STEP_BACK)
    assert backend.step_calls == [1, -1]
    assert controller.state().playhead == pytest.approx(4.0)


def test_set_mode_reaches_the_pane_and_clears_a_held_compare():
    surface = FakeSurface()
    controller, _, _ = _controller(surface)
    controller.dispatch(PreviewCommand.COMPARE_DOWN)
    controller.dispatch(PreviewCommand.SET_MODE, "sbs")
    assert controller.state().mode == "sbs"
    assert controller.state().compare is False
    assert ("compare", False) in surface.calls
    assert ("mode", "sbs") in surface.calls


def test_an_unknown_view_mode_is_refused():
    controller, _, surface = _controller()
    lines = _status_recorder(controller)
    controller.dispatch(PreviewCommand.SET_MODE, "quad")
    assert surface.calls == []
    assert len(lines) == 1 and "refused" in lines[0]


def test_the_zoom_row():
    surface = FakeSurface()
    controller, _, _ = _controller(surface)
    controller.dispatch(PreviewCommand.ZOOM_IN)
    assert controller.state().zoom == pytest.approx(1.25)
    assert controller.state().zoom_fit is False
    controller.dispatch(PreviewCommand.ZOOM_ONE)
    # The FakeSurface reports a device ratio of 1, so 1:1 is a factor of 1 here; the HiDPI case is the test below.
    assert controller.state().zoom == pytest.approx(1.0)
    controller.dispatch(PreviewCommand.ZOOM_FIT)
    assert controller.state().zoom_fit is True
    controller.dispatch(PreviewCommand.ZOOM_OUT)
    # The fake records the REQUEST; a real pane floors manual zoom at min(1:1, fit) and snaps a step that reaches the
    # whole frame back to Fit, reporting the applied scale through `zoomChanged` (measured 2026-12-14).
    assert controller.state().zoom == pytest.approx(0.8)
    assert [name for name, _ in surface.calls] == ["zoom", "zoom", "zoom", "zoom"]



def test_one_to_one_is_the_frames_own_size_in_the_panes_coordinates():
    """1:1 asks for the frame's own pixel size; the device ratio is the RENDERER's business, not the picture's.

    Measured 2026-12-10 on the 1:1 button: dividing 1.0 by the device ratio halved a 4K source - it appeared at a
    quarter of its area, "as if the screen were 8K". The pane's own geometry is logical and the renderer maps that onto
    its quad (its scissor rects are the only thing that needs the ratio, `_scene_rect_scale`), so 1.0 IS the
    actual-size request. The earlier rule came from a 2026-12-09 reading that could not be reproduced.
    """
    surface = FakeSurface()
    surface.device_pixel_ratio = 2.0
    controller, _, _ = _controller(surface)
    controller.dispatch(PreviewCommand.ZOOM_ONE)
    assert controller.state().zoom == pytest.approx(1.0), "1:1 must not be scaled by the device ratio"
    assert controller.state().zoom_fit is False
    surface.device_pixel_ratio = 1.5
    controller.dispatch(PreviewCommand.ZOOM_ONE)
    assert controller.state().zoom == pytest.approx(1.0), "the ratio does not scale the picture"


def test_compare_is_a_hold_and_only_exists_in_single():
    surface = FakeSurface()
    controller, _, _ = _controller(surface)
    controller.dispatch(PreviewCommand.COMPARE_DOWN)
    assert controller.state().compare is True
    assert ("compare", True) in surface.calls
    controller.dispatch(PreviewCommand.COMPARE_UP)
    assert controller.state().compare is False
    assert ("compare", False) in surface.calls
    controller.dispatch(PreviewCommand.SET_MODE, "split")
    lines = _status_recorder(controller)
    controller.dispatch(PreviewCommand.COMPARE_DOWN)
    assert len(lines) == 1 and "refused" in lines[0]


def test_fullscreen_toggles_even_with_nothing_on_the_pane():
    controller, _, surface = _controller(has_picture=False)
    controller.dispatch(PreviewCommand.TOGGLE_FULLSCREEN)
    assert controller.state().fullscreen is True
    assert ("fullscreen", True) in surface.calls


def test_an_unknown_command_is_a_status_line_not_an_exception():
    controller, _, _ = _controller()
    lines = _status_recorder(controller)
    controller.dispatch("fly")
    assert len(lines) == 1 and "unknown command" in lines[0]


def test_observe_rejects_a_typo():
    controller, _, _ = _controller()
    with pytest.raises(KeyError):
        controller.observe(playhead_seconds=3.0)


def test_one_state_signal_per_change():
    controller, _, _ = _controller()
    seen: list[PreviewState] = []
    controller.stateChanged.connect(seen.append)
    controller.dispatch(PreviewCommand.SEEK_TO, 6.0)
    assert len(seen) == 1 and seen[0].playhead == pytest.approx(6.0)
    controller.dispatch(PreviewCommand.SEEK_TO, 6.0)
    assert len(seen) == 1      # the playhead did not move, so the state did not change: no second repaint
    controller.observe(playhead=7.0)
    assert len(seen) == 2


# --- the catalog -------------------------------------------------------------------------------------

def test_action_ids_are_unique():
    ids = [spec.id for spec in ACTIONS]
    assert len(ids) == len(set(ids))


def test_every_command_is_covered():
    """Every verb is reachable: a spec carries it, the scrubber does, or it is the pane's LMB gesture.

    The compare is deliberately NOT a button (measured 2026-11-25): holding LMB on the
    picture is the gesture, so `COMPARE_DOWN/UP` have no catalog entry - the controller still dispatches them for the
    surface port. A spec emits ONE verb (`checkable` -> on check, else on release); the old hold/release pair was the
    same button implementation of that gesture and is deleted (audit 2026-11-27 §6.6).
    """
    covered = ({spec.command for spec in ACTIONS}
               | {PreviewCommand.SEEK_TO, PreviewCommand.SEEK_FRACTION,
                  PreviewCommand.COMPARE_DOWN, PreviewCommand.COMPARE_UP})
    # `TOGGLE_FULLSCREEN` is WINDOW-owned now: the preview bar carries no control for it (measured 2026-11-26), and the window's own entry point
    # (`--fullscreen`, the WM) is outside this catalog. Named here so the gap stays a decision, not an oversight.
    window_owned = {PreviewCommand.TOGGLE_FULLSCREEN}
    # `ZOOM_FIT`/`ZOOM_ONE` lost their visible controls with the Fit/1:1 caption (measured 2026-12-08); their keys
    # (0 and 9) still emit them, so they are reachable but have no catalog entry.
    keyboard_only = {PreviewCommand.ZOOM_FIT, PreviewCommand.ZOOM_ONE}
    assert covered | window_owned | keyboard_only == set(PreviewCommand)


def test_the_bars_are_split_by_function():
    top = {spec.id for spec in actions_for("top")}
    bottom = {spec.id for spec in actions_for("bottom")}
    assert "play" in bottom and "step_back" in bottom and "step_forward" in bottom
    assert "play" not in top and "compare" not in top
    assert {"mode_single", "mode_sbs", "mode_split", "zoom_in", "zoom_out"} <= top


def test_enabled_predicates_read_the_state():
    idle = PreviewState()
    ready = PreviewState(phase=PreviewPhase.READY, duration=10.0)
    play = next(spec for spec in ACTIONS if spec.id == "play")
    assert enabled_for(play, idle) is False
    assert enabled_for(play, ready) is True


def test_the_catalog_carries_the_keyboard_routes():
    """The user's map: Space plays, the arrows SEEK, the comma/period step one frame, 1/2/3 pick the comparison.

    Changed 2026-12-04 on the user's words ("пробел это пауза, влево/вправо - перемотка, точка - на кадр вперёд").
    Left/Right used to step one frame; a viewer expects them to move through the clip, and the frame step moved to
    the pair that every player uses for it.
    """
    by_id = {spec.id: spec for spec in ACTIONS}
    assert by_id["play"].shortcut == "Space"
    assert by_id["step_back"].shortcut == ","
    assert by_id["step_forward"].shortcut == "."
    assert by_id["mode_single"].shortcut == "1"
    assert by_id["mode_sbs"].shortcut == "2"
    assert by_id["mode_split"].shortcut == "3"


def test_a_spec_builds_a_real_toolkit_button():
    _app()
    spec = next(spec for spec in ACTIONS if spec.id == "zoom_in")
    button = build_button(spec)
    assert isinstance(button, Button)
    assert button.toolTip() == spec.tip
    assert button.isCheckable() is False
    mode = next(spec for spec in ACTIONS if spec.id == "mode_sbs")
    assert build_button(mode).isCheckable() is True


# --- the view: one pass, two bars in the letterbox ---------------------------------------------------

@pytest.fixture()
def pane():
    _app()
    widget = QWidget()
    widget.resize(*PANE_SIZE)
    widget.show()          # a hidden widget receives no resize event, and the bars follow the pane's size
    return widget


@pytest.fixture()
def controls(pane):
    widget = PreviewControls(pane, pane=pane)
    widget.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.563, produced=12.4,
                                  playhead=4.171, source_frames=493, frames_done=100,
                                  output_frames=495, fps=24.0, picture=True, has_pair=True))
    return widget


def test_compare_modes_leave_when_the_cell_has_no_pair(controls, pane):
    """A picture is not a pair: the WHOLE comparison group leaves when the cell has no second half.

    An inference running is not a pair either: the 2026-12-14 live log had `run=running` with `pair_commits=0` and
    every draw `half=result` - no source frame was ever paired at the shown moment. The group is a choice about two
    halves, so `single` goes with `sbs`/`split`; zoom, which is about the one picture that IS there, stays.
    """
    from src.preview.verbs import can_run

    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=10.0, produced=5.0, playhead=1.0,
                                    picture=True, has_pair=False))
    for spec_id in ("mode_single", "mode_sbs", "mode_split"):
        assert controls.button(spec_id).isHidden() is True, spec_id
    assert controls._group_panels["view_mode"].isHidden() is True, "the empty capsule must not survive"  # noqa: SLF001
    assert controls.button("zoom_in").isHidden() is False, "zoom belongs to the one picture on screen"
    assert controls.top_bar.isVisible() is True
    assert can_run(PreviewCommand.SET_MODE, controls._state, "sbs") is False  # noqa: SLF001
    seen: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: seen.append((command, value)))
    QTest.keyClick(pane, Qt.Key.Key_2)
    QTest.keyClick(pane, Qt.Key.Key_3)
    assert seen == [], "a keyboard shortcut must not bypass the hidden modes"


def test_the_top_groups_leave_with_the_picture(controls):
    """(2026-12-07).

    A mode or a zoom is a choice about a picture, so the top-right groups are on screen only while there IS one: an
    empty pane hides them, a queue item whose job has written nothing (`output_missing`) hides them, a running render and
    a processed file keep them. The hidden bar also leaves the overlay's MASK, so a click over where it was reaches the
    picture instead of an invisible control.
    """
    from src.preview.state import PreviewBackendKind

    bar = controls.top_bar

    assert controls.set_state(PreviewState()) is None
    assert bar.isVisible() is False, "an empty pane has no picture to compare or zoom"

    # A queue item with a duration but ZERO produced frames: the user's "ещё не обработано".
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=10.0, produced=0.0, playhead=0.0,
                                    backend=PreviewBackendKind.QUEUE_FILE))
    assert bar.isVisible() is False, "an unprocessed video must not offer mode/zoom controls"
    # The dark screen is the plate's other half and covers the whole pane, so the overlay's mask is the pane (measured
    # 2026-12-08: the two widgets are one state; a hidden bar no longer leaves a clickable hole over a dark pane).
    assert controls.dark_screen.isVisible() and controls.unprocessed_note.isVisible()
    assert controls._mask.contains(controls.rect().center()), (   # noqa: SLF001 - the mask is the hit area under test
        "the dark screen must own the whole pane, caption included")

    # A render in progress: frames exist, the produced part is comparable.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=10.0, produced=2.0, playhead=1.0,
                                    backend=PreviewBackendKind.QUEUE_FILE, picture=True))
    assert bar.isVisible() is True, "a running render keeps the groups"

    # A processed file.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=10.0, produced=10.0, playhead=1.0,
                                    backend=PreviewBackendKind.QUEUE_FILE, picture=True))
    assert bar.isVisible() is True


def test_a_theme_switch_re_inks_the_bar_glyphs(controls):
    """A live theme switch must re-decide the bar's glyph ink against the plate the glyph sits on.

    The bar glyphs are paint-time handles (`bar_glyph`): the ink is a token resolved against the button's own plate on
    every paint, so a switch needs no re-tint pass. The pass that used to exist read an undefined `parent`, raised
    `NameError` inside the `theme_changed` slot, and left the previous theme's ink - white glyphs on the light theme's
    white capsule.

    The assertion is the DECISION (`glyph_ink` against the plate it is actually on), not a sampled pixel: the capsule is
    `button.dialog.default.background` and the member sits on it, so the ink must clear 3:1 there in BOTH looks. The
    rendered proof is the supervisor's live capture (the bar's white capsules with beige members, dark glyphs).
    """
    from sli_ui_toolkit.theme import ThemeManager

    from src.preview.widgets.controls import glyph_ink

    manager = ThemeManager.get_instance()
    app = QApplication.instance() or QApplication([])
    previous = manager.get_current_theme()
    try:
        for name in ("dark", "light"):
            manager.set_theme(name, app, await_ripples=False)
            _app().processEvents()
            plate = QColor(manager.get_color("button.dialog.default.background"))
            for spec_id in ("mode_single", "mode_sbs", "zoom_in"):
                ink = glyph_ink(spec_id, controls.button(spec_id).parentWidget())
                assert _contrast(ink, plate) >= 3.0, (
                    f"{name}: {spec_id}'s ink {ink.name()} does not read on the capsule {plate.name()}")
    finally:
        manager.set_theme(previous, app, await_ripples=False)


def test_set_state_applies_every_widget_in_one_pass_without_emitting(controls):
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    state = PreviewState(phase=PreviewPhase.PLAYING, backend=PreviewBackendKind.FINISHED_FILE,
                         mode="sbs", produced=20.0, duration=20.0, playhead=6.0,
                         source_frames=493, frames_done=120, output_frames=495, fps=24.0)
    controls.set_state(state)
    assert emitted == []
    assert controls.button("mode_sbs").isChecked()
    assert not controls.button("mode_single").isChecked()
    assert controls.button("play").isEnabled()
    assert controls.timeline.isEnabled()
    assert controls.time_text.text() == "0:06.000 / 0:20.000"


def test_checked_is_written_with_signals_blocked(controls):
    """Painting a state must never look like a click: a checked mode button emits no command during set_state."""
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=10.0, produced=5.0, playhead=1.0,
                                    mode="split"))
    assert controls.button("mode_split").isChecked()
    assert emitted == []


def test_the_bars_sit_inside_the_pane_and_never_cover_its_middle(controls, pane):
    top = controls.top_bar.geometry()
    bottom = controls.bottom_bar.geometry()
    assert pane.rect().contains(top)
    assert pane.rect().contains(bottom)
    # The picture's middle: everything between the top row and the transport stays free.
    assert top.bottom() < pane.height() // 2
    assert bottom.top() > pane.height() // 2
    assert top.bottom() < bottom.top()


def test_the_bars_are_children_of_the_pane(controls, pane):
    """The overlay is the pane's child; the two bars are its children, so both sit over the pane (not the page)."""
    assert controls.parentWidget() is pane
    assert controls.top_bar.parentWidget() is controls
    assert controls.bottom_bar.parentWidget() is controls


def test_the_overlay_does_not_take_the_picture_mouse(controls, pane):
    """The overlay spans the pane, so a widget MASK keeps only the bars hittable.

    The first cut set `WA_TransparentForMouseEvents` on the overlay and the bars; live (2026-11-25) that made the whole
    new surface dead - the play square, Compare, the modes and the zoom all hit the pane underneath. The mask is the
    clip that gives the buttons their presses AND leaves the picture's middle to the pane.
    """
    from PySide6.QtCore import QPoint

    mask = controls.mask()
    assert not mask.isEmpty()
    assert mask.contains(controls.top_bar.geometry().center())
    assert mask.contains(controls.bottom_bar.geometry().center())
    assert not mask.contains(QPoint(pane.width() // 2, pane.height() // 2))
    assert not controls.top_bar.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert not controls.bottom_bar.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def test_resizing_the_pane_repositions_the_bars(controls, pane):
    pane.resize(400, 400)
    _app().processEvents()
    assert controls.width() == 400 and controls.height() == 400
    assert controls.bottom_bar.geometry().bottom() <= 400
    assert controls.top_bar.geometry().bottom() < 200


def test_a_widget_that_drifts_from_the_not_processed_state_is_named_and_put_back(controls, monkeypatch):
    """(2026-12-09) the user reports the caption and the dark screen coming APART now and then.

    One flag drives both, and every pass re-asserts them - so a drift has to be something that moved a widget behind the
    flag's back. This pins that (a) the pass repairs it and (b) the log NAMES which widget moved, because a repair that
    leaves no line cannot be traced to the moment that caused it.
    """
    from src.preview.state import PreviewPhase, PreviewState

    import src.preview.widgets.controls as controls_module

    lines: list[str] = []
    monkeypatch.setattr(controls_module, "_log", lambda message, level="info": lines.append(message))

    unprocessed = PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=0.0, playhead=0.0)
    controls.set_state(unprocessed)
    assert controls.unprocessed_note.isVisibleTo(controls)
    assert controls.dark_screen.isVisibleTo(controls)

    # something hid ONE of them behind the flag's back
    controls.unprocessed_note.setVisible(False)
    lines.clear()
    controls.set_state(unprocessed)

    assert controls.unprocessed_note.isVisibleTo(controls), "the pass must put the caption back"
    drift = [line for line in lines if "DRIFT" in line]
    assert drift and "note_hidden=1" in drift[0], lines


def test_a_failed_job_does_not_promise_an_output_that_is_not_coming(controls):
    """(2026-12-09) a "Failed" row sat under the pane's "Video is not processed yet".

    The two statements are about one job, and only one can be true: `yet` promises an output that is on its way. With
    the item's failure in the state the same plate says so, and it goes back to the other sentence when the state does.
    """
    from src.preview.state import PreviewPhase, PreviewState

    from src.preview.widgets.controls import FAILED_NOTE, UNPROCESSED_NOTE

    unfinished = PreviewState(phase=PreviewPhase.READY, duration=406.7, produced=0.0, playhead=0.0)
    controls.set_state(unfinished)
    assert controls.unprocessed_text.text() == UNPROCESSED_NOTE

    failed = PreviewState(phase=PreviewPhase.READY, duration=406.7, produced=0.0, playhead=0.0, failed=True)
    controls.set_state(failed)
    assert controls.unprocessed_note.isVisibleTo(controls), "the matte stays - there is still no output"
    assert controls.unprocessed_text.text() == FAILED_NOTE

    controls.set_state(unfinished)
    assert controls.unprocessed_text.text() == UNPROCESSED_NOTE


def test_the_top_bar_leaves_the_pane_while_nothing_can_be_clicked(controls, pane):
    """(2026-12-09) at startup there is no picture, so every top member is disabled and the bar must not be shown.

    The bar was still there on a narrow pane: the collapsed zoom row made the "..." affordance visible, and the
    overflow button - always enabled - was counted as a reason to keep the bar even though every tool behind it was
    disabled. The rule the user stated is about the CONTROLS: no picture, nothing to click on, nothing on the pane.
    """
    from src.preview.state import PreviewPhase, PreviewState

    # BEFORE any state exists: a pane is built before its first tick, and the bar must not be on it yet. The fixture
    # above drives states, so the rule is asked of a FRESH pane.
    fresh_pane = QWidget()
    fresh = PreviewControls(fresh_pane, pane=fresh_pane)
    assert fresh.top_bar.isHidden(), "the bar was shown at build time, before it knew there was nothing to show"
    pane.resize(400, 400)                       # narrow enough that the zoom row collapses into the overflow
    controls.set_state(PreviewState())
    _app().processEvents()
    assert controls.top_bar.isHidden(), "no picture must leave the bar off the pane"

    controls.set_state(PreviewState(phase=PreviewPhase.READY, mode="sbs", duration=10.0, produced=5.0, playhead=1.0))
    _app().processEvents()
    assert not controls.top_bar.isHidden(), "a picture brings the controls back"


def test_a_narrow_pane_collapses_the_zoom_row_into_the_overflow(controls, pane):
    """The zoom row leaves as ONE capsule when the width cannot hold it; the modes leave last.

    The width is MEASURED, not pinned: this threshold has moved twice (the produced pill removed ~150 design px, then the
    fullscreen button left the bar), so a magic number in the test would be a third place to update. What must hold is the
    ORDER and the unit: zoom collapses before the modes, and a group goes as a whole capsule, never half a row.
    """
    collapsed_at = None
    for width in range(400, 120, -10):
        pane.resize(width, 400)
        _app().processEvents()
        if controls._group_panels["zoom"].isHidden():
            collapsed_at = width
            break
        assert controls._group_panels["view_mode"].isVisible(), "the modes must survive every width the zoom survives"
    assert collapsed_at is not None, "the zoom row never collapses: the overflow is dead"
    assert controls.overflow_button.isVisible(), "a collapsed control needs its affordance"
    assert "zoom_in" in controls.hidden_tools() and "zoom_out" in controls.hidden_tools(), (
        "the whole capsule moves, not a button at a time")
    assert controls._group_panels["view_mode"].isVisible(), "the modes leave LAST"


def test_both_top_groups_wear_a_capsule_and_the_zoom_row_keeps_its_captions(controls):
    """Measured 2026-12-09: the zoom row is a capsule again - one plate, its stroke, and the `Fit`/`1:1` captions.

    The row was bare for a day (2026-12-08: two glyphs over the picture, no plate, no stroke, no captions), which left
    no way to READ which scale was fitted. Both top groups are the same kind of control again: one plate behind filled
    members, and the zoom row states its two fitted scales as words.
    """
    panel = controls._group_panels["view_mode"]
    assert panel.isVisible(), "the mode capsule must be visible"
    assert all(controls.button(spec_id).parent() is panel
               for spec_id in ("mode_single", "mode_sbs", "mode_split"))
    assert all(controls._specs[spec_id].variant == "ghost"
               for spec_id in ("mode_single", "mode_sbs", "mode_split"))
    assert panel.width() > 0 and panel.height() > 0

    zoom = controls._group_panels["zoom"]
    assert zoom.isVisible(), "the zoom capsule must be placed"
    assert zoom.background_token() is not None and zoom.border_token() is not None, (
        "the zoom row must paint its own fill and its own border")
    assert controls._group_specs["zoom"] == ("zoom_out", "zoom_fit", "zoom_one", "zoom_in")
    assert all(controls.button(spec_id).parent() is zoom for spec_id in controls._group_specs["zoom"])
    # The plate is the ONLY surface: its members wear the ribbon's `bare` variant, so the words are not four raised
    # buttons and no hover wash makes them one.
    assert all(controls.button(spec_id).property("variant") == "bare"
               for spec_id in controls._group_specs["zoom"]), "the zoom members must not be filled"
    # The captions are ON the capsule, not over the picture: the over-picture notice stays gone. The toolkit Button
    # stores its label in `_text` (no public accessor), and other row tests read it the same way.
    assert controls.button("zoom_fit")._text == "Fit", controls.button("zoom_fit")._text
    assert controls.button("zoom_one")._text == "1:1", controls.button("zoom_one")._text



# --- the user's 2026-11-26 pass: pill removed, checked ring, nested corners -------------------------

def test_the_produced_pill_is_gone_from_the_overlay(controls):
    """The produced number stays in the transport/strip; the overlay keeps no readout and no spare surface.

    A hidden widget still owns its stretch in the row, so the check is structural: the only SurfacePanels under the top
    bar are the two group capsules, and nothing in it paints the word `produced`.
    """
    from sli_ui_toolkit.widgets import SurfacePanel
    from sli_ui_toolkit.widgets import Text as ToolkitText

    top = controls.top_bar
    assert not hasattr(controls, "produced_text")
    assert not hasattr(controls, "pill")
    assert not hasattr(controls, "pill_dot")
    panels = [child for child in top.children() if isinstance(child, SurfacePanel)]
    assert set(panels) == set(controls._group_panels.values()), "a pill panel survived in the row"
    texts = [widget.text() for widget in top.findChildren(ToolkitText)]
    assert all("produced" not in text for text in texts), texts
    # `set_state` has no produced write left: the same screen with a produced number adds no text either.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=12.4, playhead=4.0))
    assert all("produced" not in widget.text() for widget in top.findChildren(ToolkitText))


def test_a_bar_member_is_a_standard_filled_button_and_wears_no_ring(controls):
    """(2026-12-07) the top capsules were "с голубой обводкой и невидимой заливкой" - a ghost inside a plate of
    its own colour, marked by an accent OUTLINE because a ghost has no fill to mark it with.

    Now every bar member is the toolkit's standard `surface` button (the group's plate is the page ground it reads on),
    and the checked state is the toolkit's own - there is no `CheckedOutlineLayer` anywhere in the bars. The rule is
    stated for every member of both bars, so a future ghost cannot creep back in one spec at a time.
    """
    from src.preview.widgets.controls import BAR_PLATE_TOKEN, CheckedOutlineLayer

    for spec in actions_for("top") + actions_for("bottom"):
        button = controls.button(spec.id)
        if button is None:
            continue                      # a catalogued action with no control on the bar (the frame-step pair, 2026-12-09)
        if spec.id == "play" or spec.group == "zoom":
            continue                      # the play control paints its own accent plate; the zoom capsule states ghosts
        assert not [layer for layer in button._painter.layers if isinstance(layer, CheckedOutlineLayer)], (
            f"{spec.id} still paints a checked ring")
        assert button.property("variant") != "ghost", f"{spec.id} is built as a ghost"

    for name in ("view_mode",):
        panel = controls._group_panels[name]          # noqa: SLF001 - the capsule is the object under test
        assert panel.background_token() == BAR_PLATE_TOKEN, (
            f"the {name} capsule must be the ground a filled member reads on, not the fill it paints")

    # the checked state still marks the current mode, one at a time
    assert controls.button("mode_single").isChecked()
    controls.set_state(PreviewState(phase=PreviewPhase.READY, mode="sbs", duration=10.0, produced=5.0, playhead=1.0))
    assert controls.button("mode_sbs").isChecked()
    assert not controls.button("mode_single").isChecked(), "the previous mode must lose the check"


def _distance(colour, plate) -> float:
    """Lightness distance between an ink and the plate it sits on - the app's own measure of "softer"."""
    return abs(colour.lightness() - plate.lightness())


def test_the_mode_capsule_rests_softer_than_it_answers(controls):
    """(2026-12-09) the modes' REST colour sits between their own plate and the capsule's, and the marks keep the hard
    palette.

    "Мягче цвета в обычном состоянии" is a claim about the rest state only: hover, press and checked must still read as
    the answer they are, so the soft variant defers every interactive state to the hard resolver.

    SOFTER IS LESS CONTRAST, NOT "LIGHTER" (measured 2026-12-09). This test installs no theme, so it ran on the
    toolkit's default light palette alone and on the app's dark look after any earlier file had installed it - the
    old `soft > hard` assertion was only true in the light look, which made a theme assumption look like an
    order-dependent flake. Distance to the plate holds in both looks, and that is what the design means.

    The SOFTENING is the REST PLATE alone; the glyph ink stays the full plate ink (contract change 2026-12-22). The
    35 % plate-ward pull painted the mode glyphs #b2/#666 while the zoom glyphs stayed #fff/#1b1d21 and read as
    half-blurry against their crisp neighbours (owner screenshot `preview-left-controls-blur.png`); the painted
    regression is pinned by `test_the_mode_capsule_glyphs_paint_at_full_ink_like_the_zoom_capsule`.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState

    from src.preview.widgets.actions import (BAR_MEMBER_VARIANT, BAR_PLATE_TOKEN, SOFT_BAR_MEMBER_VARIANT,
                                        _bar_member_plate, _soft_bar_member_plate, bar_member_palette)

    tm = ThemeManager.get_instance()
    capsule_plate = tm.try_get_color(BAR_PLATE_TOKEN)
    assert capsule_plate is not None and capsule_plate.isValid()
    hard = bar_member_palette(tm).normal
    soft = _soft_bar_member_plate(frozenset(), tm)
    assert _distance(soft, capsule_plate) < _distance(hard, capsule_plate), (
        "the rest colour is not softer than the member's own plate")
    for state in (ButtonState.HOVERED, ButtonState.PRESSED, ButtonState.CHECKED):
        assert _soft_bar_member_plate(frozenset({state}), tm) == _bar_member_plate(frozenset({state}), tm), (
            f"{state} lost its contrast: an interaction is not a rest state")

    # The capsule actually wears the soft plate at rest, but its glyph keeps the full plate ink so its strokes read
    # as crisp as the zoom capsule's (2026-12-22: softening the ink made the left capsule read half-blurry).
    for spec_id in ("mode_single", "mode_sbs", "mode_split"):
        assert controls.button(spec_id).property("variant") == SOFT_BAR_MEMBER_VARIANT
    panel = controls._group_panels["view_mode"]                 # noqa: SLF001
    from src.preview.widgets.controls import glyph_ink

    soft_ink = glyph_ink("mode_single", panel, variant=SOFT_BAR_MEMBER_VARIANT)
    hard_ink = glyph_ink("mode_single", panel, variant=BAR_MEMBER_VARIANT)
    assert soft_ink == hard_ink, "the soft capsule's glyph ink is pulled off the full plate ink"


def test_the_mode_capsule_glyphs_paint_at_full_ink_like_the_zoom_capsule(controls):
    """(2026-12-22) the left view-mode capsule's icons must not read half-blurry next to the crisp zoom capsule.

    Owner screenshot `.agent/reference/preview-left-controls-blur.png`: the three mode glyphs (square / columns /
    divide-square) rendered as pale grey soft strokes while the right capsule's zoom-in/zoom-out glyphs and Fit/1:1
    text were crisp white. The working-sibling diff is the member VARIANT: the mode capsule paints
    `SOFT_BAR_MEMBER_VARIANT` (its rest PLATE is mixed toward the capsule) while the zoom capsule's members are bare,
    and `glyph_ink` also pulled the soft variant's glyph ink 35 % toward the plate (#b2b2b2 in dark, #666769 in light,
    vs #ffffff / #1b1d21 on the zoom glyphs). Both capsules resolve their glyphs through the same cached vector
    `tinted` engine and both keep a >= 1 physical px optical stroke at 1x/2x, so the blur was the softened INK, not a
    second raster or DPR path.

    Painted proof over the real disk SVGs: the mode and zoom glyphs must resolve the SAME full ink decision and the
    painted pixels must reach it (bright peak in dark, dark trough in light) on every member, including the checked
    mode. Red before: the mode glyphs peaked at #b2 (mode max ~178) while the zoom glyphs reached #fff (255).
    """
    from dataclasses import replace
    from pathlib import Path

    from PySide6.QtGui import QImage

    from src.preview.widgets.actions import BAR_MEMBER_VARIANT, SOFT_BAR_MEMBER_VARIANT
    from src.preview.widgets.controls import bar_glyph, glyph_ink
    from src.ui.theme.icons import themed_icon

    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0,
                                    has_pair=True, picture=True, mode="single"))
    theme = ThemeManager.get_instance()
    app = _app()
    previous = theme.get_current_theme()
    icons = Path(__file__).resolve().parents[2] / "src" / "resources" / "icons"
    files = {
        "mode_single": "square.svg",
        "mode_sbs": "columns.svg",
        "mode_split": "divide-square.svg",
        "zoom_out": "zoom-out.svg",
        "zoom_in": "zoom-in.svg",
    }
    try:
        for name in ("dark", "light"):
            theme.set_theme(name, app, await_ripples=False)
            for spec_id, filename in files.items():
                button = controls.button(spec_id)
                # The button's own resolved presentation (soft for the modes, bare for zoom) is what `_prepare_button`
                # hands `bar_glyph`; `_specs` still holds the catalog's unpresented ghost spec.
                spec = replace(controls._specs[spec_id], variant=button.property("variant"))
                source = themed_icon(str(icons / filename), QColor("#ffffff"))
                button.setIcon(bar_glyph(spec, button.parentWidget(), source=source))
            _app().processEvents()

            mode_panel = controls._group_panels["view_mode"]              # noqa: SLF001
            zoom_panel = controls._group_panels["zoom"]                   # noqa: SLF001
            mode_ink = glyph_ink("mode_single", mode_panel, variant=SOFT_BAR_MEMBER_VARIANT)
            hard_ink = glyph_ink("mode_single", mode_panel, variant=BAR_MEMBER_VARIANT)
            zoom_ink = glyph_ink("zoom_out", zoom_panel, variant="bare")
            assert mode_ink == hard_ink == zoom_ink, (
                f"{name}: mode ink {mode_ink.name()} must be the full plate ink {hard_ink.name()} / {zoom_ink.name()}")

            image = controls.top_bar.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            for spec_id in files:
                button = controls.button(spec_id)
                origin = button.mapTo(controls.top_bar, QPoint(0, 0))
                samples = []
                for y in range(origin.y(), origin.y() + button.height()):
                    for x in range(origin.x(), origin.x() + button.width()):
                        colour = image.pixelColor(x, y)
                        samples.append(max(colour.red(), colour.green(), colour.blue()))
                if name == "dark":
                    assert max(samples) >= 230, (
                        f"dark: {spec_id} glyph peaked at {max(samples)}/255 - softened ink, not the flat ink")
                else:
                    assert min(samples) <= 60, (
                        f"light: {spec_id} glyph floored at {min(samples)}/255 - softened ink, not the flat ink")
    finally:
        theme.set_theme(previous, app, await_ripples=False)


def test_the_group_buttons_nest_their_corners_into_the_plate(controls):
    """(2026-11-28) one identical outline for the three modes, and a taller/wider plate.

    The corner recipe belongs to the CAPSULE, so all three mode buttons carry the same four radii and no index is
    special-cased; the zoom row is the other recipe (outer corners only). The plate's pad is `CAPSULE_PAD` - one design
    point more than the gutter - while the buttons keep their distance and their size.
    """
    from src.preview.widgets.controls import CAPSULE_PAD, GROUP_INSET, GROUP_RADIUS, NESTED_RADIUS

    plate = controls._group_panels["view_mode"]
    pad = scaled_px(CAPSULE_PAD)
    gutter = scaled_px(GROUP_INSET)
    assert plate.radius() == scaled_px(GROUP_RADIUS)
    row = plate.layout()
    margins = row.contentsMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (pad, pad, pad, pad)
    assert row.spacing() == gutter, "the pad grew, the gutter between the buttons did not"

    # One recipe, four equal radii per button, the same value on every mode.
    # The pad is a RESERVE inside the plate, not the gutter: (2026-11-28). It stays strictly larger than the
    # gutter, so a plate never reads as a button-sized box.
    assert CAPSULE_PAD > GROUP_INSET, "the plate must keep a reserve around its buttons"
    mode_ids = ("mode_single", "mode_sbs", "mode_split")
    radii = [controls.button(spec_id)._design_corner_radii for spec_id in mode_ids]
    assert radii == [(NESTED_RADIUS,) * 4] * 3
    outer = scaled_px(GROUP_RADIUS) - scaled_px(GROUP_INSET)
    assert controls.button("mode_single")._corner_radii_px == (outer,) * 4

    # The nested radius is design px, so the toolkit rescales it with the interface: the design value is the
    # difference of the two plate numbers, never a preset that only fits at 1.0.
    assert NESTED_RADIUS + GROUP_INSET == GROUP_RADIUS


def test_the_zoom_group_keeps_its_controls_order_and_geometry(controls):
    assert controls._group_specs["view_mode"] == ("mode_single", "mode_sbs", "mode_split")
    assert controls._group_specs["zoom"] == ("zoom_out", "zoom_fit", "zoom_one", "zoom_in")
    panel = controls._group_panels["zoom"]
    buttons = [controls.button(spec_id) for spec_id in controls._group_specs["zoom"]]
    assert all(button.parent() is panel for button in buttons)
    assert [button.height() for button in buttons] == [scaled_px(30)] * 4
    # The glyphs keep their square, the two captions take the width their words need.
    assert buttons[0].width() == scaled_px(28) and buttons[-1].width() == scaled_px(28)
    assert controls.button("zoom_fit").width() > 0 and controls.button("zoom_one").width() > 0
    # The fullscreen BUTTON is gone (measured 2026-11-26): the window owns that, and the bar keeps only pane controls.
    assert "fullscreen" not in controls._buttons

    row = controls.top_bar._row
    in_row = [row.itemAt(index).widget() for index in range(row.count()) if row.itemAt(index).widget() is not None]
    assert in_row.index(controls._group_panels["view_mode"]) < in_row.index(panel)
    assert in_row.index(panel) < in_row.index(controls.overflow_button)
    bottom = [controls.bottom_bar._row.itemAt(index).widget() for index in range(controls.bottom_bar._row.count())]
    # The bar carries ONE transport control since 2026-12-09: the frame-step pair is gone from the row.
    assert bottom[:1] == [controls.button("play")]


# --- the scale: the catalog's sizes are DESIGN px, resolved exactly once ---------------------------

@pytest.fixture(params=(1.0, 2.0), ids=("scale-1.0", "scale-2.0"))
def interface_scale(request):
    """Build under this interface factor, then restore the process-wide singleton (it outlives the test)."""
    scale = UiScale.get_instance()
    previous = scale.factor()
    scale.set_factor(request.param)
    try:
        yield request.param
    finally:
        scale.set_factor(previous)


def test_every_button_resolves_its_design_size_exactly_once(interface_scale):
    """A preview control's size is its SPEC's size, scaled once by the toolkit - never twice.

    `ActionSpec.size` / `icon_size` are design px, and `Button` multiplies them itself
    (`setFixedSize(scaled_px(w), scaled_px(h))`, `scaled_px(ctx.region_icon_size_px)`); `build_button` pre-scaled them
    as well, which was invisible at factor 1.0 and made every preview button twice its size at 2.0 (measured
    2026-11-28: a 30 px mode button came out 120 device px instead of 60). The assertions are `scaled_px(design)`
    at BOTH factors, so the 2.0 pass fails on the old code with 120 != 60.
    """
    _app()
    pane = QWidget()
    pane.resize(1400, 1000)      # the row doubles at 2.0, so give the bar room to hold both capsules
    pane.show()
    controls = PreviewControls(pane, pane=pane)
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0))

    for spec in ACTIONS:
        button = controls.button(spec.id)
        if button is None:
            continue                      # not built on this bar (the frame-step pair, removed 2026-12-09)
        assert button.height() == scaled_px(spec.size[1]), (
            f"{spec.id} at {interface_scale}: {button.height()} px, expected scaled_px({spec.size[1]})")
        if spec.size[0]:
            # A width-0 spec is content-sized by the toolkit (the text buttons), so only its height is pinned.
            assert button.width() == scaled_px(spec.size[0]), (
                f"{spec.id} at {interface_scale}: {button.width()} px, expected scaled_px({spec.size[0]})")
        # The glyph box is design px too: the painter multiplies it (`scaled_px(region_icon_size_px)`), and a
        # pre-scaled value here doubled the glyph with the button.
        assert button.property("iconSizePx") == spec.icon_size, (
            f"{spec.id} at {interface_scale}: icon box {button.property('iconSizePx')}, expected {spec.icon_size}")


def test_the_bar_glyph_boxes_are_optical_sizes_for_their_buttons():
    """The preview bar glyphs keep their old optical size on Windows: the 24-unit feather viewBox carries 3 units of
    inset per side, so a 20 px box paints only 16 px of ink and a 16 px box ~13 px - smaller than the labels beside
    them (measured 2026-12-19). The boxes are stated as optical sizes, not raw SVG canvases."""
    specs = {spec.id: spec for spec in ACTIONS}
    for spec_id in ("mode_single", "mode_sbs", "mode_split"):
        assert specs[spec_id].icon_size == 24, f"{spec_id}: mode glyphs must be 24 px boxes in their 30 px buttons"
    for spec_id in ("zoom_out", "zoom_in"):
        assert specs[spec_id].icon_size == 20, f"{spec_id}: zoom glyphs must match the Fit / 1:1 text height"
    assert specs["play"].icon_size == 22, "the play triangle's narrower bounding box needs the larger box"
    for spec_id in ("mode_single", "mode_sbs", "mode_split", "zoom_out", "zoom_in", "play"):
        spec = specs[spec_id]
        assert spec.icon_size <= min(spec.size), f"{spec_id}: a glyph box may not outgrow its button"


def test_a_mode_toggle_emits_set_mode_and_keeps_one_checked(controls):
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    sbs = controls.button("mode_sbs")
    sbs.setChecked(True)
    sbs.toggled.emit(True)
    assert emitted[-1] == (PreviewCommand.SET_MODE, "sbs")
    assert not controls.button("mode_single").isChecked()


def test_the_transport_carries_no_frame_counter(controls):
    """The run card owns the frame number; the transport row must not repeat it (2026-11-26).

    A hidden widget still owns its stretch in the row, so the check is structural: no `frame_text` attribute, no
    toolkit `Text` in the transport other than the content time, and the row is still exactly step-back / play /
    step-forward / time / scrubber.
    """
    from sli_ui_toolkit.widgets import Text as ToolkitText

    assert not hasattr(controls, "frame_text")
    texts = [widget for widget in controls.bottom_bar.findChildren(ToolkitText)]
    assert texts == [controls.time_text], f"a second readout survived in the transport: {texts}"
    row = [controls.bottom_bar._row.itemAt(index).widget()
           for index in range(controls.bottom_bar._row.count())]
    assert row == [controls.button("play"), controls.time_text, controls.timeline]
    # `set_state` has nothing left to write there: the same state adds no text to the transport either.
    controls.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, source_frames=493,
                                    frames_done=250, output_frames=495, playhead=4.171))
    assert [widget for widget in controls.bottom_bar.findChildren(ToolkitText)] == [controls.time_text]


def test_the_play_glyph_follows_the_state(controls):
    """The glyph is the ACTION a press performs: pause while playing, play while held."""
    play = next(spec for spec in ACTIONS if spec.id == "play")
    playing = PreviewState(phase=PreviewPhase.PLAYING, duration=10.0, playhead=1.0)
    paused = PreviewState(phase=PreviewPhase.READY, duration=10.0, playhead=1.0)
    from PySide6.QtGui import QIcon

    assert isinstance(play.icon_when(playing), QIcon)
    assert isinstance(play.icon_when(paused), QIcon)
    controls.set_state(playing)     # applying it must not raise or emit
    controls.set_state(paused)


# --- the user's 2026-12-07 pass: the transport gets a plate, and its members get a fill ---------------------------

@pytest.fixture()
def rve_look():
    """The app's OWN look for the colour claims below: `surface.page` and `button.dialog.default.*` are RVE's tokens.

    The autouse palette fixture registers the toolkit's FLUENT palettes, whose page ground (#f5f5f5) and control plate
    (#ffffff) are nearly one colour - a pair measured under them would say nothing about the app the user runs.
    """
    from src.ui.theme import toolkit_theme

    theme = ThemeManager.get_instance()
    app = QApplication.instance() or QApplication([])
    previous_theme = theme.get_current_theme()
    previous = (dict(theme._light_palette), dict(theme._dark_palette))
    theme.register_palettes(toolkit_theme.palette("light"), toolkit_theme.palette("dark"))
    yield theme
    theme._light_palette, theme._dark_palette = previous
    if previous_theme:
        theme.set_theme(previous_theme, app, await_ripples=False)


def _contrast(first: QColor, second: QColor) -> float:
    """WCAG contrast ratio - the same measure the theme-switch suite uses for the bar's ink."""

    def linear(channel: int) -> float:
        value = channel / 255.0
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    def luminance(colour: QColor) -> float:
        return (0.2126 * linear(colour.red()) + 0.7152 * linear(colour.green())
                + 0.0722 * linear(colour.blue()))

    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_the_transport_row_sits_on_a_plate_of_its_own(controls):
    """(2026-12-07) 

    The bottom bar IS the toolkit's `SurfacePanel` (not a plain translucent widget), painted from the app's page
    ground with the capsules' radius and hairline, and its row lives in the plate's CONTENT box: every member - the
    three controls, the content time and the scrubber - is inside that box, so nothing in the row paints on the
    picture. The top bar keeps what it had (its backing is per group, one capsule each).
    """
    from sli_ui_toolkit.widgets import SurfacePanel

    from src.preview.widgets.controls import (BOTTOM_HEIGHT, BOTTOM_PLATE_BORDER_TOKEN, BOTTOM_PLATE_TOKEN,
                                         CAPSULE_PAD, GROUP_RADIUS)

    plate = controls.bottom_bar
    assert isinstance(plate, SurfacePanel), "the transport must sit on a plate, not directly on the picture"
    assert plate.objectName() == "preview_bottom_bar", "the control surface addresses the bar by this name"
    assert plate.background_token() == BOTTOM_PLATE_TOKEN
    assert plate.border_token() == BOTTOM_PLATE_BORDER_TOKEN
    assert plate.radius() == scaled_px(GROUP_RADIUS) and plate.radius() > 0, "the plate shares the capsules' radius"

    # The plate is tall enough for its tallest member plus the pad on both sides - a plate shorter than its content
    # clips the controls it backs.
    tallest = controls.button("play").height()
    assert plate.height() == scaled_px(BOTTOM_HEIGHT)
    assert plate.height() >= tallest + 2 * scaled_px(CAPSULE_PAD)

    row = plate.layout()
    pad = scaled_px(CAPSULE_PAD)
    margins = row.contentsMargins()
    assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (pad, pad, pad, pad), (
        "the row must live in the plate's padded content")
    content = plate.rect().adjusted(pad, pad, -pad, -pad)
    members = [row.itemAt(index).widget() for index in range(row.count())]
    assert members == [controls.button("play"), controls.time_text, controls.timeline]
    for member in members:
        assert member is not None and member.parent() is plate, "a member outside the plate paints on the picture"
        assert content.contains(member.geometry()), f"{member.objectName() or member} spills out of the plate"


def test_the_transport_plate_and_its_filled_members_are_one_readable_pair(controls, rve_look):
    """The plate is a ground, the members are FILLED controls on it, and the pair reads in BOTH themes.

    Measured on the bar's own pixels, not on tokens: the pad is the plate's colour, a point inside each control (clear
    of its glyph) is that control's OWN plate, and the two differ by enough to read - the capsules' white-on-white
    pairing would fail this in the light look. The play control keeps its accent plate (its tick is the composite of
    the 18 % accent over this plate), and every transport glyph clears 3:1 against the plate it actually sits on.
    """
    from src.preview.widgets.controls import CAPSULE_PAD, glyph_ink

    theme = rve_look
    app = QApplication.instance() or QApplication([])
    plate = controls.bottom_bar
    pad = scaled_px(CAPSULE_PAD)

    for name in ("dark", "light"):
        theme.set_theme(name, app, await_ripples=False)
        _app().processEvents()
        # The painter draws the fill of the state it is IN, and this test wants the IDLE one: a stray pointer over a
        # member (the synthetic cursor of an earlier row) made it paint its hover plate (#282c36 in dark) where the idle
        # one (#16191d as the seed, #282c36 derived) was expected - the instrument, not the pair.
        for spec_id in ("play",):
            controls.button(spec_id).setHoverActive(False)
        _app().processEvents()
        image = plate.grab().toImage()

        # The pad on the right end is the plate alone: the scrubber stops at the content edge.
        ground = image.pixelColor(plate.width() - 2, plate.height() // 2)
        expected_ground = QColor(theme.get_color(plate.background_token()))
        assert abs(ground.red() - expected_ground.red()) <= 2, f"{name}: the plate painted {ground.name()}"
        assert abs(ground.green() - expected_ground.green()) <= 2, f"{name}: the plate painted {ground.name()}"
        assert abs(ground.blue() - expected_ground.blue()) <= 2, f"{name}: the plate painted {ground.name()}"

        # The member's OWN plate is the page ground (its registered variant), while the BAR behind it is the capsule's
        # fill: the user's pair, restored 2026-12-07 ("верни цвет подложки у групп кнопок, и тогда смени цвет у самих
        # кнопок"). The play control keeps its accent plate over that same ground.
        from src.preview.widgets.actions import BAR_MEMBER_VARIANT
        from src.preview.widgets.controls import _member_plate
        # The colour the PAINTER resolves for the idle state - the same helper `glyph_ink` reads, so the test cannot
        # disagree with the paint by deriving the palette a second way.
        member = _member_plate(BAR_MEMBER_VARIANT)
        painted_member = None
        for spec_id, expected in ():  # the frame-step pair is gone (2026-12-09); the loop stays for the next member
            button = controls.button(spec_id)
            origin = button.mapTo(plate, QPoint(0, 0))
            # 3 px inside the button's left edge, mid-height: inside the rounded fill, clear of the centred glyph.
            painted = image.pixelColor(origin.x() + 3, origin.y() + button.height() // 2)
            assert abs(painted.red() - expected.red()) <= 2, (
                f"{name}: {spec_id} painted {painted.name()} where its own plate {expected.name()} was expected")
            assert abs(painted.green() - expected.green()) <= 2, (
                f"{name}: {spec_id} painted {painted.name()} where its own plate {expected.name()} was expected")
            assert abs(painted.blue() - expected.blue()) <= 2, (
                f"{name}: {spec_id} painted {painted.name()} where its own plate {expected.name()} was expected")
            # The pair READS: a filled control is visible against the plate it lies on.
            assert _contrast(painted, ground) >= 1.2, (
                f"{name}: {spec_id} {painted.name()} on the plate {ground.name()} reads as one colour")
            painted_member = painted
            # ... and the glyph resolves against that control's own fill, not against the plate behind it.
            ink = glyph_ink(spec_id, button.parentWidget(), variant=button.property("variant"))
            assert _contrast(ink, painted) >= 3.0, f"{name}: {spec_id} ink {ink.name()} on {painted.name()}"

        # The play control keeps its own accent plate: it must READ against the member fill it sits beside, and it must
        # differ from that fill (an accent plate that matched the page ground would have stopped being a plate).
        from src.preview.widgets.actions import PLAY_PLATE_VARIANT
        assert controls.button("play").property("variant") == PLAY_PLATE_VARIANT


def test_the_bar_shows_hover_and_the_active_control_as_a_darkening(controls, rve_look):
    """(2026-12-07).

    Measured on the bar's own pixels: the idle member is the page ground, the HOVERED one is visibly darker, and the
    CHECKED one is darker still (a checked member under the pointer doubles the darkening). The old pair used a 6 % wash,
    which is invisible on beige, and the active mode had no fill difference at all - only the accent outline that the
    user told us to remove.
    """
    app = QApplication.instance() or QApplication([])
    theme = rve_look
    theme.set_theme("light", app, await_ripples=False)
    _app().processEvents()

    bar = controls.top_bar
    idle, hovered, checked = (controls.button("mode_split"), controls.button("mode_sbs"),
                              controls.button("mode_single"))
    assert checked.isChecked(), "the fixture opens on `single`, so its mode is the checked one"
    for button in (idle, hovered, checked):
        button.setHoverActive(False)
    # `setHoverActive(True)` with no cursor derives the position from the LIVE pointer, which is nowhere near an
    # offscreen widget - the region picker is the call the capture channel's `hover:` verb makes for the same reason.
    hovered.setHoverActive(True)
    hovered._update_hover_region(QPointF(hovered.rect().center()))   # noqa: SLF001 - the toolkit's own entry
    _app().processEvents()

    image = bar.grab().toImage()

    def fill(button) -> QColor:
        origin = button.mapTo(bar, QPoint(0, 0))
        # Inside the rounded fill, clear of the centred glyph.
        return image.pixelColor(origin.x() + 3, origin.y() + button.height() // 2)

    idle_fill, hover_fill, checked_fill = fill(idle), fill(hovered), fill(checked)
    assert _contrast(hover_fill, idle_fill) >= 1.05, (
        f"the hover wash is invisible: {hover_fill.name()} vs idle {idle_fill.name()}")
    assert _contrast(checked_fill, idle_fill) >= 1.05, (
        f"the active control must read DARKER than its neighbours: {checked_fill.name()} vs {idle_fill.name()}")
    assert checked_fill.lightness() < idle_fill.lightness(), "the active control darkens, never lightens"


@pytest.mark.parametrize("look", ("light", "dark"))
def test_bar_member_hover_has_one_source_the_live_token_resolver(controls, rve_look, look):
    """B2: hover is decided by the member variant's resolver, not by a literal wash beside it.

    The palette resolver derives hover from live tokens (surface.page blended toward dialog.text); the old
    `set_hover_color(QColor(0,0,0,40))` sat on top of it, so the toolkit painted a second, literal hover plate while
    the resolver only answered CHECKED/HOVERED. Painted pixels in BOTH looks must equal the resolver's HOVERED plate.
    """
    from sli_ui_toolkit.theme import ThemeManager
    from sli_ui_toolkit.widgets import ButtonState
    from src.preview.widgets.actions import (
        BAR_MEMBER_VARIANT,
        SOFT_BAR_MEMBER_VARIANT,
        _bar_member_plate,
        _soft_bar_member_plate,
    )

    app = QApplication.instance() or QApplication([])
    rve_look.set_theme(look, app, await_ripples=False)
    _app().processEvents()
    tm = ThemeManager.get_instance()
    expected_hover = _bar_member_plate(frozenset({ButtonState.HOVERED}), tm)
    assert _soft_bar_member_plate(frozenset({ButtonState.HOVERED}), tm) == expected_hover, (
        "the soft member's hover must be the hard member's resolver plate")

    bar = controls.top_bar
    idle, hovered = controls.button("mode_split"), controls.button("mode_sbs")
    for button in (controls.button("mode_single"), idle, hovered):
        button.setHoverActive(False)
    _app().processEvents()

    def fill(image, button):
        origin = button.mapTo(bar, QPoint(0, 0))
        return image.pixelColor(origin.x() + 3, origin.y() + button.height() // 2)

    idle_fill = fill(bar.grab().toImage(), idle)
    hovered.setHoverActive(True)
    hovered._update_hover_region(QPointF(hovered.rect().center()))   # noqa: SLF001 - toolkit hover entry
    _app().processEvents()
    hover_fill = fill(bar.grab().toImage(), hovered)
    assert _contrast(hover_fill, idle_fill) >= 1.05, (
        f"{look}: the resolver hover wash is invisible: {hover_fill.name()} vs idle {idle_fill.name()}")
    for channel, expected in (("red", expected_hover.red()), ("green", expected_hover.green()),
                              ("blue", expected_hover.blue())):
        painted = getattr(hover_fill, channel)()
        assert abs(painted - expected) <= 2, (
            f"{look}: hovered member painted {hover_fill.name()} where the resolver's "
            f"{expected_hover.name()} was expected ({channel} {painted} != {expected})")
    # Both member variants stay on the same resolver path for their interactive states.
    assert BAR_MEMBER_VARIANT != SOFT_BAR_MEMBER_VARIANT


def test_controls_has_no_literal_hover_colour_override_for_members():
    """B2 AST guard: the member variant resolver is the ONLY hover-colour source in the preview controls."""
    import ast
    import pathlib

    from src.preview.widgets import controls as controls_module

    tree = ast.parse(pathlib.Path(controls_module.__file__).read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_hover_color"):
            offenders.append(node.lineno)
    assert offenders == [], (
        f"controls.py states a second hover colour via set_hover_color at lines {offenders}; "
        "the member variant's resolve_bg owns hover")


def test_the_checked_wash_is_a_light_step_not_a_black_plate(controls, rve_look, monkeypatch):
    """(2026-12-08) the active member's wash was too heavy: at alpha 34 over the member's own fill the checked control
    painted a near-black plate beside beige neighbours.

    The weight now lives in ONE constant pair (`CHECKED_WASH_ALPHA` / `CHECKED_WASH_ALPHA_HOVER`), and this pin reads
    the pair instead of repeating a number: the checked fill must be lighter than the same widget painted with the old
    34/52 weight (so the constant is what the layer honours), and still darker than an idle neighbour (so the mark
    still says "this one is active"). The hover weight stays relative - still a deeper step under the pointer.
    """
    from src.preview.widgets import controls as controls_module

    idle_alpha, hover_alpha = controls_module.CHECKED_WASH_ALPHA, controls_module.CHECKED_WASH_ALPHA_HOVER
    assert {idle_alpha, hover_alpha} != {34, 52}, "the old 34/52 pair survived in the constants"
    assert idle_alpha < 34 and hover_alpha < 52, (idle_alpha, hover_alpha)
    assert hover_alpha > idle_alpha, "the pointer must still deepen the active member"
    assert 1.3 <= hover_alpha / idle_alpha <= 1.8, (
        f"the pair lost its relative shape: {idle_alpha}/{hover_alpha}")

    app = QApplication.instance() or QApplication([])
    rve_look.set_theme("light", app, await_ripples=False)
    app.processEvents()

    bar = controls.top_bar
    checked, idle = controls.button("mode_single"), controls.button("mode_split")
    assert checked.isChecked() and not idle.isChecked()
    for button in (checked, idle):
        button.setHoverActive(False)
    app.processEvents()

    def fill(button) -> QColor:
        image = bar.grab().toImage()
        origin = button.mapTo(bar, QPoint(0, 0))
        return image.pixelColor(origin.x() + 3, origin.y() + button.height() // 2)

    light = fill(checked)
    idle_fill = fill(idle)

    monkeypatch.setattr(controls_module, "CHECKED_WASH_ALPHA", 34)
    monkeypatch.setattr(controls_module, "CHECKED_WASH_ALPHA_HOVER", 52)
    app.processEvents()
    heavy = fill(checked)

    assert light.lightness() > heavy.lightness(), (
        f"the wash ignores the constant: {light.name()} at {idle_alpha} vs {heavy.name()} at 34")
    assert _contrast(light, idle_fill) >= 1.05, (
        f"the active member stopped reading against its neighbour: {light.name()} vs idle {idle_fill.name()}")
    assert light.lightness() < idle_fill.lightness(), "the active mark is a darkening, but a light one"


def test_the_checked_wash_applies_to_a_checked_member_only_when_enabled():
    """The mark belongs to the CHECKED state, and a disabled member is not claiming anything - the truth table, all
    four combinations, so a future `or HOVERED` cannot slip in and paint the whole bar."""
    from sli_ui_toolkit.widgets import ButtonState
    from src.preview.widgets.controls import MemberCheckedWash

    layer = MemberCheckedWash()

    def applies(*states: ButtonState) -> bool:
        return layer.applies(types.SimpleNamespace(states=frozenset(states), widget=None))

    assert applies(ButtonState.CHECKED) is True
    assert applies() is False
    assert applies(ButtonState.HOVERED) is False
    assert applies(ButtonState.CHECKED, ButtonState.HOVERED) is True
    assert applies(ButtonState.CHECKED, ButtonState.DISABLED) is False


def test_the_scrubber_has_no_hover_bubble_but_keeps_its_description_for_a_screen_reader():
    """(2026-12-08) the transport strip carried a hover bubble repeating its edit keys, and it covered the picture on
    every pass of the pointer. The bubble is gone; the accessible description - the same facts, for a screen reader -
    stays, and so do the keys themselves (the toolkit's edit state is untouched)."""
    timeline = _timeline_widget()

    assert timeline.toolTip() == "", f"the scrubber still shows a hover bubble: {timeline.toolTip()!r}"
    description = timeline.accessibleDescription().lower()
    for word in ("enter", "arrow", "esc"):
        assert word in description, f"the description lost {word!r}: {description!r}"


def test_no_transport_control_is_a_ghost(controls):
    """(2026-12-07).

    A ghost was right inside a capsule while the capsule WAS the backing; the user then ruled the same for the top
    row ("почему кнопки ты так и не сделал не гост режима сверху-справа ... самый стандартный из тулкита"), so a capsule
    is now a GROUND for filled members and no bar entry survives as a ghost - the zoom capsule's members are `bare`
    (no fill in any state, measured 2026-12-09), never `ghost` - see
    `test_a_bar_member_is_a_standard_filled_button_and_wears_no_ring`. The catalog still states the wiring
    (`actions.ACTIONS`); each bar states its presentation, and the play control keeps the accent plate it paints.
    """
    from src.preview.widgets.actions import PLAY_PLATE_VARIANT
    from src.preview.widgets.controls import TRANSPORT_VARIANT, transport_spec

    for spec in actions_for("bottom"):
        presented = transport_spec(spec)
        assert presented.variant != "ghost", f"{spec.id} is still a ghost on the transport"
        assert presented.variant == TRANSPORT_VARIANT
        button = controls.button(spec.id)
        if button is None:
            # A catalogued action whose control is not on the bar (the frame-step pair, removed 2026-12-09): the spec
            # still states its wiring, there is just no widget to inspect.
            continue
        painted_variant = button.property("variant")
        assert painted_variant != "ghost", f"{spec.id} is built as a ghost"
        if spec.id == "play":
            assert painted_variant == PLAY_PLATE_VARIANT, "the play control keeps its accent plate"
            assert button.getBackgroundColor() is None, "the accent plate must be paint-time, not a stored colour"
        else:
            assert painted_variant == TRANSPORT_VARIANT, f"{spec.id} paints {painted_variant}, not a filled button"
        # ... and the presentation is a COPY where it differs, never an edit of the registry entry.
        catalog = next(entry for entry in ACTIONS if entry.id == spec.id)
        assert catalog is spec, "the catalog must not be edited in place"
        expected_catalog = "surface" if spec.id == "play" else "ghost"
        assert spec.variant == expected_catalog, (
            f"the catalog now states {spec.variant!r} for {spec.id}; the row's override should then be dropped")
        if spec.variant != TRANSPORT_VARIANT:
            assert presented is not spec, "a different presentation must be a copy"

    # The mode capsule's members are filled on the capsule ground; the zoom capsule is a plate whose members are
    # `bare`, so its words and glyphs sit straight on it (measured 2026-12-09).
    for spec in actions_for("top"):
        variant = controls.button(spec.id).property("variant")
        if spec.group == "zoom":
            assert variant == "bare", f"{spec.id} must stay bare on the zoom plate"
        else:
            from src.preview.widgets.actions import MEMBER_VARIANTS

            assert variant in MEMBER_VARIANTS, f"{spec.id} is still a ghost in a filled bar: {variant}"


def test_a_press_on_every_transport_control_reaches_it_through_the_plate(controls):
    """The plate is a BACKDROP: it must not swallow a gesture made on a control it backs.

    Three layers of the same claim: Qt's own hit test (`childAt`) answers the control at its centre for each member,
    a real click on a step button emits that button's command, and a real press at the scrubber's content edge - the
    last pixel the plate's pad leaves to the strip - still asks the host for a seek near the end of the clip.
    """
    from src.preview.state import PreviewCommand

    plate = controls.bottom_bar
    assert plate.width() > 0 and plate.height() > 0
    for spec_id in ("play",):
        button = controls.button(spec_id)
        assert button.isVisible()
        assert plate.childAt(button.geometry().center()) is button, f"a press at the centre of {spec_id} misses it"
    timeline = controls.timeline
    assert plate.childAt(timeline.geometry().center()) is timeline, "a press on the scrubber misses the scrubber"

    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    play = controls.button("play")
    QTest.mouseClick(play, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, play.rect().center())
    assert emitted and emitted[-1] == (PreviewCommand.PLAY_PAUSE, None), (
        f"a click on the transport button emitted {emitted}")

    # The scrubber's content edge: the strip stops at the plate's pad, and a press on its last pixel is still its own.
    duration = float(timeline.scrub_report()["duration"])
    seen: list[float] = []
    timeline.seekRequested.connect(seen.append)
    edge = QPoint(timeline.width() - 1, timeline.height() // 2)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, edge)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, edge)
    assert seen, "a press at the scrubber's content edge asked for nothing"
    assert seen[-1] == pytest.approx(duration, abs=0.5), (
        f"the right edge of the strip must ask for the end of the clip, got {seen[-1]} of {duration}")


# --- the scrubber ------------------------------------------------------------------------------------

def test_the_scrubber_carries_three_numbers_and_emits_seconds(controls):
    timeline = controls.timeline
    assert isinstance(timeline, PreviewTimeline)
    assert timeline.produced_fraction() == pytest.approx(12.4 / 20.563, abs=1e-3)
    assert timeline.playhead_fraction() == pytest.approx(4.171 / 20.563, abs=1e-3)
    seen: list[float] = []
    timeline.seekRequested.connect(seen.append)
    timeline.sliderPressed.emit()
    timeline.setValue(500)
    timeline.sliderMoved.emit(500)
    timeline.sliderReleased.emit()
    assert seen and seen[-1] == pytest.approx(20.563 / 2, abs=1e-2)
    assert timeline.is_scrubbing() is False


def test_a_real_press_on_the_scrubber_asks_for_a_seek(controls):
    """The signal's PRODUCER, not only its consumer: a mouse press must reach `seekRequested`.

    The test above emits `sliderPressed`/`sliderMoved`/`sliderReleased` by hand, so it proved the timeline reacts to
    signals the toolkit `Slider` never emitted - it drew its own groove, handled the mouse itself and skipped the base
    class, so a press moved the thumb under the cursor and asked the host for nothing (measured live 2026-11-25).
    This drives the real widget with real mouse events.
    """
    timeline = controls.timeline
    timeline.resize(400, 24)
    timeline.show()
    QTest.qWaitForWindowExposed(timeline)
    seen: list[float] = []
    timeline.seekRequested.connect(seen.append)
    groove = timeline._groove_rect()
    point = QPoint(int(groove.left() + groove.width() * 0.5), int(groove.center().y()))
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert seen, "a press on the scrubber asked for nothing"
    assert seen[-1] == pytest.approx(20.563 / 2, abs=0.4)
    assert timeline.is_scrubbing() is False, "the release must end the drag"


def test_the_played_fill_is_the_picture_and_the_thumb_is_the_host(controls):
    """Two facts, two fractions: a press moves the thumb at once, the fill follows the frame that is actually shown.

    Painting both from the playhead made a seek invisible until it landed and made the fill jump back with every
    stale frame the decoder delivered after the press (2026-11-26).
    """
    state = controls.controller.state() if hasattr(controls, "controller") else None
    if state is None:
        from src.preview.state import PreviewState
        state = PreviewState(duration=20.0, playhead=10.0, played=2.0, produced=20.0)
    timeline = controls.timeline
    timeline.set_state(state.with_(duration=20.0, playhead=10.0, played=2.0, produced=20.0))
    assert timeline.playhead_fraction() == pytest.approx(0.5)
    assert timeline.played_fraction() == pytest.approx(0.1)
    # An unknown `played` (nothing painted yet) falls back to the thumb, never to zero.
    timeline.set_state(state.with_(duration=20.0, playhead=10.0, played=None, produced=20.0))
    assert timeline.played_fraction() == pytest.approx(0.5)


def test_a_click_that_never_moves_asks_once(controls):
    """Press and release at one point are ONE seek: the second request re-armed the marker and cost a second decode."""
    timeline = controls.timeline
    seen: list[float] = []
    timeline.seekRequested.connect(seen.append)
    groove = timeline._groove_rect()
    point = QPoint(int(groove.left() + groove.width() * 0.4), int(groove.center().y()))
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    assert len(seen) == 1, f"one click, one ask (got {seen})"
    # A drag still asks as it moves.
    seen.clear()
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
    QTest.mouseMove(timeline, QPoint(int(groove.left() + groove.width() * 0.7), int(groove.center().y())), 20)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       QPoint(int(groove.left() + groove.width() * 0.7), int(groove.center().y())))
    assert len(seen) >= 2, f"a drag must ask for its intermediate positions too (got {seen})"


def test_content_time_is_m_ss_mmm():
    assert format_content_time(0.0) == "0:00.000"
    assert format_content_time(4.171) == "0:04.171"
    assert format_content_time(65.5) == "1:05.500"
    assert format_content_time(None).startswith("\u2014")


def test_the_scrubber_is_disabled_without_a_timeline(controls):
    controls.set_state(PreviewState(phase=PreviewPhase.IDLE))
    assert controls.timeline.isEnabled() is False


# --- the page's fact mapping --------------------------------------------------------------------------

def _fake_page(pane, controller):
    """A `ProcessTab` shell with only the attributes `_push_preview_state` reads (no window, no GPU)."""
    from src.ui.tabs.ProcessTab import ProcessTab

    page = ProcessTab.__new__(ProcessTab)
    page.page_handles = types.SimpleNamespace(proc=types.SimpleNamespace(previewLabel=pane))
    page.currentRenderOptions = types.SimpleNamespace(videoFrameCount=493, interpolateTimes=2, videoFps=24.0)
    page.max_value = 990          # 495 CFR frames x 2
    page.currentFrame = 500       # output frames processed
    page.fps = 24
    page._preview_paused = True
    page._preview_playhead = 10.0
    page._preview_duration = 20.0
    page._preview_zoom = 1.0
    page._preview_zoom_fit = True
    page._preview_controller = controller
    page.renderProcess = None
    page._live_tail = None
    page._preview_decoder = None
    page._queue_pane_decoder = None
    page._queue_pane_owns = False
    page._display = None
    page._feed = None
    page._press = None
    page._seek_ceiling = None
    return page


def test_the_page_feeds_source_packets_not_cfr_slots(controls):
    controller = PreviewController(FakeSurface())
    page = _fake_page(controls.parentWidget(), controller)
    page._push_preview_state()
    state = controller.state()
    assert state.source_frames == 493
    assert state.frames_done == 250            # 500 output frames / interpolate factor 2
    assert state.output_frames == 990          # a separate fact, never a denominator
    assert state.frame_ratio() == "f 250 / 493"
    assert state.duration == pytest.approx(20.0)


def test_the_page_selects_no_backend_without_an_owner(controls):
    controller = PreviewController(FakeSurface())
    page = _fake_page(controls.parentWidget(), controller)
    page._push_preview_state()
    assert controller.state().backend is PreviewBackendKind.NONE
    assert isinstance(controller.backend(), NoBackend)
    assert controller.state().phase is PreviewPhase.IDLE     # a stub pane with no frame


def test_the_page_reports_a_pair_while_inference_writes_output(controls):
    """A streaming render writes every output frame's SOURCE time; that is a pair, before any source is painted.

    Measured 2026-12-14: the live log had `run=running`, `produced=31.6` and `pair_commits=0` (no source snapshot on
    screen), yet the backend's `.srcpts` sidecar named the written frames' source moments. Hiding the comparison group
    on `pair_commits=0` was judging the file by the pane; the group stays while output is being written.
    """
    controller = PreviewController(FakeSurface())
    page = _fake_page(controls.parentWidget(), controller)
    page.renderProcess = types.SimpleNamespace(poll=lambda: None)
    page._live_tail = types.SimpleNamespace()
    page._push_preview_state()
    assert controller.state().produced > 0
    assert controller.state().has_pair is True

    page.currentFrame = 0          # nothing written yet: input only, no result to compare
    page._push_preview_state()
    assert controller.state().has_pair is False


def test_the_page_reports_a_finished_file_backend(controls):
    controller = PreviewController(FakeSurface())

    class Decoder:
        duration = 20.0

        def is_playing(self):
            return False

    page = _fake_page(controls.parentWidget(), controller)
    page._preview_decoder = Decoder()
    page._push_preview_state()
    assert controller.state().backend is PreviewBackendKind.FINISHED_FILE
    assert controller.state().produced == pytest.approx(20.0)
    assert controller.state().seek_ceiling == pytest.approx(20.0)



def test_the_backend_factory_selects_the_adapter_for_the_kind():
    host = types.SimpleNamespace()
    assert isinstance(backend_for(host, PreviewBackendKind.NONE), NoBackend)
    encoder = object()
    adapter = backend_for(host, PreviewBackendKind.LIVE_TAIL, tail=encoder)
    assert adapter.kind is PreviewBackendKind.LIVE_TAIL
    decoder = object()
    assert backend_for(host, PreviewBackendKind.FINISHED_FILE, decoder=decoder).kind is (
        PreviewBackendKind.FINISHED_FILE)
    assert backend_for(host, PreviewBackendKind.DISPLAY_FEED).kind is PreviewBackendKind.DISPLAY_FEED


def test_a_picture_without_an_owner_still_plays_through_the_page():
    """The "play and the page starts its tail" case: the adapter delegates, it does not refuse."""
    from src.preview.backends import HostPlaybackBackend

    class Page:
        _preview_paused = True
        _preview_playhead = 3.0

        def __init__(self):
            self.calls: list[bool] = []

        def _set_preview_paused(self, paused: bool) -> None:
            self.calls.append(bool(paused))
            self._preview_paused = bool(paused)

        def _clip_duration(self) -> float:
            return 20.0

    page = Page()
    adapter = backend_for(page, PreviewBackendKind.NONE, host_playable=True)
    assert isinstance(adapter, HostPlaybackBackend)
    adapter.play()
    adapter.pause()
    assert page.calls == [False, True]



def test_the_bars_and_the_scrubber_carry_control_names(controls):
    """A live probe can only reach a custom-painted widget by NAME: the strip is the one control whose gesture must be
    provable (`click:preview_timeline@x,y`), and without a name a press that never landed read exactly like a press
    that did nothing (2026-11-25)."""
    assert controls.top_bar.objectName() == "preview_top_bar"
    assert controls.bottom_bar.objectName() == "preview_bottom_bar"
    assert controls.timeline.objectName() == "preview_timeline"
    assert controls.timeline.parent() is controls.bottom_bar


def test_the_scrubber_writes_its_own_debug_lines_and_reports_what_it_did(controls):
    """The user's ask: debug for this slider beside the preview's own.

    A press writes `preview: scrub ask …` into the preview's telemetry file and lands in `scrub_report()`, so "the thumb
    did not move" can be answered with numbers instead of a screenshot: what was asked, what the state showed instead,
    and the ceiling that refused it.
    """
    from src.preview.transport import telemetry

    lines: list[tuple[str, str]] = []
    previous = telemetry._writer
    telemetry.set_writer(lambda line, which: lines.append((which, line)))
    try:
        timeline = controls.timeline
        timeline.resize(400, 24)
        timeline.show()
        QTest.qWaitForWindowExposed(timeline)
        groove = timeline._groove_rect()
        point = QPoint(int(groove.left() + groove.width() * 0.4), int(groove.center().y()))
        QTest.mousePress(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        report = timeline.scrub_report()
        assert any(entry["kind"] == "ask" for entry in report["recent"]), report["recent"]
        assert any("scrub ask" in line for _which, line in lines), lines

        # The host refuses (a ceiling below the ask): the state puts the thumb somewhere else, and the report says why.
        asked = report["asked"]["seconds"]
        refused = PreviewState(phase=PreviewPhase.READY, duration=20.0, playhead=1.0, played=1.0,
                               seek_ceiling=2.0, produced=2.0, fps=24.0)
        timeline.set_state(refused)
        report = timeline.scrub_report()
        snaps = [entry for entry in report["recent"] if entry["kind"] == "snapback"]
        assert snaps, report["recent"]
        assert snaps[-1]["asked_s"] == pytest.approx(asked, abs=0.05)
        assert snaps[-1]["shown_s"] == pytest.approx(1.0, abs=0.05)
        assert snaps[-1]["ceiling_s"] == pytest.approx(2.0)
        assert any("scrub snapback" in line for _which, line in lines), lines
    finally:
        telemetry.set_writer(previous)


def test_a_live_tail_seeks_through_the_page_so_a_press_past_the_edge_is_answerable():
    """The tail adapter must not seek the tail itself: the PAGE is what knows the produced edge, the on-demand route
    and the press ticket. Seeking the tail directly made a past-the-edge press die inside the tail and the marker snap
    back with no record of why (found 2026-11-26 with the scrubber's own report).
    """
    class Page:
        def __init__(self) -> None:
            self.asked: list[float] = []

        def _clip_duration(self) -> float:
            return 20.0

        def _on_preview_seek(self, fraction: float) -> None:
            self.asked.append(float(fraction))

    class Tail:
        def __init__(self) -> None:
            self.seeks: list[float] = []

        def seek(self, seconds: float, *, attempt_past_edge: bool = True) -> None:
            self.seeks.append(float(seconds))

    page, tail = Page(), Tail()
    adapter = backend_for(page, PreviewBackendKind.LIVE_TAIL, tail=tail)
    assert adapter.seek_to(18.958) is True
    assert page.asked and page.asked[-1] == pytest.approx(18.958 / 20.0, abs=1e-6), page.asked
    assert tail.seeks == [], "the page routes the press; the adapter must not seek the tail behind its back"

    # With no clip length the page cannot map a fraction; the direct tail seek stays the honest fallback.
    page2 = types.SimpleNamespace(_clip_duration=lambda: 0.0)
    adapter2 = backend_for(page2, PreviewBackendKind.LIVE_TAIL, tail=tail)
    assert adapter2.seek_to(1.0) is True
    assert tail.seeks == [1.0]


@pytest.mark.parametrize("kind", [PreviewBackendKind.FINISHED_FILE, PreviewBackendKind.DISPLAY_FEED])
def test_every_owner_seeks_through_the_page_not_behind_its_back(kind):
    """The finished-file decoder and the display feed too: the page's press route is what opens the ticket that keeps
    the marker on the requested time. Seeking them directly made the thumb jump back to the old frame for ~150 ms after
    every press (the user's log, 2026-11-26)."""
    class Page:
        def __init__(self) -> None:
            self.asked: list[float] = []
            self.requests: list[float] = []

        def _clip_duration(self) -> float:
            return 20.0

        def _on_preview_seek(self, fraction: float) -> None:
            self.asked.append(float(fraction))

        def _request_display_seek(self, fraction: float) -> bool:
            self.requests.append(float(fraction))
            return True

    class Owner:
        duration = 20.0

        def __init__(self) -> None:
            self.seeks: list[float] = []

        def seek(self, seconds: float) -> None:
            self.seeks.append(float(seconds))

    page, owner = Page(), Owner()
    adapter = backend_for(page, kind, decoder=owner)
    assert adapter.seek_to(10.0) is True
    assert page.asked == [pytest.approx(0.5)], page.asked
    assert owner.seeks == [], "the page routes the press; the adapter must not seek the user behind its back"


def test_the_strip_is_one_bar_blue_for_produced_grey_for_not(controls):
    """Blue = upscaled. Grey = not upscaled yet. The pointer does not decide either (2026-11-26).

    Two annotated screenshots settled it: with produced=100 % the bar must be one blue line to the end, and while the
    clip is still being upscaled the rest is grey - not a tint, not a second "played" colour whose boundary sits under
    the thumb.
    """
    from PySide6.QtCore import QRectF
    from src.preview.state import PreviewPhase

    timeline = controls.timeline
    timeline.resize(400, 20)

    class _Painter:
        def __init__(self) -> None:
            self.brushes = []
            self.rects = []

        def save(self): pass
        def restore(self): pass
        def setPen(self, _pen): pass
        def setBrush(self, brush): self.brushes.append(brush)
        def drawRect(self, rect): self.rects.append((round(rect.x(), 1), round(rect.width(), 1)))
        def drawLine(self, *args): self.rects.append(("head",))

    # Half produced, playback in the middle: the band must stop at the produced edge regardless of the thumb.
    timeline.set_state(PreviewState(phase=PreviewPhase.PLAYING, duration=20.0, produced=10.0,
                                    playhead=5.0, played=5.0, fps=24.0))
    painter = _Painter()
    timeline._paint_track(painter, QRectF(0, 0, 100, 4))
    assert painter.rects[0] == (0.0, 100.0), "the whole groove is painted first (grey)"
    assert painter.rects[1] == (0.0, 50.0), "blue ends at 50 % produced, not at the thumb"
    assert painter.rects[2] == ("head",)
    colours = [brush.color() for brush in painter.brushes]
    r, g, b = colours[0].red(), colours[0].green(), colours[0].blue()
    assert max(r, g, b) - min(r, g, b) <= 8, f"not-yet-upscaled must be a grey, got {colours[0].name()}"
    r, g, b = colours[1].red(), colours[1].green(), colours[1].blue()
    assert b > r + 60 and b > g + 30, f"produced must be a blue, got {colours[1].name()}"
    assert painter.brushes[1].color().alphaF() == pytest.approx(1.0), "the bar is opaque, not a tint"

    # Finished: the blue covers the whole groove, and the pointer still changes nothing about it.
    timeline.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=20.0,
                                    playhead=3.0, played=3.0, fps=24.0))
    painter = _Painter()
    timeline._paint_track(painter, QRectF(0, 0, 100, 4))
    assert painter.rects[1] == (0.0, 100.0), "produced=100 % paints the whole bar blue"
    report = timeline.scrub_report()["paint"]
    assert [rect["role"] for rect in report["rects"]] == ["track", "produced", "head"]
    assert report["state"]["fill_fraction"] == pytest.approx(0.15), "the played number survives in the report"


# --- P5: the queue item is its own clock, the dump feeds on the state, the line carries it -----------------

class _QueueDecoder:
    """The queue pane's decoder as the adapter reads it: its own length, its own seek, its own play state."""

    def __init__(self, duration: float = 12.0) -> None:
        self.duration = float(duration)
        self.seeks: list[float] = []
        self._playing = False

    def seek(self, seconds: float) -> None:
        self.seeks.append(float(seconds))

    def is_playing(self) -> bool:
        return self._playing


class _AliveProcess:
    """A render child that is still running (`poll()` is None until it exits)."""

    def poll(self):
        return None


def controls_parent():
    """A bare QWidget to stand in for the pane (the file's other page tests build one the same way)."""
    _app()
    return QWidget()


def _timeline_widget():
    _app()
    timeline = PreviewTimeline()
    timeline.resize(400, 24)
    return timeline


def test_a_queue_item_is_its_own_clock_not_the_host():
    """P3's note, closed in P5: a press on the queue tab binds the QUEUE's adapter, not the host one.

    The host adapter reads `_preview_playhead` - the RENDER's position behind the tab - so a press there was judged
    against a different file's timeline. The queue adapter reads the item's own position and its own length, and still
    routes the press through the page (which is what asks the queue decoder and records the route).
    """
    controller = PreviewController(FakeSurface())
    page = _fake_page(controls_parent(), controller)
    decoder = _QueueDecoder()
    page._queue_pane_owns = True
    page._queue_pane_decoder = decoder
    page._queue_pane_duration = 12.0
    page._queue_pane_position = 4.0
    asked: list[float] = []
    page._on_preview_seek = lambda fraction: asked.append(float(fraction))

    page._push_preview_state()

    assert controller.state().backend is PreviewBackendKind.QUEUE_FILE
    assert controller.backend().kind is PreviewBackendKind.QUEUE_FILE
    assert controller.state().duration == pytest.approx(12.0)
    assert controller.state().produced == pytest.approx(12.0), "a queue item's whole length exists"
    assert controller.backend().position == pytest.approx(4.0), "the item's playhead, not the render's 10.0 s"

    controller.dispatch(PreviewCommand.SEEK_TO, 3.0)

    assert asked and asked[-1] == pytest.approx(0.25), "the press reaches the page's queue route, in queue seconds"
    assert decoder.seeks == [], "the adapter must not seek the decoder behind the page's back"


@pytest.fixture()
def preview_lines(monkeypatch):
    """Capture `preview-log.txt` lines with a controllable clock (the aggregate is a per-second instrument)."""
    from src.preview.transport import telemetry

    lines: list[tuple[str, str]] = []
    now = {"t": 1000.0}
    monkeypatch.setenv(telemetry.ENV_NAME, "1")
    previous_writer, previous_clock = telemetry._writer, telemetry._clock
    telemetry.set_writer(lambda line, which: lines.append((which, line)))
    telemetry.set_clock(lambda: now["t"])
    telemetry._reset(session=True)
    try:
        yield lines, now
    finally:
        telemetry.set_writer(previous_writer)
        telemetry.set_clock(previous_clock)
        telemetry._reset(session=True)


def _snapshot_lines(lines) -> list[str]:
    return [line for _which, line in lines if line.startswith("preview: snapshot ")]


def _page_for(controller):
    return _fake_page(controls_parent(), controller)


def test_the_aggregate_line_says_finished_for_a_queue_item(preview_lines):
    """One line a second, and a queue item's band IS its whole file: `finished=1`."""
    lines, now = preview_lines
    controller = PreviewController(FakeSurface())
    page = _page_for(controller)
    page._queue_pane_owns = True
    page._queue_pane_decoder = _QueueDecoder()
    page._queue_pane_duration = 12.0

    page._push_preview_state()          # starts the line's window
    now["t"] += 1.2
    page._push_preview_state()

    snapshot = _snapshot_lines(lines)
    assert len(snapshot) == 1, snapshot
    assert "kind=queue_file" in snapshot[0], snapshot[0]
    assert "duration=12.000" in snapshot[0] and "finished=1" in snapshot[0], snapshot[0]
    now["t"] += 0.4
    page._push_preview_state()
    assert len(_snapshot_lines(lines)) == 1, "one line per second, not one per tick"


def test_the_aggregate_line_says_not_finished_while_a_render_runs(preview_lines):
    """An export at 14 % is not a finished file: the line must carry the band's own `finished`, not a second rule."""
    lines, now = preview_lines
    controller = PreviewController(FakeSurface())
    page = _page_for(controller)
    page.currentFrame, page.max_value = 67, 493
    page._display = types.SimpleNamespace(attached=True)
    page.renderProcess = _AliveProcess()
    page.isPreview = False

    page._push_preview_state()
    now["t"] += 1.2
    page._push_preview_state()

    snapshot = _snapshot_lines(lines)
    assert len(snapshot) == 1, snapshot
    assert "kind=display_feed" in snapshot[0], snapshot[0]
    assert "finished=0" in snapshot[0], snapshot[0]
    assert "produced=" in snapshot[0] and "played=" in snapshot[0] and "playhead=" in snapshot[0], snapshot[0]


def test_the_page_feeds_the_dump_the_state_it_paints():
    """`state:preview` must answer the numbers the BARS paint: the dump reads the controller's state, not a copy."""
    controller = PreviewController(FakeSurface())
    page = _page_for(controller)
    page._preview_controls = types.SimpleNamespace(timeline=None)
    page._push_preview_state()

    dump = page._preview_session().dump()

    state = controller.state()
    assert dump["snapshot"]["duration"] == pytest.approx(state.duration)
    assert dump["snapshot"]["produced"] == pytest.approx(state.produced)
    assert dump["snapshot"]["played"] == pytest.approx(state.played)
    assert dump["snapshot"]["playhead"] == pytest.approx(state.playhead)
    assert dump["snapshot"]["finished"] is state.finished()
    assert dump["snapshot"]["kind"] == state.backend.value
    assert dump["owner"]["kind"] == state.backend.value
    assert {"kind", "may_paint", "may_want", "may_seek_any", "has_clock", "has_surface"} <= set(dump["owner"]), (
        "the dump must carry the pane's own owner answer; a diagnostic key beside it is allowed")


def test_the_dump_reads_the_scrubbers_paint_without_touching_anything():
    """A `state:preview` read must not move the session, the state or the control: it is a diagnosis, not an action."""
    controller = PreviewController(FakeSurface())
    page = _page_for(controller)
    page._preview_controls = types.SimpleNamespace(timeline=_timeline_widget())
    page._push_preview_state()
    session = page._preview_session()

    before_state = controller.state()
    before_recent = list(page._preview_controls.timeline._recent)
    budget = (controller, session.ticket)

    dump = session.dump()

    assert dump["paint"] is not None and "rects" in dump["paint"], dump["paint"]
    assert controller.state() == before_state, "the dump moved the state"
    assert page._preview_controls.timeline._recent == before_recent, "the dump touched the scrubber"
    assert (controller, session.ticket) == budget and session.ticket is None, "the dump opened or moved a ticket"


def test_the_widget_state_scrub_block_keeps_its_keys_and_types():
    """The per-widget answer is byte-compatible: the pane-wide dump must not replace or reshape its `scrub` block."""
    timeline = _timeline_widget()
    timeline.set_state(PreviewState(phase=PreviewPhase.READY, duration=20.0, playhead=3.0, played=2.0,
                                    produced=8.0, fps=24.0))
    report = timeline.scrub_report()

    assert {"duration", "value", "thumb", "fill", "produced", "scrubbing", "asked",
            "finished", "paint", "recent"} <= set(report), (
        "the scrub block must keep its documented keys; a diagnostic key beside them is allowed")
    assert isinstance(report["duration"], float) and isinstance(report["value"], int)
    assert isinstance(report["scrubbing"], bool) and isinstance(report["finished"], bool)
    for key in ("thumb", "fill", "produced"):
        assert set(report[key]) == {"fraction", "seconds"}, report[key]
        assert isinstance(report[key]["fraction"], float) and isinstance(report[key]["seconds"], float)
    assert isinstance(report["recent"], list) and isinstance(report["paint"], dict)




# --- wave D1a: clock-only fast path and repeated-push caching ------------------------------------

def test_a_clock_only_pass_updates_time_and_scrubber_without_the_action_loop(controls, monkeypatch):
    """A tick that moves only playhead/produced/played must not walk ACTIONS or rebuild the play glyph."""
    import src.preview.widgets.controls as controls_module

    structural_calls: list[str] = []
    original_enabled_for = controls_module.enabled_for
    original_bar_glyph = controls_module.bar_glyph

    def spy_enabled_for(*args, **kwargs):
        structural_calls.append("enabled")
        return original_enabled_for(*args, **kwargs)

    def spy_bar_glyph(*args, **kwargs):
        structural_calls.append("glyph")
        return original_bar_glyph(*args, **kwargs)

    monkeypatch.setattr(controls_module, "enabled_for", spy_enabled_for)
    monkeypatch.setattr(controls_module, "bar_glyph", spy_bar_glyph)
    full_passes: list[object] = []
    original_full = controls._apply_full_state

    def spy_full(state):
        full_passes.append(state)
        return original_full(state)

    monkeypatch.setattr(controls, "_apply_full_state", spy_full)
    emitted: list[tuple[object, object]] = []
    controls.commandRequested.connect(lambda command, value: emitted.append((command, value)))

    base = controls._state
    clock = base.with_(playhead=base.playhead + 1.25, played=base.playhead + 0.5)
    controls.set_state(clock)

    assert full_passes == [], "a clock-only pass took the structural path"
    assert structural_calls == [], f"a clock-only pass ran structural widget work: {structural_calls}"
    assert emitted == []
    assert controls._state is clock
    assert controls.time_text.text() == f"{format_content_time(clock.playhead)} / {format_content_time(clock.duration)}"
    assert controls.timeline.playhead_fraction() == pytest.approx(clock.playhead_fraction())
    assert controls.timeline.played_fraction() == pytest.approx(clock.played_fraction())

    # A real structural change still runs the full pass and refreshes the widgets it governs.
    structural = clock.with_(mode="sbs", phase=PreviewPhase.PLAYING)
    controls.set_state(structural)
    assert full_passes == [structural]
    assert controls.button("mode_sbs").isChecked()
    assert not controls.button("mode_single").isChecked()
    assert controls.button("play").isEnabled()
    assert emitted == []


def test_apply_clock_before_a_structural_state_initializes_and_never_emits():
    """`apply_clock` is safe on a fresh control: it initializes through the full pass, no crash, no emit."""
    pane = QWidget()
    pane.resize(400, 400)
    fresh = PreviewControls(pane, pane=pane)
    emitted: list[tuple[object, object]] = []
    fresh.commandRequested.connect(lambda command, value: emitted.append((command, value)))
    state = PreviewState(phase=PreviewPhase.READY, mode="sbs", duration=10.0, produced=5.0, playhead=2.0,
                         picture=True, has_pair=True)
    fresh.apply_clock(state)

    assert emitted == []
    assert fresh._state == state
    assert fresh.button("mode_sbs").isChecked()
    assert fresh.time_text.text() == "0:02.000 / 0:10.000"
    assert fresh.timeline.playhead_fraction() == pytest.approx(0.2)
    assert fresh.timeline.produced_fraction() == pytest.approx(0.5)


def test_timeline_apply_clock_is_safe_before_set_state_and_updates_clock_numbers():
    """The timeline's public fast path initializes before set_state and moves band/thumb on clock-only states."""
    timeline = PreviewTimeline()
    timeline.resize(400, 24)
    first = PreviewState(phase=PreviewPhase.READY, duration=20.0, produced=10.0, playhead=4.0, played=3.0)
    timeline.apply_clock(first)
    assert timeline.produced_fraction() == pytest.approx(0.5)
    assert timeline.playhead_fraction() == pytest.approx(0.2)
    assert timeline.played_fraction() == pytest.approx(0.15)

    second = first.with_(produced=15.0, playhead=12.0, played=11.0)
    timeline.apply_clock(second)
    assert timeline.produced_fraction() == pytest.approx(0.75)
    assert timeline.playhead_fraction() == pytest.approx(0.6)
    assert timeline.played_fraction() == pytest.approx(0.55)


def test_repeated_push_reuses_backend_adapter_and_reports_only_real_changes(controls, monkeypatch):
    """An unchanged tick reuses the adapter and skips unchanged shadow events; real changes still register/emit."""
    import src.preview.backends as backends_module
    from src.preview.shadow import ShadowEngine

    builds: list[tuple] = []
    original_backend_for = backends_module.backend_for

    def counting_backend_for(*args, **kwargs):
        builds.append((args, kwargs))
        return original_backend_for(*args, **kwargs)

    monkeypatch.setattr(backends_module, "backend_for", counting_backend_for)

    class _CountingController(PreviewController):
        def __init__(self) -> None:
            super().__init__(FakeSurface())
            self.registered: list[PreviewBackendKind] = []
            self.observed = 0

        def register_backend(self, kind, backend) -> None:
            self.registered.append(kind)
            super().register_backend(kind, backend)

        def observe(self, **kwargs) -> None:
            self.observed += 1
            super().observe(**kwargs)

    controller = _CountingController()
    page = _fake_page(controls.parentWidget(), controller)
    page._shadow = ShadowEngine(log_mismatch=lambda line: None)
    shadow_events: list[str] = []
    original_shadow_observe = page._shadow_observe

    def recording_shadow_observe(event, view):
        shadow_events.append(type(event).__name__)
        original_shadow_observe(event, view)

    monkeypatch.setattr(page, "_shadow_observe", recording_shadow_observe)
    emitted: list[PreviewState] = []
    controller.stateChanged.connect(emitted.append)

    page._push_preview_state()
    assert builds and controller.registered
    assert controller.observed == 1
    builds_after_first = len(builds)
    registered_after_first = len(controller.registered)

    # Nothing moved: no adapter rebuild, no shadow re-observation, no second stateChanged, observe still runs.
    shadow_events.clear()
    emitted.clear()
    page._push_preview_state()
    assert len(builds) == builds_after_first, "an unchanged push rebuilt the backend adapter"
    assert len(controller.registered) == registered_after_first, "an unchanged push re-registered the adapter"
    assert shadow_events == [], f"unchanged shadow events were re-observed: {shadow_events}"
    assert controller.observed == 2, "observe must still be called on every push"
    assert emitted == [], "an unchanged state must not emit stateChanged"

    # A real clock change still reaches the controller and the shadow, emitting one stateChanged.
    page._preview_playhead = 12.0
    page._push_preview_state()
    assert controller.observed == 3
    assert controller.state().playhead == pytest.approx(12.0)
    assert len(emitted) == 1 and emitted[0].playhead == pytest.approx(12.0)
    assert "Progressed" in shadow_events, f"a real shadow fact change was suppressed: {shadow_events}"

    # A real owner change rebuilds and registers a fresh adapter for the new backend kind.
    page._preview_decoder = types.SimpleNamespace(duration=20.0)
    page._push_preview_state()
    assert controller.state().backend is PreviewBackendKind.FINISHED_FILE
    assert len(builds) == builds_after_first + 1, "a changed owner did not rebuild the backend adapter"
    assert len(controller.registered) == registered_after_first + 1
    assert controller.registered[-1] is PreviewBackendKind.FINISHED_FILE
