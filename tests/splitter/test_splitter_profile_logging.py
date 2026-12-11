"""Opt-in stage logging for a splitter gesture - synthetic fakes, NOT a measurement.

Every number here is a fixture (600 px columns, 6 px pads, fake millisecond values), never a timing
claim about the app. The lines are what the LIVE gesture writes; `harness/scripts/splitter_profile.py`
reads them offline and never boots the app. The supervisor's driver supplies `step_total` and
`repaint` per step; this file pins only the part stages the app itself measures.

Since 2026-12-02 the gesture has one stage fewer: `column_width_write` measured the explicit strip width
statement (`_apply_column_widths`), and that statement is gone - the strips answer their layout, so a move's
own geometry IS the width. The corpus still parses a log that carries the retired stage, so old rounds stay
comparable.

Pinned here:

* flag off -> no file, no clock call, no logging call, and the gesture's own bookkeeping is unchanged;
* flag on  -> one correctly formatted line per site, with the env's round and a per-move step index;
* release/tail work attaches to the last step instead of opening a new one, and never duplicates a stage;
* a move states no strip width at all, so no width stage can be emitted.
"""

from __future__ import annotations

import pathlib
import sys
import types

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("sli_ui_toolkit")

# A test tree has no compiled resource blob; the page imports it at module scope.
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness" / "scripts"))

import splitter_profile  # noqa: E402

import src.ui.pages.proc_page as proc_page  # noqa: E402
from src.ui.layout.layout_policy import SIDE  # noqa: E402
from src.ui.pages.general_settings import GeneralSettingsPage  # noqa: E402
from src.ui.settings.settings_store import PREVIEW_SPLIT_SIDE_KEY  # noqa: E402

#: Fixture stages - deliberately the five the app writes, without the driver's total/repaint (not a measurement).
#: The part stages the app still writes. `column_width_write` is retired (2026-12-02, the strip statement is gone); its
#: name is still accepted by `splitter_profile.parse`, so a log from an older round reads the same way.
PART_STAGES = ("event_delivery", "splitter_geometry", "ribbon_reflow", "settings_write")
ALL_STAGES = PART_STAGES + ("step_total",)  # the slot clock is emitted at the end of every move
ROUND = 2
WIDTH = 600
PAD = 6


class _Widget:
    """Just the geometry calls the two pages make during a gesture (fixture, not a real widget)."""

    def __init__(self, width: int = WIDTH) -> None:
        self._width = width
        self.fixed_width = None
        self.low = None
        self.high = None
        self.fixed_size = None

    def width(self) -> int:
        return self._width

    def height(self) -> int:
        return 300

    def setFixedWidth(self, value: int) -> None:
        self.fixed_width = value

    def setMinimumSize(self, size) -> None:
        self.low = size

    def setMaximumSize(self, size) -> None:
        self.high = size

    def setFixedSize(self, size) -> None:
        self.fixed_size = size

    def size(self):
        return (self._width, 300)

    def updatesEnabled(self) -> bool:
        return True

    def setUpdatesEnabled(self, enabled: bool) -> None:
        pass

    def update(self) -> None:
        pass


class _Timer:
    def __init__(self) -> None:
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


class _Settings:
    def __init__(self) -> None:
        self.written: list[tuple[str, str]] = []

    def writeSetting(self, key: str, value: str) -> None:
        self.written.append((key, value))


class _Margins:
    def left(self) -> int:
        return 0

    def right(self) -> int:
        return 0


class _RibbonLayout:
    def contentsMargins(self) -> _Margins:
        return _Margins()


def _general(profile) -> GeneralSettingsPage:
    """A real GeneralSettingsPage method set on fake geometry, so `_reflow_ribbon` is the code under test."""
    page = object.__new__(GeneralSettingsPage)
    page._split_profile = profile
    page.infoRibbonLayout = _RibbonLayout()
    # The card IS the ribbon's width source now: no chain, no accessor to fake.
    page.infoPipelineCard = _Widget(500)
    page._ribbon_minimum_px = lambda: 50
    page._ribbon_width_known = True
    page._ribbon_reflow_key = None
    page._ribbon_columns = 1
    page._ribbon_rebuilding = False
    page.rebuilt: list[int] = []
    page._rebuild_ribbon = lambda columns: page.rebuilt.append(columns)
    return page


def _page(profile, *, general=None, drag: bool = True):
    """A real ProcPagePage method set on synthetic widgets - the gesture is driven by calling the real slots."""
    page = object.__new__(proc_page.ProcPagePage)
    page._split_profile = profile
    page._split_drag = drag
    page._split_frozen = False
    page._applying_split = False
    page._split = object()                    # a live splitter (the policy guard must pass)
    page._layout_mode = SIDE
    page.processContainer = _Widget(WIDTH)
    page.processInfoContainer = _Widget()
    page.processSettingsContainer = _Widget()
    page.bottomMenuSubContainer = _Widget()
    page.widget_13 = _Widget()
    page._policy_column = None
    page._split_flush = _Timer()
    page._pending_split = {}
    page._settings = None
    page.generalSettings_page = general if general is not None else _general(profile)
    page._transport_plate_pad_px = lambda: PAD
    page.remembered: list[tuple[str, int]] = []
    page._remember_split = lambda key, px: page.remembered.append((key, px))
    return page


def _opt_in(tmp_path, monkeypatch, *, round_id=ROUND, file_name="splitter-profile.txt"):
    """Set the three env knobs and resolve the logger the same way page build does."""
    path = tmp_path / file_name
    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ENV, "1")
    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ROUND_ENV, str(round_id))
    monkeypatch.setenv(proc_page._SPLIT_PROFILE_FILE_ENV, str(path))
    profile = proc_page._splitter_profile_for_page()
    assert profile is not None
    return profile, path


def _lines(path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _parsed(path):
    steps, errors = splitter_profile.parse(_lines(path), source=str(path))
    assert errors == []
    return steps


def _stages_at(path, step: int) -> dict[str, float]:
    return _parsed(path)[("default", ROUND, step)]


# --- flag off -----------------------------------------------------------------------------------------------


def test_flag_off_writes_no_file_makes_no_logging_call_and_leaves_the_gesture_alone(tmp_path, monkeypatch):
    for name in (proc_page._SPLIT_PROFILE_ENV, proc_page._SPLIT_PROFILE_ROUND_ENV,
                 proc_page._SPLIT_PROFILE_FILE_ENV):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "splitter-profile.txt"
    profile = proc_page._splitter_profile_for_page()
    assert profile is None

    def forbidden():
        raise AssertionError("a logging clock was read with the flag off")

    monkeypatch.setattr(proc_page.time, "perf_counter", forbidden)
    general = _general(None)
    page = _page(None, general=general)

    page._on_split_moved(WIDTH, 1)
    assert page._policy_column == WIDTH
    assert page.remembered == [(PREVIEW_SPLIT_SIDE_KEY, WIDTH)]
    page._split_drag = False
    page._on_split_moved(WIDTH, 1)
    assert page.remembered == [(PREVIEW_SPLIT_SIDE_KEY, WIDTH)] * 2

    # Nothing writes a strip width any more: the fake widgets record every `setFixedWidth`, and none arrives.
    assert page.bottomMenuSubContainer.fixed_width is None
    assert page.widget_13.fixed_width is None
    general._reflow_ribbon(WIDTH)               # the card's Resize is the ribbon's one trigger
    assert general.rebuilt, "the real reflow path still ran with the flag off"

    page._settings = _Settings()
    page._pending_split = {PREVIEW_SPLIT_SIDE_KEY: "500"}
    page._flush_split()
    assert page._settings.written == [(PREVIEW_SPLIT_SIDE_KEY, "500")]

    assert not path.exists(), "flag off must not create a profile file"


def test_only_the_exact_flag_string_opts_in_and_default_file_sits_beside_the_log(tmp_path, monkeypatch):
    monkeypatch.delenv(proc_page._SPLIT_PROFILE_FILE_ENV, raising=False)
    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ROUND_ENV, "2")
    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ENV, "true")
    assert proc_page._splitter_profile_for_page() is None
    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ENV, "1")
    profile = proc_page._splitter_profile_for_page()
    assert profile is not None
    assert profile.path == str(tmp_path / "splitter-profile.txt")
    assert profile.round == ROUND
    assert profile.step == -1

    monkeypatch.setenv(proc_page._SPLIT_PROFILE_ROUND_ENV, "not-an-int")
    assert proc_page._splitter_profile_for_page() is None   # no unparseable round line


# --- flag on ------------------------------------------------------------------------------------------------


def test_each_site_emits_one_exact_line_and_the_corpus_parses(tmp_path, monkeypatch):
    profile, path = _opt_in(tmp_path, monkeypatch)
    general = _general(profile)
    page = _page(profile, general=general)
    page._settings = _Settings()
    page._pending_split = {PREVIEW_SPLIT_SIDE_KEY: "500"}

    page._on_split_moved(WIDTH, 1)        # event_delivery + splitter_geometry
    general._reflow_ribbon(WIDTH)         # ribbon_reflow (the card's Resize, the one trigger)
    page._flush_split()                   # settings_write
    profile.close()

    raw = _lines(path)
    assert len(raw) == len(ALL_STAGES), raw
    for line in raw:
        match = splitter_profile._LINE.match(line)
        assert match is not None, line
        assert int(match.group("round")) == ROUND
        assert int(match.group("step")) == 0
        assert float(match.group("ms")) >= 0.0
        assert match.group("arm") is None
    stages = _stages_at(path, 0)
    assert set(stages) == set(ALL_STAGES)
    assert "repaint" not in stages  # derived by subtraction; the app supplies step_total

    # The offline tool accepts the exact format the app writes (the driver adds totals before build_report).
    assert _parsed(path) == {("default", ROUND, 0): stages}


def test_round_step_and_release_tail_never_double_log(tmp_path, monkeypatch):
    profile, path = _opt_in(tmp_path, monkeypatch, round_id=7)
    general = _general(profile)
    page = _page(profile, general=general)
    page._settings = _Settings()
    moves = (500, 550, WIDTH)

    for position in moves:
        page._on_split_moved(position, 1)
    assert profile.step == 2

    page._end_split_drag()                # release: closes the bracket, states no width
    page._on_split_moved(WIDTH, 1)        # a stray signal after release opens no new step
    page._pending_split = {PREVIEW_SPLIT_SIDE_KEY: "500"}
    page._flush_split()                   # tail settings write attaches to step 2
    profile.close()

    parsed = _parsed(path)
    assert set(parsed) == {("default", 7, step) for step in (0, 1, 2)}
    assert profile.step == 2, "release/tail work must not increment the step counter"
    for step in (0, 1):
        assert set(parsed[("default", 7, step)]) == {"event_delivery", "splitter_geometry", "step_total"}
    # The release's own work: the tail settings write. It states no width, so no reflow line rides on it either -
    # the ribbon reflows from the card's Resize, which is a widget event and not a gesture stage.
    assert set(parsed[("default", 7, 2)]) == {"event_delivery", "splitter_geometry", "settings_write", "step_total"}
    for line in _lines(path):
        assert "round=7" in line
        assert "step=-1" not in line


def test_a_move_states_no_strip_width_and_emits_no_width_line(tmp_path, monkeypatch):
    """A move writes no strip width at all - the removed statement's absence, measured on the gesture's own slot.

    The retired `column_width_write` stage timed `_apply_column_widths`, which pinned both strips to a number taken
    from the pane. The strips answer their layout now, so the slot must touch neither of them: the fakes record any
    `setFixedWidth` and the assertion is that none was recorded, which is what would catch the mechanism's return even
    if a future cut spelled it with a different method name.
    """
    profile, path = _opt_in(tmp_path, monkeypatch)
    page = _page(profile)
    page._on_split_moved(WIDTH, 1)
    profile.close()

    assert page.bottomMenuSubContainer.fixed_width is None, "the move pinned the strip's width again"
    assert page.widget_13.fixed_width is None, "the move pinned the plate's width again"
    assert page.generalSettings_page.rebuilt == [], "the move hand-cranked a ribbon reflow"
    assert set(_stages_at(path, 0)) == {"event_delivery", "splitter_geometry", "step_total"}
    assert all("stage=column_width_write" not in line for line in _lines(path))
