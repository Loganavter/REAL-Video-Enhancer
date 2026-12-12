"""One owner per preview fact: the four consolidated splits and the census that keeps them there.

The field-ownership recon (`context/recon.md`) named four fields with more than one writer or more than one fact
under a name. This file pins the SHAPE of each split with small doubles, so a future edit that puts two facts back
under one name fails here rather than in a person's afternoon. The AST census itself lives in
`tests/contracts/test_preview_ownership.py`; the two probes at the bottom import it and drive the same function.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
if "resources_rc" not in sys.modules:
    sys.modules["resources_rc"] = types.ModuleType("resources_rc")

from src.preview.file_bridge import FileBridge
from src.preview.port import PreviewHostPort
from src.preview.session import PreviewSession
from src.preview.sink import FILE
from src.preview.use_cases import job, seek


# -- the playhead's three facts -------------------------------------------------------------------


def test_the_frame_the_press_and_the_handover_write_three_different_fields():
    """SHOWN, ASKED and POSITION are three fields; each setter writes only its own one."""
    tab = types.SimpleNamespace()
    port = PreviewHostPort(tab)

    port.set_shown_moment(1.25, why="shown")
    assert tab._preview_playhead == 1.25
    assert getattr(tab, "_preview_asked_moment", None) is None
    assert getattr(tab, "_preview_open_position", None) is None
    assert port.playhead() == 1.25, "a read of the page's playhead answers SHOWN"

    seek.set_display_ask(tab, pending=None, asked_moment=2.5, why="press")
    assert tab._preview_asked_moment == 2.5
    assert tab._preview_playhead == 1.25, "ASKED is not SHOWN at the setter level"
    assert getattr(tab, "_preview_open_position", None) is None

    job.set_open_position(tab, 3.5, why="hand-over")
    assert tab._preview_open_position == 3.5
    assert tab._preview_playhead == 1.25
    assert tab._preview_asked_moment == 2.5


def test_a_file_frame_sets_shown_from_the_pane_not_the_offered_pts():
    """The follower's offered pts can no longer restamp a picture the pane refused."""
    pane = types.SimpleNamespace(
        set_frame=lambda *a, **k: None,
        set_progress=lambda **k: None,
        shown=lambda: ("seq", 1),
        shown_time=lambda: 2.0,
    )
    host = types.SimpleNamespace(
        pane=lambda: pane,
        commit_planes=lambda *a, **k: None,
        _pane_frame_stats=None,
        _source_paint_pair=None,
        _press_session=lambda: types.SimpleNamespace(observe=lambda event: None),
        _preview_duration=10.0,
        _live_tail=None,
        renderProcess=None,
        _push_preview_state=lambda: None,
        _live_duration_estimate=lambda: 10.0,
        currentFrame=0,
        max_value=0,
        _preview_playhead=0.0,
    )
    frame = types.SimpleNamespace(pts=9.0, format="rgb24", index=1)

    FileBridge(host)._on_frame(frame, FILE, epoch=None)

    assert host._preview_playhead == 2.0, "the pane's accepted moment wins over the offered 9 s"
    assert getattr(host, "_preview_asked_moment", None) is None
    assert getattr(host, "_preview_open_position", None) is None


# -- the hand-over token and the file stamp ------------------------------------------------------


def test_the_job_token_is_consumed_once_and_the_file_origin_survives_the_read():
    """A one-shot RESULT token and a stable file stamp live under different names now."""
    tab = types.SimpleNamespace(_preview_playback_token="RESULT", _preview_file_origin="INPUT")
    port = PreviewHostPort(tab)

    assert port.playback_origin() == "RESULT"
    assert tab._preview_playback_token is None
    assert port.playback_origin() is None, "the token is gone after the first read"
    assert tab._preview_file_origin == "INPUT", "the stamp stays with the decoder's file"


# -- one clock, one closer -----------------------------------------------------------------------


def test_the_page_press_clock_is_the_sessions_clock_and_has_one_closer():
    session = PreviewSession()
    session.bind(clock=lambda: 0.0, duration=10.0, reach=10.0, frame_interval=1.0 / 24.0)
    session.seek_to(5.0, clock=lambda: 1000.0)
    tab = types.SimpleNamespace(_press_session=lambda: session, _seek_pressed_at=None)

    seek.open_press(tab, why="press")
    assert tab._seek_pressed_at == session.press_opened_at()
    seek.close_press(tab, why="settled")
    assert tab._seek_pressed_at is None


def test_every_generation_close_goes_through_the_ask_writer():
    """The port's close surface delegates to `set_display_ask`; it never stores the generation itself."""
    tab = types.SimpleNamespace(_seek_generation=7, _display_seek_pending=False,
                                _shadow_loan_closed=lambda why: None)
    PreviewHostPort(tab).clear_seek_generation()
    assert tab._seek_generation is None

    seek.set_display_ask(tab, pending=None, generation=None, why="display-commit")
    assert tab._seek_generation is None


# -- the census ----------------------------------------------------------------------------------


_OWNERSHIP_PATH = Path(__file__).resolve().parents[1] / "contracts" / "test_preview_ownership.py"
_spec = importlib.util.spec_from_file_location("_preview_ownership_census", _OWNERSHIP_PATH)
ownership = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ownership
_spec.loader.exec_module(ownership)

CONSOLIDATED = frozenset({
    "_preview_playhead", "_preview_asked_moment", "_preview_open_position",
    "_preview_playback_token", "_preview_file_origin", "_seek_pressed_at",
    "_opened_at", "_seek_generation", "_preview_paused", "_source_warm_tried",
})


def test_each_consolidated_fact_has_one_writer_in_the_census():
    report = ownership.check_ownership(ownership._live_sources())
    assert report.findings == [], "the ownership table broke:\n" + "\n".join(report.findings)
    allowed, _ = ownership.parse_allow(ownership.ALLOW_PATH.read_text(encoding="utf-8"))
    for owner in ownership.FACTS:
        if owner.fact not in CONSOLIDATED:
            continue
        decision_sites = [write for write in report.writes.get(owner.fact, [])
                          if write.receiver == owner.receiver and not write.construction and not write.descriptor
                          and (owner.fact, write.site) not in allowed]
        assert decision_sites, f"{owner.fact}: the declared writer has no decision-time site"
        assert {write.module for write in decision_sites} <= set(owner.writers), (
            f"{owner.fact}: a writer outside the declaration: {[w.site for w in decision_sites]}")


def test_a_direct_generation_write_is_reported_by_the_census(tmp_path: Path):
    live = ownership._live_sources()
    original = ROOT / "src" / "preview" / "compare.py"
    copied = tmp_path / "compare.py"
    copied.write_text(original.read_text(encoding="utf-8")
                      + "\n\ndef _probe_writer(page):\n    page._seek_generation = None\n",
                      encoding="utf-8")
    injected = dict(live)
    injected["src.preview.compare"] = copied.read_text(encoding="utf-8")
    findings = ownership.check_ownership(injected).findings
    assert any("src.preview.compare" in finding and "_seek_generation" in finding
               and "second decision-time writer" in finding for finding in findings), findings


def test_a_host_set_second_writer_is_reported_by_the_widened_census(tmp_path: Path):
    live = ownership._live_sources()
    original = ROOT / "src" / "preview" / "display_bridge.py"
    copied = tmp_path / "display_bridge.py"
    copied.write_text(original.read_text(encoding="utf-8")
                      + "\n\ndef _probe_writer(bridge):\n    bridge._host_set('_preview_file_origin', 'INPUT')\n",
                      encoding="utf-8")
    injected = dict(live)
    injected["src.preview.display_bridge"] = copied.read_text(encoding="utf-8")
    findings = ownership.check_ownership(injected).findings
    assert any("src.preview.display_bridge" in finding and "_preview_file_origin" in finding
               and "second decision-time writer" in finding for finding in findings), findings
