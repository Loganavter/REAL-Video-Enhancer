"""The preview's numbers are derived in ONE place (`src/ui/preview/facts.py`), and this pins each derivation.

The owner's 2026-11-26 screenshot is the case: an export at frame 67 of 493 with a fully blue strip and "finished"
above it, because the pane reported the whole clip as produced for a `DISPLAY_FEED` while the render stood at 14 %.
The class behind it is "the same number, two definitions"; the fix is not a branch on `rendering` somewhere else but
ONE function per number, called by the page.

What is pinned here, with no window and no render:

* the clip length: the queue item's own length when it is known, else the opened file's, else frames / fps;
* the produced band: a finished file is fully produced, a live render is its progress - and 67/493 of a 20 s clip is
  NOT the whole clip, whether the pane follows the display feed (export) or a live tail;
* the reach: a finished file, a feed and a preview with a usable block reach the whole clip; a tail reaches the
  produced edge; an unknown length reaches nothing;
* the frame readout: `f <done> / <total>` with `done` clamped into the probe's packet set, and a dash without one;
* the module itself: `facts` imports on an interpreter where PySide6 CANNOT be imported (a subprocess with a
  meta-path finder that refuses it), which is the honest form of "no Qt import" - asserted by really importing it
  there, not by grepping the source.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = str(Path(__file__).resolve().parents[2])
# BOTH the app and the backend live in a `src` directory (namespace packages). The suite's conftest puts the backend
# first, which would make `src.ui` the backend's - `facts` lives in the APP's tree. The house pattern, kept identical
# to `test_preview_state_tick.py` so module order cannot change the answer.
_ORIGINAL_SYS_PATH = list(sys.path)
if _ROOT in sys.path:
    sys.path.remove(_ROOT)
sys.path.insert(0, _ROOT)

from src.ui.preview.facts import (  # noqa: E402
    clip_duration,
    frame_ratio,
    produced_seconds,
    reach_seconds,
)
from src.ui.preview.state import PreviewBackendKind, PreviewState  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

_PROBE = SimpleNamespace(videoFrameCount=493, videoFps=24.0)
_CLIP = 493 / 24.0                      # 20.5416... s, the owner's clip


# -- duration ------------------------------------------------------------------------------------


def test_the_opened_files_length_wins_over_the_probe():
    """A decoder that knows the real length answers it: the probe's frames/fps is only the fallback."""
    assert clip_duration(_PROBE, SimpleNamespace(duration=20.0)) == pytest.approx(20.0)


def test_the_length_falls_back_to_the_probes_frames_over_fps():
    assert clip_duration(_PROBE) == pytest.approx(_CLIP)
    assert clip_duration(_PROBE, SimpleNamespace(duration=0.0)) == pytest.approx(_CLIP)


def test_a_queue_item_is_measured_by_its_own_length():
    """The queue pane's length, when known, is the axis its bar and thumb are a share of."""
    assert clip_duration(_PROBE, SimpleNamespace(duration=20.0), queue_duration=12.5) == pytest.approx(12.5)


def test_a_length_nobody_knows_is_zero():
    assert clip_duration(None) == 0.0
    assert clip_duration(SimpleNamespace(videoFrameCount=0, videoFps=24.0)) == 0.0
    assert clip_duration(SimpleNamespace(videoFrameCount=493, videoFps=0.0)) == 0.0


# -- produced ------------------------------------------------------------------------------------


def test_a_finished_file_is_fully_produced():
    assert produced_seconds(PreviewBackendKind.FINISHED_FILE, fraction=0.0, duration=20.0,
                            rendering=False) == pytest.approx(20.0)


def test_a_live_export_band_is_its_progress_not_the_whole_clip():
    """The regression pin: frame 67 of 493 is 14 % blue, not a full bar with "finished" above it."""
    duration = 20.0
    band = produced_seconds(PreviewBackendKind.DISPLAY_FEED, fraction=67 / 493, duration=duration,
                            rendering=True)
    assert band == pytest.approx(duration * 67 / 493)
    assert band == pytest.approx(2.718, abs=1e-3)
    assert band < duration - 1.0, "a live export's band must never read as the whole clip"
    state = PreviewState(backend=PreviewBackendKind.DISPLAY_FEED, duration=duration, produced=band)
    assert state.finished() is False


def test_the_same_export_after_the_render_is_fully_produced():
    """The render is over: the feed shows the finished file and nothing is left to produce."""
    assert produced_seconds(PreviewBackendKind.DISPLAY_FEED, fraction=67 / 493, duration=20.0,
                            rendering=False) == pytest.approx(20.0)


def test_a_queue_item_that_is_the_live_job_shows_the_render_band_not_the_whole_file():
    """The owner's 37 % screenshot: on the Render Queue tab the queue owns the pane, so `kind` is QUEUE_FILE.

    A queue item is a finished file and its band is the whole clip - but while THAT item is the live render, the
    pane is showing the render's output and a whole-clip band paints the blue line to the end at 37 % ("голубая
    линия абсолютно до конца доходит, а пишется что у нас лишь 37 % готово", 2026-12-02). Measured live: the queue
    tab was active for a 493-frame export, the band read 100 % from frame 182.
    """
    duration = 20.646
    band = produced_seconds(PreviewBackendKind.QUEUE_FILE, fraction=182 / 493, duration=duration,
                            rendering=True, queue_rendering=True)
    assert band == pytest.approx(duration * 182 / 493)
    assert band < duration - 1.0, "the live job's band must never read as the whole clip"


def test_a_queue_item_nobody_is_rendering_is_fully_produced():
    """The same rule that was right before the fix: a finished file the queue shows is fully readable."""
    assert produced_seconds(PreviewBackendKind.QUEUE_FILE, fraction=0.0, duration=20.0,
                            rendering=True, queue_rendering=False) == pytest.approx(20.0)
    assert produced_seconds(PreviewBackendKind.QUEUE_FILE, fraction=0.0, duration=20.0,
                            rendering=False, queue_rendering=True) == pytest.approx(20.0)


def test_the_page_names_the_live_job_by_path_not_by_row():
    """`_queue_item_is_the_job` compares the shown item's path with the render's input (requeue must not fool it)."""
    import sys
    import types
    from types import SimpleNamespace

    # `ProcessTab` imports `DiscordRPC` -> `pypresence`, optional on this interpreter (the house pattern).
    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence

    from src.ui.ProcessTab import ProcessTab

    tab = SimpleNamespace(
        _queue_pane_path="/out/clip.mkv",          # the pane shows the job's OUTPUT once it exists
        _queue_pane_input="/in/clip.mkv",
        currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
    )
    assert ProcessTab._queue_item_is_the_job(tab) is True
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/other.mkv")
    assert ProcessTab._queue_item_is_the_job(tab) is False
    tab._queue_pane_path = ""
    tab._queue_pane_input = ""
    assert ProcessTab._queue_item_is_the_job(tab) is False


def test_a_finished_render_hands_the_pane_to_its_file_not_the_dead_feed():
    """`may_paint` is a permission, not a producer: after the job the feed's process is gone.

    The owner still says the feed may paint (the block is attached, the job was an export), and the sink handed the
    pane to it - so the finished file's decoder was refused for ever, the pane kept the last feed frame and its result
    generation never moved; the LMB flash's answer then looked like "another generation" and was thrown away
    (2026-12-02). A live process is what makes the feed an owner.
    """
    import sys
    import types
    from types import SimpleNamespace

    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence

    from src.ui.ProcessTab import ProcessTab

    def _page(process):
        return SimpleNamespace(
            _queue_pane_owns=False, _queue_pane_decoder=None, _live_tail=None,
            _preview_decoder=object(), _display=SimpleNamespace(attached=True), isPreview=False,
            _preview_paused=True, _display_seek_pending=False, renderProcess=process,
            page_handles=SimpleNamespace(proc=SimpleNamespace(previewLabel=None)),
        )

    assert ProcessTab._active_picture_source(_page(SimpleNamespace(poll=lambda: 0))) == "file", (
        "the dead feed kept the pane from the finished file")
    assert ProcessTab._active_picture_source(_page(SimpleNamespace(poll=lambda: None))) == "feed"


def test_a_finished_export_is_re_shown_on_the_queue_pane(tmp_path):
    """After a finished export on the queue tab the pane must show the PRODUCED OUTPUT, not the pre-render picture.

    The stale picture kept the pane's result generation behind the tab's (probe: pane_gen=1, snap_gen=3), so every
    LMB flash was refused as "another generation" and the held source never cleared (owner, 2026-12-03).
    """
    import sys
    import types
    from types import SimpleNamespace

    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence

    from src.ui.ProcessTab import ProcessTab

    output = tmp_path / "out.mkv"
    output.write_bytes(b"x")
    calls: list[str] = []
    moments: list = []

    def _tab(*, owns=True, preview=False, output_path=str(output), playhead=0.0):
        return SimpleNamespace(
            _queue_pane_owns=owns,
            currentRenderOptions=SimpleNamespace(isPreview=preview, inputFile="/in/clip.mkv",
                                                 outputPath=output_path),
            _preview_playhead=playhead,
            _show_queue_item=lambda path, position=None: (calls.append(path), moments.append(position)),
        )

    ProcessTab._show_finished_job_on_queue_pane(_tab(playhead=10.306))
    assert calls == ["/in/clip.mkv"], f"the finished output was not re-shown: {calls}"
    # THE MOMENT TRAVELS WITH THE HAND-OVER: the produced file is a new path with no playhead of its own, and opening
    # it at 0 s is exactly the "it seeks itself back to the start at the end of a render" the owner reported.
    assert moments == [pytest.approx(10.306)], f"the hand-over must pass the moment on the pane: {moments}"

    calls.clear()
    ProcessTab._show_finished_job_on_queue_pane(_tab(owns=False))
    ProcessTab._show_finished_job_on_queue_pane(_tab(preview=True))
    ProcessTab._show_finished_job_on_queue_pane(_tab(output_path="/missing/out.mkv"))
    assert calls == [], f"a case that must not touch the pane did: {calls}"

    # THE OUTPUT ARRIVES AFTER THE FIRST CALL. `finish` re-shows once the hand-over has run, and that is the call
    # that actually finds the file - the owner's log ended with a FINISHED item being refused as "has no produced
    # output yet" because the early call (before the muxer renamed the file) was the only one (2026-12-04).
    late = tmp_path / "late.mkv"
    assert [c for c in calls] == []
    ProcessTab._show_finished_job_on_queue_pane(_tab(output_path=str(late)))
    assert calls == [], "an output that is still not there must not be shown"
    late.write_bytes(b"x")
    ProcessTab._show_finished_job_on_queue_pane(_tab(output_path=str(late), playhead=0.668))
    assert calls == ["/in/clip.mkv"], f"the second call is the one that finds the file: {calls}"
    assert moments == [pytest.approx(10.306), pytest.approx(0.668)], (
        f"and each show carries ITS moment (the first phase 10.306, the late one 0.668): {moments}")


def test_the_compare_reads_the_sink_not_a_second_owner_answer():
    """Phase 2: the compare's "is this a result" answer is the SINK's current source, not a second derivation.

    A render or a finished file on the pane is a result (the job's input is the comparison); a queue picture is one
    only when it is the produced OUTPUT; and nothing painted yet is still the live render's result to come, so the
    source decoder may warm for it.
    """
    import sys
    import types
    from types import SimpleNamespace

    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence

    from src.ui.ProcessTab import ProcessTab

    class _Sink:
        def __init__(self, source):
            self._source = source

        def current_source(self):
            return self._source

    def _tab(source, *, shown=None, produced=None, rendering=True):
        return SimpleNamespace(
            _sink=_Sink(source),
            _queue_pane_path=shown,
            _queue_pane_output=produced,
            renderProcess=SimpleNamespace(poll=lambda: None if rendering else 0),
            currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
        )

    assert ProcessTab._queue_pane_shows_result(_tab("feed")) is True
    assert ProcessTab._queue_pane_shows_result(_tab("tail")) is True
    assert ProcessTab._queue_pane_shows_result(_tab("file")) is True
    assert ProcessTab._queue_pane_shows_result(_tab("poster")) is True
    assert ProcessTab._queue_pane_shows_result(_tab("queue", shown="/out/o.mkv", produced="/out/o.mkv")) is True
    assert ProcessTab._queue_pane_shows_result(_tab("queue", shown="/in/i.mkv", produced=None)) is False
    # Nothing painted yet, render live: the result is still to come.
    assert ProcessTab._queue_pane_shows_result(_tab(None)) is True
    assert ProcessTab._queue_pane_shows_result(_tab(None, rendering=False)) is False


def test_the_compare_accepts_the_live_job_on_the_queue_tab():
    """The owner's "нет сравнения": the live job on the queue tab has a result to compare (the render itself).

    The guard used to answer "input, not the produced output" and refuse every mode - including a direct switch to
    sbs/split - while the feed was painting the renderer's own picture. The source of that compare is the job's
    input, which `_compare_source_path` answers even for an adopted empty field.
    """
    import sys
    import types
    from types import SimpleNamespace

    try:  # pragma: no cover - the branch depends on the interpreter
        import pypresence  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        _presence = types.ModuleType("pypresence")
        _presence.Presence = object
        sys.modules["pypresence"] = _presence

    from src.ui.ProcessTab import ProcessTab

    live = SimpleNamespace(
        _queue_pane_path="/in/clip.mkv",
        _queue_pane_output=None,
        currentRenderOptions=SimpleNamespace(inputFile="/in/clip.mkv"),
        renderProcess=SimpleNamespace(poll=lambda: None),
        _queue_item_is_the_job=lambda: True,
        _queue_owns_pane=lambda: True,
        _queue_pane_input="/in/clip.mkv",
    )
    assert ProcessTab._queue_pane_shows_result(live) is True
    assert ProcessTab._compare_source_path(live) == "/in/clip.mkv"

    # An empty field adopted by the same live job: the source is still the render's input.
    empty = SimpleNamespace(**{**live.__dict__, "_queue_pane_path": None, "_queue_pane_input": ""})
    assert ProcessTab._queue_pane_shows_result(empty) is True
    assert ProcessTab._compare_source_path(empty) == "/in/clip.mkv"

    # Another item while a render runs, and any item with no render: no compare.
    other = SimpleNamespace(**{**live.__dict__, "_queue_pane_path": "/out/other.mkv",
                               "_queue_item_is_the_job": lambda: False})
    assert ProcessTab._queue_pane_shows_result(other) is False
    finished = SimpleNamespace(**{**live.__dict__, "_queue_pane_path": "/out/clip.mkv",
                                  "_queue_pane_output": "/out/clip.mkv",
                                  "renderProcess": SimpleNamespace(poll=lambda: 0)})
    assert ProcessTab._queue_pane_shows_result(finished) is True, "a produced output keeps its compare"


def test_a_preview_tails_band_is_its_progress():
    assert produced_seconds(PreviewBackendKind.LIVE_TAIL, fraction=0.25, duration=20.0,
                            rendering=True) == pytest.approx(5.0)


def test_the_band_is_clamped_into_the_clip():
    assert produced_seconds(PreviewBackendKind.LIVE_TAIL, fraction=1.5, duration=20.0,
                            rendering=True) == pytest.approx(20.0)
    assert produced_seconds(PreviewBackendKind.LIVE_TAIL, fraction=-0.25, duration=20.0,
                            rendering=True) == pytest.approx(0.0)
    assert produced_seconds(PreviewBackendKind.LIVE_TAIL, fraction=0.5, duration=0.0,
                            rendering=True) == pytest.approx(0.0)


# -- reach ---------------------------------------------------------------------------------------


def test_a_finished_file_reaches_the_whole_clip():
    assert reach_seconds(PreviewBackendKind.FINISHED_FILE, duration=20.0, produced=2.7,
                         any_frame=False) == pytest.approx(20.0)


def test_a_feed_reaches_the_whole_clip():
    assert reach_seconds(PreviewBackendKind.DISPLAY_FEED, duration=20.0, produced=2.7,
                         any_frame=False) == pytest.approx(20.0)


def test_a_tail_reaches_the_produced_edge():
    """A growing file's tail only has what the renderer has written - the band is its reach, not the clip."""
    assert reach_seconds(PreviewBackendKind.LIVE_TAIL, duration=20.0, produced=2.7,
                         any_frame=False) == pytest.approx(2.7)
    assert reach_seconds(PreviewBackendKind.NONE, duration=20.0, produced=0.0,
                         any_frame=False) == pytest.approx(0.0)


def test_a_preview_with_a_usable_block_reaches_the_whole_clip():
    """`any_frame`: the host renders ANY timestamp on demand, so a press past the band is answerable."""
    assert reach_seconds(PreviewBackendKind.LIVE_TAIL, duration=20.0, produced=2.7,
                         any_frame=True) == pytest.approx(20.0)


def test_no_length_means_nothing_to_reach():
    assert reach_seconds(PreviewBackendKind.FINISHED_FILE, duration=0.0, produced=0.0,
                         any_frame=True) == pytest.approx(0.0)


def test_the_band_and_the_reach_are_two_quantities():
    """The two numbers cannot be collapsed: at 67/493 of a live export the band is 2.7 s, the reach is the clip."""
    band = produced_seconds(PreviewBackendKind.DISPLAY_FEED, fraction=67 / 493, duration=20.0,
                            rendering=True)
    reach = reach_seconds(PreviewBackendKind.DISPLAY_FEED, duration=20.0, produced=band, any_frame=True)
    assert band == pytest.approx(2.718, abs=1e-3)
    assert reach == pytest.approx(20.0)


# -- frame readout -------------------------------------------------------------------------------


def test_the_frame_readout_is_the_source_packet_set():
    assert frame_ratio(493, 250) == "f 250 / 493"


def test_the_frame_readout_clamps_into_the_probe():
    """A counter sampled one packet past the probe's total must not read as a second truth."""
    assert frame_ratio(493, 1000) == "f 493 / 493"
    assert frame_ratio(493, -5) == "f 0 / 493"


def test_an_unknown_frame_total_is_a_dash():
    assert frame_ratio(0, 10) == "f \u2014"


def test_the_readout_matches_the_states_own_decision():
    """The state still prints its own line (P0 may not touch `state.py`); the two must not drift."""
    for total, done in ((493, 250), (493, 1000), (493, -5), (0, 10), (0, 0), (495, 495)):
        state = PreviewState(source_frames=total, frames_done=done)
        assert state.frame_ratio() == frame_ratio(total, done), (total, done)


# -- the module itself ---------------------------------------------------------------------------

_NO_QT_SCRIPT = """
import sys

class _NoPySide6:
    \"\"\"Refuse the module at find time: an already-imported PySide6 would prove nothing.\"\"\"

    def find_spec(self, name, path=None, target=None):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ImportError("PySide6 is blocked for this proof")
        return None

sys.meta_path.insert(0, _NoPySide6())
import src.ui.preview.facts as facts
print(facts.__file__)
print(facts.produced_seconds.__name__, facts.reach_seconds.__name__)
"""


def test_the_facts_module_imports_without_qt():
    """Prove it by importing it where PySide6 CANNOT be imported - not by grepping for `import PySide6`."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [_ROOT, os.path.join(_ROOT, "src"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([sys.executable, "-c", _NO_QT_SCRIPT], cwd=_ROOT, env=env,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0].endswith(os.path.join("src", "ui", "preview", "facts.py"))
    assert completed.stdout.splitlines()[1] == "produced_seconds reach_seconds"
