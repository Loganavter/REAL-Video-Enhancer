"""Wave W4b: the open ask is ONE fact with ONE writer, and its CLOSE reaches the engine.

The ask lives twice - the page's `_display_seek_pending` and the engine's `loan_pending`/`loan_seek` - because the
page owns the block and the engine owns the decision. On `0ed74f1a` the OPEN told the engine (`LoanAsked`) and four of
the five closes told it nothing: `start_loan`, `clear_pending` and a transport toggle cleared the page's field while
`EngineState.loan_pending` stayed True, and `ProcessTab._admit_picture` read the engine's copy back
(`if not seek_pending and shadow.state.loan_pending and shadow.state.loan_source is Source.FEED: seek_pending = True`).
A closed ask was therefore resurrected for the next picture and refused it as "not this ask's answer".

Every assertion below is a value the old tree COMPUTES (a state field, a `Verdict.code`), never an import or an
attribute: the old modules load, they just answer with the wrong copy.
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

_ROOTS = pathlib.Path(__file__).resolve().parents[2]
# BOTH the app and the backend own a `src` directory (namespace packages); the app's `ProcessTab` needs ITS
# `src.constants`, so the app root goes first - the same order `test_pause_answers_requests.py` uses.
_ORIGINAL_SYS_PATH = list(sys.path)
if str(_ROOTS) in sys.path:
    sys.path.remove(str(_ROOTS))
sys.path.insert(0, str(_ROOTS))
sys.modules.pop("src.constants", None)
for _name, _attrs in (("cpuinfo", {"get_cpu_info": lambda *args, **kwargs: {}}),
                      ("pypresence", {"Presence": object})):
    try:  # pragma: no cover - the branch depends on the interpreter
        __import__(_name)
    except ModuleNotFoundError:  # pragma: no cover
        _module = types.ModuleType(_name)
        for _key, _value in _attrs.items():
            setattr(_module, _key, _value)
        sys.modules[_name] = _module

pytest.importorskip("PySide6")

from src.preview.decision import Picture                                  # noqa: E402
from src.preview.use_cases.transport import on_preview_pause_toggled      # noqa: E402
from src.ui.tabs.ProcessTab import ProcessTab                             # noqa: E402
from tests.preview.page_presenter import install_presenter                # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH


class _Pane:
    """The pane facts these paths read: the tolerance, the shown moment and a box."""

    def __init__(self, moment: float = 0.0) -> None:
        self.moment = moment

    def source_half_frame_s(self) -> float:
        return 0.5 / 24.0

    def shown_moment(self) -> float:
        return self.moment

    def shown_time(self) -> float:
        return self.moment

    def isVisible(self) -> bool:  # noqa: N802 - Qt spelling
        return True

    def width(self) -> int:  # noqa: N802 - Qt spelling
        return 800

    def height(self) -> int:  # noqa: N802 - Qt spelling
        return 600

    def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt spelling
        return 1.0

    def zoom_is_fit(self) -> bool:
        return False


def _feed_page(*, paused: bool = True, moment: float = 0.0) -> ProcessTab:
    """An EXPORT page whose pane is painted by the display feed, with the shipped engine installed.

    A hand-built page (`object.__new__`), because the ask is written by the use cases and the bridge under test, not by
    a window: the fixture carries exactly the fields `inputs_of`/`_owner_table_source`/`_shadow_loan_asked` read.
    """
    tab = object.__new__(ProcessTab)
    tab.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=_Pane(moment)))
    tab.isPreview = False
    # A display chain that NAMES its seek generations, so the ask's generation check is live (`names_seek=True`).
    tab._display = SimpleNamespace(attached=True, seek_answer=None)
    tab._feed = None
    tab._live_tail = None
    tab._preview_decoder = None
    tab.renderProcess = SimpleNamespace(poll=lambda: None)       # alive: the block can answer
    tab.currentRenderOptions = SimpleNamespace(inputFile="/in/clip.mov", videoWidth=1440, videoHeight=1080,
                                               modelScale=2, outputPath="/out/clip.mkv", overrideUpscaleScale=0)
    tab.__dict__["_preview_paused"] = bool(paused)
    tab._pane_panning = False
    tab._clip_duration = lambda owner=None: 10.0
    tab._result_generation = 0
    tab._preview_playhead = float(moment)
    tab._update_display_wanted = lambda: None
    tab._sync_preview_transport = lambda: None
    tab._queue_pane_owns = False
    tab._queue_pane_path = ""
    tab._queue_pane_input = None
    tab._queue_pane_output = None
    tab._queue_pane_position = 0.0
    tab.__dict__["_queue"] = SimpleNamespace(inputs=lambda: (False, "", None, None, None))
    install_presenter(tab)
    return tab


def _asked(tab: ProcessTab, generation: int = 5) -> None:
    """The page ASKS exactly as the press did on `0ed74f1a`: the field, the generation, the `LoanAsked`.

    Spelled with the names BOTH trees have (`request_display_seek`'s two writes + its announcement) on purpose: the
    module must run on the pre-change src and fail on its ANSWERS, not on an import of the writer this wave adds.
    """
    tab._seek_generation = int(generation)
    tab._display_seek_pending = True
    tab._shadow_loan_asked(0.0)
    assert tab._display_seek_pending is True
    assert tab._shadow.state.loan_pending is True, "the open must reach the engine"


# -- the close reaches the engine -------------------------------------------------------------------

def test_a_cleared_ask_closes_the_engine_loan():
    """`clear_pending` (render_job's job end): the page's ask and the engine's loan go together.

    Red on `0ed74f1a`: `loan_pending` stayed True after the clear, and the next picture's `_admit_picture` read it.
    """
    tab = _feed_page()
    _asked(tab)
    tab._display_bridge.clear_pending()
    assert tab._display_seek_pending is False
    assert tab._shadow.state.loan_pending is False, (
        "the page closed its ask and the engine kept its copy: the next picture is refused by an ask nobody holds")
    assert tab._shadow.state.loan_seek is None


def test_a_new_jobs_loan_closes_the_previous_ask():
    """`start_loan` (the start hold): a new job's question must not inherit the last one's open ask."""
    tab = _feed_page()
    _asked(tab)
    tab._display_bridge.start_loan(0.0)
    assert tab._display_seek_pending is False
    assert tab._shadow.state.loan_pending is False


def test_a_transport_toggle_closes_both_copies():
    """The pause path has always cleared the page's flag; the engine's loan must follow it."""
    tab = _feed_page(paused=True)
    _asked(tab)
    on_preview_pause_toggled(tab, True)
    assert tab._display_seek_pending is False
    assert tab._shadow.state.loan_pending is False


def test_a_second_close_is_harmless_and_leaves_both_copies_closed():
    """The answer spends the ask; a later close (the job end, a second transport write) must not reopen anything."""
    tab = _feed_page()
    _asked(tab)
    tab._display_bridge.clear_pending()
    tab._display_bridge.clear_pending()
    assert tab._display_seek_pending is False
    assert tab._shadow.state.loan_pending is False


# -- the disagreement the stale copy caused ---------------------------------------------------------

def test_a_closed_ask_does_not_refuse_the_next_streaming_frame():
    """A held pane with NO open ask refuses a streaming frame as HELD, not as "not this ask's answer".

    This is the resurrection seen from outside: on `0ed74f1a` `_admit_picture` re-read the engine's stale loan, took
    the seek branch and answered `seek` for a picture no ask named. The pane's honest refusal is the hold (`held`).
    """
    tab = _feed_page(paused=True)
    _asked(tab, generation=5)
    tab._display_bridge.clear_pending()
    verdict = tab._admit_picture(Picture(source="feed", epoch=0, moment=0.5, seek_answer=None))
    assert verdict.paint is False
    assert verdict.code == "held", (
        f"a closed ask answered the next streaming frame as {verdict.code!r}; the hold is the only open refusal")


def test_an_open_ask_still_refuses_a_streaming_frame_as_seek():
    """The other side of the same gate: while the ask IS open, a streamed frame is still not its answer."""
    tab = _feed_page(paused=True)
    _asked(tab, generation=5)
    verdict = tab._admit_picture(Picture(source="feed", epoch=0, moment=0.5, seek_answer=None))
    assert verdict.paint is False and verdict.code == "seek"
    answer = tab._admit_picture(Picture(source="feed", epoch=0, moment=0.5, seek_answer=5))
    assert answer.paint is True, f"the ask's own answer must paint: {answer}"
