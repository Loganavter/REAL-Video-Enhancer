"""`PreviewHost`: one transport hold, one writer, one presenter (phase 5b-6, plan-previewer-engine-2026-12-03).

Why this file exists. Phase 5b-6 moved the presenter's state out of `ProcessTab`: the hold (`_preview_paused`), the
one presenter (`_sink`), the shadow engine and the owner snapshot now live on `PreviewHost`, and the page keeps
delegators under the old names. `harness/docs/CODE_PATTERNS.md` §2 asks for a test that fails when a SECOND writer
appears, not one that fails when the first one misbehaves - so the proofs here are:

* the host is the one assignment site of the hold in the whole source tree (a grep, plus the runtime behaviour);
* `set_paused` writes it once and the bridges and the compare read it through `paused()` - including the
  `SimpleNamespace`-free path, on a real `ProcessTab` double;
* `toggle_paused` flips exactly once per call;
* the page's `_on_preview_pause_toggled` is a delegator: a page double records the host call;
* the deleted second transport cannot come back: the page's handle dataclass and the four modules that used to paint
  the hidden button do not name it.

The page is built with `object.__new__` (the house style in `test_preview_contracts`): no window, no GPU, only the
fields the host reads.
"""

from __future__ import annotations

import dataclasses
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

# The suite's `src.*` name follows `sys.path` order (conftest puts `backend/` first so backend tests import
# `backend/src`); this file imports the APP's tree, so the repository root goes first - the same preamble
# `test_preview_contracts` uses, including the dropped module so the backend's `constants` cannot be the one cached.
_ROOT = str(Path(__file__).resolve().parents[2])
_ORIGINAL_SYS_PATH = list(sys.path)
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

pytest.importorskip("PySide6")

from src.ui.tabs.ProcessTab import ProcessTab  # noqa: E402
from src.ui.pages.handles import ProcPageHandles  # noqa: E402
from src.preview.compare import CompareController  # noqa: E402
from src.preview.display_bridge import DisplayBridge  # noqa: E402
from src.preview.file_bridge import FileBridge, TailBridge  # noqa: E402
from src.preview.host import PreviewHost  # noqa: E402

sys.path[:] = _ORIGINAL_SYS_PATH

REPO = Path(_ROOT)


class _Process:
    """`subprocess.Popen` as the owner snapshot reads it: one `poll()`, one answer."""

    def poll(self):
        return None


class _Pane:
    """The pane's read-only facts the snapshot and the shadow view ask for; nothing is painted."""

    def shown_time(self):
        return None

    def shown(self):
        return None

    def has_frame(self):
        return False


def _page(*, paused: bool = True) -> ProcessTab:
    """A shipped page's FIELDS on an `object.__new__` double - every read the host makes is answered."""
    page = object.__new__(ProcessTab)
    page.page_handles = SimpleNamespace(proc=SimpleNamespace(previewLabel=_Pane()))
    page.isPreview = False
    page._preview_paused = bool(paused)
    page.renderProcess = _Process()
    page._display = None
    page._feed = None
    page._live_tail = None
    page._preview_decoder = None
    page._queue_pane_decoder = None
    page._queue_pane_decoder_path = None
    page._queue_pane_owns = False
    page._queue_pane_path = None
    page._queue_pane_input = None
    page._display_seek_pending = False
    page._result_generation = 0
    page._preview_playhead = 0.0
    page.currentRenderOptions = None
    # The transport's own effects are the page's, and the page's wiring is not this file's subject: the hold and the
    # readers are. `set_paused` still runs the shipped effects; only their widget edges are stubbed here.
    page._update_display_wanted = lambda: None
    page._sync_preview_transport = lambda: None
    page._push_preview_state = lambda: None
    page._source_fill = lambda *args, **kwargs: None
    return page


# --- 1. one writer, and a test that fails when a second appears -------------------------------------

def test_the_transport_hold_has_exactly_one_assignment_in_the_source():
    """`rg "_preview_paused\\s*=" src` answers one line, inside `PreviewHost` - the second writer is the defect.

    The hold used to be written by the page's `__init__`, by `transport.on_preview_pause_toggled`, by `hold_render`,
    by two job hand-overs and by `render_job`'s start: six sites, one flag, and every one of them a place a stale
    value could survive. The writer is now singular by construction, and this cheap grep is the guard (CODE_PATTERNS §2:
    "grep-based or AST tests that fail on the second owner existing at all").
    """
    pattern = re.compile(r"_preview_paused\s*=")
    hits = []
    for path in (REPO / "src").rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if pattern.search(line):
                # `as_posix`, because the ONE writer is named in a repo-relative POSIX path below: `str(Path)` spells
                # the same file with backslashes on Windows.
                hits.append(f"{path.relative_to(REPO).as_posix()}:{number}")

    assert len(hits) == 1, f"the transport hold must be written in ONE place, got {hits}"
    assert hits[0].startswith("src/preview/host.py:"), f"the ONE writer must be PreviewHost, got {hits[0]}"


def test_set_paused_writes_once_and_marks_the_seconds():
    """`set_paused` lands on the hold once per call; the reachable state is exactly the requested one."""
    page = _page(paused=False)
    host = page._ensure_host()
    written = []
    state_only = host.set_held

    def recording(paused: bool) -> None:
        written.append(bool(paused))
        state_only(paused)

    host.set_held = recording

    host.set_paused(True)
    assert written == [True], f"one pause, one write (got {written})"
    assert host._preview_paused is True and host.paused() is True
    assert page._preview_paused is True, "the page's old name answers the host's one fact"

    host.set_paused(False)
    assert written == [True, False], f"one release, one write (got {written})"
    assert host.paused() is False and page.paused() is False


def test_toggle_paused_flips_exactly_once_per_call():
    page = _page(paused=True)
    host = page._ensure_host()
    written = []
    state_only = host.set_held

    def recording(paused: bool) -> None:
        written.append(bool(paused))
        state_only(paused)

    host.set_held = recording

    host.toggle_paused()
    assert written == [False], f"one toggle, one write (got {written})"
    assert host.paused() is False

    host.toggle_paused()
    assert written == [False, True], f"one toggle, one write (got {written})"
    assert host.paused() is True


# --- 2. every reader sees the host's answer ---------------------------------------------------------

def test_the_bridges_and_the_compare_read_the_hosts_hold():
    """`paused()` is the one read the four collaborators get - they never read the page's field themselves."""
    page = _page(paused=False)
    host = page._ensure_host()
    readers = (DisplayBridge(page), FileBridge(page), TailBridge(page), CompareController(page))

    assert [reader.paused() for reader in readers] == [False] * len(readers)

    host.set_paused(True)
    assert page.paused() is True
    assert [reader.paused() for reader in readers] == [True] * len(readers), (
        "a held pane must read as held by every bridge and by the compare")

    host.set_paused(False)
    assert [reader.paused() for reader in readers] == [False] * len(readers)


def test_the_host_owns_the_one_presenter_and_the_page_reaches_it_by_name():
    """`_sink` is one object: `PreviewHost.sink()` builds it once, and the page's old name is the same instance."""
    page = _page()
    host = page._ensure_host()

    assert host.present_sink() is None, "a page that has painted nothing has no presenter to name"

    sink = page._preview_sink()
    assert sink is host.sink() is page._sink, "one presenter, two names, no second construction"

    assert host.owner().kind is not None, "the owner snapshot is read through the host"


# --- 3. the page delegates, and the second transport is gone ----------------------------------------

def test_the_page_pause_handler_delegates_to_the_host():
    """`_on_preview_pause_toggled` is a delegator: the page double records the ONE host call it makes."""
    class _HostRecorder:
        def __init__(self) -> None:
            self.calls = []

        def paused(self) -> bool:
            return False

        def set_paused(self, paused: bool) -> None:
            self.calls.append(bool(paused))

    page = _page(paused=False)
    recorder = _HostRecorder()
    page.__dict__["_host"] = recorder

    ProcessTab._on_preview_pause_toggled(page, True)
    ProcessTab._on_preview_pause_toggled(page, False)

    assert recorder.calls == [True, False], f"the page must not implement the transport itself (got {recorder.calls})"


def test_the_hidden_pause_button_is_gone_from_the_page_tree_and_its_glue():
    """The bar's PLAY_PAUSE is the ONE transport: the page builds no button, so `state:previewPauseButton` finds none."""
    names = {field.name for field in dataclasses.fields(ProcPageHandles)}
    assert "previewPauseButton" not in names, "the page's handle table must not carry the deleted transport"

    for relative in ("src/ui/pages/proc_page.py", "src/ui/pages/handles.py", "src/ui/tabs/ProcessTab.py",
                     "src/preview/use_cases/transport.py"):
        text = (REPO / relative).read_text(encoding="utf-8")
        assert "previewPauseButton" not in text, f"{relative} still names the deleted button"
