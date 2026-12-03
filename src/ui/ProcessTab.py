import subprocess
import os
import time
from threading import Thread
import re
from time import sleep
from multiprocessing import shared_memory

from PySide6 import QtGui
from PySide6.QtGui import QImage, QPixmap, QPainter, QPainterPath, QColor
from PySide6.QtCore import QObject, QPoint, QSize, Qt, QThread, QUrl, Slot

from .RenderQueue import RenderQueue
from . import output_path as output_path_io
from ..render_jobs import short_duration
from .render_failure import describe_exit, describe_failure
from .render_log import (
    BuildHistory,
    LiveStatus,
    LogLine,
    RenderLogFilter,
    annotate_build_line,
    engine_build_history_path,
)
from .video import telemetry
from . import shared_flag
from . import i18n

from .AnimationHandler import AnimationHandler
from .QTcustom import (
    RegularQTPopup,
    UpdateGUIThread,
)
from .video.channel import (
    DEFAULT_DISPLAY_BOX,
    DISPLAY_BOX_SHARED_MEMORY_ID,
    DISPLAY_STATE_SHARED_MEMORY_ID,
    PHASE_BUILDING_ENGINE,
    PHASE_FAILED,
    PHASE_FINALISING,
    PHASE_NAMES,
    PHASE_PAUSED,
    PHASE_PREPARING,
    PHASE_RENDERING,
    SEEK_STATE_SHARED_MEMORY_ID,
    SOURCE_STATE_SHARED_MEMORY_ID,
    STATUS_STATE_SHARED_MEMORY_ID,
    DisplayReader,
    format_eta,
)
from .video.feed import PreviewFeed
from .preview.inputs import inputs_of
from .preview.owner import owner_of
from .preview.session import SEEK_WATCH_TIMEOUT_S as SESSION_SEEK_WATCH_TIMEOUT_S
from .preview.source_register import ResultPicture, SourceRegister
from .preview.frame import FrameRef
# Phase 3b: the engine runs in SHADOW beside the page's decisions. Its events and effects are the same pure ones the
# engine's tests read; `shadow` compares them with what the page actually did and writes only to the log.
from .preview.engine import (Cleared, FrameArrived, JobFinished, JobStarted, LoanAsked, PauseToggled, Press,
                             SerialMinted, Source, SourceOpened, TabChanged)
from .preview.shadow import MismatchView, ShadowEngine, source_of
from .preview.sink import FILE, FEED, QUEUE as QUEUE_SOURCE, TAIL, PreviewSink
from .preview.use_cases import job, present, seek, supply, transport
from .preview.state import PreviewBackendKind
from ..constants import (
    BACKEND_PATH,
    PYTHON_EXECUTABLE_PATH,
    MODELS_PATH,
    CUSTOM_MODELS_PATH,
    PAUSED_STATE_SHARED_MEMORY_ID,
    INPUT_TEXT_FILE,
    FFMPEG_PATH,
    CWD,
    PLATFORM,
)
from ..Util import (
    log,
)
from ..DownloadModels import DownloadModel
from .SettingsTab import Settings
from .render_command import build_command as build_render_command
from ..DiscordRPC import DiscordRPC
from ..ModelHandler import getModels
from .RenderQueue import RenderOptions
from .pages.handles import WindowHandles
from .dialogs.queue_properties import QueuePropertiesDialog


#: The read side of the backend's one crop record (`backend/src/RenderVideo.py: format_borders_line`).
#: The pattern lives inside the parser so the shipped function is exactly what the harness executes: no
#: module-level regex to re-create in a test, and no second copy of the format to drift.
def parse_borders_line(line: object) -> tuple[int, int, int, int] | None:
    """``(w, h, x, y)`` from a render's ``BORDERS w=.. h=.. x=.. y=..`` line, or ``None``.

    ``None`` for anything that is not exactly that record (a truncated line, an extra field, a non-numeric
    value, an empty or missing line): the caller then keeps the preview's uncropped decode - today's
    behaviour - instead of applying half a box. ``BACKEND: `` is tolerated because the backend's ``log()``
    prefixes its records; the bare print this record uses does not. ``fullmatch`` is the point: a line that
    carries anything else is not this record, and guessing around noise crops the wrong rectangle.
    """
    match = re.fullmatch(r"(?:BACKEND:\s+)?BORDERS w=(\d+) h=(\d+) x=(\d+) y=(\d+)", str(line).strip())
    if match is None:
        return None
    return tuple(int(group) for group in match.groups())


#: How far AHEAD of the result's playhead the compare's source half is decoded, in frames. The point is HEADROOM, not
#: throughput: a source frame costs 12.5 ms to decode (measured on the 1440p HEVC source: 48 frames in 0.60 s, an 80 fps
#: ceiling against a 24 fps stream), so three frames ahead cost 37 ms once and 12.5 ms per 41.7 ms after that - ~30 % of
#: one core, and in exchange the frame the pane is about to show is already decoded when the result arrives, so both
#: halves change in ONE repaint (owner, 2026-11-26: "нам в теории наоборот с запасом надо сделать сразу").
#: How far ahead of the playhead the source half is kept, in frames.
#:
#: TWELVE, not one (measured 2026-11-27). A one-frame lead is not a buffer: the fill walks to `playhead + 1 frame`,
#: stands down because both ends are held, the playhead then advances past it and every paint is a CATCH-UP - the source
#: was delivered AFTER the result it belongs to in 300 of 300 painted moments of one window, and the walks grew to 58
#: frames (`step target=13.013 walked=58`). Twelve frames (half a second at 24 fps) absorb the tail's burst shape (the
#: largest paint-to-paint jump measured in that window was 0.333 s) and give the decoder a walk it finishes in ~150 ms
#: while the playhead advances 1.6 frames.
#:
#: A bigger lead is not free and was measured: three frames with the OLD ask rules walked past the pane's next moment
#: (`compare gap wanted=14.056`), because those rules asked at the LEAD EDGE instead of at the playhead. The buffer
#: only works with the current rule (the playhead is always part of an ask), which is why this is a pair of facts.
COMPARE_LEAD_FRAMES = 12

#: How long one source ask counts as "in flight". A span of `COMPARE_LEAD_FRAMES` costs ~40 ms of decode, so this is a
#: retry deadline, not a throttle: an ask nothing answers is re-sent on the next tick after it, which keeps a paused
#: pane's first frame arriving as quickly as the retry itself. It must stay BELOW the picture interval of a live tail
#: (~60 ms at 16 fps): at 250 ms a pending blocked two to three fills per frame, the pool fell 1-3 frames behind the
#: result and every pair timed out (measured 2026-11-26, split during inference).
COMPARE_FILL_WINDOW_S = 0.08

#: How many decoded source frames are kept. One second at 24 fps: a live tail's pictures are SPARSE (its lateness rule
#: skips frames, so consecutive ones can be six frames apart) and the pool is pruned to this window, so a six-frame jump
#: against a 0.25 s window emptied it on every skip and no pair ever closed (measured 2026-11-26). The frames are decoded
#: at the pane's box (1.5 MB), so a second of them is 36 MB - the cap is a memory budget, not a scheduling knob.
#: Raised to two seconds' worth WITH the twelve-frame lead: a pool smaller than the lead would evict the lead's own
#: head on every walk (the eviction rule protects the anchor, so the lead frames are the first to go).
COMPARE_POOL_FRAMES = 48


class _FrameRelay(QObject):
    """Deliver one decoder frame on the GUI thread.

    `ProcessTab` is a plain object, not a `QObject`, so a signal connected straight to one of its methods runs IN THE
    EMITTING THREAD. With the compare's decoder on its own `QThread` that meant `set_original` -> `update()` from a
    worker thread: Qt's "Cannot make QOpenGLContext current in a different thread" and a dead window (measured
    2026-11-26, the first run after the decoder was moved off the GUI thread). The relay LIVES in the GUI thread, so
    the connection to it is queued and the callback runs where widgets may be touched.
    """

    def __init__(self, callback) -> None:
        super().__init__()
        self._callback = callback

    @Slot(str)
    def report(self, text: str) -> None:
        """One decoder trace line, delivered on the GUI thread (the decoder emits it from its own thread)."""
        try:
            from .video import telemetry

            telemetry.event("decode", what=str(text))
        except Exception:
            pass

    @Slot(object)
    def deliver(self, frame) -> None:
        # The decoder's frame crossing into the GUI thread, BEFORE any crop or offer: the last place that can tell
        # "the decoder skipped this moment" from "the offer path dropped it". Both look identical in the register
        # (2026-11-27: `compare gap wanted=15.641` with no offer of 15.641 at all).
        try:
            from .video import telemetry

            if telemetry.level() >= 2:
                telemetry.event("source delivered", pts=round(float(getattr(frame, "pts", 0.0) or 0.0), 3))
        except Exception:
            pass
        self._callback(frame)


def crop_region(box, source_width: int, source_height: int) -> tuple[int, int, int, int] | None:
    """``(x, y, w, h)`` for a QImage crop of a ``source_width``x``source_height`` frame, or ``None``.

    ``box`` is the backend's order (``w, h, x, y``); the answer is QImage's (``x, y, w, h``). A box whose
    rectangle runs off the source (a stale ``.crop.json`` from another resolution, a scaled preview) is
    refused as a whole: a partially sampled source would show a picture shifted against the render, which
    reads as a render bug rather than as a stale box.
    """
    if box is None or len(tuple(box)) != 4:
        return None
    width, height, x, y = (int(value) for value in box)
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        return None
    if x + width > int(source_width) or y + height > int(source_height):
        return None
    return x, y, width, height


def queue_job_status(queue):
    """The status of the row the menu acts on (the first selected one), or ``None``.

    Properties, Pause and Cancel all describe ONE row, and the first selected row is the one the page already names in
    its Properties header ("3 rows selected - showing row 1"), so the menu reads the same row rather than inventing a
    second rule.
    """
    selected = queue.selectedRows()
    if not selected:
        return None
    rows = queue.getQueue()
    # The list widget's rows and the queue mirror each other 1:1 (the model writes both), so the widget's row index is
    # the queue's index - no second mapping to disagree with.
    index = int(selected[0])
    if not 0 <= index < len(rows):
        return None
    return getattr(getattr(rows[index], "state", None), "status", "pending")


def queue_menu_entries(queue, render_state: str = "idle"):
    """The rows of the queue's right-click menu, built from the current queue state.

    Module level (not a closure inside `installQueueMenu`) so the menu the app shows is the menu the harness pins:
    the previous inline version could only be reached by building a whole page. The entries are rebuilt on every
    request because their enabled state depends on the selection and on the render lock.

    **Properties** is read-only and therefore does NOT follow the render lock: a locked queue is being consumed by the
    writer thread, but what a queued file IS does not change, and looking it up while the render runs is exactly when
    a user asks. The mutating rows keep following it.
    """
    from sli_ui_toolkit.widgets import ContextMenuAction, ContextMenuSeparator

    locked = queue.is_locked()
    has_selection = bool(queue.selectedRows())
    # What the selected row IS decides which of the two transport rows apply (owner, 2026-12-02: pause and cancel for
    # every row that is not done). A done/failed row is history: it can be inspected and removed, never paused or
    # cancelled, and a pending row can only be cancelled (there is no render to pause yet).
    status = queue_job_status(queue)
    pausable = has_selection and status == "rendering"
    cancellable = has_selection and status in ("pending", "rendering")
    pause_label = "Resume" if render_state == "paused" else "Pause"
    # A locked queue is being consumed by the running render: the actions are shown DISABLED rather than the
    # whole list being disabled, so the user can still scroll it while the render runs.
    return (
        ContextMenuAction("queue.properties", "Properties…", enabled=has_selection),
        ContextMenuSeparator(),
        ContextMenuAction("queue.pause", pause_label, enabled=pausable and not locked),
        ContextMenuAction("queue.cancel", "Cancel", enabled=cancellable and not locked, danger=True),
        ContextMenuSeparator(),
        ContextMenuAction(
            "queue.remove", "Remove from queue",
            enabled=has_selection and not locked, danger=True,
        ),
        ContextMenuSeparator(),
        ContextMenuAction("queue.up", "Move Up", enabled=has_selection and not locked),
        ContextMenuAction("queue.down", "Move Down", enabled=has_selection and not locked),
        ContextMenuSeparator(),
        ContextMenuAction(
            "queue.clear", "Clear queue", enabled=bool(queue.getQueue()) and not locked, danger=True,
        ),
    )


def queue_properties_target(queue):
    """``(job, row, row_count, selected_count)`` for the row Properties applies to, or ``None``.

    Properties describes ONE file, so it applies to the FIRST selected row - the lowest index, i.e. the topmost of a
    rubber-band selection - and the window says which row that is. ``selected_count`` lets the window add "3 rows
    selected — showing row 1" instead of silently dropping the other two.
    """
    rows = sorted({int(row) for row in queue.selectedRows() if int(row) >= 0})
    items = queue.getQueue()
    valid = [row for row in rows if row < len(items)]
    if not valid:
        return None
    row = valid[0]
    return items[row], row, len(items), len(rows)


#: The overwrite dialog's own sentence: one copy, because the control verb must refuse with the text a person would
#: read, and the dialog's own code must not drift from it.
OVERWRITE_QUESTION = "Output files in render queue already exist, do you want to overwrite?"


def would_ask_for_overwrite(output_path) -> bool:
    """Would the overwrite modal appear for this output path? A pure predicate: the path and `os.path.isfile`, no widget.

    Module level and widget-free so a control verb can ask it without building the tab (`capture_server.
    start_render_job`). `askForOverwrite` asks THIS, so the two answers cannot disagree; that agreement is pinned by
    `harness/tests/test_control_start_refusal.py`.

    The rule it exists for: a control verb runs on the GUI thread, so it may never open a modal - it asks this instead,
    refuses, and lets the caller decide.
    """
    try:
        return os.path.isfile(str(output_path or ""))
    except (TypeError, ValueError):
        # A non-path value cannot be an existing output file, and a verb must answer rather than raise.
        return False


def overwrite_prompt_path(render_queue) -> str | None:
    """The first queue row whose output file already exists (as the path), or None when no dialog would appear.

    Mirrors `ProcessTab.checkForOverwrite`, which walks EVERY row and stops at the first refusal: the modal appears for
    the first existing output wherever it sits in the queue, so a verb that only checked `currentRenderOptions` could
    still walk into one. A row without a path cannot open a dialog and is skipped.
    """
    get_rows = getattr(render_queue, "getQueue", None)
    rows = get_rows() if callable(get_rows) else []
    for row in rows or ():
        path = str(getattr(row, "outputPath", "") or "")
        if would_ask_for_overwrite(path):
            return path
    return None


class _PreviewSurfacePort:
    """The page's picture verbs for `PreviewController` (view mode, zoom, compare, fullscreen).

    The controller owns the state and the commands; this object is the only place the state reaches the pane/widgets,
    and it uses the pane's PUBLIC API (`set_view_mode`, `set_zoom`, `reset_view`, `set_source`) - the internals of
    `video_preview.py` belong to another lane.
    """

    def __init__(self, page: "ProcessTab") -> None:
        self._page = page

    def _pane(self):
        return getattr(getattr(self._page.page_handles, "proc", None), "previewLabel", None)

    def set_view_mode(self, mode: str) -> None:
        pane = self._pane()
        setter = getattr(pane, "set_view_mode", None)
        if callable(setter):
            try:
                setter(str(mode))
            except Exception as exc:
                log(f"preview: view mode {mode} failed ({exc})")

    def set_zoom(self, zoom: float, *, fit: bool) -> None:
        pane = self._pane()
        if pane is None:
            return
        try:
            if fit:
                pane.reset_view()
            else:
                setter = getattr(pane, "set_zoom", None)
                if callable(setter):
                    setter(float(zoom))
        except Exception as exc:
            log(f"preview: zoom {zoom} (fit={fit}) failed ({exc})")

    def set_compare(self, held: bool) -> None:
        """Hold the SOURCE at the playhead, or give the pane back to the result.

        The decode is the page's existing compare route (`_on_original_requested` -> decoder -> `_on_original_frame` ->
        `pane.set_original`): one source decode, cropped to the render's box. Releasing clears the held picture.
        """
        pane = self._pane()
        if held:
            try:
                self._page._on_original_requested(float(getattr(self._page, "_preview_playhead", 0.0) or 0.0))
            except Exception as exc:
                log(f"preview: compare source decode failed ({exc})")
            return
        setter = getattr(pane, "set_source", None)
        if callable(setter):
            try:
                setter(None)
            except Exception:
                pass
            return
        legacy = getattr(pane, "set_original", None)
        if callable(legacy):
            try:
                legacy(None)
            except Exception:
                pass

    def set_fullscreen(self, fullscreen: bool) -> None:
        window = self._page.window() if callable(getattr(self._page, "window", None)) else None
        if window is None:
            window = getattr(self._page, "parent", None)
        if window is None:
            return
        try:
            if fullscreen:
                window.showFullScreen()
            else:
                window.showNormal()
        except Exception as exc:
            log(f"preview: fullscreen {fullscreen} failed ({exc})")


def _queue_field_is_empty(page) -> bool:
    """The Render Queue tab owns the pane and has NOTHING to show there: the field must stay empty.

    Two facts the page already owns answer it, and neither asserts anything about a picture: the tab owns the pane
    (`_queue_pane_owns`, written only in `_enter_queue_pane`/`_leave_queue_pane`) and the tab has no item to show
    (`_queue_pane_path`, `None` for the empty field). `harness/docs/CODE_PATTERNS.md` §12: telling the pane to be
    empty must also take away the right to paint a leftover picture back - a decoder the tab closed can still deliver a
    frame it emitted before the close, and a seek it asked for before the switch can land after it.

    A LIVE RENDER is the exception (owner, 2026-12-02: "превью не поехало" on the Render Queue tab at 80 %): an
    empty field with a render running shows the render, so the feed's frames must reach the pane.
    """
    if not bool(getattr(page, "_queue_pane_owns", False)):
        return False
    if str(getattr(page, "_queue_pane_path", None) or ""):
        return False
    if getattr(page, "_queue_pane_decoder", None) is not None:
        return False                # an item is shown even when the path was not recorded (a double, a requeue)
    process = getattr(page, "renderProcess", None)
    rendering = process is not None and process.poll() is None
    return not rendering


def _frame_path_key(page, source: str) -> str | None:
    """The file-backed picture's identity: a realpath, never the raw path a producer happened to open.

    Only the queue item and the finished file carry a file with the frame. The queue decoder's own path wins over
    the selection's (a decoder can still deliver a frame for the item it opened after the selection moved); the
    finished file's playback path wins over the render options' (the hand-back knows which file it re-opened).
    """
    if source not in (FILE, QUEUE_SOURCE):
        return None
    if source == QUEUE_SOURCE:
        raw = (getattr(page, "_queue_pane_decoder_path", None)
               or getattr(page, "_queue_pane_path", None))
    else:
        raw = (getattr(page, "_preview_playback_path", None)
               or getattr(getattr(page, "currentRenderOptions", None), "outputPath", None))
    if not raw:
        return None
    try:
        return os.path.realpath(str(raw))
    except Exception:
        return None


def _pane_result(page, pane, moment, image, *, source: str | None = None, index: int | None = None,
                 seq: int | None = None, gui_ms: float | None = None) -> None:
    """Hand one RESULT picture to the pane, stamped with the page's generation.

    Module-level because `_on_display_frame`/`_on_preview_frame` are also driven through minimal harness tabs
    (`types.SimpleNamespace`) that have the page's FIELDS but not its methods - exactly the shape a bound helper would
    break. The pane's `set_result` enforces the generation/moment rules; a double that predates the API gets the old
    `set_frame` call with the same numbers (it is not the shipped pane, so there is no identity to defend there).

    The one refusal made HERE is the empty queue field (`_queue_field_is_empty`): the frame gates above refuse through
    the owner's kind, and this is the publication point every route passes, so a producer that outlives its owner
    cannot hand the pane a picture the tab no longer shows anything for.
    """
    if _queue_field_is_empty(page):
        return
    generation = int(getattr(page, "_result_generation", 0))
    sink = getattr(page, "_preview_sink", None) if callable(getattr(page, "_preview_sink", None)) else None
    commit = getattr(page, "_commit_result", None)
    if sink is not None and source is not None and callable(commit):
        # ONE presenter: the sink asks the policy (the owner table) who may paint, refuses a non-active source,
        # holds the last picture and supplies the poster fallback. The pane call is the commit below. The picture
        # now carries its own passport: the page's epoch, the producer's publication id and content time, and - for
        # the file-backed sources - the realpath of the file it belongs to.
        frame = FrameRef(source=source, serial=generation,
                         seq=(seq if seq is not None else index),
                         pts=moment, index=index, path_key=_frame_path_key(page, source))
        try:
            admitted = sink().present(source, frame=frame,
                                      commit=lambda: commit(moment, image, generation))
        except Exception:
            admitted = False
        if admitted and getattr(page, "_shadow", None) is not None:
            # The page's own verdict, recorded for the shadow only. `present`'s return was discarded before this wave;
            # recording it writes no picture, no gate and no generation. The PANE has the last word on the picture
            # (`_result_refusal` runs inside the commit), so a committed picture the pane refused is a refusal here.
            page._shadow_frame_admitted = _pane_took_it(pane, moment)
        return
    setter = getattr(pane, "set_result", None)
    if callable(setter):
        setter(ResultPicture(moment=moment, picture=image, generation=generation))
        return
    legacy = getattr(pane, "set_frame", None)
    if callable(legacy):
        legacy(image, gui_ms=gui_ms, index=index, seq=seq, media_time=moment, generation=generation)


def _pane_took_it(pane, moment) -> bool:
    """Whether the PANE accepted the picture the sink committed - the shadow's verdict, nothing else reads it.

    The sink's `present` answers "may this producer paint now" and then calls the commit; the pane's `set_result`
    applies its own gate (an older generation, a moment it has already passed) INSIDE that commit and its answer is
    not returned. `shown_time()` is the moment of the picture the pane took, so a committed picture whose moment is not
    the shown time was refused by the pane - and the pane's verdict is what the engine's question ("what may the pane
    show now?") is about. A pane that cannot say (an older widget, a double) leaves the sink's answer standing: `None`
    is "not reported", never a guess.
    """
    shown = getattr(pane, "shown_time", None)
    if moment is None or not callable(shown):
        return True
    try:
        named = shown()
        if named is None:
            return True
        return abs(float(named) - float(moment)) <= 1e-6
    except Exception:
        return True


def _publication_pair(feed) -> tuple[object | None, int | None]:
    """The ORIGINAL half a display publication carried, and its source frame index - `(None, None)` when it carried none.

    One publication carries the result and the input frame it was composited from (`DISPLAY_FLAG_HAS_ORIGINAL`), read
    together by the feed at accept time (`PreviewFeed.original` / `original_index`), so the two halves cannot name
    different moments. A forced seek frame, a writer older than the flag and a render with no source frame that
    iteration answer `None` - the caller then keeps the decoder/register path unchanged.
    """
    getter = getattr(feed, "original", None)
    if not callable(getter):
        return (None, None)
    try:
        picture = getter()
    except Exception:
        return (None, None)
    if picture is None:
        return (None, None)
    index_of = getattr(feed, "original_index", None)
    index = None
    if callable(index_of):
        try:
            value = index_of()
            index = None if value is None else int(value)
        except Exception:
            index = None
    return (picture, index)


def _pane_result_planes(page, pane, planes, strides, width, height, *, source: str | None = None,
                        index=None, pts=None, format="yuv420p10le", color_space=None,
                        color_range=None, gui_ms=None) -> None:
    """Hand one YUV result to the pane, stamped with the page's generation (the pane shares the guards)."""
    if _queue_field_is_empty(page):
        # The playback/decoder route (planes, not QImage) passes through this helper too: the empty queue field
        # refuses it for the same reason `_pane_result` does (see there).
        return
    generation = int(getattr(page, "_result_generation", 0))
    sink = getattr(page, "_preview_sink", None) if callable(getattr(page, "_preview_sink", None)) else None
    commit_planes = getattr(page, "_commit_result_planes", None)
    if sink is not None and source is not None and callable(commit_planes):
        # The decoder names its pictures by index; that is both the frame index and its publication id here.
        frame = FrameRef(source=source, serial=generation, seq=index,
                         pts=pts, index=index, path_key=_frame_path_key(page, source))
        try:
            admitted = sink().present(source, frame=frame,
                                      commit=lambda: commit_planes(planes, strides, width, height, index=index,
                                                                   pts=pts, format=format, color_space=color_space,
                                                                   color_range=color_range, gui_ms=gui_ms))
        except Exception:
            admitted = False
        if admitted and getattr(page, "_shadow", None) is not None:
            page._shadow_frame_admitted = _pane_took_it(pane, pts)
        return
    setter = getattr(pane, "set_frame_planes", None)
    if not callable(setter):
        return
    generation = int(getattr(page, "_result_generation", 0))
    try:
        setter(planes, strides, width, height, index=index, pts=pts, format=format,
               color_space=color_space, color_range=color_range, gui_ms=gui_ms,
               result_generation=generation)
    except TypeError:
        # A harness double from before the generation argument: the real pane always takes it.
        setter(planes, strides, width, height, index=index, pts=pts, format=format,
               color_space=color_space, color_range=color_range, gui_ms=gui_ms)


def _owner_of(tab):
    """The one snapshot -> decision path, callable on a real page OR a harness double bound to these methods.

    Frame handlers are called unbound with a duck-typed tab in the harness, so the shared path lives here rather than
    only on the class; `ProcessTab._owner` is the page-side name for the same read.
    """
    return owner_of(inputs_of(tab))


#: "Fill this field from the sink after the page acted" for `_shadow_view`. An explicit `None` means the page did
#: not report the field at all, which the shadow must skip (no speculation).
_SHADOW_AUTO = object()


def _shadow_frame(tab, source: str) -> None:
    """Observe one frame at the page's exit, on a real page OR a hand-built harness tab.

    Module-level for the same reason as `_pane_result`: frame slots are invoked unbound on `SimpleNamespace` tabs that
    carry the page's FIELDS but not its methods. Such a tab has no shadow at all, so the pin is a no-op there; the
    shipped page delegates to its own `_shadow_observe_frame`.
    """
    observer = getattr(tab, "_shadow_observe_frame", None)
    if callable(observer):
        observer(source)
        return
    try:
        tab._shadow_frame_admitted = False
    except Exception:
        pass


class ProcessTab:
    def __init__(self, parent, settings: Settings):
        self.parent = parent
        #: The typed page surface (`window.page_handles`): every control this glue touches is a required field on
        #: one of its group dataclasses, so a page that stops building one fails at build time, not at first click.
        self.page_handles: WindowHandles = parent.page_handles
        #: The page layout mode last logged, so a resize that keeps the mode does not write a line per event.
        self._page_layout_mode: str | None = None
        self._install_page_layout_glue()
        self.renderTextOutputList = None
        #: The curated lines (`LogLine`: text + level) behind `renderTextOutputList`; the console paints these.
        self.renderLogLines: list[LogLine] | None = None
        self._log_filter = RenderLogFilter()
        #: The once-a-second status row the tick appends and `_log_status_entry` remembers, so the next second
        #: REPLACES it instead of stacking another one (a 30-minute render leaves one row, not 1800).
        self._live_status = LiveStatus()
        self._log_status_entry: LogLine | None = None
        #: The GPU the backend named (`Using Device: ...`), read from the stream for the engine-build estimate's slot.
        self._gpu_name = ""
        #: The recorded build durations (`engine-build-times.json` beside `settings.txt`), loaded on the first build
        #: line and kept for the process; `None` until then.
        self._build_history: BuildHistory | None = None
        self.isOverwrite = False
        self.outputVideoHeight = None
        self.outputVideoWidth = None
        self.currentFrame = 0
        self.fps = 0
        #: The slot's fps BEFORE rounding: the run card prints the integer, the log's status line needs the fraction
        #: (0.53 fps is a 1.9 s/frame engine, and `1 fps` beside `1.0 s/frame` would be a lie of rounding).
        self.fps_value = 0.0
        self.eta = 0
        self.max_value = 0
        self.isPreview = False
        self.userKilled = False
        self.currentRenderOptions = None
        self.status = "Idle"
        #: The run-card tuple last handed to the pane (`_run_card_values`), so the 100 ms tick only repaints a card
        #: when one of its numbers moved; `("idle",)` after the reset, so the reset itself happens once.
        self._run_card_state = None
        #: The FINISHED job's card (`_freeze_run_card`), or None. A job that ended leaves its last numbers on the card
        #: (owner, 2026-12-02: "После конца рендера почему-то счётчик прогресса сбивается до нуля, хотя это по UX
        #: плохо"): `493 / 493`, `100 %`, the final rate, the total elapsed - with the honest state word, never a stale
        #: `Rendering`. It is a SNAPSHOT because `currentFrame`/`max_value`/`fps`/`eta` keep being the next job's own
        #: numbers; the reset is the exception and has three explicit owners (another render starts, the queue is
        #: cleared, a clip is loaded anew).
        self._run_card_final = None
        #: The pipeline facts last handed to the video-info ribbon, and whether a coalesced repaint is already queued
        #: (see `_install_pipeline_feed`). Same gate as the run card: one repaint per actual change.
        self._pipeline_state = None
        self._pipeline_refresh_pending = False
        #: The crop the CURRENT job's backend reported (`BORDERS w/h/x/y`), or ``None`` until a render says.
        #: The LMB compare decodes the source with this box, so it shows the same framing the renderer used.
        self._source_crop = None
        #: The OUTPUT path this box was parsed from (`BORDERS` arrives while THIS job renders). A box is only valid for
        #: the file whose render reported it: the queue tab can show another item's picture after a selection change,
        #: and cropping that picture with a stranger's rectangle would read as a render bug. See `_source_crop_for_pane`.
        self._source_crop_path: str | None = None
        #: True once "the box is unknown" was logged for this job - one line per render, not per LMB press.
        self._source_crop_unknown_logged = False
        #: The video pane whose strip signals are already wired. Wired once per pane object, because the live
        #: tail and the finished-file playback both need them and two connections would double every seek.
        self._preview_strip_wired_for = None
        #: The preview file this job wants followed, and whether the GUI tick has built the reader for it yet.
        #: The request is made from the render's worker thread, which has no Qt event loop (see `_start_live_tail`).
        self._live_tail_path = None
        self._live_tail_wanted = False
        self._live_tail = None
        #: A preview does not run away by itself: it stands paused on a frame until the transport is pressed (owner,
        #: 2026-11-23: "добавь паузу и чтобы изначально на ней и стояло"). One flag for both owners of the pane.
        self._preview_paused = True
        #: The control surface's one source of truth (`src/ui/preview/`): the page feeds it facts, the bars render it.
        #: Built in `_install_preview_controls` (QConnect) once the page's widgets exist; `None` on a page without a
        #: preview surface (the raster fallback or a stub in a test).
        self._preview_controller = None
        self._preview_controls = None
        self._preview_surface = None
        self._preview_zoom = 1.0
        self._preview_zoom_fit = True
        #: The media time of the last frame the pane was given, so a paused hand-over to the finished file stands
        #: where the picture already is instead of jumping to 0.
        self._preview_playhead = 0.0
        #: The finished file `_preview_decoder` is playing (set when the playback opens, cleared when it closes). The
        #: queue tab closes that playback to take an empty pane and the hand-back re-opens THIS file at the render's
        #: head - a path is all it needs, so it survives in `_queue_pane_released_playback` while the decoder does not.
        self._preview_playback_path: str | None = None
        #: The queue pane's owner (owner, 2026-11-24): the selected queue file's path, the playhead remembered per path,
        #: and the one decoder that serves the queue tab. The pane has exactly one owner at a time - `render` (the
        #: live feed/tail/finished playback) or `queue-item` - and every switch between inner tabs hands it over.
        self._queue_pane_path: str | None = None
        #: The selected JOB's own file, which is the compare's source of truth while the queue owns the pane - the
        #: form's `currentRenderOptions.inputFile` is a different job (or none). Set from the row's job in
        #: `_on_queue_row_changed` / `_show_queue_item`.
        self._queue_pane_input: str | None = None
        #: That job's OUTPUT, while it is `done` and the file exists: the pane then shows the job's RESULT (the picture
        #: the compare is against) instead of its input. `None` when the job has produced nothing yet.
        self._queue_pane_output: str | None = None
        self._queue_pane_positions: dict[str, float] = {}
        self._queue_pane_position = 0.0
        self._queue_pane_duration = 0.0
        self._queue_pane_decoder = None
        self._queue_pane_decoder_path: str | None = None
        self._queue_pane_owns = False
        #: The queue picture for which "there is nothing to compare against yet" was logged, so one input asks once.
        self._queue_compare_no_result_for: str | None = None
        #: The finished preview file the queue tab set ASIDE when it took the pane with nothing to show. Taking the
        #: pane means closing that playback (a decoder left running is a publisher), and the hand-back re-opens it at
        #: the render's own head. `None` when the tab released nothing.
        self._queue_pane_released_playback: str | None = None
        #: The index of the Render Queue page in `processSettingsContainer`, resolved by identity in `QConnect`.
        self._queue_tab_index: int | None = None
        #: The export pane's display channel (`video.channel.DisplayReader`): the block the GUI allocates before the backend
        #: starts and the renderer publishes into while `wanted` is 1. `None` when no render has run. The attachment
        #: itself stays the reader's fact, and it is one of the raw inputs `preview.owner.owner_of` reads: that function
        #: is the ONE answer to "who paints, who may ask for a frame, how far may a press reach" (plan P2), and the
        #: seek/wanted writes reach the block through this object.
        self._display = None
        #: The chain over that block (`video.feed.PreviewFeed`): the newest picture, its identity, its drop count and
        #: the seek request. Built with the reader in `_prepare_display_state`, so the two describe one block; `None`
        #: whenever `_display` is (see `_display_chain`).
        self._feed = None
        #: The box the block was allocated at (the pane's device pixels, or `DEFAULT_DISPLAY_BOX`); the command's
        #: `--display_size` has to be the same box, so it is kept for the whole render pass.
        self._display_box = DEFAULT_DISPLAY_BOX
        #: The last render-status generation applied to the readouts: the record is rewritten every frame, so
        #: an unchanged one must not repaint the pane - and must not overwrite a status the pane itself set
        #: after it (Paused, Failed) with a stale "Rendering".
        self._status_generation = None
        #: THE compare's source half: both producers OFFER their pictures here, named by the moment they belong to, and
        #: `_sync_compare_source` is the only thing that hands one to the pane. The register is the pool: bounded, and a
        #: lookup outside the tolerance answers None instead of a neighbour.
        self._source_register = SourceRegister(COMPARE_POOL_FRAMES)
        #: The file `_source_decoder` was opened on. A queue selection can change the pane's source while the compare
        #: mode stays on: the decoder then belongs to the previous file, and the register must not hand its pictures
        #: to the new picture (`_open_source_decoder` closes it and opens the new one).
        self._source_decoder_path: str | None = None
        #: The generation of the pane's current result: a new render/file/seek starts the next one, and both pictures
        #: must belong to it. The pane enforces the rule; the page is the one that knows when the world changed.
        self._result_generation = 0
        #: The engine runs in SHADOW here (plan P3b): it has its own state and its own effects, and NOTHING it computes
        #: is performed by this page. It is replaced by a fresh engine on every job start (see
        #: `_hold_pane_at_the_start`), so one job's epoch cannot leak into the next one's log.
        self._shadow = ShadowEngine()
        #: Set by the ONE publication point (`_pane_result` / `_pane_result_planes`) when the sink committed a picture;
        #: read and cleared by `_shadow_observe_frame` after the page's frame slot has decided. It is the page's own
        #: verdict, not a second decision about the picture.
        self._shadow_frame_admitted = False
        #: A paused pane may still be shown ONE frame - the one a strip press asked for. While this is set the request
        #: byte stays 1 and the next published frame paints even though the transport is holding.
        self._display_seek_pending = False
        #: The seek generation the pane is waiting for (`None` before the first press): a picture closes the seek only
        #: when the writer says it answers THIS one - "a named picture" is not the same thing, because the streaming
        #: path names every frame it draws.
        self._seek_generation = None
        #: The ONE-FRAME LOAN a held pane asked for (`_request_display_seek`): the fraction it named and when it was
        #: last written. A request written before the renderer ATTACHES is the renderer's baseline (backend
        #: `utils/DisplayChannel.SeekState` takes `last_generation = generation()` at attach and only acts on a NEWER
        #: one), and a render takes seconds of engine load to attach - so the still at the start of a render used to be
        #: asked once, never answered, and every published picture was then refused by the seek gate: an empty pane for
        #: the whole render (owner, 2026-12-02: "после начала инференса видео не открывается и превью всё ещё пустое",
        #: with `preview: the pane holds frame 0 after the start (paused)` three times and not one frame after it).
        self._display_loan_fraction = None
        self._display_loan_at = 0.0
        self._display_loan_retried = False
        #: Whether the loan was PAID - a picture that answers it reached the pane. This, not
        #: `_display_seek_pending`, is what stops the renewal: a seek that was answered and then
        #: re-asked by a clock alone would supersede its own answer every window.
        self._display_loan_paid = False
        #: How many post-attach asks this loan has written (bounded: a lost ask gets a second, not a poll).
        self._display_loan_asks = 0
        #: monotonic stamp of the current render, for the "elapsed" half of the progress line
        self._render_started_mono = None
        self.animationHandler = AnimationHandler()
        self.tileUpAnimationHandler = AnimationHandler()
        self.tileDownAnimationHandler = AnimationHandler()
        self.settings = settings
        self.return_codes = []

        self.qualityToCRF = {
            "Low": "28",
            "Medium": "23",
            "High": "18",
            "Very High": "15",
        }
        # encoder dict
        # key is the name in RVE gui
        # value is the encoder used

        # get default backend
        self.QConnect()
        self.populateModels(self.page_handles.general.backendComboBox.currentText())
        # The pane's plan card states what the pipeline does; the options that define it are wired here, once, and the
        # first state is handed over before the window is painted (see `_install_pipeline_feed`).
        self._install_pipeline_feed()
        self.setStatus("Idle")
        # The glue just hid the pause/kill pair and populated the model combos; the row's hint and the General tab's
        # content are final now, so the page takes one more policy pass (the footer height is read from that row).
        self.page_handles.proc.layoutState.reapplyRequested.emit()

    def _install_page_layout_glue(self) -> None:
        """The typed edge into the page's layout policy (owner, 2026-11-24).

        The page owns the geometry (mode, column, band height, sticky footer); this glue does the two things the page
        cannot see: it logs the mode when it changes (one line per change, not per resize) and asks for a final pass
        after the glue's own construction, because hiding the pause/kill pair is what settles the render row's hint.
        """
        proc = self.page_handles.proc
        proc.layoutState.changed.connect(self._on_page_layout_changed)

    def _on_page_layout_changed(self, mode: str, column: int, collapsed: bool) -> None:
        """One log line per mode change: the layout a bug report has to name, without a line per resize."""
        if mode == self._page_layout_mode:
            return
        self._page_layout_mode = mode
        band = "collapsed" if collapsed else "expanded"
        log(f"layout: process page {mode} at {column} px (preview band {band})")

    def setStatus(self, text: str) -> None:
        """The one place that decides what the run card's status says - never leave a stale phase on screen.

        The card reads this field (`_run_card_values`), so a phase written outside the 100 ms tick (pause/resume, the
        job's end) still reaches the pane on the next tick `_update_run_card` call.
        """
        self.status = str(text)

    # There is no `setProgressDetail`/`progressDetailText` any more: the caption line under the transport row was
    # removed by the owner (2026-11-28: "подписи надо убрать было"), and the run card is the ONE place that states the
    # frame counter, percent, remaining time, fps and elapsed clock. Two writers of the same numbers is exactly how
    # they drift apart.

    def _general_settings_page(self):
        """The video-info pane's owner object, or None on an unbuilt tree.

        The page is not on the typed widget surface (`page_handles` names controls, not pages), so it is reached
        through the shell exactly as the capture probes reach it (`capture_server._general_page`): one path, so this
        glue and that probe cannot disagree about which object owns the pane.
        """
        shell = getattr(getattr(self, "parent", None), "shell", None)
        return getattr(getattr(shell, "procPage_page", None), "generalSettings_page", None)

    def _run_card_values(self) -> tuple:
        """The run card's numbers as ONE comparable tuple, from the state this tick already carries.

        `("idle",)` means nothing has run in this pass. Otherwise: (frame, total, percent, eta, fps, status, elapsed),
        with one rule about WHOSE numbers they are - a live render's clock (`_render_started_mono`) while one runs, and
        the FINISHED job's frozen snapshot (`_freeze_run_card`) when none does. The finished job's numbers are the state
        the user asked for (owner, 2026-12-02): `493 / 493, 100 %, 24 fps, 0:12:34 elapsed, Idle` stays on the card
        until another render starts, the queue is cleared or a clip is loaded - reading "no render is live" as "nothing
        happened" threw exactly those numbers away.

        Nothing here asks the backend or re-reads a label: `currentFrame`/`max_value`/`fps`/`eta` are what
        `_sync_render_status` just wrote, the percent is that same frame/total pair, and `elapsed` is the clock the
        detail line uses, in the card's `h:mm:ss` shape (the mockup's "0:00:08 elapsed").
        """
        started = self._render_started_mono
        if started is None:
            frozen = getattr(self, "_run_card_final", None)
            return frozen if frozen is not None else ("idle",)
        total = max(0, int(self.max_value or 0))
        frame = max(0, int(self.currentFrame or 0))
        if total:
            frame = min(frame, total)
        percent = int(round(100.0 * frame / total)) if total else 0
        return (
            frame,
            total,
            percent,
            str(self.eta) if self.eta else "",
            str(self.fps) if self.fps else "",
            str(self.status),
            format_eta(max(0.0, time.monotonic() - started)),
        )

    def _start_run_card(self) -> None:
        """A NEW render starts: the previous job's frozen card is replaced by this pass's own numbers.

        Owner, 2026-12-02: the finished card stays "until another render starts". The counters are zeroed here rather
        than when the first status record lands, so the card reads this pass from its first tick and can never show the
        previous job's `100 %` under a fresh `Preparing`. `fps` is zero for the honest reason the report line gives: a
        rate measures FRAMES, and this pass has rendered none.
        """
        self._run_card_final = None
        self._run_card_state = None
        self.currentFrame = 0
        self.max_value = 0
        self.fps = 0
        self.fps_value = 0.0
        self.eta = 0
        self._render_started_mono = time.monotonic()

    def _freeze_run_card(self, status: str) -> None:
        """The pass is over: keep its LAST numbers on the card, with the state word the job actually ended in.

        The one place that decides what a finished render leaves on the plate (owner, 2026-12-02: `frame 0 / 493`,
        `0 %`, `0:00:00 elapsed` right after a finished 493-frame run - the numbers were never lost, the card threw
        them away). `Idle`/`Failed` is the honest word for "this job is not running"; `Rendering` would be the lie the
        old `_render_started_mono`-cleared branch existed to prevent. The reset this replaces is now the EXCEPTION, and
        `_reset_run_card` is its only writer (another render starts, the queue is cleared, a clip is loaded anew).
        """
        started = self._render_started_mono
        total = max(0, int(getattr(self, "max_value", 0) or 0))
        frame = max(0, int(getattr(self, "currentFrame", 0) or 0))
        if total:
            frame = min(frame, total)
        percent = int(round(100.0 * frame / total)) if total else 0
        elapsed = format_eta(max(0.0, time.monotonic() - started)) if started is not None else "0:00:00"
        eta = getattr(self, "eta", 0)
        fps = getattr(self, "fps", 0)
        self._run_card_final = (
            frame,
            total,
            percent,
            str(eta) if eta else "",
            str(fps) if fps else "",
            str(status),
            elapsed,
        )
        self.setStatus(str(status))
        self._render_started_mono = None
        self._update_run_card()

    def _reset_run_card(self) -> None:
        """Return the card to its idle plate - the EXCEPTION, for the three events that make a finished job history.

        The card is the transport's plate: it is on screen with no clip loaded too, so the repaint is unconditional (a
        hidden-tree guard here would leave the last job's numbers on the one card the user can still press).
        """
        if getattr(self, "_run_card_final", None) is None:
            return              # nothing frozen: the tick's own idle branch already owns the card
        self._run_card_final = None
        self._run_card_state = ("idle",)
        page = self._general_settings_page()
        if page is not None:
            page.reset_run_status()

    def _on_input_file_changed(self) -> None:
        """A clip was loaded anew: the finished job's numbers describe the PREVIOUS file, so the card returns to idle.

        The page's own `set_video_info` already resets its counters when the clip changes (a new `Frame Count:`, or no
        clip at all), and without this the tab would re-state the old job's snapshot over it on the next tick. Wired in
        `QConnect` to the input field's own `textChanged`, beside the window's `loadVideo`.
        """
        self._reset_run_card()

    def _queue_rows(self):
        """The render queue's rows, or None when this host has no queue to ask (a harness double, an unbuilt window)."""
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        getter = getattr(queue, "getQueue", None)
        if not callable(getter):
            return None
        try:
            return list(getter() or ())
        except Exception:
            return None

    # -- the pane's sink: one presenter, one policy, a guaranteed picture ---------------------------

    def _preview_sink(self):
        """The pane's ONE presenter (`preview.sink`), created lazily once the page handles exist.

        Every picture route (`_pane_result`, `_pane_result_planes`) hands the sink a `source` name; the sink asks
        `_active_picture_source` (the owner table, mapped) and refuses a source it did not name. That is the guard
        the owner asked for (2026-12-02): a producer cannot paint around the decision by existing.
        """
        sink = getattr(self, "_sink", None)
        if sink is None:
            sink = PreviewSink(
                active_source=self._active_picture_source,
                # The sink compares each picture's passport against the page's epoch through this callable:
                # it never imports the page, and there is no second generation counter to keep in step.
                current_serial=lambda: int(getattr(self, "_result_generation", 0)),
                commit=self._commit_result,
                poster_commit=lambda image, generation: self._commit_result(0.0, image, generation),
                poster_provider=self._decode_poster_frame,
            )
            self._sink = sink
        return sink

    # -- the engine in shadow (plan P3b): OBSERVE, never perform ----------------------------------------

    def _shadow_sink_source(self):
        """The sink's current source AFTER the page acted. Fills a view only; no page decision reads this."""
        sink = getattr(self, "_sink", None)
        if sink is None or not callable(getattr(sink, "current_source", None)):
            return None
        try:
            return sink.current_source()
        except Exception:
            return None

    def _shadow_view(self, *, admitted=None, paused=None, minted=None, serial=None,
                     source=_SHADOW_AUTO) -> MismatchView:
        """The page's honest report for one event; `None` means the page did not report that field."""
        if source is _SHADOW_AUTO:
            source = self._shadow_sink_source()
        if paused is None:
            paused = bool(getattr(self, "_preview_paused", True))
        if serial is None:
            serial = int(getattr(self, "_result_generation", 0))
        return MismatchView(admitted=admitted, source=source, paused=paused,
                            serial=serial, minted=minted)

    def _shadow_policy_source(self):
        """The OWNER table's answer right now (`feed`/`tail`/`file`/`queue`/`None`) - a decision, not a memory.

        `_shadow_sink_source` answers with the producer of the last picture. For an event that is about WHO
        owns the pane (a tab hand-over, a clear) that is the picture being dropped, so comparing against it would report
        a disagreement the page does not have; the owner table is the page's answer to the same question the engine's
        `source` asks.
        """
        reader = getattr(self, "_active_picture_source", None)
        if not callable(reader):
            return None
        try:
            return reader()
        except Exception:
            return None

    def _shadow_owner_view(self) -> MismatchView:
        """A `MismatchView` for an OWNERSHIP event: the policy's name, the page's hold and its generation."""
        return self._shadow_view(source=self._shadow_policy_source())

    def _shadow_half_frame(self) -> float:
        """The pane's own tolerance (half its learned result cadence), 0.0 when the pane cannot say."""
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        reader = getattr(pane, "source_half_frame_s", None)
        if not callable(reader):
            return 0.0
        try:
            return float(reader())
        except Exception:
            return 0.0

    def _shadow_loan_asked(self, fraction: float) -> None:
        """Tell the engine which generation the ask it just wrote went out with (plan P3d).

        The ask is a FACT the page writes, and it is the only fact that makes the ask decidable: an answer to an older
        ask is not this ask's answer. `_request_display_seek` (the start's frame-0 ask, every press that needs the
        block) and `_renew_start_loan` (each re-ask writes a NEW generation, superseding the last) both call this after
        the write went out. The target is the ask's own moment, so an ask the block could not name is still judged by
        when it asked for.
        """
        if getattr(self, "_shadow", None) is None:
            return
        try:
            clip = float(self._clip_duration() or 0.0)
        except Exception:
            clip = 0.0
        target = float(fraction) * clip if clip > 0.0 else None
        self._shadow_observe(
            LoanAsked(Source.FEED, int(getattr(self, "_result_generation", 0)), target,
                      getattr(self, "_seek_generation", None), self._shadow_half_frame()),
            MismatchView())

    def _shadow_observe(self, event, view: MismatchView) -> None:
        """Hand one event and the page's verdict to the shadow; its effects are discarded, never performed."""
        shadow = getattr(self, "_shadow", None)
        if shadow is None:
            return
        try:
            shadow.observe(event, page=view)
        except Exception:
            pass                      # a diagnostic beside the page must never change the page

    def _shadow_observe_frame(self, source: str) -> None:
        """Observe ONE frame at each of the page's frame exits, including its refusals.

        The seek answer is a fact of the display route only: it names every picture it publishes, and `None` there
        means "a streamed frame". The decoder/tail/queue routes name no display generation, so they pass `None`.
        """
        if getattr(self, "_shadow", None) is None:
            self._shadow_frame_admitted = False
            return
        admitted = bool(getattr(self, "_shadow_frame_admitted", False))
        self._shadow_frame_admitted = False
        view = self._shadow_view(admitted=admitted)
        named = source_of(source)
        seek_answer = self._picture_seek_answer() if named is Source.FEED else None
        self._shadow_observe(
            FrameArrived(source=named, serial=int(view.serial or 0), seek_answer=seek_answer), view)

    def _owner(self):
        """The page-side name for the ONE owner read: a typed snapshot, then the pure policy.

        Every call site uses `_owner_of` (this body): no second `getattr` on the live page, no two reads in one frame
        disagreeing - including frame handlers the harness calls unbound on a duck-typed tab. The snapshot is NOT
        cached: a one-frame loan lives for one paint, and a stale owner would refuse it (see `_push_preview_state`).
        """
        return _owner_of(self)

    def _active_picture_source(self):
        """The owner table's decision as the sink's source name (`None` = nobody may present now).

        `may_paint` is the feed's permission (`owner_of`), so it maps to `feed` - including a PREVIEW's one-frame seek
        answer, where the tail owns the pane but the block may paint exactly the frame the press asked for. Without
        that frame the tail's own offers are `tail`/`file`; the queue item's decoder is `queue`.
        """
        owner = _owner_of(self)
        process = getattr(self, "renderProcess", None)
        rendering = process is not None and process.poll() is None
        chosen = None
        if owner.may_paint and rendering:
            # `may_paint` is a PERMISSION, not a producer: after the job the block may still be attached and the
            # owner still says the feed may paint, but the process that wrote it is gone. Handing the pane to the
            # feed then left the finished file's decoder refused, so the pane kept the last feed frame and its
            # generation never moved - the flash's answer looked like "another generation" (2026-12-02).
            chosen = FEED
        else:
            chosen = {
                PreviewBackendKind.LIVE_TAIL: TAIL,
                PreviewBackendKind.FINISHED_FILE: FILE,
                PreviewBackendKind.QUEUE_FILE: QUEUE_SOURCE,
            }.get(owner.kind)
        return chosen

    def _commit_result(self, moment, image, generation) -> None:
        """One QImage picture into the pane's result API - the sink's only commit for that half."""
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        pane = getattr(pane, "previewLabel", None)
        if pane is None or image is None:
            return
        setter = getattr(pane, "set_result", None)
        try:
            if callable(setter):
                setter(ResultPicture(moment=moment, picture=image, generation=int(generation)))
                return
            legacy = getattr(pane, "set_frame", None)
            if callable(legacy):
                legacy(image, media_time=moment, generation=int(generation))
        except Exception:
            pass

    def _commit_result_planes(self, planes, strides, width, height, *, index=None, pts=None,
                              format="yuv420p10le", color_space=None, color_range=None,
                              gui_ms=None) -> None:
        """One YUV picture into the pane's result API - the sink's only commit for that half."""
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        pane = getattr(pane, "previewLabel", None)
        setter = getattr(pane, "set_frame_planes", None)
        if pane is None or not callable(setter):
            return
        try:
            setter(planes, strides, width, height, index=index, pts=pts, format=format,
                   color_space=color_space, color_range=color_range, gui_ms=gui_ms,
                   result_generation=int(getattr(self, "_result_generation", 0)))
        except TypeError:
            try:
                setter(planes, strides, width, height, index=index, pts=pts, format=format,
                       color_space=color_space, color_range=color_range, gui_ms=gui_ms)
            except Exception:
                pass
        except Exception:
            pass

    def _decode_poster_frame(self, path: str):
        """Frame 0 of `path` as a QImage, decoded locally by the shipped ffmpeg (runs on a pool thread).

        The sink's fallback: when the active source has painted nothing yet (engine load, a failed seek publish, no
        block), the pane shows the source's first frame instead of nothing. The pane's own fit handles the aspect, so
        the poster is capped at the pane box and never decodes a 4K frame to fill a 300 px plate.
        """
        options = getattr(self, "currentRenderOptions", None)
        try:
            video_w = int(getattr(options, "videoWidth", 0) or 0)
            video_h = int(getattr(options, "videoHeight", 0) or 0)
        except (TypeError, ValueError):
            video_w = video_h = 0
        box = self._pane_display_box()
        cap_w = max(2, min(960, int(box[0] or 2)))
        cap_h = max(2, min(960, int(box[1] or 2)))
        if video_w > 0 and video_h > 0:
            scale = min(cap_w / float(video_w), cap_h / float(video_h), 1.0)
            width = max(2, int(round(video_w * scale)))
            height = max(2, int(round(video_h * scale)))
        else:
            width, height = cap_w, cap_h
        try:
            finished = subprocess.run(
                [FFMPEG_PATH, "-v", "error", "-ss", "0", "-i", str(path), "-frames:v", "1",
                 "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20,
            )
        except Exception:
            return None
        raw = finished.stdout or b""
        if len(raw) < width * height * 3:
            return None
        image = QImage(raw[: width * height * 3], width, height, width * 3,
                       QImage.Format.Format_RGB888)
        return image.copy()

    def _update_run_card(self) -> None:
        """Hand the pane its run card ONCE per change - the tick runs ten times a second.

        The page owns what the card paints (`GeneralSettingsPage.set_run_status`); this glue owns the numbers. Only
        values are set, never widgets, and the tuple compare keeps an unchanged second from repainting anything. No
        render is live -> the card keeps the FINISHED job's numbers (`_freeze_run_card`); only a cleared queue drops
        them back to the idle plate, and that is checked here because this is the GUI thread.
        """
        page = self._general_settings_page()
        if page is None:
            return
        # THE FALLBACK (owner, 2026-12-02): a live render must never leave the pane empty. When no source has
        # painted yet (the engine is loading, a seek publish failed, a block never attached) the sink decodes
        # frame 0 of the input locally and shows it. It stops asking the moment a real source paints.
        process = getattr(self, "renderProcess", None)
        if process is not None and process.poll() is None:
            source = str(getattr(getattr(self, "currentRenderOptions", None), "inputFile", "") or "")
            if source:
                try:
                    self._preview_sink().ensure_poster(
                        source, generation=int(getattr(self, "_result_generation", 0)))
                except Exception:
                    pass
        if self._render_started_mono is None and getattr(self, "_run_card_final", None) is not None:
            rows = self._queue_rows()
            if rows is not None and not rows:
                # "Clear queue" (a user action, never automatic - the finished job stays in the list) makes the
                # finished card history: there is no job left for it to describe.
                self._reset_run_card()
        values = self._run_card_values()
        if values == getattr(self, "_run_card_state", None):
            return
        self._run_card_state = values
        if values == ("idle",):
            page.reset_run_status()
            return
        frame, total, percent, eta, fps, status, elapsed = values
        page.set_run_status(frame=frame, total=total, percent=percent, eta=eta,
                            fps=fps, status=status, elapsed=elapsed)

    # -- the pipeline ribbon (variant A): the plan the pane states above the run's facts -----------------

    def _install_pipeline_feed(self) -> None:
        """Point every control that changes the configured pipeline at the video-info ribbon - one wiring, once.

        The pane owns the drawing (`GeneralSettingsPage.set_pipeline`); this glue owns the values, read here from the
        same widgets `getCurrentRenderOptions` reads and the same `Settings` `build_command` reads, so the ribbon cannot
        state a pipeline the render would not run.

        The signal handlers coalesce onto the NEXT event-loop turn on purpose: the settings-backed facts (quality
        preset, frame reuse, by cel) are written by `SettingsTab`'s own slot from the same signal, and reading them
        inside the emission would report the value from before the click. A turn later every handler has run and the
        store says what the user chose.
        """
        general = self.page_handles.general
        for signal in (
            general.interpolateCheckBox.toggled,
            general.decompressCheckBox.toggled,
            general.denoiseCheckBox.toggled,
            general.deblurCheckBox.toggled,
            general.upscaleCheckBox.toggled,
            general.frameReuse.toggled,
            general.celReuse.toggled,
            general.interpolateModelComboBox.currentTextChanged,
            general.decompressModelComboBox.currentTextChanged,
            general.denoiseModelComboBox.currentTextChanged,
            general.deblurModelComboBox.currentTextChanged,
            general.upscaleModelComboBox.currentTextChanged,
            general.backendComboBox.currentTextChanged,
            general.qualityPresetComboBox.currentIndexChanged,
            general.interpolationMultiplierSpinBox.valueChanged,
            general.upscaleScaleSpinBox.valueChanged,
        ):
            signal.connect(self._schedule_pipeline_refresh)
        self._schedule_pipeline_refresh()

    def _schedule_pipeline_refresh(self, *_args) -> None:
        """Coalesce a burst of option changes into one ribbon repaint (see `_install_pipeline_feed`)."""
        if getattr(self, "_pipeline_refresh_pending", False):
            return
        from PySide6.QtCore import QTimer

        self._pipeline_refresh_pending = True
        QTimer.singleShot(0, self._update_pipeline_ribbon)

    def pipeline_facts(self, general=None, settings=None):
        """The configured pipeline as the ribbon states it: the plan `RenderOptions` will carry, plus the settings.

        ``general`` is the widget surface (`page_handles.general`) and ``settings`` the store; both default to this
        tab's own, and a caller that models a configuration passes its own (the tests do). Everything read here is a
        value the render command reads:

        * a stage's switch and its parameter - the checkbox, the model combo's selection (which
          `getCurrentRenderOptions` maps through `getModels` to the file the backend gets) and the multiplier spin box;
        * the backend, as the token the command passes (`build_command` folds `pytorch (cuda|rocm|xpu|mps)` to
          ``"pytorch"``, which is the same first word);
        * ``quality_preset``, ``temporal_reuse`` and ``temporal_reuse_statistic`` - the three settings
          `build_command` turns into `--quality_preset`, `--no_temporal_reuse` and `--temporal_reuse_statistic coarse`.
        """
        from .pages.general_settings import PipelineFacts, PipelineStage

        general = self.page_handles.general if general is None else general
        settings = self.settings if settings is None else settings

        def chosen(checkbox, combo) -> str:
            """The model a stage will run, or "" when it will not run at all.

            The checkbox is the switch and the combo's text is the selection; the combo also carries the backend's
            "None" entry, which is the absence of a model rather than one.
            """
            if not checkbox.isChecked():
                return ""
            text = str(combo.currentText() or "").strip()
            return "" if text in ("", "None") else text

        interpolate = chosen(general.interpolateCheckBox, general.interpolateModelComboBox)
        decompress = chosen(general.decompressCheckBox, general.decompressModelComboBox)
        denoise = chosen(general.denoiseCheckBox, general.denoiseModelComboBox)
        deblur = chosen(general.deblurCheckBox, general.deblurModelComboBox)
        upscale = chosen(general.upscaleCheckBox, general.upscaleModelComboBox)
        times = int(round(float(general.interpolationMultiplierSpinBox.value()))) if interpolate else None
        scale = int(round(float(general.upscaleScaleSpinBox.value()))) if upscale else None

        stored = getattr(settings, "settings", {}) or {}
        allowed = getattr(settings, "allowedSettings", {}) or {}
        # The command's own rule: an unknown stored preset is "best", never whatever the file happens to say.
        preset = str(stored.get("quality_preset", "best"))
        if preset not in allowed.get("quality_preset", (preset,)):
            preset = "best"
        reuse = str(stored.get("temporal_reuse", "True")) != "False"
        by_cel = reuse and str(stored.get("temporal_reuse_statistic", "mean_abs")) == "coarse"

        # The interpolate model the ribbon never painted, the model's OWN factor, and the two Advanced switches: the
        # three things a stage hover can state and the cell cannot.
        backend_token = str(general.backendComboBox.currentText() or "")
        native_upscale = self._model_native_scale(backend_token, upscale)
        advanced = getattr(getattr(self, "page_handles", None), "advanced", None)
        slomo = bool(getattr(getattr(general, "sloMoModeCheckBox", None), "isChecked", lambda: False)()) if interpolate else False
        ensemble = bool(getattr(getattr(advanced, "ensembleCheckBox", None), "isChecked", lambda: False)()) if interpolate else False
        dynamic_flow = bool(getattr(getattr(advanced, "dynamicScaledOpticalFlowCheckBox", None), "isChecked", lambda: False)()) if interpolate else False

        return PipelineFacts(
            stages=(
                PipelineStage("Interpolate", bool(interpolate), interpolate, times),
                PipelineStage("Decompress", bool(decompress), decompress),
                PipelineStage("Denoise", bool(denoise), denoise),
                PipelineStage("Deblur", bool(deblur), deblur),
                PipelineStage("Upscale", bool(upscale), upscale, scale, native_upscale),
            ),
            # The backend token `--backend` carries (`getModels` splits the same first word).
            backend=str(general.backendComboBox.currentText() or "").split(" ")[0].strip().lower(),
            preset=preset,
            reuse=reuse,
            by_cel=by_cel,
            slomo=slomo,
            ensemble=ensemble,
            dynamic_flow=dynamic_flow,
        )

    @staticmethod
    def _model_native_scale(backend: str, model: str) -> int | None:
        """The declared scale of the chosen upscale model (the table's third field), or None when it is unknown.

        Declared, not measured: `RenderVideo` reads the real factor from the model file and refuses a disagreement, so
        this number is what the UI was told the model would do - the same value that caps the Scale spin box
        (`REAL-Video-Enhancer.py` sets its maximum from it). An unknown model (a custom file, a backend without a
        table) answers None and the hover omits the line instead of guessing.
        """
        if not model:
            return None
        # Never hand `getModels` a token it does not know: its fallthrough raises a MODAL dialog
        # (`RegularQTPopup`, ModelHandler.py:712), and a hover/facts path that opens a dialog blocks the UI thread
        # forever - measured 2026-12-02 as a hung pytest run whose faulthandler stack led exactly there.
        if backend.split(" ")[0].strip().lower() not in ("ncnn", "pytorch", "tensorrt", "directml"):
            return None
        try:
            from ..ModelHandler import getModels

            _interpolate, upscale_models, _deblur, _denoise, _decompress, _scene = getModels(backend)
            entry = upscale_models.get(model)
        except Exception:                     # an unknown backend must not fail a ribbon repaint
            return None
        if not entry or len(entry) < 3:
            return None
        if len(entry) > 3 and entry[3] == "custom":
            # A user-imported model is entered into the table with a hard-coded scale of 4
            # (`ModelHandler.customPytorchUpscaleModels[...] = (file, file, 4, "custom")`), so that number is a
            # placeholder, not a fact: the live engine reads the real factor from the file and refuses a disagreement
            # (UpscaleTorch._assert_model_geometry). Measured 2026-12-02: a 2x custom model read "4x native" in the
            # hover while the renderer would have run it at 2 - so a custom model states no native factor at all.
            return None
        try:
            return int(entry[2])
        except (TypeError, ValueError):
            return None

    def _update_pipeline_ribbon(self) -> None:
        """Hand the pane the configured pipeline ONCE per change (the same gate as the run card).

        Defensive on purpose: a double built with `object.__new__` (or a page without a plan surface) has no widget
        surface to read, and the tick must not fail because of a block it has nothing to say about.
        """
        self._pipeline_refresh_pending = False
        page = self._general_settings_page()
        if page is None or getattr(self, "page_handles", None) is None or getattr(self, "settings", None) is None:
            return
        facts = self.pipeline_facts()
        if facts == getattr(self, "_pipeline_state", None):
            return
        self._pipeline_state = facts
        page.set_pipeline(facts)

    def populateModels(self, backend) -> dict:
        """
        returns
        the current models available given a method (interpolate, upscale) and a backend (ncnn, tensorrt, pytorch)
        """
        interpolateModels, upscaleModels, deblurModels, denoiseModels, decompressModels, _ = getModels(backend)
        self.page_handles.general.interpolateModelComboBox.clear()
        self.page_handles.general.upscaleModelComboBox.clear()
        self.page_handles.general.deblurModelComboBox.clear()
        self.page_handles.general.denoiseModelComboBox.clear()
        self.page_handles.general.decompressModelComboBox.clear()
        self.page_handles.general.interpolateModelComboBox.addItems(
            list(interpolateModels.keys())
        )
        self.page_handles.general.interpolateModelComboBox.setCurrentIndex(len(list(interpolateModels.keys()))-1)
        self.page_handles.general.upscaleModelComboBox.addItems(list(upscaleModels.keys()))
        # The first entry is not a default, it is an accident of the file listing: with a 4x model on top, a 2x request
        # ran the 4x forward pass and downscaled its 5760x4320 output - 668.7 ms/frame against 75.2 ms/frame for the
        # installed 2x model on the same clip (owner, 2026-11-23: "4x SPAN model использовал бы futsuu"). A model whose
        # own scale is the requested one costs a fraction and produces the same picture at that scale.
        self.prefer_scale_matched_model()
        self.page_handles.general.deblurModelComboBox.addItems(list(deblurModels.keys()))
        self.page_handles.general.denoiseModelComboBox.addItems(list(denoiseModels.keys()))
        self.page_handles.general.decompressModelComboBox.addItems(list(decompressModels.keys()))
    def prefer_scale_matched_model(self) -> None:
        """Select the first upscale model whose own scale IS the requested one (a default, not a policy).

        Only the default: once the user picks a model, nothing here runs again until the backend changes - switching
        backends rebuilds the list and the old choice is gone anyway.
        """
        import re

        combo = self.page_handles.general.upscaleModelComboBox
        if combo.count() == 0:
            return
        remembered = str(self.settings.settings.get("last_upscale_model", "") or "")
        if remembered:
            index = combo.findText(remembered)
            if index >= 0:
                combo.setCurrentIndex(index)
                return
        try:
            wanted = int(round(float(self.page_handles.general.upscaleScaleSpinBox.value())))
        except Exception:
            return
        if wanted < 2:
            return
        for index in range(combo.count()):
            match = re.match(r"\s*(\d+)x", combo.itemText(index))
            if match and int(match.group(1)) == wanted:
                combo.setCurrentIndex(index)
                return

    def onTilingSwitch(self):
        if self.page_handles.advanced.tilingCheckBox.isChecked():
            self.page_handles.advanced.tileSizeContainer.setVisible(True)
            self.tileDownAnimationHandler.dropDownAnimation(
                self.page_handles.advanced.tileSizeContainer
            )
        else:
            self.tileUpAnimationHandler.moveUpAnimation(self.page_handles.advanced.tileSizeContainer)
            self.page_handles.advanced.tileSizeContainer.setVisible(False)

    def openOutputFolderInExplorer(self):
        output_folder = os.path.dirname(self.page_handles.general.outputFileText.text())
        if os.path.isdir(output_folder):
            if PLATFORM == "win32":
                os.startfile(output_folder)
            elif PLATFORM == "darwin":
                subprocess.Popen(["open", output_folder])
            else:
                subprocess.Popen(["xdg-open", output_folder])

    def installQueueRows(self) -> None:
        """One painter object feeds BOTH views of the queue - and it is a model handle, not a painter.

        Both hosts are `RenderQueueTable` now (the Render Queue tab and the video-info pane's compact card; owner,
        2026-12-02: one widget, not two renderers). The glue still builds ONE `queue_row_painter`, because the painter
        carries the queue it was built for (`QueueRowPainter.source`): handing the same object to both tables is what
        binds them to one model, and `RenderQueueTable.set_row_painter` takes that `.source` and nothing else - neither
        table calls the painter to draw a row. The card's pin is wired here too, because selecting an inner tab is the
        page's glue business, not the page's (the page does not know `processSettingsContainer`).
        """
        from .queue_rows import queue_row_painter, queue_tooltip

        queue = self.parent.renderQueue
        paint = queue_row_painter(queue)
        tip = queue_tooltip(queue)
        panels = [self.page_handles.queue.renderQueueListWidget]
        page = self._general_settings_page()
        if page is not None:
            panels.append(page.infoQueueList)
            page.infoQueuePin.clicked.connect(self._show_render_queue_tab)
        for panel in panels:
            panel.set_row_painter(paint)
            panel.set_row_tooltip_provider(tip)
        self._sync_queue_preview()

    def _select_render_queue_tab(self) -> bool:
        """Select the Render Queue inner tab; answer whether the tab actually changed.

        The index is resolved by identity (`_queue_tab_index`, set in `QConnect`; `indexOf` here for a tab host
        built after this wiring), never written as a literal: inserting a tab must not make the pin open another
        page. A host that does not carry the tab (`-1`) makes the press a no-op, not an exception - and a tab that is
        already current is a no-op too, so a caller that only wants the state can say so without re-emitting
        `currentChanged`.
        """
        host = self.page_handles.proc.processSettingsContainer
        index = getattr(self, "_queue_tab_index", None)
        if index is None:
            index = host.indexOf(self.page_handles.proc.renderQueueTab)
        if index < 0 or host.currentIndex() == index:
            return False
        host.setCurrentIndex(index)
        return True

    def _show_render_queue_tab(self) -> None:
        """The pane's pin: select the Render Queue inner tab (a press while it is current is a no-op)."""
        self._select_render_queue_tab()

    def _open_render_queue_tab_on_start(self, renderQueue) -> bool:
        """A QUEUE render opens on the Render Queue tab; a preview render and a row being added do not.

        Owner (2026-12-02): *"при запуске очереди открывать вкладку очереди рендера автоматически"*. The decision lives
        here and is called from the ONE place a render starts (`run`), so the three cases the owner separated stay
        separate:

        * **a row added is not a start** - `addToRenderQueue` never calls this;
        * **a preview is not the queue** - `renderPreview` clears the list, adds one `isPreview` job and calls `run`
          too; taking the tab for a one-job preview would hide the picture the preview exists to show. A queue that
          carries a preview job is a preview, not a queue render;
        * **once, at the start** - nothing re-asserts the tab afterwards, so a person who picks another inner tab
          during the same render keeps it (no manual-choice detection is needed: the start is the only write).

        Answers whether the tab actually changed.
        """
        jobs = renderQueue.getQueue() if renderQueue is not None else ()
        if any(bool(getattr(job, "isPreview", False)) for job in jobs):
            return False
        return self._select_render_queue_tab()

    def _on_gui_thread(self) -> bool:
        """Whether the caller may touch widgets (the render pass calls `refreshQueueRows` from its worker thread)."""
        thread = getattr(getattr(self, "parent", None), "thread", None)
        if not callable(thread):
            return True                       # a glue double in a test has no window thread to compare with
        try:
            return QThread.currentThread() == thread()
        except Exception:                     # a deleted C++ object cannot own a widget write anyway
            return False

    def _sync_queue_preview(self) -> None:
        """Mirror the live model's NAMES into the pane's compact queue card - GUI thread only.

        The tab's list is written by the model itself (`RenderQueue.add` appends to its widget); the compact card
        is a second VIEW of that same model, so it mirrors the model's rows rather than reading the tab's painted
        text (no string parsing, no second writer). The mirror is a widget write, so it stays on the GUI thread:
        the render pass calls `refreshQueueRows` from a worker, and the 100 ms tick replays this there.
        """
        if not self._on_gui_thread():
            return
        page = self._general_settings_page()
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        if page is None or queue is None:
            return
        page.set_queue_preview_names([getattr(job, "inputFile", "") for job in queue.getQueue()])

    def refreshQueueRows(self) -> None:
        """Restate the queue after a state change (a tick, a finish): both tables read the model, no row rebuild.

        Both views answer here - the tab's table and the pane's compact card - because this is the one refresh call a
        state change already makes. `update()` on a `RenderQueueTable` restates its rows from the model before it asks
        Qt to repaint (a Button row carries its own text, unlike the painted list it replaced); it is safe from the
        render thread, and the name mirror is not, so `_sync_queue_preview` keeps that on the GUI thread.
        """
        try:
            self.page_handles.queue.renderQueueListWidget.update()
        except Exception:
            pass
        page = self._general_settings_page()
        if page is not None:
            page.refresh_queue_preview_rows()
        self._sync_queue_preview()

    def installQueueMenu(self) -> None:
        """The queue's right-click menu - the replacement for the three buttons the page used to carry.

        Built from the toolkit's own `ContextMenu` (theme surface, keyboard focus, the danger colour on the destructive
        rows). The rows are selected by the list before `customContextMenuRequested` fires, so every action applies to
        the whole selection: remove the picked items, or slide the block up/down; **Properties…** describes the first
        selected row. The entries themselves live in `queue_menu_entries` (module level) because their enabled state
        depends on the selection and on the render lock, and the harness pins exactly the rows the app shows.
        """
        from PySide6.QtWidgets import QSplitter
        from sli_ui_toolkit.widgets import ContextMenu

        widget = self.page_handles.queue.renderQueueListWidget

        def on_action(action_id: str, _data=None) -> None:
            queue = self.parent.renderQueue
            if action_id == "queue.remove":
                queue.removeSelected()
            elif action_id == "queue.up":
                queue.moveSelected("up")
            elif action_id == "queue.down":
                queue.moveSelected("down")
            elif action_id == "queue.clear":
                queue.clear()
            elif action_id == "queue.properties":
                self.openQueueProperties()
            elif action_id == "queue.pause":
                # The SAME pause the transport's play button performs, not a second mechanism: one state machine
                # (`_render_state`) serves both, so the glyph, the status line and the shmbuf cannot disagree.
                if getattr(self, "_render_state", "idle") == "paused":
                    self.resumeRender()
                else:
                    self.pauseRender()
            elif action_id == "queue.cancel":
                if queue_job_status(self.parent.renderQueue) == "rendering":
                    # A running job is cancelled where it runs: the kill the transport's cross does.
                    self.killRenderProcess()
                else:
                    # A pending row that is gone never runs - that IS its cancellation, and it keeps the history clean.
                    self.parent.renderQueue.removeSelected()
            # A menu action mutates the model directly (the tab's list is refreshed by the model itself), so this is
            # the GUI-thread point where the pane's compact card catches up at once instead of on the next tick.
            self.refreshQueueRows()

        def on_context_menu(point) -> None:
            # A FRESH menu per request: the toolkit's popup surface destroys itself when it hides, so reusing one
            # instance raised "Internal C++ object (ContextMenu) already deleted" on the second right-click (measured).
            # NO `surface="popup"`: this was the app's only Qt.Popup, and the reference host's investigation of exactly
            # this symptom ends with one line - "a Qt.Popup whose QWidget parent is the top-level window breaks the
            # window's compositing on this Wayland/XWayland+NVIDIA stack: in-window translucent surfaces (toasts) render
            # opaque black, existing QRhiWidgets slow down" (blinktable docs/dev/investigations/
            # inv-2026-10-06-ql-rhi-menu-first.md, Root cause RESOLVED). The toolkit's default surface is the in-window
            # one, which is what every other menu in that app uses; the popup mode is opt-in and we opted in by accident.
            # Parented to a CONTENT widget that spans the preview - never to the window. Two facts decide this:
            # * the in-window surface clips at its parent, so a menu owned by the 500 px column can never open to the
            #   right over the preview (owner, 2026-12-02: "почему не открывается вправо поверх превью");
            # * a menu whose QWidget parent is the top-level window BREAKS this stack's compositing - framework
            #   investigation `inv-2026-10-06-ql-rhi-menu-first` records the one-frame flash on the first open
            #   (OBS-blind), in-window translucent surfaces going opaque and QRhi canvases slowing down; its fix was
            #   to parent the menu to the CARD instead of `card.window()`, and every other menu in this app family
            #   parents to a content widget. That is also why the owner's symptom is invisible in an OBS capture.
            # The splitter holds the settings column AND the preview, so the menu may leave the column while the
            # parent stays a content widget.
            host = widget
            while host is not None and not isinstance(host, QSplitter):
                host = host.parentWidget()
            if host is not None:
                # ... but NOT the splitter itself: a QSplitter lays out EVERY direct child as a pane, and the menu
                # became one - measured live 2026-12-02: parent=Splitter gave the menu 178x954, the splitter's own
                # height. Its PARENT is the page body, a content widget that spans the preview and manages only what
                # is in its layout - a stray child keeps the geometry it is given.
                host = host.parentWidget()
            menu = ContextMenu(host or widget,
                               entries=queue_menu_entries(self.parent.renderQueue,
                                                          getattr(self, "_render_state", "idle")),
                               on_triggered=on_action)
            # `on_triggered` is constructor state (the toolkit keeps it as `_on_triggered`), so it is passed here and
            # not assigned afterwards - an attribute set after construction would never fire.
            self._queue_menu = menu
            # A NAME for the probe: the menu sets WA_TransparentForMouseEvents on its surface (its rows take the
            # clicks), so `probe_at` cannot see it and every live check of its geometry would be a guess from a
            # screenshot. `state:queueMenu` answers its class, size and parent live instead.
            menu.setObjectName("queueMenu")
            menu.popup_at(widget.mapToGlobal(point))

        widget.customContextMenuRequested.connect(on_context_menu)

    def openQueueProperties(self) -> None:
        """Open the Properties window for the queue's first selected row (nothing selected -> nothing to show).

        The probe runs at open time, on this thread, reading the file (see `queue_properties`): it is two short
        subprocesses with hard timeouts, not a render, so the window can wait for it. A locked queue is fine - this
        path mutates nothing.
        """
        target = queue_properties_target(self.parent.renderQueue)
        if target is None:
            return
        job, row, row_count, selected_count = target
        dialog = QueuePropertiesDialog(
            job,
            row=row,
            row_count=row_count,
            selected_count=selected_count,
            parent=self.parent,
            blocking=False,
        )
        self._queue_properties_dialog = dialog
        dialog.exec()

    def QConnect(self):
        # connect file select buttons
        self.page_handles.general.addToRenderQueueButton.clicked.connect(self.parent.addToRenderQueue)
        self.installQueueMenu()
        self.installQueueRows()
        # The pane follows the INNER tab (owner, 2026-11-24): every switch holds the picture, entering the queue tab
        # shows the remembered queue item (or nothing), leaving it hands the pane back to the render. The queue tab's
        # index is resolved by identity, so inserting a tab cannot make this listen to the wrong page.
        host = self.page_handles.proc.processSettingsContainer
        self._queue_tab_index = host.indexOf(self.page_handles.proc.renderQueueTab)
        host.currentChanged.connect(self._on_inner_tab_changed)
        # A click on a queue row selects it (`TextListWidget`'s own single-click behaviour) and the pane follows.
        self.page_handles.queue.renderQueueListWidget.currentRowChanged.connect(self._on_queue_row_changed)
        self.page_handles.general.inputFileSelectButton.clicked.connect(self.parent.openInputFile)
        self.page_handles.general.batchSelectButton.clicked.connect(self.parent.openBatchFiles)
        self.page_handles.general.inputFileText.textChanged.connect(self.parent.loadVideo)
        # A clip loaded anew ends the finished job's card too (owner, 2026-12-02: the numbers stay "until ... a clip is
        # loaded anew"): they describe the PREVIOUS file, and the pane's own `set_video_info` reset would be re-stated
        # by this glue on the next tick. This is the GUI thread and the event that means "another file".
        self.page_handles.general.inputFileText.textChanged.connect(self._on_input_file_changed)
        self.page_handles.general.outputFileSelectButton.clicked.connect(self.parent.openOutputFolder)
        self.page_handles.general.openOutputFolderButton.clicked.connect(self.openOutputFolderInExplorer)
        # One press handler for the transport (play / pause / resume): it dispatches on `_render_state`, so the button
        # never has to be re-connected when the job changes state (owner, 2026-11-24: one button, the icon follows).
        self.page_handles.proc.startRenderButton.clicked.connect(self._on_transport_pressed)
        # set tile size visible to false by default
        self.page_handles.advanced.tileSizeContainer.setVisible(False)
        # set slo mo container visable to false by default
        
        self.page_handles.advanced.interpolateContainer_2.setVisible(False)
        # connect up tilesize container visiable
        self.page_handles.advanced.tilingCheckBox.stateChanged.connect(self.onTilingSwitch)

        self.page_handles.general.interpolationMultiplierSpinBox.valueChanged.connect(
            self.parent.updateVideoGUIDetails
        )

        self.page_handles.general.upscaleModelComboBox.currentIndexChanged.connect(
            self.parent.updateVideoGUIDetails
        )
        self.page_handles.general.upscaleScaleSpinBox.valueChanged.connect(
            self.parent.updateVideoGUIDetails
        )
        self.page_handles.general.interpolateModelComboBox.currentIndexChanged.connect(
            self.parent.updateVideoGUIDetails
        )
        self.page_handles.general.decompressModelComboBox.currentIndexChanged.connect(
            self.parent.updateVideoGUIDetails
        )
        self.page_handles.general.interpolateCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)
        self.page_handles.general.upscaleCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)
        self.page_handles.general.deblurCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)
        self.page_handles.general.denoiseCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)
        self.page_handles.general.decompressCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)   
        self.page_handles.general.sloMoModeCheckBox.clicked.connect(self.parent.updateVideoGUIDetails)  
        self.page_handles.general.backendComboBox.currentIndexChanged.connect(
            lambda: self.populateModels(self.page_handles.general.backendComboBox.currentText())
        )
        # No width is driven from the encoder command's text: the field belongs to its row and scrolls its own text
        # (`src/ui/pages/tab_6.py`). Sizing it to `fontMetrics().horizontalAdvance(text)` gave it a ~900 px width in a
        # ~480 px column, so it was painted outside the page and over the preview pane (owner, 2026-11-24; the gate is
        # `harness/tests/test_page_overflow.py`).
        # connect up pausing
        self._set_render_controls("idle")
        self.page_handles.proc.killRenderButton.clicked.connect(self.killRenderProcess)
        # The preview's own transport: it stands PAUSED until this is pressed (owner, 2026-11-23), and the toggle's
        # checked state is the truth for both owners of the pane (the live tail and the finished-file decoder).
        # `toggled(bool)` rather than `clicked()`: the handler then receives the state the user asked for instead of
        # reading it back out of the widget - a read-back depends on when the toolkit lands its own toggle, and one
        # early run showed a click that left the button checked with nothing moved (2026-11-23, not reproduced after
        # the switch, and the state can no longer disagree with the signal that carries it).
        self.page_handles.proc.previewPauseButton.toggled.connect(self._on_preview_pause_toggled)
        # The new transport (plan-rve-preview-controls-frame-path-2026-11-25, layout E): the floating tools over the
        # picture and the transport in the letterbox replace the painted strip and the page's one pause button.
        self._install_preview_controls()
        self._sync_preview_transport()

    #: Which render button each state leaves USABLE. Visibility never changes (owner, 2026-11-24: "show the cancel
    #: button always, just inactive while nothing runs") - hiding a button made the row either re-flow at the press or
    #: reserve its box as an empty gap, and a disabled button avoids both while still reading as unavailable.
    RENDER_CONTROLS = {
        "idle": {"transport": True, "kill": False},
        "running": {"transport": True, "kill": True},
        "paused": {"transport": True, "kill": True},
    }

    def _set_render_controls(self, state: str) -> None:
        """Apply `state`: the transport stays usable and its glyph follows, the cancel follows the job.

        One button carries play, pause and resume (owner, 2026-11-24: "join the pause and play buttons - just change the
        icon"). Checked means "a job is running", i.e. the pause glyph; the press is dispatched by `_render_state`, not
        by the toggle value, because a toggle flips before the handler runs.
        """
        proc = self.page_handles.proc
        wanted = self.RENDER_CONTROLS[state]
        proc.onRenderButtonsContiainer.setEnabled(True)
        for name, widget in (("transport", proc.startRenderButton), ("kill", proc.killRenderButton)):
            widget.setVisible(True)
            widget.setEnabled(bool(wanted[name]))
        self._render_state = state
        # `setChecked` emits `toggled`; the guard keeps our own state write out of the dispatcher.
        self._applying_controls = True
        try:
            proc.startRenderButton.setChecked(state == "running")
        finally:
            self._applying_controls = False

    def _on_transport_pressed(self) -> None:
        """The one press handler: dispatch on the state the glue is in, never on the glyph.

        The button is a toggle, so the press flips it BEFORE this runs. A start that does not happen (no file picked,
        the overwrite dialog cancelled, a backend missing) would then leave the glyph on "pause" with nothing running -
        measured live 2026-11-24 on a fresh instance. The state is re-asserted in `finally`, which is the same single
        writer every other transition uses.
        """
        if getattr(self, "_applying_controls", False):
            return
        state = getattr(self, "_render_state", "idle")
        try:
            if state == "running":
                self.pauseRender()
            elif state == "paused":
                self.resumeRender()
            else:
                self.parent.startRender()
        finally:
            self._set_render_controls(getattr(self, "_render_state", "idle"))

    @staticmethod
    def _is_backend_reason(line: str) -> bool:
        """Whether a backend line names the REASON, not just a symptom (a traceback, ffmpeg's summary, a broken pipe).

        The popup shows one of these when the job has one; the weaker `_is_backend_error` line is only the fallback, so
        a message ends with `FFmpeg failed to render the video.` rather than with `[out#0/rawvideo @ ...] Error muxing a
        packet` - which is what the owner saw cut off in the first live proof (2026-11-27).
        """
        text = str(line or "")
        for marker in ("RENDER FAILED", "FFmpeg failed", "Traceback", "[Errno", "Broken pipe"):
            if marker in text:
                return True
        return False

    @staticmethod
    def _is_backend_error(line: str) -> bool:
        """Whether a backend line names a FAILURE (the reader keeps the last one as the job's reason).

        Only lines that carry a cause qualify: ffmpeg's `Error ...`, a Python `Traceback` / `[Errno 32]`,
        `Traceback (most recent call last)`. The per-frame chatter never matches, so keeping the last one costs nothing
        and does not push the failure out of the job's memory.
        """
        text = str(line or "").strip()
        if not text:
            return False
        if "loglevel" in text or text.startswith("BACKEND: CLI Arguments"):
            # The command line echoes `-loglevel error` and every argument: it is not a failure, and it would
            # otherwise be the "reason" for a job that never printed one.
            return False
        for marker in ("Traceback", "[Errno", "Broken pipe", "FAILED", "failed", "Error", "error"):
            if marker in text:
                return True
        return False

    def killRenderProcess(self):
        try:  # kills  render process if necessary
            self.userKilled = True
            self.renderProcess.terminate()
        except AttributeError:
            log("No render process!")

    def pauseRender(self):
        # No paused buffer means no job to pause: a press after a failed render used to raise AttributeError inside the
        # slot and leave the transport dead (measured live 2026-11-27). A refusal to pause is not a crash.
        shmbuf = getattr(getattr(self, "pausedSharedMemory", None), "buf", None)
        if shmbuf is None:
            log("pause ignored: no render is paused-able (no paused buffer)")
            return
        shmbuf[0] = 1  # 1 = True
        self._set_render_controls("paused")
        self.setStatus("Paused")

    def resumeRender(self):
        shmbuf = getattr(getattr(self, "pausedSharedMemory", None), "buf", None)
        if shmbuf is None:
            log("resume ignored: no paused buffer")
            return
        shmbuf[0] = 0  # 0 = False
        from time import monotonic

        self._render_started_mono = monotonic()
        self.setStatus("Preparing")
        self._set_render_controls("running")

    def startGUIUpdate(self):
        """Start the page's 100 ms clock - a GUI-thread clock, which is not obvious from the connection (plan P6).

        `ProcessTab` is not a `QObject`, so `tick.connect(self.updateProcessTab)` binds a plain callable: there is no
        receiver object whose thread affinity Qt could read from the page, so the connection is resolved by the proxy
        PySide builds for that callable - and that proxy's delivery lands on the thread that owns the `QApplication`,
        never on the emitting thread and not on the connecting one (measured both ways). Measured on this host, PySide6
        6.12.0 / Qt 6.12.0, in this repo's own shape (`UpdateGUIThread` emitting from its `run()`, a thread with no event
        loop of its own): no call happens at emit time, and every call lands on the GUI thread at `TICK_SECONDS`. So the
        whole body (labels, console, the two painters, `_tick_press_deadline`) already runs on the GUI thread, and a slow
        tick starves the GUI event loop rather than the tick thread (that is the 2026-11-22 freeze `syncRenderConsole`
        was written for).

        The contract is pinned by `harness/tests/test_preview_state_tick.py::test_the_tick_body_runs_on_the_gui_thread`
        (real thread, real `updateProcessTab`, both hooks recording `threading.get_ident()`). It is why the page may touch
        widgets from `updateProcessTab` at all; re-measure it before moving the tick, since P6 lands last behind it.
        """
        self.workerThread = UpdateGUIThread(parent=self)
        self.workerThread.tick.connect(self.updateProcessTab)
        self.workerThread.finished.connect(self.guiChangesOnRenderCompletion)
        self.workerThread.finished.connect(self.workerThread.deleteLater)
        self.workerThread.finished.connect(self.workerThread.quit)
        self.workerThread.finished.connect(
            self.workerThread.wait
        )  # need quit and wait to allow process to exit safely
        self.workerThread.start()

    def splitListIntoStringWithNewLines(self, string_list: list[str]):
        # Join the strings with newline characters
        return "\n".join(string_list)
        # Set the text to the QTextEdit

    def questionToOverride(self):
        from src.ui.dialogs.toolkit_dialogs import confirm

        return confirm(self.parent, OVERWRITE_QUESTION)

    def askForOverwrite(self, outputPath):
        """The person's path: ask the modal when the output exists, and stop the render when they say no.

        The question is `would_ask_for_overwrite`'s subject - the same predicate a control verb asks instead of
        opening this modal (`capture_server.start_render_job`). Asking the predicate here is what makes the two
        answers agree by construction rather than by two copies of `os.path.isfile`.

        A "No" does NOTHING: the question is asked before any state change (the window asks first, `run` asks first
        for a direct caller), so the old `onRenderCompletion()` + `guiChangesOnRenderCompletion()` pair - which existed
        to undo the page lock and the transport's "running" that had already been applied - has no work left. Owner,
        2026-11-28: "ещё лучше сам путь изменить - убрать лишние вызовы на случай No или же Yes".
        """
        if would_ask_for_overwrite(outputPath):
            self.isOverwrite = self.questionToOverride()
            return bool(self.isOverwrite)
        return True

    def checkForOverwrite(self, renderQueue: RenderQueue):
        for renderOptions in renderQueue.getQueue():
            if not self.askForOverwrite(renderOptions.outputPath):
                return False
        return True

    def run(
        self,
        renderQueue: RenderQueue,
        *,
        confirm_overwrite: bool = True,
    ):
        """Run the queue. `confirm_overwrite=False` means the caller already asked the person.

        The window asks BEFORE it touches the page (`startRender`), so the modal no longer arrives after the UI has
        switched to "rendering"; this flag keeps the direct callers (and the tests) on the old single-call contract.
        """
        # THE QUESTION FIRST, for every caller: nothing below this line may run before the person has said yes. It
        # used to sit after the transport was switched to "running" and the pane's playback was stopped, so a "No" had
        # to undo a state nobody had asked for (and the window's own path had already disabled the page).
        if confirm_overwrite and not self.checkForOverwrite(renderQueue):
            return

        # OWNER (2026-12-02): a queue render opens on the Render Queue tab. It sits AFTER the question - a "No" leaves
        # the window exactly as it was, tab included - and BEFORE any state change, so the list is the first thing the
        # start shows. A preview render and a row added are not this path (`_open_render_queue_tab_on_start`).
        self._open_render_queue_tab_on_start(renderQueue)

        self.return_codes = [] # reset return codes
        self.userKilled = False # reset userkilled
        #: One sentence per FAILED job, built where the job dies (`describe_exit`), so the popup at the end of the pass
        #: can say WHAT happened instead of "check the logs" (owner, 2026-11-27: a render killed by the system's memory
        #: killer read as a plain "Rendering failed").
        self._render_failures = []
        #: The backend's own last word for the job in flight: its `RENDER FAILED` summary or the last error line it
        #: printed. Reset per job.
        self._backend_last_error = ""
        #: The strongest of those lines (the one that names a CAUSE), preferred for the failure sentence.
        self._backend_reason = ""
        # The previous job's picture must not keep playing into this one's pane: a finished preview left a file
        # decoder running, and its frames would land on top of the live render (and onto the transport's state).
        self._stop_preview_playback()
        self._stop_live_tail()
        # A playback the queue tab set aside belongs to the job that finished, not to this one: the job's own end
        # (`job.on_job_finished`) decides what the pane shows next.
        self._queue_pane_released_playback = None
        # A render is an owner of the pane from its first thumbnail, so the transport must say so now rather than
        # keep a state left over from the previous job (an enabled button that holds nothing is the trap this closes).
        self._sync_preview_transport()
        # gui changes
        # A new render REPLACES the finished job's card (owner, 2026-12-02: the numbers stay "until another render
        # starts"), and it starts this pass's clock at zero frames - see `_start_run_card`.
        self._start_run_card()
        self.setStatus("Preparing")
        self._set_render_controls("running")

        self.startDiscordRPC()
        self.settings.readSettings()

        # The pane's block must exist before the first backend does: the renderer only attaches and publishes into
        # what the GUI sized, so allocating after `Popen` would lose the first frames (and `wanted` would be a byte in
        # a block nobody owns). This runs on the GUI thread, where the pane's size and the reader's signal belong.
        # A preview render leaves `wanted` at 0 - its tail owns the pane - but the flags go on every job.
        self._prepare_display_state()

        # A START is a still (owner, 2026-12-02 and 2026-12-03: no autoplay). The hold is GUI state and is applied
        # HERE, before the worker exists, so no streaming frame can paint into the gap; the worker's start-hold (below)
        # only fills in the frame-0 loan, which needs the process it has just started.
        self._preview_paused = True
        self._preview_playhead = 0.0

        self.startGUIUpdate()
        writeThread = Thread(target=lambda: self.renderToPipeThread(renderQueue))
        writeThread.start()

    def startDiscordRPC(self):
        if self.settings.settings["discord_rich_presence"] == "True":
            try:
                self.discordRPC = DiscordRPC()
                self.discordRPC.start_discordRPC()
            except Exception:
                pass

    def createPausedSharedMemory(self):
        """The one-byte paused flag the backend polls - created here, removed by `closePausedSharedMemory`.

        `track=False` on purpose. With the default the segment is registered with `multiprocessing`'s resource tracker,
        whose at-exit sweep then prints two warnings the owner saw on quit (2026-11-22): "1 leaked shared_memory
        objects to clean up" and "No such file or directory: '//paused_state<pid>'" - CPython's `unlink` raises before
        it unregisters, so a segment removed from another path (or by a previous run's cleanup) stays registered and is
        reported as leaked. The name carries the pid, nothing else can own it, and this object releases it explicitly:
        at the end of a render and in the window's close handler.
        """
        self.pausedSharedMemory = shared_flag.create(PAUSED_STATE_SHARED_MEMORY_ID)
        shared_flag.register(lambda: getattr(self, "pausedSharedMemory", None))

    def closePausedSharedMemory(self):
        """Release the paused flag; safe to call twice, and safe when nothing was rendered."""
        shm = getattr(self, "pausedSharedMemory", None)
        self.pausedSharedMemory = None
        shared_flag.release(shm)

    # -- the export pane's display channel ----------------------------------------------------------

    def _pane_display_box(self) -> tuple[int, int]:
        """The box the block is sized for: the pane's own device pixels, or the probe's constant.

        The writer fits every frame into this box with the aspect kept (`DisplayStager.fit_box`), so the picture is
        never stretched - a wrong box only letterboxes. Device pixels are cheap to read here (one `QWidget` call on the
        GUI thread) and they are what makes the pane's own picture sharp instead of a scaled constant.
        """
        pane = getattr(self.page_handles.proc, "previewLabel", None)
        try:
            width = int(pane.width())
            height = int(pane.height())
            ratio = float(pane.devicePixelRatioF()) if hasattr(pane, "devicePixelRatioF") else 1.0
            width, height = int(width * ratio), int(height * ratio)
        except Exception:
            return DEFAULT_DISPLAY_BOX
        if width < 32 or height < 18:
            # Not laid out yet (a page built but never shown): the probe's box is the honest stand-in.
            return DEFAULT_DISPLAY_BOX
        # RGB888 rows are happy at any width, but even dimensions keep the two slots and the strip geometry stable.
        return width - (width & 1), height - (height & 1)

    def _display_allocation_box(self) -> tuple[int, int]:
        """The box the block is ALLOCATED for: a maximum the pane may grow into without a reallocation.

        The pane announces its real size separately (`DisplayBoxWriter`); this is only how much memory is reserved. The
        screen's device pixels are the honest ceiling - the window can be maximised - capped so a preview cannot reserve
        a 4K pair of slots for a 400 px pane, and floored at the pane's own current box.
        """
        pane_box = self._pane_display_box()
        width, height = pane_box
        try:
            from PySide6.QtGui import QGuiApplication

            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                geometry = screen.availableGeometry()
                ratio = float(screen.devicePixelRatio() or 1.0)
                width = max(width, int(geometry.width() * ratio))
                height = max(height, int(geometry.height() * ratio))
        except Exception:
            pass
        width = min(width, 2560)
        height = min(height, 1440)
        return max(2, width) & ~1, max(2, height) & ~1

    def _prepare_display_state(self) -> None:
        """Allocate the pane's frame block (and the seek block) before the backend starts - GUI thread only.

        The GUI is the owner: the renderer attaches to this name and never creates it, so a render started without a
        window (or after it closed) pays nothing. One block per render pass; `_close_display_state` releases it.
        """
        self._close_display_state()
        # The block is allocated for a MAXIMUM and the pane announces its real box through the record; a resize inside
        # the maximum then needs no reallocation (see `_display_allocation_box`).
        box = self._display_allocation_box()
        self._display_box = box
        # A new pass starts at generation 0 of a fresh record, whatever the last render left in the readouts.
        self._status_generation = None
        #: The COMPARE's block: the renderer publishes the source picture of each composited frame into it, so `sbs` and
        #: `split` need no second decode of the input. Allocated with the display block (same box, same lifetime), and an
        #: unattached one is simply absent - every reader then falls back to its own decoder.
        self._source_feed = None
        try:
            source_feed = DisplayReader(SOURCE_STATE_SHARED_MEMORY_ID, box=box)
            if source_feed.attached:
                source_feed.display_frame.connect(self._on_source_feed_frame)
                self._source_feed = source_feed
            else:
                source_feed.release()
        except Exception as exc:
            log(f"source: the compare's block is not usable ({exc}); compare modes decode their own half")
            self._source_feed = None
        try:
            reader = DisplayReader(
                DISPLAY_STATE_SHARED_MEMORY_ID,
                box=box,
                seek_name=SEEK_STATE_SHARED_MEMORY_ID,
            )
        except Exception as exc:  # a pane that cannot allocate must not take the export down
            log(f"display: cannot allocate the pane's block ({exc}); the export runs without it")
            self._display = None
            self._feed = None
            return
        # The pane's own box, announced through its own record: the writer fits into it and answers with what the
        # allocated block really holds. Created with the state so the FIRST frame is already the right size.
        try:
            from .video.channel import DisplayBoxWriter

            self._display_box_writer = DisplayBoxWriter(DISPLAY_BOX_SHARED_MEMORY_ID)
            if self._display_box_writer.attached:
                pane_box = self._pane_display_box()
                self._display_box_writer.announce(*pane_box)
                self._announced_box = pane_box
            else:
                self._announced_box = None
        except Exception as exc:
            log(f"display: the announced-box record is not usable ({exc}); the block keeps its allocation size")
            self._display_box_writer = None
            self._announced_box = None
        if not reader.attached:
            log("display: the pane's block is not usable; the export runs without it")
            reader.release()
            self._display = None
            self._feed = None
            return
        # The chain over that block: it decides what the newest picture is, reads its identity off the reader at the
        # moment it is accepted, counts the pictures it replaces, and writes the seek request. The pane paints from
        # `picture_changed`, so nothing has to re-derive "which frame is this" mid-paint any more.
        feed = PreviewFeed(
            DISPLAY_STATE_SHARED_MEMORY_ID,
            box=box,
            seek_name=SEEK_STATE_SHARED_MEMORY_ID,
            reader=reader,
        )
        if not feed.attach():  # the block is usable (checked above), so this only fails on a broken reader
            log("display: the pane's feed cannot take the block; the export runs without it")
            feed.detach()
            self._display = None
            self._feed = None
            return
        feed.picture_changed.connect(self._on_display_frame)
        self._display = reader
        self._feed = feed
        # The strip and the compare need their signals for an export too: without this only a preview ever wire them,
        # and a strip press during an export reached nothing (the seek then had two routes, neither connected).
        self._wire_preview_strip()
        # An export's feed renders any frame on demand, so the strip may seek the whole timeline instead of only the
        # produced band (measured live, 2026-11-24: a 30 % drag during a 7.5 %-produced export did nothing). Nothing is
        # pushed to the pane: the reach is derived from the owner on the next state push (`_preview_seek_ceiling`).
        log(f"display: block {DISPLAY_STATE_SHARED_MEMORY_ID} at {box[0]}x{box[1]}, "
            f"seek {SEEK_STATE_SHARED_MEMORY_ID}, status {STATUS_STATE_SHARED_MEMORY_ID}")

    def _close_display_state(self) -> None:
        """Release the frame, seek, announced-box and compare blocks; safe twice, and safe when nothing was prepared."""
        source_feed = getattr(self, "_source_feed", None)
        self._source_feed = None
        register = getattr(self, "_source_register", None)
        if register is not None:
            # The block's pictures belong to this render pass: once it closes they are not answers for anything.
            register.drop_origin("block")
        if source_feed is not None:
            try:
                source_feed.release()
            except Exception:
                pass
        announcer = getattr(self, "_display_box_writer", None)
        self._display_box_writer = None
        self._announced_box = None
        if announcer is not None:
            try:
                announcer.release()
            except Exception:
                pass
        feed = getattr(self, "_feed", None)
        reader = getattr(self, "_display", None)
        self._feed = None
        self._display = None
        if feed is not None:
            try:
                feed.detach()           # releases the reader's two blocks
            except Exception:
                pass
        elif reader is not None:
            # A tab a test wired by hand (or one whose feed never attached): the reader is still the block's owner.
            try:
                reader.release()
            except Exception:
                pass
        # Whoever owns the pane next (a tail, a finished file) decides its own reach: the feed's ceiling must not
        # outlive the feed, or a live tail would accept seeks into frames nobody has written. That reach is derived
        # from the owner on the next state push (`_preview_seek_ceiling`), not pushed to the pane.

    def _display_pane_shown(self) -> bool:
        """Whether the pane is on screen - the one WIDGET read that is not the owner's.

        `owner.may_want` is "the transport wants a frame"; this is "somebody is there to see it". The two are ANDed
        where the request byte is written (`_update_display_wanted`, `_tick_display`): a hidden pane must cost the
        renderer nothing, and a widget call may not live in a Qt-free decision.
        """
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        try:
            return bool(pane.isVisible())
        except Exception:
            return True

    def _display_chain(self):
        """The object that carries the picture and the seek request: the feed when there is one, else the reader.

        Both answer the same calls (`attached`, `set_wanted`, `poll`, `status`), which is why one expression is enough:
        the feed composes the reader, and a tab wired by hand (a test stub) has the reader alone.
        """
        return getattr(self, "_feed", None) or getattr(self, "_display", None)

    def _update_display_wanted(self) -> None:
        """Re-assert the request byte after anything that changes the answer (pause, job start, page hide).

        The answer is the owner's (`may_want`: paints, the transport is not holding, a render is alive) ANDed with the
        one widget fact it may not carry (the pane is on screen).
        """
        display = self._display_chain()
        if display is None or not display.attached:
            return
        display.set_wanted(_owner_of(self).may_want and self._display_pane_shown())

    #: The phases whose word the pane takes from the render-status block. Idle/Done are the pane's own
    #: transitions (the job's completion path sets them); taking them from the slot would announce "Idle"
    #: while the process is still flushing.
    _SLOT_STATUS_PHASES = (PHASE_PREPARING, PHASE_BUILDING_ENGINE, PHASE_RENDERING,
                           PHASE_FINALISING, PHASE_PAUSED, PHASE_FAILED)

    def _sync_render_status(self) -> None:
        """Take FPS/ETA/frame count/status from the render-status slot, not from the backend's prose.

        The block is written once per rendered frame and on every phase change, so it is fresher than the
        twice-a-second log line it replaces. An unchanged `generation` is a no-op - that is what keeps the
        pane's own Paused/Failed/Idle from being overwritten by a record that has not moved since. A torn
        record answers `None` and the previous readouts stay on screen.
        """
        display = self._display_chain()
        if display is None:
            return
        getter = getattr(display, "status", None)
        if not callable(getter):
            return
        try:
            status = getter()
        except Exception:
            return
        if not status:
            return
        generation = status.get("generation")
        if generation is None or generation == getattr(self, "_status_generation", None):
            return
        self._status_generation = generation
        frames = status.get("frames_rendered")
        if isinstance(frames, int) and frames >= 0:
            self.currentFrame = frames
        fps = status.get("fps")
        try:
            fps = float(fps or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        self.fps_value = max(0.0, fps)
        if fps > 0:
            self.fps = int(round(fps))
        eta = status.get("eta_seconds")
        if eta is not None and float(eta) >= 0:
            self.eta = format_eta(eta)
        phase = status.get("phase")
        if phase in self._SLOT_STATUS_PHASES:
            name = PHASE_NAMES.get(phase)
            if name is not None:
                self.setStatus(name)

    def _announce_pane_box(self) -> None:
        """Publish a new pane box when it changed; one call per tick, no signal plumbing.

        The pane is a widget and knows nothing about shared memory; the tab reads its box on the clock it already runs.
        A miss of one tick is 100 ms of the old size, which is the same latency the picture itself has.
        """
        writer = getattr(self, "_display_box_writer", None)
        if writer is None or not getattr(writer, "attached", False):
            return
        box = self._pane_display_box()
        if box == getattr(self, "_announced_box", None):
            return
        generation = writer.announce(*box)
        self._announced_box = box
        log(f"display: pane box {box[0]}x{box[1]} announced (generation {generation})")

    #: The picture clock, in ms. `updateProcessTab` is the page's 100 ms READOUT tick; the export pane's feed used to ride
    #: it, which capped the preview at 10 pictures a second during a render no matter how fast the model was (measured
    #: 2026-11-26: paints at exactly 100 ms while the render produced ~29 fps of content). The picture path is cheap - one
    #: `poll` that takes at most one new picture, plus a pool lookup - so it gets a clock of its own. 33 ms is ~30 Hz: the
    #: panel cannot show more, and the reader keeps only the newest picture anyway.
    PICTURE_TICK_MS = 33

    def _ensure_picture_timer(self) -> None:
        """Create the picture clock once, on the GUI thread (`updateProcessTab` runs there - see `startGUIUpdate`)."""
        if getattr(self, "_picture_timer", None) is not None:
            return
        from PySide6.QtCore import QTimer

        timer = QTimer()
        timer.setInterval(self.PICTURE_TICK_MS)
        timer.timeout.connect(self._picture_tick)
        timer.start()
        self._picture_timer = timer

    def _picture_tick(self) -> None:
        """The PICTURE path's own clock: the export's feed and the compare's standing original."""
        self._tick_display()
        self._tick_source_feed()
        self._tick_second_surface()
        self._compare_fill_report()

    def _compare_fill_report(self) -> None:
        """One line per second of the compare's supply: asks, frames that came back, and what the register holds.

        The pair's own counters say the halves disagree; they cannot say whether the source was never ASKED or asked and
        never answered. This is that line, and it is how a frozen register (asks climbing, arrivals flat) is told apart
        from a clock that picks the wrong frame. `held` is the whole register; `held_newest` is filtered to the result's
        generation, so a dash means "nothing from this generation", not "the register is empty".
        """
        stats = getattr(self, "_compare_fill_stats", None)
        if stats is None:
            stats = self._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": time.monotonic()}
        now = time.monotonic()
        if now - float(stats["at"]) < 1.0:
            return
        stats["at"] = now
        register = getattr(self, "_source_register", None)
        held = len(register) if register is not None else 0
        by_origin = register.counts() if register is not None else {}
        try:
            ph = round(float(self._compare_playhead()), 3)
        except Exception:
            ph = "-"
        newest = None
        if register is not None:
            # Generation-FILTERED on purpose (only a picture from this result's generation can answer the pane), so the
            # field is `held_newest`: `held=24 held_newest=-` means "24 pictures, none of them this generation", not an
            # empty register. `held` is the WHOLE register (both producers, capacity 32, no time window) - the old
            # `pool=` meant decoder frames in a +-0.5 s window before 6c8f54b8, so a note written then cannot be quoted
            # against today's number (telemetry audit 2026-11-27, 5.7).
            newest = register.newest_moment(generation=int(getattr(self, "_result_generation", 0)))
            newest = "-" if newest is None else round(float(newest), 3)
        telemetry.event("compare fill", asks=stats["asks"], arrivals=stats["arrivals"], held=held,
                        held_block=by_origin.get("block", 0), held_decoder=by_origin.get("decoder", 0),
                        playhead=ph, held_newest=newest, target=stats.get("target"), span=stats.get("span"))
        stats["asks"] = 0
        stats["arrivals"] = 0

    def _compare_fill_note_arrival(self) -> None:
        """Count one decoder picture that came back.

        The fill line exists to tell "never asked" from "asked and never answered", so the counter must be written
        where a picture actually arrives. It was deleted in the compare-seam refactor while the line kept printing it,
        and every run then read as a frozen pool (`asks` climbing, `arrivals` a permanent 0) - including runs where the
        source half was painting correctly (owner's log, 2026-11-27). A counter nobody writes is worse than none.
        """
        stats = getattr(self, "_compare_fill_stats", None)
        if stats is None:
            stats = self._compare_fill_stats = {"asks": 0, "arrivals": 0, "at": time.monotonic()}
        stats["arrivals"] = int(stats.get("arrivals", 0)) + 1

    def _tick_source_feed(self) -> None:
        """Ask the renderer for the compare's picture, but only in a compare mode with the pane on screen.

        One byte of request and one `poll` per picture tick while `sbs`/`split` is up; nothing at all otherwise, which is
        the whole cost of the block when nobody compares. The picture arrives with the renderer's own media time, i.e.
        the SAME time as the composited frame it belongs to - the two halves are one moment by construction.
        """
        feed = getattr(self, "_source_feed", None)
        if feed is None or not getattr(feed, "attached", False):
            return
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        mode = getattr(pane, "view_mode", None)
        comparing = False
        if callable(mode):
            try:
                comparing = mode() in ("sbs", "split")
            except Exception:
                comparing = False
        try:
            visible = bool(pane.isVisible()) if pane is not None else False
        except Exception:
            visible = True
        wanted = bool(comparing and visible)
        feed.set_wanted(wanted)
        if wanted:
            feed.poll()

    def _on_source_feed_frame(self, image) -> None:
        """The renderer's own source picture for the composited frame it just published: OFFER, never write the pane.

        The block names the picture with the RENDERER's media time (the input frame's own PTS), while the pane's clock
        is the TAIL's content time (the output file's start subtracted). The source is moved onto the pane's clock here,
        with the same origin the tail subtracts, so both producers name the same moments.

        Whether this picture is the PANE's own moment is no longer decided here. The register answers it by identity:
        a picture of the render head is held and answerable, but `picture_for(pane moment)` will not return it - and an
        old block offer cannot make the decoder stand down either (`owner_of` is derived from what is held, not from a
        timestamp).
        """
        feed = getattr(self, "_source_feed", None)
        if feed is None or image is None:
            return
        named = getattr(feed, "media_time", None)
        if named is None:
            return
        tail = getattr(self, "_live_tail", None)
        origin = getattr(tail, "media_origin", None) if tail is not None else None
        try:
            if origin is not None:
                named = float(named) - float(origin)
        except Exception:
            pass
        register = getattr(self, "_source_register", None)
        if register is None:
            return
        register.offer(float(named), image, "block",
                       generation=int(getattr(self, "_result_generation", 0)))
        self._drain_register_trace(register)
        self._sync_compare_source()

    def _drain_register_trace(self, register) -> None:
        """Log the register's level-2 trace (offers, evictions) through the pane's telemetry.

        The register is Qt-free and records strings; this is the only place they become log lines. Without it a missing
        key at the lookup instant is unattributable: the decoder's offers are logged (`compare put`), the source feed's
        are not, and an eviction says nothing at all (2026-11-27).
        """
        try:
            from .video import telemetry

            if telemetry.level() < 2:
                return
            register.trace(True)
            for event in register.take_trace():
                telemetry.event("compare register", what=event)
        except Exception:
            pass

    def _tick_display(self) -> None:
        """One 100 ms tick of the export feed: ask, read at most one new `seq`, paint (GUI thread)."""
        self._announce_pane_box()
        display = self._display_chain()
        if display is None or not display.attached:
            return
        wanted = _owner_of(self).may_want and self._display_pane_shown()
        if not wanted:
            # A held start whose FIRST write never went out (the reader was not attached yet right after `Popen`)
            # has `pending` False, so the owner answers `may_want` False - but the loan is exactly the request that
            # has to be written. The renewal asks at most three times and sets the chain's own wanted byte when it
            # succeeds; until then there is nothing to poll.
            self._renew_start_loan()
            return
        display.set_wanted(wanted)
        # The held pane's one-frame loan is re-asked here while nothing answers it: the ask written at the start of a
        # render is the renderer's baseline (see `_renew_start_loan`), and without the retry the pane stays empty.
        self._renew_start_loan()
        display.poll()          # the feed emits `picture_changed` only when the sequence moved

    def _on_display_frame(self, image=None) -> None:
        """The renderer's composited frame for the pane (one picture, one painter).

        The owner decides whether the feed may paint at all (`may_paint`): an export's feed does whenever the block is
        usable, a preview's tail is that pane's painter - except the ONE frame a strip press asked for, which the owner
        admits while `_display_seek_pending` is set. While the transport holds a frame, display frames are dropped too
        and the picture stays. The progress is republished with every fresh frame because the strip's produced band is
        the render's own counters, not the picture's timestamp.

        The two checks that follow are about THIS picture, not about the pane, so they stay here: a held pane paints
        only when it asked for one frame, and a pending seek paints only the picture that ANSWERS it (its generation,
        see `_picture_answers_seek`).

        `image` is passed only by a caller that already holds the picture (a test's stub reader emitting its own
        signal); the feed's `picture_changed` carries nothing, so the feed is where the picture and its identity are
        read from.
        """
        feed = getattr(self, "_feed", None)
        if image is None and feed is not None:
            image = feed.image()
        if image is None:
            return                      # no picture arrived: no FrameArrived for the shadow either
        self._shadow_frame_admitted = False
        sink = getattr(self, "_sink", None)
        if sink is not None:
            if not sink.accepts(FEED):
                _shadow_frame(self, FEED)
                return
        elif not _owner_of(self).may_paint:
            _shadow_frame(self, FEED)
            return
        holding = bool(getattr(self, "_preview_paused", True))
        pending = bool(getattr(self, "_display_seek_pending", False))
        # A HELD pane paints nothing the feed streams: the picture stands where the press left it. The gate applies to
        # BOTH job kinds - an export's pane is a still at 0 after the start (owner, 2026-12-02: "не включать
        # автоматическое воспроизведение. Просто сик на 0 секунде"), and a preview's tail is its painter anyway. What
        # may paint through this route while held is exactly the ONE frame a press asked for (`pending`).
        if holding and not pending:
            _shadow_frame(self, FEED)
            return
        if pending and not self._picture_answers_seek():
            # A seek is pending and this is not its answer: paint NOTHING. A held pane waits for one picture, and
            # showing the in-flight streaming frame first is the flash this gate exists to stop - measured live
            # (2026-11-24): a press at 1.888 s painted the streaming frame at 4.046 s, then the answer at 1.888 s.
            # The request byte stays 1, so the answer still arrives - and the log names the picture it refused, once
            # per press, because "the pane painted something else than my press" has to be readable afterwards.
            ticket = getattr(self, "_press", None)
            if ticket is not None and ticket.open:
                feed_named = getattr(self, "_feed", None)
                if feed_named is not None and callable(getattr(feed_named, "shown", None)):
                    named = feed_named.shown()
                    ticket.note_stream(seq=named[1] if named else None,
                                       media_time=feed_named.shown_time(),
                                       landed_gen=self._picture_seek_answer())
                else:
                    reader_named = getattr(self, "_display", None)
                    ticket.note_stream(seq=getattr(reader_named, "seq", None),
                                       media_time=getattr(reader_named, "media_time", None),
                                       landed_gen=self._picture_seek_answer())
            _shadow_frame(self, FEED)
            return
        pane = self.page_handles.proc.previewLabel
        if hasattr(pane, "set_frame"):
            # Only the seek's clock is closed here: the FRAME itself is counted by the pane (`set_frame`), because this
            # function and the panel would otherwise count the same picture twice (measured 2026-11-24: `frames=2`
            # for one frame on screen).
            pressed_at = getattr(self, "_seek_pressed_at", None)
            # The display channel's own sequence is the identity of a composited picture: the renderer's frame counter
            # is a different fact (it is what the log used to print, and it named frames the pane was not showing).
            # The feed read that identity when it accepted this picture, so a repaint cannot pair a picture with the
            # counter of the one that replaced it.
            if feed is not None and callable(getattr(feed, "shown", None)):
                named = feed.shown()
                seq = named[1] if named else None
                media_time = feed.shown_time()
            else:
                # A tab wired by hand (a test's stub reader): the reader still carries the two attributes.
                reader = getattr(self, "_display", None)
                seq = getattr(reader, "seq", None)
                media_time = getattr(reader, "media_time", None)
            _pane_result(self, pane, media_time, image, source=FEED, seq=seq)
            # ONE publication, two halves (plan P4b): when the renderer sent the input frame it composited, this
            # picture's source half comes from THAT picture - no register lookup, no second decode, no asking the
            # source decoder for a moment the renderer has just handed over. The presentation rules (the pane's own
            # moment, a GAP instead of a neighbour, nothing at all while the poster is up) are `present`'s, and a
            # publication without an original (a forced seek frame, an old writer) falls through to today's path.
            source_picture, source_index = _publication_pair(feed)
            paired = False
            if source_picture is not None:
                try:
                    paired = present.paint_publication_pair(self, pane, media_time, source_picture,
                                                            index=source_index)
                except Exception:
                    paired = False
            if media_time is not None and not paired:
                # ASK on the RESULT's clock, from the result's own arrival: the 10 Hz tick samples the pane's moment
                # between two results, so it asked for the PREVIOUS picture and the register never held the one on
                # screen (`compare gap wanted=13.388`, with NO offer of 13.388 in the whole window - measured
                # 2026-11-27). Here the moment is the picture just painted, and the fill's pending guard still keeps
                # one ask in flight. NOT from `paint_pair`: that is a paint-path callback and asking there re-enters
                # the paint (set_source -> update -> paint) - it crashed the suite.
                try:
                    self._source_fill(float(media_time))
                except Exception:
                    pass
            if media_time is not None:
                # The picture's own time IS the pane's position. Without this the feed's pane left the position at
                # 0.0 and Play then started the file at its beginning instead of where the render stood (measured
                # 2026-11-25: an export at 21 % and a Play that replayed from 0.000 s).
                self._preview_playhead = float(media_time)
            # The pair paints together: the source for this moment is already in the pool, so it is handed over in the
            # same repaint instead of letting the source's own arrival repaint the picture a moment later - which is
            # the "one drawn, then the other" the owner sees (2026-11-26). A publication that carried its own original
            # has already painted both halves above; re-presenting the moment from the register there would replace
            # the publication's picture with a second decode of the same moment (or blank it with a gap).
            if not paired:
                paint_pair = getattr(self, "_source_paint_pair", None)
                if callable(paint_pair):
                    paint_pair()
            # A picture with NO media time is a streaming frame, not this press's answer; opening this
            # block to it closed the wrong seek (test_display_wiring, 2026-12-01). Keep the original gate.
            if pressed_at is not None and pending and media_time is not None:
                # Close the seek here, and only here: the gate above already refused every picture that does not
                # answer the request, so this publication IS the answer. The log names both generations as well as the
                # two times, because a press -> answer turnaround is only a cost when the picture is the right one.
                shown = getattr(pane, "shown", None)
                shown_time = getattr(pane, "shown_time", None)
                fields = dict(target=getattr(self, "_seek_target_frame", None),
                              landed=shown() if callable(shown) else None,
                              target_s=getattr(self, "_seek_target_s", None),
                              landed_time=shown_time() if callable(shown_time) else None,
                              target_gen=getattr(self, "_seek_generation", None),
                              landed_gen=self._picture_seek_answer())
                turnaround_ms = (time.perf_counter() - pressed_at) * 1000.0
                # The display route's own settlement (E1, 2026-12-01): `settled()` writes the legacy
                # ts-before-target_gen shape that seek_profile cannot join; `settle_display_answer`
                # emits ONE parser-friendly close line and fails closed when the picture is not the
                # press's answer. Decoder/tail/queue routes do not pass through this handler.
                closed = seek.settle_display_answer(
                    self,
                    landed=fields["landed"],
                    landed_gen=fields["landed_gen"],
                    landed_time=fields["landed_time"],
                    turnaround_ms=turnaround_ms,
                )
                if not closed:
                    # Hand-built producers (tests, stub feeds) may omit `route`, which makes the new
                    # settle helper fail closed even on the ANSWER. Keep their legacy close, but never
                    # close on a generation OLDER than the one asked for - that is the streaming flash.
                    asked_gen = fields["target_gen"]
                    landed_gen = fields["landed_gen"]
                    stale = (landed_gen is not None and asked_gen is not None
                             and int(landed_gen) < int(asked_gen))
                    if stale:
                        _shadow_frame(self, FEED)
                        return
                    ticket = getattr(self, "_press", None)
                    if ticket is not None and ticket.open:
                        ticket.settled(landed=fields["landed"], landed_time=fields["landed_time"],
                                       turnaround_ms=turnaround_ms, landed_gen=fields["landed_gen"])
                    else:
                        telemetry.note_seek(turnaround_ms, **fields)
                self._seek_pressed_at = None
                self._seek_generation = None
            if media_time is not None:
                # The painter reports the picture to the pane's press session (plan P2), AFTER this slot's own settle
                # block has run: the press telemetry keeps its order and its one line per press, and the session then
                # records the picture that stands (or answers) as the pane's position. A display picture's identity is
                # the channel's `seq`, not a frame index, so no index is claimed here; the producers that number
                # frames report theirs in `_on_preview_frame`.
                from .preview.session import Painted

                session_of = getattr(self, "_press_session", None)
                if callable(session_of):
                    session_of().observe(Painted(media_time=media_time))
            if hasattr(pane, "set_progress"):
                pane.set_progress(
                    rendered=self.currentFrame,
                    total=self.max_value,
                    playhead=self._result_playhead(),
                    duration=self._clip_duration(),
                )
        else:
            image = QImage(bytes(frame.buffer), frame.width, frame.height, frame.stride,
                           QImage.Format.Format_RGB888).copy()
            pixmap = QtGui.QPixmap.fromImage(image)
            pane.setPixmap(self.getRoundedPixmap(pixmap, corner_radius=10))
        if holding:
            # That was the requested frame (a held pane gets no other published ones): hold again from here, and let
            # the renderer stop staging for a picture nobody is following.
            self._display_loan_paid = True
            self._display_seek_pending = False
            self._update_display_wanted()
        _shadow_frame(self, FEED)

    def _picture_seek_answer(self) -> int | None:
        """The seek generation the pane's current picture answers, or None when it is a streaming frame."""
        feed = getattr(self, "_feed", None)
        getter = getattr(feed, "shown_seek", None)
        if callable(getter):
            return getter()
        return getattr(getattr(self, "_display", None), "seek_answer", None)

    def _picture_names_its_seek(self) -> bool:
        """Whether this producer can say WHICH request a picture answers at all.

        A stub reader and a backend older than the header field cannot, and there the media time is the only evidence
        there is. The real `DisplayReader` and `PreviewFeed` always can - and then `None` means "a streaming frame",
        which is the distinction that was missing.
        """
        feed = getattr(self, "_feed", None)
        if callable(getattr(feed, "shown_seek", None)):
            return True
        return hasattr(getattr(self, "_display", None), "seek_answer")

    def _picture_answers_seek(self) -> bool:
        """Whether the picture on hand is the answer to the seek the pane asked for.

        Identity, not proximity, and it fails CLOSED: a producer that names generations can only close a seek on the
        generation it asked for, so a named streaming frame is refused even though its media time is present. That is
        the defect this rule replaces - measured live (2026-11-24): a press at 1.888 s was closed by the streaming
        frame at 4.046 s (+2.158 s), because the streaming path names every frame it draws.
        """
        if not self._picture_names_its_seek():
            return True                     # an older producer: a named picture is all the evidence there is
        answer = self._picture_seek_answer()
        if answer is None:
            return False                    # a streaming frame answers no request, whatever it names
        wanted = getattr(self, "_seek_generation", None)
        if wanted is None:
            return True
        try:
            return int(answer) >= int(wanted)
        except (TypeError, ValueError):
            return True

    def _clip_duration(self, owner=None) -> float:
        """The clip's length in seconds (`preview.facts.clip_duration` is the one derivation; the page names inputs).

        The decoder holds the opened file's length - it is what its `opened` signal copied into `_preview_duration` - so
        a decoder that can answer is passed as-is, and that same opened length stands in when there is none. While the
        pane's owner is `QUEUE_FILE` the queue item's own length is the ONE axis (its bar, band, reach and thumb are
        shares of it); every other owner passes 0.0 and keeps the preview/export numbers exactly.

        `owner` is the snapshot's one decision when the caller already has it (`_push_preview_state`); a caller without
        one gets a fresh read of the same pure function.
        """
        from types import SimpleNamespace

        from .preview.facts import clip_duration

        owner = _owner_of(self) if owner is None else owner
        if owner.kind is PreviewBackendKind.QUEUE_FILE:
            # The queue item's own length IS the axis - including 0.0 while its field is empty. Falling back to the
            # render's clip here is the defect this kind removes: the bar drew the render's duration over the queue
            # item's picture.
            return clip_duration(None, None, queue_duration=float(getattr(self, "_queue_pane_duration", 0.0) or 0.0))
        decoder = getattr(self, "_preview_decoder", None)
        if decoder is None or float(getattr(decoder, "duration", 0.0) or 0.0) <= 0.0:
            decoder = SimpleNamespace(duration=float(getattr(self, "_preview_duration", 0.0) or 0.0))
        return clip_duration(getattr(self, "currentRenderOptions", None), decoder)

    #: A press whose frame never lands (a decode that died, a target the tail cannot reach) must still close, or the
    #: thumb stands on the requested time forever. The deadline itself lives in `preview.session` (ONE definition,
    #: plan P4); this name is the page's alias for the reader who looks for the deadline on the tab.
    SEEK_WATCH_TIMEOUT_S = SESSION_SEEK_WATCH_TIMEOUT_S

    def _result_playhead(self, owner=None) -> float:
        """Where the RESULT's playhead is: the tail's or file decoder's PTS, else the render's produced share.

        While a press has no answer yet the marker stands on the REQUESTED time. It used to be recomputed from
        `currentFrame / max_value` on every painted frame, so a press was followed by the marker jumping to the produced
        edge - "увела туда же головку произведения несмотря на паузу" (owner, 2026-11-24).
        """
        ticket = getattr(self, "_press", None)
        if ticket is not None and ticket.open and ticket.target_s is not None:
            return float(ticket.target_s)
        # The picture on screen names its own time: a display-channel frame carries the export's media time, so the
        # marker follows what is SHOWN instead of being recomputed from `currentFrame / max_value`. The old arithmetic
        # sent the marker to the produced edge right after a seek had landed (measured live 2026-11-24: press at
        # 12.370 s, marker at 7.88 s - the produced share at that instant).
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        shown_time = getattr(getattr(pane, "previewLabel", None), "shown_time", None)
        if callable(shown_time):
            named = shown_time()
            if named is not None:
                return float(named)
        playhead = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        if (getattr(self, "_live_tail", None) is not None
                or getattr(self, "_preview_decoder", None) is not None) and playhead > 0.0:
            return playhead
        total = float(self.max_value or 0)
        if total > 0.0:
            produced = max(0.0, min(1.0, float(self.currentFrame or 0) / total))
            return produced * self._clip_duration(owner)
        return playhead

    def _tick_second_surface(self) -> None:
        """The pane's compare clock: PRESENT what the register holds, then SUPPLY the lead.

        Two steps, each answering one question. `_sync_compare_source` presents: the pane's own moment, the register's
        bounded answer, `set_source` - no mode, picture or queue branch. `_supply_compare_source` decodes: warm the
        decoder and ask for the lead only while nobody holds the moment it would ask for.

        The old body selected the picture here with `_source_shown_pts`/`_second_surface_pts` and a pool keyed by "the
        newest decoded frame"; both were flags asserting a conclusion about a picture, and neither survives.
        """
        self._sync_compare_source()
        self._supply_compare_source()

    def _next_result_generation(self) -> int:
        """The ONE result token, minted where a job/file/seek actually changed. Logic: `job`.

        Plan P3d: this is also the ONE place the page MINTS for the shadow - the engine cannot see a hand-over's
        generation otherwise, and its frames would arrive one epoch ahead and be refused as strangers'. The mint is
        announced, never compared, so it writes no line.
        """
        serial = job.next_result_generation(self)
        if self._on_gui_thread():
            # The shadow lives on the GUI thread (plan P3b: it was created there for exactly this reason). The job
            # start mints from the render's WORKER thread - that number is announced by the hold that follows it on
            # the GUI thread (`_hold_pane_at_the_start`), so nothing is lost and no second thread touches the state.
            self._shadow_observe(SerialMinted(serial=int(serial)), MismatchView())
        return serial

    def _sync_compare_source(self) -> None:
        """The pane's own moment -> the register -> `pane.set_source`. Logic: `preview.use_cases.present`."""
        present.sync_compare_source(self)

    def _source_tolerance(self) -> float:
        """Half the pane's own cadence: the largest distance that is still the same picture. Logic: `supply`."""
        return supply.source_tolerance(self)

    def _supply_compare_source(self) -> None:
        """Warm the decoder and ask for the lead only while nobody holds the moment. Logic: `supply`."""
        supply.supply_compare_source(self)

    def renderToPipeThread(
        self,
        renderQueue: RenderQueue,
    ):
        self.createPausedSharedMemory()

        # One row at a time, from the LIVE list: a row added while this pass runs is rendered by the same pass, in
        # order (owner, 2026-11-26: "добавить возможность пополнять очередь во время работы"). The old loop iterated
        # `pending_jobs()` - a snapshot taken once - so a mid-run row was never seen by that pass. `take_next_pending`
        # also marks the row `rendering` (status + start time) in the same critical section as the scan. The pass
        # still ends when nothing is pending; a row added after it ended needs a start, as before.
        while (renderOptions := renderQueue.take_next_pending()) is not None:

            self.isPreview = renderOptions.isPreview
            self.currentRenderOptions = renderOptions
            # A job's crop belongs to THAT job: the next render's box arrives in its own log, and until it
            # does the compare must not reuse the previous job's rectangle.
            self._source_crop = None
            self._source_crop_path = None
            self._source_crop_unknown_logged = False
            # The previous job's playhead and duration say nothing about this clip, and the compare's clock must
            # start from this job's first picture rather than from a stale second.
            self._preview_playhead = 0.0
            self._preview_duration = 0.0
            # A new job is a new input file: the previous file's source pictures are not answers for this one.
            self._next_result_generation()
            # A new job means a new input file: the next tick warms its own compare decoder.
            self._source_warm_tried = False
            self._display_seek_pending = False
            # `take_next_pending` already marked the row rendering (status and start time are written in the same
            # critical section as the scan); the list only has to repaint the new state.
            self.refreshQueueRows()

            # The display block is allocated once for the render pass at the pane's box (see `run`), and its size is
            # in every job's command; here only the progress denominator belongs to the job.
            self.max_value = renderOptions.videoFrameCount * renderOptions.interpolateTimes
            command = self.build_command(renderOptions)
            log(str(command))

            kwargs = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "universal_newlines": True,
                "text": True,                 # return str instead of bytes
                "encoding": "utf-8",          # decode using utf-8
                "errors": "replace",
            }

            if PLATFORM == "win32":
                kwargs["startupinfo"] = subprocess.STARTUPINFO()
                kwargs["startupinfo"].dwFlags |= subprocess.STARTF_USESHOWWINDOW


            self.renderProcess = subprocess.Popen(
                command,
                **kwargs,
            )
            owner = _owner_of(self)
            # A job STARTS HELD once its process exists: the pane is a still picture at 0 s and nothing plays by
            # itself (owner, 2026-12-02: "не включать автоматическое воспроизведение. Просто сик на 0 секунде"). An
            # EXPORT's pane used to turn the transport to "playing" here, so it followed the display feed at the
            # render's own pace; a PREVIEW's tail now stands on the file's first frame instead of running at the media
            # rate. The tail half is read by the GUI tick that builds it (`_ensure_live_tail`); a display-fed export
            # also gets its frame 0 through the one-frame loan (see `_hold_pane_at_the_start`).
            # The hold itself is already applied in `run()` (GUI). What is left needs the live process - the frame-0
            # loan - and must still be applied on the GUI thread: the worker never writes the pane's transport state
            # (two writers lost a pause between them, 2026-12-03 review).
            self._request_start_hold(display_fed=owner.kind is PreviewBackendKind.DISPLAY_FEED)
            if (self._preview_enabled() and self._followable(renderOptions)
                    and (bool(getattr(renderOptions, "isPreview", False)) or not owner.may_seek_any)):
                # A PREVIEW follows its own file: the tail decodes what the renderer has written so far, which is the
                # pane's only painter there. An EXPORT whose pane the display block feeds does NOT start one (measured
                # 2026-11-24: two painters, one surface); one whose block could not be allocated keeps the tail as its
                # fallback, which is what stopped the pane going black on a plain render.
                self._start_live_tail(renderOptions.outputPath)
            else:
                # One picture, one painter: this job's pane is fed by the display block (or by nothing), and a tail
                # left over from the previous job in the same pass would paint on top of it. The previous job's press
                # cannot outlive the hand-over either (plan P4).
                self._reset_press_for_job()
                self._stop_live_tail()
            textOutput = []
            self._log_filter = RenderLogFilter()
            self.renderLogLines = []
            #: A new job's first tick may write its status row at once; the previous job's second is not this one's.
            self._live_status.reset()
            self._log_status_entry = None
            render_failure = ""
            self._backend_last_error = ""
            self._backend_reason = ""
            # The backend's raw stream, kept in its own file: the tab filter decides what a person reads, this keeps
            # what the backend actually printed (owner, 2026-11-25: "логично тогда иметь условно файл logs-terminal.txt").
            terminal_log = None
            try:
                from .terminal_log import TerminalLog

                terminal_log = TerminalLog()
            except Exception as exc:
                log(f"terminal log: not available ({exc}); the backend stream stays on its tab only")
            # Read to EOF, not "until poll() says the process is gone": the old loop checked poll()
            # BEFORE handling the line it had just read, so the last lines of a dying render - the
            # `RENDER FAILED: ...` summary included - were dropped on the floor and the job ended
            # with no reason anywhere (2026-11-22). `readline` returns "" at EOF in text mode, which
            # is the sentinel that actually terminates this iterator.
            for line in iter(self.renderProcess.stdout.readline, ""):
                try:
                    if terminal_log is not None:
                        terminal_log.write(line)
                    line = str(line.strip())
                    if line.startswith("Using Device:"):
                        # The engine-build history is keyed per GPU, and this is the one line that names it.
                        self._gpu_name = line.split(":", 1)[1].strip()
                    if "BORDERS" in line:
                        # The crop the backend actually handed its reader, kept with this job so the LMB
                        # compare decodes the same rectangle. Parsed here, before the log filter, because the
                        # filter's job is what a person reads - this record is the job's own state.
                        box = parse_borders_line(line)
                        if box is not None:
                            self._source_crop = box
                            # Tagged with the file it describes: the box is only valid for THIS job's output, and
                            # the queue tab can put another job's picture on the pane (see `_source_crop_for_pane`).
                            self._source_crop_path = str(getattr(renderOptions, "outputPath", "") or "") or None
                    if "RENDER FAILED" in line:
                        # The backend's thread wrapper wrote its one summary line: this job is over,
                        # whatever else arrives belongs to a traceback the pane should show.
                        render_failure = line[len("BACKEND: "):] if line.startswith("BACKEND: ") else line
                        self._backend_last_error = render_failure
                        self.setStatus("Failed")
                    elif self._is_backend_error(line):
                        # Not the summary, but a symptom: ffmpeg's own error, a traceback's last line, a broken pipe.
                        # Kept so an exit code that carries no text (`-15`) can still be explained in words - with the
                        # STRONGER line (`_is_backend_reason`) preferred when the job printed one.
                        detail = line[len("BACKEND: "):] if line.startswith("BACKEND: ") else line
                        if self._is_backend_reason(line) or not self._backend_reason:
                            self._backend_reason = detail
                        self._backend_last_error = detail
                    if "it/s" in line:
                        textOutput = textOutput[:-1]
                    # FPS, ETA, the frame count and the status words are NOT parsed out of this stream any
                    # more: the backend writes them to its status block (`video/channel.py: STATUS`) and
                    # `_sync_render_status` reads them on the 100 ms tick. The render log below still gets
                    # every event, and the status lines are still printed for the log file a person reads.
                    #
                    # The pane gets the EVENTS, not the telemetry: per-frame timings, the live progress line it already
                    # shows as FPS/ETA, and the setup chatter repeats are dropped here (src/ui/render_log.py explains
                    # each class and the numbers behind them).
                    for entry in self._log_filter.feed(self._annotate_build_line(line)):
                        textOutput.append(entry.text)
                        self.renderLogLines.append(entry)
                    self.renderTextOutputList = textOutput.copy()
                except Exception as e:
                    pass
                if "Time to complete render" in line:
                    break
            if terminal_log is not None:
                terminal_log.close()
            self.return_codes.append(self.renderProcess.wait())
            code = self.return_codes[-1]
            ok = code in (0, 3221225477) and not render_failure
            if not ok and not render_failure:
                # The MEANING of the code, not the number: `-15` is "killed by SIGTERM (stopped from outside - on this
                # machine that is usually the memory killer)", and the backend's own last error line follows it.
                render_failure = describe_exit(code, self._backend_reason or self._backend_last_error)
                self.setStatus("Failed")
            if not ok:
                # Whatever the exit code, the row's hover line and the popup both read this: the
                # mark_finished(ok=False) path IS the error surface (src/ui/render_jobs.py state_text
                # appends state.error to the row's line).
                log(f"render failed: {render_failure}")
                failures = getattr(self, "_render_failures", None)
                if failures is not None:
                    failures.append(render_failure)
            summary = self._log_filter.hidden_summary()
            if summary is not None:
                textOutput.append(summary.text)
                self.renderLogLines.append(summary)
                self.renderTextOutputList = textOutput.copy()
            for line in textOutput:
                if len(line) > 2:
                    log(line)

            renderQueue.mark_finished(renderOptions, ok=ok, error="" if ok else render_failure)
            self.refreshQueueRows()

        self.closePausedSharedMemory()

        # NO automatic `renderQueue.clear()`: a finished job stays in the list with its final state (owner, 2026-11-22),
        # and a job that never ran because the render stopped must stay too. Clearing is a USER action - the context
        # menu's "Clear queue" or removing the selection. Two automatic clears used to wipe the queue at the end of every
        # pass, which is exactly the "items disappear without me deleting them" report.
        self.onRenderCompletion()

    def _restoreQueueAfterPreview(self) -> None:
        """Put back what `renderPreview` set aside, and drop the preview job itself from the list."""
        backup = getattr(self.parent, "_queue_after_preview", None)
        if not backup:
            return
        self.parent._queue_after_preview = None
        queue = self.parent.renderQueue
        # the preview job is history, not work: it is not re-added
        queue.clear()
        for job in backup:
            queue.add(job)

    def guiChangesOnRenderCompletion(self):
        # THE LAST EXPORT FOLDER (owner, 2026-12-02): the Encoder page's folder row is gone, and the next export
        # defaults to where the last one went. A preview writes into `temp/` and must not move the user's folder,
        # so only a real export records it; an empty path changes nothing.
        settings = getattr(self, "settings", None)
        if settings is not None and not bool(getattr(self.currentRenderOptions, "isPreview", False)):
            output_path_io.record_export(
                settings, str(getattr(self.currentRenderOptions, "outputPath", "") or "")
            )
        # THE QUEUE TAB SHOWS THE PRODUCED OUTPUT after its job (owner, 2026-12-03: the LMB flash was refused there
        # as `why=generation pane_gen=1 snap_gen=3` - the queue pane kept the pre-render picture, so its result
        # generation never moved while the ask's snapshot came from the hand-over's new generation). Resolving the
        # item through `_show_queue_item` opens the OUTPUT once it exists, which stamps the current generation.
        self._show_finished_job_on_queue_pane()
        if all(return_code == 0 or return_code == 3221225477 for return_code in self.return_codes) or self.userKilled: # 3221225477 comes up when using ncnn on windows for some reason, but no error in output itself.
            log("All render processes completed successfully")
        else:
            log("Some render processes failed: Error code: " + str(self.return_codes))
            # WHAT, not "check the logs": the sentence names the exit code's meaning (a signal death says which signal
            # and the usual cause) and carries the backend's own last error line. Measured on the owner's own failure
            # (2026-11-27): `-15` was the system's memory killer, and nothing on screen said so.
            RegularQTPopup("Rendering failed: " + describe_failure(
                self.return_codes, getattr(self, "_render_failures", ()),
                getattr(self, "_backend_reason", "") or getattr(self, "_backend_last_error", "")))
        # The row goes back to its idle state: start usable, the cancel pair visible but disabled.
        self._set_render_controls("idle")
        self.page_handles.general.outputFileText.setEnabled(True)
        self.page_handles.general.inputFileText.setEnabled(True)
        # The job is over: no backend publishes any more, so the block and the seek request are released here (the
        # GUI thread) rather than left for a tick that may never come - and whoever followed the job's file stops
        # with it (see `_end_job_painters`). The pane's own clear below follows.
        # Read the LAST record the backend wrote before the block is released (`_end_job_painters` drops it): the card
        # is frozen from these counters a few lines below, and the tick that normally reads them stops with the job, so
        # without this the frozen frame could be the last one a tick happened to catch (`492 / 493` on a final record
        # that said 493). It is a no-op when the tick already read that generation.
        self._sync_render_status()
        self._display_seek_pending = False
        self._end_job_painters()
        # The pane KEEPS the last picture at the end of a job. It used to be cleared here unconditionally, which left
        # an empty pane after every plain render - "the preview is cleared when processing ends, even when it is the
        # only video in the queue" (owner, 2026-11-24). A preview job is repainted a moment later by the finished-file
        # playback, and a plain render has no second painter, so the display feed's last frame IS the result the user
        # wants to look at. The frame is replaced by the next job's first frame; nothing stale is left behind.
        log("preview: keeping the last painted frame at the end of the job")
        self.parent.enableProcessPage()
        finished_ok = all(code == 0 or code == 3221225477 for code in self.return_codes) or self.userKilled
        # THE FINISHED JOB KEEPS ITS NUMBERS ON THE CARD (owner, 2026-12-02). The 100 ms tick ends WITH the job
        # (`UpdateGUIThread.finished` is this method), so this is the last chance to state them - and the old body
        # stated the opposite: it cleared the render clock and let `_update_run_card` reset the card to `0 / 493`,
        # `0 %`, `0:00:00 elapsed`, throwing away the numbers of a run that had just finished. The state word is the
        # job's own outcome (`Idle`/`Failed`), never a stale `Rendering`; `_reset_run_card` is the exception now and
        # fires only when another render starts, the queue is cleared or a clip is loaded anew.
        self._freeze_run_card("Idle" if finished_ok else "Failed")
        # The failure line has to be ON SCREEN, not only in the list: the pane is fed by the update
        # thread's 100 ms tick and the last lines of a dying render can arrive after its last tick
        # (2026-11-22: the process page showed `Status: Rendering` with no error). This runs on the
        # GUI thread, so pushing the accumulated log here is legal and cannot be skipped.
        try:
            self.syncRenderConsole()
        except Exception:
            pass

        # What the finished job leaves on the pane (queue restored, playback or output file). The logic - and the
        # success rule it re-derives - lives in `preview.use_cases.job`.
        job.on_job_finished(self)
        self._shadow_observe(JobFinished(readable=self._shadow_job_readable()), self._shadow_view())

    def _shadow_job_readable(self) -> bool:
        """The finish's own fact, read the way the job use case reads it - no second file check drives the page."""
        output = str(getattr(getattr(self, "currentRenderOptions", None), "outputPath", "") or "")
        if not output:
            return False
        try:
            return os.path.exists(output) and os.path.getsize(output) > 0
        except OSError:
            return False

    def _end_job_painters(self) -> None:
        """Stop whoever followed the finished job's file, then release the block the renderer published into.

        A tail outliving its job keeps decoding a file nobody writes any more, and its frames land on the pane after
        the picture was finished - measured live (2026-11-24): the export's last display frame stood at 18.9 s while
        the tail, still running, painted its own lagging cluster at 8.97 s over it. The tail goes FIRST: the block is
        what a still-live tail's frames would have been painted over, and `_on_preview_frame` refuses frames once no
        owner is current, so a frame already queued by the stopped tail is not painted either.

        The job's press is closed here too (plan P4): nothing that has not answered by the end of its job can answer
        after it, and the marker must fall back to the picture rather than the request.
        """
        self._reset_press_for_job()
        self._stop_live_tail()
        self._close_display_state()
        # A job's one-frame loan cannot outlive its block: whoever owns the pane next asks its own question.
        self._display_loan_fraction = None
        self._display_loan_retried = False
        self._display_loan_paid = False
        self._display_loan_asks = 0

    def _request_start_hold(self, *, display_fed: bool) -> None:
        """Apply the job's start hold ON THE GUI THREAD (called from the render's worker).

        `ProcessTab` is not a `QObject`, and a bare `QTimer.singleShot(0, callable)` fired from the render's plain
        `threading.Thread` lands in a thread with no Qt event loop and never runs (the 2026-11-23 tail bug). The pane
        widget is the context object, exactly like `sync_preview_transport`: the retry lands on its own thread.
        """
        pane = getattr(getattr(getattr(self, "page_handles", None), "proc", None), "previewLabel", None)
        if pane is None:
            self._hold_pane_at_the_start(display_fed=display_fed)     # a harness double: there is no second thread
            return
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, pane, lambda: self._hold_pane_at_the_start(display_fed=display_fed))

    def _hold_pane_at_the_start(self, *, display_fed: bool = False) -> None:
        """A render START leaves the pane a STILL picture at 0 s: no autoplay (owner, 2026-12-02).

        The owner's report: "нужно ещё исправить логику включения превью после старта инференса - не включать
        автоматическое воспроизведение. Просто сик на 0 секунде." So the transport is PAUSED and the playhead is 0 for
        BOTH job kinds - an export's feed no longer follows the renderer frame by frame and a preview's tail no longer
        runs at the media rate. What starts playback is exactly one thing: a press on the transport's Play
        (`transport.on_preview_pause_toggled` -> `decoder.play()` / `tail.set_paused(False)`). The strip still scrubs
        (a press is a one-frame loan, or a tail seek), and the tab-switch rule is untouched
        (`_pause_pane_transport` on every inner-tab change).

        `display_fed` is the EXPORT whose pane the display block feeds. A held pane paints only the one frame it ASKED
        for, so that pane needs frame 0 through the one-frame loan - `_on_display_frame` paints it and holds again, and
        the strip's presses use the same route. A PREVIEW is not asked: its tail owns the pane, and a tail created with
        `paused=True` still reads until the FIRST frame exists and then holds it, which is the still at 0 s.

        State only for the tail half, and deliberately so: this runs in the render's worker thread, where a widget
        write would be a cross-thread write. The tail is built later, on the GUI tick (`_ensure_live_tail`), and reads
        the flag when it is created.
        """
        self._preview_paused = True
        self._preview_playhead = 0.0
        self._display_seek_pending = False
        # The loan below is THIS job's question: a previous job's fraction must not be what a retry re-asks.
        # The intent is recorded BEFORE the ask: the first write can fail outright (the reader is not
        # attached yet right after `Popen`), and a renewal keyed on "the ask went out" would then never run.
        self._display_loan_fraction = 0.0 if display_fed else None
        self._display_loan_at = 0.0
        self._display_loan_retried = False
        self._display_loan_paid = False
        self._display_loan_asks = 0
        log("preview: the pane holds frame 0 after the start (paused); press Play to follow the render")
        # Plan P3b: a job is a new epoch for the shadow too. A FRESH engine, so the previous job's serial and loan
        # cannot colour this job's lines. The page keeps deciding; the engine only watches and speaks.
        self._shadow = ShadowEngine()
        display = getattr(self, "_display", None)
        process = getattr(self, "renderProcess", None)
        self._shadow_observe(
            JobStarted(preview=bool(getattr(self, "isPreview", False)),
                       display_attached=display is not None and bool(getattr(display, "attached", False)),
                       rendering=process is not None and process.poll() is None,
                       # The job may start on the Render Queue tab, but the TAB owning the field is not the same fact as
                       # an ITEM painting it: with an empty field and a live render the owner table names the FEED (live
                       # 2026-12-03: `_queue_pane_owns` alone made the fresh engine QUEUE while the page accepted a feed
                       # frame, `source=queue->feed`). Ask the one decision which painter is named.
                       queue_owns=(_owner_of(self).kind is PreviewBackendKind.QUEUE_FILE)),
            self._shadow_view(source=None),   # a start has not named a sink source yet: nothing to compare
        )
        # Plan P3d: a FRESH engine numbers its own start at 1, while the page's generation is the job's (it was minted
        # before this hold). The mint is what puts the engine's epoch on the page's number, before any frame of it.
        self._shadow_observe(SerialMinted(serial=int(getattr(self, "_result_generation", 0))), MismatchView())
        self._sync_preview_transport()
        if display_fed:
            # Nothing is asked when the block is absent, the process is gone or the clip length is unknown - the
            # request says so and leaves the seek slot alone.
            self._request_display_seek(0.0, hold=True)

    def _start_live_tail(self, path: str) -> None:
        """Ask for the live tail; the pane's own GUI tick creates it.

        This is the live preview: the renderer pays nothing for it (it writes the file anyway), the pane decodes what
        has been produced so far, and the strip's render head tracks the produced range.

        The call is a JOB change (or the user pressing Play, which supersedes a press as well): an open ticket from the
        previous picture is closed here, so `_result_playhead` can never answer with the old job's `target_s`.

        It is called from the render's worker (`threading.Thread`, ProcessTab.py:429) - a thread with no Qt event
        loop. A `QTimer` built here never fires, and a signal connected here is queued to a thread that never runs
        its queue: both mistakes were live at once (measured 2026-11-23: the pane showed the 640x360 thumbnail for a
        whole 12 s preview and a strip press during the render did nothing, while the seek wiring and the timer looked
        present in the code). So this only records the request; `_ensure_live_tail` runs on the GUI thread from
        `updateProcessTab`, which is the pane's 100 ms clock.
        """
        self._reset_press_for_job()
        self._stop_live_tail()
        self._live_tail_path = str(path)
        self._live_tail_wanted = True

    def _refresh_held_progress(self) -> None:
        """While the preview is paused, keep the strip's PRODUCED band honest without touching the playhead.

        The pane's `rendered` is a snapshot taken when a frame was painted, so a paused preview froze the band at
        whatever the renderer had produced at the moment of the pause - and a seek could not reach what had been
        produced since. The playhead must not move: only the two produced counters are refreshed.

        An EXPORT's pane has no tail (its painter is the display feed, see the owner's `kind`), so "a tail is running"
        is not the condition: the condition is that the feed owns the pane and left a progress snapshot to refresh. A
        QUEUE item owns its own readout (`QUEUE_FILE`): the render's counters must not repaint over it.
        """
        if not getattr(self, "_preview_paused", False):
            return
        owner = _owner_of(self)
        if owner.kind is PreviewBackendKind.QUEUE_FILE:
            return
        if getattr(self, "_live_tail", None) is None and owner.kind is not PreviewBackendKind.DISPLAY_FEED:
            return
        pane = self.page_handles.proc.previewLabel
        progress = getattr(pane, "_progress", None)
        if not progress or len(progress) < 4:
            return
        produced = (float(getattr(self, "currentFrame", 0) or 0), float(getattr(self, "max_value", 0) or 0))
        if (float(progress[0]), float(progress[1])) == produced:
            # Nothing has been produced since the last publish, and `set_progress` repaints unconditionally (it is the
            # strip's only notification). A held pane with nothing new therefore repainted ten times a second for
            # nothing - measured in the owner's own session (2026-11-24): `frames=0 paints=10 int_ms=100` while the
            # picture and both counters stood still.
            return
        playhead, duration = float(progress[2]), float(progress[3])
        pane.set_progress(rendered=produced[0], total=produced[1], playhead=playhead, duration=duration)

    def _publish_pane_progress(self, duration: float, produced: float, playhead: float) -> None:
        """Feed the pane's own (hidden) strip from the SNAPSHOT's numbers, never from a queue-specific derivation.

        The visible bar reads `PreviewState`; this only keeps the pane's painted strip - hidden while the control bars
        are installed, but still the widget a legacy A/B shows - on the same numbers, without a second call site that
        could publish a different duration. `set_progress` repaints unconditionally (it is the strip's only
        notification), so an unchanged quartet is not published at all: that guard is what keeps a held pane from
        repainting ten times a second.
        """
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        pane = getattr(pane, "previewLabel", None)
        setter = getattr(pane, "set_progress", None)
        if not callable(setter):
            return
        values = (float(produced), float(duration), float(playhead), float(duration))
        previous = getattr(pane, "_progress", None)
        try:
            if previous is not None and tuple(float(part) for part in previous) == values:
                return
        except (TypeError, ValueError):
            pass
        try:
            setter(rendered=values[0], total=values[1], playhead=values[2], duration=values[3])
        except Exception:
            pass

    @staticmethod
    def _followable(renderOptions) -> bool:
        """Whether the file this job writes can be read while it is still being written.

        Matroska/TS are streamable; the mp4 family is not, because `+faststart` relocates the index at close (a preview
        mp4 is written fragmented and IS readable - the preview job says so through `isPreview`).
        """
        import os

        if getattr(renderOptions, "isPreview", False):
            return True
        extension = os.path.splitext(str(getattr(renderOptions, "outputPath", "") or ""))[1].lower()
        return extension not in (".mp4", ".mov", ".m4v")

    def _preview_enabled(self) -> bool:
        """The user's "Preview Enabled" switch (`Settings -> GUI Options`).

        It used to gate the shared-memory thumbnail; with that channel gone it gates the one thing it can still mean:
        whether a preview render follows its own output file at full resolution.
        """
        try:
            return str(self.settings.settings.get("preview_enabled", "True")) == "True"
        except Exception:
            return True

    def _ensure_live_tail(self) -> None:
        """Build the tail and wire the strip - on the GUI thread, once per job (see `_start_live_tail`)."""
        if not getattr(self, "_live_tail_wanted", False) or getattr(self, "_live_tail", None) is not None:
            return
        path = getattr(self, "_live_tail_path", None)
        if not path:
            return
        from .video.tail import LiveTailThread

        try:
            box = self._pane_display_box()
            # YUV420 planes, not RGB24: the pane uploads three plane textures and the shader converts. The 10-bit
            # arm is the preview file's own format; `pixel_format="yuv420p"` is the 8-bit fallback if R16 sampling
            # is unusable on the host's RHI backend.
            tail = LiveTailThread(path, paused=self._preview_paused, target_size=box,
                                  pixel_format="yuv420p10le")
            tail.frame_ready.connect(lambda frame: self._on_preview_frame(frame, source=TAIL))
            tail.error.connect(lambda message: log(f"preview tail: {message}"))
            # A press the file could not answer must be legible in log.txt: "it did nothing" and "it snapped to the
            # end of the upscale" are the same silence from the outside (owner, 2026-11-24).
            tail.seek_unavailable.connect(lambda message: log(f"preview tail: {message}"))
            # The strip's signals too: a press must seek the tail, and the LMB compare must decode the source at the
            # current playhead. Connected here (GUI thread) or the seek lands in a queue nobody drains.
            self._wire_preview_strip()
            self._live_tail = tail
            self._live_tail_wanted = False
            # Plan P3d: the tail's first picture is a newly opened decoder's own frame - the one a held pane admits
            # without an ask.
            self._shadow_observe(SourceOpened(Source.TAIL), MismatchView())
            # Playback continues where the picture stands - but only where FRAMES EXIST. A seek past the produced edge is
            # answered on demand by the renderer's display channel (it decodes one frame), which does NOT write that
            # frame to the output; the file therefore holds nothing after the edge, and a tail asked to start there
            # cannot read it and would play from the file's beginning (measured live 2026-11-25: seek to 9.384 s on a
            # render that had written 4.9 s, playback started at 1.1 s). So the start is clamped to the produced edge and
            # the log says both numbers: an honest "from here, because that is all there is".
            start = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
            clip = self._clip_duration()
            produced = self._live_produced_fraction()
            edge = produced * clip if clip > 0.0 and produced > 0.0 else 0.0
            if edge > 0.0 and start > edge:
                log(f"preview: playback starts at the render's edge {edge:.3f}s - {start:.3f}s is not written yet")
                start = edge
            if start > 0.0:
                try:
                    tail.seek(start, attempt_past_edge=True)
                except Exception:
                    pass
            tail.start()
            self._sync_preview_transport()
        except Exception as exc:  # a preview that cannot follow must not take the render down
            self._live_tail_wanted = False
            log(f"preview tail failed: {exc}")

    def stop_all_threads(self) -> None:
        """Join every QThread this tab owns - the window's one exit path calls it (`shutdown`).

        Owner saw `QThread: Destroyed while thread is still running` (2026-11-28). Each of these is joined on its own
        normal path, but a quit can land between a thread's start and its finish (the 100 ms clock, the live tail, the
        compare's source decoder), and a QThread whose Python object dies under a running thread prints exactly that.
        Every step is best-effort: an exit must never raise on its way out.
        """
        worker = getattr(self, "workerThread", None)
        if worker is not None:
            try:
                worker.stop()
                worker.quit()
                worker.wait(2000)
            except Exception:
                pass
            self.workerThread = None
        try:
            self._stop_live_tail()
        except Exception:
            pass
        try:
            self._stop_source_decoder()
        except Exception:
            pass

    def _stop_live_tail(self) -> None:
        self._live_tail_wanted = False
        self._playback_tail = False
        self._tail_origin_logged = False
        tail = getattr(self, "_live_tail", None)
        if tail is not None:
            try:
                tail.stop_and_wait()
            except Exception:
                pass
            self._live_tail = None
        self._sync_preview_transport()

    def _resume_tail_at_the_pane(self, tail) -> None:
        """On play, continue from where the PANE stands - the seeker position - not from the renderer's head.

        Owner, 2026-11-25: "кнопка play начинает играть видео не с позиции сикера". The previous rule jumped to the
        produced head on purpose, to avoid replaying the backlog a held pane had accumulated; that cured a stall but
        made play ignore the seeker, which is the behaviour a viewer actually relies on. Both are satisfied here: the
        pane's position is the target, clamped into the produced band, so play continues where the picture stands and a
        backlog is still played at the media rate rather than skipped.

        The pane's clock is `_preview_playhead` (set by every tail frame and by a held seek). A pane that never painted
        one has no position and the head is the only honest answer.
        """
        clip = self._clip_duration()
        produced = self._live_produced_fraction()
        head = (produced * clip if clip > 0.0 and produced > 0.0
                else float(getattr(tail, "produced_seconds", 0.0) or 0.0))
        pane = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        if clip > 0.0:
            pane = min(max(0.0, pane), clip)
        target = pane if pane > 0.0 else head
        if target <= 0.0:
            return
        tail.seek(target, attempt_past_edge=pane > 0.0)
        log(f"preview transport: resuming at the pane's position {target:.3f}s "
            f"(pane {pane:.3f}s, render head {head:.3f}s = {produced:.1%} of {clip:.3f}s)")

    def _on_preview_pause_toggled(self, paused: bool) -> None:
        """The user held or released the picture. Logic: `transport.on_preview_pause_toggled`."""
        transport.on_preview_pause_toggled(self, paused)
        self._shadow_observe(PauseToggled(paused=bool(paused)), self._shadow_view())

    def _sync_preview_transport(self) -> None:
        """Paint the transport toggle's state and whether it can do anything. Logic: `transport`."""
        transport.sync_preview_transport(self)

    # -- the control surface (plan-rve-preview-controls-frame-path-2026-11-25) -------------------------

    def _install_preview_controls(self) -> None:
        """Build the controller, the backend adapters and the two bars over the pane.

        The page's one pause button stands down here: the transport is the bar's now, and the button is hidden rather
        than removed because the page owns it. The pane's painted strip is gone entirely (2026-11-27, plan P3), so there
        is nothing to switch off. The page keeps its own LMB compare/pan: the bars are children of the pane and only the
        controls take the mouse.
        """
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        if pane is None or not hasattr(pane, "set_view_mode"):
            return
        from .preview.controller import PreviewController

        legacy = getattr(self.page_handles.proc, "previewPauseButton", None)
        if legacy is not None:
            # The new transport replaces it. Its `toggled` connection stays (unused while hidden) so `_sync_preview_transport`
            # keeps painting a widget somebody may still show for an A/B.
            legacy.setVisible(False)
        controller = PreviewController(self)
        controller.set_logger(log)
        self._preview_surface = _PreviewSurfacePort(self)
        controller.set_surface(self._preview_surface)
        self._preview_controller = controller
        # The debug layer's dump reads through THIS page (plan P5): point it now, so a pane that has never pressed a
        # strip still answers `state:preview` with its state numbers, its paint and its owner.
        self._attach_dump_source(controller.session())
        # The pane's wheel moves the zoom without the controller: mirror it so the Fit / 1:1 buttons stay honest.
        zoom_changed = getattr(pane, "zoomChanged", None)
        if zoom_changed is not None and hasattr(zoom_changed, "connect"):
            zoom_changed.connect(self._on_preview_zoom_changed)
        try:
            from .preview.controls import PreviewControls

            controls = PreviewControls(pane, pane=pane)
        except Exception as exc:
            log(f"preview: the control bars could not be built ({exc})")
            self._preview_controller = None
            return
        controls.commandRequested.connect(controller.dispatch)
        controller.stateChanged.connect(controls.set_state)
        controller.stateChanged.connect(self._on_preview_state_changed)
        controller.status.connect(self._on_preview_status)
        self._preview_controls = controls
        self._push_preview_state()

    def _on_preview_state_changed(self, state) -> None:
        """Mirror the state's own view fields so the next fact push cannot overwrite them with stale page values."""
        self._preview_zoom = float(getattr(state, "zoom", 1.0) or 1.0)
        self._preview_zoom_fit = bool(getattr(state, "zoom_fit", True))

    def _on_preview_status(self, line: str) -> None:
        """One controller line (a refused command, a log record) - always visible in log.txt."""
        log(str(line))

    def _on_preview_zoom_changed(self, zoom: float) -> None:
        """The pane's own wheel zoom: the state follows the picture, the controller re-derives Fit vs 1:1."""
        try:
            self._preview_zoom = float(zoom)
        except (TypeError, ValueError):
            return
        # The PANE says whether it is still fitted: a 16-unit nudge from a trackpad steps by ~1% and leaves the picture
        # where it was, so reporting "not fitted" on every wheel event latched the view out of Fit for a change nobody
        # could see - and at the payload's 1:1 that is a crop, not a zoom (owner, 2026-11-26).
        pane = self.page_handles.proc.previewLabel
        ask = getattr(pane, "zoom_is_fit", None)
        fitted = False
        if callable(ask):
            try:
                fitted = bool(ask())
            except Exception:
                fitted = False
        self._preview_zoom_fit = fitted
        controller = getattr(self, "_preview_controller", None)
        if controller is not None:
            controller.observe(zoom=self._preview_zoom, zoom_fit=self._preview_zoom_fit)

    def _set_preview_paused(self, paused: bool) -> None:
        """The controller's play/pause entry: the shipped handler, which selects and moves the pane's owner.

        Kept as a method because it is the page's public edge for the backend adapters (they never re-implement the
        tail/decoder choice).
        """
        self._on_preview_pause_toggled(bool(paused))

    def _preview_seek_ceiling(self, owner, duration: float) -> float | None:
        """The furthest content time the transport may ask for, in seconds (`preview.facts.reach_seconds`).

        A finished file - the queue item and the preview's own file alike - and a feed that renders any frame on demand
        reach the whole clip; a growing file's tail only has what the renderer has written, so it reaches the produced
        edge. `owner.may_seek_any` already carries the queue's own rule (a finished item is fully reachable and the
        feed stages nothing there), so no second read of the ownership flag is needed here.

        This is the ONE ceiling authority. The pane has no seek port (its painted strip and the fraction-valued
        `set_seek_ceiling` were deleted with it, audit 2026-11-27 §6.6), so nothing pushes a reach into a widget: the
        value is published through `PreviewState.seek_ceiling` on every state push and the transport clamps with it.
        """
        from .preview.facts import reach_seconds

        produced = self._produced_for_band(owner.kind, duration, fraction=self._live_produced_fraction(),
                                           rendering=True)
        return reach_seconds(owner.kind, duration=duration, produced=produced,
                             any_frame=owner.may_seek_any)

    def _produced_for_band(self, kind, duration: float, *, fraction: float, rendering: bool) -> float:
        """What the strip's BLUE means: seconds the upscaler has produced (`preview.facts` is the one derivation).

        A finished file is fully produced. Everything else is a live render and the band is its progress - including an
        EXPORT whose pane follows the display feed: that pane used to report the whole clip as produced, so a render at
        14 % showed the whole bar blue and the grey "not upscaled yet" half never appeared (owner, 2026-11-26,
        screenshot of an export at frame 67/493 with a fully blue strip). The feed can seek anywhere on demand, but that
        is the CEILING (`_preview_seek_ceiling`), not the produced share.
        """
        from .preview.facts import produced_seconds

        return produced_seconds(kind, fraction=fraction, duration=duration, rendering=rendering,
                                queue_rendering=self._queue_item_is_the_job())

    def _queue_item_is_the_job(self) -> bool:
        """Whether the item the Render Queue tab shows on the pane is the job being rendered.

        The queue item is a finished file, so its band is the whole clip - right for a file nobody is rendering, and a
        lie while that same item is the live job: the pane then shows the render's output, and the band must be the
        render's share (owner, 2026-12-02). Compares the two paths, not the row index: a requeue/reorder must not turn
        the answer into "some other item".
        """
        shown = [str(getattr(self, "_queue_pane_path", None) or ""),
                 str(getattr(self, "_queue_pane_input", None) or "")]
        source = str(getattr(getattr(self, "currentRenderOptions", None), "inputFile", "") or "")
        if not source or not any(shown):
            return False
        # The pane shows the job's OUTPUT once it exists (`_show_queue_item` resolves input -> output), so the
        # identity is the job's INPUT, which the show path records beside it.
        try:
            wanted = os.path.realpath(source)
            return any(os.path.realpath(path) == wanted for path in shown if path)
        except Exception:
            return source in shown

    def _push_preview_state(self) -> None:
        """Feed the controller the facts it cannot see: the pane's numbers, its owners, the probe's frame counts.

        ONE owner per snapshot: `preview.owner.owner_of` is read once here, at the top, and every decision this push
        makes (the backend kind, the produced band, the reach) reads that one object. The frame branches that run on
        their own signals build their own read, at their own frame - a cached owner would go stale exactly where a
        one-frame loan lives.
        """
        controller = getattr(self, "_preview_controller", None)
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        pane = getattr(pane, "previewLabel", None)
        if pane is None:
            return
        owner = _owner_of(self)
        kind = owner.kind
        duration = float(self._clip_duration(owner) or 0.0)
        produced_fraction = self._live_produced_fraction()
        process = getattr(self, "renderProcess", None)
        rendering = process is not None and process.poll() is None
        produced = self._produced_for_band(kind, duration, fraction=produced_fraction, rendering=rendering)
        queue_owns = kind is PreviewBackendKind.QUEUE_FILE
        if queue_owns:
            # The queue item's own file is the axis: its playhead, its length - never the render's numbers behind it.
            playhead = self._queue_pane_playhead()
        else:
            try:
                playhead = float(self._result_playhead(owner))
            except Exception:
                playhead = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        try:
            shown = pane.shown_time() if callable(getattr(pane, "shown_time", None)) else None
        except Exception:
            shown = None
        if shown is not None:
            played = float(shown)
        else:
            played = playhead if queue_owns else float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        if queue_owns:
            # The pane's own (hidden) strip is fed from THIS snapshot, not from a queue-specific `set_progress`: one
            # derivation per number, and the preview's `_progress` is never overwritten by the queue's numbers.
            self._publish_pane_progress(duration, produced, playhead)
        if controller is None:
            return
        from .preview.backends import backend_for

        options = getattr(self, "currentRenderOptions", None)
        source_frames = int(getattr(options, "videoFrameCount", 0) or 0)
        factor = max(1, int(getattr(options, "interpolateTimes", 1) or 1))
        output_frames = int(getattr(self, "max_value", 0) or 0) or source_frames * factor
        frames_done = int(round(float(getattr(self, "currentFrame", 0) or 0) / factor))
        if source_frames > 0:
            frames_done = min(frames_done, source_frames)
        fps = 0.0
        try:
            fps = float(getattr(options, "videoFps", 0.0) or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        if fps <= 0.0:
            try:
                fps = float(getattr(self, "fps", 0) or 0)
            except (TypeError, ValueError):
                fps = 0.0
        owners = (getattr(self, "_live_tail", None) is not None
                  or getattr(self, "_preview_decoder", None) is not None
                  or getattr(self, "_queue_pane_decoder", None) is not None)
        try:
            has_frame = bool(pane.has_frame()) if callable(getattr(pane, "has_frame", None)) else False
        except Exception:
            has_frame = False
        # TWO facts, not one. `has_picture` is "a host exists or a frame is up" and it feeds the controller's PHASE (a
        # press on a queue item must be answerable before its first frame). `picture` is "a frame is on the screen NOW" and
        # it is what the BAR may claim: an empty pane has no mode, so no checked ring (owner, 2026-11-26: "при пустом
        # экране можно зажать пустое место и курсор реально сменится" + "убирать обводку ... показывать в превью ещё
        # нечего").
        has_picture = bool(has_frame or owners or rendering)
        playing = bool(not self._preview_paused and has_picture)
        try:
            mode = str(pane.view_mode()) if callable(getattr(pane, "view_mode", None)) else "single"
        except Exception:
            mode = "single"
        zoom = float(getattr(self, "_preview_zoom", 1.0) or 1.0)
        pane_zoom = getattr(pane, "zoom", None)
        if callable(pane_zoom):
            try:
                # The pane's APPLIED factor (the fit scale at open) is what the zoom buttons step from: stepping from
                # a hard-coded 1.0 would jump a fitted 0.35 picture to 1.25 on the first press.
                zoom = float(pane_zoom())
                self._preview_zoom = zoom
            except Exception:
                pass
        tail = getattr(self, "_live_tail", None)
        decoder = getattr(self, "_preview_decoder", None)
        if kind is PreviewBackendKind.QUEUE_FILE:
            # A queue item is its OWN clock (P3's note, closed in P5): the adapter the session binds must be the
            # queue's, or a press there is judged against the render's position behind the tab.
            decoder = getattr(self, "_queue_pane_decoder", None)
        controller.register_backend(
            kind, backend_for(self, kind, tail=tail, decoder=decoder, host_playable=bool(has_picture)))
        controller.set_backend(kind)
        # Why the fill and the thumb can differ, in words the report can print: an open press is the only case where the
        # thumb is a REQUEST and the fill is the picture. Without this the report could only say "they differ", which is
        # what a screenshot already says.
        ticket = getattr(self, "_press", None)
        if ticket is not None and ticket.open:
            fill_source = "press-open"
        elif shown is not None:
            fill_source = "shown"
        else:
            fill_source = "playhead"
        controller.observe(
            is_playing=playing,
            has_picture=has_picture,
            picture=bool(has_frame),
            playhead=max(0.0, playhead),
            played=max(0.0, played),
            fill_source=fill_source,
            produced=max(0.0, produced),
            duration=duration,
            source_frames=source_frames,
            frames_done=frames_done,
            output_frames=output_frames,
            fps=fps,
            seek_ceiling=self._preview_seek_ceiling(owner, duration),
            mode=mode,
            zoom=zoom,
            zoom_fit=bool(getattr(self, "_preview_zoom_fit", True)),
        )
        # The state is now this tick's truth, and it is the ONE reading the per-second line prints (plan P5): the same
        # numbers the bars paint, so the file cannot describe a pane the user is not looking at.
        state_now = getattr(controller, "state", None)
        state_now = state_now() if callable(state_now) else None
        if state_now is not None:
            self._note_state_snapshot(state_now)

    def _note_state_snapshot(self, state) -> None:
        """One aggregate `snapshot` line per second (plan P5): the dump's keys, read from the state the bars paint.

        The file used to have no per-second reading of the STATE at all - the scrubber's own lines are events (a press,
        a refusal) and every derived number lived only in a widget. This line names the owner, the clip's length, what
        is produced, where the picture is and whether a press ticket is open, so "the band says 20.6 s while the picture
        stands at 8.9 s" is a number in the log instead of an argument over a screenshot. Events are untouched: they are
        the owner's evidence, and telemetry writes them at level 0.
        """
        session = self._preview_session_existing()
        ticket = getattr(session, "ticket", None) if session is not None else None
        epoch = getattr(session, "epoch", None) if session is not None else None
        telemetry.note_snapshot(**{
            "kind": state.backend.value,
            "duration": float(state.duration),
            "produced": float(state.produced),
            "played": None if state.played is None else float(state.played),
            "playhead": float(state.playhead),
            "finished": bool(state.finished()),
            "ticket.open": bool(getattr(ticket, "open", False)) if ticket is not None else False,
            "epoch": None if epoch is None else int(epoch),
        })

    def _wire_preview_strip(self) -> None:
        """Connect the pane's one remaining request signal once, whoever owns the picture.

        `originalRequested` is the LMB compare's ask for the source frame at the playhead. The pane's two
        fraction-valued seek signals (`seekRequested` / `seekBlocked`) were deleted with the painted strip in plan P3:
        every seek in the window is the bar's `SEEK_TO` in seconds, which reaches `_on_preview_seek` through the
        controller. A second connection per pane would run every compare ask twice.
        """
        pane = self.page_handles.proc.previewLabel
        if getattr(self, "_preview_strip_wired_for", None) is pane:
            return
        if hasattr(pane, "originalRequested"):
            try:
                pane.originalRequested.connect(self._on_original_requested)
            except Exception:
                pass
        self._preview_strip_wired_for = pane

    def _start_preview_playback(self, path: str) -> None:
        """Play the finished preview file through our own decoder into the preview pane.

        Replaces the old `QMediaPlayer` stub, which handed a plain QWidget to `setVideoOutput` (no surface at all) and
        wired the scrollbar with two different time units - it could not have shown a frame.
        """
        from .video.decode import VideoDecoder

        try:
            self._stop_preview_playback()
            # A finished preview file is a new source: its frames are a new generation.
            self._next_result_generation()
            # CONTENT time: this decoder reads the render's OWN output, whose container timeline starts at the
            # encoder's B-frame delay (0.083 s on the owner's clip) while its first frame is the source's first.
            # Without this the pane's times, its strip and the LMB compare are all two frames late.
            # Capped to the pane's box, like the queue decoder: the pane cannot show more than that, and a 2880x2160
            # frame costs 24.9 MB of pack + a 33 MB RGBA upload per picture - the cost that kept the paint at ~9 fps
            # while the decoder delivered 24 (measured 2026-11-25).
            # One frame per tick: this decoder runs on the GUI thread, so a burst of due frames lands as several
            # `set_frame` calls before Qt paints ONCE - the pane then shows only the last of the burst and skips the
            # rest (measured: 96 frames delivered, 66 painted, every second picture lost). One per tick leaves the
            # event loop a paint between frames.
            decoder = VideoDecoder(pixel_format="yuv420p10le", content_time=True,
                                   max_size=self._pane_display_box(), max_frames_per_tick=1)
            decoder.frame_ready.connect(lambda frame: self._on_preview_frame(frame, source=FILE))
            decoder.opened.connect(self._on_preview_opened)
            decoder.error.connect(lambda message: log(f"preview decoder: {message}"))
            if not decoder.open(str(path)):
                log(f"preview decoder: cannot open {path}")
                return
            self._preview_decoder = decoder
            # Plan P3d: this decoder publishes ITS OWN first picture (the seek/play below), and a held pane admits
            # that one - the engine buys exactly one frame for the open (`why=paused` in the 2026-12-03 session).
            self._shadow_observe(SourceOpened(Source.FILE), MismatchView())
            # The file this playback plays, kept because the queue tab may CLOSE it to take the pane and the hand-back
            # has to know what to re-open (`_queue_pane_released_playback`).
            self._preview_playback_path = str(path)
            self._queue_pane_released_playback = None
            self._wire_preview_strip()
            if self._preview_paused:
                # A paused preview stands where the picture already was (the render's edge after a live tail), not at
                # 0: `seek` publishes exactly one frame and stays paused.
                decoder.seek(max(0.0, float(getattr(self, "_preview_playhead", 0.0))))
            else:
                decoder.play()
            self._sync_preview_transport()
        except Exception as exc:  # a preview that cannot play must not take the render down
            log(f"preview playback failed: {exc}")

    def _stop_preview_playback(self) -> None:
        self._stop_source_decoder()
        decoder = getattr(self, "_preview_decoder", None)
        # The file is forgotten with the decoder that played it: a path whose decoder is gone is a picture nobody
        # paints, and the queue tab keeps its own copy while it holds the pane (`_queue_pane_released_playback`).
        self._preview_playback_path = None
        if decoder is not None:
            try:
                decoder.close()
            except Exception:
                pass
            self._preview_decoder = None

    # -- the queue pane: the Render Queue tab's own owner of the surface ---------------------------------

    def _queue_owns_pane(self) -> bool:
        """Whether the selected queue item, not the render, is the picture on the pane right now.

        The one predicate every painter asks. The pane has ONE owner: while its tab is current the queue item paints
        (the render's feed and tail drop their frames at the door), and after the hand-back the queue decoder's own
        queued frames are dropped the same way. Painting decisions read the owner's `QUEUE_FILE` kind now; the raw
        flag stays for the queue's own bookkeeping (entering/leaving, row selection) and for the frame gate below.
        """
        return bool(getattr(self, "_queue_pane_owns", False))

    def _compare_source_path(self) -> str:
        """THE file this pane's compare decodes - one answer for the decoder open and the supply's file guard.

        While the queue owns the pane the source is the selected JOB's input (a queue item is the result; its input is
        what it was made from), never the form's `currentRenderOptions.inputFile`, which describes whichever job the
        form was last filled with (possibly another file, or none). Outside the queue tab it is that form field, as
        the render's compare has always used.
        """
        if self._queue_owns_pane():
            source = str(getattr(self, "_queue_pane_input", "") or "")
            if source:
                return source
            # The queue tab's field has no recorded item (an empty field, or the hand-over after the job): the
            # RENDER's input is the pane's source whenever the pane is showing that job's picture - while it runs, and
            # after it ends on the finished output ("source decoder: this pane names no source file" killed the LMB
            # flash at 0.626 s once the render had finished, owner 2026-12-02).
            options = getattr(self, "currentRenderOptions", None)
            render_input = str(getattr(options, "inputFile", "") or "")
            if not render_input:
                return ""
            process = getattr(self, "renderProcess", None)
            if process is not None and process.poll() is None:
                return render_input
            shown = str(getattr(self, "_queue_pane_path", None) or "")
            output = str(getattr(options, "outputPath", "") or "")
            if shown and output:
                try:
                    if os.path.realpath(shown) == os.path.realpath(output):
                        return render_input
                except Exception:
                    if shown == output:
                        return render_input
            return render_input if not shown else ""
        options = getattr(self, "currentRenderOptions", None)
        return str(getattr(options, "inputFile", "") or "")

    def _show_finished_job_on_queue_pane(self) -> None:
        """A finished export on the queue tab: show its PRODUCED OUTPUT, not the pre-render picture.

        `_show_queue_item` resolves a job's input to its output when the job is done; the queue decoder then stamps the
        pane with the tab's current generation, so the LMB flash's source (same generation) is accepted and the pane
        shows what the job actually made. A preview job is not a queue item and is left alone.
        """
        if not bool(getattr(self, "_queue_pane_owns", False)):
            return
        options = getattr(self, "currentRenderOptions", None)
        if options is None or bool(getattr(options, "isPreview", False)):
            return
        source = str(getattr(options, "inputFile", "") or "")
        output = str(getattr(options, "outputPath", "") or "")
        if not source or not output:
            return
        try:
            if not os.path.isfile(output):
                return
        except OSError:
            return
        self._show_queue_item(source)

    def _queue_pane_shows_result(self) -> bool:
        """Whether the pane's picture is a RESULT with a compare - the SINK is the source of truth.

        `preview.sink` knows what is on the pane (`feed`/`tail`/`file`/`queue`/`poster`): a render or a finished
        file is a result whose comparison is the job's input; a queue picture is one only when it is the produced
        output; nothing painted yet is still the live render's result to come (the source decoder may warm). A page
        without a sink (a harness double) keeps the owner-path answer this method had before the sink.
        """
        sink = getattr(self, "_sink", None)
        if sink is not None:
            source = sink.current_source()
            if source == QUEUE_SOURCE:
                shown = str(getattr(self, "_queue_pane_path", None) or "")
                produced = str(getattr(self, "_queue_pane_output", None) or "")
                # ONE path identity: `owner_of` already compares `realpath`s, and a raw string compare here answered
                # "not the result" for the same file reached through another spelling (2026-12-03 review).
                return bool(shown) and os.path.realpath(shown) == os.path.realpath(produced)
            if source in (FEED, TAIL, FILE, "poster"):
                return True
            process = getattr(self, "renderProcess", None)
            return process is not None and process.poll() is None
        shown = str(getattr(self, "_queue_pane_path", None) or "")
        produced = str(getattr(self, "_queue_pane_output", None) or "")
        if bool(shown) and shown == produced:
            return True
        process = getattr(self, "renderProcess", None)
        rendering = process is not None and process.poll() is None
        if not rendering:
            return False
        source = str(getattr(getattr(self, "currentRenderOptions", None), "inputFile", "") or "")
        if not shown:
            return bool(source)
        return self._queue_item_is_the_job()

    def _log_queue_compare_no_result(self) -> None:
        """One line per queue picture: an input with no produced output has nothing to compare against yet."""
        shown = str(getattr(self, "_queue_pane_path", None) or "")
        if getattr(self, "_queue_compare_no_result_for", None) == shown:
            return
        self._queue_compare_no_result_for = shown
        log(f"compare: the queue item {shown!r} has no produced output yet; "
            f"there is nothing to compare against on this pane")

    def _queue_pane_playhead(self) -> float:
        """Where the QUEUE ITEM's picture stands, in ITS file's time - the playhead its bar must show.

        The picture's own name when the pane kept it (`shown_time`: `_on_queue_pane_frame` hands the decoder's PTS),
        else the position the frame path remembered. This never reads `_preview_playhead`: that is the RENDER's
        position, and the hand-back must still find the render standing where it stood.
        """
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        shown_time = getattr(getattr(pane, "previewLabel", None), "shown_time", None)
        if callable(shown_time):
            try:
                named = shown_time()
            except Exception:
                named = None
            if named is not None:
                return max(0.0, float(named))
        return max(0.0, float(getattr(self, "_queue_pane_position", 0.0) or 0.0))

    def _on_inner_tab_changed(self, index: int) -> None:
        """One inner-tab switch: hold the picture, then hand the pane over if the queue tab is involved.

        The owner's rule is "on ANY switch between tabs, playback pauses automatically" (2026-11-24), so the pause is
        not conditional on which tabs are involved - General <-> Encoder Options included. Only the hand-over itself
        is about the queue tab.
        """
        queue_index = getattr(self, "_queue_tab_index", None)
        entering = queue_index is not None and int(index) == int(queue_index)
        leaving = (not entering) and self._queue_owns_pane()
        self._pause_pane_transport()
        if entering:
            self._enter_queue_pane()
        elif leaving:
            self._leave_queue_pane()
        # Plan P3d: the OWNERSHIP event is observed where the ownership flips, not here - `_enter_queue_pane` /
        # `_leave_queue_pane` name the painter before their hand-over can publish (or refuse) a single picture.

    def _pause_pane_transport(self) -> None:
        """Pause whoever paints: the tail, the finished-file playback and the queue decoder, in one place."""
        if not bool(getattr(self, "_preview_paused", True)):
            # The shipped handler already pauses every owner and repaints the toggle; reusing it keeps one pause path.
            self._on_preview_pause_toggled(True)
            return
        # The flag and the decoders can DISAGREE, and while they do a tab switch pauses nothing: the hand-back installs
        # the render's playback held (`_repaint_render_owner`) while the transport still reads "playing", and a Play
        # pressed behind the queue tab never reaches the render's decoder (`on_preview_pause_toggled` holds it because
        # `queue_owns`). A decoder that is nevertheless PLAYING is a publisher this switch must stop - `pause()` says
        # nothing when the two already agree (measured live 2026-11-27: the finished file painted for 16 s after the
        # switch into an empty Render Queue tab).
        playback = getattr(self, "_preview_decoder", None)
        if playback is not None:
            try:
                playback.pause()
            except Exception as exc:
                log(f"preview transport: pause failed ({exc})")
        decoder = getattr(self, "_queue_pane_decoder", None)
        if decoder is not None:
            try:
                decoder.pause()
            except Exception as exc:
                log(f"queue pane: pause failed ({exc})")
        self._update_display_wanted()

    def _enter_queue_pane(self) -> None:
        """The queue tab now owns the pane: the remembered item at its playhead, or an EMPTY field."""
        self._reset_press_for_job()
        self._queue_pane_owns = True
        # Plan P3d: the tab IS this pane's owner from the line above, and the engine has to know it BEFORE the
        # hand-over publishes anything: the item's seek, an empty field's clear and a hand-back seek all reach the
        # pane from here, and the first picture gated as the queue's would otherwise be judged against the painter
        # this tab just covered (live 2026-12-03: `pane owner source=queue`, then `frame engine=refuse page=admit
        # why=source`). `_shadow_owner_view` reports the OWNER table's answer, not the sink's last painter.
        self._shadow_observe(TabChanged(queue_shows_item=True), self._shadow_owner_view())
        # The strip's signals are wired by the render owners (`_prepare_display_state`, the tail, the finished-file
        # playback), so on an instance that has not rendered yet the queue item's strip was deaf: a press was accepted by
        # the widget and emitted into nothing (measured live 2026-11-24: the queue item showed its first frame and a press
        # at 40 % left the playhead at 0.0 with no `seek:` line at all). Wiring here is idempotent.
        self._wire_preview_strip()
        path = self._queue_selection()
        if path:
            self._show_queue_item(path)
            self._follow_queue_source()
        else:
            self._take_the_empty_field()
        self._sync_preview_transport()

    def _queue_jobs(self) -> list:
        """The queue's jobs, as a plain list; empty when a tab was wired by hand (no queue object)."""
        queue = getattr(getattr(self, "parent", None), "renderQueue", None)
        getter = getattr(queue, "getQueue", None)
        if not callable(getter):
            return []
        try:
            return list(getter() or [])
        except Exception:
            return []

    def _queue_selection(self) -> str | None:
        """The item the queue tab may show: the remembered path, while the queue still HOLDS that file.

        The selection memory is the path, not the row (`_on_queue_row_changed(-1)` keeps it on purpose), so a queue
        that was cleared or rebuilt would otherwise re-open a file nobody queued any more: the tab painted a picture
        for an item that no longer exists, which read as "the empty field is not empty" (measured live 2026-11-27,
        row `cleared pane`). A tab wired by hand (no queue object) keeps the old answer - the memory is all it has.

        The answer is the path to SHOW: a remembered input whose job has since produced its output is re-resolved to
        that output here, so returning to the tab shows the result the compare belongs to (never a stale input).
        """
        path = str(getattr(self, "_queue_pane_path", None) or "")
        if not path:
            return None
        queue = getattr(self.parent, "renderQueue", None)
        getter = getattr(queue, "getQueue", None)
        if not callable(getter):
            return path
        try:
            items = list(getter() or [])
        except Exception:
            return path
        for job in items:
            input_path, shown_path = self._queue_job_paths(job)
            if path in (input_path, shown_path):
                self._queue_pane_input = input_path
                self._queue_pane_output = shown_path if shown_path != input_path else None
                return shown_path
        log(f"queue pane: the remembered selection {path!r} is no longer queued; the field stays EMPTY")
        return None

    def _take_the_empty_field(self) -> None:
        """Nothing to show on the queue tab: EMPTY the pane and leave no publisher behind it.

        An empty field is empty only if nobody paints it. The previous owner can still be publishing: a finished
        preview file's decoder keeps delivering frames after the job it belonged to (that is what "the render keeps
        painting after I switched" was, measured live 2026-11-27). So the tab CLOSES that playback rather than pausing
        it - a paused decoder is still able to deliver a frame it emitted before the pause - and keeps the FILE, not
        the decoder, for the hand-back (`_repaint_render_owner` re-opens it at the render's own head).

        A tail is paused, not stopped: it belongs to the render, which has to paint again on the way back. A playback
        tail (one the Play button created for a finished job) is stopped like the decoder - it is the same publication.
        """
        tail = getattr(self, "_live_tail", None)
        playback_tail = bool(getattr(self, "_playback_tail", False))
        playback_file = str(getattr(self, "_preview_playback_path", None) or "")
        if getattr(self, "_preview_decoder", None) is not None or playback_tail:
            self._queue_pane_released_playback = playback_file or None
            self._stop_preview_playback()
            if playback_tail:
                self._stop_live_tail()
            tail = getattr(self, "_live_tail", None)
        if tail is not None:
            try:
                tail.set_paused(True)
            except Exception as exc:
                log(f"queue pane: pausing the tail failed ({exc})")
        self._update_display_wanted()
        self._clear_pane()

    def _leave_queue_pane(self) -> None:
        """Give the pane back to the render owner at ITS position, and stop the queue decoder entirely."""
        self._reset_press_for_job()
        self._remember_queue_position()
        self._queue_pane_owns = False
        # Plan P3d: the painter the tab covered owns the pane from the line above, and the engine hears it BEFORE the
        # hand-back runs - a synchronous tail/file seek or a clear repaints from inside `_repaint_render_owner`, and
        # that picture is the RESTORED painter's.
        self._shadow_observe(TabChanged(queue_shows_item=False), self._shadow_owner_view())
        self._stop_queue_decoder()
        self._repaint_render_owner()
        self._sync_preview_transport()

    def _on_queue_row_changed(self, row: int) -> None:
        """A queue row was selected (a click, or the list's own selection move): that file goes on the pane.

        `-1` is what the list emits when it is rebuilt or cleared, not a selection: a cleared queue empties the pane
        (nothing it shows is still queued) and any other rebuild leaves the picture alone. A row outside the queue (a
        stale signal after a removal) is dropped rather than guessed at. A selection must not paint while another tab
        is current - the render owns the pane there.
        """
        try:
            row = int(row)
        except (TypeError, ValueError):
            return
        queue = getattr(self.parent, "renderQueue", None)
        items = list(getattr(queue, "getQueue", lambda: [])() or [])
        if row < 0:
            # `-1` is the list saying "nothing is current" (a rebuild, or the queue emptied). A cleared queue must not
            # leave a picture of an item that is gone on the pane; the remembered PATH is kept - it is the selection
            # memory, not the row.
            if self._queue_owns_pane() and not items:
                self._clear_pane()
            return
        if not 0 <= row < len(items):
            return
        job = items[row]
        input_path, shown_path = self._queue_job_paths(job)
        if not input_path:
            return
        # BOTH paths for the selected row: the job's input is the compare's source, the shown path is what the pane
        # opens (the job's result once it is produced, its input until then). `_queue_pane_path` stays the path ACTUALLY
        # opened - it is the per-path playhead key (`_queue_pane_positions`).
        self._queue_pane_input = input_path
        self._queue_pane_output = shown_path if shown_path != input_path else None
        self._queue_pane_path = shown_path
        if not self._queue_owns_pane():
            return
        self._show_queue_item(input_path)
        self._follow_queue_source()

    def _follow_queue_source(self) -> None:
        """Point the compare's own decoder at THIS picture's source; reopen when another file was open.

        The compare mode can stay on across a selection change (the owner clicks row B while `split` is showing row A).
        The decoder then still decodes A's input, and its pictures would be offered for B's moments: stop it, and open
        the new source right away when a compare mode is on (a warm path for the picture actually on the pane).
        """
        if not self._queue_owns_pane():
            return
        wanted = self._compare_source_path()
        if not wanted or getattr(self, "_source_decoder", None) is None:
            return
        if str(getattr(self, "_source_decoder_path", None) or "") == wanted:
            return
        self._stop_source_decoder()
        if self._compare_mode_active():
            self._open_source_decoder()

    def _compare_mode_active(self) -> bool:
        """Whether the pane is in a compare mode right now (the one question that makes a reopen worth its cost)."""
        pane = getattr(getattr(self, "page_handles", None), "proc", None)
        mode = getattr(getattr(pane, "previewLabel", None), "view_mode", None)
        if not callable(mode):
            return False
        try:
            return mode() != "single"
        except Exception:
            return False

    def _queue_job_paths(self, job) -> tuple[str, str]:
        """`(input, shown)` for a queue job: its OUTPUT when `done` and that file exists, else its INPUT.

        The pane's picture for a finished job is the result that job produced - the one picture a compare can be
        against. A pending/rendering/failed job has no result yet, so its input is what the tab has always shown.
        """
        input_path = str(getattr(job, "inputFile", "") or "")
        output_path = str(getattr(job, "outputPath", "") or "")
        done = str(getattr(getattr(job, "state", None), "status", "") or "") == "done"
        if done and output_path:
            try:
                if os.path.isfile(output_path):
                    return input_path, output_path
            except OSError:
                pass
        return input_path, input_path

    def _show_queue_item(self, path: str) -> None:
        """One decoder on the selected file, held at its remembered playhead (`self._queue_pane_positions`).

        Re-entering the same path reuses the open decoder; a different file closes the previous one first, so exactly
        one queue decoder exists. Decoding happens at the PANE's box (`_pane_display_box`), never at the file's own
        resolution - see `VideoDecoder(max_size=...)`.

        `path` may be a job's INPUT: a finished job is shown as its OUTPUT (the result the pane's compare is against),
        so the job is resolved here as well - `_on_queue_row_changed` and the hand-back both land on this one funnel.
        """
        path = str(path or "")
        for job in self._queue_jobs():
            input_path, shown_path = self._queue_job_paths(job)
            if path and path == input_path:
                self._queue_pane_input = input_path
                self._queue_pane_output = shown_path if shown_path != input_path else None
                path = shown_path
                break
        if not path:
            self._queue_pane_path = None
            self._reset_press_for_job()
            self._clear_pane()
            return
        if path != getattr(self, "_queue_pane_path", None):
            # Another item on the pane is another job: a press that was open on the previous file cannot answer here.
            self._reset_press_for_job()
        self._queue_pane_path = path
        position = float(self._queue_pane_positions.get(path, 0.0) or 0.0)
        if self._queue_pane_decoder is None or self._queue_pane_decoder_path != path:
            self._stop_queue_decoder()
            decoder = self._new_queue_decoder()
            if decoder is None:
                self._clear_pane()
                return
            try:
                opened = decoder.open(path)
            except Exception as exc:
                opened = False
                log(f"queue pane: cannot open {path!r} ({exc})")
            if not opened:
                log(f"queue pane: cannot open {path!r}")
                try:
                    decoder.close()
                except Exception:
                    pass
                self._clear_pane()
                return
            self._queue_pane_decoder = decoder
            self._queue_pane_decoder_path = path
            # A different picture on the pane: the crop reason and the "nothing to compare" line are per picture, so
            # a new job gets its own honest line instead of inheriting the previous job's silence.
            self._source_crop_unknown_logged = False
            self._queue_compare_no_result_for = None
            # A queue item is a different file: its frames are a new result generation.
            self._next_result_generation()
            # Plan P3d: the seek below publishes this decoder's own held picture; the engine admits that one open.
            self._shadow_observe(SourceOpened(Source.QUEUE), MismatchView())
        decoder = self._queue_pane_decoder
        try:
            decoder.pause()
        except Exception as exc:
            log(f"queue pane: pause failed ({exc})")
        self._queue_pane_position = position
        try:
            # A paused seek publishes exactly one frame at the target and stays held: the remembered position is shown,
            # playback does not start by itself (the transport's own rule for this pane).
            decoder.seek(position)
        except Exception as exc:
            log(f"queue pane: seek to {position:.3f}s failed ({exc})")
        # The owner changed with the field (an empty field may have answered `may_want` for a live render):
        # re-assert the request byte for the item now on the pane.
        self._update_display_wanted()

    def _new_queue_decoder(self):
        """Build the queue decoder at the pane's box; `None` when this build has no `max_size` (an older decoder).

        CONTENT time, like the finished-file playback (`_start_preview_playback`) and the compare's own source decoder.
        A render's output container starts at the encoder's B-frame delay (0.083 s = two frames at 24 fps on the owner's
        clip) while its first frame is the SOURCE's first: a decoder opened on the container's own PTS names every
        picture two frames late, so the pane asks the LMB compare for 0.083 s when it is showing the source's 0.000 s
        frame - the pane's half-frame guard then refuses that picture (owner's live capture, 2026-12-02: "asked for the
        source at 0.083s ... the source frame is 0.000s idx=0 ... -> gap", and single never painted the original). It
        also makes the frame ORDINAL right, which is what the `.srcpts` sidecar is indexed by (`decode._pack` derives it
        from the same content time) - on a file whose sidecar exists this named a picture two frames ahead of the one
        on screen.
        """
        from .video.decode import VideoDecoder

        try:
            decoder = VideoDecoder(pixel_format="rgb24", max_size=self._pane_display_box(), content_time=True)
        except TypeError:              # a decoder without the cap: full resolution, still one painter
            decoder = VideoDecoder(pixel_format="rgb24", content_time=True)
        decoder.frame_ready.connect(self._on_queue_pane_frame)
        decoder.opened.connect(self._on_queue_pane_opened)
        decoder.error.connect(lambda message: log(f"queue pane: {message}"))
        return decoder

    def _on_queue_pane_opened(self, duration: float, fps: float, frames_total: float) -> None:
        self._queue_pane_duration = float(duration) or 0.0

    def _on_queue_pane_frame(self, frame) -> None:
        """One frame from the queue decoder: painted only while the queue tab still owns the pane.

        `frame_ready` is delivered queued, so a decoder closed by a tab switch can deliver a frame it emitted before
        the close. That frame has no owner any more and is dropped: the hand-back is the rule, not the delivery order.
        The raw ownership flag is the right read HERE and only here: this is a FRAME gate (does the picture that just
        arrived still have a painter), while every decision about the pane reads the owner's `QUEUE_FILE` kind.
        """
        self._shadow_frame_admitted = False
        sink = getattr(self, "_sink", None)
        if sink is not None:
            if not sink.accepts(QUEUE_SOURCE):
                _shadow_frame(self, QUEUE_SOURCE)
                return
        elif not self._queue_owns_pane():
            _shadow_frame(self, QUEUE_SOURCE)
            return
        if frame is None:
            return                      # no picture arrived: no FrameArrived for the shadow either
        from PySide6.QtGui import QImage

        path_started = time.perf_counter()
        # ONE copy, not two: `bytes()` already owns a private buffer, so the QImage is built over it and only the CROP
        # (or the whole frame when there is no crop) is copied. The first cut copied the full 1440p frame and then
        # copied the crop out of it - 12 MB of memcpy per source frame at 24 fps for nothing.
        raw = bytes(frame.buffer)
        image = QImage(raw, frame.width, frame.height, frame.stride, QImage.Format.Format_RGB888)
        pane = self.page_handles.proc.previewLabel
        if hasattr(pane, "set_frame") or hasattr(pane, "set_result"):
            _pane_result(self, pane, getattr(frame, "pts", None), image, source=QUEUE_SOURCE,
                              index=getattr(frame, "index", None),
                              gui_ms=(time.perf_counter() - path_started) * 1000.0)
        elif hasattr(pane, "setPixmap"):
            pane.setPixmap(self.getRoundedPixmap(QtGui.QPixmap.fromImage(image), corner_radius=10))
        pts = float(getattr(frame, "pts", 0.0) or 0.0)
        self._queue_pane_position = pts
        path = getattr(self, "_queue_pane_path", None)
        if path:
            self._queue_pane_positions[path] = pts
        # A press on the queue item is answered by the frame its decoder publishes: the session closes the ticket on
        # the picture, the same closure the tail and the finished file use (plan P4).
        session_of = getattr(self, "_press_session", None)
        if callable(session_of):
            from .preview.session import Painted

            try:
                session_of().observe(Painted(media_time=pts, index=getattr(frame, "index", None)))
            except Exception:
                pass
        # The queue's numbers reach the bar through the SNAPSHOT (one derivation: its own length is the axis and a
        # finished item is fully produced). The pane's hidden strip is fed from that same snapshot inside
        # `_push_preview_state`, so there is no queue-specific `set_progress` left to overwrite the preview's
        # `_progress` on the pane the next owner paints.
        self._push_preview_state()
        _shadow_frame(self, QUEUE_SOURCE)

    def _remember_queue_position(self) -> None:
        path = getattr(self, "_queue_pane_path", None)
        if path:
            self._queue_pane_positions[path] = float(getattr(self, "_queue_pane_position", 0.0) or 0.0)

    def _stop_queue_decoder(self) -> None:
        """Release the queue decoder: nothing decodes while the queue tab does not own the pane."""
        decoder = getattr(self, "_queue_pane_decoder", None)
        self._queue_pane_decoder = None
        self._queue_pane_decoder_path = None
        if decoder is not None:
            try:
                decoder.close()
            except Exception:
                pass

    def _repaint_render_owner(self) -> None:
        """Hand the pane back to whoever followed the render, standing where IT stood.

        Four possible render owners, checked in the order the pane's painters are installed: the live tail (a
        preview), the finished-file decoder (after a preview job), the finished file the queue tab CLOSED to take an
        empty field, and the display feed (an export). The position is the render's own - the produced edge for a live
        feed/tail, the held playhead (`_preview_playhead`) for a finished file - never the queue item's playhead the
        pane was just showing.
        """
        tail = getattr(self, "_live_tail", None)
        # One shot: whichever owner answers below consumes the file the tab set aside.
        released = str(getattr(self, "_queue_pane_released_playback", None) or "")
        self._queue_pane_released_playback = None
        if tail is not None:
            target = self._render_head_seconds(tail)
            try:
                if target > 0.0:
                    tail.seek(target, attempt_past_edge=True)
                tail.set_paused(True)
            except Exception as exc:
                log(f"queue pane: handing back to the tail failed ({exc})")
            return
        decoder = getattr(self, "_preview_decoder", None)
        if decoder is not None:
            try:
                decoder.pause()
                decoder.seek(max(0.0, float(getattr(self, "_preview_playhead", 0.0) or 0.0)))
            except Exception as exc:
                log(f"queue pane: handing back to the finished file failed ({exc})")
            return
        if released:
            # The tab closed this playback on the way IN (nothing to show on the queue tab), so the render's picture
            # comes back from that same file at the render's own head: `_preview_playhead` is untouched by the queue
            # item (its frames write `_queue_pane_position`), so this is neither 0 nor the item's position. Held,
            # like every other hand-back: the owner's rule is that a tab switch pauses.
            self._preview_paused = True
            self._start_preview_playback(released)
            if getattr(self, "_preview_decoder", None) is not None:
                return
            log(f"queue pane: the render's file {released!r} could not be re-opened; falling back to the feed")
        reader = getattr(self, "_display", None)
        if reader is not None and bool(getattr(reader, "attached", False)):
            clip = self._clip_duration()
            fraction = self._live_produced_fraction()
            if fraction <= 0.0 and clip > 0.0:
                fraction = min(1.0, max(0.0, float(getattr(self, "_preview_playhead", 0.0) or 0.0) / clip))
            if self._request_display_seek(fraction, hold=True):
                return
        # No render owner at all: nobody may paint a queue item outside its tab.
        self._clear_pane()

    def _render_head_seconds(self, tail) -> float:
        """The head the renderer has reached, for a hand-back: produced share x clip length, else the tail's edge."""
        clip = self._clip_duration()
        produced = self._live_produced_fraction()
        if clip > 0.0 and produced > 0.0:
            return produced * clip
        return float(getattr(tail, "produced_seconds", 0.0) or 0.0)

    def _clear_pane(self) -> None:
        """The EMPTY field: no picture and no markers (the field a queue tab shows before anything was selected).

        The render's own playhead is deliberately NOT reset: it is where the render owner stands when the pane is
        handed back to it, and zeroing it here would lose the position the owner asked to keep.
        """
        pane = getattr(getattr(self.page_handles, "proc", None), "previewLabel", None)
        if pane is None:
            # The OWNER's answer, not the sink's: `clear()` empties the sink's painter (`_current_source = None`) by
            # definition, so comparing the engine's source with it would report a disagreement the page created itself.
            self._shadow_observe(Cleared(), self._shadow_owner_view())
            return
        try:
            # The pane's PUBLIC clear, first: `set_result(None)` empties the picture, drops the pair AND refuses a
            # source offered for a moment from before the clear (CODE_PATTERNS §12). The rest are adapters for panes
            # that predate that API (a harness double, the raster `ImageLabel`).
            sink = getattr(self, "_sink", None)
            if sink is not None:
                sink.clear()          # the explicit empty: the sink drops its held picture too
            clearer = getattr(pane, "set_result", None)
            if callable(clearer):
                clearer(None)
            else:
                setter = getattr(pane, "set_frame", None)
                if callable(setter):
                    setter(None)
                elif hasattr(pane, "clear"):
                    pane.clear()
                elif hasattr(pane, "setPixmap"):
                    pane.setPixmap(QtGui.QPixmap())
        except Exception:
            pass
        self._queue_pane_position = 0.0
        try:
            if hasattr(pane, "set_progress"):
                pane.set_progress(rendered=0, total=0, playhead=0.0, duration=0.0)
        except Exception:
            pass
        self._shadow_observe(Cleared(), self._shadow_owner_view())

    def _preview_session(self):
        """The pane's press session: the controller's one, or a page-local one for a tab wired by hand.

        The page does not create press records itself any more (plan P1): the session owns the ticket and the epoch.
        A tab built without a controller (the harness's `object.__new__` style, the pane's own legacy strip signal)
        still gets a session, so the routing below has one code path. Every access re-points the session's `dump()`
        at THIS page's read (plan P5), so the debug channel never describes a pane with another page's facts.
        """
        session = self._preview_session_existing()
        if session is None:
            from .preview.session import PreviewSession

            session = PreviewSession()
            self._preview_session_local = session
        self._attach_dump_source(session)
        return session

    def _preview_session_existing(self):
        """The pane's session if one ALREADY exists, else None - a read that never creates one.

        The debug dump and the aggregate log line must be able to say "no session" instead of conjuring one: reading
        the pane is not the same act as pressing it.
        """
        controller = getattr(self, "_preview_controller", None)
        getter = getattr(controller, "session", None)
        session = getter() if callable(getter) else None
        if session is not None:
            return session
        return getattr(self, "_preview_session_local", None)

    def _attach_dump_source(self, session) -> None:
        """Point `session.dump()` at this page's one read (plan P5); idempotent, and the dump itself writes nothing."""
        setter = getattr(session, "set_dump_source", None)
        if callable(setter):
            setter(self._preview_dump_facts)

    def _preview_dump_facts(self) -> dict:
        """The page's half of `PreviewSession.dump()` (plan P5): ONE read of what the session cannot see.

        Reads the one owner decision, the controller's state and the scrubber's own last paint, and writes nothing: no
        widget is asked to paint, no ticket is moved, no state is pushed. The numbers are the state's - the same object
        the bars are painted from - so the dump cannot disagree with what the user sees.
        """
        owner = _owner_of(self)
        controller = getattr(self, "_preview_controller", None)
        getter = getattr(controller, "state", None)
        state = getter() if callable(getter) else None
        return {
            "kind": owner.kind.value,
            "duration": float(getattr(state, "duration", 0.0) or 0.0),
            "produced": float(getattr(state, "produced", 0.0) or 0.0),
            "played": None if getattr(state, "played", None) is None else float(state.played),
            "playhead": float(getattr(state, "playhead", 0.0) or 0.0),
            "finished": bool(state.finished()) if state is not None else None,
            "paint": self._preview_paint_record(),
            "owner": {
                "kind": owner.kind.value,
                "may_paint": bool(owner.may_paint),
                "may_want": bool(owner.may_want),
                "may_seek_any": bool(owner.may_seek_any),
                "has_clock": owner.clock is not None,
                "has_surface": owner.surface is not None,
            },
        }

    def _preview_paint_record(self):
        """What the scrubber last painted (`scrub_report()["paint"]`), or None when this pane has no scrubber."""
        timeline = getattr(getattr(self, "_preview_controls", None), "timeline", None)
        report = getattr(timeline, "scrub_report", None)
        if not callable(report):
            return None
        try:
            return report().get("paint")
        except Exception:
            return None

    def _press_session(self):
        """The pane's session with THIS page's landing-line formatter attached (plan P4).

        The session owns the closure (a painted answer, the deadline, a job change); the page only formats the one line
        the owner reads. Idempotent: `set_settle` is a plain assignment, so every access re-points it at the same bound
        method of this page.
        """
        session = self._preview_session()
        setter = getattr(session, "set_settle", None)
        if callable(setter):
            setter(self._on_preview_settled)
        return session

    def _on_preview_settled(self, settle) -> None:
        """Format the owner's landing line for a ticket the SESSION closed - the page decides nothing here.

        `asked` / `landed` / the turnaround come from the session (the picture's own time and the moment the ticket
        ended); the text below is the same line, with the same numbers, the owner has read since 2026-11-24. A deadline
        that closed the press says so with the same `NOT the asked frame (gave up)` tail.
        """
        asked = getattr(settle, "asked", None)
        if asked is None:
            return
        landed = getattr(settle, "landed", None)
        if landed is None:
            landed = float(getattr(self, "_preview_playhead", 0.0) or 0.0)
        asked = float(asked)
        landed = float(landed)
        turnaround_ms = getattr(settle, "turnaround_ms", None)
        timing = "" if turnaround_ms is None else f", {float(turnaround_ms):.0f} ms"
        verdict = "" if bool(getattr(settle, "matched", False)) else ", NOT the asked frame (gave up)"
        log(f"seek: press wanted {asked:.3f}s, the picture landed at {landed:.3f}s "
            f"(delta {landed - asked:+.3f}s{timing}{verdict})")
        # The press is answered (or gave up): the next picture is an ordinary one, not the answer to this press.
        self._seek_watch = None
        self._seek_pressed_at = None
        self._seek_generation = None

    def _tick_press_deadline(self) -> None:
        """Report the tick's monotonically increasing time to the press session (the 100 ms clock, plan P4).

        The deadline lives in the session; this is the page's only job in it - tell it that time passed, so a press
        whose frame never lands cannot hold the marker on the requested time forever.

        It runs on the tick's clock, which is the GUI thread (`updateProcessTab` is queued there - measured, see
        `startGUIUpdate` and `test_preview_state_tick.py::test_the_tick_body_runs_on_the_gui_thread`), so the session's
        deadline and the playhead it releases are read and written on one thread.
        """
        session_of = getattr(self, "_press_session", None)
        if not callable(session_of):
            return
        try:
            session = session_of()
        except Exception:
            return
        check = getattr(session, "check_deadline", None)
        if callable(check):
            try:
                check()
            except Exception:
                pass

    def _reset_press_for_job(self) -> None:
        """Close the pane's open ticket because the JOB changed: a press cannot outlive it.

        A job change is a new tail (`_start_live_tail`), the end of the painters (`_end_job_painters`) or the queue
        hand-over (entering/leaving the queue tab, selecting another item). The session closes its own ticket on the
        `JobChanged` event; the page drops its reference so `_result_playhead` can never answer with the old job's
        `target_s` - the marker falls back to the picture (`shown_time`) immediately.
        """
        session_of = getattr(self, "_press_session", None)
        if callable(session_of):
            from .preview.session import JobChanged

            try:
                session_of().observe(JobChanged())
            except Exception:
                pass
        self._press = None
        self._seek_watch = None
        self._seek_pressed_at = None
        self._seek_generation = None

    def _on_preview_seek(self, fraction: float) -> bool:
        """Route a press or a drag on the strip; a REFUSED press changes nothing (no token, no register). Logic: `seek`.

        Returns the ROUTE's answer (audit §6.4): True when a route took the press, False on every refusal path. The
        page is the host the adapter calls, so this value is what `PreviewSession.seek_to` and the controller read - a
        refused press must not look accepted. The shadow sees the same answer after the route ran; it never mints.
        """
        before = int(getattr(self, "_result_generation", 0))
        served = bool(seek.on_preview_seek(self, fraction))
        after = int(getattr(self, "_result_generation", before))
        # The press is made under the epoch it was made in; the page's mint inside the route has already been
        # announced to the engine (`SerialMinted`, from `_next_result_generation`), so the engine's own press-mint
        # cannot run ahead of the page's. `_seek_generation` is the generation the ask went out with - the fact a
        # held pane's answer is judged by - and it is read AFTER the route, like the mint.
        self._shadow_observe(Press(serial=before, served=served,
                                   seek=getattr(self, "_seek_generation", None)),
                             self._shadow_view(minted=after != before))
        return served

    def _request_display_seek(self, fraction: float, *, hold: bool) -> bool:
        """Ask the running render for one frame at `fraction`; True when the request went out. Logic: `seek`.

        The ask is REMEMBERED here because a rendered pane can be empty for a while after it: a request written before
        the renderer attaches is that process's baseline and is never acted on (see `_display_loan_fraction`), so the
        tick re-asks until a picture answers it (`_renew_start_loan`).
        """
        sent = seek.request_display_seek(self, fraction, hold=hold)
        if sent:
            self._display_loan_fraction = float(fraction)
            self._display_loan_at = time.monotonic()
            # Plan P3d: the ask IS the fact, and its generation is the only thing that makes it decidable - the
            # engine's loan must follow the generation this write went out with.
            self._shadow_loan_asked(float(fraction))
        return sent

    #: How long an unanswered one-frame loan waits before it is written again.
    #:
    #: The first write is almost always the renderer's BASELINE (a render spends seconds importing and loading its
    #: engine before it attaches the seek block), and the first write AFTER it attaches is the one it acts on. The
    #: window is deliberately shorter than a person's patience and longer than a keyframe rewind (~176 ms median, 321
    #: p95 measured), so a slow answer is never doubled: the moment a picture lands, the loan is closed (`pending`) and
    #: this stops asking.
    START_LOAN_RETRY_S = 1.0

    def _renew_start_loan(self) -> None:
        """Ask again for the one frame a HELD pane stands on, while no picture answers the ask.

        The defect this closes, measured in the owner's own session (2026-12-02): the start holds the pane at 0 s and
        asks for frame 0, but the ask is written right after `Popen` - seconds before the backend exists as a
        process, let alone attaches the seek block. `SeekState.pending()` only acts on a generation NEWER than the one
        it saw at attach, so that first request is silently consumed as the baseline; `_display_seek_pending` then stays
        set for the whole render and the frame gate refuses every published picture (`seek_answer=None` is a streaming
        frame, not an answer to a seek), leaving the pane EMPTY - log.txt said `preview: the pane holds frame 0 after
        the start (paused)` and then not one frame. Asking again is the whole repair: the next write is a generation the
        attached renderer has not acted on yet, it decodes frame 0 and the gate paints it.

        "Answered" is `_display_loan_paid` - a picture that NAMED this ask reached the pane - and nothing
        else: the pane can still be showing the PREVIOUS job's frame when the next one starts, so a picture on
        the plate is not evidence that this loan was paid. Only the LOAN is renewed, never a human press: a
        press owns its own `seek decide`/`turnaround` pair (one decision per press, `LIVE-TESTING.md`) and the
        session's deadline to close it.

        The renewal WAITS for the renderer to produce (`currentFrame > 0`): before the backend's first rendered
        frame, the seek block is not attached yet and every write is its baseline - measuring that live
        (2026-12-02) the once-a-second renewal wrote eleven generations during one 11 s render, each of them
        superseding the answer to the previous one (`_picture_answers_seek` refuses an answer older than the
        newest ask), so the pane followed the render instead of holding frame 0. After the first frame, ONE ask
        is enough and is acted on; the counter is a bound for a lost write, not a poll.
        """
        if bool(getattr(self, "_display_loan_paid", False)):
            return
        fraction = getattr(self, "_display_loan_fraction", None)
        if fraction is None:
            return
        if int(getattr(self, "currentFrame", 0) or 0) <= 0:
            return                  # the renderer has produced nothing: a write now is its attach-time baseline
        if int(getattr(self, "_display_loan_asks", 0) or 0) >= 3:
            return                  # a bounded number of asks: a poll would supersede its own answer
        if time.monotonic() - float(getattr(self, "_display_loan_at", 0.0) or 0.0) < self.START_LOAN_RETRY_S:
            return
        ticket = getattr(self, "_press", None)
        if ticket is not None and getattr(ticket, "open", False):
            return                  # a press owns its ask; the loan does not double it
        if getattr(self, "_seek_pressed_at", None) is not None:
            return                  # a strip press is in flight: its own route and settle line own the answer
        if not seek.request_display_seek(self, float(fraction), hold=True):
            return                  # no process, no block, no clip length: nothing would answer
        self._display_loan_at = time.monotonic()
        # A re-ask writes a NEW generation, superseding the answer to the previous one: the engine's ask follows it.
        self._shadow_loan_asked(float(fraction))
        self._display_loan_asks = int(getattr(self, "_display_loan_asks", 0) or 0) + 1
        if not getattr(self, "_display_loan_retried", False):
            self._display_loan_retried = True
            log("preview: the one-frame loan has not been answered yet (the renderer attaches after its engine "
                "load); asking again until it paints")

    def _live_timeline(self, edge: float) -> float:
        """The whole timeline a strip fraction is a share of, for the live tail.

        The clip's own length when the job knows it (`videoFrameCount / videoFps`): the strip's white band is
        `currentFrame / max_value`, i.e. the produced share of THAT length, so a press at 30 % has to mean 30 %
        of it or the marker lands somewhere the finger did not. `edge / produced` is only the fallback: it is
        exact while the tail stands on the produced edge, and a HELD pane does not - it stops polling, so `edge`
        freezes at the last frame it published while the renderer (and the band) keeps going. Recomputing the
        timeline from that frozen edge made the same finger position mean a different second on every press.

        Returns 0.0 when neither is known: the caller then has nothing honest to seek to.
        """
        clip = self._clip_duration()
        if clip > 0.0:
            return float(clip)
        produced = self._live_produced_fraction()
        return float(edge) / produced if produced > 0.0 else float(edge)

    def _live_produced_fraction(self) -> float:
        """The share of the timeline the renderer has produced, from the same counters the strip fills with."""
        rendered = float(self.currentFrame or 0)
        total = float(self.max_value or 0)
        if total <= 0:
            return 0.0
        return max(0.0, min(1.0, rendered / total))

    def _live_duration_estimate(self) -> float:
        """The timeline length the strip draws its playhead against, so the marker is a place on the clip.

        The clip's own length when the job knows it: the band is the produced share of it (`_live_produced_fraction`),
        and the seek maps a press with the same number (`_live_timeline`), so press, marker and band share one axis.
        Otherwise `edge seconds / share produced` is the estimate: exact while the renderer emits frames uniformly,
        which is what the strip's own `rendered/total` fill already assumes. A live render with no frame yet reports
        0, and the strip hides a marker it cannot place honestly.
        """
        live = getattr(self, "_live_tail", None)
        if live is None:
            return 0.0
        clip = self._clip_duration()
        if clip > 0.0:
            return float(clip)
        edge = float(getattr(live, "produced_seconds", 0.0) or 0.0)
        produced = self._live_produced_fraction()
        if edge <= 0.0 or produced <= 0.0:
            return 0.0
        return edge / produced

    def _open_source_decoder(self) -> bool:
        """Open the compare's source decoder (own thread, pane-boxed, content time). True when one is ready.

        Factored out of `_on_original_requested` so the FIRST switch to a compare mode does not pay for it: opening a
        1440p file costs a few hundred milliseconds on top of the first seek, which the owner felt as "пролаг больше
        секунды" when switching to side by side (2026-11-26). `_warm_source_decoder` opens it while the preview settles.

        The body must stay OUTSIDE the early-return guard. The first cut of this split left it indented under
        `return True`, so the method answered "ready" without ever creating a decoder: `_source_decoder` stayed None, the
        pool stayed empty and sbs/split painted the result half with nothing beside it (`compare fill asks=11
        arrivals=0`, live 2026-11-26).
        """
        if getattr(self, "_source_decoder", None) is not None:
            # Already open - but on WHICH file? A queue selection change repoints the pane's source while the compare
            # mode stays on; a decoder still reading the previous job's input would offer ITS pictures for this
            # picture's moments. The wrong file is closed (its register too) and the right one opened below.
            wanted = self._compare_source_path()
            if str(getattr(self, "_source_decoder_path", None) or "") == wanted:
                return True
            self._stop_source_decoder()
        from PySide6.QtCore import QThread

        from .video.decode import VideoDecoder

        # ITS OWN THREAD, which `decode.py` is written for ("the caller moves it to a QThread") and nothing did:
        # on the GUI thread a 1440p source frame costs 12.5 ms of decode + a 6.2 MB pack, and the paint queue
        # waits behind it. Measured 2026-11-26: split playback ran at 0.20x wall with both decoders on the GUI
        # thread, while the same two decoders in their own event loops ran at 0.94x - the decode was never the
        # limit, the thread was. The lead below only has capacity once this decode is off the paint thread.
        # AT THE PANE'S BOX, like the result's own decoder (`_start_preview_playback`): a 1440p source handed
        # over whole costs a 6.2 MB copy, a GUI-thread scale down to the result's size, a 6.2 MB upload and a
        # 1440p mip chain per frame - to show 504x378. The fit happens in swscale inside the decode thread, and
        # the two halves then arrive at the SAME size, so the pane scales nothing.
        # CONTENT time, like both of the pane's other painters (the tail subtracts the output's start, the
        # finished-file decoder does the same): the compare names its halves by timestamp and, before this, the
        # source's own file times sat a fraction of a frame off the tail's derived ones, so the pair gate saw
        # two moments for stretches and painted on its timeout (measured 2026-11-26: `pair_off` 1-9 of 15-22
        # paints during inference, while the halves were the same picture). The decoder seeks by adding the
        # origin back (`_rewind`), so an ask in content time still lands on the right frame.
        # The box the source is decoded AT, named in the open line below: a compare half that arrives at 4x2 in a
        # 741x936 pane is either a placeholder box (a pane that was never laid out) or a 4x2 source, and the two need
        # opposite fixes (reopen at the real box vs. accept the input). One line per open, beside the picture.
        box = self._pane_display_box()
        decoder = VideoDecoder(pixel_format="rgb24", max_size=box, content_time=True)
        thread = QThread()
        decoder.moveToThread(thread)
        thread.start()
        self._source_thread = thread
        # Through the relay, not straight to `self`: see `_FrameRelay` (this class is not a QObject).
        relay = _FrameRelay(self._on_original_frame)
        self._compare_relay = relay
        decoder.frame_ready.connect(relay.deliver)
        decoder.trace.connect(relay.report)          # queued: the pump runs on the decoder's thread
        decoder.set_trace(True)                       # `report` drops the line when telemetry is below level 2
        decoder.error.connect(lambda message: log(f"source decoder: {message}"))
        path = self._compare_source_path()
        if not path:
            log("source decoder: this pane names no source file")
            self._close_failed_source_open(thread, decoder)
            return False
        if not decoder.open(str(path)):
            log(f"source decoder: cannot open {path}")
            self._close_failed_source_open(thread, decoder)
            return False
        log(f"source decoder: opened {path} at box {int(box[0])}x{int(box[1])} (content time)")
        self._source_decoder = decoder
        self._source_decoder_path = str(path)
        return True

    def _close_failed_source_open(self, thread, decoder) -> None:
        """A failed source open must not leave its thread running or its decoder half-built.

        The thread is started BEFORE the file is opened (the decoder has to live in its own event loop for the walk to
        pump), so an unreadable path left a running `QThread` that nobody owns: a `QThread` destroyed while running is a
        hard abort, and every retry built another one. The fill's own budget made that visible - three failed opens at
        one moment and the compare stood down for the session (owner's log 2026-12-02: `asks=0 arrivals=0 held=0`).
        """
        try:
            thread.quit()
            thread.wait(500)
        except Exception:
            pass                # a thread that will not stop is not worth masking the caller's log line with
        try:
            decoder.close()
        except Exception:
            pass                # a decoder that never opened has nothing to release
        try:
            self._source_thread = None
        except Exception:
            pass                # a harness double may not carry the field

    def _warm_source_decoder(self) -> None:
        """Open the compare decoder before the mode needs it. Logic: `supply.warm_source_decoder`."""
        supply.warm_source_decoder(self)

    def _on_original_requested(self, seconds: float, *, span: bool = False) -> None:
        """Decode ONE source frame at the playhead for the LMB compare (the input file, never the renderer).

        The image is what the platform's decoder produces from the input, which is the honest comparison: the
        renderer's own source buffer would need a second channel and would make the render pay for a preview-only
        action. It is then cropped to the box the render reported (`BORDERS`, parsed out of this job's output) - see
        `_on_original_frame`.
        """
        if not getattr(self, "_compare_from_tick", False):
            pane_now = self.page_handles.proc.previewLabel
            mode_now = getattr(pane_now, "view_mode", None)
            comparing = False
            if callable(mode_now):
                try:
                    comparing = mode_now() != "single"
                except Exception:
                    comparing = False
            if comparing:
                # The pane's clock moved (a compare mode): the register is the one that decides WHAT to show, and the
                # fill decides what still needs decoding. A direct ask here overwrote the fill's span (the decoder keeps
                # only the last request), which left the source permanently a frame behind - measured 2026-11-26: the
                # pane asked 14.139 / 14.181 / 14.223 while the lead's newest stayed at 0.292.
                self._sync_compare_source()
                self._source_fill(self._compare_playhead())
                return
        if self._queue_owns_pane():
            # The queue tab's picture is the JOB's result; its input beside itself would not be a comparison. A job
            # that has produced nothing yet has nothing to compare against, and this says so once instead of faking a
            # second picture (the old body refused EVERY queue ask for this reason, even with a finished result on
            # the pane - which threw away a correct source, the owner's "почему ... только одно без сравнения").
            if not self._queue_pane_shows_result():
                self._log_queue_compare_no_result()
                return
        # The pane's own `originalRequested` (a compare mode's playhead moved) and the 100 ms tick both arrive here.
        # The one-decode-per-playhead marker is recorded when a frame ARRIVES (`_on_original_frame`), not here: an ask
        # that never lands (the decoder still opening, a dropped request) used to leave the marker on the asked time, so
        # the tick saw "already asked for this playhead" and never retried - the half stayed empty for as long as the
        # pane was paused (measured 2026-11-26: `compare: asked for the source at 0.125s ... mode split` with no
        # "source frame" line after it, and no divider, because the divider is drawn only when the source exists).
        self._compare_watch = float(seconds)
        # WHEN the ask went out, and WHICH generation it belongs to. The watch is the ask's instrument: an arrival
        # BEHIND the asked moment is a walk frame (the compare's lead, published on the way to the target) and must not
        # close it, so the deadline needs a start (`transport.COMPARE_WATCH_DEADLINE_S`). The generation travels with
        # the ask because an arrival after a seek's `_next_result_generation` answers the PREVIOUS ask: stamping it with
        # the tab's current generation made a picture of the previous moment answerable in the new one, and the paused
        # pane then held the result alone (`pair hold half=result why=no-source`, owner 2026-12-02).
        self._compare_watch_at = time.monotonic()
        self._compare_ask_generation = int(getattr(self, "_result_generation", 0))
        # The compare's own instrument: what was asked, and (in `_on_original_frame`) what came back. The owner's
        # report was "a couple of frames after the right one" and neither number existed anywhere before this line.
        if not getattr(self, "_compare_from_tick", False):
            pane = self.page_handles.proc.previewLabel
            showing = "-"
            try:
                shown = pane.shown_time() if hasattr(pane, "shown_time") else None
                showing = "-" if shown is None else f"{float(shown):.3f}"
            except Exception:
                pass
            log(f"compare: asked for the source at {seconds:.3f}s (pane playhead "
                f"{float(getattr(self, '_preview_playhead', 0.0)):.3f}s, showing {showing}s, "
                f"mode {getattr(pane, '_view_mode', '?')})")
        if getattr(self, "_source_decoder", None) is None and not self._open_source_decoder():
            return
        decoder = self._source_decoder
        try:
            # A step FORWARD from the latest picture the register holds is one decode (12.5 ms measured on this 1440p
            # source, an 80 fps ceiling); a jump pays a keyframe rewind (median 176 ms, p95 321). The compare asks once
            # per playhead step, and at the rewind price the pair ran at a quarter of real time with the halves arriving
            # apart (owner, 2026-11-26: "прям видно как сначала один рисуется, а затем другой"). Forward motion is the
            # one case that can be cheap, so only it skips the seek; a scrub backwards still rewinds.
            # FORWARD OR REWIND IS THE DECODER'S ANSWER, not the register's. It used to be decided here from
            # `register.newest_moment()` - a fact about what the GUI has already OFFERED, which lags the decoder's own
            # read position by the queued-signal backlog. The result was that every ask looked "behind", took the
            # keyframe rewind, and published only the target's frame: measured 2026-11-27, `held` stayed at 1-3 while
            # the playhead ran two seconds ahead, `rewind` 12 times per window and every paint a `compare gap
            # why=tolerance nearest_moment=0.0`. `_step_and_publish` already falls back to the rewind when the target is
            # behind its read position, so `seek=False` states "cheap if you can" and lets the owner of the read position
            # answer. `tail_s` is the compare's lead: a rewind to the lead edge still hands over the frame on screen.
            # EXACT only for a press: its target is a frame's own name, and "the frame before it" is the desync the
            # exactness rule was written for. The register's asks walk a live grid (the tail's content times are derived,
            # not the source's stored PTS), and a target a fraction of a frame off the grid made the walk miss, run to the
            # end of the source and disable the decoder for the rest of the session - measured 2026-11-26: `arrivals=57`
            # for two seconds, then `arrivals=0` while the asks kept coming. Half a frame of slack picks the same frame.
            exact = not bool(getattr(self, "_compare_from_tick", False))
            # `tail_s` is the compare's LEAD, and it is the same for a point ask and a span ask: a rewind to the lead
            # edge still hands the frame on screen over (`decode._seek_and_publish` publishes every walked frame at or
            # after `target - tail_s`), which is pinned by `test_the_compare_decoder_is_really_opened_and_then_asked`.
            # That is also why an ask's FIRST arrival is the moment `target - lead` and not the answer: the walk starts
            # there on purpose. The instrument tells the two apart (`transport.on_original_frame`: only a frame at or
            # after the asked moment closes the ask), so the owner's `6.048s for an ask of 6.548s` line was the walk's
            # start being read as a miss, not a decoder that answered half a second late (owner, 2026-12-02).
            # A POINT ask (the LMB flash) names ONE frame: the target's own timestamp. Handing it the compare's LEAD
            # was the walk starting at `target - lead` (the owner's `6.006s for an ask of 6.467s`, 11 frames early),
            # so the pane's moment gate refused the only arrival and the flash stayed empty (2026-12-03). The lead is
            # the CONTINUOUS fill's instrument (a span ask keeps the next pair's source decoded); it is not a bound on
            # what a single asked frame means.
            decoder.request_frame(max(0.0, float(seconds)), exact=exact,
                                  seek=False,
                                  span=bool(span),
                                  tail_s=(self._compare_lead() if span else 0.0))
        except Exception as exc:
            log(f"original frame failed: {exc}")

    # -- the compare's source half: decoded AHEAD of the playhead, shown in step --------------------

    def _compare_fps(self) -> float:
        """The source's frame rate, with a usable fallback: the lead and the matching slack are measured in frames."""
        try:
            fps = float(self._source_decoder.fps) if getattr(self, "_source_decoder", None) is not None else 0.0
        except Exception:
            fps = 0.0
        return fps if fps > 0.0 else 24.0

    def _compare_lead(self) -> float:
        """How far ahead of the playhead the source half is kept, in seconds (`COMPARE_LEAD_FRAMES`)."""
        return COMPARE_LEAD_FRAMES / self._compare_fps()

    def _compare_playhead(self) -> float:
        """The time of the RESULT picture on screen - ONE clock for the pair.

        `_result_playhead` is the transport's notion (it follows a press's target before the answer lands), while the
        pane names the picture it actually painted. Two clocks meant two different "now"s: the source was selected
        against one and the result painted at the other, so the pair flipped between a frame and its neighbour - measured
        2026-11-26, 135 source pictures in 4 s against ~96 result frames, a third of them one frame behind. The pane's own
        time wins when it has one; the transport's is the fallback for a pane that names nothing.
        """
        # A PRESS names the moment before its picture lands: the pane still holds the previous frame, and the pair
        # would be asked for that frame instead of the one the person scrubbed to (owner, 2026-12-03: "я переключал
        # не только на 0" - every flash compared the held 0 s still). While the ticket is open its target is the
        # result's stand, exactly as the marker's own fallback (`_result_playhead`) already reads it; once the answer
        # paints, the pane's own time takes over again.
        spot = getattr(self, "_press", None)
        if spot is not None and spot.open and getattr(spot, "target_s", None) is not None:
            return float(spot.target_s)
        pane = self.page_handles.proc.previewLabel
        shown = getattr(pane, "shown_time", None)
        if callable(shown):
            try:
                value = shown()
            except Exception:
                value = None
            if value is not None:
                return float(value)
        return float(self._result_playhead())



    def _source_paint_pair(self, playhead: float | None = None) -> None:
        """One entry point for "the result was just painted; give it its other half". Logic: `present.paint_pair`."""
        present.paint_pair(self, playhead)

    def _source_fill(self, playhead: float) -> None:
        """One ask in flight, the lead, the pause policy, the arrival counter. Logic: `supply.source_fill`."""
        supply.source_fill(self, playhead)

    def _on_original_frame(self, frame) -> None:
        """The decoder's source frame: OFFER it to the register, never write the pane. Logic: `transport`."""
        transport.on_original_frame(self, frame)

    def _source_crop_for_pane(self):
        """The `BORDERS` box valid for the picture ON THE PANE, or `None` when it belongs to another file.

        The box is parsed from the render log and tagged with the output it was reported for (`_source_crop_path`).
        The pane can show a different file: a queue item other than the one whose render reported the box, or a
        finished playback re-opened by the hand-back. Cropping with a stranger's rectangle would shift the source
        against the result and read as a render bug, so the answer is `None` - the compare then shows the source
        uncropped (`_log_source_crop_unknown` says why once per picture).
        """
        box = getattr(self, "_source_crop", None)
        if box is None:
            return None
        reported_for = str(getattr(self, "_source_crop_path", None) or "")
        if not reported_for:
            return None
        if self._queue_owns_pane():
            shown = str(getattr(self, "_queue_pane_path", None) or "")
        else:
            shown = str(getattr(self, "_preview_playback_path", None) or "")
            if not shown:
                options = getattr(self, "currentRenderOptions", None)
                shown = str(getattr(options, "outputPath", "") or "")
        return box if shown and shown == reported_for else None

    def _log_source_crop_unknown(self, reason: str) -> None:
        """One line per job when the compare cannot crop: the preview then shows the uncropped source."""
        if getattr(self, "_source_crop_unknown_logged", False):
            return
        self._source_crop_unknown_logged = True
        log(f"source crop: unknown ({reason}); the LMB compare shows the uncropped source")

    def _stop_source_decoder(self) -> None:
        # The register belongs to that decoder: keeping pictures from it after it is closed would show a frame of a file
        # that is no longer being compared.
        register = getattr(self, "_source_register", None)
        if register is not None:
            register.clear()
        self._source_fill_pending = None
        self._source_decoder_path = None
        thread = getattr(self, "_source_thread", None)
        if thread is not None:
            # Stop the loop FIRST: `close()` under a running pump would pull the container out from under a decode.
            thread.quit()
            thread.wait(2000)
            self._source_thread = None
        decoder = getattr(self, "_source_decoder", None)
        if decoder is not None:
            try:
                decoder.frame_ready.disconnect()
            except Exception:
                pass
            self._compare_relay = None
            try:
                decoder.close()
            except Exception:
                pass
            self._source_decoder = None

    def _on_preview_opened(self, duration: float, fps: float, frames_total: float) -> None:
        # A new file opened: the pane's previous pictures (and the compare's register) belong to the previous one.
        self._next_result_generation()
        self._preview_duration = float(duration) or 0.0
        # The compare's decoder is opened HERE, in the quiet moment after a file opens, so the first switch to
        # side-by-side costs one seek instead of an open plus a seek (owner, 2026-11-26: "в первый раз при переключении на
        # side by side - пролаг больше секунды").
        self._warm_source_decoder()

    def _pane_frame_report(self, stats) -> None:
        """One line per second: what the tail/decoder handed the pane and where it stopped.

        A frame that arrives and paints nothing has three possible reasons (the feed owns the pane, the owner kind
        refuses it, the pane is not there) and no number existed for any of them - "play does nothing during a render"
        could only be read as a stall.
        """
        now = time.monotonic()
        if now - float(stats.get("at") or 0.0) < 1.0:
            return
        stats["at"] = now
        telemetry.event("pane frames", got=stats["got"], dropped_feed=stats["may"],
                        dropped_kind=stats["kind"], painted=stats["painted"])
        stats.update(got=0, may=0, kind=0, painted=0)

    def _on_preview_frame(self, frame, source: str | None = None) -> None:
        """One decoded frame from a preview's live tail (or a finished file): RGB24 bytes -> QImage -> the pane.

        An EXPORT's pane has two possible painters if the output is followable: the display feed and the tail. One
        picture, one painter - the display feed wins and the tail's frame is dropped here. That is the rule the deleted
        640x360 channel broke: two writers raced for the same surface, so the pane flickered between a thumbnail and a
        decoded frame and neither could be trusted. A preview keeps its tail as the only painter (`wanted` stays 0) -
        except while the pane waits for the one frame a strip press asked the block for: the owner admits the feed for
        exactly that frame (`may_paint`), so a tail frame arriving in the meantime is dropped here, not painted over it.

        `frame_ready` is delivered queued, so a tail stopped at the job's end can still deliver a frame it emitted
        before the stop. Such a frame has no current owner (the owner's `kind` is `NONE`: the tail is gone, and
        playback of a finished file installs its own decoder) and is dropped: a zombie painter is the same rule
        violation as an early one.
        """
        from PySide6.QtGui import QImage

        owner = _owner_of(self)
        # The producer NAMES itself (2026-12-03 review): deriving the name from `_live_tail` at DELIVERY made a queued
        # tail frame look like a finished file once the tail stopped, so the hand-over could admit the previous
        # painter's picture. The signal connection supplies the name; the fallback is only for harness doubles.
        source = source or (TAIL if getattr(self, "_live_tail", None) is not None else FILE)
        self._shadow_frame_admitted = False
        stats = getattr(self, "_pane_frame_stats", None)
        if stats is None:
            stats = self._pane_frame_stats = {"got": 0, "may": 0, "kind": 0, "painted": 0, "at": time.monotonic()}
        stats["got"] += 1
        sink = getattr(self, "_sink", None)
        if sink is not None:
            # ONE gate: the sink's policy (the owner table, mapped). A frame the policy did not name is dropped here,
            # before its side effects (the playhead, the pair) could run for a picture nobody shows.
            if not sink.accepts(source):
                stats["kind"] += 1
                self._pane_frame_report(stats)
                _shadow_frame(self, source)
                return
        else:
            if owner.may_paint:
                stats["may"] += 1
                self._pane_frame_report(stats)
                _shadow_frame(self, source)
                return
            if owner.kind in (PreviewBackendKind.NONE, PreviewBackendKind.QUEUE_FILE):
                stats["kind"] += 1
                self._pane_frame_report(stats)
                # `QUEUE_FILE`: the queue item's own decoder is the pane's one painter while its tab is current; a render
                # frame arriving here is the second painter the owner's kind exists to rule out.
                _shadow_frame(self, source)
                return
        path_started = time.perf_counter()
        # The file's own clock, once: the writer's `make_zero` muxes a content-zero frame at the encoder's B-frame
        # delay, and the tail subtracts that origin from every name (measured 2026-11-25: 0.083 s, two frames).
        if getattr(self, "_live_tail", None) is not None and not getattr(self, "_tail_origin_logged", False):
            origin = getattr(self._live_tail, "media_origin", None)
            if origin is not None:
                self._tail_origin_logged = True
                named = float(getattr(frame, "pts", 0.0) or 0.0)
                log(f"preview: file timeline starts at {float(origin):.3f}s; picture names are CONTENT times "
                    f"(this one is {named:.3f}s = {named + float(origin):.3f}s in the file)")
        pane = self.page_handles.proc.previewLabel
        planes_frame = str(getattr(frame, "format", "") or "") in ("yuv420p10le", "yuv420p")
        if hasattr(pane, "set_frame") or hasattr(pane, "set_result"):
            if planes_frame and hasattr(pane, "set_frame_planes"):
                # The playback path: the producer's YUV planes go to the GPU as they are, the shader converts.
                # No QImage, no `to_ndarray`/`tobytes`, no RGBA conversion - the short path of direction 2.
                _pane_result_planes(
                    self, pane, frame.planes, frame.strides, frame.width, frame.height,
                    source=source,
                    index=getattr(frame, "index", None), pts=getattr(frame, "pts", None),
                    format=str(frame.format),
                    color_space=getattr(frame, "color_space", None),
                    color_range=getattr(frame, "color_range", None),
                    gui_ms=(time.perf_counter() - path_started) * 1000.0)
            else:
                image = QImage(bytes(frame.buffer), frame.width, frame.height, frame.stride,
                               QImage.Format.Format_RGB888).copy()
                _pane_result(self, pane, getattr(frame, "pts", None), image,
                                  source=source,
                                  index=getattr(frame, "index", None),
                                  gui_ms=(time.perf_counter() - path_started) * 1000.0)
            self._preview_playhead = float(getattr(frame, "pts", 0.0) or 0.0)
            if stats is not None:
                stats["painted"] += 1
            # Both halves in one paint: the source frame for this moment is already decoded (the pool runs ahead).
            paint_pair = getattr(self, "_source_paint_pair", None)
            if callable(paint_pair):
                paint_pair()          # the pane's own time: the picture that has just been painted
            # The press is CLOSED by the session (plan P4), not here: `observe(Painted)` decides whether this picture
            # is the one that was asked for (two frames' slack) and calls the page's formatter for the owner's landing
            # line. The page's `_seek_watch` timeout no longer decides anything - a press nothing answers is abandoned
            # by the session's deadline (`check_deadline`, called from the 100 ms tick), and a late frame then only
            # updates the picture. The frame's own index travels with the event - the tail numbers frames, so the
            # session can name the picture the same way the producer does.
            from .preview.session import Painted

            session_of = getattr(self, "_press_session", None)
            if callable(session_of):
                session_of().observe(Painted(media_time=float(getattr(frame, "pts", 0.0) or 0.0),
                                             index=getattr(frame, "index", None)))
            duration = float(getattr(self, "_preview_duration", 0.0) or 0.0)
            live_tail = getattr(self, "_live_tail", None)
            running = self.renderProcess is not None and self.renderProcess.poll() is None
            if live_tail is not None or running:
                # Live: the TINTED BAND is what the RENDERER has produced (`currentFrame/max_value`; it is the played
                # blue at PRODUCED_ALPHA, not a second colour - see `PreviewTimeline`), and the playhead is where the
                # tail stands, which lags the edge after a seek, so the strip must show it. The duration is the
                # estimate the produced share implies; without it the strip would draw no playhead at all and a seek
                # would be invisible until the renderer caught up with the target.
                pane.set_progress(rendered=self.currentFrame, total=self.max_value,
                                  playhead=frame.pts, duration=self._live_duration_estimate())
            else:
                # Finished file: everything exists, so the strip is fully produced; the playhead is the only marker.
                pane.set_progress(rendered=duration, total=duration,
                                  playhead=frame.pts, duration=duration)
        else:
            pixmap = QtGui.QPixmap.fromImage(image)
            pane.setPixmap(self.getRoundedPixmap(pixmap, corner_radius=10))
        # The frame names the playhead; the readout and the scrubber follow the picture, not a timer.
        self._push_preview_state()
        _shadow_frame(self, source)

    def onRenderCompletion(self):
        # `eta`/`fps` are NOT zeroed here any more (owner, 2026-12-02: a finished job must leave its LAST numbers on the
        # run card, "the final rate" included). This runs before `guiChangesOnRenderCompletion` - the thread it stops
        # emits the signal that calls it - so zeroing here destroyed the rate before `_freeze_run_card` could keep it,
        # and the card said `493 / 493, 100 %` with no rate after every run. The card is these fields' only reader, and
        # the next render's `_start_run_card` states its own zero. `self.eta` stays the string the last record wrote
        # (an elapsed total, not a countdown).
        try:
            self.renderProcess.wait()
        except Exception:
            pass
        # Have to swap the visibility of these here otherwise crash for some reason
        if (
            self.settings.settings["discord_rich_presence"] == "True"
        ):  # only close if it exists
            self.discordRPC.closeRPC()
        try:
            self.workerThread.stop()
            self.workerThread.quit()
            self.workerThread.wait()
        except Exception:
            pass  # pass just incase internet error caused a skip

    def getRoundedPixmap(self, pixmap, corner_radius):
        size = pixmap.size()
        mask = QPixmap(size)
        mask.fill(Qt.transparent)  # type: ignore

        painter = QPainter(mask)
        painter.setRenderHint(QPainter.Antialiasing)  # type: ignore
        painter.setRenderHint(QPainter.SmoothPixmapTransform)  # type: ignore

        path = QPainterPath()
        path.addRoundedRect(
            0, 0, size.width(), size.height(), corner_radius, corner_radius
        )

        painter.setClipPath(path)
        painter.drawPixmap(0, 0, pixmap)
        painter.end()

        rounded_pixmap = QPixmap(size)
        rounded_pixmap.fill(Qt.transparent)  # type: ignore

        painter = QPainter(rounded_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)  # type: ignore
        painter.setRenderHint(QPainter.SmoothPixmapTransform)  # type: ignore
        painter.drawPixmap(0, 0, mask)
        painter.end()

        return rounded_pixmap

    def modelNameToFile(self):
        pass

    def _engine_history(self) -> BuildHistory:
        """The recorded build durations, loaded once per process from beside `settings.txt`."""
        history = self._build_history
        if history is None:
            settings = getattr(self, "settings", None)
            path = engine_build_history_path(getattr(settings, "settingsFile", None))
            history = self._build_history = BuildHistory.load(path)
        return history

    def _annotate_build_line(self, line: str) -> str:
        """A TensorRT build start gains the recorded estimate; a build finish is timed on the way through.

        Runs on the reader thread with the rest of the stream; the rule itself lives in `render_log` so it is
        testable without Qt (`render_log.annotate_build_line`). Only lines that can be a build line pay for it.
        """
        if "TensorRT engine" not in line and "TensorRT plan" not in line:
            return line
        try:
            return annotate_build_line(
                line,
                self._engine_history(),
                now=time.monotonic(),
                gpu=getattr(self, "_gpu_name", ""),
            )
        except Exception as exc:
            # The estimate is a convenience: a broken history file must not cost the render its log line.
            log(f"engine build estimate unavailable ({exc}); the line is shown as printed")
            return line

    def _append_status_line(self) -> None:
        """The curated once-a-second line: `1.9 s/frame · 0.53 fps · ETA 0:12:10 · frame 120/493`.

        The owner's ask (2026-11-28): "лучше бы там условно раз в секунду писали сколько к/с обработано за это время
        и ETA оставшееся". Every number is one this tick already carries (`_sync_render_status` wrote them); the
        backend's own `FPS: ... ETA:` line stays filtered, so the pane never states the same pair twice.

        Exactly ONE status row lives in the pane: the previous one is removed before the new one is appended, so a
        30-minute render (1800 seconds) leaves one row, not 1800, and the events keep their room. The console lays out
        only the rows whose text changed (`set_lines` measured at ~2.5 ms for 3000 rows, once a second - the cost that
        froze the pane came from a full rebuild ten times a second). It stops with the job, because the tick reads
        `_render_started_mono` - the same flag that returns the run card to idle.
        """
        entries = getattr(self, "renderLogLines", None)
        if self._render_started_mono is None or entries is None:
            return
        live = getattr(self, "_live_status", None)
        if live is None:
            live = self._live_status = LiveStatus()
        fps = float(getattr(self, "fps_value", 0.0) or getattr(self, "fps", 0) or 0.0)
        entry = live.maybe_line(
            time.monotonic(),
            fps=fps,
            eta=str(self.eta or ""),
            frame=int(self.currentFrame or 0),
            total=int(self.max_value or 0),
        )
        if entry is None:
            return
        previous = getattr(self, "_log_status_entry", None)
        if previous is not None:
            if previous.text == entry.text:
                return                              # a paused pane: the same row is already on screen
            for index in range(len(entries) - 1, -1, -1):
                if entries[index] is previous:
                    del entries[index]
                    break
        entries.append(entry)
        self._log_status_entry = entry

    def syncRenderConsole(self) -> None:
        """Push the render log into the console INCREMENTALLY.

        `updateProcessTab` runs on the update thread's 100 ms clock, and the old body re-set the whole accumulated log on
        every tick. The toolkit console re-wraps what it is given, so the cost grew with the log: after a couple of
        minutes a single tick took longer than the tick interval and the GUI thread never returned to the event loop -
        the window froze with the render still going and stayed pegged at ~80 % CPU afterwards (py-spy: setPlainText ->
        set_lines -> _wrap_line, owner 2026-11-22).

        Append what is new, and rebuild only when the log was replaced (a new render, a reset): the prefix check makes
        that decision O(1) on the common path.
        """
        console = self.page_handles.logs.renderOutput
        entries = list(self.renderLogLines or [])
        sent = getattr(self, "_console_sent_entries", [])
        if len(entries) >= len(sent) and entries[:len(sent)] == sent:
            new = entries[len(sent):]
            if new:
                console.append_console_lines(self._console_lines(new))
                self._console_sent_entries = entries
            return
        console.set_lines(self._console_lines(entries))
        self._console_sent_entries = entries

    @staticmethod
    def _console_lines(entries) -> list["ConsoleLine"]:
        """Map the filter's levels onto the console's paint slots (colour + emphasis), from theme tokens only."""
        from PySide6.QtGui import QColor

        from sli_ui_toolkit.theme import ThemeManager

        manager = ThemeManager.get_instance()

        def token(name: str, fallback: str) -> QColor:
            try:
                colour = QColor(manager.get_color(name))
            except Exception:
                colour = QColor()
            return colour if colour.isValid() else QColor(fallback)

        red = token("BrightText", "#ff0000")
        accent = token("accent", "#0078d4")
        from sli_ui_toolkit.ui.widgets.composite.console_view import ConsoleLine

        lines: list[ConsoleLine] = []
        for entry in entries:
            level = getattr(entry, "level", "info")
            text = getattr(entry, "text", str(entry))
            if level == "error":
                lines.append(ConsoleLine(text, QColor(red), True))
            elif level == "warn":
                lines.append(ConsoleLine(text, None, True))
            elif level == "phase":
                lines.append(ConsoleLine(text, QColor(accent), True))
            elif level == "status":
                # Ambient, not an event: the curated progress row is italic in the pane's default colour, so the
                # events (plain) and the phases (accent, bold) keep their ranks without a third colour token.
                lines.append(ConsoleLine(text, None, False, True))
            else:
                lines.append(ConsoleLine(text))
        return lines

    def updateProcessTab(self):
        """The panel's 100 ms tick: progress, log, FPS/ETA/status - and the pane's owners.

        It runs ON THE GUI THREAD: the tick is a plain-callable connection (the page is not a `QObject`), and PySide
        queues such a delivery to the thread that owns the `QApplication` - measured, and pinned by
        `harness/tests/test_preview_state_tick.py::test_the_tick_body_runs_on_the_gui_thread`. That is the licence for
        the widget writes below, and `_tick_press_deadline` (plan P4) rides the same clock.

        It used to be called with a 640x360 thumbnail from shared memory. The picture now has two routes, both starting
        here: a preview's live tail decodes the file it follows (`_ensure_live_tail`), an export's display channel reads
        one new `seq` from the block the GUI owns (`_tick_display`). Exactly one of them paints a given pane.
        """

        # The pane's 100 ms clock is also the live tail's start point: it is the only GUI-thread tick during a
        # render, and the tail must be built and wired there (see `_start_live_tail`).
        self._ensure_live_tail()
        # The pane's one press session gets the tick's time: a press whose frame never arrives is abandoned at its
        # deadline (plan P4), and the marker falls back to the picture instead of standing on the request forever.
        self._tick_press_deadline()
        # Keep the transport honest for whichever painter owns the pane this tick (the tail or the file decoder): an
        # enabled button that holds nothing, or a disabled one that holds the picture, is worse than no button.
        self._sync_preview_transport()
        self._refresh_held_progress()
        # The bottom bar reads `PreviewState`, and the state used to be pushed ONLY when a frame was painted - so a
        # paused pane froze the produced band and the thumb at the last frame while the renderer kept producing
        # (owner, 2026-11-25: the white band stood at f 316/493 under a "100%" pill, and a press on the scrubber moved
        # nothing). The tick is the only clock a paused pane has, and `Controller._emit` drops an unchanged state, so
        # this costs nothing until a number actually moves.
        self._push_preview_state()
        # The PICTURE path has its own clock (`_picture_tick`): this one is the readout tick at 100 ms, and running the
        # feed and the compare on it capped the preview at 10 pictures a second during a render, whatever the model did
        # (measured 2026-11-26: paints at exactly 100 ms while the render produced ~29 fps).
        self._ensure_picture_timer()


        if self.renderTextOutputList is not None:
            # The numbers the run card shows come from the render-status slot (the backend writes them
            # beside its log lines); nothing here parses the backend's stdout for them any more.
            self._sync_render_status()
            # The curated once-a-second line rides the same tick and the numbers just read (see
            # `_append_status_line`): the pane answers "how fast, how long left" in one row a second.
            self._append_status_line()
            # The bar is NOT written here: it is the run card's bar and `_update_run_card` below is its only writer, so
            # the two can never disagree (owner, 2026-12-02: one bar for one render). A direct write here would also
            # survive the end of a job (`renderTextOutputList` does) and re-state a finished frame after the card has
            # gone back to 0 - the exact stale bar this merge removes.
            self.syncRenderConsole()
            try:
                options = getattr(self, "currentRenderOptions", None)
                if options is not None and self.max_value:
                    self.parent.renderQueue.update_progress(options, self.currentFrame / max(1, self.max_value))
                    self.refreshQueueRows()
            except Exception:
                pass

        # The pane's run card takes the numbers `_sync_render_status` just wrote (`currentFrame`/`max_value`/`fps`/
        # `eta`/`status`), and is repainted only when one moved (see `_update_run_card`). It stands OUTSIDE the console
        # guard above on purpose: `renderTextOutputList` survives the end of a job, so it cannot tell "rendering" from
        # "finished"; the render clock can, and that is what returns the card to its idle state instead of freezing the
        # last job's numbers on screen.
        self._update_run_card()
        # The plan card rides the same tick: the option signals already schedule a repaint, and this catches a change
        # that arrived without one (a programmatic combo reset while a job runs). It is a compare of the facts the pane
        # already holds, so an idle second paints nothing.
        self._update_pipeline_ribbon()
        # The pane's compact queue card mirrors the model on the same clock: a row added by the window's own Add
        # button (outside this glue) lands there within one tick, and an unchanged queue costs one list compare.
        self._sync_queue_preview()

    def build_command(self, renderOptions: RenderOptions):
        """The backend command for one job.

        The assembly lives in `src/ui/render_command.py` (P3 of the seam plan): it is a function of the options and the
        settings, so the command can be asked for without a window. This method only supplies this tab's two pieces of
        state - the settings store and the overwrite answer - and nothing about the string changed.
        """
        return build_render_command(
            renderOptions,
            self.settings,
            is_overwrite=self.isOverwrite,
            paths=self._render_paths(),
        )

    def _render_paths(self):
        """The install's paths plus THIS pane's display block, which no constant can know.

        `render_command.app_paths()` stays free of the pane (it is importable without a window); the block's name comes
        from the pid like the paused flag's, and its box from the block actually allocated, so the command's
        `--display_size` and the segment can never disagree.
        """
        from dataclasses import replace

        from .render_command import app_paths

        box = getattr(self, "_display_box", None) or DEFAULT_DISPLAY_BOX
        width, height = int(box[0]), int(box[1])
        return replace(
            app_paths(),
            display_state_id=DISPLAY_STATE_SHARED_MEMORY_ID,
            display_size=f"{width}x{height}",
            seek_state_id=SEEK_STATE_SHARED_MEMORY_ID,
            display_box_id=DISPLAY_BOX_SHARED_MEMORY_ID,
            status_state_id=STATUS_STATE_SHARED_MEMORY_ID,
            #: The compare's own block, allocated with the pane's so the renderer can publish the source picture of each
            #: composited frame beside the display one (`--source_state_id`).
            source_state_id=SOURCE_STATE_SHARED_MEMORY_ID,
        )
